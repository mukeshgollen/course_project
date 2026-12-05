"""Forecasting benchmark: trained variants against Gaussian extrapolation of the estimate.

    python -m tracking.forecasting.evaluate           # -> results/forecasting/

Metrics (world-frame position, averaged over the 15 prediction steps unless noted):
  NLL    negative log-likelihood of the true position
  ADE    error of the predicted mean position
  FDE    error of the predicted mean position at 3 s
  dESVi  fraction of truths inside the i-sigma level set minus the ideal
         bivariate-Gaussian fraction (negative = overconfident)
"""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
import torch
from tracking.forecasting.dataset import DT, FUTURE, load, windows
from tracking.forecasting.model import PSUTrajectron
from tracking.ugv_predictor import UGVTrajectoryPredictor
from tracking.tracking_environment import POLICIES

IDEAL = tuple(1 - math.exp(-i*i/2) for i in (1, 2, 3))
ACCELERATION_WALK = 0.3   # same process noise as the estimator
KEYS = ('nll', 'ade', 'fde', 'fde1', 'fde2', 'desv1', 'desv2', 'desv3')


def log_density(points, weights, means, covariances):
    """Mixture log density. points [S, N, T, 2]; mixture [N, T, K, ...]."""
    d = points[:, :, :, None] - means[None]
    a, b, c = covariances[..., 0, 0], covariances[..., 0, 1], covariances[..., 1, 1]
    det = (a*c - b*b).clamp_min(1e-16)
    m = (c*d[..., 0]**2 - 2*b*d[..., 0]*d[..., 1] + a*d[..., 1]**2)/det
    log_component = -0.5*(m + det.log()) - math.log(2*math.pi)
    return torch.logsumexp(weights.clamp_min(1e-30).log()[None] + log_component, dim=-1)


def inside_level_sets(truth, weights, means, covariances, samples, generator):
    """Whether each truth lies in the highest-density region holding the ideal mass.

    The regions of a Gaussian are exactly its 1, 2 and 3 sigma ellipses. For a
    mixture, the mass denser than the truth is estimated by sampling.
    Returns booleans [3, N, T].
    """
    N, T, K = weights.shape
    component = torch.multinomial(weights.reshape(-1, K), samples, replacement=True,
                                  generator=generator).reshape(N, T, samples)
    index = component[..., None].expand(-1, -1, -1, 2)
    mean = torch.gather(means, 2, index)
    jitter = 1e-10*torch.eye(2, device=means.device)
    L = torch.linalg.cholesky(covariances + jitter)
    L = torch.gather(L, 2, component[..., None, None].expand(-1, -1, -1, 2, 2))
    noise = torch.randn(N, T, samples, 2, 1, device=means.device, generator=generator)
    draws = (mean + (L @ noise)[..., 0]).permute(2, 0, 1, 3)
    denser = torch.zeros(N, T, device=means.device)
    reference = log_density(truth[None], weights, means, covariances)[0]
    for part in draws.split(100):
        denser += (log_density(part, weights, means, covariances) > reference[None]).sum(0)
    mass = denser/samples
    return torch.stack([mass < level for level in IDEAL])


def score(truth, forecasts, samples=1000, seed=0):
    """Accumulate metrics over an iterable of (weights, means, covariances) batches."""
    generator = torch.Generator(device=truth.device).manual_seed(seed)
    nll, error, inside, start = [], [], [], 0
    for weights, means, covariances in forecasts:
        target = truth[start:start+len(weights)]
        start += len(weights)
        nll.append(-log_density(target[None], weights, means, covariances)[0])
        mean = (weights[..., None]*means).sum(2)
        error.append((mean - target).norm(dim=-1))
        inside.append(inside_level_sets(target, weights, means, covariances, samples, generator))
    nll, error = torch.cat(nll), torch.cat(error)
    inside = torch.cat(inside, dim=1).float().mean(dim=(1, 2))
    at = lambda seconds: error[:, int(round(seconds/DT))-1].mean().item()
    result = dict(nll=nll.mean().item(), ade=error.mean().item(),
                  fde=at(FUTURE*DT), fde1=at(1.0), fde2=at(2.0))
    result.update({f'desv{i+1}': inside[i].item() - IDEAL[i] for i in range(3)})
    return result


def mixture_metrics(model, data, batch=256, samples=500):
    """Evaluate a network on window tensors (deterministic for a fixed seed)."""
    devices = [torch.device(model.device)] if str(model.device).startswith('cuda') else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(1)  # the authors' decoder samples its fed-back velocity
        forecasts = (model.forecast(data['hist'][i:i+batch], data['hist_cov'][i:i+batch])
                     for i in range(0, len(data['hist']), batch))
        return score(data['fut_pos'], forecasts, samples)


def constant_acceleration_forecasts(data, acceleration_walk, batch=256):
    """The repository's Gaussian predictor, applied to the same windows."""
    predictor = UGVTrajectoryPredictor(DT, FUTURE*DT, acceleration_walk)
    F = data['hist'].new_tensor(predictor.F)
    Q = data['hist'].new_tensor(predictor.Q)
    for i in range(0, len(data['hist']), batch):
        mean, cov = data['hist'][i:i+batch, -1], data['hist_cov'][i:i+batch, -1]
        means, covariances = [], []
        for _ in range(FUTURE):
            mean, cov = mean @ F.T, F @ cov @ F.T + Q
            means.append(mean[:, :2])
            covariances.append(cov[:, :2, :2])
        means = torch.stack(means, 1)[:, :, None]
        covariances = torch.stack(covariances, 1)[:, :, None]
        yield torch.ones_like(means[..., 0]), means, covariances


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=Path('data/forecasting/test.npz'))
    parser.add_argument('--models', type=Path, default=Path('data/forecasting/models'))
    parser.add_argument('--output-dir', type=Path, default=Path('results/forecasting'))
    parser.add_argument('--stride', type=int, default=7,
                        help='steps between test windows; avoid multiples of the '
                             '5-step measurement period, which would sample one phase')
    parser.add_argument('--samples', type=int, default=1000)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    data = load(args.data)
    checkpoints = sorted(args.models.glob('*.pt'))
    if not checkpoints:
        parser.error(f'No checkpoints in {args.models}')
    rows = []
    for policy in POLICIES:
        if policy not in data['policy']:
            continue
        part = {key: torch.as_tensor(value, device=args.device)
                for key, value in windows(data, args.stride, policy).items()}
        baseline = constant_acceleration_forecasts(part, ACCELERATION_WALK)
        rows.append(dict(policy=policy, method='extrapolation', seed=0,
                         **score(part['fut_pos'], baseline, args.samples)))
        for path in checkpoints:
            method, seed = path.stem.rsplit('_seed', 1)
            model = PSUTrajectron.restore(path, args.device)
            rows.append(dict(policy=policy, method=method, seed=int(seed),
                             **mixture_metrics(model, part, samples=args.samples)))
        print(f'evaluated {policy}', flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir/'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = []
    for policy in POLICIES:
        methods = list(dict.fromkeys(r['method'] for r in rows if r['policy'] == policy))
        if not methods:
            continue
        lines += ['', f'### {policy}', '', '| Method | seeds | ' + ' | '.join(KEYS) + ' |',
                  '|---|---|' + '---|'*len(KEYS)]
        for method in methods:
            group = [r for r in rows if r['policy'] == policy and r['method'] == method]
            cells = []
            for key in KEYS:
                values = np.array([r[key] for r in group])
                spread = f' ± {values.std(ddof=1):.2f}' if len(values) > 1 else ''
                cells.append(f'{values.mean():+.2f}{spread}' if key.startswith('desv')
                             else f'{values.mean():.2f}{spread}')
            lines.append(f'| {method} | {len(group)} | ' + ' | '.join(cells) + ' |')
    text = '\n'.join(lines).strip() + '\n'
    (args.output_dir/'summary.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()

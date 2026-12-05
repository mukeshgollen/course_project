"""Train one forecasting variant.

    python -m tracking.forecasting.train --variant input --seed 0
"""
import argparse
from pathlib import Path
import time
import torch
from tracking.forecasting.dataset import load, windows
from tracking.forecasting.model import PSUTrajectron, VARIANTS, rotate
from tracking.forecasting.evaluate import mixture_metrics


def to_tensors(arrays, device):
    return {key: torch.as_tensor(value, dtype=torch.float32, device=device)
            for key, value in arrays.items()}


def train(model, data, validation, iterations, batch_size=256, seed=0, report=1000,
          path=None):
    """Authors' optimiser settings: Adam 1e-3, exponential decay, value clipping at 1."""
    optimiser = torch.optim.Adam(model.registrar.parameters(), lr=1e-3)
    generator = torch.Generator().manual_seed(seed)
    count = len(data['hist'])
    order = torch.randperm(count, generator=generator)
    cursor, start = 0, time.time()
    for iteration in range(iterations):
        if cursor + batch_size > count:
            order, cursor = torch.randperm(count, generator=generator), 0
        index = order[cursor:cursor+batch_size].to(data['hist'].device)
        cursor += batch_size
        batch = {key: value[index] for key, value in data.items()}
        angle = 2*torch.pi*torch.rand(len(index), generator=generator)
        batch = rotate(batch, angle.to(index.device))
        model.set_curr_iter(iteration)
        model.step_annealers()
        loss, log_likelihood, distance = model.loss(batch)
        if not torch.isfinite(loss):
            raise RuntimeError(f'Non-finite loss at iteration {iteration}')
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(model.registrar.parameters(), 1.0)
        optimiser.step()
        for group in optimiser.param_groups:
            group['lr'] = max(1e-5, 1e-3*0.9999**(iteration+1))
        if (iteration+1) % report == 0 or iteration+1 == iterations:
            m = mixture_metrics(model, validation)
            print(f"{iteration+1:6d}  loss {loss.item():8.2f}  logp {log_likelihood.item():7.2f}  "
                  f"DB {distance.item():6.2f} | val NLL {m['nll']:.3f}  FDE {m['fde']:.3f} m  "
                  f"dESV {m['desv1']:+.2f}/{m['desv2']:+.2f}/{m['desv3']:+.2f}  "
                  f"[{time.time()-start:.0f} s]", flush=True)
            if path is not None:
                torch.save(model.checkpoint(), path)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--variant', choices=tuple(VARIANTS), default='input')
    parser.add_argument('--model-dir', type=Path, help='default: <data-dir>/models')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--iterations', type=int, default=20000)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--data-dir', type=Path, default=Path('data/forecasting'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    data = to_tensors(windows(load(args.data_dir/'train.npz')), args.device)
    validation = windows(load(args.data_dir/'val.npz'), stride=20)
    validation = to_tensors(validation, args.device)
    model = PSUTrajectron(args.variant, args.device)
    model.fit_normalisation(data['hist_cov'])
    name = f'{args.variant}_seed{args.seed}'
    print(f"{name}: {len(data['hist'])} training windows on {args.device}", flush=True)
    path = (args.model_dir or args.data_dir/'models')/f'{name}.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    train(model, data, validation, args.iterations, args.batch_size, args.seed, path=path)
    print(f'saved {path}', flush=True)


if __name__ == '__main__':
    main()

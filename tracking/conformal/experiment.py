"""Benchmark: coverage and size of safety margins on six relay-link conditions.

The forecaster is nonlinear, so the channel noise is marginalised by redrawing it
on calibration trajectories and re-running the estimator and forecaster.

    python -m tracking.conformal.experiment            # -> results/conformal/
"""
import argparse
import csv
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from tracking.conformal.channel import (CAL_SEED, TEST_SEED, CHANNELS, LOOKAHEADS,
                                        NOMINAL_SIGMA, STALE, ages)
from tracking.conformal.margins import METHODS, Margins
from tracking.conformal.rollouts import forecast_errors
from tracking.forecasting.dataset import DT


def evaluate(margins, error, scale, latency, loss):
    """Test errors and spreads [m, FUTURE]; yields one row per method and lookahead."""
    for k in LOOKAHEADS:
        rng = np.random.default_rng(k)
        age, lost = ages(rng, len(error), latency, loss, k)
        h = age+k
        at = np.arange(len(error))
        e, s = error[at, h-1], scale[at, h-1]
        radii = margins.radii(k, h, s, margins.recalibrated(k, latency, loss, rng))
        for key, r in radii.items():
            covered = e <= r
            stale, fresh = lost >= STALE, lost == 0
            yield dict(method=METHODS[key], lookahead_s=round(k*DT, 1), coverage=covered.mean(),
                       fresh=covered[fresh].mean(),
                       stale=covered[stale].mean() if stale.any() else np.nan,
                       radius=r.mean(), median_radius=np.median(r))


def run_benchmark(model, calibration, draws, test, workers):
    """Simulate every noise level once, then evaluate each channel condition."""
    calibrations, tests = {}, {}
    with get_context('spawn').Pool(workers) as pool:
        for sigma in dict.fromkeys(c[0] for c in CHANNELS.values()):
            vector, scale = forecast_errors(
                model, pool, range(CAL_SEED, CAL_SEED+calibration), sigma, draws)
            calibrations[sigma] = np.linalg.norm(vector, axis=-1), scale
            vector, scale = forecast_errors(
                model, pool, range(TEST_SEED, TEST_SEED+test), sigma, 1)
            tests[sigma] = np.linalg.norm(vector[:, 0], axis=-1), scale[:, 0]
            print(f'simulated noise {sigma}', flush=True)
    rows = []
    for name, (sigma, latency, loss) in CHANNELS.items():
        margins = Margins(calibrations[NOMINAL_SIGMA][0], *calibrations[sigma])
        rows += [dict(channel=name, **row)
                 for row in evaluate(margins, *tests[sigma], latency, loss)]
    return rows


def summary(rows):
    """Markdown table averaged over lookaheads."""
    lines = ['Target coverage 95%. Averages over lookaheads 0.2, 0.6, 1.0 s; radius in m.',
             'Stale: at least 3 consecutive packets lost.', '',
             '| Channel | Method | coverage | fresh | stale | mean radius | median radius |',
             '|---|---|---|---|---|---|---|']
    percent = lambda v: '-' if np.isnan(v) else f'{100*v:.1f}'
    for name in CHANNELS:
        for method in METHODS.values():
            part = [r for r in rows if r['channel'] == name and r['method'] == method]
            mean = {key: np.mean([r[key] for r in part])
                    for key in ('coverage', 'fresh', 'stale', 'radius', 'median_radius')}
            lines.append(f"| {name} | {method} | {percent(mean['coverage'])} | "
                         f"{percent(mean['fresh'])} | {percent(mean['stale'])} | "
                         f"{mean['radius']:.2f} | {mean['median_radius']:.2f} |")
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', type=Path,
                        default=Path('data/forecasting/models/input_seed0.pt'))
    parser.add_argument('--calibration', type=int, default=3000, help='trajectories')
    parser.add_argument('--draws', type=int, default=4, help='noise redraws per trajectory')
    parser.add_argument('--test', type=int, default=12000)
    parser.add_argument('--workers', type=int, default=30)
    parser.add_argument('--output-dir', type=Path, default=Path('results/conformal'))
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    from tracking.forecasting.model import PSUTrajectron
    model = PSUTrajectron.restore(args.model, args.device)
    rows = run_benchmark(model, args.calibration, args.draws, args.test, args.workers)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir/'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    text = summary(rows)
    (args.output_dir/'summary.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()

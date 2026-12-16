"""Closed-loop benchmark: a friendly UGV plans with MPC around the forecast enemy.

The enemy and the drone are simulated first, then the friendly vehicle shuttles between
two goals, replanning at 5 Hz. It receives the enemy forecast over the relay link and
the planner keeps out of a disk whose radius comes from one of the margin methods.
We count collisions with the true enemy, which the planner never sees.

    python -m tracking.conformal.closed_loop          # -> results/closed_loop/
"""
import argparse
import csv
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from tracking.conformal.cache import load_errors
from tracking.conformal.channel import CHANNELS, COMBINED, NOMINAL_SIGMA
from tracking.conformal.margins import Margins
from tracking.conformal.rollouts import config, forecast_moments
from tracking.forecasting.dataset import DT, HISTORY, FUTURE
from tracking.planning.friendly import drive
from tracking.planning.mpc import MPCConfig, gaussian_margins
from tracking.simulation import simulate
from tracking.tracking_environment import ObstacleWorld, POLICIES
from tracking.ugv_predictor import UGVTrajectoryPredictor

SEED = 600000                  # disjoint from the calibration and benchmark seeds
DURATION = 50.0                # s of simulated enemy
START_STEP = 2*30              # friendly waits 6 s so the first packets exist (simulation steps)
START, GOALS = np.array([22., 2.]), np.array([[2., 2.], [22., 2.]])
CHANNEL_NAMES = ('nominal', 'latency 1.0 s', 'loss 50%', COMBINED)
RISK = 0.05                    # per-horizon miss probability; split over the planning steps
ENEMY_STEP = 0.2               # largest enemy move per forecast step (1 m/s * DT)
METHODS = {
    'none':         'no margin',
    'gaussian':     'Gaussian chance constraint',
    'nominal':      'calibrated at nominal',
    'recalibrated': 'recalibrated per condition',
    'fixed':        'CM-CRC',
    'scaled':       'CM-CRC, scaled',
}
SIGMAS = {NOMINAL_SIGMA: 'good', CHANNELS[COMBINED][0]: 'hard'}   # keys of the error cache


@lru_cache(maxsize=None)
def world():
    return ObstacleWorld(MPCConfig().friendly_radius+MPCConfig().margin)


def enemy_episode(job):
    """Enemy truth at 0.1 s and the estimates the drone issued every DT."""
    seed, sigma = job
    cfg = config(sigma)
    cfg = type(cfg)(**{**vars(cfg), 'duration': DURATION})
    data = simulate(POLICIES[seed % len(POLICIES)], cfg, seed)
    step = cfg.steps(DT)
    return (data['ugv_est'][::step], data['ugv_state_cov'][::step], data['ugv_true'][:, :2],
            data['obstacles'])


def forecast_origins(model, est, cov):
    """Forecast mean [T, FUTURE, 2] and spread [T, FUTURE] from every origin with a full history."""
    origins = np.arange(HISTORY, len(est))
    past = origins[:, None]+np.arange(-HISTORY, 1)
    mean, scale = forecast_moments(model, est[past].astype(np.float32), cov[past].astype(np.float32))
    pad = lambda a: np.concatenate([np.zeros((HISTORY, *a.shape[1:]), a.dtype), a])
    return pad(mean), pad(scale)


def newest_packets(seed, channel, count):
    """Index of the newest packet that has arrived at each planning step, -1 if none."""
    _, latency, loss = CHANNELS[channel]
    rng = np.random.default_rng([seed, list(CHANNELS).index(channel)])
    arrives = rng.uniform(size=count) >= loss
    arrives[:HISTORY] = False
    newest = np.full(count, -1)
    for n in range(count):
        valid = np.flatnonzero(arrives[:n-latency+1]) if n-latency >= 0 else []
        newest[n] = valid[-1] if len(valid) else -1
    return newest


class Tables:
    """Margin radii of every method, from calibration errors on one channel."""

    def __init__(self, nominal_error, error, scale, channel, steps):
        _, latency, loss = CHANNELS[channel]
        margins = Margins(nominal_error, error, scale, RISK/steps)
        k = np.arange(1, steps+1)
        h = np.arange(1, FUTURE+1)
        self.nominal = np.array([margins.nominal(i) for i in k])
        self.recalibrated = np.array([margins.recalibrated(i, latency, loss, np.random.default_rng(i))
                                      for i in k])
        self.fixed = np.array([margins.fixed(i) for i in h])
        self.ratio = np.array([margins.ratio(i) for i in h])


def beyond(value, h):
    """Extend a depth-FUTURE margin past the forecast horizon by the enemy's speed limit."""
    return value+np.maximum(h-FUTURE, 0)*ENEMY_STEP


def exclusion_for(method, tables, newest, mean, scale, est, cov, steps):
    """exclusion(n) for the planner: forecast centres and margins for the next `steps` times."""
    predictor = UGVTrajectoryPredictor(DT, 8.0, 0.3)
    cache = {}
    k = np.arange(1, steps+1)

    def exclusion(n):
        s = newest[n]
        if s < 0:
            return None
        h = n-s+k
        index = np.minimum(h, FUTURE)-1
        centre = mean[s][index]
        if method == 'gaussian':
            if s not in cache:
                cache[s] = predictor.predict(est[s], cov[s])
            means, covs = cache[s]
            clipped = np.minimum(h, len(means)-1)
            return means[clipped, :2], gaussian_margins(covs[clipped][:, :2, :2], RISK)
        if method == 'none':
            return centre, np.zeros(steps)
        if method == 'nominal':
            return centre, tables.nominal
        if method == 'recalibrated':
            return centre, tables.recalibrated
        radius = tables.fixed[index] if method == 'fixed' else tables.ratio[index]*scale[s][index]
        return centre, beyond(radius, h)
    return exclusion


def run_job(job):
    """One planner run; returns its summary and, if `trace`, the trajectories."""
    seed, channel, method, tables, mean, scale, est, cov, truth, trace = job
    newest = newest_packets(seed, channel, len(est))
    exclusion = exclusion_for(method, tables, newest, mean, scale, est, cov, MPCConfig().steps)
    out = drive(world(), truth, exclusion, START, GOALS, START_STEP)
    active = slice(START_STEP, None)
    travelled = np.linalg.norm(np.diff(out['friendly'][START_STEP:, :2], axis=0), axis=1).sum()
    solved = out['solved']
    row = dict(channel=channel, method=method, seed=seed, policy=POLICIES[seed % len(POLICIES)],
               collision=bool((out['clearance'][active] < 0).any()),
               min_clearance=float(out['clearance'][active].min()),
               goals=out['goals_reached'], distance=float(travelled),
               relaxed=float((out['share'][solved] < 1).mean()) if solved.any() else 1.0,
               covered=float(out['covered'].mean()) if len(out['covered']) else np.nan,
               solve_ms=float(1000*out['seconds'][solved].mean()) if solved.any() else 0.0)
    return (row, out) if trace else (row, None)


def channel_tables(errors, channel):
    """Margin tables of a channel from the cached calibration errors."""
    key = SIGMAS[CHANNELS[channel][0]]
    norm = lambda name: np.linalg.norm(errors[name+'_vector'], axis=-1)
    return Tables(norm('good'), norm(key), errors[key+'_scale'], channel, MPCConfig().steps)


def replay(model, errors, seed, channel, methods):
    """Re-run one episode in this process and keep the trajectories, for the animation."""
    sigma = CHANNELS[channel][0]
    est, cov, truth, obstacles = enemy_episode((seed, sigma))
    mean, scale = forecast_origins(model, est, cov)
    tables = channel_tables(errors, channel)
    runs = {m: run_job((seed, channel, m, tables, mean, scale, est, cov, truth, True))[1]
            for m in methods}
    return dict(truth=truth, obstacles=obstacles, runs=runs)


def summary(rows):
    """Markdown table by channel and method; Wilson 95% interval on the collision rate."""
    def wilson(k, n, z=1.96):
        p = k/n
        centre = (p+z*z/(2*n))/(1+z*z/n)
        half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        return 100*(centre-half), 100*(centre+half)
    lines = [f'Per-horizon risk {RISK:g}. Collision: the true enemy came within 0.6 m centre distance.',
             'Goals: goals reached in the 44 s run. Covered: share of planned enemy positions '
             'inside their circle.', '',
             '| Channel | Method | collisions (%) | 95% interval | goals | distance (m) | '
             'relaxed (%) | covered (%) |',
             '|---|---|---|---|---|---|---|---|']
    for channel in CHANNEL_NAMES:
        for method, name in METHODS.items():
            part = [r for r in rows if r['channel'] == channel and r['method'] == method]
            if not part:
                continue
            k, n = sum(r['collision'] for r in part), len(part)
            low, high = wilson(k, n)
            mean = lambda key: np.nanmean([r[key] for r in part])
            lines.append(f"| {channel} | {name} | {100*k/n:.1f} | {low:.1f}-{high:.1f} | "
                         f"{mean('goals'):.2f} | {mean('distance'):.1f} | "
                         f"{100*mean('relaxed'):.1f} | {100*mean('covered'):.1f} |")
    return '\n'.join(lines)+'\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', type=Path,
                        default=Path('data/forecasting/models/input_seed0.pt'))
    parser.add_argument('--cache', type=Path, default=Path('data/conformal/scores.npz'))
    parser.add_argument('--episodes', type=int, default=200, help='enemy trajectories')
    parser.add_argument('--channels', nargs='+', default=list(CHANNEL_NAMES), choices=list(CHANNELS))
    parser.add_argument('--methods', nargs='+', default=list(METHODS), choices=list(METHODS))
    parser.add_argument('--workers', type=int, default=30)
    parser.add_argument('--output-dir', type=Path, default=Path('results/closed_loop'))
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    from tracking.forecasting.model import PSUTrajectron
    model = PSUTrajectron.restore(args.model, args.device)
    errors = load_errors(args.cache, model, 3000, 12000, args.workers)
    seeds = range(SEED, SEED+args.episodes)
    sigmas = sorted({CHANNELS[c][0] for c in args.channels})
    rows = []
    with get_context('spawn').Pool(args.workers) as pool:
        episodes = {s: pool.map(enemy_episode, [(seed, s) for seed in seeds], chunksize=4)
                    for s in sigmas}
        print('simulated enemies', flush=True)
        forecasts = {s: [forecast_origins(model, e[0], e[1]) for e in episodes[s]] for s in sigmas}
        jobs = []
        for channel in args.channels:
            sigma = CHANNELS[channel][0]
            tables = channel_tables(errors, channel)
            for i, seed in enumerate(seeds):
                est, cov, truth, _ = episodes[sigma][i]
                mean, scale = forecasts[sigma][i]
                for method in args.methods:
                    jobs.append((seed, channel, method, tables, mean, scale, est, cov, truth, False))
        for i, (row, _) in enumerate(pool.imap_unordered(run_job, jobs, chunksize=2)):
            rows.append(row)
            if (i+1) % 100 == 0:
                print(f'{i+1}/{len(jobs)} runs', flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir/'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r['channel'], r['method'], r['seed'])))
    text = summary(rows)
    (args.output_dir/'summary.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main()

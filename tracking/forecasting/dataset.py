"""Generate estimator-in-the-loop episodes and cut them into forecasting windows.

Every history entry is the estimate and covariance that the joint factor graph
reported AT THAT TIME, so no later measurement leaks into the input. Targets are
the simulator's true future states. The estimator covariance at future times is
kept only as the reference distribution of the training loss.

    python -m tracking.forecasting.dataset            # -> data/forecasting/*.npz
"""
import argparse
from dataclasses import asdict
import json
from multiprocessing import Pool
import os
from pathlib import Path
import numpy as np
from tracking.tracking_environment import TrackingConfig, POLICIES
from tracking.simulation import simulate

DT = 0.2            # forecasting time step (s)
HISTORY = 15        # past steps besides the current one: 3 s
FUTURE = 15         # predicted steps: 3 s
WARMUP = 5.0        # no window is issued before this time (s)
STRIDE = 2          # steps between window origins: 0.4 s
TRAIN_POLICIES = ('waypoints', 'random_walk')
# Disjoint seed blocks per split.
SEED_BASE = dict(train=0, val=100000, test=200000)


def forecasting_config(**overrides):
    """Simulation settings used for forecasting data.

    acceleration_walk is raised from the report's 0.03 to 0.3 because the
    estimator covariance is badly overconfident at 0.03.
    """
    return TrackingConfig(**{'acceleration_walk': 0.3, **overrides})


def episode(job):
    """Run one simulation and keep every DT-spaced estimate, covariance and truth."""
    policy, seed, cfg = job
    step = cfg.steps(DT)
    data = simulate(policy, cfg, seed)
    return tuple(data[key][::step].astype(np.float32)
                 for key in ('ugv_est', 'ugv_state_cov', 'ugv_true'))


def generate(split, policies, episodes, cfg, workers):
    jobs = [(policy, SEED_BASE[split] + 1000*POLICIES.index(policy) + i, cfg)
            for policy in policies for i in range(episodes)]
    with Pool(workers) as pool:
        results = pool.map(episode, jobs, chunksize=1)
    arrays = {name: np.stack(part) for name, part in zip(('est', 'cov', 'true'), zip(*results))}
    return dict(**arrays,
                policy=np.array([j[0] for j in jobs]),
                seed=np.array([j[1] for j in jobs]),
                dt=DT, config=json.dumps(asdict(cfg)))


def windows(data, stride=STRIDE, policy=None):
    """Cut episodes into windows.

    Returns arrays with N windows:
      hist      [N, HISTORY+1, 6]     estimated [p, v, a], oldest first
      hist_cov  [N, HISTORY+1, 6, 6]  covariance issued with each estimate
      fut_pos   [N, FUTURE, 2]        true future position
      fut_vel   [N, FUTURE, 2]        true future velocity
      fut_cov   [N, FUTURE, 2, 2]     estimator position covariance at future times
    """
    dt = float(data['dt'])
    length = data['est'].shape[1]
    first = max(HISTORY, int(round(WARMUP/dt)))
    origins = np.arange(first, length - FUTURE, stride)
    if not len(origins):
        raise ValueError('Episodes are too short for one window')
    selected = np.arange(len(data['est']))
    if policy is not None:
        selected = selected[data['policy'] == policy]
    past = origins[:, None] + np.arange(-HISTORY, 1)
    future = origins[:, None] + np.arange(1, FUTURE+1)

    def cut(array, index):
        part = array[selected][:, index]
        return part.reshape((-1,) + part.shape[2:])

    return dict(hist=cut(data['est'], past), hist_cov=cut(data['cov'], past),
                fut_pos=cut(data['true'], future)[..., :2],
                fut_vel=cut(data['true'], future)[..., 2:4],
                fut_cov=cut(data['cov'], future)[..., :2, :2])


def load(path):
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output-dir', type=Path, default=Path('data/forecasting'))
    parser.add_argument('--train-episodes', type=int, default=600, help='per training policy')
    parser.add_argument('--val-episodes', type=int, default=50, help='per training policy')
    parser.add_argument('--test-episodes', type=int, default=100, help='per policy, all four')
    parser.add_argument('--duration', type=float, default=80.)
    parser.add_argument('--acceleration-walk', type=float, default=0.3)
    parser.add_argument('--gps-hz', type=float, default=1.)
    parser.add_argument('--gps-sigma', type=float, default=0.2)
    parser.add_argument('--vision-hz', type=float, default=1.)
    parser.add_argument('--splits', nargs='+', choices=tuple(SEED_BASE), default=list(SEED_BASE))
    parser.add_argument('--workers', type=int, default=os.cpu_count())
    args = parser.parse_args()
    if max(args.train_episodes, args.val_episodes, args.test_episodes) > 1000:
        parser.error('At most 1000 episodes per policy and split (seed blocks)')
    cfg = forecasting_config(duration=args.duration, acceleration_walk=args.acceleration_walk,
                             gps_hz=args.gps_hz, gps_sigma=args.gps_sigma,
                             vision_hz=args.vision_hz)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plan = dict(train=(TRAIN_POLICIES, args.train_episodes),
                val=(TRAIN_POLICIES, args.val_episodes),
                test=(POLICIES, args.test_episodes))
    for split in args.splits:
        policies, count = plan[split]
        data = generate(split, policies, count, cfg, args.workers)
        np.savez(args.output_dir/f'{split}.npz', **data)
        print(f"{split}: {len(data['est'])} episodes, "
              f"{len(windows(data)['hist'])} windows", flush=True)


if __name__ == '__main__':
    main()

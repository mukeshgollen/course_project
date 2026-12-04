"""Friendly ground robot avoiding an observed enemy with chance-constrained MPC."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from tracking.chance_mpc import ChanceConstrainedMPC, MPCConfig
from tracking.tracking_environment import TrackingConfig, ObstacleWorld, POLICIES
from tracking.ugv_predictor import UGVTrajectoryPredictor
from tracking.run_tracking_environment import simulate, draw_world


def path_reference(position, route, count, dt, speed):
    """Sample the static global route ahead of the current friendly position."""
    points = [np.asarray(position).copy()]+[np.asarray(x) for x in route]
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.r_[0., np.cumsum(lengths)]
    distance = np.minimum(np.arange(1, count+1)*dt*speed, cumulative[-1])
    return np.column_stack([np.interp(distance, cumulative, np.array(points)[:, j]) for j in range(2)])


def run(policy='periodic', duration=80., seed=7, risk=0.05):
    cfg = TrackingConfig(duration=duration)
    mcfg = MPCConfig(horizon_risk=risk)
    predictor = UGVTrajectoryPredictor(mcfg.dt, mcfg.steps*mcfg.dt, cfg.acceleration_walk)
    # Causal replay is valid here because the enemy policy/drone do not react
    # to the friendly robot. At iteration k only forecast[k] is exposed to MPC.
    data = simulate(policy, cfg, seed, predictor=predictor)
    world = ObstacleWorld(mcfg.friendly_radius+mcfg.margin)
    controller = ChanceConstrainedMPC(mcfg)
    n = len(data['time'])
    friendly = np.zeros((n, 4))
    friendly[0, :2] = [22., 2.]
    goal = np.array([2., 2.])
    route = world.route(friendly[0, :2], goal)
    plans = np.zeros((n, mcfg.steps, 2))
    feasible, timings = np.zeros(n, bool), np.zeros(n)
    risk_radii = np.zeros((n, mcfg.steps))
    stop = np.zeros(n, bool)
    velocity = np.zeros(2)
    replan_every = cfg.steps(mcfg.dt)
    result = None
    for k in range(n):
        p = friendly[k, :2]
        while route and np.linalg.norm(route[0]-p) < 0.4:
            route.pop(0)
        if not route:
            route = [goal]
        if k % replan_every == 0:
            # Recompute a map-feasible route from the actual current location.
            route = world.route(p, goal)
            reference = path_reference(p, route, mcfg.steps, mcfg.dt, 0.8)
            result = controller.solve(p, reference, data['prediction_mean'][k, 1:, :2],
                    data['prediction_cov'][k, 1:, :2, :2], data['obstacles'], world.size)
            velocity = result['velocity'].copy()
            timings[k] = result['solve_seconds']
        plans[k], feasible[k], risk_radii[k] = result['plan'], result['feasible'], result['enemy_radii']
        # Swept static check of the applied segment; stopping is a fallback,
        # not a guarantee against an approaching enemy.
        if not world.segment_free(p, p+cfg.dt*velocity):
            velocity[:] = 0
            stop[k] = True
        friendly[k, 2:] = velocity
        if k+1 < n:
            friendly[k+1, :2] = p+cfg.dt*velocity
    separation = np.linalg.norm(friendly[:, :2]-data['ugv_true'][:, :2], axis=1)
    clearance = separation-mcfg.friendly_radius-mcfg.enemy_radius
    # Continuous sampled-segment collision audit (linear relative interpolation).
    rel = friendly[:, :2]-data['ugv_true'][:, :2]
    delta = np.diff(rel, axis=0)
    fractions = np.clip(-np.sum(rel[:-1]*delta, axis=1)/np.maximum(np.sum(delta**2, axis=1), 1e-15), 0, 1)
    swept_clearance = np.linalg.norm(rel[:-1]+fractions[:, None]*delta, axis=1)-mcfg.friendly_radius-mcfg.enemy_radius
    distance_to_goal = np.linalg.norm(friendly[:, :2]-goal, axis=1)
    data.update(friendly_true=friendly, friendly_goal=goal, friendly_plan=plans,
                mpc_feasible=feasible, mpc_solve_seconds=timings, mpc_enemy_radii=risk_radii,
                mpc_static_stop=stop, friendly_clearance=clearance,
                mpc_config=np.array(json.dumps(asdict(mcfg))))
    summary = dict(policy=policy, horizon_risk=risk, min_enemy_clearance_m=float(swept_clearance.min()),
        collision=bool(np.any(swept_clearance < 0)), reached_goal=bool(distance_to_goal.min()<0.4),
        final_goal_distance_m=float(distance_to_goal[-1]),
        infeasible_replans=int(np.sum(~feasible[::replan_every])),
        mean_solve_ms=float(timings[::replan_every].mean()*1000),
        max_solve_ms=float(timings.max()*1000))
    return data, summary


def plot(data, output):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    draw_world(axes[0], data)
    for name, color in [('ugv', 'tab:orange'), ('drone', 'tab:blue'), ('friendly', 'tab:green')]:
        points = data[name+'_true'][:, :2]
        axes[0].plot(*points.T, color=color, label=name)
        axes[0].scatter(*points[0], color=color, marker='o')
    axes[0].scatter(*data['friendly_goal'], color='green', marker='*', s=180, label='Friendly goal')
    axes[0].set_title('Chance-constrained MPC: true trajectories')
    axes[0].legend()
    axes[1].plot(data['time'], data['friendly_clearance'], label='True enemy surface clearance')
    axes[1].axhline(0, color='red', ls='--', label='Collision threshold')
    infeasible = ~data['mpc_feasible']
    axes[1].scatter(data['time'][infeasible], data['friendly_clearance'][infeasible], s=8, color='red', label='MPC infeasible')
    axes[1].set(xlabel='Time (s)', ylabel='Clearance (m)', title='Actual separation (evaluation only)')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', choices=POLICIES, default='periodic')
    parser.add_argument('--duration', type=float, default=80.)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--risk', type=float, default=0.05)
    parser.add_argument('--output-dir', type=Path, default=Path('results/friendly_mpc'))
    parser.add_argument('--no-show', action='store_true')
    parser.add_argument('--mp4', action='store_true')
    args = parser.parse_args()
    import matplotlib
    if args.no_show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data, summary = run(args.policy, args.duration, args.seed, args.risk)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base = args.output_dir/args.policy
    np.savez_compressed(base.with_suffix('.npz'), **data)
    base.with_suffix('.json').write_text(json.dumps(summary, indent=2)+'\n')
    plot(data, base.with_suffix('.png'))
    print(json.dumps(summary, indent=2), flush=True)
    if args.mp4:
        from tracking.animate_predictions import render
        render(base.with_suffix('.npz'), base.with_suffix('.mp4'))
    if not args.no_show:
        plt.show()
    plt.close('all')


if __name__ == '__main__':
    main()

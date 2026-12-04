"""Evaluate causal UGV forecasts against later truth in the obstacle world."""
import argparse
import csv
from pathlib import Path
import numpy as np
from tracking.tracking_environment import TrackingConfig, POLICIES
from tracking.run_tracking_environment import simulate, draw_world, ellipse_geometry
from tracking.ugv_predictor import UGVTrajectoryPredictor


def evaluate(data, warmup=5.):
    dt = data['time'][1]-data['time'][0]
    offsets = np.rint(data['prediction_times']/dt).astype(int)
    # Use identical forecast origins for every horizon: no truncated futures.
    origins = np.flatnonzero((data['time'] >= warmup) &
                            (np.arange(len(data['time']))+offsets[-1] < len(data['time'])))
    if not len(origins):
        raise ValueError('Simulation must exceed warmup plus prediction horizon')
    target = data['ugv_true'][origins[:, None]+offsets, :2]
    error = data['prediction_mean'][origins, :, :2]-target
    distance = np.linalg.norm(error, axis=2)
    cov = data['prediction_cov'][origins, :, :2, :2]
    mahalanobis = np.einsum('...i,...i->...', error, np.linalg.solve(cov, error[..., None])[..., 0])
    return dict(origins=origins, rmse=np.sqrt(np.mean(distance**2, axis=0)),
                mean_error=np.mean(distance, axis=0),
                coverage=np.mean(mahalanobis <= 5.991464547107979, axis=0),
                ade=float(np.mean(distance[:, 1:])),
                fde=float(np.mean(distance[:, -1])))


def plot_predictions(data, metrics, output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    origins = metrics['origins']
    # Fixed, evenly spaced examples, not selected by forecast quality.
    selected = origins[np.linspace(0, len(origins)-1, 4, dtype=int)]
    delta = data['time'][1]-data['time'][0]
    offsets = np.rint(data['prediction_times']/delta).astype(int)
    for ax, k in zip(axes.flat[:4], selected):
        draw_world(ax, data)
        future = data['ugv_true'][k+offsets, :2]
        predicted = data['prediction_mean'][k, :, :2]
        ax.plot(*data['ugv_true'][:k+1, :2].T, color='gray', alpha=0.4, label='Past truth (evaluation)')
        ax.plot(*future.T, color='black', lw=2, label='Actual future')
        ax.plot(*predicted.T, '--', color='tab:orange', lw=2, label='Predicted future')
        ax.scatter(*predicted[0], color='tab:orange', s=25, label='Current estimate')
        stride = max(1, int(round(1./(data['prediction_times'][1]-data['prediction_times'][0]))))
        indices = sorted(set(range(0, len(predicted), stride)) | {len(predicted)-1})
        for i, j in enumerate(indices):
            width, height, angle = ellipse_geometry(data['prediction_cov'][k, j, :2, :2])
            ax.add_patch(Ellipse(predicted[j], width, height, angle=angle,
                         facecolor='tab:orange', edgecolor='tab:orange', alpha=0.2,
                         label='95% predicted position' if i == 0 else None))
        # Include forecasts outside map limits; do not hide poor predictions.
        points = np.vstack([future, predicted])
        ax.set_xlim(min(0, points[:, 0].min()-1), max(24, points[:, 0].max()+1))
        ax.set_ylim(min(0, points[:, 1].min()-1), max(24, points[:, 1].max()+1))
        ax.set_title(f"Forecast issued at t={data['time'][k]:.1f} s")
        ax.legend(fontsize=7)
    axes[1, 1].plot(data['prediction_times'], metrics['rmse'])
    axes[1, 1].set(xlabel='Prediction horizon (s)', ylabel='Position RMSE (m)', title='Error versus forecast horizon')
    axes[1, 2].plot(data['prediction_times'], metrics['coverage']*100, label='Observed coverage')
    axes[1, 2].axhline(95, color='black', ls='--', label='Nominal 95%')
    axes[1, 2].set(xlabel='Prediction horizon (s)', ylabel='Coverage (%)', ylim=(0, 101), title='Truth inside prediction ellipse')
    axes[1, 2].legend()
    for ax in axes.flat[4:]:
        ax.grid(alpha=0.3)
    fig.suptitle(f"{str(data['policy'])}: causal acceleration-random-walk prediction | "
                 f"ADE={metrics['ade']:.2f} m, FDE={metrics['fde']:.2f} m")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', choices=(*POLICIES, 'all'), default='all')
    parser.add_argument('--duration', type=float, default=80.)
    parser.add_argument('--horizon', type=float, default=3.)
    parser.add_argument('--prediction-dt', type=float, default=0.1)
    parser.add_argument('--warmup', type=float, default=5.)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--output-dir', type=Path, default=Path('results/predictions'))
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    cfg = TrackingConfig(duration=args.duration)
    cfg.steps(args.prediction_dt)  # align forecasts with simulation timestamps
    if args.warmup < 0 or not np.isfinite(args.warmup) or args.duration <= args.warmup+args.horizon:
        parser.error('Require duration > warmup + horizon and warmup >= 0')
    predictor = UGVTrajectoryPredictor(args.prediction_dt, args.horizon, cfg.acceleration_walk)
    import matplotlib
    if args.no_show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    args.output_dir.mkdir(parents=True, exist_ok=True)
    policies = POLICIES if args.policy == 'all' else (args.policy,)
    rows, results = [], []
    for policy in policies:
        data = simulate(policy, cfg, args.seed, predictor=predictor)
        metrics = evaluate(data, args.warmup)
        np.savez_compressed(args.output_dir/f'{policy}.npz', **data,
                            evaluation_origins=metrics['origins'], warmup=args.warmup)
        fig = plot_predictions(data, metrics, args.output_dir/f'{policy}.png')
        if args.no_show:
            plt.close(fig)
        for j, horizon in enumerate(predictor.times):
            rows.append(dict(policy=policy, horizon_s=horizon, rmse_m=metrics['rmse'][j],
                             mean_error_m=metrics['mean_error'][j], coverage_95=metrics['coverage'][j],
                             forecast_count=len(metrics['origins'])))
        print(f"{policy}: ADE={metrics['ade']:.3f} m, FDE={metrics['fde']:.3f} m, "
              f"{args.horizon:g}s RMSE={metrics['rmse'][-1]:.3f} m, "
              f"95% coverage={100*metrics['coverage'][-1]:.1f}%", flush=True)
        results.append((policy, metrics))
    with (args.output_dir/'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for policy, metrics in results:
        axes[0].plot(predictor.times, metrics['rmse'], label=policy)
        axes[1].plot(predictor.times, 100*metrics['coverage'], label=policy)
    axes[0].set(xlabel='Prediction horizon (s)', ylabel='Position RMSE (m)')
    axes[1].set(xlabel='Prediction horizon (s)', ylabel='95% ellipse coverage (%)', ylim=(0, 101))
    axes[1].axhline(95, color='black', ls='--')
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir/'summary.png', dpi=160)
    if not args.no_show:
        plt.show()
    plt.close('all')


if __name__ == '__main__':
    main()

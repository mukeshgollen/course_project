"""Simulate planar IMU/GPS data and plot standalone drone estimation."""
import argparse
from pathlib import Path
import numpy as np
from tracking.drone_estimator import DroneEstimator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=60.0, help='seconds')
    parser.add_argument('--dt', type=float, default=0.1, help='IMU interval in seconds')
    parser.add_argument('--gps-every', type=int, default=10, help='IMU intervals per GPS update')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--output', type=Path, default=Path('results/estimation/drone_estimation.png'))
    parser.add_argument('--no-show', action='store_true', help='save without opening a window')
    args = parser.parse_args()
    if args.dt <= 0 or args.duration < args.dt or args.gps_every < 1:
        parser.error('Require duration >= dt > 0 and gps-every >= 1')
    import matplotlib
    if args.no_show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(args.seed)
    dt = args.dt
    time = np.arange(int(args.duration / dt) + 1) * dt
    truth = np.zeros((len(time), 6))
    truth[0, 4:] = [0.15, -0.1]
    gps = np.full((len(time), 2), np.nan)
    gps[0] = truth[0, :2] + rng.normal(0, 0.3, 2)
    est = DroneEstimator(gps[0], dt=dt)
    estimates = np.zeros_like(truth)
    estimates[0] = est.x
    for k in range(1, len(time)):
        t = time[k - 1]
        acceleration = np.array([0.25 * np.cos(0.2 * t), 0.2 * np.sin(0.15 * t)])
        p, v, bias = truth[k - 1, :2], truth[k - 1, 2:4], truth[k - 1, 4:]
        truth[k, :2] = p + dt * v + 0.5 * dt**2 * acceleration
        truth[k, 2:4] = v + dt * acceleration
        truth[k, 4:] = bias + rng.normal(0, 0.005 * np.sqrt(dt), 2)
        imu = acceleration + bias + rng.normal(0, 0.1, 2)
        measurement = None
        if k % args.gps_every == 0:
            gps[k] = truth[k, :2] + rng.normal(0, 0.3, 2)
            measurement = gps[k]
        estimates[k] = est.step(imu, measurement)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    ax = axes[0, 0]
    ax.plot(*truth[:, :2].T, label='True trajectory', color='black')
    ax.plot(*estimates[:, :2].T, label='GPS + IMU estimate', color='tab:blue')
    ax.scatter(*gps.T, label='GPS measurements', s=12, alpha=0.5, color='tab:orange')
    ax.set(xlabel='World x (m)', ylabel='World y (m)', title='2D position')
    ax.axis('equal')
    error = np.linalg.norm(estimates[:, :2] - truth[:, :2], axis=1)
    axes[0, 1].plot(time, error, label='Position error norm')
    axes[0, 1].set(xlabel='Time (s)', ylabel='Error (m)', title='Online position error')
    for j, color in enumerate(['tab:blue', 'tab:orange']):
        name = ['x', 'y'][j]
        axes[1, 0].plot(time, truth[:, 2+j], '--', color=color, label=f'True v_{name}')
        axes[1, 0].plot(time, estimates[:, 2+j], color=color, label=f'Estimated v_{name}')
        axes[1, 1].plot(time, truth[:, 4+j], '--', color=color, label=f'True bias_{name}')
        axes[1, 1].plot(time, estimates[:, 4+j], color=color, label=f'Estimated bias_{name}')
    axes[1, 0].set(xlabel='Time (s)', ylabel='Velocity (m/s)', title='Horizontal velocity')
    axes[1, 1].set(xlabel='Time (s)', ylabel='Bias (m/s²)', title='Accelerometer bias')
    for ax in axes.flat:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(f'Planar GTSAM estimation: IMU {1/dt:g} Hz, GPS {1/(dt*args.gps_every):g} Hz')
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    print(f'Position RMSE: {np.sqrt(np.mean(error**2)):.3f} m')
    print(f'Saved plot: {args.output.resolve()}')
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == '__main__':
    main()

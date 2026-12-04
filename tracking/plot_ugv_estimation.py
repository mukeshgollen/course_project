"""Standalone joint drone/UGV estimation demo; no controller or simulator changes."""
import argparse
from pathlib import Path
import numpy as np
from tracking.ugv_estimator import UGVEstimator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-show', action='store_true')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--output', type=Path, default=Path('results/estimation/ugv_estimation.png'))
    args = parser.parse_args()
    import matplotlib
    if args.no_show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(args.seed)
    dt, n = 0.1, 601
    time = np.arange(n) * dt
    drone = np.zeros(4)
    bias = np.array([0.15, -0.1])
    truth = np.zeros((n, 6))
    truth[0] = [5., -2., 0.5, 0.2, 0., 0.]
    gps = drone[:2] + rng.normal(0, 0.3, 2)
    vision = truth[0, :2] - drone[:2] + rng.normal(0, 0.1, 2)
    est = UGVEstimator(gps, vision, acceleration_walk=0.03)
    states, std = np.zeros_like(truth), np.zeros_like(truth)
    states[0], std[0] = est.ugv, np.sqrt(np.diag(est.ugv_covariance))
    for k in range(1, n):
        a_d = np.array([0.15*np.cos(time[k-1]*0.2), 0.1*np.sin(time[k-1]*0.15)])
        drone[:2] += dt*drone[2:] + 0.5*dt**2*a_d
        drone[2:] += dt*a_d
        # Sample the same integrated white-jerk model used by the estimator.
        truth[k] = est.Fg @ truth[k-1] + rng.multivariate_normal(np.zeros(6), est.Qg)
        imu = a_d + bias + rng.normal(0, 0.1, 2)
        bias += rng.normal(0, 0.005*np.sqrt(dt), 2)
        gps = drone[:2] + rng.normal(0, 0.3, 2) if k % 10 == 0 else None
        # Include a 5-second vision outage to demonstrate prediction uncertainty.
        vision = (truth[k, :2] - drone[:2] + rng.normal(0, 0.1, 2)
                  if not 250 <= k < 300 else None)
        states[k] = est.step(imu, gps, vision)
        std[k] = np.sqrt(np.diag(est.ugv_covariance))

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    ax = axes[0, 0]
    ax.plot(*truth[:, :2].T, color='black', label='True UGV')
    ax.plot(*states[:, :2].T, label='Global UGV estimate')
    ax.set(xlabel='World x (m)', ylabel='World y (m)', title='UGV trajectory')
    ax.axis('equal')
    for ax, start, title, units in [
        (axes[0, 1], 0, 'Global position error and ±2σ', 'm'),
        (axes[1, 0], 2, 'Global velocity and ±2σ', 'm/s'),
        (axes[1, 1], 4, 'Global acceleration and ±2σ', 'm/s²')]:
        for j, color in enumerate(['tab:blue', 'tab:orange']):
            i, name = start+j, ['x', 'y'][j]
            center = states[:, i] - truth[:, i] if start == 0 else states[:, i]
            ax.plot(time, center, color=color, label=f'Estimated {name}' if start else f'{name} error')
            ax.fill_between(time, center-2*std[:, i], center+2*std[:, i], color=color, alpha=0.15)
            if start:
                ax.plot(time, truth[:, i], '--', color=color, label=f'True {name}')
        if not start:
            ax.axhline(0, color='black', lw=0.8)
        ax.axvspan(25, 30, color='gray', alpha=0.15, label='Vision outage')
        ax.set(xlabel='Time (s)', ylabel=units, title=title)
    for ax in axes.flat:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle('Joint GTSAM estimation: 2D aligned body/world axes; online marginal uncertainty')
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    for start, name in [(0, 'Position'), (2, 'Velocity'), (4, 'Acceleration')]:
        error = states[:, start:start+2] - truth[:, start:start+2]
        print(f'{name} vector RMSE: {np.sqrt(np.mean(np.sum(error**2, axis=1))):.3f}')
    print(f'Saved plot: {args.output.resolve()}')
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == '__main__':
    main()

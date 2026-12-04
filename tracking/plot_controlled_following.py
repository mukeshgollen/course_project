"""Closed-loop drone following using only online GTSAM estimates."""
import argparse
from pathlib import Path
import numpy as np
from tracking.ugv_estimator import UGVEstimator
from tracking.drone_controller import DroneController


def simulate(seed=7):
    """Unknown-to-controller UGV path; measurements feed estimation and control."""
    rng = np.random.default_rng(seed)
    dt = 0.1
    vision_every = 10  # 1 Hz at dt=0.1 s
    time = np.arange(8001) * dt
    omega = 2 * np.pi / 60
    phase = omega * time
    ugv_true = np.column_stack([
        8*np.sin(phase), 4*np.sin(2*phase),
        8*omega*np.cos(phase), 8*omega*np.cos(2*phase),
        -8*omega**2*np.sin(phase), -16*omega**2*np.sin(2*phase)])
    drone_true = np.zeros((len(time), 6))  # p, v, accelerometer bias
    drone_true[0, :2] = ugv_true[0, :2]
    controller = DroneController()
    commands = np.zeros((len(time)-1, 2))
    gps_sigma = 0.2  # GPS position standard deviation (m)
    imu_sigma = 1e-2  # IMU acceleration standard deviation (m/s²)
    vision_sigma = 0.1  # variance 1e-8 m²
    bias_sigma = 1e-6
    drone_true[0, 4:] = rng.normal(0, bias_sigma, 2)
    gps = np.full((len(time), 2), np.nan)
    gps[0] = drone_true[0, :2] + rng.normal(0, gps_sigma, 2)
    vision = ugv_true[0, :2] - drone_true[0, :2] + rng.normal(0, vision_sigma, 2)
    est = UGVEstimator(gps[0], vision, dt=dt, acceleration_walk=0.03,
                       vision_sigma=vision_sigma,
                       gps_sigma=gps_sigma, imu_sigma=imu_sigma,
                       bias_sigma=bias_sigma, bias_walk=bias_sigma)
    ugv_est = np.zeros_like(ugv_true)
    drone_est = np.zeros_like(drone_true)
    imu_samples = np.zeros((len(time)-1, 2))
    vision_samples = np.full((len(time), 2), np.nan)
    vision_samples[0] = vision
    ugv_est[0], drone_est[0] = est.ugv, est.x
    for k in range(1, len(time)):
        # Command at t[k-1] uses only estimates available at that time.
        a = controller.command(est.position, est.velocity, est.ugv[:2],
                               est.ugv[2:4], est.ugv[4:])
        commands[k-1] = a
        # Ideal acceleration execution, without adding a new noise source.
        drone_true[k, :2] = (drone_true[k-1, :2] + dt*drone_true[k-1, 2:4]
                             + 0.5*dt**2*a)
        drone_true[k, 2:4] = drone_true[k-1, 2:4] + dt*a
        bias = drone_true[k-1, 4:]
        drone_true[k, 4:] = bias + rng.normal(0, bias_sigma*np.sqrt(dt), 2)
        imu = a + bias + rng.normal(0, imu_sigma, 2)
        imu_samples[k-1] = imu
        measurement = None
        if k % 10 == 0:
            gps[k] = drone_true[k, :2] + rng.normal(0, gps_sigma, 2)
            measurement = gps[k]
        vision = None
        if k % vision_every == 0:
            vision = ugv_true[k, :2] - drone_true[k, :2] + rng.normal(0, vision_sigma, 2)
            vision_samples[k] = vision
        ugv_est[k] = est.step(imu, measurement, vision)
        drone_est[k] = est.x
    return dict(time=time, ugv_true=ugv_true, ugv_est=ugv_est,
                drone_true=drone_true, drone_est=drone_est, gps=gps,
                imu=imu_samples, vision=vision_samples, commands=commands)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--no-show', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('results/following/controlled_following.png'))
    args = parser.parse_args()
    import matplotlib
    if args.no_show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data = simulate(args.seed)
    t = data['time']
    gt, ge = data['ugv_true'], data['ugv_est']
    dt, de = data['drone_true'], data['drone_est']
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, truth, estimate, name, color in [
        (axes[0, 0], gt, ge, 'UGV', 'tab:orange'),
        (axes[0, 1], dt, de, 'Drone', 'tab:blue')]:
        ax.plot(*truth[:, :2].T, color='black', lw=2, label=f'True {name}')
        ax.plot(*estimate[:, :2].T, '--', color=color, lw=1.4, label=f'Estimated {name}')
        ax.scatter(*truth[0, :2], marker='o', color='green', label='True start', zorder=5)
        ax.scatter(*truth[-1, :2], marker='x', color='red', label='True end', zorder=5)
        ax.set(title=f'{name}: true and estimated path')
    ax = axes[1, 0]
    ax.plot(*gt[:, :2].T, color='tab:orange', lw=2, label='UGV true')
    ax.plot(*dt[:, :2].T, color='tab:blue', lw=1.5, label='Drone true')
    ax.set(title='True UGV and controlled drone paths')
    for ax in [axes[0, 0], axes[0, 1], axes[1, 0]]:
        ax.set(xlabel='World x (m)', ylabel='World y (m)', xlim=(-10, 10), ylim=(-6, 6))
        ax.set_aspect('equal', adjustable='box')
    tracking = np.linalg.norm(gt[:, :2] - dt[:, :2], axis=1)
    ugv_error = np.linalg.norm(gt[:, :2] - ge[:, :2], axis=1)
    drone_error = np.linalg.norm(dt[:, :2] - de[:, :2], axis=1)
    ax = axes[1, 1]
    ax.plot(t, tracking, color='tab:green', label='True drone–UGV separation')
    ax.plot(t, ugv_error, color='tab:orange', label='UGV estimation error')
    ax.plot(t, drone_error, color='tab:blue', label='Drone estimation error')
    ax.set(xlabel='Time (s)', ylabel='Distance (m)', title='Following and estimation errors')
    for ax in axes.flat:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle('Drone following using estimated states only\n2D aligned axes · GPS/IMU σ=10⁻⁴ · vision σ=10⁻⁴ m')
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170)
    np.savez(args.output.with_suffix('.npz'), **data)
    accel_fig, accel_axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for j, ax in enumerate(accel_axes):
        name = ['x', 'y'][j]
        ax.plot(t, gt[:, 4+j], color='black', lw=2, label='Given (true) acceleration')
        ax.plot(t, ge[:, 4+j], color='tab:orange', lw=1.3, label='GTSAM estimate')
        ax.set(ylabel=f'a_{name} (m/s²)', title=f'UGV {name}-axis acceleration')
        ax.grid(alpha=0.25)
        ax.legend()
    accel_axes[-1].set_xlabel('Time (s)')
    accel_fig.suptitle('Prescribed UGV acceleration versus online estimate')
    accel_fig.tight_layout()
    accel_output = args.output.with_name(args.output.stem + '_acceleration.png')
    accel_fig.savefig(accel_output, dpi=170)
    print(f'Saved acceleration plot: {accel_output}')

    for name, error in [('UGV position', ugv_error), ('Drone position', drone_error),
                        ('Following after 10 s', tracking[t >= 10])]:
        print(f'{name} RMSE: {np.sqrt(np.mean(error**2)):.3f} m')
    print(f'Saved plot and data: {args.output}, {args.output.with_suffix(".npz")}')
    if not args.no_show:
        plt.show()
    plt.close(fig)
    plt.close(accel_fig)


if __name__ == '__main__':
    main()

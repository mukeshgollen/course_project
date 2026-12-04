"""Run obstacle-world enemy policies with joint estimation and drone following."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from tracking.tracking_environment import TrackingConfig, ObstacleWorld, EnemyMotion, POLICIES
from tracking.ugv_estimator import UGVEstimator
from tracking.drone_controller import DroneController


def simulate(policy, cfg=None, seed=7, predictor=None):
    cfg = cfg or TrackingConfig()
    world = ObstacleWorld(cfg.ugv_radius)
    enemy = EnemyMotion(world, cfg, policy, seed)
    # Sensor RNG is independent of random policy decisions.
    rng = np.random.default_rng(seed+10000)
    n = cfg.steps(cfg.duration)+1
    time = np.arange(n)*cfg.dt
    ground, drone = np.zeros((n, 6)), np.zeros((n, 6))
    ground[0] = enemy.state
    drone[0, :2] = ground[0, :2]
    drone[0, 4:] = rng.normal(0, cfg.initial_bias_sigma, 2)
    gps, vision = np.full((n, 2), np.nan), np.full((n, 2), np.nan)
    gps[0] = drone[0, :2]+rng.normal(0, cfg.gps_sigma, 2)
    vision[0] = ground[0, :2]-drone[0, :2]+rng.normal(0, cfg.vision_sigma, 2)
    estimator = UGVEstimator(gps[0], vision[0], dt=cfg.dt,
        gps_sigma=cfg.gps_sigma, imu_sigma=cfg.imu_sigma,
        vision_sigma=cfg.vision_sigma, bias_sigma=cfg.initial_bias_sigma,
        bias_walk=cfg.bias_walk, acceleration_walk=cfg.acceleration_walk)
    controller = DroneController()
    ugv_est, drone_est = np.zeros_like(ground), np.zeros_like(drone)
    ugv_est[0], drone_est[0] = estimator.ugv, estimator.x
    ugv_cov = np.zeros((n, 2, 2))
    drone_cov = np.zeros((n, 2, 2))
    ugv_cov[0] = estimator.ugv_covariance[:2, :2]
    drone_cov[0] = estimator.covariance[:2, :2]
    forecasts = {}
    if predictor is not None:
        forecasts = dict(prediction_times=predictor.times.copy(),
                         prediction_mean=np.empty((n, len(predictor.times), 6)),
                         prediction_cov=np.empty((n, len(predictor.times), 6, 6)))
        forecasts['prediction_mean'][0], forecasts['prediction_cov'][0] = predictor.predict(
            estimator.ugv, estimator.ugv_covariance)
    commands, imu = np.zeros((n-1, 2)), np.zeros((n-1, 2))
    for k in range(1, n):
        # Neither policy, obstacle route nor ground truth enters this controller.
        a = controller.command(estimator.position, estimator.velocity,
                               estimator.ugv[:2], estimator.ugv[2:4], estimator.ugv[4:])
        commands[k-1] = a
        ground[k] = enemy.step()
        drone[k, :2] = drone[k-1, :2]+cfg.dt*drone[k-1, 2:4]+0.5*cfg.dt**2*a
        drone[k, 2:4] = drone[k-1, 2:4]+cfg.dt*a
        bias = drone[k-1, 4:]
        drone[k, 4:] = bias+rng.normal(0, cfg.bias_walk*np.sqrt(cfg.dt), 2)
        imu[k-1] = a+bias+rng.normal(0, cfg.imu_sigma, 2)
        gps_sample, vision_sample = None, None
        if k % cfg.every(cfg.gps_hz) == 0:
            gps[k] = drone[k, :2]+rng.normal(0, cfg.gps_sigma, 2)
            gps_sample = gps[k]
        if k % cfg.every(cfg.vision_hz) == 0:
            vision[k] = ground[k, :2]-drone[k, :2]+rng.normal(0, cfg.vision_sigma, 2)
            vision_sample = vision[k]
        ugv_est[k] = estimator.step(imu[k-1], gps_sample, vision_sample)
        drone_est[k] = estimator.x
        ugv_cov[k] = estimator.ugv_covariance[:2, :2]
        drone_cov[k] = estimator.covariance[:2, :2]
        if predictor is not None:
            # Record the forecast NOW, before any subsequent true states or
            # measurements exist. Forecasts are not revised retrospectively.
            forecasts['prediction_mean'][k], forecasts['prediction_cov'][k] = predictor.predict(
                estimator.ugv, estimator.ugv_covariance)
    return dict(time=time, ugv_true=ground, drone_true=drone,
                ugv_est=ugv_est, drone_est=drone_est, gps=gps, vision=vision,
                ugv_position_cov=ugv_cov, drone_position_cov=drone_cov,
                imu=imu, commands=commands, obstacles=world.obstacles,
                policy=np.array(policy), config=np.array(json.dumps(asdict(cfg))), **forecasts)


def draw_world(ax, data):
    from matplotlib.patches import Circle
    for i, (x, y, r) in enumerate(data['obstacles']):
        ax.add_patch(Circle((x, y), r, facecolor='slategray', edgecolor='black', alpha=0.5,
                            label='Ground obstacles' if i == 0 else None))
    ax.set(xlim=(0, 24), ylim=(0, 24), xlabel='World x (m)', ylabel='World y (m)')
    ax.set_aspect('equal')
    ax.grid(alpha=0.2)


def ellipse_geometry(covariance):
    """Full axis lengths and angle for a 95% 2D Gaussian confidence ellipse."""
    covariance = 0.5 * (covariance + covariance.T)
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    values, vectors = np.maximum(values[order], 0), vectors[:, order]
    # Chi-squared quantile for two dimensions, probability 0.95.
    lengths = 2 * np.sqrt(5.991464547107979 * values)
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    return lengths[0], lengths[1], angle


def add_uncertainty(ax, data, name, color):
    """Sparse true-scale ellipses using online position marginals."""
    from matplotlib.patches import Ellipse
    # Draw a bubble every second, including the initial estimate.
    stride = max(1, int(round(1.0 / (data['time'][1]-data['time'][0]))))
    for i, k in enumerate(range(0, len(data['time']), stride)):
        width, height, angle = ellipse_geometry(data[name+'_position_cov'][k])
        ax.add_patch(Ellipse(data[name+'_est'][k, :2], width, height,
                             angle=angle, facecolor=color, edgecolor=color,
                             alpha=0.2, linewidth=0.8,
                             label=f'{name.upper()} 95% position uncertainty' if i == 0 else None))


def plot_result(data, output):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    ground, drone = data['ugv_true'], data['drone_true']
    for ax, name, color in [(axes[0, 0], 'ugv', 'tab:orange'),
                            (axes[0, 1], 'drone', 'tab:blue')]:
        draw_world(ax, data)
        ax.plot(*data[name+'_true'][:, :2].T, color='black', label='True')
        ax.plot(*data[name+'_est'][:, :2].T, '--', color=color, label='Estimated')
        add_uncertainty(ax, data, name, color)
        ax.scatter(*ground[0, :2], color='green', zorder=5, label='Shared start')
        ax.set_title(f'{name.upper()} true and estimated position')
    draw_world(axes[1, 0], data)
    axes[1, 0].plot(*ground[:, :2].T, color='tab:orange', label='UGV')
    axes[1, 0].plot(*drone[:, :2].T, color='tab:blue', label='Drone (above obstacles)')
    add_uncertainty(axes[1, 0], data, 'ugv', 'tab:orange')
    add_uncertainty(axes[1, 0], data, 'drone', 'tab:blue')
    axes[1, 0].set_title('True motion')
    ax = axes[1, 1]
    for label, error in [
        ('Drone–UGV separation', drone[:, :2]-ground[:, :2]),
        ('UGV estimation error', data['ugv_est'][:, :2]-ground[:, :2]),
        ('Drone estimation error', data['drone_est'][:, :2]-drone[:, :2])]:
        ax.plot(data['time'], np.linalg.norm(error, axis=1), label=label)
    ax.set(xlabel='Time (s)', ylabel='Error (m)', title='Tracking and estimation')
    ax.grid(alpha=0.2)
    for ax in axes.flat:
        ax.legend(fontsize=8)
    fig.suptitle(f"Obstacle environment: {str(data['policy'])} · 2D aligned frames")
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    return fig


def save_animation(data, output):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Ellipse
    fig, ax = plt.subplots(figsize=(7, 7))
    draw_world(ax, data)
    ground_line, = ax.plot([], [], color='tab:orange', label='UGV true')
    drone_line, = ax.plot([], [], color='tab:blue', label='Drone true')
    ground_dot, = ax.plot([], [], 'o', color='tab:orange')
    drone_dot, = ax.plot([], [], '^', color='tab:blue')
    bubbles = {}
    for name, color in [('ugv', 'tab:orange'), ('drone', 'tab:blue')]:
        bubble = Ellipse((0, 0), 0, 0, facecolor=color, edgecolor=color,
                         alpha=0.3, label=f'{name.upper()} estimate: 95%')
        ax.add_patch(bubble)
        bubbles[name] = bubble
    ax.legend()
    step = max(1, int(round(0.2/(data['time'][1]-data['time'][0]))))
    frames = list(range(0, len(data['time']), step))
    if frames[-1] != len(data['time'])-1:
        frames.append(len(data['time'])-1)
    def update(k):
        for name, line, dot in [('ugv', ground_line, ground_dot), ('drone', drone_line, drone_dot)]:
            points = data[name+'_true'][:k+1, :2]
            line.set_data(*points.T)
            dot.set_data([points[-1, 0]], [points[-1, 1]])
            bubble = bubbles[name]
            bubble.center = data[name+'_est'][k, :2]
            bubble.width, bubble.height, bubble.angle = ellipse_geometry(data[name+'_position_cov'][k])
        ax.set_title(f"{str(data['policy'])} | t = {data['time'][k]:.1f} s")
        return ground_line, drone_line, ground_dot, drone_dot, *bubbles.values()
    animation = FuncAnimation(fig, update, frames=frames, interval=100)
    animation.save(output, writer=PillowWriter(fps=10))
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', choices=(*POLICIES, 'all'), default='all')
    parser.add_argument('--duration', type=float, default=80.)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--output-dir', type=Path, default=Path('results/environments'))
    parser.add_argument('--no-show', action='store_true')
    parser.add_argument('--gif', action='store_true', help='also save an animation for each policy')
    args = parser.parse_args()
    import matplotlib
    if args.no_show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cfg = TrackingConfig(duration=args.duration)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    policies = POLICIES if args.policy == 'all' else (args.policy,)
    results = []
    for policy in policies:
        data = simulate(policy, cfg, args.seed)
        np.savez(args.output_dir/f'{policy}.npz', **data)
        fig = plot_result(data, args.output_dir/f'{policy}.png')
        if args.no_show:
            plt.close(fig)
        if args.gif:
            save_animation(data, args.output_dir/f'{policy}.gif')
        error = np.linalg.norm(data['drone_true'][:, :2]-data['ugv_true'][:, :2], axis=1)
        print(f'{policy}: tracking RMSE {np.sqrt(np.mean(error**2)):.3f} m; '
              f'saved {args.output_dir / policy}.png', flush=True)
        results.append(data)
    if len(results) > 1:
        overview, axes = plt.subplots(2, 2, figsize=(11, 11))
        for ax, data in zip(axes.flat, results):
            draw_world(ax, data)
            ax.plot(*data['ugv_true'][:, :2].T, color='tab:orange', label='UGV true')
            ax.plot(*data['drone_true'][:, :2].T, color='tab:blue', label='Drone true')
            add_uncertainty(ax, data, 'ugv', 'tab:orange')
            add_uncertainty(ax, data, 'drone', 'tab:blue')
            ax.scatter(*data['ugv_true'][0, :2], color='green', label='Shared start', zorder=5)
            ax.set_title(str(data['policy']))
            ax.legend(fontsize=8)
        overview.tight_layout()
        overview.savefig(args.output_dir/'overview.png', dpi=150)
    if not args.no_show:
        plt.show()
    plt.close('all')


if __name__ == '__main__':
    main()

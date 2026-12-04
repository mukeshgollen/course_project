"""Render MP4s of recorded online predictions, estimates and true motion."""
import argparse
from pathlib import Path
import numpy as np


def render(source, output, fps=10, speed=2.):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, FFMpegWriter, writers
    from matplotlib.patches import Ellipse
    from tracking.run_tracking_environment import draw_world, ellipse_geometry
    if not writers.is_available('ffmpeg'):
        raise RuntimeError('ffmpeg is required to write MP4 videos')
    with np.load(source) as saved:
        data = {key: saved[key] for key in saved.files}
    t = data['time']
    dt = t[1]-t[0]
    stride = max(1, int(round(speed/(fps*dt))))
    frames = list(range(0, len(t), stride))
    if frames[-1] != len(t)-1:
        frames.append(len(t)-1)
    fig = plt.figure(figsize=(12, 8))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.75, 1])
    ax = fig.add_subplot(grid[0, 0])
    side = fig.add_subplot(grid[0, 1])
    draw_world(ax, data)
    all_points = np.concatenate([data['ugv_true'][:, :2], data['drone_true'][:, :2],
                                 data['prediction_mean'][:, :, :2].reshape(-1, 2)])
    ax.set_xlim(min(-1, all_points[:, 0].min()-1), max(25, all_points[:, 0].max()+1))
    ax.set_ylim(min(-1, all_points[:, 1].min()-1), max(25, all_points[:, 1].max()+1))
    artists = {}
    for name, color in [('ugv', 'tab:orange'), ('drone', 'tab:blue')]:
        artists[name+'_true'], = ax.plot([], [], color=color, lw=1.7, label=f'{name.upper()} true history')
        artists[name+'_est'], = ax.plot([], [], '--', color=color, alpha=0.6, lw=1, label=f'{name.upper()} estimated history')
        artists[name+'_dot'], = ax.plot([], [], 'o' if name == 'ugv' else '^', color=color, ms=8)
        bubble = Ellipse((0, 0), 0, 0, facecolor=color, edgecolor=color, alpha=0.25)
        ax.add_patch(bubble)
        artists[name+'_bubble'] = bubble
    has_friendly = 'friendly_true' in data
    if has_friendly:
        friendly_line, = ax.plot([], [], color='tab:green', lw=2, label='Friendly UGV true history')
        friendly_dot, = ax.plot([], [], 's', color='tab:green', ms=8)
        friendly_plan, = ax.plot([], [], '--', color='tab:green', lw=2, label='Friendly MPC plan')
        ax.scatter(*data['friendly_goal'], color='green', marker='*', s=120, label='Friendly goal')
    prediction, = ax.plot([], [], color='purple', lw=2.5, label='Current forecast')
    future, = ax.plot([], [], ':', color='black', lw=2, label='Actual future (evaluation only)')
    ghosts = [ax.plot([], [], color='purple', alpha=alpha, lw=1,
                     label='Previous forecasts (1–3 s old)' if i == 0 else None)[0]
              for i, alpha in enumerate([0.3, 0.2, 0.1])]
    horizon = data['prediction_times']
    bubble_indices = sorted(set(np.argmin(np.abs(horizon-s)) for s in np.arange(0, horizon[-1]+1e-9, 1)) | {len(horizon)-1})
    bubbles = []
    for j in bubble_indices:
        bubble = Ellipse((0, 0), 0, 0, facecolor='purple', edgecolor='purple', alpha=0.12,
                         label='95% predicted position' if not bubbles else None)
        ax.add_patch(bubble)
        bubbles.append(bubble)
    ax.scatter(*data['ugv_true'][0, :2], color='green', s=35, label='Shared start', zorder=6)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=8)
    errors = [np.linalg.norm(data['drone_true'][:, :2]-data['ugv_true'][:, :2], axis=1),
              np.linalg.norm(data['ugv_est'][:, :2]-data['ugv_true'][:, :2], axis=1)]
    error_lines = [side.plot([], [], color=c, label=label)[0] for c, label in
                   [('tab:green', 'Drone–UGV separation'), ('tab:orange', 'UGV estimation error')]]
    side.set(xlim=(t[0], t[-1]), ylim=(0, max(0.5, max(e.max() for e in errors)*1.1)),
             xlabel='Time (s)', ylabel='Distance (m)', title='Tracking and estimation errors')
    side.legend(fontsize=8)
    side.grid(alpha=0.25)
    status = side.text(0.03, -0.16, '', transform=side.transAxes, fontsize=9, va='top')
    title = fig.suptitle('')
    fig.subplots_adjust(bottom=0.25, top=0.9, wspace=0.25)
    def set_bubble(bubble, center, covariance):
        bubble.center = center
        bubble.width, bubble.height, bubble.angle = ellipse_geometry(covariance)
    def update(k):
        for name in ['ugv', 'drone']:
            for kind in ['true', 'est']:
                artists[name+'_'+kind].set_data(*data[name+'_'+kind][:k+1, :2].T)
            point = data[name+'_true'][k, :2]
            artists[name+'_dot'].set_data([point[0]], [point[1]])
            set_bubble(artists[name+'_bubble'], data[name+'_est'][k, :2], data[name+'_position_cov'][k])
        if has_friendly:
            friendly_line.set_data(*data['friendly_true'][:k+1, :2].T)
            friendly_dot.set_data([data['friendly_true'][k, 0]], [data['friendly_true'][k, 1]])
            friendly_plan.set_data(*np.vstack([data['friendly_true'][k, :2], data['friendly_plan'][k]]).T)
        predicted = data['prediction_mean'][k, :, :2]
        prediction.set_data(*predicted.T)
        indices = k+np.rint(horizon/dt).astype(int)
        valid = indices < len(t)
        future.set_data(*data['ugv_true'][indices[valid], :2].T)
        for age, line in enumerate(ghosts, start=1):
            old = k-int(round(age/dt))
            line.set_data(*data['prediction_mean'][old, :, :2].T if old >= 0 else ([], []))
        for j, bubble in zip(bubble_indices, bubbles):
            set_bubble(bubble, predicted[j], data['prediction_cov'][k, j, :2, :2])
        for line, error in zip(error_lines, errors):
            line.set_data(t[:k+1], error[:k+1])
        endpoint = indices[-1]
        endpoint_text = (f'{np.linalg.norm(predicted[-1]-data["ugv_true"][endpoint, :2]):.2f} m'
                         if endpoint < len(t) else 'future not recorded')
        status.set_text(f'Current {horizon[-1]:g} s endpoint error: {endpoint_text}\n'
                        'Black future path is for evaluation only.\n'
                        'Estimator and predictor never receive it.'
                        + (f'\nFriendly MPC: {"feasible" if data["mpc_feasible"][k] else "infeasible: stop"}'
                           f' | clearance {data["friendly_clearance"][k]:.2f} m' if has_friendly else ''))
        title.set_text(f'{str(data["policy"])} | t = {t[k]:.1f} s | prediction horizon {horizon[-1]:g} s\n'
                       'Online GTSAM estimates + acceleration-random-walk forecast')
    animation = FuncAnimation(fig, update, frames=frames, interval=1000/fps, blit=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    animation.save(output, writer=FFMpegWriter(fps=fps, codec='libx264', bitrate=1800,
                   extra_args=['-pix_fmt', 'yuv420p', '-movflags', '+faststart']), dpi=100)
    plt.close(fig)
    print(f'Saved {output} ({len(frames)} frames, {len(frames)/fps:.1f} s)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', choices=['all', 'periodic', 'zigzag', 'random_walk', 'waypoints'], default='all')
    parser.add_argument('--input-dir', type=Path, default=Path('results/predictions'))
    parser.add_argument('--output-dir', type=Path, default=Path('results/predictions/videos'))
    parser.add_argument('--fps', type=int, default=10)
    parser.add_argument('--speed', type=float, default=2., help='approximate playback speed multiplier')
    args = parser.parse_args()
    if args.fps <= 0 or not np.isfinite(args.speed) or args.speed <= 0:
        parser.error('fps and speed must be positive')
    policies = ['periodic', 'zigzag', 'random_walk', 'waypoints'] if args.policy == 'all' else [args.policy]
    for policy in policies:
        render(args.input_dir/f'{policy}.npz', args.output_dir/f'{policy}.mp4', args.fps, args.speed)


if __name__ == '__main__':
    main()

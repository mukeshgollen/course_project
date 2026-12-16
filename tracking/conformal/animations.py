"""Animations of how the radius is built and how it behaves during one run."""
import numpy as np
from tracking.conformal.style import STYLES, tidy
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.patches import Circle
from tracking.conformal.calibrate import threshold
from tracking.conformal.channel import CHANNELS, TEST_SEED
from tracking.conformal.rollouts import FIRST_ORIGIN, config, forecast_moments
from tracking.forecasting.dataset import DT, HISTORY, FUTURE
from tracking.simulation import simulate
from tracking.tracking_environment import POLICIES

EPISODE = TEST_SEED+3     # fixed in advance, not chosen for its outcome
SHOWN = ('nominal', 'recalibrated', 'fixed')


def draw_world(ax, obstacles):
    for i, (x, y, r) in enumerate(obstacles):
        ax.add_patch(Circle((x, y), r, facecolor='slategray', edgecolor='black', alpha=0.5,
                            label='Ground obstacles' if i == 0 else None))
    ax.set(xlabel='World x (m)', ylabel='World y (m)',
           xlim=(-4, 28), ylim=(-4, 28))  # circles may leave the 24 m arena
    ax.set_aspect('equal')
    ax.grid(alpha=0.2)


def save_still(fig, update, frame, video, suffix, dpi):
    """Save one frame next to the video, for use in documents."""
    update(frame)
    fig.savefig(video.with_name(f'{video.stem}_{suffix}.png'), dpi=dpi)


def animate_calibration(vectors, sigmas, path):
    """Error clouds and the 95% circle as the packet ages, on two links.

    vectors: pair of error vectors [n, M, FUTURE, 2]; sigmas: their noise levels.
    """
    count = vectors[0][..., 0, 0].size
    pick = np.random.default_rng(0).choice(count, min(1500, count), replace=False)
    radii = [[threshold(np.linalg.norm(v[:, :, j], axis=-1)) for j in range(FUTURE)]
             for v in vectors]
    limit = 1.15*max(radii[1])
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.6), layout='constrained')
    artists = []
    for ax, title, sigma in zip(axes, ('Good link', 'Bad link'), sigmas):
        cloud = ax.scatter([], [], s=5, alpha=0.45, color='#666666')
        circle = Circle((0, 0), 1, fill=False, color=STYLES['fixed'][1], linewidth=2.5)
        ax.add_patch(circle)
        ax.plot(0, 0, '+', color='black', markersize=12)
        text = ax.text(0.03, 0.96, '', transform=ax.transAxes, va='top', fontsize=11)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect='equal',
               title=f'{title}: camera noise {sigma} m', xlabel='Forecast error x (m)')
        tidy(ax)
        artists.append((cloud, circle, text))
    axes[0].set_ylabel('Forecast error y (m)')

    def update(frame):
        j = min(frame//4, FUTURE-1)
        for (cloud, circle, text), vector, radius in zip(artists, vectors, radii):
            cloud.set_offsets(vector[:, :, j].reshape(-1, 2)[pick])
            circle.set_radius(radius[j])
            text.set_text(f'95% radius {radius[j]:.2f} m')
        fig.suptitle(f'Calibration: replay paths with the known noise, forecast {(j+1)*DT:.1f} s '
                     'past the packet\nolder information, wider error cloud, larger circle')

    animation = FuncAnimation(fig, update, frames=4*FUTURE+12)
    animation.save(path, writer=FFMpegWriter(fps=10), dpi=150)
    save_still(fig, update, 4*FUTURE, path, 'final_frame', dpi=120)
    plt.close(fig)


def episode_circles(model, margins, channel, ahead):
    """Simulate one run on `channel` and compute the circles at every time step."""
    sigma, latency, loss = CHANNELS[channel]
    cfg = config(sigma)
    data = simulate(POLICIES[EPISODE % len(POLICIES)], cfg, EPISODE)
    step = cfg.steps(DT)
    est, cov = data['ugv_est'][::step], data['ugv_state_cov'][::step]
    arrives = np.random.default_rng(7).uniform(size=len(est)) >= loss
    now, held = [], []
    for n in range(FIRST_ORIGIN, len(est)-ahead):
        newest = next((s for s in range(n-latency, HISTORY-1, -1) if arrives[s]), None)
        if newest is not None:
            now.append(n)
            held.append(max(newest, n-(FUTURE-ahead)))  # stay within the forecast horizon
    now, held = np.array(now), np.array(held)
    past = held[:, None]+np.arange(-HISTORY, 1)
    mean, scale = forecast_moments(model, est[past].astype(np.float32),
                                   cov[past].astype(np.float32))
    h = now-held+ahead
    at = np.arange(len(now))
    pooled = margins.recalibrated(ahead, latency, loss, np.random.default_rng(ahead))
    run = dict(now=now, age=(now-held)*DT, seconds=now*DT, centre=mean[at, h-1],
               radius=margins.radii(ahead, h, scale[at, h-1], pooled),
               true=data['ugv_true'][::step, :2], drone=data['drone_true'][::step, :2],
               obstacles=data['obstacles'])
    distance = np.linalg.norm(run['true'][now+ahead]-run['centre'], axis=1)
    run['inside'] = {m: distance <= run['radius'][m] for m in SHOWN}
    return run


def animate_episode(model, margins, channel, ahead, path):
    """One run: safety circles around the forecast, with age, radius and hit rate.

    Returns the share of time the UGV was inside each circle in this run.
    """
    run = episode_circles(model, margins, channel, ahead)
    now, seconds, age, inside = run['now'], run['seconds'], run['age'], run['inside']
    fig = plt.figure(figsize=(13, 7), layout='constrained')
    grid = fig.add_gridspec(3, 2, width_ratios=(1.25, 1))
    world = fig.add_subplot(grid[:, 0])
    draw_world(world, run['obstacles'])
    trail, = world.plot([], [], color='black', linewidth=1.5, label='Enemy path')
    enemy, = world.plot([], [], 'o', color='black', markersize=9, label='Enemy now')
    uav, = world.plot([], [], 'X', color='#666666', markersize=9, label='Drone')
    target, = world.plot([], [], '*', markersize=17, markeredgecolor='black', linestyle='none',
                         color='white', label=f'Enemy {ahead*DT:g} s later')
    guess, = world.plot([], [], '+', color=STYLES['fixed'][1], markersize=11, markeredgewidth=2,
                        linestyle='none', label='Forecast')
    circles = {}
    for m in SHOWN:
        name, colour, _, style = STYLES[m]
        circles[m] = Circle((0, 0), 1, fill=False, edgecolor=colour, linewidth=2.2,
                            linestyle=style, label=name)
        world.add_patch(circles[m])
    world.legend(loc='upper center', bbox_to_anchor=(0.5, -0.09), ncols=3, frameon=False,
                 fontsize=9)
    age_ax, radius_ax, hit_ax = (fig.add_subplot(grid[i, 1]) for i in range(3))
    age_ax.step(seconds, age, where='post', color='#666666')
    age_ax.set(ylabel='Packet age (s)', ylim=(0, age.max()+0.2))
    for m in SHOWN:
        _, colour, _, style = STYLES[m]
        radius_ax.plot(seconds, run['radius'][m], style, color=colour, linewidth=1.6)
        running = 100*np.cumsum(inside[m])/np.arange(1, len(now)+1)
        hit_ax.plot(seconds, running, style, color=colour, linewidth=2)
    radius_ax.set(ylabel='Radius (m)', ylim=(0, None))
    hit_ax.axhline(95, color='black', linewidth=1)
    hit_ax.set(ylabel='Inside so far (%)', xlabel='Time (s)', ylim=(0, 105))
    cursors = []
    for ax in (age_ax, radius_ax, hit_ax):
        cursors.append(ax.axvline(seconds[0], color='black', alpha=0.5))
        tidy(ax)
        ax.set_xlim(seconds[0], seconds[-1])

    def update(i):
        n = now[i]
        trail.set_data(*run['true'][max(0, n-30):n+1].T)
        enemy.set_data(*run['true'][n:n+1].T)
        uav.set_data(*run['drone'][n:n+1].T)
        target.set_data(*run['true'][n+ahead:n+ahead+1].T)
        target.set_color('#008a17' if inside['fixed'][i] else '#d62728')
        target.set_markeredgecolor('black')
        guess.set_data(*run['centre'][i:i+1].T)
        for m, circle in circles.items():
            circle.center = tuple(run['centre'][i])
            circle.set_radius(run['radius'][m][i])
        for cursor in cursors:
            cursor.set_xdata([seconds[i]]*2)
        world.set_title(f'{seconds[i]:.1f} s    packet {age[i]:.1f} s old    star: '
                        f"{'inside' if inside['fixed'][i] else 'OUTSIDE'} the CM-CRC circle")

    fig.suptitle(f'One run on a bad link ({channel}): safety circles {ahead*DT:g} s ahead')
    animation = FuncAnimation(fig, update, frames=len(now))
    animation.save(path, writer=FFMpegWriter(fps=8), dpi=130)
    save_still(fig, update, len(now)//2, path, 'middle_frame', dpi=110)
    plt.close(fig)
    return {m: inside[m].mean() for m in SHOWN}


def animate_closed_loop(episode, methods, names, path, first, ahead=5):
    """Friendly UGV and enemy under two margin methods, side by side, on the same episode.

    episode: output of closed_loop.replay. Draws the circle `ahead` steps into the plan.
    """
    truth, runs = episode['truth'], episode['runs']
    frames = np.arange(first, len(truth), 2)
    fig, axes = plt.subplots(1, len(methods), figsize=(6.2*len(methods), 6.8), layout='constrained')
    artists = []
    for ax, method in zip(axes, methods):
        draw_world(ax, episode['obstacles'])
        trail, = ax.plot([], [], color='black', linewidth=1.3)
        enemy, = ax.plot([], [], 'o', color='#444444', markersize=11, label='Enemy')
        friend, = ax.plot([], [], 's', color='#1b9e77', markersize=10, label='Friendly UGV')
        route, = ax.plot([], [], '-', color='#1b9e77', linewidth=1.5, alpha=0.8, label='Planned path')
        centre, = ax.plot([], [], '+', color='#e08a00', markersize=11, markeredgewidth=2,
                          linestyle='none', label=f'Forecast {ahead*DT:g} s ahead')
        circle = Circle((0, 0), 1, fill=False, edgecolor='#e08a00', linewidth=2.2,
                        label='Safety circle')
        ax.add_patch(circle)
        text = ax.text(0.5, 1.02, '', transform=ax.transAxes, ha='center', fontsize=11)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncols=3, frameon=False, fontsize=8)
        solved = runs[method]['solved']
        last = np.maximum.accumulate(np.where(solved, np.arange(len(solved)), -1))
        artists.append((method, trail, enemy, friend, route, centre, circle, text, last))

    def update(i):
        k = frames[i]
        for method, trail, enemy, friend, route, centre, circle, text, last in artists:
            run = runs[method]
            trail.set_data(*truth[max(0, k-60):k+1].T)
            enemy.set_data(*truth[k:k+1].T)
            friend.set_data(*run['friendly'][k:k+1, :2].T)
            j = last[k]
            if j >= 0:
                route.set_data(*run['plans'][j].T)
                centre.set_data(*run['centres'][j][ahead-1:ahead].T)
                circle.center = tuple(run['centres'][j][ahead-1])
                circle.set_radius(run['margins'][j][ahead-1])
            hit = (run['clearance'][first:k+1] < 0).any()
            text.set_text(f"{names[method]}  |  {k*0.1:.1f} s  |  "
                          f"{'COLLISION' if hit else 'no collision'}")
            text.set_color('#d62728' if hit else 'black')

    animation = FuncAnimation(fig, update, frames=len(frames))
    animation.save(path, writer=FFMpegWriter(fps=10), dpi=110)
    update(len(frames)//2)
    fig.savefig(path.with_name(path.stem+'_middle_frame.png'), dpi=110)
    plt.close(fig)

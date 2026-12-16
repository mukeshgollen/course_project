"""A friendly ground UGV that shuttles between goals while avoiding the enemy.

The enemy follows its own policy and does not react, so its true trajectory can be
simulated first and the friendly vehicle replayed against it. The friendly vehicle
sees the enemy only through `exclusion(n)`: forecast centres and safety margins.
The true enemy trajectory is used to audit collisions, never for planning.
"""
import numpy as np
from tracking.planning.mpc import MPC, MPCConfig


def path_reference(position, route, count, dt, speed):
    """Sample the static global route ahead of the current friendly position."""
    points = np.array([position, *route], float)
    cumulative = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    distance = np.minimum(np.arange(1, count+1)*dt*speed, cumulative[-1])
    return np.column_stack([np.interp(distance, cumulative, points[:, j]) for j in range(2)])


def swept_clearance(friendly, enemy, radii):
    """Smallest centre distance minus `radii` over each segment of linear relative motion."""
    rel = friendly-enemy
    delta = np.diff(rel, axis=0)
    fraction = np.clip(-np.sum(rel[:-1]*delta, axis=1)/np.maximum(np.sum(delta**2, axis=1), 1e-15), 0, 1)
    return np.linalg.norm(rel[:-1]+fraction[:, None]*delta, axis=1)-radii


def drive(world, truth, exclusion, start, goals, first, sim_dt=0.1, config=None, speed=0.8):
    """Run the friendly vehicle against the true enemy path `truth` [K, 2].

    exclusion(n) -> (centres [N, 2], margins [N]) or None, where n is the planning
    step (every `config.dt` seconds) and entry j refers to time (n+1+j)*dt. The vehicle
    waits at `start` until sim step `first` and stops when `exclusion` returns None.
    """
    config = config or MPCConfig()
    mpc = MPC(config)
    every = round(config.dt/sim_dt)
    K, N = len(truth), config.steps
    friendly = np.tile(np.r_[start, 0., 0.], (K, 1))
    plans = np.zeros((K, N, 2))
    centres, margins = np.zeros((K, N, 2)), np.zeros((K, N))
    solved = np.zeros(K, bool)
    feasible, stopped, seconds = np.zeros(K, bool), np.zeros(K, bool), np.zeros(K)
    share = np.zeros(K)
    covered, reached, goal = [], 0, 0
    velocity = np.zeros(2)
    for k in range(first, K):
        p = friendly[k, :2]
        if np.linalg.norm(goals[goal % len(goals)]-p) < 0.4:
            reached, goal = reached+1, goal+1
        target = goals[goal % len(goals)]
        if (k-first) % every == 0:
            info = exclusion(k//every)
            if info is None:
                velocity[:] = 0
            else:
                reference = path_reference(p, world.route(p, target), N, config.dt, speed)
                result = mpc.solve(p, reference, *info, world.obstacles, world.size)
                velocity = result['velocity'].copy()
                plans[k], solved[k], feasible[k] = result['plan'], True, result['feasible']
                share[k] = result['share']
                centres[k], margins[k], seconds[k] = info[0], info[1], result['solve_seconds']
                ahead = np.minimum(k+every*np.arange(1, N+1), K-1)
                covered.append(np.linalg.norm(truth[ahead]-info[0], axis=1) <= info[1])
        # Swept static check of the applied segment; stopping is a fallback only.
        if not world.segment_free(p, p+sim_dt*velocity):
            velocity[:] = 0
            stopped[k] = True
        friendly[k, 2:] = velocity
        if k+1 < K:
            friendly[k+1, :2] = p+sim_dt*velocity
    clearance = swept_clearance(friendly[:, :2], truth, config.friendly_radius+config.enemy_radius)
    return dict(friendly=friendly, plans=plans, centres=centres, margins=margins, solved=solved,
                feasible=feasible, share=share, stopped=stopped, seconds=seconds, clearance=clearance,
                goals_reached=reached, covered=np.array(covered))

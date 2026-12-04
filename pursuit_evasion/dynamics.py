"""Agent dynamics and geometry helpers."""
import numpy as np


def wrap(a):
    """Wrap angle to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def unicycle(s, u, dt, v_max, w_max):
    """Batched unicycle step; s (...,3), u (...,2)."""
    v, w = np.clip(u[..., 0], 0, v_max), np.clip(u[..., 1], -w_max, w_max)
    return np.stack([s[..., 0] + v * np.cos(s[..., 2]) * dt, s[..., 1] + v * np.sin(s[..., 2]) * dt,
                     wrap(s[..., 2] + w * dt)], -1)


def integrator(p, target, v_max, dt):
    """Single-integrator step toward target."""
    d = target - p
    return p + d * min(1.0, v_max * dt / max(np.linalg.norm(d), 1e-9))


def in_collision(p, obs, size, margin=0.0):
    """True where points p (...,2) are within margin of obstacles or outside the map."""
    p = np.asarray(p)
    out = (p < 0).any(-1) | (p > size).any(-1)
    if not len(obs):
        return out
    d = np.linalg.norm(p[..., None, :] - obs[:, :2], axis=-1) - obs[:, 2]
    return out | (d.min(-1) < margin)


def los_clear(a, b, obs):
    """True if segment a-b misses all obstacles."""
    ab = b - a
    t = np.clip((obs[:, :2] - a) @ ab / (ab @ ab + 1e-9), 0, 1)
    return bool((np.linalg.norm(a + t[:, None] * ab - obs[:, :2], axis=1) > obs[:, 2]).all())


def goal_field(goal, obs, size, res=0.25, inflate=0.3):
    """Geodesic distance-to-goal grid via 8-connected wavefront."""
    n = int(round(size / res)) + 1
    g = np.stack(np.meshgrid(np.arange(n) * res, np.arange(n) * res, indexing="ij"), -1)
    free = ~in_collision(g, obs, size + 1e-6, inflate)
    d = np.full((n, n), np.inf)
    gi = tuple(np.clip(np.rint(goal / res).astype(int), 0, n - 1))
    free[gi], d[gi] = True, 0.0
    moves = [(i, j, res * np.hypot(i, j)) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
    while True:
        p, nd = np.pad(d, 1, constant_values=np.inf), d.copy()
        for i, j, c in moves:
            nd = np.minimum(nd, p[1 + i:1 + i + n, 1 + j:1 + j + n] + c)
        nd[~free] = np.inf
        if np.array_equal(nd, d):
            break
        d = nd
    d[np.isinf(d)] = d[np.isfinite(d)].max() + 5.0
    return d


def field_lookup(f, p, size):
    """Nearest-cell lookup of grid f at points p (...,2)."""
    n = f.shape[0]
    idx = np.clip(np.rint(p / size * (n - 1)).astype(int), 0, n - 1)
    return f[idx[..., 0], idx[..., 1]]

"""MPPI planner for U."""
import numpy as np
from pursuit_evasion.dynamics import unicycle, wrap, field_lookup


class MPPI:
    """Sampling-based MPC against predicted E futures."""

    def __init__(self, cfg, seed=0):
        self.c, self.rng = cfg, np.random.default_rng(seed)
        self.U = np.tile([0.5 * cfg.v_U, 0.0], (cfg.T, 1))
        self.q = np.asarray(cfg.q, float)[:cfg.T]
        self.fallback = False

    def plan(self, u, field, obs, preds=None):
        """Return control (v, omega); preds is (K,T,2) or None."""
        c, N, T = self.c, self.c.N, self.c.T
        V = self.U + self.rng.normal(0, 1, (N, T, 2)) * [c.sigma_v, c.sigma_w]
        V[..., 0] = np.clip(V[..., 0], 0, c.v_U)
        V[..., 1] = np.clip(V[..., 1], -c.omega_max, c.omega_max)
        s, X = np.repeat(u[None], N, 0), np.empty((N, T, 2))
        for k in range(T):
            s = unicycle(s, V[:, k], c.dt, c.v_U, c.omega_max)
            X[:, k] = s[:, :2]
        d = np.linalg.norm(X[:, :, None] - obs[:, :2], axis=-1) - obs[:, 2]
        out = np.maximum(-X, 0) + np.maximum(X - c.size, 0)
        pen = np.maximum(c.obs_margin - d, 0).sum((1, 2)) + out.sum((1, 2)) + 10.0 * ((d < 0).any((1, 2)) | (out > 0).any((1, 2)))
        cost = c.w_g * field_lookup(field, X[:, -1], c.size) + c.w_o * pen + c.w_u * (V ** 2).sum((1, 2))
        self.fallback = False
        if preds is not None:
            hit = np.linalg.norm(X[:, None] - preds[None, :, :T], axis=-1) < c.r_c + self.q
            cost += c.w_c * hit.mean(1).sum(1)
            if hit.any(2).mean(1).min() > 0.5:
                self.fallback = True
                return self._flee(u, preds, obs)
        w = np.exp(-(cost - cost.min()) / c.lam)
        self.U = np.einsum("n,ntk->tk", w / w.sum(), V)
        a = self.U[0].copy()
        self.U = np.r_[self.U[1:], self.U[-1:]]
        return a

    def _flee(self, u, preds, obs):
        """Drive away from the nearest predicted E, repelled by obstacles and walls."""
        e, p = preds[:, 0], u[:2]
        d = p - e[np.argmin(np.linalg.norm(e - p, axis=1))]
        d = d / (np.linalg.norm(d) + 1e-9)
        r = p - obs[:, :2]
        n = np.linalg.norm(r, axis=1)
        g = np.maximum(n - obs[:, 2], 0.05)
        d = d + (((g < 1.5) * (1 / g - 1 / 1.5) / n)[:, None] * r).sum(0)
        lo, hi = np.maximum(p, 0.05), np.maximum(self.c.size - p, 0.05)
        d = d + np.where(lo < 1.5, 1 / lo - 1 / 1.5, 0) - np.where(hi < 1.5, 1 / hi - 1 / 1.5, 0)
        err = wrap(np.arctan2(d[1], d[0]) - u[2])
        return np.array([self.c.v_U, np.clip(3.0 * err, -self.c.omega_max, self.c.omega_max)])

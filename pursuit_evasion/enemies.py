"""Enemy UGV policies with limited sensing."""
import copy
import numpy as np
from pursuit_evasion.dynamics import wrap, los_clear, in_collision

POLICIES = ["pursue", "intercept", "patrol", "mixed"]


class Enemy:
    """Enemy controller: engages U when seen, searches last-seen position, else patrols."""

    def __init__(self, policy, cfg, obs, goal, rng):
        self.policy, self.cfg, self.obs, self.goal, self.rng = policy, cfg, obs, goal, rng
        self.mode = policy if policy != "mixed" else str(rng.choice(POLICIES[:3]))
        self.timer = self._switch_time()
        self.wps = []
        while len(self.wps) < 4:
            w = rng.uniform(2, cfg.size - 2, 2)
            if not in_collision(w, obs, cfg.size, 1.0):
                self.wps.append(w)
        self.wi, self.last_seen = 0, None

    def _switch_time(self):
        """Random mode duration in steps."""
        return int(self.rng.uniform(0.5, 1.5) * self.cfg.enemy_switch_s / self.cfg.dt)

    def clone(self):
        """Copy with independent RNG state."""
        o = copy.copy(self)
        o.rng = copy.deepcopy(self.rng)
        return o

    def sees(self, e, u):
        """Whether E perceives U."""
        c = self.cfg
        return np.linalg.norm(u[:2] - e[:2]) <= c.r_E and (not c.los_E or los_clear(e[:2], u[:2], self.obs))

    def _repulse(self, p):
        """Repulsive force from obstacles and walls."""
        R = self.cfg.repulse_range
        d = p - self.obs[:, :2]
        n = np.linalg.norm(d, axis=1)
        g = n - self.obs[:, 2]
        m = g < R
        f = ((1 / np.maximum(g[m], 0.05) - 1 / R)[:, None] * d[m] / n[m, None]).sum(0)
        lo, hi = p, self.cfg.size - p
        return f + np.where(lo < R, 1 / np.maximum(lo, 0.05) - 1 / R, 0) - np.where(hi < R, 1 / np.maximum(hi, 0.05) - 1 / R, 0)

    def act(self, e, u):
        """Return (v, omega) given E state and true U state."""
        c, p = self.cfg, e[:2]
        if self.policy == "mixed":
            self.timer -= 1
            if self.timer <= 0:
                self.mode, self.timer = str(self.rng.choice(POLICIES[:3])), self._switch_time()
        seen = self.sees(e, u)
        if seen:
            self.last_seen = u[:2].copy()
        if self.mode != "patrol" and seen:
            close = np.linalg.norm(u[:2] - p) < 2.0
            tgt = u[:2] if self.mode == "pursue" or close else 0.5 * (u[:2] + self.goal)
        elif self.mode != "patrol" and self.last_seen is not None:
            tgt = self.last_seen
            if np.linalg.norm(tgt - p) < 0.5:
                self.last_seen = None
        else:
            tgt = self.wps[self.wi]
            if np.linalg.norm(tgt - p) < 1.0:
                self.wi = (self.wi + 1) % len(self.wps)
        d = tgt - p
        d = d / (np.linalg.norm(d) + 1e-9) + 0.5 * self._repulse(p)
        err = wrap(np.arctan2(d[1], d[0]) - e[2]) + self.rng.normal(0, c.enemy_heading_noise)
        return np.array([c.v_E, np.clip(3.0 * err, -c.omega_max, c.omega_max)])

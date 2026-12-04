"""Pursuit-evasion environment."""
from collections import deque
import numpy as np
from pursuit_evasion.config import Config
from pursuit_evasion.dynamics import unicycle, in_collision, goal_field
from pursuit_evasion.enemies import Enemy, POLICIES
from pursuit_evasion.drone import Drone


class Env:
    """U reaches the goal while avoiding E, aided by drone D."""

    def __init__(self, cfg=None, use_drone=True):
        self.cfg, self.use_drone = cfg or Config(), use_drone

    def sample_free(self, rng, ok=lambda p: True, margin=1.0):
        """Sample a free point satisfying ok."""
        while True:
            p = rng.uniform(1, self.cfg.size - 1, 2)
            if not in_collision(p, self.obs, self.cfg.size, margin) and ok(p):
                return p

    def reset(self, seed=0, map_name="open", enemy_policy=None):
        """Reset deterministically from seed."""
        c = self.cfg
        self.rng = rng = np.random.default_rng(seed)
        self.map_name, self.obs = map_name, np.array(c.maps[map_name], float).reshape(-1, 3)
        side = map_name == "corridor"
        u = self.sample_free(rng, lambda p: not side or p[0] < 6)
        self.goal = self.sample_free(rng, lambda p: np.linalg.norm(p - u) >= c.min_sep_goal and (not side or p[0] > 14))
        e = self.sample_free(rng, lambda p: np.linalg.norm(p - u) >= c.min_sep_enemy and np.linalg.norm(p - self.goal) >= 3)
        self.u, self.e = np.r_[u, rng.uniform(-np.pi, np.pi)], np.r_[e, rng.uniform(-np.pi, np.pi)]
        self.enemy_policy = str(enemy_policy or rng.choice(POLICIES))
        self.enemy = Enemy(self.enemy_policy, c, self.obs, self.goal, np.random.default_rng(rng.integers(1 << 31)))
        self.drone = Drone(c, e, np.random.default_rng(rng.integers(1 << 31)))
        self.drone.kf.update(e)
        self.drone.sees = True
        self.field = goal_field(self.goal, self.obs, c.size)
        self.t, self.last_u, self.msg, self.hist = 0, np.zeros(2), None, deque(maxlen=c.H)
        self.min_dist = np.linalg.norm(self.u[:2] - self.e[:2])
        self._update_estimate([])
        return self._obs()

    def _update_estimate(self, msgs):
        """Update U's E-history buffer from own sensing or propagated drone messages."""
        c = self.cfg
        if msgs:
            self.msg = msgs[-1]
        est = None
        if np.linalg.norm(self.u[:2] - self.e[:2]) <= c.r_U:
            est = self.e[:2] + self.rng.normal(0, c.sigma_obs, 2)
        elif self.use_drone and self.msg is not None:
            ts, p, v = self.msg
            est = p + v * (self.t - ts) * c.dt
        self.valid = est is not None
        if self.valid:
            self.hist.append(est)
        else:
            self.hist.clear()

    def _obs(self):
        """Observation dict available to U."""
        h = None
        if self.valid:
            h = np.array(self.hist)
            h = np.vstack([np.repeat(h[:1], self.cfg.H - len(h), 0), h])
        return {"u": self.u.copy(), "goal": self.goal, "e_hist": h, "t": self.t}

    def step(self, action):
        """Advance one step with U control (v, omega)."""
        c = self.cfg
        a_e = self.enemy.act(self.e, self.u)
        self.last_u = np.asarray(action, float)
        self.u = unicycle(self.u, self.last_u, c.dt, c.v_U, c.omega_max)
        e_new = unicycle(self.e, a_e, c.dt, c.v_E, c.omega_max)
        self.e = e_new if not in_collision(e_new[:2], self.obs, c.size) else np.r_[self.e[:2], e_new[2]]
        self.t += 1
        self._update_estimate(self.drone.step(self.t, self.e[:2], self.u[:2]) if self.use_drone else [])
        d = np.linalg.norm(self.u[:2] - self.e[:2])
        self.min_dist = min(self.min_dist, d)
        res = None
        if d < c.r_c:
            res = "captured"
        elif in_collision(self.u[:2], self.obs, c.size):
            res = "collision"
        elif np.linalg.norm(self.u[:2] - self.goal) <= c.goal_r:
            res = "success"
        elif self.t >= c.max_steps:
            res = "timeout"
        return self._obs(), res is not None, {"result": res, "min_dist_to_E": self.min_dist, "t": self.t}

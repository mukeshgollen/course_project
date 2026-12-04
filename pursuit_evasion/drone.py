"""Observer drone with constant-velocity Kalman filter and delayed messaging."""
from collections import deque
import numpy as np
from pursuit_evasion.dynamics import integrator


class KF:
    """Constant-velocity Kalman filter on 2D position observations."""

    def __init__(self, dt, q, r):
        self.F = np.eye(4)
        self.F[0, 2] = self.F[1, 3] = dt
        G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
        self.Q, self.R, self.Hm = q ** 2 * G @ G.T, r ** 2 * np.eye(2), np.eye(2, 4)
        self.x = self.P = None

    def predict(self):
        """Propagate state one step."""
        if self.x is not None:
            self.x, self.P = self.F @ self.x, self.F @ self.P @ self.F.T + self.Q

    def update(self, z):
        """Fuse a position measurement."""
        if self.x is None:
            self.x, self.P = np.r_[z, 0.0, 0.0], np.diag([self.R[0, 0]] * 2 + [1.0, 1.0])
            return
        S = self.Hm @ self.P @ self.Hm.T + self.R
        Kg = self.P @ self.Hm.T @ np.linalg.inv(S)
        self.x = self.x + Kg @ (z - self.Hm @ self.x)
        self.P = (np.eye(4) - Kg @ self.Hm) @ self.P


class Drone:
    """Drone that tracks E and relays (position, velocity) estimates to U."""

    def __init__(self, cfg, pos, rng):
        self.cfg, self.p, self.rng = cfg, np.array(pos, float), rng
        self.kf, self.queue = KF(cfg.dt, cfg.kf_q, cfg.sigma_obs), deque()
        self.wp, self.sees, self.unseen = rng.uniform(2, cfg.size - 2, 2), False, 0

    def estimate(self):
        """Current E position estimate or None."""
        return None if self.kf.x is None else np.clip(self.kf.x[:2], 0, self.cfg.size)

    def step(self, t, e_pos, u_pos):
        """Move, observe, filter, enqueue; return messages delivered at step t."""
        c, est = self.cfg, self.estimate()
        if est is None:
            if np.linalg.norm(self.wp - self.p) < 0.5:
                self.wp = self.rng.uniform(2, c.size - 2, 2)
            tgt = self.wp
        else:
            tgt = est if c.drone_policy == "hover_enemy" or self.unseen > 30 else 0.5 * (est + u_pos)
        self.p = integrator(self.p, tgt, c.v_D, c.dt)
        self.kf.predict()
        self.sees = np.linalg.norm(self.p - e_pos) <= c.r_D
        self.unseen = 0 if self.sees else self.unseen + 1
        if self.sees:
            self.kf.update(e_pos + self.rng.normal(0, c.sigma_obs, 2))
        if self.kf.x is not None and t % c.k_msg == 0:
            self.queue.append((t + c.tau, t, self.estimate(), self.kf.x[2:].copy()))
        out = []
        while self.queue and self.queue[0][0] <= t:
            out.append(self.queue.popleft()[1:])
        return out

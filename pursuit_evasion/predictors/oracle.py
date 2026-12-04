"""Oracle predictor rolled out from a copy of the true enemy."""
import numpy as np
from pursuit_evasion.dynamics import unicycle, in_collision
from pursuit_evasion.predictors.base import Predictor


class OraclePredictor(Predictor):
    """Simulates the true E policy forward assuming U holds its last control."""

    def __init__(self, cfg, env):
        super().__init__(cfg)
        self.env = env

    def predict(self, hist, u_state, map=None):
        """Return K identical true-policy rollouts (K,T,2)."""
        c, env = self.cfg, self.env
        en, e, u, out = env.enemy.clone(), env.e.copy(), env.u.copy(), []
        for _ in range(c.T):
            a = en.act(e, u)
            u = unicycle(u, env.last_u, c.dt, c.v_U, c.omega_max)
            e2 = unicycle(e, a, c.dt, c.v_E, c.omega_max)
            e = e2 if not in_collision(e2[:2], env.obs, c.size) else np.r_[e[:2], e2[2]]
            out.append(e[:2])
        return np.repeat(np.array(out)[None], c.K, 0)

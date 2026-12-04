"""Constant-velocity predictor."""
import numpy as np
from pursuit_evasion.predictors.base import Predictor


class ConstVelPredictor(Predictor):
    """Extrapolates recent velocity with small Gaussian velocity noise."""

    def __init__(self, cfg, seed=0):
        super().__init__(cfg)
        self.rng = np.random.default_rng(seed)

    def predict(self, hist, u_state, map=None):
        """Return (K,T,2) constant-velocity samples."""
        c = self.cfg
        n = min(4, len(hist) - 1)
        v = (hist[-1] - hist[-1 - n]) / (max(n, 1) * c.dt)
        v *= min(1.0, c.v_E / (np.linalg.norm(v) + 1e-9))
        vs = v + self.rng.normal(0, c.cv_vel_noise, (c.K, 1, 2))
        return hist[-1] + vs * (np.arange(1, c.T + 1)[None, :, None] * c.dt)

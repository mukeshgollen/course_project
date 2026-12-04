"""Diffusion predictor stub."""
from pursuit_evasion.predictors.base import Predictor


class DiffusionPredictor(Predictor):
    """Placeholder for a diffusion-based trajectory predictor."""

    def predict(self, hist, u_state, map=None):
        """Not implemented yet."""
        raise NotImplementedError("DiffusionPredictor is a stub")

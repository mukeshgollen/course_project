"""Predictor interface and frame helpers."""
import numpy as np


class Predictor:
    """Maps E history (H,2) and U state (3,) to K sampled futures (K,T,2)."""

    def __init__(self, cfg):
        self.cfg = cfg

    def predict(self, hist, u_state, map):
        """Return (K,T,2) future E positions in world frame."""
        raise NotImplementedError


def _rot(th):
    """2D rotation matrix."""
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]])


def to_ego(p, u):
    """World points to U ego frame."""
    return (p - u[:2]) @ _rot(u[2])


def from_ego(p, u):
    """U ego-frame points to world frame."""
    return p @ _rot(u[2]).T + u[:2]

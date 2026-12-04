"""Planar acceleration controller driven only by current state estimates."""
import numpy as np


class DroneController:
    """PD tracking plus estimated UGV acceleration feedforward.

    All vectors are 2D and world aligned. Offset is desired drone position
    minus UGV position; zero means overhead following. Assumes a low-level
    controller executes horizontal acceleration. No reference path is used.
    """

    def __init__(self, kp=1.2, kv=2.0, max_acceleration=3.0, offset=(0., 0.)):
        if not np.isfinite([kp, kv, max_acceleration]).all() or min(kp, kv, max_acceleration) <= 0:
            raise ValueError('Gains and acceleration limit must be finite and positive')
        self.kp, self.kv, self.max_acceleration = kp, kv, max_acceleration
        self.offset = self._vector(offset)

    @staticmethod
    def _vector(value):
        value = np.asarray(value, dtype=float)
        if value.shape != (2,) or not np.isfinite(value).all():
            raise ValueError('Expected a finite 2D vector')
        return value.copy()

    def command(self, drone_position, drone_velocity, ugv_position,
                ugv_velocity, ugv_acceleration=None):
        """Return bounded horizontal acceleration in m/s².

        Pass current estimates, not raw pixels or true states. UGV velocity
        and optional acceleration come from the position-based UGV estimator.
        If acceleration is unavailable, feedforward defaults to zero.
        """
        pd, vd, pg, vg = map(self._vector, [drone_position, drone_velocity,
                                           ugv_position, ugv_velocity])
        ag = np.zeros(2) if ugv_acceleration is None else self._vector(ugv_acceleration)
        u = ag + self.kp * (pg + self.offset - pd) + self.kv * (vg - vd)
        return u * min(1., self.max_acceleration / max(np.linalg.norm(u), 1e-12))

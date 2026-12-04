"""Planar GPS/accelerometer fusion using GTSAM iSAM2.

State: [px, py, vx, vy, bax, bay]. Body and world axes are aligned;
there is no heading, attitude, or altitude state. IMU samples are horizontal
specific force (equal to horizontal acceleration under this assumption).
"""
import numpy as np
import gtsam


class DroneEstimator:
    """Incremental factor graph; one state per IMU interval.

    `step(imu, gps)` consumes the interval's average acceleration and an
    optional GPS position at the END of that interval. Noise parameters are
    standard deviations; bias_walk is per sqrt(second).
    """

    def __init__(self, gps, dt=0.1, imu_sigma=0.1, gps_sigma=0.3,
                 bias_walk=0.005, velocity_sigma=1.0, bias_sigma=0.2):
        if min(dt, imu_sigma, gps_sigma, bias_walk, velocity_sigma, bias_sigma) <= 0:
            raise ValueError("Time interval and noise standard deviations must be positive")
        self.dt, self.gps_sigma = dt, gps_sigma
        self.F = np.eye(6)
        self.F[:2, 2:4] = dt * np.eye(2)
        self.F[:2, 4:] = -0.5 * dt**2 * np.eye(2)
        self.F[2:4, 4:] = -dt * np.eye(2)
        self.B = np.vstack([0.5 * dt**2 * np.eye(2), dt * np.eye(2), np.zeros((2, 2))])
        # A small integration-error floor makes the otherwise rank-deficient
        # interval acceleration covariance positive definite for GTSAM.
        Q = imu_sigma**2 * self.B @ self.B.T
        Q += np.diag([1e-10] * 2 + [1e-8] * 2 + [bias_walk**2 * dt] * 2)
        self.Q = Q
        self.motion_noise = gtsam.noiseModel.Gaussian.Covariance(Q)
        self.gps_noise = gtsam.noiseModel.Isotropic.Sigma(2, gps_sigma)
        params = gtsam.ISAM2Params()
        # QR avoids loss of precision from the tightly constrained motion
        # directions when forming normal equations.
        params.setFactorization("QR")
        self.solver = gtsam.ISAM2(params)
        self.k = 0
        self.x = np.r_[self._vector(gps), np.zeros(4)]
        graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
        key = gtsam.symbol('d', 0)
        prior_noise = gtsam.noiseModel.Diagonal.Sigmas(
            np.array([gps_sigma] * 2 + [velocity_sigma] * 2 + [bias_sigma] * 2))
        graph.add(gtsam.PriorFactorVector(key, self.x, prior_noise))
        values.insert(key, self.x)
        self.solver.update(graph, values)

    @staticmethod
    def _vector(value):
        value = np.asarray(value, dtype=float)
        if value.shape != (2,) or not np.isfinite(value).all():
            raise ValueError("Measurement must be a finite 2D vector")
        return value.copy()

    def step(self, imu, gps=None):
        """Add an IMU transition and optional world-frame GPS measurement."""
        imu = self._vector(imu)
        gps = None if gps is None else self._vector(gps)
        prev, curr = gtsam.symbol('d', self.k), gtsam.symbol('d', self.k + 1)
        F, B = self.F, self.B

        def motion_error(factor, values, H):
            if H is not None:
                H[0], H[1] = np.asfortranarray(-F), np.eye(6, order='F')
            return values.atVector(curr) - F @ values.atVector(prev) - B @ imu

        graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
        graph.add(gtsam.CustomFactor(self.motion_noise, [prev, curr], motion_error))
        values.insert(curr, F @ self.x + B @ imu)
        if gps is not None:
            def gps_error(factor, state, H):
                if H is not None:
                    H[0] = np.asfortranarray(np.eye(2, 6))
                return state.atVector(curr)[:2] - gps
            graph.add(gtsam.CustomFactor(self.gps_noise, [curr], gps_error))
        self._add_step_factors(graph, values, curr)
        self.solver.update(graph, values)
        self.k += 1
        self.x = self.solver.calculateEstimateVector(curr).copy()
        return self.x.copy()

    def _add_step_factors(self, graph, values, drone_key):
        """Extension point for jointly estimated objects and relative sensors."""

    @property
    def covariance(self):
        """Current 6x6 marginal covariance."""
        return self.solver.marginalCovariance(gtsam.symbol('d', self.k))

    @property
    def position(self):
        return self.x[:2].copy()

    @property
    def velocity(self):
        return self.x[2:4].copy()

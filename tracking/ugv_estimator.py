"""Joint planar drone/UGV estimation from IMU, GPS and body-frame vision."""
import numpy as np
import gtsam
from tracking.drone_estimator import DroneEstimator


class UGVEstimator(DroneEstimator):
    """Joint iSAM2 graph retaining drone/UGV correlations.

    Drone state `x`: [px, py, vx, vy, bax, bay].
    UGV state `ugv`: [px, py, vx, vy, ax, ay], all in the world frame.
    Body and world axes are aligned; vision measures p_ugv - p_drone.
    One synchronized interval per step; gps and vision may each be None.
    """

    def __init__(self, gps, vision, dt=0.1, vision_sigma=0.1,
                 acceleration_walk=0.2, ugv_velocity_sigma=2.0,
                 ugv_acceleration_sigma=1.0, **drone_options):
        if min(vision_sigma, acceleration_walk, ugv_velocity_sigma,
               ugv_acceleration_sigma) <= 0:
            raise ValueError('UGV noise standard deviations must be positive')
        vision = self._vector(vision)
        super().__init__(gps, dt=dt, **drone_options)
        self.Fg = np.eye(6)
        self.Fg[:2, 2:4] = dt * np.eye(2)
        self.Fg[:2, 4:] = 0.5 * dt**2 * np.eye(2)
        self.Fg[2:4, 4:] = dt * np.eye(2)
        # Continuous white jerk: acceleration is a random walk. Integrating
        # it over dt also induces correlated position/velocity uncertainty.
        q1 = np.array([[dt**5/20, dt**4/8, dt**3/6],
                       [dt**4/8, dt**3/3, dt**2/2],
                       [dt**3/6, dt**2/2, dt]])
        self.Qg = acceleration_walk**2 * np.kron(q1, np.eye(2))
        self.ugv_noise = gtsam.noiseModel.Gaussian.Covariance(self.Qg)
        self.vision_noise = gtsam.noiseModel.Isotropic.Sigma(2, vision_sigma)
        self.vision_sigma = vision_sigma
        self.ugv = np.r_[self.position + vision, np.zeros(4)]
        graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
        key = gtsam.symbol('g', 0)
        values.insert(key, self.ugv)
        # Only velocity and acceleration get independent priors. The UGV's
        # absolute position is anchored through vision and the uncertain drone.
        def motion_prior(factor, state, H):
            if H is not None:
                H[0] = np.asfortranarray(np.eye(6)[2:])
            return state.atVector(key)[2:]
        noise = gtsam.noiseModel.Diagonal.Sigmas(np.array(
            [ugv_velocity_sigma]*2 + [ugv_acceleration_sigma]*2))
        graph.add(gtsam.CustomFactor(noise, [key], motion_prior))
        self._add_vision(graph, gtsam.symbol('d', 0), key, vision)
        self.solver.update(graph, values)
        self.x = self.solver.calculateEstimateVector(gtsam.symbol('d', 0)).copy()
        self.ugv = self.solver.calculateEstimateVector(key).copy()

    def _add_vision(self, graph, drone_key, ugv_key, measurement):
        def error(factor, state, H):
            if H is not None:
                H[0] = np.asfortranarray(-np.eye(2, 6))
                H[1] = np.asfortranarray(np.eye(2, 6))
            return (state.atVector(ugv_key)[:2]
                    - state.atVector(drone_key)[:2] - measurement)
        graph.add(gtsam.CustomFactor(self.vision_noise, [drone_key, ugv_key], error))

    def _add_step_factors(self, graph, values, drone_key):
        prev, curr = gtsam.symbol('g', self.k), gtsam.symbol('g', self.k + 1)
        F = self.Fg
        def error(factor, state, H):
            if H is not None:
                H[0], H[1] = np.asfortranarray(-F), np.eye(6, order='F')
            return state.atVector(curr) - F @ state.atVector(prev)
        graph.add(gtsam.CustomFactor(self.ugv_noise, [prev, curr], error))
        values.insert(curr, F @ self.ugv)
        if self._vision is not None:
            self._add_vision(graph, drone_key, curr, self._vision)

    def step(self, imu, gps=None, vision=None):
        """IMU over interval; optional GPS and body-relative vision at its end.

        Returns global UGV [position, velocity, acceleration]. Drone estimate
        remains available as `x`, `position`, `velocity`, and `covariance`.
        """
        self._vision = None if vision is None else self._vector(vision)
        super().step(imu, gps)
        self.ugv = self.solver.calculateEstimateVector(gtsam.symbol('g', self.k)).copy()
        return self.ugv.copy()

    @property
    def ugv_covariance(self):
        """6x6 global position/velocity/acceleration marginal covariance."""
        return self.solver.marginalCovariance(gtsam.symbol('g', self.k))

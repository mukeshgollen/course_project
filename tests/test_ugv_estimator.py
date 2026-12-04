import unittest
import numpy as np
from tracking.ugv_estimator import UGVEstimator


class UGVEstimatorTests(unittest.TestCase):
    def test_joint_graph_matches_gaussian_reference(self):
        est = UGVEstimator([1., 2.], [3., -1.])
        x = np.r_[est.x, est.ugv]
        P = np.zeros((12, 12))
        P[:6, :6] = est.covariance
        P[6:8, 6:8] = P[:2, :2] + est.vision_sigma**2 * np.eye(2)
        P[8:10, 8:10] = 4 * np.eye(2)
        P[10:, 10:] = np.eye(2)
        P[:6, 6:8] = P[:6, :2]
        P[6:8, :6] = P[:2, :6]
        np.testing.assert_allclose(est.ugv_covariance, P[6:, 6:], atol=1e-7)
        F, Q = np.zeros((12, 12)), np.zeros((12, 12))
        F[:6, :6], F[6:, 6:] = est.F, est.Fg
        Q[:6, :6], Q[6:, 6:] = est.Q, est.Qg
        rng = np.random.default_rng(42)
        for k in range(1, 61):
            imu = rng.normal(0, 0.1, 2)
            gps = rng.normal(0, 0.3, 2) if k % 10 == 0 else None
            vision = rng.normal(0, 0.1, 2) if k % 4 != 0 else None
            x = F @ x
            x[:6] += est.B @ imu
            P = F @ P @ F.T + Q
            for measurement, H, R in [
                (gps, np.eye(2, 12), est.gps_sigma**2 * np.eye(2)),
                (vision, np.hstack([-np.eye(2, 6), np.eye(2, 6)]),
                 est.vision_sigma**2 * np.eye(2))]:
                if measurement is not None:
                    K = np.linalg.solve(H @ P @ H.T + R, H @ P).T
                    x += K @ (measurement - H @ x)
                    P = (np.eye(12) - K @ H) @ P
            est.step(imu, gps, vision)
            np.testing.assert_allclose(np.r_[est.x, est.ugv], x, atol=2e-6)
            np.testing.assert_allclose(est.ugv_covariance, P[6:, 6:], atol=2e-6)

    def test_recovers_global_velocity_and_acceleration(self):
        est = UGVEstimator([0., 0.], [5., -2.], gps_sigma=0.02,
                           vision_sigma=0.02, acceleration_walk=0.005)
        p, v, a = np.array([5., -2.]), np.array([0.5, 0.2]), np.array([0.03, -0.02])
        for k in range(1, 201):
            p += est.dt * v + 0.5 * est.dt**2 * a
            v += est.dt * a
            est.step([0., 0.], [0., 0.] if k % 10 == 0 else None, p)
        np.testing.assert_allclose(est.ugv[:2], p, atol=0.01)
        np.testing.assert_allclose(est.ugv[2:4], v, atol=0.01)
        np.testing.assert_allclose(est.ugv[4:], a, atol=0.01)


if __name__ == '__main__':
    unittest.main()

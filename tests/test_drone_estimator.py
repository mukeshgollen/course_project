"""Run with: python -m unittest discover -s tests -v."""
import unittest
import numpy as np
from tracking.drone_estimator import DroneEstimator


class DroneEstimatorTests(unittest.TestCase):
    def test_matches_linear_gaussian_reference_with_gps_gaps(self):
        """Check both factor Jacobians and covariance against exact filtering."""
        est = DroneEstimator([1., -2.])
        x, P = est.x.copy(), est.covariance.copy()
        H = np.eye(2, 6)
        rng = np.random.default_rng(13)
        for k in range(1, 51):
            imu = rng.normal(0, 0.2, 2)
            gps = rng.normal(0, 0.3, 2) if k % 7 == 0 else None
            x = est.F @ x + est.B @ imu
            P = est.F @ P @ est.F.T + est.Q
            if gps is not None:
                R = est.gps_sigma**2 * np.eye(2)
                K = np.linalg.solve(H @ P @ H.T + R, H @ P).T
                x += K @ (gps - H @ x)
                P = (np.eye(6) - K @ H) @ P
            est.step(imu, gps)
            np.testing.assert_allclose(est.x, x, atol=1e-7)
            np.testing.assert_allclose(est.covariance, P, atol=1e-7)

    def test_intermittent_gps_recovers_accelerometer_bias(self):
        rng = np.random.default_rng(7)
        bias = np.array([0.15, -0.1])
        p, v = np.zeros(2), np.zeros(2)
        est = DroneEstimator(p, gps_sigma=0.05, imu_sigma=0.02,
                             bias_walk=0.0001)
        for k in range(1, 301):
            a = np.array([0.1 * np.sin(k * 0.05), 0.05 * np.cos(k * 0.03)])
            p += est.dt * v + 0.5 * est.dt**2 * a
            v += est.dt * a
            imu = a + bias + rng.normal(0, 0.02, 2)
            gps = p + rng.normal(0, 0.05, 2) if k % 10 == 0 else None
            est.step(imu, gps)
        np.testing.assert_allclose(est.x[4:], bias, atol=0.015)
        np.testing.assert_allclose(est.position, p, atol=0.12)
        np.testing.assert_allclose(est.velocity, v, atol=0.06)

    def test_bad_measurements_do_not_advance_estimator(self):
        est = DroneEstimator([0., 0.])
        for imu, gps in [([1.], None), ([0., 0.], [np.nan, 0.])]:
            with self.assertRaises(ValueError):
                est.step(imu, gps)
        self.assertEqual(est.k, 0)


if __name__ == '__main__':
    unittest.main()

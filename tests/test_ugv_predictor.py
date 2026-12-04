import unittest
import numpy as np
from tracking.ugv_predictor import UGVTrajectoryPredictor
from tracking.run_tracking_environment import simulate
from tracking.tracking_environment import TrackingConfig
from tracking.evaluate_predictions import evaluate


class PredictorTests(unittest.TestCase):
    def test_constant_acceleration_mean_and_integrated_covariance(self):
        predictor = UGVTrajectoryPredictor(dt=0.1, horizon=2., acceleration_walk=0.2)
        state = np.array([1., 2., 0.5, -1., 0.1, 0.2])
        means, cov = predictor.predict(state, np.zeros((6, 6)))
        t = predictor.times
        np.testing.assert_allclose(means[:, :2], state[:2]+t[:, None]*state[2:4]+0.5*t[:, None]**2*state[4:])
        np.testing.assert_allclose(means[:, 2:4], state[2:4]+t[:, None]*state[4:])
        np.testing.assert_allclose(cov[:, 0, 0], 0.2**2*t**5/20, atol=1e-12)
        np.testing.assert_allclose(cov[:, 0, 2], 0.2**2*t**4/8, atol=1e-12)
        np.testing.assert_allclose(cov[:, 4, 4], 0.2**2*t, atol=1e-12)

    def test_full_covariance_and_no_input_mutation(self):
        predictor = UGVTrajectoryPredictor(horizon=1., acceleration_walk=0.)
        P = np.eye(6)
        P[0, 2] = P[2, 0] = 0.4
        original = P.copy()
        _, cov = predictor.predict(np.zeros(6), P)
        np.testing.assert_allclose(cov[-1, 0, 0], 1+1+0.25+0.8)
        np.testing.assert_array_equal(P, original)

    def test_forecast_does_not_change_with_future_simulation(self):
        predictor = UGVTrajectoryPredictor(horizon=1.)
        short = simulate('random_walk', TrackingConfig(duration=2.), predictor=predictor)
        long = simulate('random_walk', TrackingConfig(duration=4.), predictor=predictor)
        np.testing.assert_allclose(short['prediction_mean'], long['prediction_mean'][:21])
        np.testing.assert_allclose(short['prediction_cov'], long['prediction_cov'][:21])
        metrics = evaluate(long, warmup=1.)
        self.assertEqual(metrics['origins'][-1], 30)
        self.assertTrue(np.isfinite(metrics['rmse']).all())

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            UGVTrajectoryPredictor(dt=0.1, horizon=0.35)
        with self.assertRaises(ValueError):
            UGVTrajectoryPredictor().predict(np.zeros(6), -np.eye(6))


if __name__ == '__main__':
    unittest.main()

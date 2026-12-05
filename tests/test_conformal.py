import unittest
import numpy as np
from tracking.conformal.calibrate import threshold
from tracking.conformal.channel import ages
from tracking.conformal.margins import Margins
from tracking.forecasting.dataset import FUTURE


class ConformalTests(unittest.TestCase):
    def test_one_draw_is_split_conformal(self):
        scores = np.random.default_rng(0).permutation(99)+1.0
        self.assertEqual(threshold(scores, 0.05), 95.0)  # ceil(100*0.95)
        self.assertEqual(threshold(scores[:10], 0.05), np.inf)

    def test_coverage_with_redrawn_noise(self):
        rng = np.random.default_rng(1)
        covered = []
        for _ in range(400):
            clean = rng.standard_t(4, (200, 1))
            q = threshold(np.abs(clean+rng.normal(size=(200, 4))), 0.1)
            covered.append(np.mean(np.abs(rng.standard_t(4, 500)+rng.normal(size=500)) <= q))
        self.assertAlmostEqual(np.mean(covered), 0.9, delta=0.01)

    def test_packet_ages_respect_latency_and_horizon(self):
        age, lost = ages(np.random.default_rng(0), 10000, latency=2, loss=0.9, k=5)
        np.testing.assert_array_equal(age, 2+lost)
        self.assertEqual((age+5).max(), FUTURE)
        np.testing.assert_array_equal(ages(np.random.default_rng(0), 5, 0, 0.0, 1)[0], 0)

    def test_margins_grow_with_forecast_depth(self):
        rng = np.random.default_rng(2)
        depth = np.arange(1, FUTURE+1)
        error = np.abs(rng.normal(size=(500, 4, FUTURE)))*depth
        margins = Margins(error, error, np.ones_like(error)*depth)
        radii = margins.radii(1, np.array([2, 8]), np.array([2., 8.]), recalibrated=1.0)
        self.assertGreater(radii['fixed'][1], radii['fixed'][0])
        self.assertAlmostEqual(radii['scaled'][1]/radii['scaled'][0], 4, delta=0.3)
        np.testing.assert_array_equal(radii['nominal'], margins.nominal(1))


if __name__ == '__main__':
    unittest.main()

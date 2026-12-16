import unittest
import numpy as np
from tracking.planning.friendly import drive, path_reference, swept_clearance
from tracking.planning.mpc import MPC, MPCConfig, gaussian_margins
from tracking.tracking_environment import ObstacleWorld


class MPCTests(unittest.TestCase):
    def test_gaussian_margin_grows_with_uncertainty_and_confidence(self):
        covariance = np.tile(np.eye(2)*0.04, (15, 1, 1))
        base = gaussian_margins(covariance, 0.05)
        self.assertTrue(np.all(gaussian_margins(covariance, 0.01) > base))
        self.assertTrue(np.all(gaussian_margins(covariance*4, 0.05) > base))
        np.testing.assert_allclose(base, np.sqrt(-2*np.log(0.05/15))*0.2)

    def test_exclusion_radius_adds_vehicle_radii_and_margin(self):
        radii = MPC().enemy_radii(np.full(15, 1.0))
        np.testing.assert_allclose(radii, 0.3+0.3+0.1+1.0)

    def test_feasible_plan_respects_constraints(self):
        mpc = MPC()
        p = np.array([2., 2.])
        reference = p + np.column_stack([np.arange(1, 16)*0.16, np.zeros(15)])
        enemy = np.tile([4., 2.], (15, 1))
        margin = np.full(15, 0.3)
        result = mpc.solve(p, reference, enemy, margin, np.array([[4, 4, 0.5]]))
        self.assertTrue(result['feasible'])
        self.assertEqual(result['share'], 1.0)
        self.assertTrue(np.all(np.linalg.norm(result['plan']-enemy, axis=1) >= result['enemy_radii']-1e-5))
        velocity = np.diff(np.vstack([p, result['plan']]), axis=0)/mpc.cfg.dt
        self.assertLessEqual(np.linalg.norm(velocity, axis=1).max(), mpc.cfg.max_speed+1e-6)

    def test_a_larger_margin_keeps_the_plan_further_away(self):
        p = np.array([2., 2.])
        reference = p + np.column_stack([np.arange(1, 16)*0.16, np.zeros(15)])
        enemy = np.tile([4., 2.3], (15, 1))
        gap = []
        for margin in (0.0, 0.8):
            plan = MPC().solve(p, reference, enemy, np.full(15, margin), np.empty((0, 3)))['plan']
            gap.append(np.linalg.norm(plan-enemy, axis=1).min())
        self.assertGreater(gap[1], gap[0])

    def test_unreachable_margin_is_relaxed_before_stopping(self):
        # The enemy sits on the vehicle: no margin is feasible, so the plan flees or stops.
        mpc = MPC(MPCConfig(steps=3, max_iterations=30))
        pos = np.array([12., 12.])
        result = mpc.solve(pos, np.tile(pos, (3, 1)), np.tile(pos+[1.0, 0.], (3, 1)),
                           np.full(3, 3.0), np.empty((0, 3)))
        self.assertTrue(result['share'] < 1.0)
        if result['feasible']:
            self.assertEqual(result['status'], 'relaxed')
        else:
            np.testing.assert_array_equal(result['velocity'], np.zeros(2))


class FriendlyTests(unittest.TestCase):
    def test_reference_follows_route_at_speed(self):
        reference = path_reference([0, 0], [[10, 0]], 5, 0.2, 1.0)
        np.testing.assert_allclose(reference[:, 0], np.arange(1, 6)*0.2)

    def test_swept_clearance_catches_a_pass_between_samples(self):
        friendly = np.array([[0., 0.], [2., 0.]])
        enemy = np.array([[1., 0.1], [1., 0.1]])
        self.assertAlmostEqual(swept_clearance(friendly, enemy, 0.6)[0], 0.1-0.6)

    def test_vehicle_reaches_goal_when_the_enemy_is_far_away(self):
        world = ObstacleWorld(0.4)
        truth = np.tile([2., 22.], (400, 1))
        far = lambda n: (np.tile([2., 22.], (15, 1)), np.zeros(15))
        out = drive(world, truth, far, np.array([22., 2.]), np.array([[22., 12.], [2., 2.]]), first=0)
        self.assertGreaterEqual(out['goals_reached'], 1)
        self.assertGreater(out['clearance'].min(), 0)

    def test_vehicle_waits_without_information(self):
        world = ObstacleWorld(0.4)
        out = drive(world, np.tile([2., 2.], (40, 1)), lambda n: None,
                    np.array([22., 2.]), np.array([[2., 2.]]), first=0)
        np.testing.assert_array_equal(out['friendly'][:, :2], np.tile([22., 2.], (40, 1)))


if __name__ == '__main__':
    unittest.main()

import unittest
import numpy as np
from tracking.chance_mpc import ChanceConstrainedMPC, MPCConfig


class ChanceMPCTests(unittest.TestCase):
    def test_risk_and_uncertainty_inflate_exclusion(self):
        covariance = np.tile(np.eye(2)*0.04, (15, 1, 1))
        c = ChanceConstrainedMPC()
        looser = c.enemy_radii(covariance)
        tighter = ChanceConstrainedMPC(MPCConfig(horizon_risk=0.01)).enemy_radii(covariance)
        self.assertTrue(np.all(tighter > looser))
        self.assertTrue(np.all(c.enemy_radii(covariance*4) > looser))
        np.testing.assert_allclose(looser, 0.7+np.sqrt(-2*np.log(0.05/15))*0.2)

    def test_feasible_plan_respects_constraints(self):
        c = ChanceConstrainedMPC()
        p = np.array([2., 2.])
        ref = p + np.column_stack([np.arange(1, 16)*0.16, np.zeros(15)])
        enemy = np.tile([4., 2.], (15, 1))
        covariance = np.tile(np.eye(2)*0.01, (15, 1, 1))
        result = c.solve(p, ref, enemy, covariance, np.array([[4, 4, 0.5]]))
        self.assertTrue(result['feasible'])
        self.assertTrue(np.all(np.linalg.norm(result['plan']-enemy, axis=1) >= result['enemy_radii']-1e-5))
        velocity = np.diff(np.vstack([p, result['plan']]), axis=0)/c.cfg.dt
        self.assertLessEqual(np.linalg.norm(velocity, axis=1).max(), c.cfg.max_speed+1e-6)
        self.assertTrue(np.all(np.linalg.norm(result['plan']-[4,4], axis=1) >= 0.9-1e-5))

    def test_infeasible_problem_stops_and_reports(self):
        c = ChanceConstrainedMPC(MPCConfig(steps=3, max_iterations=20))
        pos = np.array([2., 2.])
        result = c.solve(pos, np.tile(pos, (3, 1)), np.tile(pos, (3, 1)),
                         np.tile(np.eye(2), (3, 1, 1)), np.empty((0, 3)))
        self.assertFalse(result['feasible'])
        np.testing.assert_array_equal(result['velocity'], np.zeros(2))


if __name__ == '__main__':
    unittest.main()

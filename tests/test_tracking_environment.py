import unittest
import numpy as np
from tracking.tracking_environment import TrackingConfig, ObstacleWorld, EnemyMotion, POLICIES
from tracking.run_tracking_environment import simulate, ellipse_geometry


class TrackingEnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = ObstacleWorld()

    def test_segment_collision_checks_prevent_tunneling(self):
        self.assertFalse(self.world.segment_free([3, 5], [7, 5]))
        self.assertFalse(self.world.segment_free([2, 2], [-1, 2]))
        self.assertTrue(self.world.segment_free([2, 2], [22, 2]))

    def test_all_policies_stay_free_and_move(self):
        cfg = TrackingConfig()
        for policy in POLICIES:
            with self.subTest(policy=policy):
                enemy = EnemyMotion(self.world, cfg, policy, seed=5)
                points = [enemy.state[:2].copy()]
                for _ in range(1000):
                    state = enemy.step()
                    self.assertTrue(self.world.segment_free(points[-1], state[:2]))
                    self.assertLessEqual(np.linalg.norm(state[2:4]), cfg.ugv_speed+1e-9)
                    points.append(state[:2].copy())
                self.assertGreater(np.max(np.linalg.norm(np.array(points)-points[0], axis=1)), 2)

    def test_periodic_policy_repeats_lap(self):
        enemy = EnemyMotion(self.world, TrackingConfig(), 'periodic')
        initial = enemy.state[:2].copy()
        for _ in range(enemy.periodic_steps):
            enemy.step()
        np.testing.assert_allclose(enemy.state[:2], initial, atol=1e-8)

    def test_random_policy_is_reproducible(self):
        a = EnemyMotion(self.world, TrackingConfig(), 'random_walk', seed=8)
        b = EnemyMotion(self.world, TrackingConfig(), 'random_walk', seed=8)
        for _ in range(30):
            np.testing.assert_array_equal(a.step(), b.step())

    def test_shared_start_schedules_and_finite_estimates(self):
        data = simulate('zigzag', TrackingConfig(duration=3.))
        np.testing.assert_array_equal(data['ugv_true'][0, :2], data['drone_true'][0, :2])
        for sensor in ['gps', 'vision']:
            times = data['time'][np.isfinite(data[sensor]).all(axis=1)]
            np.testing.assert_allclose(np.diff(times), 1.)
        for key in ['ugv_est', 'drone_est', 'commands']:
            self.assertTrue(np.isfinite(data[key]).all())
        for name in ['ugv', 'drone']:
            covariance = data[name+'_position_cov']
            self.assertEqual(covariance.shape, (len(data['time']), 2, 2))
            self.assertTrue((np.linalg.eigvalsh(covariance) > 0).all())
        self.assertLessEqual(np.max(np.linalg.norm(data['commands'], axis=1)), 3.+1e-9)

    def test_invalid_sampling_frequency(self):
        with self.assertRaises(ValueError):
            TrackingConfig(vision_hz=20.)

    def test_uncertainty_ellipse_geometry(self):
        angle = np.pi/6
        rotation = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]])
        width, height, degrees = ellipse_geometry(rotation @ np.diag([4., 1.]) @ rotation.T)
        self.assertAlmostEqual(width, 4*np.sqrt(5.991464547107979))
        self.assertAlmostEqual(height, 2*np.sqrt(5.991464547107979))
        self.assertAlmostEqual(degrees % 180, 30.)


if __name__ == '__main__':
    unittest.main()

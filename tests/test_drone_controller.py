import unittest
import numpy as np
from tracking.drone_controller import DroneController


class ControllerTests(unittest.TestCase):
    def test_constant_velocity_target_converges(self):
        c = DroneController()
        p, v = np.array([-2., 1.]), np.zeros(2)
        pg, vg = np.zeros(2), np.array([0.5, -0.2])
        for _ in range(300):
            u = c.command(p, v, pg, vg)
            p += 0.1*v + 0.005*u
            v += 0.1*u
            pg += 0.1*vg
        np.testing.assert_allclose(p, pg, atol=1e-6)
        np.testing.assert_allclose(v, vg, atol=1e-6)

    def test_saturation_and_offset(self):
        c = DroneController(offset=(1., 0.))
        np.testing.assert_allclose(c.command([1, 0], [0, 0], [0, 0], [0, 0]), [0, 0])
        u = c.command([0, 0], [0, 0], [100, 100], [0, 0])
        self.assertAlmostEqual(np.linalg.norm(u), 3.)

    def test_feedforward_at_zero_error(self):
        c = DroneController()
        a = np.array([0.1, -0.2])
        np.testing.assert_allclose(c.command([0, 0], [1, 0], [0, 0], [1, 0], a), a)


if __name__ == '__main__':
    unittest.main()

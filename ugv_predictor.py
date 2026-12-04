"""Causal Gaussian UGV forecasts for a planner; no future observations required."""
import numpy as np


class UGVTrajectoryPredictor:
    """Propagate [px, py, vx, vy, ax, ay] with white-jerk process noise.

    Returns horizon_steps+1 means/covariances, INCLUDING the input at index 0.
    acceleration_walk has units m/s²/sqrt(s). Predictions have no measurement
    updates, obstacle map, policy information, or future true states.
    """
    def __init__(self, dt=0.1, horizon=3.0, acceleration_walk=0.03):
        if not np.isfinite([dt, horizon, acceleration_walk]).all() or min(dt, horizon) <= 0 or acceleration_walk < 0:
            raise ValueError('Require finite dt/horizon > 0 and acceleration_walk >= 0')
        steps = horizon/dt
        if not np.isclose(steps, round(steps)):
            raise ValueError('horizon must be an integer multiple of dt')
        self.times = np.arange(int(round(steps))+1)*dt
        self.F = np.eye(6)
        self.F[:2, 2:4] = dt*np.eye(2)
        self.F[:2, 4:] = 0.5*dt**2*np.eye(2)
        self.F[2:4, 4:] = dt*np.eye(2)
        q = np.array([[dt**5/20, dt**4/8, dt**3/6],
                      [dt**4/8, dt**3/3, dt**2/2],
                      [dt**3/6, dt**2/2, dt]])
        self.Q = acceleration_walk**2*np.kron(q, np.eye(2))

    def predict(self, state, covariance):
        state, covariance = np.asarray(state, float), np.asarray(covariance, float)
        if state.shape != (6,) or covariance.shape != (6, 6):
            raise ValueError('Expected a 6D state and full 6x6 covariance')
        if not np.isfinite(state).all() or not np.isfinite(covariance).all():
            raise ValueError('State and covariance must be finite')
        if not np.allclose(covariance, covariance.T) or np.linalg.eigvalsh(covariance).min() < -1e-9:
            raise ValueError('Covariance must be symmetric positive semidefinite')
        means = np.empty((len(self.times), 6))
        covariances = np.empty((len(self.times), 6, 6))
        means[0], covariances[0] = state, covariance
        for j in range(1, len(self.times)):
            means[j] = self.F @ means[j-1]
            p = self.F @ covariances[j-1] @ self.F.T + self.Q
            covariances[j] = 0.5*(p+p.T)
        return means, covariances

"""Receding-horizon MPC for a planar velocity-controlled friendly UGV.

The enemy enters only as one exclusion disk per horizon step: a forecast mean and a
safety radius. The radius can come from any margin method (conformal or Gaussian).
"""
from dataclasses import dataclass
import time
import numpy as np
from scipy.optimize import minimize


@dataclass
class MPCConfig:
    dt: float = 0.2
    steps: int = 15
    max_speed: float = 1.2
    friendly_radius: float = 0.3
    enemy_radius: float = 0.3
    margin: float = 0.1
    max_iterations: int = 100
    relaxations: tuple = (1.0, 0.75, 0.5, 0.25, 0.0)   # shares of the safety margin kept when infeasible


def gaussian_margins(covariance, risk):
    """Radius of the Gaussian confidence disk, with the horizon risk split over the steps.

    For chi-square with 2 dof the 1-epsilon quantile is -2 log(epsilon). Returns [N].
    """
    scale = -2*np.log(risk/len(covariance))
    return np.sqrt(scale*np.maximum(np.linalg.eigvalsh(covariance)[:, -1], 0))


class MPC:
    """Minimize path tracking and control effort subject to disk constraints.

    The friendly position is exact. Enemy inputs are the forecast means and safety
    margins at times dt, ..., steps*dt. The exclusion radius at step j is the sum of
    both vehicle radii, a fixed extra margin and the safety margin. Static obstacles
    are inflated by the friendly radius. SLSQP is a local optimizer.
    """
    def __init__(self, cfg=None):
        self.cfg = cfg or MPCConfig()
        c = self.cfg
        if c.steps < 1 or min(c.dt, c.max_speed, c.friendly_radius, c.enemy_radius) <= 0:
            raise ValueError('Invalid MPC horizon, dimensions or speed')
        self.A = np.kron(np.tril(np.ones((c.steps, c.steps)))*c.dt, np.eye(2))
        self.previous = np.zeros((c.steps, 2))
        self.last_velocity = np.zeros(2)

    def enemy_radii(self, margins):
        c = self.cfg
        return c.friendly_radius+c.enemy_radius+c.margin+np.asarray(margins, float)

    def solve(self, position, reference, enemy_mean, enemy_margin, obstacles, size=24.):
        c, N = self.cfg, self.cfg.steps
        p = np.asarray(position, float)
        ref = np.asarray(reference, float)
        enemy = np.asarray(enemy_mean, float)
        margin = np.asarray(enemy_margin, float)
        if p.shape != (2,) or ref.shape != (N, 2) or enemy.shape != (N, 2) or margin.shape != (N,):
            raise ValueError('MPC input dimensions do not match configured horizon')
        if not all(np.isfinite(x).all() for x in [p, ref, enemy, margin]):
            raise ValueError('MPC inputs must be finite')
        obs = np.asarray(obstacles, float).reshape(-1, 3)
        centers = np.concatenate([enemy[:, None, :], np.broadcast_to(obs[None, :, :2], (N, len(obs), 2))], axis=1)
        static = np.broadcast_to(obs[:, 2]+c.friendly_radius+c.margin, (N, len(obs)))
        limits = np.zeros((N, 1+len(obs)))
        D = np.eye(2*N)-np.eye(2*N, k=-2)
        last = np.r_[self.last_velocity, np.zeros(2*N-2)]
        def objective(u):
            residual = p+self.A.dot(u).reshape(N, 2)-ref
            changes = D@u-last
            cost = np.sum(residual**2)+4*np.sum(residual[-1]**2)+0.05*(u@u)+0.15*(changes@changes)
            weights = residual.copy()
            weights[-1] *= 5
            jac = 2*self.A.T@weights.ravel()+0.1*u+0.3*D.T@changes
            return cost, jac
        def constraints(u):
            points = p+(self.A@u).reshape(N, 2)
            difference = points[:, None, :]-centers
            disk = np.sum(difference**2, axis=2)-limits**2
            return np.r_[disk.ravel(), (points-c.friendly_radius).ravel(), (size-c.friendly_radius-points).ravel()]
        def jacobian(u):
            points = p+(self.A@u).reshape(N, 2)
            difference = points[:, None, :]-centers
            J = np.einsum('nmi,nij->nmj', 2*difference, self.A.reshape(N, 2, 2*N))
            return np.vstack([J.reshape(-1, 2*N), self.A, -self.A])
        # Component limits conservatively enforce the Euclidean speed limit.
        limit = c.max_speed/np.sqrt(2)
        initial = np.clip(np.diff(np.vstack([p, ref]), axis=0)/c.dt, -limit, limit)
        starts = [np.vstack([self.previous[1:], self.previous[-1]]), initial]
        away = p-enemy[0]
        away = c.max_speed*away/max(np.linalg.norm(away), 1e-9)
        starts.append(np.clip(np.tile(away, (N, 1)), -limit, limit))
        # Lateral initializations allow the nonconvex optimizer to choose a side
        # instead of remaining on a head-on collision line.
        direction = ref[-1]-p
        normal = np.array([-direction[1], direction[0]])/max(np.linalg.norm(direction), 1e-9)
        for sign in [1, -1]:
            curve = ref+sign*2*np.sin(np.linspace(0, np.pi, N))[:, None]*normal
            starts.append(np.clip(np.diff(np.vstack([p, curve]), axis=0)/c.dt, -limit, limit))
        start_time = time.perf_counter()
        accepted = None
        # If the full margin cannot be met, keep as much of it as is feasible.
        for share in c.relaxations:
            radii = self.enemy_radii(share*margin)
            limits[:] = np.column_stack([radii, static])
            for start in starts:
                result = minimize(objective, start.ravel(), jac=True, method='SLSQP',
                    bounds=[(-limit, limit)]*(2*N),
                    constraints={'type': 'ineq', 'fun': constraints, 'jac': jacobian},
                    options={'maxiter': c.max_iterations, 'ftol': 1e-5})
                if np.isfinite(result.x).all() and np.min(constraints(result.x)) >= -1e-5:
                    accepted = result
                    break
            if accepted is not None:
                break
        elapsed = time.perf_counter()-start_time
        if accepted is None:
            self.previous[:] = 0
            self.last_velocity[:] = 0
            return dict(velocity=np.zeros(2), plan=np.tile(p, (N, 1)), feasible=False,
                        solve_seconds=elapsed, enemy_radii=self.enemy_radii(margin), share=0.0,
                        status='infeasible_stop')
        self.previous = accepted.x.reshape(N, 2)
        self.last_velocity = self.previous[0].copy()
        return dict(velocity=self.last_velocity.copy(), plan=p+(self.A@accepted.x).reshape(N, 2),
                    feasible=True, solve_seconds=elapsed, enemy_radii=radii, share=share,
                    status='feasible' if share == 1 else 'relaxed')

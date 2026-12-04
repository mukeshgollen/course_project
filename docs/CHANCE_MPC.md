# Friendly UGV with chance-constrained MPC

```bash
source .venv-estimation/bin/activate
pip install -r requirements-estimation.txt
python -m tracking.run_friendly_mpc --policy periodic --no-show --mp4
```

Outputs: `results/friendly_mpc/periodic.png`, `.mp4`, `.npz`, and `.json`.
Choose another enemy policy with `--policy zigzag`, `random_walk`, or `waypoints`.
Use `--risk 0.01` for a tighter nominal horizon risk budget.

## Scene and information flow

The enemy and drone retain their shared initial position, existing controller,
GTSAM estimation, and noise settings. A friendly ground UGV starts at (22, 2)
and aims for (2, 2), producing an opposing encounter with the periodic enemy.
Friendly position is assumed exactly known. The friendly obeys the 2D
single-integrator model `p_next = p + dt*v_command`; there is no heading or
acceleration state and ideal velocity execution permits immediate stopping.

The enemy/drone simulation records causal forecasts. The friendly planner then
replays them in timestamp order, seeing only the forecast issued at its current
time. This is equivalent to concurrent execution for these independent enemy
policies: the enemy does not react to the friendly. Future true positions are
used only in collision audits and visualization, never in planning. Interactive
pursuit/evasion policies would require an integrated simulator loop instead.

`tracking/chance_mpc.py` is the standalone planner. `tracking/run_friendly_mpc.py` supplies the
scene, static A* reference path, receding-horizon execution and results. The
MP4 includes the friendly UGV in green, its current planned path, and its goal.

## Optimization

Default settings in `MPCConfig`:

- Prediction/control interval: 0.2 s; horizon: 15 steps (3 s).
- Replan rate: 5 Hz; execution checks: 10 Hz.
- Maximum speed: 1.2 m/s. Component bounds ±1.2/sqrt(2) conservatively enforce
  this Euclidean limit; maximum axis-aligned speed is consequently 0.849 m/s.
- Friendly/enemy radii: 0.3 m each; additional margin: 0.1 m.
- Horizon collision-risk budget: 0.05, equally divided among 15 times.

Decision variables are the 15 future 2D velocities. Positions follow by
integration. The objective penalizes deviation from the static path reference,
terminal deviation, velocity effort and changes in commanded velocity.
Constraints enforce map bounds, inflated static obstacle avoidance, and the
dynamic enemy exclusion regions below. SLSQP solves this nonconvex problem with
analytic derivatives and warm starts; lateral alternative initializations help
with head-on encounters. This is a local optimizer, not a global optimality
claim. Solve times are logged; there is no hard real-time deadline enforcement.

## Chance constraint

At prediction step j, let the enemy position have Gaussian mean mu_j and
covariance Sigma_j. For N steps assign epsilon_j = horizon_risk/N. Define

`rho_j = sqrt(-2*log(epsilon_j) * lambda_max(Sigma_j))`.

The disk centered at mu_j with radius rho_j contains the Gaussian confidence
ellipse with probability 1-epsilon_j (chi-squared, two degrees of freedom).
Enforce

`||p_friendly,j - mu_j|| >= r_friendly + r_enemy + margin + rho_j`.

This is a conservative sufficient collision chance constraint for a deterministic
friendly position. A union bound limits risk at the N sampled times to the
horizon budget without requiring independence across those times. It does not
bound continuous-time collision probability or accumulated mission risk.
Only enemy estimation/prediction uncertainty is included. Friendly localization
uncertainty would require a relative covariance model, including correlations.

The confidence regions are conditional on calibrated Gaussian forecasts. Our
baseline predictor undercovers abrupt maneuvers, as documented in the prediction
experiment; this implementation does not convert that model into a formal
real-world safety guarantee. The planner uses no true enemy states.

## Infeasibility, collision checks and evaluation

If no feasible candidate is found, the friendly stops and logs `mpc_feasible=False`.
Stopping is a fallback, not a chance-constrained solution and not a guarantee
against an approaching enemy. Each executed segment is checked against inflated
static obstacles and map bounds; a failed check also commands a stop. Enemy
collisions are audited separately after execution using interpolated relative
motion between simulation samples. These checks expose failures instead of
clipping the robot out of a collision or hiding infeasible steps.

Reported metrics include minimum true enemy surface clearance, collision flag,
whether the goal was ever reached, final distance, infeasible replan count,
and mean/max solve time. All three agents' trajectories and estimates, forecasts,
MPC plans, constraints' radii, timings and flags are saved in the NPZ file.

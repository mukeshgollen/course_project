# Standalone drone state estimation

This component is independent of the existing simulator and target tracker.
It uses GTSAM iSAM2 to estimate `[px, py, vx, vy, bax, bay]` from horizontal
accelerometer readings and intermittent world-frame GPS positions.

Only 2D translation is modeled. There is no heading, attitude, or altitude
state. Body axes are assumed aligned with world axes: under this assumption,
horizontal specific force equals horizontal acceleration. Raw measurements
from a tilted drone require an external attitude transformation and gravity
compensation before using this planar estimator.

## Install and use

```bash
python3 -m venv .venv-estimation
source .venv-estimation/bin/activate
pip install -r requirements-estimation.txt
python -m unittest discover -s tests -v
python -m tracking.plot_drone_estimation
```

The demo simulates 60 seconds of planar motion with a 10 Hz IMU and 1 Hz GPS.
It saves `results/estimation/drone_estimation.png` and opens the plot: trajectory and GPS
samples, position error, velocity, and accelerometer bias. These are online
estimates, not retrospectively smoothed trajectories. For a terminal without a
display, use `python -m tracking.plot_drone_estimation --no-show`. Adjust the GPS interval
with `--gps-every 20` (0.5 Hz at the default IMU rate).

```python
from tracking.drone_estimator import DroneEstimator

est = DroneEstimator(gps=[0.0, 0.0], dt=0.1)
# Average body-frame horizontal acceleration over [t0, t1], in m/s^2.
# GPS is the position at t1 in meters; pass None between GPS updates.
state = est.step(imu=[0.2, -0.1], gps=None)
state = est.step(imu=[0.18, -0.08], gps=[0.02, -0.01])
position = est.position
velocity = est.velocity
bias = state[4:]
covariance = est.covariance
```

## Factors and timing

Initialize position using the first noisy GPS reading. Velocity and bias start
at zero with configurable prior uncertainty; no true state is supplied.
For each fixed-duration interval, add a six-dimensional motion/bias factor:

- `p_next = p + dt*v + 0.5*dt**2*(imu - bias)`
- `v_next = v + dt*(imu - bias)`
- `bias_next = bias + bias_noise`

Add a two-dimensional position factor `gps - p_next` only when GPS is supplied.
The implementation uses analytic Jacobians for these linear factors.
Accelerometer standard deviation is per interval sample, GPS standard deviation
is per measurement, and bias random-walk standard deviation is per sqrt(second).
The process covariance preserves the position/velocity correlation from the
shared acceleration error. Small integration-error floors keep it nonsingular.

Call once per IMU interval, including intervals without GPS. This version assumes
fixed sampling, synchronized measurements, and independent Gaussian sensor noise;
it does not handle delayed GPS insertion or outliers. iSAM2 retains the full
trajectory, so memory grows with runtime; fixed-lag marginalization is not yet
implemented. Simulator integration and controller changes are intentionally
outside this component.

## Joint global UGV estimation

`tracking/ugv_estimator.py` extends the drone graph with UGV states
`[px, py, vx, vy, ax, ay]` in the fixed world frame. This is the planar
translational approximation, not the simulator's heading-based unicycle model.
No enemy controls, heading, or true state are supplied to the estimator.
Acceleration follows a random walk driven by continuous white jerk. Its
integrated covariance includes position/velocity/acceleration correlations.
`acceleration_walk` is acceleration random-walk standard deviation per
sqrt(second). Increasing it accommodates faster changes in acceleration.

The general body-frame vision residual is
`R_world_to_body @ (p_ugv - p_drone) - vision_body`.
Under our explicit aligned-frame assumption, the implemented residual is
`p_ugv - p_drone - vision_body`, with covariance `vision_sigma**2 * I`.
This API accepts metric horizontal relative positions, not pixels. Camera
extrinsics must already be applied. Rotation estimation is not implemented.

Drone states remain uncertain variables in the SAME graph, preserving shared
position error and its temporal correlations. Do not add drone covariance to
vision factor noise: its uncertainty is already represented in the graph.
The initial UGV position is anchored by initial vision plus GPS, rather than
an independent global position prior. Velocity and acceleration have uncertain
zero-mean initial priors. Motion observations over time identify them.
Global localization remains dependent on the drone's GPS anchor; relative
vision alone does not establish a global origin.

```python
from tracking.ugv_estimator import UGVEstimator

est = UGVEstimator(gps=[0., 0.], vision=[5., -2.], dt=0.1)
# IMU covers the interval; GPS and vision are at its endpoint.
ugv = est.step(imu=[0.1, 0.0], gps=None, vision=[5.02, -1.99])
position, velocity, acceleration = ugv[:2], ugv[2:4], ugv[4:]
P_ugv = est.ugv_covariance  # 6x6 marginal, including cross blocks
# Either GPS or vision can be omitted independently:
est.step(imu=[0.1, 0.0], gps=None, vision=None)
```

Run the standalone synthetic demo:

```bash
python -m tracking.plot_ugv_estimation
# Save only:
python -m tracking.plot_ugv_estimation --no-show
```

Output: `results/estimation/ugv_estimation.png`. It shows global trajectory, position
error, velocity, acceleration, and marginal ±2 standard deviation bands.
A vision outage from 25–30 seconds illustrates prediction uncertainty. The
bands are componentwise Gaussian intervals, not joint trajectory guarantees.
All data are synthetic; this demo does not modify the simulator or implement
a controller. Estimates are recorded online and not revised retrospectively.

The tests compare joint means and marginal covariances with an independent
12-state linear-Gaussian reference, including GPS/vision gaps, and verify
recovery of UGV velocity and acceleration. Existing drone tests also run.

## Identical prescribed drone and UGV trajectories

```bash
python -m tracking.plot_following
# Save plot and numerical traces without opening a window:
python -m tracking.plot_following --no-show
```

This estimator-only experiment assigns both vehicles exactly the same horizontal
position and velocity at every timestamp. The prescribed figure-eight path is
`p(t) = [8 sin(ωt), 4 sin(2ωt)]`, with `ω = 2π/60` rad/s.
There is no controller and estimates do not influence the true motion.
Altitude is excluded: identical horizontal positions represent overhead flight.

The estimator receives only noisy drone GPS, IMU, and body-frame relative
vision. The true relative horizontal position is zero, so vision consists of
measurement noise about zero. The estimator is NOT told that the trajectories
are identical and is not given the analytic path or true initial velocity.
IMU uses interval-average true acceleration plus bias and noise. GPS and vision arrive
at 1 Hz; IMU arrives at 10 Hz. Body/world axes remain aligned.

`results/following/following_trajectories.png` compares true and estimated paths for each
vehicle, overlapping true paths, and global position errors.
`results/following/following_trajectories.npz` stores time, true/estimated states, GPS,
IMU, vision, and true drone acceleration. Drone state columns are p/v/bias;
UGV columns are p/v/acceleration. Estimates are recorded online.
This experiment measures estimator performance with perfect prescribed motion;
it does not evaluate a tracking controller or general relative-motion cases.

The identical-trajectory demo now uses very small GPS and IMU standard
deviations of `1e-4` (variance `1e-8`), in both simulated measurements and
estimator factors. Initial accelerometer bias standard deviation and bias
random-walk standard deviation are `1e-6`. Vision standard deviation is also `1e-4` m (variance `1e-8` m²),
in both simulation and the vision factor. The UGV acceleration random-walk
standard deviation is `0.003`. Initial velocity uncertainty and process-model integration error remain;
small sensor noise does not imply zero estimation error during initialization.

## Controller using estimated UGV motion

`tracking/drone_controller.py` provides `DroneController.command(...)`, accepting only
current estimated drone/UGV positions and velocities and optional estimated
UGV acceleration. It uses `u = a_g_hat + 1.2*(p_g_hat + offset - p_d_hat)
+ 2*(v_g_hat-v_d_hat)` and limits acceleration magnitude to 3 m/s².
Default offset is zero. This is a planar acceleration-level controller with
ideal lower-level execution; covariance does not directly adjust its gains.

```bash
python -m tracking.plot_controlled_following
# Or save without a display:
python -m tracking.plot_controlled_following --no-show
```

Both vehicles start at the same horizontal position. The drone starts at rest;
the UGV starts with the velocity of its prescribed curve. The curve is known
only to the synthetic world and sensor generator. The controller receives
online GTSAM estimates and has no reference trajectory or future states.
Commands are computed before the next interval's measurements arrive.
The estimator-only `tracking/plot_following.py` remains a separate experiment.

Noise settings match that experiment: GPS/IMU/vision standard deviations
`1e-4`, initial bias and bias-walk standard deviations `1e-6`, and UGV
acceleration-walk standard deviation `0.003`. IMU rate is 10 Hz; vision and GPS rates are 1 Hz. The demo adds no separate actuation noise. It assumes aligned
axes, constant altitude outside the model, and uninterrupted visibility.
Plots and numerical data are saved as `results/following/controlled_following*`.

Both following demos use `vision_every = 10` at `dt = 0.1` seconds (1 Hz).
Between vision updates they pass `vision=None` and log NaN for missing samples.

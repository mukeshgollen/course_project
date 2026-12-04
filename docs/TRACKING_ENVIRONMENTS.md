# Obstacle environments for drone–UGV tracking

Run from the project directory in the estimation environment:

```bash
source .venv-estimation/bin/activate
python -m tracking.run_tracking_environment --policy all
python -m tracking.run_tracking_environment --policy zigzag --duration 160
python -m tracking.run_tracking_environment --policy random_walk --seed 12 --gif --no-show
```

`--no-show` saves plots without opening windows. `--gif` additionally saves
an animation (10 playback frames/s, approximately 2x simulation speed at default
dt). Output defaults to `results/environments/`; choose `--output-dir` to keep
multiple experiments. Every policy produces a PNG comparing true/estimated
paths and errors, and an NPZ with states, sensors, commands, obstacle geometry,
and configuration. Running all policies also produces `overview.png`.

## World and policies

The world is 24 x 24 m, with nine nonoverlapping obstacles of radii 0.7–1.6 m.
They are 2D circular cross-sections/footprints of spheres. The UGV has a 0.3 m
collision radius; collision tests inflate obstacles accordingly and check the
whole motion segment, not just endpoints. The UGV stays inside the boundary.

Both vehicles start at the same horizontal position, initially at rest: (1.5, 12)
for the smooth periodic loop, and (2, 2) for the other policies. The
UGV's motion begins with its first policy step. The drone flies above ground
obstacles at an unmodeled constant altitude; obstacle collision, map-boundary
constraints and vision occlusion are not applied to the drone. In particular,
its horizontal projection can cross obstacles or leave the ground map during
tracking transients. All axes remain aligned, without heading/attitude states.
Vision assumes continuous visibility and produces noisy metric relative position.

- `periodic`: repeats a smooth, wavy closed loop around the obstacles.
  Arc-length sampling keeps speed nearly constant; the lap duration is rounded
  up to a simulation step so speed never exceeds `ugv_speed`.
- `zigzag`: alternates left/right destinations at increasing y coordinates,
  then traverses the destinations back down and repeats.
- `random_walk`: independently chooses a uniform random direction every second.
  A step that would collide triggers another feasible direction. It has no goal;
  it can stay near its start for a long time, as random walks often do.
- `waypoints`: repeatedly chooses a random collision-free destination and travels
  to it. This tends to explore more of the map than random walking.

Zigzag and random-waypoint policies use A* routes and line-of-sight path shortening around
obstacles. These are simple kinematic heuristics with sharp turns, not a
wheel/steering model. Recorded UGV velocity/acceleration are finite differences;
acceleration can jump at corners. This intentionally tests the estimator's
smooth acceleration model against maneuvers. The drone controller and estimator
receive no policy, route, obstacle map or true UGV state.

## Parameters

Edit `TrackingConfig` in `tracking/tracking_environment.py`. All new environment settings
are centralized there, separate from previous standalone demo scripts:

| Parameter | Default |
|---|---:|
| `dt` | 0.1 s (10 Hz IMU/estimation/control) |
| `duration` | 80 s |
| `gps_hz`, `vision_hz` | 1 Hz each |
| `gps_sigma` | 0.2 m |
| `imu_sigma` | 0.01 m/s² per sample |
| `vision_sigma` | 0.1 m |
| `initial_bias_sigma` | 1e-6 m/s² |
| `bias_walk` | 1e-6 m/s²/√s |
| `acceleration_walk` | 0.03 m/s²/√s |
| `ugv_speed` | 1 m/s |
| `ugv_radius` | 0.3 m |
| `random_turn_seconds` | 1 s |

These defaults preserve the values present in `tracking/plot_controlled_following.py`
at creation of this environment. They do not automatically track later edits
in that old demo. Measurement periods and duration must be integer multiples
of dt; validation rejects incompatible rates. Bias initial uncertainty and bias
random walk are now separate parameters with appropriate units.

The drone uses the existing bounded acceleration controller and joint GTSAM
estimator. Faster random turns can cause significant lag at 1 Hz vision and
small acceleration process noise. No extra actuation noise is added.

## Verification

```bash
python -m unittest discover -s tests -v
```

Tests include swept collision detection, all four motion policies, periodic
repetition, deterministic random seeds, shared initial positions, sensor timing,
and command limits, in addition to existing estimator/controller tests.

## Uncertainty bubbles

Plots include orange UGV and blue drone 95% position confidence ellipses,
centered on their online estimated positions. Static plots sample every 1 s;
animations update the ellipses every displayed frame. Axis lengths and rotation
come from the eigenvalues/eigenvectors of each 2x2 GTSAM position marginal,
using the 2D chi-squared 95% threshold 5.991. Ellipses use actual map scale.
They are marginal Gaussian confidence regions under the assumed model, not
obstacle safety margins or guaranteed bounds during unmodeled sharp maneuvers.
NPZ outputs contain `ugv_position_cov` and `drone_position_cov` for all times.

## Future UGV trajectory prediction

```bash
python -m tracking.evaluate_predictions --policy all --horizon 3
python -m tracking.evaluate_predictions --policy zigzag --horizon 5 --no-show
```

`tracking/ugv_predictor.py` implements the planner-facing `UGVTrajectoryPredictor` API:

```python
predictor = UGVTrajectoryPredictor(dt=0.1, horizon=3.0, acceleration_walk=0.03)
means, covariances = predictor.predict(estimator.ugv, estimator.ugv_covariance)
# means: (31, 6); covariances: (31, 6, 6); index 0 is the current estimate.
# Future planar occupancy marginals:
positions = means[1:, :2]
position_covariances = covariances[1:, :2, :2]
```

The mean uses constant acceleration; uncertainty uses the same integrated
white-jerk/acceleration-random-walk dynamics as the estimator. The full 6x6
initial covariance, including cross terms, is propagated. No future sensor
updates are assumed. No map, policy, route, or true trajectory enters the
predictor. Forecast samples are time-indexed marginal distributions, not
independent samples or a joint trajectory covariance.

The environment issues forecasts at each estimator step before the next
simulation step. They are logged online and never revised with later data.
Evaluation compares them with subsequently realized ground truth. The existing
drone following controller remains unchanged: this adds the prediction module
for a future avoiding-robot planner, not an avoidance optimizer yet.

Outputs are in `results/predictions/`: per-policy trajectory snapshots with
future uncertainty ellipses, error versus horizon, observed 95% ellipse coverage,
compressed data, `metrics.csv`, and `summary.png`. Snapshots use fixed evenly
spaced origins, not the best examples. Forecasts can pass through obstacles or
outside the map because this baseline has no map reasoning.

By default, evaluation excludes the first 5 seconds and uses only forecast
origins whose entire horizon is observable before simulation end. All horizons
share the same origins. ADE is average Euclidean position error over future
steps and origins; FDE is mean endpoint error. RMSE and coverage are also
reported separately at each horizon. Horizon zero measures current estimation
error. Overlapping forecasts are correlated; this is a descriptive single-seed
experiment, not independent confidence testing. Use different `--seed` values
and output directories for additional trials.

At the default seed/settings, 3 s endpoint RMSE is approximately 1.97 m for
periodic, 2.56 m for zigzag, 4.19 m for random walk and 3.22 m for waypoints.
Observed endpoint coverage of nominal 95% ellipses is 66.9%, 59.8%, 14.4%, and
37.6%, respectively. The smooth Gaussian model and current process noise
underestimate uncertainty during abrupt maneuvers. These regions are not yet
calibrated safety bounds for avoidance. Noise and motion settings are preserved.

## Prediction MP4 videos

After running `tracking/evaluate_predictions.py`, render its saved causal forecasts:

```bash
python -m tracking.animate_predictions --policy all
python -m tracking.animate_predictions --policy zigzag --speed 1 --fps 10
```

MP4s are written to `results/predictions/videos/` using ffmpeg (required on PATH).
Default playback is approximately 2x real time, at 10 frames/s. Each video shows
obstacles, true and estimated paths for both vehicles, current position
uncertainty, current future predictions with 95% ellipses at one-second horizon
intervals, faded forecasts issued 1–3 seconds earlier, and tracking/estimation
errors. A black dotted actual future is displayed for evaluation only; the
predictor never receives it. Near the end, future truth is truncated at the end
of the recording while the full causal forecast remains visible.

# UGV–Drone Pursuit-Evasion and Tracking

A 2D robotics course project in two parts:

1. **`pursuit_evasion/`**: a friendly UGV **U** must reach a goal without coming within `r_c` of an enemy UGV **E**. A drone **D** tracks E with a Kalman filter and relays delayed estimates to U, which predicts E's future and plans with MPPI.
2. **`tracking/`**: a GTSAM-based pipeline in an obstacle world. The drone and enemy UGV are estimated jointly from IMU, GPS and vision. The enemy's future trajectory is predicted with Gaussian uncertainty, and a friendly UGV avoids it with chance-constrained MPC.

![Tracking environments overview](results/environments/overview.png)

## Project layout

```
pursuit_evasion/   MPPI pursuit-evasion simulator
  predictors/      enemy trajectory predictors (const_vel, oracle, lstm, diffusion stub)
tracking/          GTSAM estimation, UGV prediction, chance-constrained MPC, and experiment scripts
tests/             unit tests for the tracking/ code
docs/              detailed guides for the tracking/ experiments
report/            LaTeX report and literature survey
data/              generated datasets (train/val/test.npz) and trained LSTM weights (lstm.pt)
results/           plots, videos and metrics written by the scripts
```

Run every command **from the repository root** as a module: `python -m <package>.<module>`.

## Setup

The two parts use separate environments.

**Pursuit-evasion** (`pursuit_evasion/`):
```bash
conda create -y -n pe_sim python=3.11 numpy matplotlib pillow
conda activate pe_sim
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**Tracking** (`tracking/`, `tests/`); GTSAM 4.2 wheels need NumPy 1.x:
```bash
python3 -m venv .venv-estimation
source .venv-estimation/bin/activate
pip install -r requirements-estimation.txt
```
`tracking.animate_predictions` and the `--mp4` options also need `ffmpeg` on your PATH.

---

## Part 1: Pursuit-evasion (`pursuit_evasion/`)

### Quick start (~4 min on CPU)
```bash
python -m pursuit_evasion.make_dataset --episodes 100                  # -> data/{train,val,test}.npz
python -m pursuit_evasion.predictors.lstm --epochs 15                  # -> data/lstm.pt
python -m pursuit_evasion.run_eval --predictor const_vel lstm oracle --episodes 50
python -m pursuit_evasion.viz --predictor lstm --map corridor --seed 10001 \
    --render results/pursuit_evasion/episode.gif
```

### Files
| File | Contents |
|---|---|
| `config.py` | `Config` dataclass with every parameter and the map presets (`open`, `corridor`, `cluttered`) |
| `dynamics.py` | Unicycle and integrator models, collision and line-of-sight checks, geodesic goal-distance grid |
| `enemies.py` | E policies `pursue`, `intercept`, `patrol`, `mixed`. E sees U only within `r_E` with line of sight; otherwise it searches U's last-seen spot or patrols |
| `drone.py` | Constant-velocity KF, `hover_enemy` / `midpoint` policies, message queue (`k_msg`, `tau`) |
| `env.py` | `reset(seed, map_name, enemy_policy)`, `step(action) -> obs, done, info` |
| `mppi.py` | MPPI with goal, collision (`q_k` margins), obstacle and control costs; flee fallback |
| `predictors/` | `base`, `const_vel`, `oracle`, `lstm` (+ `train`), `diffusion` (stub); build one with `predictors.make(name, cfg)` |
| `make_dataset.py` | Ego-frame windows `(hist H, u, fut T)` → `data/{train,val,test}.npz`, split by episode |
| `run_eval.py` | Prints a metrics table and writes `results/pursuit_evasion/eval.csv` |
| `viz.py` | Episode animation (`--render out.gif` / `out.mp4`, otherwise shown in a window) |

### Notes
- `--predictor none`: no drone; U only senses E within `r_U`.
- The oracle copies E's policy and RNG, and assumes U keeps its last control. It is a near upper bound, not a strict one.
- The goal cost uses geodesic distance (grid wavefront), so MPPI routes around walls and through the corridor gap.
- Conformal margins: set `Config.q` (length `T`) per step.
- Dataset seeds start at 0; eval/viz seeds start at 10000.

---

## Part 2: Tracking, prediction and chance-constrained MPC (`tracking/`)

### Quick start
```bash
python -m tracking.plot_drone_estimation --no-show                     # drone-only GTSAM estimator
python -m tracking.plot_ugv_estimation --no-show                       # joint drone + UGV estimator
python -m tracking.plot_controlled_following --no-show                 # drone follows UGV from estimates
python -m tracking.run_tracking_environment --policy all --no-show     # obstacle world, all enemy policies
python -m tracking.evaluate_predictions --policy all --no-show         # forecast accuracy and coverage
python -m tracking.animate_predictions --policy all                    # forecast MP4s (needs the previous step)
python -m tracking.run_friendly_mpc --policy periodic --no-show --mp4  # friendly UGV avoids the enemy
```
Without `--no-show`, the scripts also open plot windows. Enemy policies: `periodic`, `zigzag`, `random_walk`, `waypoints`.

### Library modules
| File | Contents |
|---|---|
| `drone_estimator.py` | `DroneEstimator`: planar GPS/accelerometer fusion with GTSAM iSAM2; state `[px, py, vx, vy, bax, bay]` |
| `ugv_estimator.py` | `UGVEstimator`: joint drone/UGV estimation from IMU, GPS and body-frame vision |
| `drone_controller.py` | `DroneController`: planar acceleration controller that uses only current state estimates |
| `tracking_environment.py` | `TrackingConfig`, `ObstacleWorld` (24×24 m, circular obstacles), `EnemyMotion` and `POLICIES` |
| `ugv_predictor.py` | `UGVTrajectoryPredictor`: causal Gaussian forecasts (means and covariances) of the enemy UGV |
| `chance_mpc.py` | `ChanceConstrainedMPC`, `MPCConfig`: SLSQP velocity MPC with union-bound Gaussian collision constraints |

### Experiment scripts
| Script | Output |
|---|---|
| `plot_drone_estimation.py` | `results/estimation/drone_estimation.png` |
| `plot_ugv_estimation.py` | `results/estimation/ugv_estimation.png` |
| `plot_following.py` | `results/following/following_trajectories.{png,npz}` (estimator only, prescribed paths) |
| `plot_controlled_following.py` | `results/following/controlled_following.{png,npz}` (closed-loop following) |
| `run_tracking_environment.py` | `results/environments/<policy>.{png,npz}`, `overview.png`, optional `--gif` |
| `evaluate_predictions.py` | `results/predictions/<policy>.{png,npz}`, `metrics.csv`, `summary.png` |
| `animate_predictions.py` | `results/predictions/videos/<policy>.mp4` |
| `run_friendly_mpc.py` | `results/friendly_mpc/<policy>.{png,npz,json}`, optional `--mp4` |

### Detailed guides
- [docs/ESTIMATION.md](docs/ESTIMATION.md): drone and UGV estimators, the estimator API, following experiments
- [docs/TRACKING_ENVIRONMENTS.md](docs/TRACKING_ENVIRONMENTS.md): world and policies, parameters, prediction evaluation, videos
- [docs/CHANCE_MPC.md](docs/CHANCE_MPC.md): friendly-UGV MPC, the chance constraint, infeasibility handling and metrics

![Friendly UGV with chance-constrained MPC](results/friendly_mpc/periodic.png)

---

## Tests

The tests cover `tracking/` and run in the tracking environment:
```bash
python -m unittest discover -s tests -v
```

## Report

The LaTeX sources are in `report/`: `project.tex` is the project report and `literature_survey.tex` is the literature survey.

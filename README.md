# UGV–Drone Pursuit-Evasion Simulator

2D sim: team UGV **U** must reach a goal without getting within `r_c` of enemy UGV **E**. Drone **D** tracks E with a Kalman filter and relays delayed estimates to U, which predicts E's future and plans with MPPI.

## Setup
```bash
conda create -y -n pe_sim python=3.11 numpy matplotlib pillow
conda activate pe_sim
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Project layout
```
pursuit_evasion/   MPPI pursuit-evasion simulator (env, dynamics, enemies, drone KF, predictors/)
tracking/          GTSAM drone/UGV estimation, UGV prediction, chance-constrained MPC + their scripts
tests/             unit tests (python -m unittest discover -s tests -v)
docs/              per-topic guides (estimation, tracking environments, chance MPC)
report/            LaTeX report and literature survey
data/              generated datasets and trained LSTM weights
results/           plots, videos, and metrics written by the scripts
```
Run every command from the repository root with `python -m <package>.<module>`.

## Run everything (~4 min on CPU)
```bash
python -m pursuit_evasion.make_dataset --episodes 100
python -m pursuit_evasion.predictors.lstm --epochs 15
python -m pursuit_evasion.run_eval --predictor const_vel lstm oracle --episodes 50
python -m pursuit_evasion.viz --predictor lstm --map corridor --seed 10001 --render results/pursuit_evasion/episode.gif
```

## `pursuit_evasion/` files
| File | Contents |
|---|---|
| `config.py` | `Config` dataclass with every parameter and the map presets (`open`, `corridor`, `cluttered`) |
| `dynamics.py` | Unicycle and integrator models, collision and line-of-sight checks, geodesic goal-distance grid |
| `enemies.py` | E policies `pursue`, `intercept`, `patrol`, `mixed`; E sees U only within `r_E` with line of sight, otherwise searches U's last-seen spot or patrols |
| `drone.py` | Constant-velocity KF, `hover_enemy` / `midpoint` policies, message queue (`k_msg`, `tau`) |
| `env.py` | `reset(seed, map_name, enemy_policy)`, `step(action) -> obs, done, info` |
| `mppi.py` | MPPI with goal, collision (`q_k` margins), obstacle and control costs; flee fallback |
| `predictors/` | `base`, `const_vel`, `oracle`, `lstm` (+ `train`), `diffusion` (stub) |
| `make_dataset.py` | Ego-frame windows `(hist H, u, fut T)` → `data/{train,val,test}.npz`, split by episode |
| `run_eval.py` | Metrics table + `results/pursuit_evasion/eval.csv` |
| `viz.py` | Episode animation (`--render out.gif` / `out.mp4`, otherwise shown in a window) |

## Notes
- `--predictor none`: no drone; U only senses E within `r_U`.
- The oracle copies E's policy and RNG, and assumes U keeps its last control. It is a near upper bound, not a strict one.
- The goal cost uses geodesic distance (grid wavefront), so MPPI routes around walls and through the corridor gap.
- Conformal margins: set `Config.q` (length `T`) per step.
- Dataset seeds start at 0; eval/viz seeds start at 10000.

## Drone–UGV obstacle tracking experiments

The standalone GTSAM tracking environment provides periodic, zigzag, random-walk,
and random-waypoint UGV policies with circular ground obstacles and a shared
drone/UGV initial position. The code lives in `tracking/`; see the guides:

- [docs/ESTIMATION.md](docs/ESTIMATION.md): GTSAM drone and UGV estimators, following and controlled-following plots
- [docs/TRACKING_ENVIRONMENTS.md](docs/TRACKING_ENVIRONMENTS.md): environment setup, parameters, prediction evaluation, animations
- [docs/CHANCE_MPC.md](docs/CHANCE_MPC.md): chance-constrained MPC for the friendly UGV

The tracking code needs `pip install -r requirements-estimation.txt` (GTSAM 4.2, NumPy 1.x).

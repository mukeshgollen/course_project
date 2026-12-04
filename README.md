# UGV–Drone Pursuit-Evasion Simulator

2D sim: team UGV **U** must reach a goal without getting within `r_c` of enemy UGV **E**. Drone **D** tracks E with a Kalman filter and relays delayed estimates to U, which predicts E's future and plans with MPPI.

## Setup
```bash
conda create -y -n pe_sim python=3.11 numpy matplotlib pillow
conda activate pe_sim
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Run everything (~4 min on CPU)
```bash
python make_dataset.py --episodes 100
python -m predictors.lstm --epochs 15
python run_eval.py --predictor const_vel lstm oracle --episodes 50
python viz.py --predictor lstm --map corridor --seed 10001 --render results/episode.gif
```

## Files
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
| `run_eval.py` | Metrics table + `results/eval.csv` |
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
drone/UGV initial position. See [TRACKING_ENVIRONMENTS.md](TRACKING_ENVIRONMENTS.md)
for setup, parameters, plots, and animation commands.

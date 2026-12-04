"""Evaluate U with different predictors."""
import argparse
import csv
import os
import time
import numpy as np
from pursuit_evasion.config import Config
from pursuit_evasion.env import Env
from pursuit_evasion.mppi import MPPI
from pursuit_evasion.predictors import make

MAPS = ["open", "corridor", "cluttered"]


def episode(cfg, pred_name, seed, map_name, enemy=None):
    """Run one episode and return a log dict."""
    env = Env(cfg, use_drone=pred_name != "none")
    obs = env.reset(seed, map_name, enemy)
    pred, mp = make(pred_name, cfg, env, seed), MPPI(cfg, seed)
    log = {"U": [env.u.copy()], "E": [env.e[:2].copy()], "D": [env.drone.p.copy()], "preds": {}, "ms": [], "fallback": 0}
    done = False
    while not done:
        p = None
        if obs["e_hist"] is not None:
            t0 = time.perf_counter()
            p = pred.predict(obs["e_hist"], obs["u"], env.obs)
            log["ms"].append(1e3 * (time.perf_counter() - t0))
            log["preds"][env.t] = p
        obs, done, info = env.step(mp.plan(obs["u"], env.field, env.obs, p))
        log["fallback"] += mp.fallback
        for k, v in (("U", env.u), ("E", env.e[:2]), ("D", env.drone.p)):
            log[k].append(v.copy())
    for k in ("U", "E", "D"):
        log[k] = np.array(log[k])
    ade, fde = [], []
    for t, p in log["preds"].items():
        if t + cfg.T < len(log["E"]):
            err = np.linalg.norm(p - log["E"][t + 1:t + cfg.T + 1], axis=-1)
            ade.append(err.mean(1).min())
            fde.append(err[:, -1].min())
    log.update(info, env=env, seed=seed, map=map_name, enemy=env.enemy_policy, predictor=pred_name,
               minADE=np.mean(ade) if ade else np.nan, minFDE=np.mean(fde) if fde else np.nan)
    return log


def summarize(name, logs, cfg):
    """Aggregate episode logs into one result row."""
    r = [l["result"] for l in logs]
    ttg = [l["t"] * cfg.dt for l in logs if l["result"] == "success"]
    ms = np.concatenate([l["ms"] for l in logs]) if any(len(l["ms"]) for l in logs) else np.array([np.nan])
    return {"predictor": name, "episodes": len(logs),
            **{k: np.mean([x == k for x in r]) for k in ("success", "captured", "collision", "timeout")},
            "time_to_goal": np.mean(ttg) if ttg else np.nan, "min_dist": np.mean([l["min_dist_to_E"] for l in logs]),
            "minADE": np.nanmean([l["minADE"] for l in logs]), "minFDE": np.nanmean([l["minFDE"] for l in logs]),
            "ms_per_call": np.mean(ms)}


def main():
    """CLI entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictor", nargs="+", default=["const_vel"], choices=["none", "const_vel", "lstm", "oracle", "diffusion"])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--map", default="all", choices=MAPS + ["all"])
    ap.add_argument("--enemy", default=None, choices=["pursue", "intercept", "patrol", "mixed"])
    ap.add_argument("--seed", type=int, default=10000)
    ap.add_argument("--out", default="results/pursuit_evasion/eval.csv")
    a = ap.parse_args()
    cfg, rows = Config(), []
    for name in a.predictor:
        t0 = time.time()
        logs = [episode(cfg, name, a.seed + i, MAPS[i % 3] if a.map == "all" else a.map, a.enemy) for i in range(a.episodes)]
        rows.append(summarize(name, logs, cfg))
        print(f"{name}: {time.time() - t0:.1f}s")
    keys = list(rows[0])
    print("".join(f"{k:>13}" for k in keys))
    for r in rows:
        print("".join(f"{v:>13}" if isinstance(v, str) else f"{v:>13.3f}" for v in r.values()))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()

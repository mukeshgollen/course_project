"""Generate ego-frame predictor training windows."""
import argparse
import os
import numpy as np
from pursuit_evasion.config import Config
from pursuit_evasion.env import Env
from pursuit_evasion.mppi import MPPI
from pursuit_evasion.dynamics import goal_field
from pursuit_evasion.predictors.const_vel import ConstVelPredictor
from pursuit_evasion.predictors.base import to_ego

MAPS = ["open", "corridor", "cluttered"]


def run_episode(cfg, seed, map_name, mode):
    """Roll out one episode with MPPI+const_vel or MPPI to random waypoints; return windows."""
    env = Env(cfg)
    obs = env.reset(seed, map_name)
    rng = np.random.default_rng(seed + 1)
    mp, cv = MPPI(cfg, seed), ConstVelPredictor(cfg, seed)
    field, timer, hs, us, E, done = env.field, 0, [], [], [env.e[:2].copy()], False
    while not done:
        h = obs["e_hist"]
        hs.append(h)
        us.append(obs["u"])
        if mode == "cv":
            a = mp.plan(obs["u"], field, env.obs, None if h is None else cv.predict(h, obs["u"]))
        else:
            timer -= 1
            if timer <= 0:
                field, timer = goal_field(env.sample_free(rng), env.obs, cfg.size), rng.integers(40, 120)
            a = mp.plan(obs["u"], field, env.obs)
        obs, done, _ = env.step(a)
        E.append(env.e[:2].copy())
    E = np.array(E)
    return [(to_ego(h, u), u, to_ego(E[t + 1:t + cfg.T + 1], u))
            for t, (h, u) in enumerate(zip(hs, us)) if h is not None and t + cfg.T < len(E)]


def main():
    """CLI entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    cfg = Config()
    os.makedirs(a.out, exist_ok=True)
    n_tr, n_va = int(0.7 * a.episodes), int(0.15 * a.episodes)
    splits = {"train": range(n_tr), "val": range(n_tr, n_tr + n_va), "test": range(n_tr + n_va, a.episodes)}
    for name, idx in splits.items():
        W = sum((run_episode(cfg, a.seed + i, MAPS[i % 3], "cv" if i % 2 else "random") for i in idx), [])
        np.savez(f"{a.out}/{name}.npz", hist=np.array([w[0] for w in W]), u=np.array([w[1] for w in W]),
                 fut=np.array([w[2] for w in W]))
        print(f"{name}: {len(idx)} episodes, {len(W)} windows")


if __name__ == "__main__":
    main()

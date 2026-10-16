"""Simulation configuration."""
from dataclasses import dataclass, field
import numpy as np


def _cluttered():
    """Fixed cluttered obstacle layout."""
    rng, obs = np.random.default_rng(0), []
    while len(obs) < 14:
        c, r = rng.uniform(3, 17, 2), rng.uniform(0.6, 1.2)
        if all(np.hypot(*(c - o[:2])) > r + o[2] + 1.5 for o in map(np.array, obs)):
            obs.append([c[0], c[1], r])
    return obs


def _maps():
    """Map presets as lists of (x, y, r) circles."""
    wall = [[10.0, y, 0.8] for y in np.r_[np.linspace(0, 8, 7), np.linspace(12, 20, 7)]]
    return {"open": [[6.0, 13.0, 1.0], [14.0, 7.0, 1.2], [10.0, 10.0, 0.8]],
            "corridor": wall, "cluttered": _cluttered()}


@dataclass
class Config:
    """All editable simulation parameters."""
    size: float = 20.0
    dt: float = 0.1
    max_steps: int = 600
    goal_r: float = 1.0
    r_c: float = 1.0
    min_sep_goal: float = 10.0
    min_sep_enemy: float = 7.0
    v_U: float = 1.0
    v_E: float = 1.0
    omega_max: float = 1.5
    v_D: float = 3.0
    r_D: float = 5.0
    sigma_obs: float = 0.1
    r_U: float = 2.0
    r_E: float = 6.0
    los_E: bool = True
    enemy_heading_noise: float = 0.3
    enemy_switch_s: float = 3.0
    repulse_range: float = 1.5
    drone_policy: str = "hover_enemy"
    kf_q: float = 0.5
    k_msg: int = 2
    tau: int = 2
    H: int = 10
    T: int = 20
    K: int = 12
    cv_vel_noise: float = 0.1
    N: int = 256
    lam: float = 1.0
    sigma_v: float = 0.5
    sigma_w: float = 1.0
    w_g: float = 2.0
    w_c: float = 5.0
    w_o: float = 50.0
    w_u: float = 0.01
    obs_margin: float = 0.3
    q: np.ndarray = field(default_factory=lambda: np.zeros(20))
    maps: dict = field(default_factory=_maps)

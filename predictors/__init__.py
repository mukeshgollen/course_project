"""Predictor factory."""


def make(name, cfg, env=None, seed=0):
    """Build a predictor by name; 'none' uses const_vel on U's own sensing."""
    if name in ("none", "const_vel"):
        from predictors.const_vel import ConstVelPredictor
        return ConstVelPredictor(cfg, seed)
    if name == "oracle":
        from predictors.oracle import OraclePredictor
        return OraclePredictor(cfg, env)
    if name == "lstm":
        from predictors.lstm import LSTMPredictor
        return LSTMPredictor(cfg)
    from predictors.diffusion import DiffusionPredictor
    return DiffusionPredictor(cfg)

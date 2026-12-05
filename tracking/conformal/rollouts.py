"""Replay UGV trajectories with a given camera noise and forecast from them."""
import numpy as np
from tracking.conformal.channel import DURATION
from tracking.forecasting.dataset import DT, HISTORY, FUTURE, forecasting_config
from tracking.simulation import simulate
from tracking.tracking_environment import POLICIES

FIRST_ORIGIN = 30   # steps; leaves a full history after the estimator warm-up


def config(sigma):
    return forecasting_config(duration=DURATION, vision_sigma=sigma)


def rollout(job):
    """One trajectory and noise draw: history up to a random time and the true future."""
    seed, sigma, draw = job
    cfg = config(sigma)
    data = simulate(POLICIES[seed % len(POLICIES)], cfg, seed,
                    sensor_seed=seed+10000+1000000*draw)
    step = cfg.steps(DT)
    est, cov = data['ugv_est'][::step], data['ugv_state_cov'][::step]
    # The origin depends only on the trajectory, not on the noise draw.
    origin = int(np.random.default_rng(seed+50000).integers(FIRST_ORIGIN, len(est)-FUTURE))
    past = slice(origin-HISTORY, origin+1)
    return (est[past].astype(np.float32), cov[past].astype(np.float32),
            data['ugv_true'][::step][origin+1:origin+FUTURE+1, :2].astype(np.float32))


def forecast_moments(model, hist, cov, batch=512):
    """Mean [n, FUTURE, 2] of the forecast mixture and its RMS spread per axis [n, FUTURE]."""
    import torch
    torch.manual_seed(1)  # the decoder samples its fed-back velocity
    means_out, scales = [], []
    for i in range(0, len(hist), batch):
        part = lambda a: torch.as_tensor(a[i:i+batch], device=model.device)
        weights, means, covs = model.forecast(part(hist), part(cov))
        mean = (weights[..., None]*means).sum(2)
        between = ((means-mean[:, :, None])**2).sum(-1)
        within = covs[..., 0, 0]+covs[..., 1, 1]
        scales.append(((weights*(within+between)).sum(2)/2).sqrt().cpu().numpy())
        means_out.append(mean.cpu().numpy())
    return np.concatenate(means_out), np.concatenate(scales)


def forecast_errors(model, workers, seeds, sigma, draws):
    """Replay every seed `draws` times at noise `sigma`.

    Returns the error vectors (forecast mean minus truth) [n, draws, FUTURE, 2]
    and the forecast spreads [n, draws, FUTURE].
    """
    jobs = [(seed, sigma, draw) for seed in seeds for draw in range(draws)]
    out = workers.map(rollout, jobs, chunksize=8)
    hist, cov, future = (np.stack([o[i] for o in out]) for i in range(3))
    mean, scale = forecast_moments(model, hist, cov)
    shape = (len(seeds), draws, FUTURE)
    return (mean-future).reshape(*shape, 2), scale.reshape(shape)

"""Conformal risk control for a miss probability (Angelopoulos et al., 2024).

Each calibration trajectory carries M scores, one per redraw of the channel
noise on the same true path. Its loss at threshold q is the fraction of those
scores above q, a Monte Carlo version of marginalising over the channel.
"""
import numpy as np


def threshold(scores, delta=0.05):
    """Smallest q with (sum_i loss_i(q) + 1)/(n + 1) <= delta; infinite if none.

    scores [n] or [n, M].
    """
    scores = np.asarray(scores)
    n, draws = len(scores), 1 if scores.ndim == 1 else scores.shape[1]
    # Number of the n*M scores that may exceed q.
    allowed = int(np.floor((delta*(n+1)-1)*draws+1e-9))
    if allowed < 0:
        return np.inf
    ordered = np.sort(scores, axis=None)
    return float(ordered[len(ordered)-1-allowed])

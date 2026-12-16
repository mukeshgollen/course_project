"""The relay link: channel conditions, data splits and packet ages.

The drone measures the UGV with known Gaussian noise. A packet sent at each
forecasting step arrives after a latency or is lost, independently of the UGV.
The vehicle holds the newest packet, of age a, and needs the UGV position k steps
ahead, so it forecasts h = a + k steps past the packet. Times are in steps of DT.
"""
import numpy as np
from tracking.forecasting.dataset import FUTURE

CAL_SEED, TEST_SEED = 400000, 500000   # disjoint trajectory seed blocks
DURATION = 40.0                        # s per trajectory
LOOKAHEADS = (1, 3, 5)                 # steps
STALE = 3                              # consecutive lost packets that count as stale
# name: (camera noise std in m, latency in steps, loss probability)
CHANNELS = {
    'nominal':            (0.05, 0, 0.0),
    'noise 0.2 m':        (0.2, 0, 0.0),
    'noise 0.8 m':        (0.8, 0, 0.0),
    'latency 1.0 s':      (0.05, 5, 0.0),
    'loss 50%':           (0.05, 0, 0.5),
    '0.4 m, 0.4 s, 50%':  (0.4, 2, 0.5),
}
NOMINAL_SIGMA = CHANNELS['nominal'][0]
COMBINED = '0.4 m, 0.4 s, 50%'


def ages(rng, count, latency, loss, k):
    """Packet age in steps and consecutive losses, truncated so that h <= FUTURE."""
    lost = rng.geometric(1-loss, count)-1
    lost = np.minimum(lost, FUTURE-latency-k)
    return latency+lost, lost

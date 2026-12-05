"""The four safety margins that are compared around the same forecaster."""
from functools import lru_cache
import numpy as np
from tracking.conformal.calibrate import threshold
from tracking.conformal.channel import ages

# key: name used in the result files
METHODS = {
    'nominal':      'nominal calibration',
    'recalibrated': 'recalibrated per condition',
    'fixed':        'CM-CRC, fixed radius',
    'scaled':       'CM-CRC, scaled by forecast spread',
}


class Margins:
    """Radii for one noise level, calibrated from forecast errors.

    nominal_error  [n, M, FUTURE] errors on the nominal link
    error, scale   [n, M, FUTURE] errors and forecast spreads at the deployed noise

    Steps are counted from 1: index h-1 holds the error h steps past the packet.
    """

    def __init__(self, nominal_error, error, scale, delta=0.05):
        self.nominal_error, self.error, self.scale, self.delta = nominal_error, error, scale, delta
        self.fixed = lru_cache(maxsize=None)(self._fixed)
        self.ratio = lru_cache(maxsize=None)(self._ratio)

    def nominal(self, k):
        """Split conformal per lookahead on the nominal link, reused everywhere."""
        return threshold(self.nominal_error[:, 0, k-1], self.delta)

    def recalibrated(self, k, latency, loss, rng):
        """Split conformal per lookahead on this link, with all packet ages pooled."""
        count = len(self.error)
        h = ages(rng, count, latency, loss, k)[0]+k
        return threshold(self.error[np.arange(count), 0, h-1], self.delta)

    def _fixed(self, h):
        """CM-CRC radius at forecast depth h."""
        return threshold(self.error[:, :, h-1], self.delta)

    def _ratio(self, h):
        """CM-CRC threshold on error divided by forecast spread."""
        return threshold(self.error[:, :, h-1]/self.scale[:, :, h-1], self.delta)

    def radii(self, k, h, spread, recalibrated):
        """Radius of every method for test points with forecast depth h [m] and
        forecast spread at that depth [m]; `recalibrated` is the pooled radius."""
        h = np.asarray(h)
        depths = [int(v) for v in h]
        return dict(nominal=np.full(h.shape, self.nominal(k)),
                    recalibrated=np.full(h.shape, recalibrated),
                    fixed=np.array([self.fixed(v) for v in depths]),
                    scaled=np.array([self.ratio(v) for v in depths])*spread)

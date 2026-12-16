"""Cached forecast errors for the nominal and the combined channel."""
from multiprocessing import get_context
import numpy as np
from tracking.conformal.channel import CAL_SEED, TEST_SEED, CHANNELS, COMBINED, NOMINAL_SIGMA
from tracking.conformal.rollouts import forecast_errors


def load_errors(path, model, calibration, test, workers):
    """Error vectors and spreads: 'good' and 'hard' calibration, 'test' on the combined link."""
    if not path.exists():
        sigma = CHANNELS[COMBINED][0]
        splits = (('good', CAL_SEED, calibration, NOMINAL_SIGMA, 4),
                  ('hard', CAL_SEED, calibration, sigma, 4),
                  ('test', TEST_SEED, test, sigma, 1))
        data = {}
        with get_context('spawn').Pool(workers) as pool:
            for name, first, count, noise, draws in splits:
                data[name+'_vector'], data[name+'_scale'] = forecast_errors(
                    model, pool, range(first, first+count), noise, draws)
                print(f'simulated {name}', flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **data)
    return dict(np.load(path))

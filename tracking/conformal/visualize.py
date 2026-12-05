"""Draw the figures and animations of the benchmark.

    python -m tracking.conformal.visualize        # after tracking.conformal.experiment

Re-simulates the calibration and test errors of the nominal and combined channels
(same seeds as the benchmark), caches them, and writes into results/conformal/.
Needs ffmpeg for the animations.
"""
import argparse
import csv
from multiprocessing import get_context
from pathlib import Path
import numpy as np
from tracking.conformal.animations import animate_calibration, animate_episode
from tracking.conformal.channel import CAL_SEED, TEST_SEED, CHANNELS, NOMINAL_SIGMA
from tracking.conformal.figures import plot_ages, plot_channels
from tracking.conformal.margins import Margins
from tracking.conformal.rollouts import forecast_errors

COMBINED = '0.4 m, 0.4 s, 50%'
AHEAD = 5    # lookahead of the age figure and the episode animation, in steps (1 s)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', type=Path,
                        default=Path('data/forecasting/models/input_seed0.pt'))
    parser.add_argument('--results', type=Path, default=Path('results/conformal'))
    parser.add_argument('--cache', type=Path, default=Path('data/conformal/scores.npz'))
    parser.add_argument('--calibration', type=int, default=3000)
    parser.add_argument('--test', type=int, default=12000)
    parser.add_argument('--workers', type=int, default=30)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    from tracking.forecasting.model import PSUTrajectron
    model = PSUTrajectron.restore(args.model, args.device)
    data = load_errors(args.cache, model, args.calibration, args.test, args.workers)
    norm = lambda name: np.linalg.norm(data[name+'_vector'], axis=-1)
    margins = Margins(norm('good'), norm('hard'), data['hard_scale'])
    args.results.mkdir(parents=True, exist_ok=True)
    with (args.results/'metrics.csv').open() as f:
        plot_channels(list(csv.DictReader(f)), args.results/'coverage_by_channel.png')
    plot_ages(margins, norm('test')[:, 0], data['test_scale'][:, 0], COMBINED, AHEAD,
              args.results/'coverage_by_age.png')
    animate_calibration((data['good_vector'], data['hard_vector']),
                        (NOMINAL_SIGMA, CHANNELS[COMBINED][0]), args.results/'calibration.mp4')
    share = animate_episode(model, margins, COMBINED, AHEAD, args.results/'episode.mp4')
    print('share of this run inside each circle:',
          {key: f'{100*value:.1f}%' for key, value in share.items()})
    print('wrote figures and animations to', args.results)


if __name__ == '__main__':
    main()

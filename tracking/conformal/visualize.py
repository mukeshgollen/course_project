"""Draw the figures and animations of the benchmark.

    python -m tracking.conformal.visualize        # after tracking.conformal.experiment

Re-simulates the calibration and test errors of the nominal and combined channels
(same seeds as the benchmark), caches them, and writes into results/conformal/.
Needs ffmpeg for the animations.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from tracking.conformal.animations import animate_calibration, animate_closed_loop, animate_episode
from tracking.conformal.channel import CHANNELS, COMBINED, NOMINAL_SIGMA
from tracking.conformal import closed_loop
from tracking.conformal.figures import plot_ages, plot_channels, plot_closed_loop
from tracking.conformal.margins import Margins
from tracking.conformal.cache import load_errors

AHEAD = 5    # lookahead of the age figure and the episode animation, in steps (1 s)


def draw_closed_loop(model, errors, folder, results):
    """Collision figure and a side-by-side animation of one closed-loop episode.

    The animated episode is the first one on the combined channel where the nominal
    margin collided and CM-CRC did not; it illustrates the table and is not typical.
    """
    with (results/'metrics.csv').open() as f:
        rows = list(csv.DictReader(f))
    plot_closed_loop(rows, folder/'collisions_by_channel.png', closed_loop.CHANNEL_NAMES,
                     list(closed_loop.METHODS), closed_loop.METHODS)
    hit = {m: {int(r['seed']) for r in rows if r['channel'] == COMBINED and r['method'] == m
               and r['collision'] == 'True'} for m in ('nominal', 'fixed')}
    seeds = sorted(hit['nominal']-hit['fixed']) or [closed_loop.SEED]
    methods = ('nominal', 'fixed')
    episode = closed_loop.replay(model, errors, seeds[0], COMBINED, methods)
    animate_closed_loop(episode, methods, closed_loop.METHODS, folder/'closed_loop.mp4',
                        closed_loop.START_STEP)
    print('animated closed-loop seed', seeds[0], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', type=Path,
                        default=Path('data/forecasting/models/input_seed0.pt'))
    parser.add_argument('--results', type=Path, default=Path('results/conformal'))
    parser.add_argument('--closed-loop', type=Path, default=Path('results/closed_loop'),
                        help='folder of tracking.conformal.closed_loop results; skipped if absent')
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
    if (args.closed_loop/'metrics.csv').exists():
        draw_closed_loop(model, data, args.closed_loop, args.closed_loop)
    print('wrote figures and animations to', args.results)


if __name__ == '__main__':
    main()

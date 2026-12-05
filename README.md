# Channel-Aware Conformal Safety Margins for Relayed UGV Forecasts

A drone tracks an enemy UGV and relays its estimate to a friendly vehicle over an imperfect link:
the camera is noisy, packets arrive late and some are lost. The question is how large a safety
circle around the forecast enemy position must be so that it contains the enemy 95% of the time.

This repository holds the CM-CRC method (channel-marginalised conformal risk control) and the
benchmarks that evaluate it.

![Coverage and radius on six channel conditions](results/conformal/coverage_by_channel.png)

## Method

1. **Estimate.** A joint drone/UGV factor graph (GTSAM iSAM2) fuses drone IMU (10 Hz), GPS (1 Hz)
   and a relative camera measurement (1 Hz) into the UGV state and its covariance.
2. **Forecast.** A Trajectron++ CVAE reads 3 s of estimates, with covariance features, and predicts a
   position mixture for the next 3 s.
3. **Calibrate.** Replay each calibration trajectory `M` times, redrawing the known sensor noise. For
   forecast depth `h`, trajectory `i` has loss `L_i(r)`: the fraction of its draws with error above `r`.
   The radius is the smallest `r` with `(Σ L_i(r) + 1) / (n + 1) ≤ δ`.
4. **Look up online.** A packet of age `a`, used `k` steps ahead, has depth `h = a + k`. The vehicle
   reads the radius for that `h`, so the circle grows as its information gets older.

The 95% guarantee is an average over trajectories, noise and packet ages. It assumes that
calibration and test trajectories (including their forecast times) are exchangeable, that the sensor
noise is known and can be sampled independently of the enemy, and that packet age is independent of
the enemy.

## Results

Target coverage 95%; 3000 calibration trajectories with 4 noise draws each, 12000 test trajectories,
averaged over lookaheads of 0.2, 0.6 and 1.0 s. Cells are **coverage % / mean radius in m**.

| Channel (camera noise, latency, loss) | Calibrated at nominal | Recalibrated per condition | CM-CRC | CM-CRC, scaled |
|---|---|---|---|---|
| nominal (0.05 m, 0, 0) | 94.9 / 1.32 | 94.9 / 1.32 | 94.7 / 1.31 | 94.9 / 1.01 |
| noise 0.2 m | 94.5 / 1.32 | 94.3 / 1.30 | 94.4 / 1.31 | 94.2 / 1.10 |
| noise 0.8 m | 47.6 / 1.32 | 94.9 / 2.49 | 94.8 / 2.48 | 94.8 / 2.58 |
| latency 1.0 s | 81.6 / 1.32 | 94.7 / 2.01 | 94.7 / 2.01 | 95.1 / 1.84 |
| loss 50% | 92.4 / 1.32 | 95.0 / 1.49 | 94.8 / 1.45 | 94.9 / 1.16 |
| 0.4 m, 0.4 s, 50% | 55.5 / 1.32 | 94.8 / 2.42 | 94.6 / 2.33 | 94.7 / 2.35 |

Coverage when at least three consecutive packets have been lost:

| Channel | Calibrated at nominal | Recalibrated per condition | CM-CRC | CM-CRC, scaled |
|---|---|---|---|---|
| loss 50% | 83.7 | 87.8 | 94.2 | 94.7 |
| 0.4 m, 0.4 s, 50% | 43.7 | 81.0 | 94.4 | 94.8 |

![Coverage and radius against packet age](results/conformal/coverage_by_age.png)

**The compared margins**

- *Calibrated at nominal*: split conformal prediction per lookahead (as in Lindemann et al.,
  RA-L 2023), calibrated on the nominal link and reused everywhere. It is our implementation of that
  idea on this forecaster, not a reproduction of the paper.
- *Recalibrated per condition*: split conformal on the deployed channel, with all packet ages pooled.
  It reaches 95% on average but not on old packets. Calibrating it separately for each age was not tested.
- *CM-CRC*: one radius per forecast depth.
- *CM-CRC, scaled*: the threshold applies to error divided by the forecast's own spread. It is smaller
  in four of the six channels and not at high camera noise.

All results come from this planar simulator with Gaussian sensor noise and one trained forecaster
(one training seed). The forecaster was trained at 0.1 m camera noise and is not retrained per channel.

Animations: [how the radius is calibrated](results/conformal/calibration.mp4) and
[one run on the combined channel](results/conformal/episode.mp4).

## Forecasting benchmark

World-frame position forecasts over 3 s at constant sensor noise, on four enemy policies (training
uses only `waypoints` and `random_walk`). Cells are **NLL / final displacement error in m**; lower is
better.

| Predictor | periodic | zigzag | random_walk | waypoints |
|---|---|---|---|---|
| Gaussian extrapolation of the estimate | 2.23 / 1.81 | 2.74 / 2.57 | 8.70 / 8.41 | 2.75 / 2.76 |
| `nll`: Trajectron++ | 0.42 / 1.11 | 0.01 / 1.13 | 2.53 / 1.55 | 0.38 / 1.30 |
| `input`: + covariance as input (used by CM-CRC) | 0.41 / 1.13 | -0.01 / 1.15 | 2.40 / 1.54 | 0.34 / 1.28 |
| `psu`: + Bhattacharyya distance loss | 0.68 / 1.39 | 0.27 / 1.38 | 2.51 / 1.52 | 0.59 / 1.46 |

`nll` and `input` are close, and these are single-seed results. `psu` follows the two additions of
Ivanovic et al. ([arXiv:2110.03267](https://arxiv.org/abs/2110.03267)); their code is not released,
so details are our choice. All metrics, including level-set calibration, are in
[results/forecasting/summary.md](results/forecasting/summary.md).

## Setup

Python 3.10. GTSAM 4.2 wheels need NumPy 1.x. The animations need `ffmpeg` on your `PATH`.

```bash
python3 -m venv .venv-estimation
source .venv-estimation/bin/activate
pip install -r requirements.txt
```

## Reproducing the results

Run from the repository root. `data/` (datasets, checkpoints, caches) is not in git, so the first
two steps create it.

```bash
# 1. forecasting datasets -> data/forecasting/{train,val,test}.npz
python -m tracking.forecasting.dataset

# 2. train the three predictors -> data/forecasting/models/
for v in nll input psu; do python -m tracking.forecasting.train --variant $v --seed 0; done

# 3. forecasting benchmark -> results/forecasting/
python -m tracking.forecasting.evaluate

# 4. CM-CRC benchmark -> results/conformal/{metrics.csv,summary.md}
python -m tracking.conformal.experiment

# 5. figures and animations -> results/conformal/
python -m tracking.conformal.visualize
```

Step 4 took about 50 minutes with an RTX 4090 and 30 simulation workers. For a quick check use
`--calibration 150 --test 300 --output-dir /tmp/quick`. Use `--device cpu` and `--workers` to match
your machine. Step 5 caches its simulated errors in `data/conformal/scores.npz`; delete that file
after changing the model or the simulator.

## Code layout

```
tracking/
  tracking_environment.py   24 x 24 m obstacle world and the four enemy motion policies
  drone_estimator.py        drone GPS/IMU fusion (GTSAM iSAM2)
  ugv_estimator.py          joint drone/UGV estimation with the relative camera measurement
  drone_controller.py       drone following controller, uses estimates only
  simulation.py             closed-loop episode: truth, measurements, estimates, covariances
  ugv_predictor.py          Gaussian extrapolation baseline
  forecasting/
    dataset.py              episodes and forecasting windows
    model.py                predictor variants nll, input, psu
    train.py, evaluate.py   training and the forecasting benchmark
    trajectron_pp/          vendored Trajectron++ model code (MIT, see its README)
  conformal/
    calibrate.py            conformal risk control threshold
    channel.py              channel conditions, data splits, packet ages
    rollouts.py             replay trajectories with redrawn noise and forecast them
    margins.py              the four compared safety margins
    experiment.py           CM-CRC benchmark
    visualize.py            builds figures.py and animations.py outputs (shared style.py)
tests/                      unit tests
results/                    benchmark tables, figures and animations
report/                     LaTeX sources
```

## Tests

```bash
python -m unittest discover -s tests -v
```

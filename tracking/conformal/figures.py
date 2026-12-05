"""Static result figures."""
import numpy as np
from tracking.conformal.style import STYLES, tidy
import matplotlib.pyplot as plt
from tracking.conformal.channel import CHANNELS
from tracking.conformal.margins import METHODS
from tracking.forecasting.dataset import DT, FUTURE


def plot_channels(rows, path):
    """Coverage and radius of every method on every channel; `rows` from metrics.csv."""
    channels = list(CHANNELS)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True, layout='constrained')
    for ax, key, label in ((axes[0], 'coverage', 'Coverage (%)'),
                           (axes[1], 'radius', 'Mean safety radius (m)')):
        for offset, (method, (name, colour, marker, _)) in enumerate(STYLES.items()):
            values = np.array([np.mean([float(r[key]) for r in rows
                                        if r['channel'] == c and r['method'] == METHODS[method]])
                               for c in channels])
            ax.plot(100*values if key == 'coverage' else values,
                    np.arange(len(channels))+0.17*(offset-1.5), marker, color=colour,
                    markersize=8, linestyle='none', label=name)
        ax.set_xlabel(label)
        tidy(ax)
    axes[0].axvline(95, color='black', linewidth=1)
    axes[0].text(94.2, -0.75, 'target 95%', ha='right', fontsize=9)
    axes[1].set_xlim(0)
    axes[0].set_yticks(range(len(channels)), channels)
    axes[0].set_ylim(len(channels)-0.5, -0.9)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=4,
               frameon=False)
    fig.suptitle('Our forecaster under a degrading relay link (average of 0.2, 0.6, 1.0 s ahead)')
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_ages(margins, error, scale, channel, ahead, path):
    """Coverage and radius against packet age on one channel.

    error, scale [m, FUTURE]: test errors and forecast spreads at the channel's noise.
    """
    _, latency, loss = CHANNELS[channel]
    pooled = margins.recalibrated(ahead, latency, loss, np.random.default_rng(ahead))
    steps = np.arange(latency, FUTURE-ahead+1)
    coverage = {m: [] for m in STYLES}
    radius = {m: [] for m in STYLES}
    for age in steps:
        h = age+ahead
        radii = margins.radii(ahead, np.full(len(error), h), scale[:, h-1], pooled)
        for m in STYLES:
            coverage[m].append(100*np.mean(error[:, h-1] <= radii[m]))
            radius[m].append(radii[m].mean())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout='constrained')
    for m, (name, colour, marker, style) in STYLES.items():
        for ax, values in zip(axes, (coverage, radius)):
            ax.plot(steps*DT, values[m], style, marker=marker, color=colour, linewidth=2,
                    markersize=6, label=name)
    axes[0].axhline(95, color='black', linewidth=1)
    axes[0].set(xlabel='Age of the packet in use (s)',
                ylabel=f'Coverage {ahead*DT:g} s ahead (%)')
    axes[1].set(xlabel='Age of the packet in use (s)', ylabel='Mean safety radius (m)')
    axes[1].set_ylim(0)
    for ax in axes:
        tidy(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=4,
               frameon=False)
    fig.suptitle(f'Combined channel ({channel}): what happens as information gets older')
    fig.savefig(path, dpi=180)
    plt.close(fig)

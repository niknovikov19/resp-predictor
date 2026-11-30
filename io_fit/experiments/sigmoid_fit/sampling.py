"""Generate target-first training samples and independent test samples. """

import numpy as np
import xarray as xr

from io_fit.code.base import Model
from io_fit.code.models.analyt_wx_sum_nonlin import AnalytWXSumNonlinModel

YBAND_EDGES = (0, 2, 8, 10)
YBAND_FRACTIONS = (0.10, 0.80, 0.10)
INPUT_RANGE = (0, 10)
WEIGHT_RANGE = (-1, 1)


def _draw_samples(rng: np.random.Generator, n_samples: int, n_channels: int,
                  input_range: tuple, weight_range: tuple) -> xr.Dataset:
    """Draw inputs and signed weights independently from their uniform ranges. """
    shape = (n_samples, n_channels)
    dims = ('sample', 'channel')
    return xr.Dataset(
        data_vars={'x': (dims, rng.uniform(*input_range, size=shape)),
                   'w': (dims, rng.uniform(*weight_range, size=shape))},
        coords={'sample': np.arange(n_samples), 'channel': np.arange(n_channels)},
    )


def _sample_band_for_channel(
        model: AnalytWXSumNonlinModel,
        rng: np.random.Generator,
        n_samples: int,
        n_channels: int,
        target_range: tuple,
        derived_chan: int,
        input_range: tuple,
        weight_range: tuple,
        max_sampling_attempts: int
    ) -> xr.Dataset:
    """Generate samples in one output band by solving the weight at one channel. """
    low, high = target_range
    low = max(low, np.finfo(float).eps)
    accepted = []
    remaining = n_samples

    # Limit sampling attempts separately for each output band and derived channel
    for _ in range(max_sampling_attempts):
        batch_size = max(4 * remaining, 64)
        y_draws = rng.uniform(low, high, batch_size)
        samples = _draw_samples(rng, batch_size, n_channels, input_range, weight_range)
        sampled_y = xr.DataArray(y_draws, dims='sample', coords={'sample': samples.sample})
        derived_weights = model.solve_weight(samples.x, samples.w, sampled_y, derived_chan).values
        in_range = (derived_weights >= weight_range[0]) & (derived_weights <= weight_range[1])
        valid = np.flatnonzero(in_range)[:remaining]
        if valid.size:
            selected = samples.isel(sample=valid)
            selected.w.values[:, derived_chan] = derived_weights[valid]
            selected = selected.assign(sampled_y=sampled_y.isel(sample=valid),
                                       derived_chan=('sample', np.full(valid.size, derived_chan)))
            accepted.append(selected)
            remaining -= valid.size
        if remaining == 0:
            return xr.concat(accepted, dim='sample')

    raise RuntimeError(f'Could not fill the target range {target_range} for channel {derived_chan}.')


def gen_samples_by_y(
        model: AnalytWXSumNonlinModel,
        rng: np.random.Generator,
        n_samples: int,
        n_channels: int,
        *,
        yband_edges: tuple = YBAND_EDGES,
        yband_fractions: tuple = YBAND_FRACTIONS,
        input_range: tuple = INPUT_RANGE,
        weight_range: tuple = WEIGHT_RANGE,
        max_sampling_attempts: int = 100
    ) -> xr.Dataset:   # x,w: (sample, channel), y: (sample,)
    """Fill the configured band quotas using balanced solved weight indices. """
    if n_samples < 1 or n_channels < 1:
        raise ValueError('Use at least one sample and one channel.')

    # Set the output quotas and assign solved indices independently
    if (len(yband_edges) != 4 or yband_edges[0] != 0 or yband_edges[-1] != 10
            or not np.all(np.diff(yband_edges) > 0)):
        raise ValueError('Supply increasing band edges from 0 to 10.')
    yband_fractions = np.asarray(yband_fractions, dtype=float)
    fraction_sum = yband_fractions.sum()
    if (yband_fractions.shape != (3,) or np.any(yband_fractions < 0)
            or not np.isclose(fraction_sum, 1)):
        raise ValueError('Supply three nonnegative fractions that sum to 1.')
    quotas = n_samples * (yband_fractions / fraction_sum)
    counts = quotas.astype(int)
    remainder = n_samples - counts.sum()
    counts[np.argsort(-(quotas - counts), kind='stable')[:remainder]] += 1
    bands = np.repeat(np.arange(3), counts)
    derived_chans = rng.permutation(np.arange(n_samples) % n_channels)
    groups = []
    for band, bounds in enumerate(zip(yband_edges[:-1], yband_edges[1:])):
        for derived_chan in range(n_channels):
            count = np.count_nonzero((bands == band) & (derived_chans == derived_chan))
            if count:
                group_samples = _sample_band_for_channel(
                    model, rng, count, n_channels, bounds, derived_chan,
                    input_range, weight_range, max_sampling_attempts,
                )
                groups.append(group_samples)

    # Interleave the groups and evaluate the reference model on the accepted samples
    samples = xr.concat(groups, dim='sample').isel(sample=rng.permutation(n_samples))
    samples = samples.assign_coords(sample=np.arange(n_samples))
    return samples.assign(y=model.simulate(samples.x, samples[['w']]))


def gen_samples_by_w(
        model: Model,
        rng: np.random.Generator,
        n_samples: int,
        n_channels: int,
        *,
        input_range: tuple = INPUT_RANGE,
        weight_range: tuple = WEIGHT_RANGE
    ) -> xr.Dataset:   # x,w: (sample, channel), y: (sample,)
    """Generate reference outputs from unfiltered independent inputs and weights. """
    samples = _draw_samples(rng, n_samples, n_channels, input_range, weight_range)
    return samples.assign(y=model.simulate(samples.x, samples[['w']]))   # TODO: work through vectorization


def plot_summed_drive(samples: xr.Dataset,
                      response: xr.DataArray = None,
                      seed: int = 0,
                      *,
                      ax=None,
                      alpha: float = 0.70,
                      marker_size: float = 9,
                      figsize: tuple = (8.7, 4.2),
                      yband_edges: tuple = YBAND_EDGES,
                      cmap_name: str = 'tab10',
                      drawn_color: str = '#89929e',
                      legend_loc: str = 'best'
                      ):
    """Plot reference or predicted responses by summed input and sampling group. """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # Match each response to its input and weight
    ylabel = 'Reference response $y$' if response is None else 'Predicted response'
    response = samples.y if response is None else response
    drive = (samples.x * samples.w).sum('channel')
    drive, response = xr.align(drive, response, join='exact')
    drive, response = drive.values, response.values

    # Color solved channels separately from independently drawn weights
    chan_var = 'derived_chan' if 'derived_chan' in samples else 'solved_channel'
    if chan_var in samples:
        groups = samples[chan_var].values
        channels = samples.channel.values
        cmap = plt.get_cmap(cmap_name)
        colors = [cmap(i % cmap.N) for i in range(len(channels))]
        labels = [f'Solved channel {channel}' for channel in channels]
    else:
        groups = np.zeros(drive.size, dtype=int)
        colors = [drawn_color]
        labels = ['All weights drawn independently']
    order = np.random.default_rng(seed).permutation(drive.size)

    standalone = ax is None
    if standalone:
        _, ax = plt.subplots(figsize=figsize)
    fig = ax.figure
    ax.scatter(drive[order], response[order], c=[colors[group] for group in groups[order]], s=marker_size,
               alpha=alpha, linewidths=0)
    ax.set(xlabel=r'Summed input $\sum_n w_n x_n$', ylabel=ylabel,
           title='Response vs. summed input')
    ax.grid(alpha=0.2)
    for boundary in yband_edges[1:-1]:
        ax.axhline(boundary, color='#57616f', alpha=0.55, ls='--', lw=0.9)

    # Use the same group colors for the legend
    handles = [Line2D([], [], color=color, label=label, marker='o',
                      linestyle='none', markersize=5)
               for color, label in zip(colors, labels)]
    ax.legend(handles=handles, loc=legend_loc, frameon=False)
    if standalone:
        fig.tight_layout()
    return fig, ax

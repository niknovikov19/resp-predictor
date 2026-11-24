"""Generate target-first training cases and independent test cases. """

import numpy as np
import xarray as xr

from io_fit.code.models.analyt_wx_sum_nonlin import AnalytWXSumNonlinModel

TARGET_EDGES = (0, 2, 8, 10)
TRAIN_FRACTIONS = (0.10, 0.80, 0.10)
INPUT_RANGE = (0, 10)
WEIGHT_RANGE = (-1, 1)


def _draw_cases(rng: np.random.Generator, n_cases: int, n_channels: int,
                input_range: tuple, weight_range: tuple) -> xr.Dataset:
    """Draw inputs and signed weights independently from their uniform ranges. """
    shape = (n_cases, n_channels)
    dims = ('sample', 'channel')
    return xr.Dataset(
        data_vars={'x': (dims, rng.uniform(*input_range, size=shape)),
                   'w': (dims, rng.uniform(*weight_range, size=shape))},
        coords={'sample': np.arange(n_cases), 'channel': np.arange(n_channels)},
    )


def _sample_group(model: AnalytWXSumNonlinModel,
                  rng: np.random.Generator,
                  n_cases: int,
                  n_channels: int,
                  target_range: tuple,
                  index: int,
                  input_range: tuple,
                  weight_range: tuple,
                  max_attempts: int
                  ) -> xr.Dataset:
    """Fill the quota for one output band and one solved weight index. """
    low, high = target_range
    low = max(low, np.finfo(float).eps)
    accepted = []
    remaining = n_cases

    # Draw candidates until the quota is filled, rejecting out-of-range weights
    for _ in range(max_attempts):
        batch_size = max(4 * remaining, 64)
        targets = rng.uniform(low, high, batch_size)
        cases = _draw_cases(rng, batch_size, n_channels, input_range, weight_range)
        target = xr.DataArray(targets, dims='sample', coords={'sample': cases.sample})
        solved = model.solve_weight(cases.x, cases.w, target, index).values
        valid = np.flatnonzero((solved >= weight_range[0]) & (solved <= weight_range[1]))[:remaining]
        if valid.size:
            selected = cases.isel(sample=valid)
            selected.w.values[:, index] = solved[valid]
            selected = selected.assign(target=target.isel(sample=valid),
                                       solved_channel=('sample', np.full(valid.size, index)))
            accepted.append(selected)
            remaining -= valid.size
        if remaining == 0:
            return xr.concat(accepted, dim='sample')

    raise RuntimeError(f'Could not fill the target range {target_range} for channel {index}.')


def gen_samples_by_y(model: AnalytWXSumNonlinModel,
                 rng: np.random.Generator,
                 n_cases: int,
                 n_channels: int,
                 *,
                 target_edges: tuple = TARGET_EDGES,
                 fractions: tuple = TRAIN_FRACTIONS,
                 input_range: tuple = INPUT_RANGE,
                 weight_range: tuple = WEIGHT_RANGE,
                 max_attempts: int = 100
                 ) -> xr.Dataset:
    """Fill the configured band quotas using balanced solved weight indices. """
    if n_cases < 1 or n_channels < 1:
        raise ValueError('Use at least one case and one channel.')

    # Set the output quotas and assign solved indices independently
    if (len(target_edges) != 4 or target_edges[0] != 0 or target_edges[-1] != 10
            or not np.all(np.diff(target_edges) > 0)):
        raise ValueError('Supply increasing band edges from 0 to 10.')
    fractions = np.asarray(fractions, dtype=float)
    if fractions.shape != (3,) or np.any(fractions < 0) or not np.isclose(fractions.sum(), 1):
        raise ValueError('Supply three nonnegative fractions that sum to 1.')
    quotas = n_cases * (fractions / fractions.sum())
    counts = quotas.astype(int)
    remainder = n_cases - counts.sum()
    counts[np.argsort(-(quotas - counts), kind='stable')[:remainder]] += 1
    bands = np.repeat(np.arange(3), counts)
    indices = rng.permutation(np.arange(n_cases) % n_channels)
    groups = []
    for band, bounds in enumerate(zip(target_edges[:-1], target_edges[1:])):
        for index in range(n_channels):
            count = np.count_nonzero((bands == band) & (indices == index))
            if count:
                groups.append(_sample_group(model, rng, count, n_channels, bounds, index,
                                            input_range, weight_range, max_attempts))

    # Interleave the groups and evaluate the reference model on the accepted cases
    cases = xr.concat(groups, dim='sample').isel(sample=rng.permutation(n_cases))
    cases = cases.assign_coords(sample=np.arange(n_cases))
    return cases.assign(y=model.simulate(cases.x, cases[['w']]))


def gen_samples_by_w(model: AnalytWXSumNonlinModel,
                rng: np.random.Generator,
                n_cases: int,
                n_channels: int,
                *,
                input_range: tuple = INPUT_RANGE,
                weight_range: tuple = WEIGHT_RANGE
                ) -> xr.Dataset:
    """Generate reference outputs from unfiltered independent inputs and weights. """
    cases = _draw_cases(rng, n_cases, n_channels, input_range, weight_range)
    return cases.assign(y=model.simulate(cases.x, cases[['w']]))


def plot_summed_drive(samples: xr.Dataset,
                      response: xr.DataArray = None,
                      seed: int = 0,
                      *,
                      ax=None,
                      alpha: float = 0.70,
                      marker_size: float = 9,
                      figsize: tuple = (8.7, 4.2),
                      target_edges: tuple = TARGET_EDGES,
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
    if 'solved_channel' in samples:
        groups = samples.solved_channel.values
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
    for boundary in target_edges[1:-1]:
        ax.axhline(boundary, color='#57616f', alpha=0.55, ls='--', lw=0.9)

    # Use the same group colors for the legend
    handles = [Line2D([], [], color=color, label=label, marker='o',
                      linestyle='none', markersize=5)
               for color, label in zip(colors, labels)]
    ax.legend(handles=handles, loc=legend_loc, frameon=False)
    if standalone:
        fig.tight_layout()
    return fig, ax

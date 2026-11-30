"""Plot labeled xarray data with Matplotlib. """

from itertools import product

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.ticker import NullLocator


def axis_values(data, dim, scale):
    """Sort numeric coordinates and retain the order of text labels. """
    values = data[dim].values
    if np.issubdtype(values.dtype, np.number):
        if scale == 'log2' and not np.all(values > 0):
            raise ValueError(f'Use positive numeric coordinates for the log axis {dim}.')
        order = np.argsort(values)
        return order, values[order], None
    if scale == 'log2':
        raise ValueError(f'Use positive numeric coordinates for the log axis {dim}.')
    order = np.arange(len(values))
    return order, order, values


def set_ticks(axis, positions, labels, scale):
    """Apply text labels or log base 2 ticks where requested. """
    if scale == 'log2':
        labels = [f'{value:,}' for value in positions]
        axis.set_minor_locator(NullLocator())
    if labels is not None:
        axis.set_ticks(positions, labels=labels, rotation=30 if len(positions) > 8 else 0)


def plot_lines(data, x, *, hue=(), ax=None, xscale='linear', **line_options):
    """Plot a DataArray along x with a line for each combination of hue values. """
    if ax is None:
        _, ax = plt.subplots()
    if isinstance(hue, str):
        hue = (hue,)

    # Each line uses one combination of the selected grouping dimensions
    other_dims = [dim for dim in data.dims if dim not in (x, *hue)]
    data = data.squeeze(other_dims, drop=True)
    order, positions, labels = axis_values(data, x, xscale)
    for indices in product(*(range(data.sizes[dim]) for dim in hue)):
        selection = dict(zip(hue, indices))
        line = data.isel(selection).isel({x: order})
        measured = line.notnull().values
        label = ', '.join(f'{dim}={line[dim].item()}' for dim in hue)
        options = {'label': label or None, **line_options}
        ax.plot(positions[measured], line.values[measured], **options)

    if xscale == 'log2':
        ax.set_xscale('log', base=2)
    set_ticks(ax.xaxis, positions, labels, xscale)
    ax.set(xlabel=x, ylabel=data.name or '')
    return ax


def cell_edges(points):
    """Place heatmap cell edges halfway between adjacent coordinates. """
    if len(points) == 1:
        return points[0] + np.array([-0.5, 0.5])
    middle = (points[:-1] + points[1:]) / 2
    return np.r_[2 * points[0] - middle[0], middle, 2 * points[-1] - middle[-1]]


def gaussian_weights(points, samples, sigma):
    """Give each measured coordinate a normalized Gaussian weight. """
    log_weights = -0.5 * ((points[:, None] - samples) / sigma) ** 2
    weights = np.exp(log_weights - log_weights.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def plot_heatmap(data, x, y, *, ax=None, xscale='linear', log_color=False, smooth=None,
                 cmap='viridis', color_label=None):
    """Plot a two-dimensional DataArray with optional Gaussian smoothing. """
    if ax is None:
        _, ax = plt.subplots()
    x_order, x_pos, x_labels = axis_values(data, x, xscale)
    y_order, y_pos, y_labels = axis_values(data, y, 'linear')
    values = data.transpose(y, x).isel({x: x_order, y: y_order}).values
    log_x = xscale == 'log2'
    x_points = np.log2(x_pos) if log_x else x_pos
    norm = None

    # Use the same color limits for measured and smoothed values
    if log_color:
        positive = values[np.isfinite(values) & (values > 0)]
        floor = positive.min() / 10 if positive.size else 1e-8
        values = np.where(np.isfinite(values), np.maximum(values, floor), np.nan)
        finite = values[np.isfinite(values)]
        low, high = (finite.min(), finite.max()) if finite.size else (floor, floor)
        norm = LogNorm(vmin=low, vmax=max(high, low * 1.01))

    # Smooth along both axes using bandwidths in their plotted coordinates
    if smooth is not None:
        if x_labels is not None or y_labels is not None or not np.isfinite(values).all():
            raise ValueError('Smoothing needs numeric coordinates and a complete array.')
        x_plot = np.linspace(x_points[0], x_points[-1], 241)
        y_plot = np.linspace(y_pos[0], y_pos[-1], 301)
        x_weights = gaussian_weights(x_plot, x_points, smooth[0])
        y_weights = gaussian_weights(y_plot, y_pos, smooth[1])
        values = y_weights @ (np.log(values) if log_color else values) @ x_weights.T
        if log_color:
            values = np.exp(values)
        shading = 'gouraud'
    else:
        x_plot, y_plot = cell_edges(x_points), cell_edges(y_pos)
        shading = 'flat'

    mesh = ax.pcolormesh(2**x_plot if log_x else x_plot, y_plot, values, cmap=cmap,
                         norm=norm, shading=shading)
    ax.set(xlabel=x, ylabel=y)
    if log_x:
        ax.set_xscale('log', base=2)
    set_ticks(ax.xaxis, x_pos, x_labels, xscale)
    set_ticks(ax.yaxis, y_pos, y_labels, 'linear')
    ax.figure.colorbar(mesh, ax=ax, label=color_label or data.name or '')
    return ax

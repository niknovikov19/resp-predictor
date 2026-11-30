"""Choose figures for the sigmoid sweep from its xarray results. """

import matplotlib.pyplot as plt
import numpy as np

from io_fit.code.plotting import plot_heatmap, plot_lines

METRICS = (('train_rmse', 'Training'), ('test_rmse', 'Test'))


def hidden_widths(grid):
    """Return the widths when all architectures have equally wide layers and one depth. """
    sizes = [((value,) if type(value) is int else value) for value in grid.get('hidden_sizes', ())]
    if not sizes or not all(layers and len(set(layers)) == 1 for layers in sizes):
        return None
    if len(set(map(len, sizes))) != 1:
        return None
    return [layers[0] for layers in sizes]


def comparison_figure(results, x_dim_name, widths, settings):
    """Show training and test errors by epoch or by one swept parameter. """
    by_epoch = x_dim_name == 'epoch'
    grid_dims = results['final_train_rmse'].dims
    hue = [dim for dim in grid_dims if dim != x_dim_name and results.sizes[dim] > 1]
    xlabel = {'epoch': 'Epoch', 'n_train': 'Training samples'}.get(x_dim_name, x_dim_name)
    xscale = 'log2' if x_dim_name == 'n_train' else 'linear'
    if x_dim_name == 'hidden_sizes' and widths is not None:
        results = results.assign_coords(hidden_sizes=widths)
        xlabel = 'Units per hidden layer'
        xscale = 'log2'

    # Keep training and test curves on matching axes
    fig, axes = plt.subplots(1, 2, figsize=settings['figsize'], sharex=True, sharey=True)
    for ax, (metric, title) in zip(axes, METRICS):
        variable = metric if by_epoch else f'final_{metric}'
        plot_lines(results[variable], x_dim_name, hue=hue, ax=ax, xscale=xscale,
                   marker='.' if by_epoch else 'o')
        ax.set(title=title, xlabel=xlabel, ylabel='')
        ax.grid(alpha=0.2)
    axes[0].set(ylabel='RMSE', ylim=(0, None))
    if hue:
        axes[1].legend()
    fig.tight_layout()
    return fig


def sweep_figures(results, grid, x_dim_name, settings):
    """Yield the configured sweep figures and their output names. """
    if x_dim_name is None:
        return
    widths = hidden_widths(grid)
    name = 'sweep_history.png' if x_dim_name == 'epoch' else 'sweep_rmse.png'
    yield name, comparison_figure(results, x_dim_name, widths, settings)

    # Width-by-epoch heatmaps need at least two distinct widths and epochs
    grid_dims = results['final_train_rmse'].dims
    varied = [dim for dim in grid_dims if results.sizes[dim] > 1]
    if x_dim_name != 'epoch' or varied != ['hidden_sizes'] or widths is None or results.sizes['epoch'] < 2:
        return
    if not all(width > 0 for width in widths):
        return
    singleton_dims = [dim for dim in grid_dims if dim != 'hidden_sizes']
    hist = results.squeeze(singleton_dims, drop=True).assign_coords(hidden_sizes=widths)
    complete = all(np.isfinite(hist[metric].values).all() for metric, _ in METRICS)

    # Omit the smoothed comparison when any training run has missing scores
    for smooth in (None, (0.5, 75)) if complete else (None,):
        fig, axes = plt.subplots(1, 2, figsize=settings['figsize'], sharey=True, layout='constrained')
        fig.suptitle('Smoothed RMSE by width and epoch' if smooth else 'RMSE by width and epoch')
        for ax, (metric, title) in zip(axes, METRICS):
            plot_heatmap(hist[metric], 'hidden_sizes', 'epoch', ax=ax, xscale='log2',
                         log_color=True, smooth=smooth, color_label='RMSE (log scale)')
            ax.set(title=title, xlabel='Units per hidden layer', ylabel='',
                   ylim=(hist.epoch.values[0], hist.epoch.values[-1]))
        axes[0].set_ylabel('Epoch')
        suffix = '_smoothed' if smooth else ''
        yield f'width_epoch_rmse_heatmap{suffix}.png', fig

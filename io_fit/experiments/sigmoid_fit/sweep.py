"""Expand and compare Cartesian grids for the sigmoid fitting experiment. """

import csv
import json
from inspect import signature
from itertools import product

import numpy as np
import xarray as xr

from io_fit.code.predictors.mlp import MLPPredictor


def expand_grid(params, grid, plot_x):
    """Resolve each grid combination into one fit configuration. """
    keys = set(signature(MLPPredictor).parameters) | {'n_train'}
    if not grid or any(key not in keys for key in grid):
        raise ValueError('Set SWEEP_GRID with predictor settings or n_train.')
    if plot_x is not None and plot_x not in grid:
        raise ValueError('Set SWEEP_PLOT_X to a grid key or None.')
    for key, values in grid.items():
        if not isinstance(values, (tuple, list)) or not values:
            raise ValueError(f'Give {key} a nonempty sequence of sweep values.')
        if len(set(map(display_value, values))) != len(values):
            raise ValueError(f'Give {key} distinct sweep values.')

    # Copy the settings that each trial can change
    trials = []
    for values in product(*grid.values()):
        choice = dict(zip(grid, values))
        size = choice.get('n_train', params['sampling']['n_train'])
        if type(size) is not int or size < 1:
            raise ValueError('Use positive integers for n_train.')
        sampling = {**params['sampling'], 'n_train': size}
        predictor = {**params['predictor'], **{k: v for k, v in choice.items() if k != 'n_train'}}
        if predictor.get('max_updates') is not None:
            if 'epochs' in grid:
                raise ValueError('Use max_updates=None when sweeping epochs.')
            predictor.pop('epochs', None)
        trials.append((choice, {**params, 'sampling': sampling, 'predictor': predictor}))
    return trials


def display_value(value):
    """Encode nonnumeric settings in a format shared by CSV and NetCDF. """
    return value if type(value) in (int, float, str) else json.dumps(value)


def save_results(rows, grid, folder):
    """Save the flat CSV and the same results indexed by grid coordinates. """
    folder.mkdir()
    with (folder / 'sweep.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Keep each swept setting as a dimension in Cartesian order
    dims = tuple(grid)
    shape = tuple(map(len, grid.values()))
    coords = {key: [display_value(value) for value in values] for key, values in grid.items()}
    data = {key: (dims, np.asarray([row[key] for row in rows]).reshape(shape))
            for key in rows[0] if key not in grid}
    xr.Dataset(data, coords=coords).to_netcdf(folder / 'sweep.nc', engine='scipy')


def save_comparison(rows, grid, x_key, settings, path):
    """Plot final training and test RMSE along one grid dimension. """
    import matplotlib.pyplot as plt

    x_values = [display_value(value) for value in grid[x_key]]
    hidden_sizes = grid[x_key]
    # Use actual widths when all architectures have the same depth and uniform layers
    uniform_widths = (x_key == 'hidden_sizes'
                      and all(sizes and len(set(sizes)) == 1 for sizes in hidden_sizes)
                      and len(set(map(len, hidden_sizes))) == 1)
    numeric = all(type(value) in (int, float) for value in x_values)
    xlabel = 'Training samples' if x_key == 'n_train' else x_key
    if uniform_widths:
        widths = dict(zip(x_values, (sizes[0] for sizes in hidden_sizes)))
        x_values.sort(key=widths.__getitem__)
        positions = [widths[value] for value in x_values]
        xlabel = 'Units per hidden layer'
    elif numeric:
        x_values.sort()
        positions = x_values
    else:
        positions = range(len(x_values))
    group_keys = [key for key in grid if key != x_key and len(grid[key]) > 1]
    groups = {}
    for row in rows:
        group = tuple(row[key] for key in group_keys)
        groups.setdefault(group, {})[row[x_key]] = row

    # Draw matching curves for the training and held-out scores
    fig, axes = plt.subplots(1, 2, figsize=settings['figsize'], sharex=True, sharey=True)
    for ax, split in zip(axes, ('train', 'test')):
        for group, points in groups.items():
            label = ', '.join(f'{key}={value}' for key, value in zip(group_keys, group))
            ax.plot(positions, [points[x][f'{split}_rmse'] for x in x_values], marker='o', label=label)
        ax.set(title={'train': 'Training', 'test': 'Held-out'}[split], xlabel=xlabel)
        if x_key == 'n_train' or uniform_widths:
            ax.set_xscale('log', base=2)
            ax.set_xticks(positions, labels=[f'{value:,}' for value in positions])
            if uniform_widths and len(positions) > 8:
                ax.tick_params(axis='x', labelrotation=30)
        elif not numeric:
            ax.set_xticks(positions, labels=x_values)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel('RMSE')
    axes[0].set_ylim(bottom=0)
    if group_keys:
        axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=settings['dpi'])
    plt.close(fig)


def run_sweep(trials, grid, samples, fit_trial, folder, *, plot_x):
    """Fit each grid point using shared held-out data and nested training sets. """
    pool = samples['train']
    if 'n_train' in grid:
        # Reproduce the old size sweep's ordering with a separate random stream
        shuffle_seed, = np.random.SeedSequence(trials[0][1]['sampling']['train_seed']).spawn(1)
        rng = np.random.default_rng(shuffle_seed)
        pool = pool.isel(sample=rng.permutation(pool.sizes['sample']))

    # Collect one summary row per fit in Cartesian order
    rows = []
    for trial, (choice, params) in enumerate(trials, 1):
        print(f'\nTrial {trial}/{len(trials)} {choice}', flush=True)
        size = params['sampling']['n_train']
        subset = {'train': pool.isel(sample=slice(size)), 'test': samples['test']}
        scores = fit_trial(trial, params, subset)
        rows.append({'trial': trial, **{key: display_value(value) for key, value in choice.items()}, **scores})
        print(f"Training RMSE: {scores['train_rmse']:.4f}  Held-out RMSE: {scores['test_rmse']:.4f}")

    save_results(rows, grid, folder / 'results')
    if plot_x is not None:
        (folder / 'figures').mkdir()
        save_comparison(rows, grid, plot_x, trials[0][1]['plots'], folder / 'figures' / 'sweep_rmse.png')

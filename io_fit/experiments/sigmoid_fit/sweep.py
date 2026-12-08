"""Run the sigmoid parameter grid and collect scores by setting and epoch. """

import json
from collections.abc import Mapping, Sequence
from inspect import signature
from itertools import product
from typing import cast

import numpy as np
import xarray as xr

from io_fit.code.predictors.mlp import MLPPredictor

from .fit import prepare_samples, run_fit
from .param_defs import FitParams, MLPPredParams, WXSampleParams

METRICS = ('updates', 'train_rmse', 'test_rmse')


def build_grid_coords(
        grid: Mapping[str, Sequence[object]]  # parameter name to nonempty list or tuple of sweep values
    ) -> dict[str, list[int | float] | list[str]]:  # parameter name to 1D coordinate labels
    """Build one xarray coordinate list per sweep parameter, using numbers or string labels. """
    coords: dict[str, list[int | float] | list[str]] = {}
    for key, values in grid.items():
        if not isinstance(values, (tuple, list)) or not values:
            raise ValueError(f'Give {key} a nonempty sequence of sweep values.')

        # Keep numeric axes numeric and use JSON for nonstring values on other axes
        labels: list[int | float] | list[str]
        if all(type(value) in (int, float) for value in values):
            labels = cast(list[int | float], list(values))
        else:
            labels = [value if isinstance(value, str) else json.dumps(value) for value in values]
        if len(set(labels)) != len(labels):
            raise ValueError(f'Give {key} distinct sweep values.')
        coords[key] = labels
    return coords


def expand_grid(
        params: FitParams,
        grid: Mapping[str, Sequence[object]]  # e.g. {'n_train': (100, 500), 'hidden_sizes': ((32,), (64, 64))}
    ) -> list[tuple[dict[str, object], FitParams]]:  # (swept values, resolved fit parameters) per combination
    """Apply each combination of grid values to the fixed experiment settings. """
    keys = (set(signature(MLPPredictor).parameters) - {'epochs'}) | {'n_train'}
    if 'epochs' in grid:
        raise ValueError("Set epochs in params['predictor'] so it is fixed across the sweep.")
    if not grid or any(key not in keys for key in grid):
        raise ValueError('Use predictor settings or n_train as sweep keys.')

    fit_params_grid: list[tuple[dict[str, object], FitParams]] = []
    for values in product(*grid.values()):
        swept_values = dict(zip(grid, values))
        n_train = swept_values.get('n_train', params['sampling']['n_train'])
        if type(n_train) is not int or n_train < 1:
            raise ValueError('Use positive integers for n_train.')
        sampling: WXSampleParams = {**params['sampling'], 'n_train': n_train}
        predictor = {**params['predictor'], **{key: swept_values[key] for key in grid if key != 'n_train'}}
        if type(predictor.get('hidden_sizes')) is int:
            predictor['hidden_sizes'] = (predictor['hidden_sizes'],)
        fit_params: FitParams = {**params, 'sampling': sampling, 'predictor': cast(MLPPredParams, predictor)}
        fit_params_grid.append((swept_values, fit_params))
    return fit_params_grid


def build_sweep_dataset(coords, fit_results):
    """Build one dataset from final scores and measured epoch histories. """
    grid_dims = tuple(coords)
    grid_shape = tuple(map(len, coords.values()))
    epochs = sorted({row['epoch'] for result in fit_results for row in result['history']})
    epoch_index = {epoch: index for index, epoch in enumerate(epochs)}

    # Place final scores and training progress on their respective dimensions
    final = {key: np.empty(grid_shape, dtype=int if key == 'updates' else float) for key in METRICS}
    history = {key: np.full((*grid_shape, len(epochs)), np.nan) for key in METRICS}
    for grid_index, result in zip(np.ndindex(grid_shape), fit_results):
        for key in METRICS:
            final[key][grid_index] = result[key]
        for row in result['history']:
            index = (*grid_index, epoch_index[row['epoch']])
            for key in METRICS:
                history[key][index] = row[key]

    data = {f'final_{key}': (grid_dims, values) for key, values in final.items()}
    data.update({key: ((*grid_dims, 'epoch'), values) for key, values in history.items()})
    return xr.Dataset(data, coords={**coords, 'epoch': epochs})


def run_sweep(params, grid, *, on_fit=None):
    """Train one MLP per grid combination and return its scores as xarray. """
    coords = build_grid_coords(grid)
    fit_params_grid = expand_grid(params, grid)
    pool_size = max(fit_params['sampling']['n_train'] for _, fit_params in fit_params_grid)
    pool_sample_params = {**params['sampling'], 'n_train': pool_size}
    samples = prepare_samples(params['model'], pool_sample_params)
    train_pool = samples['train']

    # Permute the shared pool once so smaller training sets are nested
    if 'n_train' in grid:
        shuffle_seed, = np.random.SeedSequence(params['sampling']['train_seed']).spawn(1)
        rng = np.random.default_rng(shuffle_seed)
        train_pool = train_pool.isel(sample=rng.permutation(train_pool.sizes['sample']))

    # Keep the scores and history once each trained predictor has been used
    fit_results = []
    for exp_number, (swept_values, fit_params) in enumerate(fit_params_grid, 1):
        print(f'\nFit {exp_number}/{len(fit_params_grid)} {swept_values}', flush=True)
        n_train = fit_params['sampling']['n_train']
        fit_samples = {'train': train_pool.isel(sample=slice(n_train)), 'test': samples['test']}
        fit_result = run_fit(fit_params['model'], fit_params['sampling'], fit_params['predictor'],
                             samples=fit_samples)
        fit_results.append({key: fit_result[key] for key in (*METRICS, 'history')})
        if on_fit is not None:
            on_fit(exp_number, fit_params, fit_result)
        print(f"Training RMSE: {fit_result['train_rmse']:.4f}  Held-out RMSE: {fit_result['test_rmse']:.4f}")
        del fit_result

    return build_sweep_dataset(coords, fit_results)

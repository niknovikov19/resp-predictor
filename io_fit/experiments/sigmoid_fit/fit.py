"""Generate samples and fit one sigmoid predictor. """

from collections.abc import Callable
from typing import Optional

import numpy as np
import xarray as xr

from io_fit.code.models.analyt_wx_sum_nonlin import AnalytWXSumNonlinModel
from io_fit.code.predictors.mlp import FitReport, MLPPredictor, NormReportMode

from .param_defs import MLPPredParams, WXModelParams, WXSampleParams, get_train_sampling_method
from .sampling import YBAND_EDGES, gen_samples_by_w, gen_samples_by_y


def pack_xw_features(
        samples: xr.Dataset   # x,w: (sample, channel)
    ) -> xr.DataArray:   # (sample, feature) - x1,...xn,w1,...wn
    """Pack inputs and then weights into a labeled feature array. """
    labels = [f'{var}{channel}' for var in ('x', 'w') for channel in samples.channel.values]
    values = np.concatenate([samples[var].transpose('sample', 'channel').values
                             for var in ('x', 'w')], axis=1)
    return xr.DataArray(values, dims=('sample', 'feature'),
                        coords={'sample': samples.sample, 'feature': labels})


def fit_predictor(
        train_samples: xr.Dataset,
        pred_params: MLPPredParams,
        *,
        test_samples: Optional[xr.Dataset] = None,
        record_history=False,
        norm_report: Optional[NormReportMode] = None,
        on_report: Optional[Callable[[FitReport], None]] = None
    ) -> MLPPredictor:
    """Train an MLP to predict reference outputs y from inputs x and weights w. """
    predictor = MLPPredictor(**pred_params)
    features = pack_xw_features(train_samples)
    test_data = None if test_samples is None else (pack_xw_features(test_samples), test_samples.y)
    predictor.fit(features, train_samples.y, test_data=test_data, record_history=record_history,
                  norm_report=norm_report, on_report=on_report)
    return predictor


def _eval_squared_errors(squared_errors: xr.DataArray, count: int) -> xr.Dataset:
    """Return the sample count and the square root of the mean squared error. """
    return xr.Dataset({'count': count, 'rmse': float(np.sqrt(squared_errors.mean()))})


def eval_pred(
        y_true: xr.DataArray,   # (sample,)
        y_pred: xr.DataArray   # (sample,)
    ) -> xr.Dataset:   # count and rmse are scalars
    """Return the sample count and RMSE across all predictions. """
    y_true, y_pred = xr.align(y_true, y_pred, join='exact')
    return _eval_squared_errors((y_pred - y_true) ** 2, y_true.size)


def eval_pred_by_yband(
        y_true: xr.DataArray,   # (sample,)
        y_pred: xr.DataArray,   # (sample,)
        *,
        yband_edges: tuple = YBAND_EDGES
    ) -> xr.Dataset:   # count and rmse: (band,)
    """Return sample counts and RMSE overall and by reference output band. """
    # Require matching sample coordinates before subtracting the outputs
    y_true, y_pred = xr.align(y_true, y_pred, join='exact')
    squared_errors = (y_pred - y_true) ** 2

    # Assign samples to bands using their reference outputs
    lower_cutoff, upper_cutoff = yband_edges[1:3]
    band_masks = {
        'overall': xr.ones_like(y_true, dtype=bool),
        'lower tail': y_true < lower_cutoff,
        'middle': (y_true >= lower_cutoff) & (y_true <= upper_cutoff),
        'upper tail': y_true > upper_cutoff,
    }

    # Count samples and average squared errors within each band
    scores = [_eval_squared_errors(squared_errors.where(mask), int(mask.sum()))
              for mask in band_masks.values()]
    return xr.concat(scores, dim=xr.IndexVariable('band', list(band_masks)))


def generate_wx_samples(
        model: AnalytWXSumNonlinModel,
        n_channels: int,
        sample_params: WXSampleParams
    ) -> dict[str, xr.Dataset]:   # 'train'/'test', x,w: (sample, channel), y: (sample,),
    """Sample inputs x and weights w for training and testing and compute reference outputs y. """
    input_range = sample_params['input_range']
    weight_range = sample_params['weight_range']

    # Generate training set
    train_rng = np.random.default_rng(sample_params['train_seed'])
    n_train = sample_params['n_train']
    method = get_train_sampling_method(sample_params)
    if method == 'by_y':
        # Sample y, x[1..n], and w[1..k-1,k+1..n], derive w[k], random k
        train_samples = gen_samples_by_y(
            model, train_rng, n_train, n_channels,
            yband_edges=sample_params['yband_edges'], yband_fractions=sample_params['yband_fractions'],
            input_range=input_range, weight_range=weight_range,
            max_sampling_attempts=sample_params['max_sampling_attempts'],
        )
        print('Solved weights per channel:', np.bincount(train_samples.derived_chan.values))
    else:
        # Sample x[1..n], w[1..n], compute y
        train_samples = gen_samples_by_w(
            model, train_rng, n_train, n_channels, input_range=input_range, weight_range=weight_range,
        )

    # Generate test set
    test_rng = np.random.default_rng(sample_params['test_seed'])
    test_samples = gen_samples_by_w(
        model, test_rng, sample_params['n_test'], n_channels, input_range=input_range, weight_range=weight_range,
    )

    # Each dataset has x,w: (sample, channel), y: (sample,), with n_train or n_test samples
    # For by_y training, sampled_y and derived_chan both have dimensions (sample,)
    # Draw sampled_y first, then solve the weight at channel index derived_chan to match it
    return {'train': train_samples, 'test': test_samples}


def prepare_samples(
        model_params: WXModelParams,
        sample_params: WXSampleParams
    ) -> dict[str, xr.Dataset]:   # 'train' and 'test' datasets
    """Build the reference model and generate training and test samples. """
    model = AnalytWXSumNonlinModel(gain=model_params['gain'])
    return generate_wx_samples(model, model_params['n_channels'], sample_params)


def run_fit(
        model_params: WXModelParams,
        sample_params: WXSampleParams,
        pred_params: MLPPredParams,
        *,
        samples: Optional[dict[str, xr.Dataset]] = None,
        norm_report: Optional[NormReportMode] = None,
        on_report: Optional[Callable[[FitReport], None]] = None
    ) -> dict:
    """Train one predictor and return its samples, predictions, scores, and history. """
    if samples is None:
        samples = prepare_samples(model_params, sample_params)
    predictor = fit_predictor(samples['train'], pred_params, test_samples=samples['test'],
                              record_history=True, norm_report=norm_report, on_report=on_report)

    # Score predictions after the final optimizer update
    yband_edges = sample_params['yband_edges']
    predictions = {split: predictor.predict(pack_xw_features(data)) for split, data in samples.items()}
    scores = {split: eval_pred_by_yband(data.y, predictions[split], yband_edges=yband_edges)
              for split, data in samples.items()}
    rmse = {f'{split}_rmse': float(score.rmse.sel(band='overall')) for split, score in scores.items()}
    return {
        'samples': samples, 'predictions': predictions, 'predictor': predictor, 'scores': scores,
        'updates': predictor.n_updates, 'history': predictor.history, **rmse,
    }

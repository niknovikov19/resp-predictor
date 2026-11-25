"""Run the sigmoid experiment as a script or a module. """

import csv
import hashlib
import json
import sys
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import xarray as xr

# Add the repo root when running this file directly
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from io_fit.code.base import Experiment
from io_fit.experiments.sigmoid_fit.sampling import (
    TARGET_EDGES, gen_samples_by_w, gen_samples_by_y, plot_summed_drive,
)
from io_fit.experiments.sigmoid_fit.sweep import expand_grid, run_sweep
from io_fit.code.models.analyt_wx_sum_nonlin import AnalytWXSumNonlinModel
from io_fit.code.predictors.mlp import MLPPredictor

RUN_LABEL = 'run3'
ARTIFACTS = Path(__file__).resolve().parent / 'artifacts'

# Each grid key takes a sequence of values, including one-value sequences
RUN_SWEEP = 0
SWEEP_GRID = {
    'epochs': (500,),
    'hidden_sizes': ((1024, 1024),),
    'learning_rate': (0.001, 0.0001),
}
SWEEP_FULL_ARTIFACTS = 1
SWEEP_PLOT_X = 'learning_rate'  # Use a grid key or None to skip the comparison plot

# Editable defaults matching walkthrough.ipynb
PARAMS = {
    'model': {'gain': 1, 'n_channels': 4},
    'sampling': {
        'train_sampling': 'by_w',
        'n_train': 1000,
        'n_test': 200,
        'input_range': (0, 10),
        'weight_range': (-1, 1),
        'target_edges': (0, 2, 8, 10),
        'train_fractions': (0.25, 0.5, 0.25),
        'max_attempts': 100,
        'train_seed': 7,
        'test_seed': 8,
    },
    'predictor': {
        'seed': 9,
        'hidden_sizes': (1024, 1024),
        'learning_rate': 0.0001,
        'batch_size': 128,
        'epochs': 1500,
        'report_every': 20,
        'verbose': True,
    },
    'plots': {
        'seed': 7,
        'figsize': (11, 4),
        'reference_alpha': 0.06,
        'prediction_alpha': 0.16,
        'marker_size': 9,
        'cmap_name': 'tab10',
        'drawn_color': '#89929e',
        'legend_loc': 'best',
        'dpi': 150,
    },
}


def make_features(samples: xr.Dataset) -> xr.DataArray:
    """Pack inputs and then weights into a labeled feature array. """
    labels = [f'{var}{channel}' for var in ('x', 'w') for channel in samples.channel.values]
    values = np.concatenate([samples[var].transpose('sample', 'channel').values
                             for var in ('x', 'w')], axis=1)
    return xr.DataArray(values, dims=('sample', 'feature'),
                        coords={'sample': samples.sample, 'feature': labels})


def fit_predictor(train, seed: int = 7, *, test_samples=None, record_history=False,
                  **predictor_options) -> MLPPredictor:
    """Train one MLP on the experiment's input and weight features. """
    predictor = MLPPredictor(seed=seed, **{'verbose': True, **predictor_options})
    features = make_features(train)
    test_data = None if test_samples is None else (make_features(test_samples), test_samples.y)
    predictor.fit(features, train.y, test_data=test_data, record_history=record_history)
    return predictor


def evaluate(y: xr.DataArray, y_pred: xr.DataArray, *, target_edges=TARGET_EDGES) -> xr.Dataset:
    """Return sample counts and RMSE overall and by reference output band. """
    y, y_pred = xr.align(y, y_pred, join='exact')
    lo, hi = target_edges[1:3]
    masks = [xr.ones_like(y, dtype=bool), y < lo, (y >= lo) & (y <= hi), y > hi]
    error2 = (y_pred - y) ** 2
    return xr.Dataset(
        data_vars={'count': ('band', [int(mask.sum()) for mask in masks]),
                   'rmse': ('band', [float(np.sqrt(error2.where(mask).mean())) for mask in masks])},
        coords={'band': ['overall', 'lower tail', 'middle', 'upper tail']},
    )


def generate_samples(model, n_channels, settings):
    """Generate training samples using the selected method and independent test samples. """
    ranges = {key: settings[key] for key in ('input_range', 'weight_range')}
    train_rng = np.random.default_rng(settings['train_seed'])
    n_train = settings['n_train']
    method = settings['train_sampling']

    # Use the same two training modes as the notebook
    if method == 'by_y':
        train_samples = gen_samples_by_y(
            model, train_rng, n_train, n_channels,
            target_edges=settings['target_edges'], fractions=settings['train_fractions'],
            max_attempts=settings['max_attempts'], **ranges,
        )
        print('Solved weights per channel:', np.bincount(train_samples.solved_channel.values))
    elif method == 'by_w':
        train_samples = gen_samples_by_w(model, train_rng, n_train, n_channels, **ranges)
    else:
        raise ValueError("Set train_sampling to 'by_y' or 'by_w'.")

    test_rng = np.random.default_rng(settings['test_seed'])
    test_samples = gen_samples_by_w(model, test_rng, settings['n_test'], n_channels, **ranges)
    return {'train': train_samples, 'test': test_samples}


def prepare_samples(params):
    """Generate the datasets specified by one experiment configuration. """
    model = AnalytWXSumNonlinModel(gain=params['model']['gain'])
    return generate_samples(model, params['model']['n_channels'], params['sampling'])


def save_response_figures(samples, predictions, sampling, settings, folder):
    """Save the notebook's reference and predicted response comparisons. """
    import matplotlib.pyplot as plt

    target_edges = sampling['target_edges']
    titles = (f"Training samples ({sampling['train_sampling']})", 'Test samples')
    keys = ('seed', 'marker_size', 'cmap_name', 'drawn_color', 'legend_loc')
    plot_options = {key: settings[key] for key in keys}
    lo, hi = target_edges[1:-1]

    # Use the same axes and sampling guides for both comparisons
    for kind in ('reference', 'prediction'):
        fig, axes = plt.subplots(1, 2, figsize=settings['figsize'], sharex=True, sharey=True)
        for ax, (split, data), title in zip(axes, samples.items(), titles):
            response = predictions[split] if kind == 'prediction' else None
            plot_summed_drive(data, response=response, ax=ax, alpha=settings[f'{kind}_alpha'],
                              target_edges=target_edges, **plot_options)
            if kind == 'reference':
                y = data.y
                lower = float((y < lo).mean())
                middle = float(((y >= lo) & (y <= hi)).mean())
                upper = float((y > hi).mean())
                title += f'\nLower {lower:.0%}  |  Middle {middle:.0%}  |  Upper {upper:.0%}'
            ax.set_title(title)
        fig.tight_layout()
        fig.savefig(folder / f'{kind}.png', dpi=settings['dpi'])
        plt.close(fig)


def save_training_curve(history, settings, path, *, by_updates=False):
    """Plot training and test RMSE at the recorded checkpoints. """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=settings['figsize'])
    key, label = ('updates', 'Adam updates') if by_updates else ('epoch', 'Epoch')
    steps = [row[key] for row in history]
    for split in ('train', 'test'):
        ax.plot(steps, [row[f'{split}_rmse'] for row in history], marker='.', label=split.title())
    ax.set(xlabel=label, ylabel='RMSE', title='Training and test RMSE during fitting')
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=settings['dpi'])
    plt.close(fig)


def save_params(folder, params):
    """Save the run label and settings as JSON. """
    (folder / 'params').mkdir(parents=True)
    params_json = json.dumps({'run_label': RUN_LABEL, **params}, indent=2)
    (folder / 'params' / 'params.json').write_text(params_json + '\n', encoding='utf-8')


def save_artifacts(folder, params, samples, predictions, predictor, scores):
    """Write parameters, samples, predictor, figures, and results for one fit. """
    save_params(folder, params)
    for name in ('samples', 'predictor', 'figures', 'results'):
        (folder / name).mkdir()
    predictor.save(folder / 'predictor' / 'mlp.pt')

    # Save each split's samples, per-sample predictions, and band scores
    for split, data in samples.items():
        data.to_netcdf(folder / 'samples' / f'{split}.nc', engine='scipy')
        results = data[['y']].assign(y_pred=predictions[split])
        results.to_dataframe().to_csv(folder / 'results' / f'{split}_predictions.csv')
        bands = scores[split].to_dataframe()
        bands.to_csv(folder / 'results' / f'{split}_rmse.csv')
        print(f'\n{split.title()} RMSE\n{bands.to_string()}')

    # Persist full-precision checkpoint metrics and render all figures
    with (folder / 'results' / 'training_rmse.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=('epoch', 'updates', 'train_rmse', 'test_rmse'))
        writer.writeheader()
        writer.writerows(predictor.history)
    save_response_figures(samples, predictions, params['sampling'], params['plots'], folder / 'figures')
    save_training_curve(predictor.history, params['plots'], folder / 'figures' / 'training_rmse.png',
                        by_updates=predictor.max_updates is not None)


def run_fit(params, folder=None, *, samples=None):
    """Fit once, score both sets, and optionally save the full artifacts. """
    if samples is None:
        samples = prepare_samples(params)
    predictor = fit_predictor(samples['train'], test_samples=samples['test'],
                              record_history=folder is not None, **params['predictor'])

    # Score predictions after the final optimizer update
    target_edges = params['sampling']['target_edges']
    predictions = {split: predictor.predict(make_features(data)) for split, data in samples.items()}
    scores = {split: evaluate(data.y, predictions[split], target_edges=target_edges)
              for split, data in samples.items()}
    if folder is not None:
        save_artifacts(folder, params, samples, predictions, predictor, scores)
    rmse = {f'{split}_rmse': float(score.rmse.sel(band='overall')) for split, score in scores.items()}
    return {'updates': predictor.n_updates, **rmse}


def publish_artifacts(temp_output_dir, run_dir):
    """Copy completed files into the final run folder. """
    for file in temp_output_dir.rglob('*'):
        if not file.is_file():
            continue
        dest = run_dir / file.relative_to(temp_output_dir)
        dest.parent.mkdir(parents=True, exist_ok=True)

        # Create the published copy with the destination's permissions
        with NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
            pending = Path(temp.name)
        try:
            copyfile(file, pending)
            pending.replace(dest)
        finally:
            pending.unlink(missing_ok=True)


def params_hash(params):
    """Hash the settings used to generate an artifact folder. """
    payload = json.dumps(params, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()[:10]


def fit_name(params):
    """Keep the main fit settings visible in the artifact folder name. """
    sampling, predictor = params['sampling'], params['predictor']
    if predictor.get('max_updates') is None:
        budget = f"ep_{predictor['epochs']}"
    else:
        budget = f"upd_{predictor['max_updates']}"
    hidden_sizes = predictor.get('hidden_sizes')
    if hidden_sizes is None:
        hidden_sizes = MLPPredictor(**predictor).hidden_sizes
    hidden = '_'.join(map(str, hidden_sizes)) or '0'
    return (f"{RUN_LABEL}__gen_{sampling['train_sampling']}__n_{sampling['n_train']}"
            f"__{budget}__bat_{predictor['batch_size']}__lr_{predictor['learning_rate']}"
            f"__nhid_{hidden}__{params_hash(params)}")


class SigmoidFitExperiment(Experiment):
    """Run one sigmoid fit or a Cartesian sweep and publish its outputs. """

    def run(self) -> None:
        """Write outputs to a temporary folder and publish them when complete. """
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=ARTIFACTS) as tmp:
            temp_output_dir = Path(tmp)
            if RUN_SWEEP:
                name = self._sweep(temp_output_dir)
            else:
                name = fit_name(PARAMS)
                run_fit(PARAMS, temp_output_dir)
            run_dir = ARTIFACTS / name
            publish_artifacts(temp_output_dir, run_dir)
        print(f'\nArtifacts saved to {run_dir}')

    def _sweep(self, temp_output_dir):
        """Prepare shared data and run the configured grid. """
        trials = expand_grid(PARAMS, SWEEP_GRID, SWEEP_PLOT_X)
        size = max(params['sampling']['n_train'] for _, params in trials)
        pool_params = {**PARAMS, 'sampling': {**PARAMS['sampling'], 'n_train': size}}
        samples = prepare_samples(pool_params)
        settings = {**PARAMS, 'sweep': {'grid': SWEEP_GRID, 'grid_order': list(SWEEP_GRID),
                                       'full_artifacts': SWEEP_FULL_ARTIFACTS, 'plot_x': SWEEP_PLOT_X}}
        save_params(temp_output_dir, settings)

        def fit_trial(trial, params, subset):
            """Run a grid point with its optional numbered artifact folder. """
            folder = None
            if SWEEP_FULL_ARTIFACTS:
                folder = temp_output_dir / 'runs' / f'{trial:04d}__{fit_name(params)}'
            return run_fit(params, folder, samples=subset)

        run_sweep(trials, SWEEP_GRID, samples, fit_trial, temp_output_dir, plot_x=SWEEP_PLOT_X)
        return f'{RUN_LABEL}__sweep__{params_hash(settings)}'


if __name__ == '__main__':
    import matplotlib

    matplotlib.use('Agg')
    SigmoidFitExperiment().run()

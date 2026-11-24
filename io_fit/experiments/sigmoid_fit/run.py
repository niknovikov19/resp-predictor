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
from io_fit.code.models.analyt_wx_sum_nonlin import AnalytWXSumNonlinModel
from io_fit.code.predictors.mlp import MLPPredictor

RUN_LABEL = 'run3'
ARTIFACTS = Path(__file__).resolve().parent / 'artifacts'

# Training-size sweep settings
RUN_SWEEP = 0
SWEEP_SIZES = (1000, 2000, 4000, 8000, 16000)
SWEEP_BUDGET = 'updates'  # 'epochs' or 'updates'
SWEEP_MAX_UPDATES = 8000
SWEEP_FULL_ARTIFACTS = 1

# Editable defaults matching walkthrough.ipynb
PARAMS = {
    'model': {'gain': 1, 'n_channels': 4},
    'sampling': {
        'train_sampling': 'by_w',
        'n_train': 4000,
        'n_test': 1000,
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
        'hidden_sizes': (256, 256),
        'learning_rate': 0.001,
        'batch_size': 128,
        'epochs': 300,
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


def fit_and_score(samples, params, folder=None):
    """Fit once, score both sets, and optionally save the full artifacts. """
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


def save_size_curve(rows, settings, path):
    """Plot final training and held-out RMSE against training-set size. """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=settings['figsize'])
    sizes = [row['n_train'] for row in rows]
    ax.plot(sizes, [row['train_rmse'] for row in rows], marker='o', label='Training')
    ax.plot(sizes, [row['test_rmse'] for row in rows], marker='o', label='Held-out')
    ax.set(xlabel='Training samples', ylabel='RMSE', title='RMSE vs. training-set size')
    ax.set_xscale('log', base=2)
    ax.set_xticks(sizes, labels=[f'{size:,}' for size in sizes])
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=settings['dpi'])
    plt.close(fig)


def run_size_sweep(samples, params, folder):
    """Fit at each training size using prefixes of one shuffled sample pool. """
    sampling = params['sampling']
    sweep = params['sweep']
    pool = samples['train']

    # Shuffle once with a reproducible stream separate from sample generation
    shuffle_seed, = np.random.SeedSequence(sampling['train_seed']).spawn(1)
    rng = np.random.default_rng(shuffle_seed)
    pool = pool.isel(sample=rng.permutation(pool.sizes['sample']))

    # Reuse the held-out set and predictor settings for every fit
    rows = []
    for size in sweep['sizes']:
        print(f'\nTraining size {size}', flush=True)
        subset = {'train': pool.isel(sample=slice(size)), 'test': samples['test']}
        fit_params = {**params, 'sampling': {**sampling, 'n_train': size}}
        fit_folder = folder / 'runs' / f'n_{size}' if sweep['full_artifacts'] else None
        scores = fit_and_score(subset, fit_params, fit_folder)
        rows.append({'n_train': size, **scores})
        print(f"Training RMSE: {scores['train_rmse']:.4f}  Held-out RMSE: {scores['test_rmse']:.4f}")

    # Save the settings, final scores, and learning curve
    save_params(folder, params)
    (folder / 'results').mkdir()
    (folder / 'figures').mkdir()
    with (folder / 'results' / 'size_sweep.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=('n_train', 'updates', 'train_rmse', 'test_rmse'))
        writer.writeheader()
        writer.writerows(rows)
    save_size_curve(rows, params['plots'], folder / 'figures' / 'size_sweep.png')


def publish_artifacts(staging, run_dir):
    """Publish staged files with permissions inherited from the destination. """
    for file in staging.rglob('*'):
        if not file.is_file():
            continue
        dest = run_dir / file.relative_to(staging)
        dest.parent.mkdir(parents=True, exist_ok=True)

        # Create the published copy with the destination's permissions
        with NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
            pending = Path(temp.name)
        try:
            copyfile(file, pending)
            pending.replace(dest)
        finally:
            pending.unlink(missing_ok=True)


class SigmoidFitExperiment(Experiment):
    """Run the notebook workflow or compare several training-set sizes. """

    def run(self) -> None:
        """Fit, score, and save the experiment with the configured settings. """
        params = PARAMS
        if RUN_SWEEP:
            if not SWEEP_SIZES or any(type(size) is not int or size < 1 for size in SWEEP_SIZES):
                raise ValueError('Set SWEEP_SIZES to a sequence of positive integers.')
            if SWEEP_BUDGET not in ('epochs', 'updates'):
                raise ValueError("Set SWEEP_BUDGET to 'epochs' or 'updates'.")
            sizes = tuple(sorted(set(SWEEP_SIZES)))
            predictor = {**params['predictor']}
            if SWEEP_BUDGET == 'updates':
                predictor.pop('epochs')
                predictor['max_updates'] = SWEEP_MAX_UPDATES
            params = {
                **params,
                'sampling': {**params['sampling'], 'n_train': sizes[-1]},
                'predictor': predictor,
                'sweep': {'sizes': sizes, 'budget': SWEEP_BUDGET, 'full_artifacts': SWEEP_FULL_ARTIFACTS},
            }
        sampling = params['sampling']
        model = AnalytWXSumNonlinModel(gain=params['model']['gain'])
        samples = generate_samples(model, params['model']['n_channels'], sampling)

        # Build a stable run name from the editable settings
        payload = json.dumps(params, sort_keys=True, separators=(',', ':')).encode('utf-8')
        param_hash = hashlib.sha256(payload).hexdigest()[:10]
        predictor = params['predictor']
        if predictor.get('max_updates') is None:
            budget_label = f"ep_{predictor['epochs']}"
        else:
            budget_label = f"upd_{predictor['max_updates']}"
        hidden_sizes = predictor.get('hidden_sizes')
        if hidden_sizes is None:
            hidden_sizes = MLPPredictor(**predictor).hidden_sizes
        hidden_label = '_'.join(map(str, hidden_sizes)) or '0'
        size_label = 'sweep' if RUN_SWEEP else f"n_{sampling['n_train']}"
        run_name = (f"{RUN_LABEL}__gen_{sampling['train_sampling']}__{size_label}"
                    f"__{budget_label}__bat_{predictor['batch_size']}"
                    f"__lr_{predictor['learning_rate']}__nhid_{hidden_label}__{param_hash}")
        run_dir = ARTIFACTS / run_name

        # Finish generating every artifact before replacing a previous run's files
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=ARTIFACTS) as tmp:
            staging = Path(tmp)
            if RUN_SWEEP:
                run_size_sweep(samples, params, staging)
            else:
                fit_and_score(samples, params, staging)
            publish_artifacts(staging, run_dir)
        print(f'\nArtifacts saved to {run_dir}')


if __name__ == '__main__':
    import matplotlib

    matplotlib.use('Agg')
    SigmoidFitExperiment().run()

"""Write and publish results for the sigmoid experiment. """

import csv
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile

from io_fit.code.predictors.mlp import MLPPredictor

from .param_defs import get_train_sampling_method
from .sampling import plot_summed_drive


def save_response_figures(samples, predictions, sampling, settings, folder):
    """Save the notebook's reference and predicted response comparisons. """
    import matplotlib.pyplot as plt

    yband_edges = sampling['yband_edges']
    titles = (f'Training samples ({get_train_sampling_method(sampling)})', 'Test samples')
    keys = ('seed', 'marker_size', 'cmap_name', 'drawn_color', 'legend_loc')
    plot_options = {key: settings[key] for key in keys}
    lo, hi = yband_edges[1:-1]

    # Use the same axes and sampling guides for both comparisons
    for kind in ('reference', 'prediction'):
        fig, axes = plt.subplots(1, 2, figsize=settings['figsize'], sharex=True, sharey=True)
        for ax, (split, data), title in zip(axes, samples.items(), titles):
            response = predictions[split] if kind == 'prediction' else None
            plot_summed_drive(data, response=response, ax=ax, alpha=settings[f'{kind}_alpha'],
                              yband_edges=yband_edges, **plot_options)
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
    if by_updates and history and 'skipped_steps' in history[-1]:
        label = 'Adam step attempts'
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


def save_params(folder, run_label, params):
    """Save the run label and settings as JSON. """
    (folder / 'params').mkdir(parents=True)
    params_json = json.dumps({'run_label': run_label, **params}, indent=2)
    (folder / 'params' / 'params.json').write_text(params_json + '\n', encoding='utf-8')


def save_fit(folder, run_label, params, fit_result):
    """Write parameters, samples, predictor, figures, and results for one fit. """
    samples, predictions = fit_result['samples'], fit_result['predictions']
    predictor, scores = fit_result['predictor'], fit_result['scores']
    save_params(folder, run_label, params)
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
    history = fit_result['history']
    fields = ('epoch', 'updates', 'train_rmse', 'test_rmse')
    optional_fields = ('jacobian_norm_sq', 'hessian_norm_sq', 'param_norm_sq',
                       'backtracked_steps', 'skipped_steps')
    fields += tuple(name for name in optional_fields if any(name in row for row in history))
    with (folder / 'results' / 'epoch_metrics.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(history)
    save_response_figures(samples, predictions, params['sampling'], params['plots'], folder / 'figures')
    save_training_curve(fit_result['history'], params['plots'], folder / 'figures' / 'training_rmse.png',
                        by_updates=predictor.max_updates is not None)


def save_sweep(folder, results):
    """Write one NetCDF and CSV views of the final and checkpoint scores. """
    folder.mkdir()
    results.to_netcdf(folder / 'sweep.nc', engine='scipy')

    # Write one final-score row per training run
    final_names = ('final_updates', 'final_train_rmse', 'final_test_rmse')
    final = results[list(final_names)].to_dataframe().reset_index()
    grid_dims = results['final_train_rmse'].dims
    metrics = ['updates', 'train_rmse', 'test_rmse']
    final.rename(columns=dict(zip(final_names, metrics)), inplace=True)
    final.to_csv(folder / 'sweep.csv', columns=[*grid_dims, *metrics], index=False)

    # Export only the epochs at which scores were actually measured
    history = results[metrics].to_dataframe().dropna(subset=['updates']).reset_index()
    history['updates'] = history['updates'].astype(int)
    history.to_csv(folder / 'sweep_history.csv',
                   columns=[*grid_dims, 'epoch', *metrics], index=False)


def save_figures(folder, figures, dpi):
    """Write and close each named Matplotlib figure. """
    import matplotlib.pyplot as plt

    folder.mkdir()
    for name, fig in figures:
        try:
            fig.savefig(folder / name, dpi=dpi)
        finally:
            plt.close(fig)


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


def build_fit_dir_name(run_label, params):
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
    method = get_train_sampling_method(sampling)
    return (f"{run_label}__gen_{method}__n_{sampling['n_train']}"
            f"__{budget}__bat_{predictor['batch_size']}__lr_{predictor['learning_rate']}"
            f"__nhid_{hidden}__{params_hash(params)}")

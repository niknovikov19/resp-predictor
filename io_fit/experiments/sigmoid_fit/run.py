"""Run the sigmoid experiment as a script or a module. """

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

# Add the repo root when running this file directly
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from io_fit.experiments.sigmoid_fit.artifacts import (
    build_fit_dir_name, params_hash, publish_artifacts, save_figures, save_fit, save_params, save_sweep,
)
from io_fit.experiments.sigmoid_fit.fit import run_fit
from io_fit.experiments.sigmoid_fit.sweep import run_sweep


RUN_LABEL = 'run4'
ARTIFACTS = Path(__file__).resolve().parent / 'artifacts'

# Each grid key takes a sequence of values, including one-value sequences
RUN_SWEEP = 1
SWEEP_GRID = {
    'learning_rate': (0.0005,),
    #'hidden_sizes': tuple((2**n, 2**n) for n in range(3, 12)),
    'hidden_sizes': (16, 32, 64, )
}
SAVE_PER_FIT_ARTIFACTS = 0
SWEEP_PLOT_X_DIM_NAME = 'epoch'  # Epoch histories and width heatmaps, a grid key for final scores, or None

# Editable defaults matching walkthrough.ipynb
PARAMS = {
    'model': {'gain': 1, 'n_channels': 4},
    'sampling': {
        'train_sampling_method': 'by_w',
        'n_train': 1000,
        'n_test': 200,
        'input_range': (0, 10),
        'weight_range': (-1, 1),
        'yband_edges': (0, 2, 8, 10),
        'yband_fractions': (0.25, 0.5, 0.25),
        'max_sampling_attempts': 100,
        'train_seed': 7,
        'test_seed': 8,
    },
    'predictor': {
        # 'device': 'cuda',  # Use an NVIDIA GPU
        'seed': 9,
        'hidden_sizes': (1024, 1024),
        'learning_rate': 0.0005,
        'batch_size': 128,
        'epochs': 800,
        'report_every': 50,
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


def run_configured_sweep(folder):
    """Run the configured grid and write the selected outputs. """
    from io_fit.experiments.sigmoid_fit.sweep_plots import sweep_figures

    if SWEEP_PLOT_X_DIM_NAME not in (None, 'epoch') and SWEEP_PLOT_X_DIM_NAME not in SWEEP_GRID:
        raise ValueError("Set SWEEP_PLOT_X_DIM_NAME to 'epoch', a grid key, or None.")
    settings = {**PARAMS, 'sweep': {
        'grid': SWEEP_GRID,
        'grid_order': list(SWEEP_GRID),
        'save_per_fit_artifacts': SAVE_PER_FIT_ARTIFACTS,
        'plot_x_dim_name': SWEEP_PLOT_X_DIM_NAME,
        'results_version': 3,
    }}

    def save_run(exp_number, fit_params, fit_result):
        """Save this training run before starting the next one. """
        name = f'{exp_number:04d}__{build_fit_dir_name(RUN_LABEL, fit_params)}'
        save_fit(folder / 'runs' / name, RUN_LABEL, fit_params, fit_result)

    # Write all outputs from the same set of training runs
    results = run_sweep(PARAMS, SWEEP_GRID, on_fit=save_run if SAVE_PER_FIT_ARTIFACTS else None)
    save_params(folder, RUN_LABEL, settings)
    save_sweep(folder / 'results', results)
    if SWEEP_PLOT_X_DIM_NAME is not None:
        figures = sweep_figures(results, SWEEP_GRID, SWEEP_PLOT_X_DIM_NAME, PARAMS['plots'])
        save_figures(folder / 'figures', figures, PARAMS['plots']['dpi'])
    return f'{RUN_LABEL}__sweep__{params_hash(settings)}'


def main():
    """Run one fit or a sweep and publish the completed files. """
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ARTIFACTS) as tmp:
        folder = Path(tmp)
        if RUN_SWEEP:
            name = run_configured_sweep(folder)
        else:
            name = build_fit_dir_name(RUN_LABEL, PARAMS)
            fit_result = run_fit(PARAMS['model'], PARAMS['sampling'], PARAMS['predictor'])
            save_fit(folder, RUN_LABEL, PARAMS, fit_result)
        run_dir = ARTIFACTS / name
        publish_artifacts(folder, run_dir)
    print(f'\nArtifacts saved to {run_dir}')


if __name__ == '__main__':
    import matplotlib

    matplotlib.use('Agg')
    main()

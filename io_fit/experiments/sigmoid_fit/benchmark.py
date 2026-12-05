"""Time individual training optimizations on the fit_demo.ipynb workload. """

from argparse import ArgumentParser
from io import BytesIO
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch
import xarray as xr
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from io_fit.code.predictors import mlp

from .fit import prepare_samples, run_fit
from .param_defs import MLPPredParams, WXModelParams, WXSampleParams


SKIP_LIVE_PLOT = True
SEED_BASE = 7
MODEL_PARAMS: WXModelParams = {'gain': 1, 'n_channels': 16}
SAMPLE_PARAMS: WXSampleParams = {
    'train_sampling_method': 'by_w', 'n_train': 1000, 'n_test': 200,
    'input_range': (0, 10), 'weight_range': (-1, 1), 'yband_edges': (0, 2, 8, 10),
    'train_seed': SEED_BASE, 'test_seed': SEED_BASE + 1,
}
PRED_PARAMS: MLPPredParams = {
    'device': 'cpu', 'hidden_sizes': (64, 64), 'gain_fn': 'softplus',
    'learning_rate': 0.005, 'weight_decay': 0, 'beta1': 0.9, 'beta2': 0.9, 'eps': 1e-6, 'amsgrad': False,
    'grad_penalty_weight': 0.1, 'hessian_penalty_weight': 0.1, 'hessian_method': 'hutchinson',
    'batch_size': 512, 'epochs': 500, 'report_every': 10, 'verbose': False, 'seed': SEED_BASE + 2,
}
PREDICTOR_FLAGS = {
    'parameter_backward': 'PARAMETER_ONLY_BACKWARD',
    'deferred_metrics': 'DEFER_METRIC_READS',
    'precomputed_shuffles': 'PRECOMPUTE_SHUFFLES',
    'fused_adam': 'FUSED_ADAM',
    'cuda_graphs': 'CUDA_GRAPHS',
}
VARIANTS = ('baseline', *PREDICTOR_FLAGS, 'all_supported')


def _make_plot_report():
    """Build a notebook-style report callback that encodes frames with Agg. """
    fig = Figure(figsize=(7, 6.5), layout='constrained')
    FigureCanvasAgg(fig)
    rmse_ax, norm_ax = fig.subplots(2, 1, sharex=True)
    rmse_ax.set_ylabel('RMSE')
    norm_ax.set(xlabel='Epoch', ylabel='Squared norm', title='Training norms (epoch average)')
    norm_ax.set_yscale('symlog', linthresh=1e-6)
    fields = {
        'train_rmse': (rmse_ax, 'Training'), 'test_rmse': (rmse_ax, 'Test'),
        'jacobian_norm_sq': (norm_ax, 'Jacobian'), 'hessian_norm_sq': (norm_ax, 'Hessian (est.)'),
        'param_norm_sq': (norm_ax, 'Parameters'),
    }
    lines = {name: ax.plot([], [], marker='.', label=label)[0] for name, (ax, label) in fields.items()}
    labels = {}
    for ax in (rmse_ax, norm_ax):
        ax.grid(True)
        names = [name for name, (field_ax, _) in fields.items() if field_ax is ax]
        labels.update(zip(names, ax.legend(prop={'family': 'monospace'}).get_texts()))
    epochs: list[int] = []
    values: dict[str, list[float]] = {name: [] for name in fields}

    def plot_report(report: mlp.FitReport) -> None:
        """Update all curves and encode their current frame. """
        epochs.append(report['epoch'])
        for name, line in lines.items():
            value = report[name]
            values[name].append(value)
            line.set_data(epochs, values[name])
            label = fields[name][1]
            precision = '.4f' if name.endswith('_rmse') else '.3e'
            labels[name].set_text(f'{label}  {value:{precision}}')
        for ax in (rmse_ax, norm_ax):
            ax.relim()
            ax.autoscale_view()
            ax.set_ylim(bottom=0, auto=True)
        with BytesIO() as png:
            fig.savefig(png, format='png')

    return fig, plot_report


def _time_fit(pred_params: MLPPredParams, samples: dict[str, xr.Dataset]) -> tuple[float, int]:
    """Time one full fit and return seconds and the number of Adam updates. """
    fig, on_report = (None, None) if SKIP_LIVE_PLOT else _make_plot_report()
    device = pred_params['device']
    try:
        if device == 'cuda':
            torch.cuda.synchronize()
        start = perf_counter()
        result = run_fit(MODEL_PARAMS, SAMPLE_PARAMS, pred_params, samples=samples,
                         norm_report='epoch_mean', on_report=on_report)
        if device == 'cuda':
            torch.cuda.synchronize()
        return perf_counter() - start, result['updates']
    finally:
        if fig is not None:
            fig.clear()


def _run_trial(variant, pred_params: MLPPredParams, samples: dict[str, xr.Dataset]) -> tuple[float, int]:
    """Set every flag for one sequential trial and restore it afterward. """
    flags = {
        flag: (variant in (name, 'all_supported')
               and (name != 'cuda_graphs' or pred_params['device'] == 'cuda'))
        for name, flag in PREDICTOR_FLAGS.items()
    }
    with patch.multiple(mlp, **flags):
        return _time_fit(pred_params, samples)


def main() -> None:
    """Benchmark selected variants sequentially and print their wall times. """
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default=PRED_PARAMS['device'])
    parser.add_argument('--epochs', type=int, default=PRED_PARAMS['epochs'])
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--variant', choices=('all', *VARIANTS), default='all')
    args = parser.parse_args()
    if min(args.epochs, args.repeats) < 1:
        parser.error('--epochs and --repeats must be positive')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in this PyTorch environment')
    variants = list(VARIANTS if args.variant == 'all' else (args.variant,))
    if args.device == 'cpu' and 'cuda_graphs' in variants:
        variants.remove('cuda_graphs')
        print('cuda_graphs skipped (requires CUDA)', flush=True)
    if not variants:
        return
    if args.device == 'cuda' and args.epochs < 5 and {'cuda_graphs', 'all_supported'}.intersection(variants):
        parser.error('CUDA Graph trials need at least 5 epochs to include a replay')

    # Share the samples and seeds across all fits
    samples = prepare_samples(MODEL_PARAMS, SAMPLE_PARAMS)
    pred_params = {**PRED_PARAMS, 'device': args.device, 'epochs': args.epochs}
    warmup_params = {**pred_params, 'epochs': 4}
    device_name = torch.cuda.get_device_name() if args.device == 'cuda' else 'CPU'
    plot_state = 'off' if SKIP_LIVE_PLOT else 'on'
    print(f'{device_name} | PyTorch {torch.__version__} | {torch.get_num_threads()} intra-op threads'
          f' | {args.epochs} epochs | {args.repeats} repeats | live PNG rendering {plot_state}', flush=True)
    for variant in variants:
        _run_trial(variant, warmup_params, samples)

    # Rotate the order between repeats to vary each trial's position
    timings: dict[str, list[float]] = {variant: [] for variant in variants}
    for repeat in range(args.repeats):
        start = repeat % len(variants)
        for variant in variants[start:] + variants[:start]:
            elapsed, updates = _run_trial(variant, pred_params, samples)
            timings[variant].append(elapsed)
            print(f'{repeat + 1}/{args.repeats} {variant:<22} {elapsed:8.3f} s | {updates:,} updates', flush=True)

    baseline = median(timings['baseline']) if 'baseline' in timings else None
    print(f'\n{"Variant":<22} {"Median (s)":>10} {"Range (s)":>19} {"Speedup":>8}')
    for variant, times in timings.items():
        center = median(times)
        span = f'{min(times):.3f} to {max(times):.3f}'
        speedup = f'{baseline / center:.2f}x' if baseline is not None else '—'
        print(f'{variant:<22} {center:10.3f} {span:>19} {speedup:>8}')
    if args.device == 'cpu' and 'precomputed_shuffles' in timings:
        print('The precomputed-shuffle CPU result measures bookkeeping.')


if __name__ == '__main__':
    main()

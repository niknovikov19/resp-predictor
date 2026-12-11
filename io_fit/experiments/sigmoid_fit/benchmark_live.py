"""PNG rendering and CUDA tracing for the sigmoid live-fit benchmark. """

from collections.abc import Callable
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import torch
import xarray as xr
from IPython.display import DisplayHandle, Image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from io_fit.code.predictors import mlp

from .fit import run_fit
from .live_fit import FitTiming, run_live_fit
from .param_defs import MLPPredParams, WXModelParams, WXSampleParams
from .plot_trace import export_fit_trace


def _make_report_plot(pred_params: MLPPredParams, norm_report: mlp.NormReportMode | None):
    """Build a renderer for the fit curves and display each frame in the same output. """
    by_updates = pred_params.get('max_updates') is not None
    step = 'updates' if by_updates else 'epoch'
    step_label = 'Adam updates' if by_updates else 'Epoch'
    if by_updates and pred_params.get('step_reject_rel_tol') is not None:
        step_label = 'Adam step attempts'

    n_panels = 1 if norm_report is None else 2
    fig = Figure(figsize=(7, 3 * n_panels + 0.5), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(n_panels, 1, sharex=True, squeeze=False)[:, 0]
    rmse_ax = axes[0]
    rmse_ax.set_ylabel('RMSE')
    axes[-1].set_xlabel(step_label)
    fields = {'train_rmse': (rmse_ax, 'Training'), 'test_rmse': (rmse_ax, 'Test')}
    if norm_report is not None:
        norm_ax = axes[1]
        mode_label = 'last minibatch' if norm_report == 'last_batch' else 'epoch average'
        norm_ax.set(title=f'Training norms ({mode_label})', ylabel='Squared norm')
        norm_ax.set_yscale('symlog', linthresh=1e-6)
        hessian_label = 'Hessian (est.)' if pred_params.get('hessian_method') == 'hutchinson' else 'Hessian'
        fields.update(jacobian_norm_sq=(norm_ax, 'Jacobian'), hessian_norm_sq=(norm_ax, hessian_label),
                      param_norm_sq=(norm_ax, 'Parameters'))
    display = DisplayHandle()
    lines, labels = {}, {}

    def draw(reports: list[mlp.FitReport]) -> None:
        """Draw all completed checkpoints and show the most recent metric values. """
        first_frame = not lines
        latest = reports[-1]
        if first_frame:
            for ax in axes:
                ax.grid(True)
                names = [name for name, (axis, _) in fields.items() if ax is axis and latest.get(name) is not None]
                for name in names:
                    lines[name], = ax.plot([], [], marker='.', label=fields[name][1])
                if names:
                    loc = 'best' if ax is rmse_ax else 'lower right'
                    labels.update(zip(names, ax.legend(loc=loc, prop={'family': 'monospace'}).get_texts()))

        steps = [row[step] for row in reports]
        for name, line in lines.items():
            line.set_data(steps, [row.get(name, float('nan')) for row in reports])
            value = latest.get(name, float('nan'))
            label = fields[name][1]
            precision = '.4f' if name.endswith('_rmse') else '.3e'
            labels[name].set_text(f'{label}  {value:{precision}}')
        for ax in axes:
            ax.relim()
            ax.autoscale_view()
            ax.set_ylim(bottom=0, auto=True)
        if 'skipped_steps' in latest:
            rmse_ax.set_title(f"Backtracked {latest['backtracked_steps']:,}  |  Skipped {latest['skipped_steps']:,}")

        with BytesIO() as png:
            fig.savefig(png, format='png')
            frame = Image(data=png.getvalue(), format='png')
        if first_frame:
            display.display(frame)
        else:
            display.update(frame)

    return draw


async def run_benchmark_fit(
        model_params: WXModelParams, sample_params: WXSampleParams, pred_params: MLPPredParams,
        *, samples: dict[str, xr.Dataset], norm_report: mlp.NormReportMode | None,
        live_plot: bool, async_metric_reads: bool, plot_interval=0.5, trace_path: Path | None = None,
        trace_redraw_epoch: int | None = None,
        plot_reports: Callable[[list[mlp.FitReport]], None] | None = None
) -> tuple[dict, FitTiming]:
    """Time one fit and optionally trace a PNG redraw during training. """
    start = perf_counter_ns()
    draw = plot_reports if live_plot else None
    if live_plot and draw is None:
        draw = _make_report_plot(pred_params, norm_report)
    profiler = nullcontext() if trace_path is None else torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])

    anchor_ns = None
    fit_start = fit_end = 0

    def fit(on_report):
        """Run the sigmoid fit with the selected metric-read and trace settings. """
        nonlocal anchor_ns, fit_start, fit_end
        with profiler, patch.object(mlp, 'ASYNC_METRIC_READS', async_metric_reads):
            if trace_path is not None:
                with torch.profiler.record_function('live fit clock anchor'):
                    anchor_ns = perf_counter_ns()
            fit_start = perf_counter_ns()
            result = run_fit(model_params, sample_params, pred_params, samples=samples,
                             norm_report=norm_report, on_report=on_report)
            fit_end = perf_counter_ns()
        return result

    redraws = []
    shown = 0

    def draw_frame(reports):
        """Record the time spent sending or rendering one frame. """
        nonlocal shown
        redraw_start = perf_counter_ns()
        draw(reports)
        redraws.append((redraw_start, perf_counter_ns()))
        shown = len(reports)

    def draw_trace_frame(reports):
        """Draw one frame after the requested epoch to leave time for comparison. """
        if not redraws and reports[-1]['epoch'] >= trace_redraw_epoch:
            draw_frame(reports)

    render = None
    if draw is not None:
        render = draw_frame if trace_redraw_epoch is None else draw_trace_frame
        if trace_redraw_epoch is not None:
            # Check often for the target epoch while the renderer waits to draw
            plot_interval = min(0.05, plot_interval)
    result, timing = await run_live_fit(fit, plot_reports=render, plot_interval=plot_interval)

    # Show reports skipped by the trace condition once training is complete
    if draw is not None and shown < len(result['history']):
        draw_frame(result['history'])
    timing['fit_seconds'] = (fit_end - fit_start) / 1e9
    timing['total_seconds'] = (perf_counter_ns() - start) / 1e9
    timing['live_redraws'] = sum(end < fit_end for _, end in redraws)
    if trace_path is not None:
        export_fit_trace(profiler, trace_path, anchor_ns, redraws)
    return result, timing

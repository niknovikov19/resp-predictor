"""Fit in a worker and render completed reports on the notebook thread. """

import asyncio
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from queue import Empty, SimpleQueue
from time import perf_counter_ns
from typing import TypedDict
from unittest.mock import patch

import torch
import xarray as xr
from IPython.display import DisplayHandle, Image
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from io_fit.code.predictors import mlp

from .fit import run_fit
from .param_defs import MLPPredParams, WXModelParams, WXSampleParams


class FitTiming(TypedDict):
    fit_seconds: float
    total_seconds: float
    live_redraws: int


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


def _export_trace(profiler, path: Path, anchor_ns, redraws: list[tuple[int, int]]) -> None:
    """Put notebook redraw spans on the worker's CUDA trace timeline. """
    profiler.export_chrome_trace(str(path))
    trace = json.loads(path.read_text(encoding='utf-8'))
    events = trace['traceEvents']
    anchor = next(event for event in events if event.get('name') == 'live fit clock anchor' and event['ph'] == 'X')
    thread = {'pid': anchor['pid'], 'tid': -1}
    events.append({'ph': 'M', 'name': 'thread_name', **thread, 'args': {'name': 'Notebook chart'}})
    events.extend({'ph': 'X', 'name': 'live plot redraw', 'cat': 'notebook', **thread,
                   'ts': anchor['ts'] + (start - anchor_ns) / 1000, 'dur': (end - start) / 1000}
                  for start, end in redraws)
    path.write_text(json.dumps(trace), encoding='utf-8')


async def run_live_fit(
        model_params: WXModelParams, sample_params: WXSampleParams, pred_params: MLPPredParams,
        *, samples: dict[str, xr.Dataset], norm_report: mlp.NormReportMode | None,
        live_plot: bool, async_metric_reads: bool, plot_interval=0.5, trace_path: Path | None = None,
        trace_redraw_epoch: int | None = None,
        plot_reports: Callable[[list[mlp.FitReport]], None] | None = None
) -> tuple[dict, FitTiming]:
    """Return the fit result and timing, with optional notebook redraws and a CUDA trace. """
    start = perf_counter_ns()
    draw = plot_reports if live_plot else None
    if live_plot and draw is None:
        draw = _make_report_plot(pred_params, norm_report)
    reports = SimpleQueue() if draw is not None else None
    profiler = nullcontext() if trace_path is None else torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])

    def fit_in_worker():
        """Run the full fit and publish CPU reports without waiting for the chart. """
        with profiler, patch.object(mlp, 'ASYNC_METRIC_READS', async_metric_reads):
            anchor_ns = None
            if trace_path is not None:
                with torch.profiler.record_function('live fit clock anchor'):
                    anchor_ns = perf_counter_ns()
            fit_start = perf_counter_ns()
            result = run_fit(model_params, sample_params, pred_params, samples=samples,
                             norm_report=norm_report, on_report=None if reports is None else reports.put)
            fit_end = perf_counter_ns()
        return result, fit_start, fit_end, anchor_ns

    # The executor also joins the worker if the notebook cell is interrupted
    visible_reports, redraws = [], []
    with ThreadPoolExecutor(max_workers=1) as worker:
        fit = asyncio.get_running_loop().run_in_executor(worker, fit_in_worker)
        while draw is not None and not fit.done():
            await asyncio.wait({fit}, timeout=plot_interval if redraws else min(0.05, plot_interval))
            if fit.done():
                break

            # Combine all newly available reports into one redraw
            previous_count = len(visible_reports)
            while True:
                try:
                    visible_reports.append(reports.get_nowait())
                except Empty:
                    break
            if len(visible_reports) == previous_count:
                continue
            # A trace uses one live frame after graph setup to leave time for comparison
            if trace_redraw_epoch is not None and visible_reports[-1]['epoch'] < trace_redraw_epoch:
                continue
            redraw_start = perf_counter_ns()
            draw(visible_reports)
            redraws.append((redraw_start, perf_counter_ns()))
            if trace_redraw_epoch is not None:
                break
        result, fit_start, fit_end, anchor_ns = await fit

    if draw is not None and result['history'] and (not redraws or len(visible_reports) < len(result['history'])):
        redraw_start = perf_counter_ns()
        draw(result['history'])
        redraws.append((redraw_start, perf_counter_ns()))
    timing: FitTiming = {'fit_seconds': (fit_end - fit_start) / 1e9,
                         'total_seconds': (perf_counter_ns() - start) / 1e9,
                         'live_redraws': sum(end < fit_end for _, end in redraws)}
    if trace_path is not None:
        _export_trace(profiler, trace_path, anchor_ns, redraws)
    return result, timing

"""Run a fit on a worker and deliver its reports to the notebook thread. """

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from queue import Empty, SimpleQueue
from time import perf_counter_ns
from typing import TypedDict, TypeVar


Report = TypeVar('Report')
Result = TypeVar('Result')


class FitTiming(TypedDict):
    """Fit duration, adapter duration, and chart updates completed during the fit. """

    fit_seconds: float
    total_seconds: float
    live_redraws: int


def _collect_reports(pending: SimpleQueue[Report], reports: list[Report]) -> bool:
    """Append queued reports in order and return whether any arrived. """
    previous_count = len(reports)
    while True:
        try:
            reports.append(pending.get_nowait())
        except Empty:
            return len(reports) != previous_count


async def run_live_fit(
        fit: Callable[[Callable[[Report], None] | None], Result],
        *, plot_reports: Callable[[list[Report]], None] | None = None, plot_interval=0.5
) -> tuple[Result, FitTiming]:
    """Run a callable that accepts a report sink and send cumulative reports to the chart. """
    start = perf_counter_ns()
    pending = SimpleQueue() if plot_reports is not None else None
    sink = pending.put if pending is not None else None

    def fit_in_worker():
        """Measure the fit on its worker thread. """
        fit_start = perf_counter_ns()
        result = fit(sink)
        return result, fit_start, perf_counter_ns()

    reports, redraw_ends = [], []
    # Join the worker even if the notebook cell is interrupted
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = asyncio.get_running_loop().run_in_executor(worker, fit_in_worker)
        if pending is not None and plot_reports is not None:
            while not future.done():
                await asyncio.wait({future}, timeout=plot_interval if redraw_ends else min(0.05, plot_interval))
                if not future.done() and _collect_reports(pending, reports):
                    plot_reports(reports)
                    redraw_ends.append(perf_counter_ns())
        result, fit_start, fit_end = await future

    # Deliver reports that arrived after the last live update
    if pending is not None and plot_reports is not None and _collect_reports(pending, reports):
        plot_reports(reports)
    timing: FitTiming = {'fit_seconds': (fit_end - fit_start) / 1e9,
                         'total_seconds': (perf_counter_ns() - start) / 1e9,
                         'live_redraws': sum(end < fit_end for end in redraw_ends)}
    return result, timing

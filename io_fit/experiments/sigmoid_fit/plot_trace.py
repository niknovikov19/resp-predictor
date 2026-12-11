"""Measure metric readback and GPU activity during notebook redraws. """

import json
from bisect import bisect_left, bisect_right
from collections import Counter
from operator import itemgetter
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from typing import TypedDict


class ReplayTiming(TypedDict):
    intervals: int
    median_ms: float
    gpu_active_percent: float
    longest_idle_ms: float


class FitTrace(TypedDict):
    kernels: int
    checkpoints: int
    checkpoints_with_copy: int
    checkpoints_with_wait: int
    host_waits: Counter[str]
    host_wait_ms: float
    captures: int
    redraw_ms: list[float]
    replays_per_interval: int
    during_redraw: ReplayTiming | None
    outside_redraw: ReplayTiming | None


def export_fit_trace(profiler, path: Path, anchor_ns: int, chart_spans: list[tuple[int, int]],
                     *, chart_event='live plot redraw') -> None:
    """Align notebook callback timestamps with the CUDA profiler timeline. """
    profiler.export_chrome_trace(str(path))
    trace = json.loads(path.read_bytes())
    events = trace['traceEvents']
    anchor = next((event for event in events if event.get('name') == 'live fit clock anchor'
                   and event['ph'] == 'X'), None)
    if anchor is None:
        raise ValueError('The profiler did not record the fit clock anchor.')

    thread = {'pid': anchor['pid'], 'tid': -1}
    events.append({'ph': 'M', 'name': 'thread_name', **thread, 'args': {'name': 'Notebook chart'}})
    events.extend({'ph': 'X', 'name': chart_event, 'cat': 'notebook', **thread,
                   'ts': anchor['ts'] + (start - anchor_ns) / 1000, 'dur': (end - start) / 1000}
                  for start, end in chart_spans)
    path.write_text(json.dumps(trace), encoding='utf-8')


class CudaFitTrace:
    """Profiler and chart-send timestamps for one fit. """

    def __init__(self, device):
        """Enable tracing only for a fit on an available CUDA device. """
        import torch

        self.cuda_available = torch.device(device).type == 'cuda' and torch.cuda.is_available()
        self.profiler = None
        self.anchor_ns = None
        self.send_spans: list[tuple[int, int]] = []

    def wrap_fit(self, fit):
        """Return a fit callable that profiles the worker thread. """
        if not self.cuda_available:
            return fit

        import torch

        def profile_fit(publish_report):
            """Record the clock anchor and run the fit under the CUDA profiler. """
            activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            with torch.profiler.profile(activities=activities) as profiler:
                with torch.profiler.record_function('live fit clock anchor'):
                    self.anchor_ns = perf_counter_ns()
                result = fit(publish_report)
            self.profiler = profiler
            return result

        return profile_fit

    def wrap_plotly_send(self, update_chart):
        """Return a chart callback that timestamps sends from the notebook thread. """
        if not self.cuda_available or update_chart is None:
            return update_chart

        def time_plotly_send(reports):
            """Time one call to the existing chart callback. """
            start = perf_counter_ns()
            update_chart(reports)
            self.send_spans.append((start, perf_counter_ns()))

        return time_plotly_send

    def summarize(self) -> str:
        """Return the stall summary and discard the temporary Chrome trace. """
        if not self.cuda_available:
            return 'CUDA stall check skipped. The fit needs an available CUDA device.'
        if self.profiler is None or self.anchor_ns is None:
            return 'CUDA stall check inconclusive. No completed fit was profiled.'

        with TemporaryDirectory() as folder:
            path = Path(folder) / 'fit_trace.json'
            try:
                export_fit_trace(self.profiler, path, self.anchor_ns, self.send_spans, chart_event='Plotly send')
                return summarize_plotly_trace(path)
            except ValueError as error:
                return f'CUDA stall check inconclusive. {error}'
            finally:
                self.profiler = None


def _read_trace_categories(path: Path) -> dict[str, list[dict]]:
    """Group complete Chrome trace events by category. """
    events = json.loads(path.read_bytes())['traceEvents']
    by_category: dict[str, list[dict]] = {}
    for event in events:
        if event.get('ph') == 'X' and 'cat' in event:
            by_category.setdefault(event['cat'], []).append(event)
    return by_category


def _fit_reports(by_category: dict[str, list[dict]]) -> list[dict]:
    """Return CPU report markers in order, skipping the first report. """
    return sorted((event for event in by_category.get('user_annotation', [])
                   if event['name'] == 'fit report metrics'), key=itemgetter('ts'))[1:]


def _report_calls(reports: list[dict], cpu_ops: list[dict], calls: list[dict]) -> list[list[dict]]:
    """Find CUDA API calls made by each CPU report span, including across thread IDs. """
    timestamp = itemgetter('ts')
    cpu_ops = sorted(cpu_ops, key=timestamp)
    calls = sorted(calls, key=timestamp)
    matched = []
    for report in reports:
        pid, tid = report['pid'], report['tid']
        start, end = report['ts'], report['ts'] + report['dur']
        ops = cpu_ops[bisect_left(cpu_ops, start, key=timestamp):bisect_left(cpu_ops, end, key=timestamp)]
        external_ids = {event.get('args', {}).get('External id') for event in ops
                        if event['pid'] == pid and event['tid'] == tid}
        external_ids.add(report.get('args', {}).get('External id'))
        external_ids.discard(None)
        candidates = calls[bisect_left(calls, start, key=timestamp):bisect_left(calls, end, key=timestamp)]
        # Kineto can attach CUDA API calls to a different host thread ID
        matched.append([event for event in candidates if event['pid'] == pid and (
            event['tid'] == tid or event.get('args', {}).get('External id') in external_ids
        )])
    return matched


def _merge_gpu_spans(events: list[dict]) -> list[tuple[float, float]]:
    """Combine overlapping GPU work across streams so each microsecond counts once. """
    spans = []
    for event in sorted(events, key=itemgetter('ts')):
        start = event['ts']
        end = start + event['dur']
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(end, spans[-1][1]))
        else:
            spans.append((start, end))
    return spans


def _replay_timing(windows: list[tuple[float, float]], gpu_spans: list[tuple[float, float]]) -> ReplayTiming | None:
    """Measure wall time and observed GPU work within complete report intervals. """
    if not windows:
        return None
    active_us = longest_idle_us = 0
    durations = []
    for start, end in windows:
        durations.append(end - start)
        left = bisect_right(gpu_spans, start, key=itemgetter(1))
        right = bisect_left(gpu_spans, end, key=itemgetter(0))
        prev_end = start
        for gpu_start, gpu_end in gpu_spans[left:right]:
            gpu_start, gpu_end = max(start, gpu_start), min(end, gpu_end)
            longest_idle_us = max(longest_idle_us, gpu_start - prev_end)
            active_us += gpu_end - gpu_start
            prev_end = gpu_end
        longest_idle_us = max(longest_idle_us, end - prev_end)
    return {'intervals': len(windows), 'median_ms': median(durations) / 1000,
            'gpu_active_percent': 100 * active_us / sum(durations), 'longest_idle_ms': longest_idle_us / 1000}


def read_fit_trace(path: Path) -> FitTrace:
    """Read Chrome trace events and compare equal replay intervals during and outside redraw. """
    by_category = _read_trace_categories(path)
    reports = _fit_reports(by_category)
    calls = by_category.get('cuda_runtime', []) + by_category.get('cuda_driver', [])
    report_calls = _report_calls(reports, by_category.get('cpu_op', []), calls)
    copies = by_category.get('gpu_memcpy', [])
    copy_ids = {event['args']['correlation'] for event in copies if event['name'].startswith('Memcpy DtoH')
                and 'correlation' in event.get('args', {})}
    checkpoints_with_copy = sum(any(event.get('args', {}).get('correlation') in copy_ids for event in group)
                                for group in report_calls)
    waits_by_report = [[event for event in group if 'synchronize' in event['name'].lower()]
                       for group in report_calls]
    host_waits = Counter(event['name'] for group in waits_by_report for event in group)
    host_wait_ms = sum(event['dur'] for group in waits_by_report for event in group) / 1000

    # Only compare entire report intervals after graph setup and before the final report
    captures = [event for event in calls if 'GraphInstantiate' in event['name']]
    capture_end = max((event['ts'] + event['dur'] for event in captures), default=float('inf'))
    launches = sorted(event['ts'] for event in calls if event['name'] in ('cudaGraphLaunch', 'cuGraphLaunch'))
    report_starts = [event['ts'] for event in reports]
    windows = [(start, end, bisect_left(launches, end) - bisect_left(launches, start))
               for start, end in zip(report_starts, report_starts[1:]) if capture_end <= start < end]
    counts = Counter(count for _, _, count in windows if count)
    replays_per_interval = counts.most_common(1)[0][0] if counts else 0
    redraws = [(event['ts'], event['ts'] + event['dur']) for event in by_category.get('notebook', [])
               if event['name'] == 'live plot redraw']
    steady_redraws = [(start, end) for start, end in redraws if reports and capture_end <= start < end <= report_starts[-1]]
    during, outside = [], []
    for start, end, count in windows:
        if count != replays_per_interval or count == 0:
            continue
        if any(a <= start and end <= b for a, b in steady_redraws):
            during.append((start, end))
        elif not any(a < end and start < b for a, b in redraws):
            outside.append((start, end))

    kernels = by_category.get('kernel', [])
    gpu_spans = _merge_gpu_spans(kernels + copies + by_category.get('gpu_memset', []))
    return {'kernels': len(kernels), 'checkpoints': len(reports), 'checkpoints_with_copy': checkpoints_with_copy,
            'checkpoints_with_wait': sum(bool(group) for group in waits_by_report),
            'host_waits': host_waits, 'host_wait_ms': host_wait_ms, 'captures': len(captures),
            'redraw_ms': [(end - start) / 1000 for start, end in steady_redraws],
            'replays_per_interval': replays_per_interval, 'during_redraw': _replay_timing(during, gpu_spans),
            'outside_redraw': _replay_timing(outside, gpu_spans)}


def summarize_plotly_trace(path: Path) -> str:
    """Compare GPU idle gaps in steady report intervals with and without Plotly sends. """
    by_category = _read_trace_categories(path)
    report_starts = [event['ts'] for event in _fit_reports(by_category)]
    calls = by_category.get('cuda_runtime', []) + by_category.get('cuda_driver', [])
    capture_end = max((event['ts'] + event['dur'] for event in calls if 'GraphInstantiate' in event['name']),
                      default=float('-inf'))
    intervals = [(start, end) for start, end in zip(report_starts, report_starts[1:]) if capture_end <= start < end]
    if not intervals:
        return 'CUDA stall check inconclusive. No complete training report intervals after startup.'

    first_start, last_end = intervals[0][0], intervals[-1][1]
    kernels = by_category.get('kernel', [])
    if not any(event['ts'] < last_end and event['ts'] + event['dur'] > first_start for event in kernels):
        return 'CUDA stall check inconclusive. No CUDA kernels were captured in the measured intervals.'

    # Include short sends that overlap a report interval and exclude the final chart flush
    sends = [(event['ts'], event['ts'] + event['dur']) for event in by_category.get('notebook', [])
             if event['name'] == 'Plotly send' and first_start <= event['ts'] < last_end]
    with_sends, between_sends = [], []
    for start, end in intervals:
        group = with_sends if any(a < end and start < b for a, b in sends) else between_sends
        group.append((start, end))

    gpu_spans = _merge_gpu_spans(kernels + by_category.get('gpu_memcpy', []) + by_category.get('gpu_memset', []))
    lines = [f'CUDA stall check | Plotly sends in measured intervals = {len(sends)}',
             f'{"Report intervals":<28} {"Count":>5} {"Longest GPU idle gap":>21}']
    for label, group in (('Intervals with Plotly sends', with_sends), ('Intervals between sends', between_sends)):
        timing = _replay_timing(group, gpu_spans)
        gap = f"{timing['longest_idle_ms']:.3f} ms" if timing is not None else 'unavailable'
        lines.append(f'{label:<28} {len(group):>5} {gap:>21}')
    if not with_sends or not between_sends:
        lines.append('Plotly comparison inconclusive. Both groups need at least one interval.')
    return '\n'.join(lines)

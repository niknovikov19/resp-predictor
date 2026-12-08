"""Measure metric readback and GPU activity during notebook redraws. """

import json
from bisect import bisect_left, bisect_right
from collections import Counter
from operator import itemgetter
from pathlib import Path
from statistics import median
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
    events = json.loads(path.read_bytes())['traceEvents']
    by_category: dict[str, list[dict]] = {}
    for event in events:
        if event.get('ph') == 'X' and 'cat' in event:
            by_category.setdefault(event['cat'], []).append(event)

    # GPU copies of the report annotation do not represent additional checkpoints
    reports = sorted((event for event in by_category.get('user_annotation', [])
                      if event['name'] == 'fit report metrics'), key=itemgetter('ts'))[1:]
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

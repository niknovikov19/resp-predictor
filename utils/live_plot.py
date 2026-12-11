"""Live Plotly charts with batched notebook updates. """

import json
from collections import deque
from collections.abc import Callable, Sequence
from math import isfinite
from uuid import uuid4

from IPython.display import HTML, Javascript, display
from plotly.offline import get_plotlyjs


PLOTLY_JS = """
const Plotly = (() => {
    const module = { exports: {} };
    const exports = module.exports;
    const define = undefined;
""" + get_plotlyjs() + """
    return module.exports;
})();
"""

NOTEBOOK_OVERLAP_BATCHES = 16

RENDER_CHART_JS = r"""
function renderChart(el, { traces, layout, step_label: stepLabel }) {
    const graph = document.createElement('div');
    const status = document.createElement('div');
    Object.assign(status.style, {
        color: '#111827', backgroundColor: 'white', fontFamily: 'system-ui, sans-serif',
        fontSize: '14px', padding: '8px 12px',
    });
    status.textContent = 'Opening Plotly chart...';
    el.append(graph, status);

    const indices = traces.map((_, i) => i);
    let active = true;
    let trial = 0;
    let lastBatch = 0;
    let finishedTrial = 0;
    let liveRedraws = 0;
    let drawnPoints = 0;
    let hasGap = false;
    const ready = Plotly.newPlot(
        graph, traces.map(trace => ({ ...trace, x: [], y: [], customdata: [] })),
        layout, { responsive: true, displaylogo: false },
    ).then(() => {
        if (active) status.textContent = 'Ready';
    }).catch(error => {
        active = false;
        status.textContent = 'Plotly setup failed - ' + error.message;
        throw error;
    });
    let chartUpdates = ready;

    const emptyColumns = () => indices.map(() => []);
    const traceValues = message => ({
        x: indices.map(() => message.steps),
        y: message.values,
        customdata: message.customdata,
    });

    function hasAllPoints(count, lastStep) {
        return graph.data.every(trace => trace.x.length === count && (trace.x.at(-1) ?? null) === lastStep);
    }

    function showFinished(complete, restored = false, beforeFinish = null) {
        status.textContent = (complete ? 'Complete' : 'Missing checkpoints') +
            ' | Plotly trial ' + trial + ' | ' + graph.data[0].x.length + ' checkpoints' +
            ' | ' + liveRedraws + ' redraws before finish message' +
            (beforeFinish === null ? '' : ' | ' + beforeFinish + ' checkpoints drawn before finish') +
            (restored ? ' | Chart restored after fit' : '');
    }

    async function update(message) {
        if (!active) return;

        if (message.type === 'start') {
            if (message.trial <= trial) return;
            trial = message.trial;
            lastBatch = 0;
            liveRedraws = 0;
            drawnPoints = 0;
            hasGap = false;
            await Plotly.restyle(graph, {
                x: emptyColumns(), y: emptyColumns(), customdata: emptyColumns(),
            }, indices);
            if (active) status.textContent = 'Plotly trial ' + trial + ' running';
            return;
        }

        if (message.trial !== trial) return;
        if (message.type === 'points') {
            if (message.batch <= lastBatch) return;
            await Plotly.extendTraces(graph, traceValues(message), indices);
            lastBatch = message.batch;
            hasGap ||= Boolean(message.has_gap);
            drawnPoints += message.steps.length - Number(Boolean(message.has_gap));
            if (trial > finishedTrial) liveRedraws += 1;
            if (active) status.textContent = 'Plotly trial ' + trial + ' | ' + stepLabel + ' ' + message.steps.at(-1);
        } else if (message.type === 'finish') {
            // Fill any gaps left by skipped messages or a recreated chart
            if (message.steps && (hasGap || !hasAllPoints(message.checkpoints, message.last_step))) {
                await Plotly.restyle(graph, traceValues(message), indices);
            }
            showFinished(hasAllPoints(message.checkpoints, message.last_step), false, message.before_finish);
        }
    }

    function enqueue(action) {
        chartUpdates = chartUpdates.then(action).catch(error => {
            if (active) status.textContent = 'Plotly update failed - ' + error.message;
        });
    }

    return {
        ready,
        receive(message) {
            // Count redraws finished before the frontend received the finish marker
            if (message.type === 'finish') {
                finishedTrial = Math.max(finishedTrial, message.trial);
                if (message.steps) message = {...message, before_finish: trial === message.trial ? drawnPoints : 0};
            }
            enqueue(() => update(message));
        },
        restore(fit) {
            enqueue(async () => {
                if (!active || !fit.trial || fit.trial < trial) return;
                if (fit.trial === trial && hasAllPoints(fit.steps.length, fit.steps.at(-1) ?? null)) return;
                if (fit.trial !== trial) liveRedraws = 0;
                trial = fit.trial;
                lastBatch = fit.batch;
                finishedTrial = Math.max(finishedTrial, trial);
                await Plotly.restyle(graph, traceValues(fit), indices);
                if (active) showFinished(true, true);
            });
        },
        dispose() {
            active = false;
            Plotly.purge(graph);
        },
    };
}
"""


def _script_json(data) -> str:
    """Serialize data without letting strings close the enclosing script element. """
    return json.dumps(data, allow_nan=False).replace('<', r'\u003c')


Number = int | float


class ChartUpdates:
    """Publisher of trial start, point batch, and finish messages for one chart. """

    def __init__(self, trace_count, send: Callable[[dict], None]):
        self._trace_count = trace_count
        self._send = send
        self.trial = self.batch = 0

    def start_trial(self) -> None:
        """Clear points and start a new trial. """
        self.trial += 1
        self.batch = 0
        self._send({'type': 'start', 'trial': self.trial})

    def append(
            self, steps: Sequence[Number], values: Sequence[Sequence[Number | None]],
            *, customdata: Sequence[Sequence[Number | None]] | None = None
    ) -> None:
        """Append one column of y-values per trace at the shared x-values. """
        if not len(steps):
            return
        customdata = values if customdata is None else customdata
        for columns in (values, customdata):
            if len(columns) != self._trace_count or any(len(column) != len(steps) for column in columns):
                raise ValueError('Supply one column per trace with one value per step.')
        self.batch += 1
        self._send({'type': 'points', **self.point_data(steps, values, customdata)})

    def point_data(self, steps, values, customdata) -> dict:
        """Pack point columns with the current trial and batch numbers. """
        return {'trial': self.trial, 'batch': self.batch, 'steps': list(steps),
                'values': _finite_columns(values), 'customdata': _finite_columns(customdata)}

    def finish_trial(self, expected_points, last_step: Number | None) -> None:
        """Tell the frontend the expected point count and final x-value. """
        self._send({'type': 'finish', 'trial': self.trial,
                    'checkpoints': expected_points, 'last_step': last_step})


def _finite_columns(columns) -> list[list[Number | None]]:
    """Convert missing or nonfinite values to gaps in each trace. """
    return [[value if value is not None and isfinite(value) else None for value in column]
            for column in columns]


class NotebookOutputChart(ChartUpdates):
    """Live Plotly chart with one replaceable notebook output for point updates. """

    def __init__(self, traces: Sequence[dict], layout: dict, *, step_label='Step'):
        """Display an empty figure using the supplied Plotly traces and layout. """
        super().__init__(len(traces), self._display_message)
        self._batch_starts = deque(maxlen=NOTEBOOK_OVERLAP_BATCHES)
        self._reset_history()
        key = _script_json(f'livePlot_{uuid4().hex}')
        self._channel_js = f'window[{key}] ??= {{trial: 0, nextPoint: 0, batches: []}}'
        config = _script_json({'traces': list(traces), 'layout': layout, 'step_label': step_label})
        display(HTML(f"""
<div></div>
<script>
(() => {{
    const el = document.currentScript.parentElement.firstElementChild;
    const channel = {self._channel_js};
    channel.chart?.dispose();
    {PLOTLY_JS}
    {RENDER_CHART_JS}
    const chart = channel.chart = renderChart(el, {config});
    chart.ready.catch(() => {{}});
    if (channel.trial) chart.receive({{type: 'start', trial: channel.trial}});
    for (const batch of channel.batches) chart.receive(batch);
    if (channel.finish) chart.receive(channel.finish);
}})();
</script>
"""))
        self._slot = display(Javascript('void 0;'), display_id=True)

    def _reset_history(self) -> None:
        """Clear the checkpoint columns and recent batch positions. """
        self._batch_starts.clear()
        self._steps = []
        self._values = [[] for _ in range(self._trace_count)]
        self._customdata = [[] for _ in range(self._trace_count)]

    def _point_window(self, start) -> dict:
        """Return all checkpoint columns from the given position onward. """
        return {'offset': start, 'steps': self._steps[start:],
                'values': [column[start:] for column in self._values],
                'customdata': [column[start:] for column in self._customdata]}

    def _display_message(self, message: dict) -> None:
        """Replace the notebook slot with recent points or the completed history. """
        if message['type'] == 'start':
            self._reset_history()
        elif message['type'] == 'points':
            # Keep history for the final snapshot and repeat the most recent batches during the fit
            self._batch_starts.append(len(self._steps))
            self._steps.extend(message['steps'])
            for columns, name in ((self._values, 'values'), (self._customdata, 'customdata')):
                for column, added in zip(columns, message[name]):
                    column.extend(added)
            message.update(self._point_window(self._batch_starts[0]))
        else:
            message.update(self._point_window(0))

        self._slot.update(Javascript(f"""
(() => {{
    const channel = {self._channel_js};
    const message = {_script_json(message)};
    if (message.trial < channel.trial) return;

    // The start update can be replaced before the frontend executes it
    if (message.trial > channel.trial) {{
        channel.trial = message.trial;
        channel.nextPoint = 0;
        channel.batches = [];
        channel.finish = null;
        channel.chart?.receive({{type: 'start', trial: channel.trial}});
    }}
    if (channel.finish) return;

    if (message.type === 'finish') {{
        channel.finish = message;
        channel.batches = [];
        channel.chart?.receive(message);
    }} else if (message.type === 'points') {{
        // Point positions are independent of x-values and shared by all traces
        const end = message.offset + message.steps.length;
        if (end <= channel.nextPoint) return;
        const skip = Math.max(0, channel.nextPoint - message.offset);
        const hasGap = message.offset > channel.nextPoint;
        const takeNew = column => hasGap ? [null, ...column] : column.slice(skip);
        const batch = {{type: 'points', trial: message.trial, batch: message.batch, has_gap: hasGap,
            steps: takeNew(message.steps), values: message.values.map(takeNew),
            customdata: message.customdata.map(takeNew)}};
        channel.nextPoint = end;
        channel.batches.push(batch);
        channel.chart?.receive(batch);
    }}
}})();
"""))

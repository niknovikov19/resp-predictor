"""Send completed fit reports to a persistent Plotly notebook chart. """

import anywidget
from plotly.offline import get_plotlyjs
from traitlets import Bool, Dict

from io_fit.code.predictors.mlp import FitReport, NormReportMode

from .param_defs import MLPPredParams


# Load the Plotly bundle from the selected kernel's Python environment
PLOTLY_ESM = """
const Plotly = (() => {
    const module = { exports: {} };
    const exports = module.exports;
    const define = undefined;
""" + get_plotlyjs() + """
    return module.exports;
})();
"""

CHART_ESM = r"""
function render({ model, el }) {
    const { labels, step_label: stepLabel } = model.get('plot_config');
    const showNorms = labels.length > 2;
    const graph = document.createElement('div');
    const status = document.createElement('div');
    const height = showNorms ? 450 : 300;
    const textColor = '#111827';
    graph.style.height = height + 'px';
    Object.assign(status.style, {
        color: textColor, backgroundColor: 'white', fontFamily: 'system-ui, sans-serif',
        fontSize: '14px', padding: '8px 12px',
    });
    status.textContent = 'Opening Plotly chart...';
    el.append(graph, status);

    // Use a logarithmic transform that also displays zero norms
    const normScale = value => value === null ? null : Math.log10(1 + value / 1e-6);
    const normTicks = [0, 1e-4, 1e-2, 1, 100, 10000];
    const traces = labels.map((name, i) => ({
        name, type: 'scatter', mode: 'lines+markers', marker: { size: 4 },
        x: [], y: [], customdata: [], yaxis: i < 2 ? 'y' : 'y2',
        hovertemplate: stepLabel + ' %{x}<br>%{customdata:.4g}<extra>%{fullData.name}</extra>',
    }));
    const indices = traces.map((_, i) => i);
    const emptyColumns = () => indices.map(() => []);
    const traceValues = message => ({
        x: indices.map(() => message.steps),
        y: message.values.map((values, i) => i < 2 ? values : values.map(normScale)),
        customdata: message.values,
    });
    const layout = {
        height, font: { color: textColor, size: 14 },
        paper_bgcolor: 'white', plot_bgcolor: 'white',
        margin: { l: 90, r: 25, t: 15, b: 95 },
        xaxis: { title: { text: stepLabel }, anchor: showNorms ? 'y2' : 'y', rangemode: 'tozero' },
        yaxis: { title: { text: 'RMSE' }, domain: showNorms ? [0.57, 1] : [0, 1], rangemode: 'tozero' },
        legend: { orientation: 'h', y: showNorms ? -0.22 : -0.4 },
    };
    if (showNorms) {
        layout.yaxis2 = {
            title: { text: 'Squared norm' }, domain: [0, 0.47], rangemode: 'tozero',
            tickvals: normTicks.map(normScale), ticktext: normTicks.map(String),
        };
    }

    let active = true;
    let trial = 0;
    let lastBatch = 0;
    let finishedTrial = 0;
    let liveRedraws = 0;
    let chartUpdates = Promise.resolve();

    function hasAllPoints(checkpoints, lastStep) {
        return graph.data.every(trace => trace.x.length === checkpoints && trace.x.at(-1) === lastStep);
    }

    function showFinished(complete, restored = false) {
        status.textContent = (complete ? 'Complete' : 'Missing checkpoints') +
            ' | Plotly trial ' + trial + ' | ' + graph.data[0].x.length + ' checkpoints' +
            ' | ' + liveRedraws + ' redraws before finish message' +
            (restored ? ' | Chart restored after fit' : '');
    }

    async function restoreCompletedFit() {
        const fit = model.get('completed_fit');
        if (!active || !fit.trial || fit.trial < trial) return;
        if (fit.trial === trial && hasAllPoints(fit.steps.length, fit.steps.at(-1))) return;
        if (fit.trial !== trial) liveRedraws = 0;
        trial = fit.trial;
        lastBatch = fit.batch;
        finishedTrial = Math.max(finishedTrial, trial);
        await Plotly.restyle(graph, traceValues(fit), indices);
        if (active) showFinished(true, true);
    }

    async function update(message) {
        if (!active) return;

        if (message.type === 'start') {
            if (message.trial <= trial) return;
            trial = message.trial;
            lastBatch = 0;
            liveRedraws = 0;
            await Plotly.restyle(graph, {
                x: emptyColumns(), y: emptyColumns(), customdata: emptyColumns(),
            }, indices);
            if (active) status.textContent = 'Plotly trial ' + trial + ' running';
            return;
        }

        if (message.trial !== trial) return;
        if (message.type === 'points') {
            // Process a duplicate widget delivery only once
            if (message.batch <= lastBatch) return;
            lastBatch = message.batch;
            await Plotly.extendTraces(graph, traceValues(message), indices);
            if (trial > finishedTrial) liveRedraws += 1;
            if (active) status.textContent = 'Plotly trial ' + trial + ' | ' + stepLabel + ' ' + message.steps.at(-1);
        } else if (message.type === 'finish') {
            showFinished(hasAllPoints(message.checkpoints, message.last_step));
        }
    }

    function enqueue(action) {
        chartUpdates = chartUpdates.then(action).catch(error => {
            if (active) status.textContent = 'Plotly update failed - ' + error.message;
        });
    }

    function receive(message) {
        // Compare redraw completion with frontend receipt of the finish marker
        if (message.type === 'finish') finishedTrial = Math.max(finishedTrial, message.trial);
        enqueue(() => update(message));
    }

    function completedFitChanged() {
        enqueue(restoreCompletedFit);
    }

    Plotly.newPlot(graph, traces, layout, { responsive: true, displaylogo: false }).then(() => {
        if (active) {
            model.on('msg:custom', receive);
            model.on('change:completed_fit', completedFitChanged);
            model.set('frontend_ready', true);
            model.save_changes();
            status.textContent = 'Ready';
            completedFitChanged();
        }
    }).catch(error => {
        if (active) status.textContent = 'Plotly setup failed - ' + error.message;
    });

    return () => {
        active = false;
        model.off('msg:custom', receive);
        model.off('change:completed_fit', completedFitChanged);
        Plotly.purge(graph);
    };
}

export default { render };
"""


class PlotlyFitChart(anywidget.AnyWidget):
    """Publish only new checkpoints and append them in the notebook frontend. """

    _esm = PLOTLY_ESM + CHART_ESM
    plot_config = Dict().tag(sync=True)
    frontend_ready = Bool(False).tag(sync=True)
    completed_fit = Dict().tag(sync=True)
    _trial = 0

    def __init__(self, pred_params: MLPPredParams, norm_report: NormReportMode | None):
        """Set the metric columns and horizontal axis from the selected fit settings. """
        step_label = 'Epoch'
        self._step_field = 'epoch'
        if pred_params.get('max_updates') is not None:
            self._step_field = 'updates'
            step_label = 'Adam updates' if pred_params.get('step_reject_rel_tol') is None else 'Adam step attempts'

        fields = {'train_rmse': 'Training', 'test_rmse': 'Test'}
        if norm_report is not None:
            hessian_label = 'Hessian (est.)' if pred_params.get('hessian_method') == 'hutchinson' else 'Hessian'
            fields.update(jacobian_norm_sq='Jacobian', hessian_norm_sq=hessian_label, param_norm_sq='Parameters')
        self._fields = tuple(fields)
        super().__init__(plot_config={'labels': list(fields.values()), 'step_label': step_label})

    def _plot_columns(self, reports: list[FitReport]) -> dict:
        """Return steps and a column of values for each chart series. """
        return {'steps': [row[self._step_field] for row in reports],
                'values': [[row.get(name) for row in reports] for name in self._fields]}

    def start_trial(self) -> None:
        """Clear the chart before timing a new fit. """
        self._trial += 1
        self._batch = 0
        self._sent_reports = 0
        self.send({'type': 'start', 'trial': self._trial})

    def draw(self, reports: list[FitReport]) -> None:
        """Send only the checkpoints added since the previous update. """
        new_reports = reports[self._sent_reports:]
        if not new_reports:
            return
        self._batch += 1
        self.send({'type': 'points', 'trial': self._trial, 'batch': self._batch,
                   **self._plot_columns(new_reports)})
        self._sent_reports = len(reports)

    def finish_trial(self, reports: list[FitReport]) -> None:
        """Tell the frontend the expected checkpoint count and final epoch. """
        self.send({'type': 'finish', 'trial': self._trial,
                   'checkpoints': len(reports), 'last_step': reports[-1][self._step_field]})
        # Keep the completed fit available when VS Code recreates an offscreen chart
        self.completed_fit = {'trial': self._trial, 'batch': self._batch, **self._plot_columns(reports)}

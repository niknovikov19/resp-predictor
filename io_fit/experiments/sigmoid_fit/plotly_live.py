"""Live Plotly charts for sigmoid fit reports. """

from math import isfinite, log10

from io_fit.code.predictors.mlp import FitReport, NormReportMode
from utils.live_plot import ChartUpdates, NotebookOutputChart

from .param_defs import MLPPredParams


def _norm_scale(value):
    """Transform squared norms to a logarithmic scale that includes zero. """
    return log10(1 + value / 1e-6) if value is not None and isfinite(value) else None


class FitChart:
    """Adapter from cumulative fit reports to live RMSE and optional norm traces. """

    def __init__(self, pred_params: MLPPredParams, norm_report: NormReportMode | None, *,
                 transport='notebook_output'):
        """Open the fit chart with axes and series matching the report settings. """
        step_label = 'Epoch'
        self._step = 'epoch'
        if pred_params.get('max_updates') is not None:
            self._step = 'updates'
            step_label = 'Adam updates' if pred_params.get('step_reject_rel_tol') is None else 'Adam step attempts'

        fields = {'train_rmse': 'Training', 'test_rmse': 'Test'}
        show_norms = norm_report is not None
        if show_norms:
            hessian_label = 'Hessian (est.)' if pred_params.get('hessian_method') == 'hutchinson' else 'Hessian'
            fields.update(jacobian_norm_sq='Jacobian', hessian_norm_sq=hessian_label, param_norm_sq='Parameters')
        self._fields = tuple(fields)
        self._sent_reports = 0

        # Keep RMSE above the squared norms when both panels are shown
        text_color = '#111827'
        traces = [
            {'name': label, 'type': 'scatter', 'mode': 'lines+markers', 'marker': {'size': 4},
             'yaxis': 'y' if i < 2 else 'y2',
             'hovertemplate': step_label + ' %{x}<br>%{customdata:.4g}<extra>%{fullData.name}</extra>'}
            for i, label in enumerate(fields.values())
        ]
        layout = {
            'height': 450 if show_norms else 300, 'font': {'color': text_color, 'size': 14},
            'paper_bgcolor': 'white', 'plot_bgcolor': 'white',
            'margin': {'l': 90, 'r': 25, 't': 15, 'b': 95},
            'xaxis': {'title': {'text': step_label}, 'anchor': 'y2' if show_norms else 'y', 'rangemode': 'tozero'},
            'yaxis': {'title': {'text': 'RMSE'}, 'domain': [0.57, 1] if show_norms else [0, 1], 'rangemode': 'tozero'},
            'legend': {'orientation': 'h', 'y': -0.22 if show_norms else -0.4},
        }
        if show_norms:
            norm_ticks = [0, 1e-4, 1e-2, 1, 100, 10000]
            layout['yaxis2'] = {
                'title': {'text': 'Squared norm'}, 'domain': [0, 0.47], 'rangemode': 'tozero',
                'tickvals': [_norm_scale(value) for value in norm_ticks],
                'ticktext': [format(value, 'g') for value in norm_ticks],
            }

        self._widget = None
        if transport == 'notebook_output':
            self._chart = NotebookOutputChart(traces, layout, step_label=step_label)
        elif transport == 'widget':
            self._widget = _open_widget(traces, layout, step_label)
            self._chart = ChartUpdates(len(traces), self._widget.send)
        else:
            raise ValueError(f'Unknown Plotly transport: {transport}')

    @property
    def frontend_ready(self) -> bool:
        """Return the widget's readiness flag, or True for notebook output. """
        return self._widget is None or self._widget.frontend_ready

    @property
    def completed_fit(self) -> dict:
        """Return the data the widget uses to restore a completed fit. """
        return {} if self._widget is None else self._widget.completed_fit

    def close(self) -> None:
        """Close the optional widget before opening a replacement. """
        if self._widget is not None:
            self._widget.close()

    def _columns(self, reports: list[FitReport]) -> tuple[list, list, list]:
        """Return steps, plotted values, and raw hover values for each series. """
        raw = [[row.get(name) for row in reports] for name in self._fields]
        values = raw[:2] + [[_norm_scale(value) for value in column] for column in raw[2:]]
        return [row[self._step] for row in reports], values, raw

    def start_trial(self) -> None:
        """Clear the chart and begin a new fit. """
        self._sent_reports = 0
        self._chart.start_trial()

    def draw(self, reports: list[FitReport]) -> None:
        """Send only reports added since the previous update. """
        new_reports = reports[self._sent_reports:]
        if new_reports:
            steps, values, raw = self._columns(new_reports)
            self._chart.append(steps, values, customdata=raw)
            self._sent_reports = len(reports)

    def finish_trial(self, reports: list[FitReport]) -> None:
        """Send the final checkpoint count and save the widget's completed data. """
        self.draw(reports)
        self._chart.finish_trial(len(reports), reports[-1][self._step] if reports else None)
        if self._widget is not None:
            self._widget.completed_fit = self._chart.point_data(*self._columns(reports))


def _open_widget(traces, layout, step_label):
    """Display a widget with the supplied traces and layout and return its handle. """
    import anywidget
    from IPython.display import display
    from traitlets import Bool, Dict

    from utils.live_plot import PLOTLY_JS, RENDER_CHART_JS

    class FitWidget(anywidget.AnyWidget):
        """Widget view with synced chart settings, readiness, and completed fit data. """

        _esm = PLOTLY_JS + RENDER_CHART_JS + r"""
export default {
    render({ model, el }) {
        const chart = renderChart(el, model.get('plot_config'));
        const restore = () => chart.restore(model.get('completed_fit'));
        model.on('msg:custom', chart.receive);
        model.on('change:completed_fit', restore);
        chart.ready.then(() => {
            model.set('frontend_ready', true);
            model.save_changes();
        }).catch(() => {});
        restore();
        return () => {
            model.off('msg:custom', chart.receive);
            model.off('change:completed_fit', restore);
            chart.dispose();
        };
    },
};
"""
        plot_config = Dict().tag(sync=True)
        frontend_ready = Bool(False).tag(sync=True)
        completed_fit = Dict().tag(sync=True)

    widget = FitWidget(plot_config={'traces': traces, 'layout': layout, 'step_label': step_label})
    display(widget)
    return widget

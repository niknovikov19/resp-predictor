# Live Plotly charts in notebooks

Use [NotebookOutputChart](../utils/live_plot.py) to update one Plotly figure from a running notebook cell. The kernel needs Plotly and IPython. Plotly JavaScript comes from the kernel's installed package.

## Open and update a chart

Run this example from a notebook with the repository root on its Python import path. Keep the output visible to watch the lines grow.

```python
import asyncio

from utils.live_plot import NotebookOutputChart

traces = [
    {'name': 'Training', 'type': 'scatter', 'mode': 'lines+markers'},
    {'name': 'Test', 'type': 'scatter', 'mode': 'lines+markers'},
]
layout = {
    'xaxis': {'title': {'text': 'Epoch'}},
    'yaxis': {'title': {'text': 'RMSE'}},
}
chart = NotebookOutputChart(traces, layout, step_label='Epoch')
chart.start_trial()

for epoch in range(1, 6):
    chart.append([epoch], [[1 / epoch], [1.5 / epoch]])
    await asyncio.sleep(0.4)

chart.finish_trial(expected_points=5, last_step=5)
```

Each batch contains a list of x-values shared by all lines and one list of y-values per trace, in the order used at chart setup. A batch can contain several points. Use `None` for a gap or supply `customdata` with the same shape for extra hover values. Use ordinary Python numbers for x and y.

Plotly builds the legend from the trace names. To add panels, define their axes in the layout and assign each trace to its axes. The [fit demo](../io_fit/experiments/sigmoid_fit/fit_demo.ipynb) puts RMSE traces on `y` in the upper panel and squared norms on `y2` in the lower panel, with a common x-axis. The fit-specific code sets the panel layout and keeps the original norm values available for hover.

## How updates reach the screen

The kernel sends HTML with the Plotly bundle and chart setup, then opens one JavaScript output slot. Each update replaces that slot using its IPython display ID. With a Colab kernel in VS Code, the updates travel over the existing kernel connection to VS Code on your computer. VS Code runs Plotly and appends points to the chart. Reusing the slot keeps the cell's output count fixed during training.

An update carries the newest batch and up to 15 preceding batches. VS Code can replace an update before its JavaScript runs. A later update can recover checkpoints that are still within the overlap. The chart uses checkpoint positions to draw each point once. After a longer interruption, it draws the newest points with a break where data is missing. The final update includes all checkpoints and fills any remaining gaps. The chart status gives the final count and the count drawn before that update arrived.

The fit runs in a background worker on the kernel machine and hands completed CPU reports to the notebook cell. For a GPU fit, the training code handles GPU-to-CPU reads before publishing those reports. The notebook sends updates on its plot interval. A live send counts a batch sent during fitting. The chart counts redraws that completed before the frontend received its finish message. A redraw can add several checkpoints.

In the sigmoid demo, `run_live_fit()` takes a fit callable and a chart callback. The notebook supplies the fit settings and calls `FitChart.finish_trial()` when the fit returns. The live adapter queues reports and passes them to the callback in order. The plotting benchmark sets up PNG rendering and CUDA tracing separately.

## Fit demo and Colab

Run **Fit the predictor** to open a live Plotly chart in the cell output and start training. Set `LIVE_PLOT = False` in **Parameters** to turn off live updates.

On a CUDA kernel, set `TRACE_CUDA = True` to include a GPU idle-gap summary after the fit. It compares training report intervals that overlap a Plotly send with intervals between sends. The profiler measures the kernel-side sends. VS Code still renders the chart locally. Profiling changes the fit timing, so use `TRACE_CUDA = False` for ordinary timing runs.

The chart depends on the frontend executing JavaScript outputs in a shared page. To check a frontend, run **Check 1,000 live updates** in the [plotting benchmark notebook](../dev_scratch/colab_live_plot.ipynb). Watch for updates past 500 and a final count of 1,000. See the [Colab setup](colab.md) for upload instructions.

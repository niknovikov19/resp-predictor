"""Check the fit optimizations against eager training with the same seeds. """

import json
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
from unittest.mock import patch

import numpy as np
import torch
import xarray as xr

from io_fit.code.predictors import mlp
from io_fit.experiments.sigmoid_fit import benchmark_live, live_fit
from io_fit.experiments.sigmoid_fit.benchmark import MODEL_PARAMS, PRED_PARAMS, SAMPLE_PARAMS
from io_fit.experiments.sigmoid_fit.fit import prepare_samples, run_fit
from io_fit.experiments.sigmoid_fit.plot_trace import CudaFitTrace, read_fit_trace, summarize_plotly_trace
from io_fit.experiments.sigmoid_fit.plotly_live import FitChart
from utils.live_plot import NOTEBOOK_OVERLAP_BATCHES, NotebookOutputChart


BASELINE = {
    'PARAMETER_ONLY_BACKWARD': False, 'DEFER_METRIC_READS': False,
    'ASYNC_METRIC_READS': False,
    'PRECOMPUTE_SHUFFLES': False, 'FUSED_ADAM': False, 'CUDA_GRAPHS': False,
}
CPU_FLAGS = tuple(name for name in BASELINE if name != 'CUDA_GRAPHS')


class TestMLPFitOptimizations(TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        values = rng.normal(size=(23, 4))
        self.x = xr.DataArray(values, dims=('sample', 'feature'))
        self.y = xr.DataArray(np.sin(values[:, 0]) + values[:, 1], dims='sample')
        self.test_data = self.x.isel(sample=slice(0, 6)), self.y.isel(sample=slice(0, 6))
        self.settings = {
            'hidden_sizes': (6, 4), 'gain_fn': 'softplus', 'seed': 9,
            'grad_penalty_weight': 0.1, 'hessian_penalty_weight': 0.1,
            'hessian_method': 'hutchinson', 'batch_size': 8, 'report_every': 10,
        }

    def assert_fits_close(self, actual, expected):
        """Compare fitted predictions and numeric reports with a floating-point tolerance. """
        self.assertEqual(actual.n_updates, expected.n_updates)
        xr.testing.assert_allclose(actual.predict(self.x), expected.predict(self.x), rtol=1e-4, atol=1e-6)
        self.assertEqual(len(actual.history), len(expected.history))
        for row, reference in zip(actual.history, expected.history, strict=True):
            self.assertEqual(row.keys(), reference.keys())
            for name, value in row.items():
                if isinstance(value, float):
                    np.testing.assert_allclose(value, reference[name], rtol=1e-4, atol=1e-7, err_msg=name)
                else:
                    self.assertEqual(value, reference[name])

    def test_parameter_backward_restricts_gradients(self):
        def fit_one_batch(enabled):
            """Return the first batch and parameter gradients from the selected backward path. """
            predictor = mlp.MLPPredictor(**self.settings, max_updates=1)
            flags = {**BASELINE, 'PARAMETER_ONLY_BACKWARD': enabled}
            with patch.multiple(mlp, **flags), patch.object(predictor, '_batch_loss',
                                                            wraps=predictor._batch_loss) as loss:
                predictor.fit(self.x, self.y)
            batch_features = loss.call_args.args[1]
            return batch_features.grad, tuple(p.grad for p in predictor.net.parameters())

        input_grad, expected = fit_one_batch(False)
        restricted_input_grad, actual = fit_one_batch(True)
        self.assertIsNotNone(input_grad)
        self.assertIsNone(restricted_input_grad)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_cpu_flags_preserve_training(self):
        cases = [(name,) for name in CPU_FLAGS] + [CPU_FLAGS]
        for norm_report in ('epoch_mean', 'last_batch'):
            baseline = mlp.MLPPredictor(**self.settings, max_updates=4)
            with patch.multiple(mlp, **BASELINE), patch.object(baseline, '_batch_loss',
                                                                wraps=baseline._batch_loss) as loss:
                baseline.fit(self.x, self.y, test_data=self.test_data, record_history=True, norm_report=norm_report)
            expected_batches = [call.args[1].detach() for call in loss.call_args_list]
            self.assertEqual([len(batch) for batch in expected_batches], [8, 8, 7, 8])
            self.assertEqual([row['updates'] for row in baseline.history], [3, 4])
            for enabled in cases:
                with self.subTest(norm_report=norm_report, enabled=enabled):
                    predictor = mlp.MLPPredictor(**self.settings, max_updates=4)
                    flags = {name: name in enabled for name in BASELINE}
                    reports = []
                    with patch.multiple(mlp, **flags), patch.object(predictor, '_batch_loss',
                                                                    wraps=predictor._batch_loss) as loss:
                        predictor.fit(self.x, self.y, test_data=self.test_data, record_history=True,
                                      norm_report=norm_report, on_report=reports.append)
                    actual_batches = [call.args[1].detach() for call in loss.call_args_list]
                    torch.testing.assert_close(actual_batches, expected_batches, rtol=0, atol=0)
                    self.assertEqual(reports, predictor.history)
                    self.assert_fits_close(predictor, baseline)

    def test_deferred_metrics_without_test_data_or_norms(self):
        predictor = mlp.MLPPredictor(**self.settings, epochs=1)
        with patch.multiple(mlp, **{**BASELINE, 'DEFER_METRIC_READS': True}):
            predictor.fit(self.x, self.y, record_history=True)
        report, = predictor.history
        self.assertEqual(set(report), {'epoch', 'updates', 'train_rmse', 'test_rmse'})
        self.assertIsInstance(report['train_rmse'], float)
        self.assertIsNone(report['test_rmse'])

    def test_graph_flag_requires_cuda(self):
        predictor = mlp.MLPPredictor(**self.settings, epochs=1)
        with patch.multiple(mlp, **{**BASELINE, 'CUDA_GRAPHS': True}):
            with self.assertRaisesRegex(ValueError, 'CUDA Graphs require CUDA'):
                predictor.fit(self.x, self.y)

    @skipUnless(torch.cuda.is_available(), 'Requires CUDA')
    def test_cuda_graph_replay_matches_eager_for_both_batch_sizes(self):
        for fused in (False, True):
            with self.subTest(fused=fused):
                flags = {**BASELINE, 'FUSED_ADAM': fused}
                baseline = mlp.MLPPredictor(**self.settings, epochs=6, device='cuda')
                with patch.multiple(mlp, **flags):
                    baseline.fit(self.x, self.y, test_data=self.test_data,
                                 record_history=True, norm_report='epoch_mean')
                predictor = mlp.MLPPredictor(**self.settings, epochs=6, device='cuda')
                replay = torch.cuda.CUDAGraph.replay
                with patch.multiple(mlp, **{**flags, 'CUDA_GRAPHS': True}), warnings.catch_warnings():
                    warnings.filterwarnings('error', message="The AccumulateGrad node's stream does not match",
                                            category=UserWarning)
                    with patch.object(torch.cuda.CUDAGraph, 'replay', autospec=True, side_effect=replay) as calls:
                        predictor.fit(self.x, self.y, test_data=self.test_data,
                                      record_history=True, norm_report='epoch_mean')
                self.assertEqual(calls.call_count, 6)
                self.assertEqual(len({id(call.args[0]) for call in calls.call_args_list}), 2)
                self.assert_fits_close(predictor, baseline)

    @skipUnless(torch.cuda.is_available(), 'Requires CUDA')
    def test_async_cuda_reports_match_blocking_reads(self):
        for graphs in (False, True):
            for norm_mode, test_data in ((None, None), ('last_batch', None), ('epoch_mean', self.test_data)):
                with self.subTest(graphs=graphs, norm_mode=norm_mode):
                    settings = {**self.settings, 'report_every': 2, 'max_updates': 16, 'device': 'cuda'}
                    flags = {**BASELINE, 'DEFER_METRIC_READS': True, 'CUDA_GRAPHS': graphs,
                             'PRECOMPUTE_SHUFFLES': True, 'FUSED_ADAM': True, 'PARAMETER_ONLY_BACKWARD': True}
                    blocking = mlp.MLPPredictor(**settings)
                    actual = mlp.MLPPredictor(**settings)
                    reports = []
                    with warnings.catch_warnings():
                        warnings.filterwarnings('error', message="The AccumulateGrad node's stream does not match",
                                                category=UserWarning)
                        with patch.multiple(mlp, **flags):
                            blocking.fit(self.x, self.y, test_data=test_data, record_history=True,
                                         norm_report=norm_mode)
                        with patch.multiple(mlp, **{**flags, 'ASYNC_METRIC_READS': True}):
                            actual.fit(self.x, self.y, test_data=test_data, record_history=True,
                                       norm_report=norm_mode, on_report=reports.append)
                    self.assertEqual(reports, actual.history)
                    self.assertEqual([row['updates'] for row in reports], [3, 6, 12, 16])
                    self.assert_fits_close(actual, blocking)


def _plotly_messages(slot):
    """Read the message payloads from a mocked notebook output slot. """
    return [json.loads(line.strip().removeprefix('const message = ').removesuffix(';'))
            for call in slot.update.call_args_list for line in call.args[0].data.splitlines()
            if line.strip().startswith('const message = ')]


class TestNotebookOutputChart(TestCase):
    def test_long_trial_uses_one_slot_and_sends_full_history(self):
        with patch('utils.live_plot.display') as display:
            chart = NotebookOutputChart([{'name': 'Trace'}], {})
            chart.start_trial()
            for i in range(1000):
                chart.append([i // 2], [[i]], customdata=[[i * 2]])
            chart.finish_trial(1000, 499)
            chart.start_trial()
            chart.append([0, 0], [[float('inf'), 7]])
            chart.finish_trial(2, 0)

        self.assertEqual(display.call_count, 2)
        self.assertEqual(display.call_args.kwargs, {'display_id': True})
        messages = _plotly_messages(display.return_value)
        self.assertEqual(len(messages), 1005)
        self.assertEqual(messages[0], {'type': 'start', 'trial': 1})
        for i, msg in enumerate(messages[1:1001]):
            offset = max(0, i + 1 - NOTEBOOK_OVERLAP_BATCHES)
            self.assertEqual(msg['offset'], offset)
            self.assertEqual(msg['steps'], [j // 2 for j in range(offset, i + 1)])
            self.assertEqual(msg['values'], [list(range(offset, i + 1))])
        final = messages[1001]
        self.assertEqual(final['checkpoints'], 1000)
        self.assertEqual(final['values'], [list(range(1000))])
        self.assertEqual(final['customdata'], [[i * 2 for i in range(1000)]])
        self.assertEqual(messages[1002], {'type': 'start', 'trial': 2})
        self.assertEqual(messages[1003]['offset'], 0)
        self.assertEqual(messages[1004]['steps'], [0, 0])
        self.assertEqual(messages[1004]['values'], [[None, 7]])


class TestLiveFit(IsolatedAsyncioTestCase):
    async def test_plot_toggle_preserves_fit_and_draws_png_and_plotly(self):
        sample_params = {**SAMPLE_PARAMS, 'n_train': 12, 'n_test': 6}
        pred_params = {**PRED_PARAMS, 'hidden_sizes': (6,), 'epochs': 2, 'batch_size': 8}
        samples = prepare_samples(MODEL_PARAMS, sample_params)
        settings = {'samples': samples, 'norm_report': 'epoch_mean', 'async_metric_reads': True}
        with patch.object(benchmark_live, 'DisplayHandle') as display:
            baseline, timing = await benchmark_live.run_benchmark_fit(
                MODEL_PARAMS, sample_params, pred_params, live_plot=False, **settings)
            display.assert_not_called()
            self.assertEqual(timing['live_redraws'], 0)
            png, _ = await benchmark_live.run_benchmark_fit(
                MODEL_PARAMS, sample_params, pred_params, live_plot=True, **settings)
        frame, = display.return_value.display.call_args.args
        self.assertTrue(frame.data.startswith(b'\x89PNG\r\n\x1a\n'))

        def fit(on_report):
            """Run the same configured MLP fit through the notebook adapter. """
            with patch.object(mlp, 'ASYNC_METRIC_READS', True):
                return run_fit(MODEL_PARAMS, sample_params, pred_params, samples=samples,
                               norm_report='epoch_mean', on_report=on_report)

        with patch('utils.live_plot.display') as display:
            chart = FitChart(pred_params, 'epoch_mean')
            chart.start_trial()
            plotly, _ = await live_fit.run_live_fit(fit, plot_reports=chart.draw)
            chart.finish_trial(plotly['history'])
        outputs = [call.args[0].data for call in display.call_args_list]
        self.assertIn('renderChart', outputs[0])
        self.assertEqual(len(outputs), 2)
        messages = _plotly_messages(display.return_value)
        self.assertEqual(messages[0]['type'], 'start')
        self.assertTrue(any(message['type'] == 'points' for message in messages))
        self.assertEqual(messages[-1]['type'], 'finish')
        self.assertEqual(messages[-1]['checkpoints'], len(plotly['history']))
        self.assertEqual(messages[-1]['steps'], [row['epoch'] for row in plotly['history']])
        self.assertEqual(len(messages[-1]['values']), 5)
        self.assertEqual(messages[-1]['customdata'][2], [row['jacobian_norm_sq'] for row in plotly['history']])

        for actual in (png, plotly):
            self.assertEqual(actual['updates'], baseline['updates'])
            self.assertEqual(actual['history'], baseline['history'])
            for split, prediction in actual['predictions'].items():
                xr.testing.assert_identical(prediction, baseline['predictions'][split])
                xr.testing.assert_identical(actual['scores'][split], baseline['scores'][split])

    async def test_fit_can_make_progress_during_a_redraw(self):
        first, second, final = 'first', 'second', 'final'
        start_redraw, progress, worker_finished = Event(), Event(), Event()
        notebook_thread = get_ident()
        frames = []

        def fit(on_report):
            """Send the second report while the first frame is rendering. """
            self.assertNotEqual(get_ident(), notebook_thread)
            on_report(first)
            self.assertTrue(start_redraw.wait(5))
            on_report(second)
            progress.set()
            self.assertTrue(worker_finished.wait(5))
            on_report(final)
            return 17

        def draw(reports):
            """Wait for fit progress during rendering and then allow the fit to return. """
            self.assertEqual(get_ident(), notebook_thread)
            frames.append(list(reports))
            if len(frames) == 1:
                start_redraw.set()
                self.assertTrue(progress.wait(5))
            else:
                worker_finished.set()

        result, timing = await live_fit.run_live_fit(fit, plot_reports=draw, plot_interval=0.01)
        self.assertEqual(result, 17)
        self.assertEqual(frames[:2], [[first], [first, second]])
        self.assertEqual(frames[-1], [first, second, final])
        self.assertGreaterEqual(timing['live_redraws'], 1)

    async def test_fit_runs_without_a_report_sink_when_plotting_is_off(self):
        def fit(on_report):
            """Check the adapter hands no sink to a fit without a chart. """
            self.assertIsNone(on_report)
            return 17

        result, timing = await live_fit.run_live_fit(fit)
        self.assertEqual(result, 17)
        self.assertEqual(timing['live_redraws'], 0)


class TestPlotTrace(TestCase):
    def test_plotly_summary_classifies_short_sends_and_merged_gpu_activity(self):
        def event(name, category, start, duration):
            """Build a complete trace event using microsecond timestamps. """
            return {'ph': 'X', 'name': name, 'cat': category, 'ts': start, 'dur': duration}

        events = [event('fit report metrics', 'user_annotation', start, 5)
                  for start in (100, 1000, 2000, 3000, 4000, 5000)]
        events += [event('cudaGraphInstantiate', 'cuda_runtime', 1300, 5),
                   event('Plotly send', 'notebook', 1500, 10),
                   event('Plotly send', 'notebook', 3500, 10),
                   event('Plotly send', 'notebook', 5100, 10),
                   event('kernel', 'kernel', 2250, 500),
                   event('kernel', 'kernel', 3200, 200),
                   event('Memcpy DtoH', 'gpu_memcpy', 3300, 300),
                   event('kernel', 'kernel', 3700, 200),
                   event('kernel', 'kernel', 4250, 500)]
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'trace.json'
            path.write_text(json.dumps({'traceEvents': events}), encoding='utf-8')
            with_graph = summarize_plotly_trace(path).splitlines()
            self.assertIn('Plotly sends in measured intervals = 1', with_graph[0])
            self.assertEqual(with_graph[2].split()[-3:], ['1', '0.200', 'ms'])
            self.assertEqual(with_graph[3].split()[-3:], ['2', '0.250', 'ms'])

            # Without graph capture, the earlier send becomes eligible
            eager = [item for item in events if item['cat'] != 'cuda_runtime']
            path.write_text(json.dumps({'traceEvents': eager}), encoding='utf-8')
            self.assertIn('Plotly sends in measured intervals = 2', summarize_plotly_trace(path))

            without_sends = [item for item in eager if item['cat'] != 'notebook']
            path.write_text(json.dumps({'traceEvents': without_sends}), encoding='utf-8')
            self.assertIn('Plotly comparison inconclusive', summarize_plotly_trace(path))

            without_kernels = [item for item in events if item['cat'] != 'kernel']
            path.write_text(json.dumps({'traceEvents': without_kernels}), encoding='utf-8')
            self.assertIn('No CUDA kernels were captured', summarize_plotly_trace(path))

    def test_cuda_trace_leaves_cpu_callbacks_unchanged(self):
        trace = CudaFitTrace('cpu')
        self.assertIs(trace.wrap_fit(run_fit), run_fit)
        self.assertIs(trace.wrap_plotly_send(print), print)
        self.assertIn('CUDA stall check skipped', trace.summarize())

    def test_report_waits_and_steady_redraw_use_the_correct_trace_lanes(self):
        events = []

        def add_event(name, cat, ts, *, dur=5, tid=3, args=None):
            """Add one complete event to the synthetic Chrome trace. """
            events.append({'ph': 'X', 'cat': cat, 'name': name, 'pid': 1, 'tid': tid, 'ts': ts,
                           'dur': dur, 'args': args or {}})

        add_event('cudaGraphInstantiateWithFlags', 'cuda_runtime', 500)
        add_event('live plot redraw', 'notebook', 1500, dur=2000, tid=-1)
        add_event('live plot redraw', 'notebook', 8000, dur=500, tid=-1)
        for report, start in enumerate((100, 1000, 2000, 3000, 4000, 5000, 6000), 1):
            external = {'External id': report}
            add_event('fit report metrics', 'user_annotation', start, dur=40)
            add_event('fit report metrics', 'gpu_user_annotation', start + 1, tid=8)
            add_event('aten::copy_', 'cpu_op', start + 2, dur=20, args=external)
            add_event('cudaMemcpyAsync', 'cuda_runtime', start + 4, tid=4,
                      args={**external, 'correlation': report})
            add_event('Memcpy DtoH', 'gpu_memcpy', start + 5, tid=8, args={'correlation': report})
            add_event('cudaStreamSynchronize', 'cuda_runtime', start + 10, tid=4, args=external)
            add_event('cudaDeviceSynchronize', 'cuda_runtime', start + 11, tid=5)
            add_event('cudaGraphLaunch', 'cuda_runtime', start + 200)
            add_event('kernel', 'kernel', start + 201, dur=200, tid=8)

        with TemporaryDirectory() as folder:
            path = Path(folder) / 'trace.json'
            path.write_text(json.dumps({'traceEvents': events}), encoding='utf-8')
            blocking = read_fit_trace(path)

            self.assertEqual(blocking['checkpoints'], 6)
            self.assertEqual(blocking['checkpoints_with_copy'], 6)
            self.assertEqual(blocking['host_waits'], {'cudaStreamSynchronize': 6})
            self.assertAlmostEqual(blocking['host_wait_ms'], 0.03)
            self.assertEqual(blocking['redraw_ms'], [2])
            self.assertEqual(blocking['during_redraw']['intervals'], 1)
            self.assertEqual(blocking['outside_redraw']['intervals'], 2)
            self.assertEqual(blocking['replays_per_interval'], 1)
            self.assertAlmostEqual(blocking['during_redraw']['gpu_active_percent'], 20.5)

            events = [event for event in events if event['name'] != 'cudaStreamSynchronize']
            path.write_text(json.dumps({'traceEvents': events}), encoding='utf-8')
            asynchronous = read_fit_trace(path)
            self.assertEqual(asynchronous['checkpoints_with_copy'], 6)
            self.assertEqual(asynchronous['checkpoints_with_wait'], 0)

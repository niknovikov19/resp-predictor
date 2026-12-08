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
from io_fit.experiments.sigmoid_fit import live_fit
from io_fit.experiments.sigmoid_fit.benchmark import MODEL_PARAMS, PRED_PARAMS, SAMPLE_PARAMS
from io_fit.experiments.sigmoid_fit.fit import prepare_samples
from io_fit.experiments.sigmoid_fit.plot_trace import read_fit_trace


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


class TestLiveFit(IsolatedAsyncioTestCase):
    async def test_plot_toggle_preserves_fit_and_draws_valid_png(self):
        sample_params = {**SAMPLE_PARAMS, 'n_train': 12, 'n_test': 6}
        pred_params = {**PRED_PARAMS, 'hidden_sizes': (6,), 'epochs': 2, 'batch_size': 8}
        samples = prepare_samples(MODEL_PARAMS, sample_params)
        settings = {'samples': samples, 'norm_report': 'epoch_mean', 'async_metric_reads': True}
        with patch('io_fit.experiments.sigmoid_fit.live_fit.DisplayHandle') as display:
            baseline, timing = await live_fit.run_live_fit(MODEL_PARAMS, sample_params, pred_params,
                                                           live_plot=False, **settings)
            display.assert_not_called()
            self.assertEqual(timing['live_redraws'], 0)
            actual, _ = await live_fit.run_live_fit(MODEL_PARAMS, sample_params, pred_params,
                                                    live_plot=True, **settings)
        frame, = display.return_value.display.call_args.args
        self.assertTrue(frame.data.startswith(b'\x89PNG\r\n\x1a\n'))
        self.assertEqual(actual['updates'], baseline['updates'])
        self.assertEqual(actual['history'], baseline['history'])
        for split, prediction in actual['predictions'].items():
            xr.testing.assert_identical(prediction, baseline['predictions'][split])

    async def test_fit_can_make_progress_during_a_redraw(self):
        first = {'epoch': 1, 'updates': 1, 'train_rmse': 2, 'test_rmse': None}
        final = {'epoch': 2, 'updates': 2, 'train_rmse': 1, 'test_rmse': None}
        start_redraw, progress, worker_finished = Event(), Event(), Event()
        notebook_thread = get_ident()
        frames = []

        def fit(*args, on_report, **kwargs):
            """Send the second report while the first frame is rendering. """
            self.assertNotEqual(get_ident(), notebook_thread)
            on_report(first)
            self.assertTrue(start_redraw.wait(5))
            on_report(final)
            progress.set()
            self.assertTrue(worker_finished.wait(5))
            return {'history': [first, final]}

        def draw(reports):
            """Wait for fit progress during rendering and then allow the fit to return. """
            self.assertEqual(get_ident(), notebook_thread)
            frames.append(list(reports))
            if len(frames) == 1:
                start_redraw.set()
                self.assertTrue(progress.wait(5))
            else:
                worker_finished.set()

        with patch.object(live_fit, 'run_fit', side_effect=fit), patch.object(live_fit, '_make_report_plot',
                                                                            return_value=draw):
            _, timing = await live_fit.run_live_fit(MODEL_PARAMS, SAMPLE_PARAMS, PRED_PARAMS, samples={},
                                                     norm_report=None, live_plot=True, async_metric_reads=False,
                                                     plot_interval=0.01)
        self.assertEqual(frames, [[first], [first, final]])
        self.assertGreaterEqual(timing['live_redraws'], 1)


class TestPlotTrace(TestCase):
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

"""Check the fit optimizations against eager training with the same seeds. """

import warnings
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
import torch
import xarray as xr

from io_fit.code.predictors import mlp


BASELINE = {
    'PARAMETER_ONLY_BACKWARD': False, 'DEFER_METRIC_READS': False,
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

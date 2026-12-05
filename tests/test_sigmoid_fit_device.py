"""Check device selection and checkpoint portability for sigmoid fits. """

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

import numpy as np
import torch
import xarray as xr

from io_fit.code.predictors.mlp import MLPPredictor
from io_fit.experiments.sigmoid_fit.fit import pack_xw_features, run_fit
from io_fit.experiments.sigmoid_fit.run import PARAMS
from io_fit.experiments.sigmoid_fit.sweep import run_sweep


class TestSigmoidFitDevice(TestCase):
    def setUp(self):
        self.model = PARAMS['model']
        self.sampling = {**PARAMS['sampling'], 'n_train': 12, 'n_test': 6}
        self.predictor = {
            'hidden_sizes': (5,), 'gain_fn': 'softplus', 'epochs': 2, 'batch_size': 4,
            'grad_penalty_weight': 0.1, 'hessian_penalty_weight': 0.1,
            'step_reject_rel_tol': 0.05, 'hessian_method': 'hutchinson',
        }

    def test_default_matches_explicit_cpu(self):
        default = run_fit(self.model, self.sampling, self.predictor)
        explicit = run_fit(self.model, self.sampling, {**self.predictor, 'device': 'cpu'})
        self.assertEqual(default['history'], explicit['history'])
        for split in ('train', 'test'):
            xr.testing.assert_identical(default['predictions'][split], explicit['predictions'][split])

    def test_unavailable_cuda_raises(self):
        with patch('torch.cuda.is_available', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'CUDA is unavailable'):
                run_fit(self.model, self.sampling, {**self.predictor, 'device': 'cuda'})

    @skipUnless(torch.cuda.is_available(), 'Requires CUDA')
    def test_cuda_sweep_and_cpu_checkpoint(self):
        def check_fit(exp_number, fit_params, fit_result):
            """Compare CUDA predictions with CPU inference from the saved weights. """
            predictor = fit_result['predictor']
            self.assertEqual(next(predictor.net.parameters()).device, torch.device('cuda:0'))
            self.assertIn('skipped_steps', fit_result['history'][-1])
            test_features = pack_xw_features(fit_result['samples']['test'])
            with TemporaryDirectory() as folder:
                path = Path(folder) / 'mlp.pt'
                predictor.save(path)
                state = torch.load(path, weights_only=True)['state_dict']
                self.assertTrue(all(value.device.type == 'cpu' for value in state.values()))
                cpu_predictions = MLPPredictor.load(path).predict(test_features)
            xr.testing.assert_allclose(cpu_predictions, fit_result['predictions']['test'],
                                       rtol=1e-5, atol=1e-6)

        params = {'model': self.model, 'sampling': self.sampling,
                  'predictor': {**self.predictor, 'device': 'cuda:0'}}
        results = run_sweep(params, {'hessian_method': ('exact', 'hutchinson')}, on_fit=check_fit)
        self.assertTrue(np.isfinite(results.final_test_rmse).all().item())

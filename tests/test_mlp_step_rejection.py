"""Check the acceptance rule and Adam rollback in minibatch training. """

from copy import deepcopy
from itertools import combinations
from unittest import TestCase
from unittest.mock import patch

import torch
import xarray as xr
from torch import nn

from io_fit.code.predictors.mlp import MLPPredictor


def _scalar_adam(lr, *, weight=0, weight_decay=0, amsgrad=False):
    """Build a scalar linear model with a reproducible Adam proposal. """
    net = nn.Linear(1, 1, bias=False)
    nn.init.constant_(net.weight, weight)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, betas=(0.0, 0.0),
                                 weight_decay=weight_decay, amsgrad=amsgrad)
    return net, optimizer


class TestMLPStepRejection(TestCase):
    def setUp(self):
        self.features = torch.ones(1, 1)
        self.target = torch.ones(1)

    def _step(self, predictor, net, optimizer, tol=0.05):
        """Apply the guard to a known scalar regression objective. """
        loss = predictor._batch_loss(net, self.features, self.target, None)
        return predictor._try_adam_step(net, optimizer, loss, self.features, self.target, None, tol)

    def test_proposal_sizes_and_tolerance(self):
        predictor = MLPPredictor()
        for lr, expected, weight in ((1, 'accepted', 1), (2.02, 'accepted', 2.02),
                                     (2.03, 'backtracked', 1.015), (3, 'backtracked', 1.5),
                                     (6, 'backtracked', 1.5), (10, 'skipped', 0)):
            with self.subTest(lr=lr):
                net, optimizer = _scalar_adam(lr)
                self.assertEqual(self._step(predictor, net, optimizer), expected)
                self.assertAlmostEqual(net.weight.item(), weight, places=6)
                self.assertEqual(optimizer.param_groups[0]['lr'], lr)
                if expected != 'skipped':
                    self.assertEqual(optimizer.state[net.weight]['step'].item(), 1)
                    self.assertEqual(optimizer.state[net.weight]['exp_avg'].item(), -2)
        net, optimizer = _scalar_adam(2)
        self.assertEqual(self._step(predictor, net, optimizer, tol=0), 'accepted')

    def test_weight_decay_is_part_of_the_objective(self):
        self.features.zero_()
        self.target.zero_()
        predictor = MLPPredictor(weight_decay=1)
        net, optimizer = _scalar_adam(3, weight=1, weight_decay=1)
        self.assertEqual(self._step(predictor, net, optimizer), 'backtracked')
        self.assertAlmostEqual(net.weight.item(), -0.5)

    def test_restore_selected_fields_with_or_without_existing_state(self):
        fields = ('step', 'exp_avg', 'exp_avg_sq', 'max_exp_avg_sq')
        for has_state in (False, True):
            for size in range(len(fields) + 1):
                for keep in combinations(fields, size):
                    with self.subTest(has_state=has_state, keep=keep):
                        predictor = MLPPredictor(step_reject_keep_adam_state=keep)
                        net, optimizer = _scalar_adam(10, amsgrad=True)
                        if has_state:
                            net.weight.grad = torch.ones_like(net.weight)
                            optimizer.step()
                            nn.init.zeros_(net.weight)
                            optimizer.zero_grad()
                        old_state = deepcopy(optimizer.state.get(net.weight, {}))
                        self.assertEqual(self._step(predictor, net, optimizer), 'skipped')
                        self.assertEqual(net.weight.item(), 0)

                        proposed = {'step': 2 if has_state else 1, 'exp_avg': -2,
                                    'exp_avg_sq': 4, 'max_exp_avg_sq': 4}
                        state = optimizer.state.get(net.weight, {})
                        if not has_state and not keep:
                            self.assertEqual(state, {})
                        else:
                            self.assertEqual(state.keys(), proposed.keys())
                            for name, value in state.items():
                                expected = proposed[name] if name in keep else old_state.get(name, 0)
                                self.assertEqual(value.item(), float(expected))

                        # A subsequent accepted update must work with the restored state
                        optimizer.zero_grad()
                        optimizer.param_groups[0]['lr'] = 1
                        self.assertEqual(self._step(predictor, net, optimizer), 'accepted')

        predictor = MLPPredictor(step_reject_keep_adam_state=['max_exp_avg_sq'])
        net, optimizer = _scalar_adam(10)
        self.assertEqual(self._step(predictor, net, optimizer), 'skipped')
        self.assertFalse(optimizer.state)

    def test_nonfinite_loss_and_optimizer_state(self):
        predictor = MLPPredictor(step_reject_keep_adam_state=('step',))
        net, optimizer = _scalar_adam(1)
        self.target.fill_(float('nan'))
        with self.assertRaisesRegex(FloatingPointError, 'before the Adam step'):
            self._step(predictor, net, optimizer)
        self.assertFalse(optimizer.state)

        # A finite gradient can overflow Adam's squared-gradient buffer
        self.target.fill_(1)
        self.features.fill_(1e30)
        self.assertEqual(self._step(predictor, net, optimizer), 'skipped')
        self.assertFalse(optimizer.state)
        self.assertEqual(net.weight.item(), 0)

        # A nonfinite trial score with finite Adam state still allows a smaller trial
        self.features.fill_(1)
        net, optimizer = _scalar_adam(2)
        with patch.object(predictor, '_adam_objective', side_effect=[1, float('nan'), 0]):
            self.assertEqual(self._step(predictor, net, optimizer), 'backtracked')
        self.assertAlmostEqual(net.weight.item(), 1)

    def test_derivative_trials_reuse_probes_and_count_attempts(self):
        x = xr.DataArray([[0., 1.], [0., 2.], [1., 2.], [-1., 0.], [0., -1.]],
                         dims=('sample', 'feature'))
        y = xr.DataArray([0.2, 0.4, 0.8, 0.1, 0.9], dims='sample')
        for method in ('exact', 'hutchinson'):
            baseline_probes = []
            for tol in (None, 0.05):
                with self.subTest(method=method, tol=tol):
                    predictor = MLPPredictor(width=3, gain_fn='softplus', max_updates=4, batch_size=2,
                                             learning_rate=10, grad_penalty_weight=0.1,
                                             hessian_penalty_weight=0.1, hessian_method=method,
                                             step_reject_rel_tol=tol)
                    probes = []
                    loss = predictor._batch_loss

                    def track_probe(net, features, target, signs, *, create_graph=True, **kwargs):
                        if create_graph:
                            probes.append(signs)
                        else:
                            self.assertIs(signs, probes[-1])
                        return loss(net, features, target, signs, create_graph=create_graph, **kwargs)

                    with patch.object(predictor, '_batch_loss', side_effect=track_probe):
                        predictor.fit(x, y, record_history=True, norm_report='epoch_mean')
                    self.assertEqual(predictor.n_updates, 4)
                    self.assertEqual([row['updates'] for row in predictor.history], [3, 4])
                    if tol is None:
                        baseline_probes = probes
                        self.assertNotIn('skipped_steps', predictor.history[-1])
                    else:
                        report = predictor.history[-1]
                        self.assertGreater(report['skipped_steps'] + report['backtracked_steps'], 0)
                        for actual, expected in zip(probes, baseline_probes):
                            if method == 'hutchinson':
                                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

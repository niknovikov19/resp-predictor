"""A reusable PyTorch MLP for labeled feature arrays and scalar targets. """

from collections.abc import Callable
from math import isfinite
from typing import Literal, Optional, TypedDict, cast

import torch
import xarray as xr
from torch import nn

from ..base import IOPredictor


GainFn = Literal['relu', 'softplus', 'tanh', 'gelu']
HessianMethod = Literal['exact', 'hutchinson']
NormReportMode = Literal['last_batch', 'epoch_mean']
DEFAULT_GAIN_FN: GainFn = 'relu'
_GAIN_MODULES = {'relu': nn.ReLU, 'softplus': nn.Softplus, 'tanh': nn.Tanh, 'gelu': nn.GELU}


class TrainingNorms(TypedDict, total=False):
    jacobian_norm_sq: float
    hessian_norm_sq: float
    param_norm_sq: float


class FitReport(TrainingNorms):
    epoch: int
    updates: int
    train_rmse: float
    test_rmse: Optional[float]


def _hutchinson_hessian_sq(
        gradient: torch.Tensor,  # (sample, feature)
        features: torch.Tensor,  # (sample, feature), standardized
        rng: torch.Generator
    ) -> torch.Tensor:
    """Estimate the mean squared Frobenius norm of the per-sample Hessians. """
    # For scalar predictions, the output sign cancels when the product is squared
    signs = torch.empty_like(features).bernoulli_(0.5, generator=rng).mul_(2).sub_(1)
    product, = torch.autograd.grad(gradient, features, grad_outputs=signs,
                                   create_graph=True, allow_unused=True)
    if product is None:
        return features.new_zeros(())
    return product.square().sum(dim=-1).mean()


def _derivative_penalty(
        prediction: torch.Tensor,  # (sample,)
        features: torch.Tensor,  # (sample, feature), standardized
        grad_weight: float, hessian_weight: float,
        *, hutchinson_rng: Optional[torch.Generator] = None,
        norms: Optional[TrainingNorms] = None
    ) -> torch.Tensor:
    """Return weighted squared input derivatives and optionally record the unweighted norms. """
    # The network predicts each sample independently, so summing preserves its input derivatives
    gradient, = torch.autograd.grad(prediction.sum(), features, create_graph=True)
    penalty = features.new_zeros(())
    if grad_weight:
        jacobian_sq = gradient.square().sum(dim=-1).mean()
        penalty = grad_weight * jacobian_sq
        if norms is not None:
            norms['jacobian_norm_sq'] = jacobian_sq.detach().item()

    if hessian_weight and gradient.requires_grad:
        if hutchinson_rng is not None:
            hessian_sq = _hutchinson_hessian_sq(gradient, features, hutchinson_rng)
        else:
            # Accumulate Hessian rows without stacking them, treating unused derivatives as zero
            hessian_sq = features.new_zeros(())
            for component in gradient.unbind(dim=-1):
                row, = torch.autograd.grad(component.sum(), features, create_graph=True, allow_unused=True)
                if row is not None:
                    hessian_sq = hessian_sq + row.square().sum(dim=-1).mean()
        penalty = penalty + hessian_weight * hessian_sq
        if norms is not None:
            norms['hessian_norm_sq'] = hessian_sq.detach().item()
    return penalty


class MLPPredictor(IOPredictor):
    """Fit a point predictor to a feature array with sample and feature dimensions. """

    def __init__(self, width: int = 64, epochs: int = 100, seed: int = 0, verbose: bool = False,
                 *, hidden_sizes=None, gain_fn: GainFn = DEFAULT_GAIN_FN,
                 learning_rate: float = 0.003, weight_decay: float = 0,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, amsgrad: bool = False,
                 grad_penalty_weight: float = 0, hessian_penalty_weight: float = 0,
                 hessian_method: HessianMethod = 'exact',
                 batch_size: int = 128, report_every: int = 10, max_updates: Optional[int] = None):
        """Set the network architecture, optimizer settings, and report interval. """
        self.hidden_sizes = (width, width) if hidden_sizes is None else tuple(hidden_sizes)
        if min(epochs, batch_size, report_every, learning_rate, *self.hidden_sizes) <= 0:
            raise ValueError('Use positive layer sizes and training settings.')
        if max_updates is not None and (type(max_updates) is not int or max_updates < 1):
            raise ValueError('Use a positive integer update limit.')
        for name, weight in (('weight_decay', weight_decay), ('grad_penalty_weight', grad_penalty_weight),
                             ('hessian_penalty_weight', hessian_penalty_weight)):
            if not isfinite(weight) or weight < 0:
                raise ValueError(f'Use a finite, nonnegative {name}.')
        if gain_fn not in _GAIN_MODULES:
            raise ValueError(f"Use one of these gain functions: {', '.join(_GAIN_MODULES)}.")
        if hessian_method not in ('exact', 'hutchinson'):
            raise ValueError("Set hessian_method to 'exact' or 'hutchinson'.")
        self.gain_fn = gain_fn
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.amsgrad = amsgrad
        self.grad_penalty_weight = grad_penalty_weight
        self.hessian_penalty_weight = hessian_penalty_weight
        self.hessian_method = hessian_method
        self.batch_size = batch_size
        self.report_every = report_every
        self.epochs = epochs
        self.max_updates = max_updates
        self.seed = seed
        self.verbose = verbose
        self.net = None

    def _make_net(self, n_features):
        """Build the network with a local CPU seed. """
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            sizes = (n_features, *self.hidden_sizes)
            gain_module = _GAIN_MODULES[self.gain_fn]
            layers = []
            for in_size, out_size in zip(sizes[:-1], sizes[1:]):
                layers.extend((nn.Linear(in_size, out_size), gain_module()))
            return nn.Sequential(*layers, nn.Linear(sizes[-1], 1))

    def fit(self,
            x: xr.DataArray,
            y: xr.DataArray,
            s: Optional[xr.Dataset] = None,
            *,
            test_data=None,
            record_history: bool = False,
            norm_report: Optional[NormReportMode] = None,
            on_report: Optional[Callable[[FitReport], None]] = None
            ) -> None:
        """Fit the network using aligned samples and training-set normalization. """
        x, y = xr.align(x.transpose('sample', 'feature'), y.transpose('sample'), join='exact')
        n_samples = y.sizes['sample']
        if n_samples == 0:
            raise ValueError('Use at least one training sample.')
        if norm_report not in (None, 'last_batch', 'epoch_mean'):
            raise ValueError("Set norm_report to None, 'last_batch', or 'epoch_mean'.")

        # Standardize the inputs and target using the training samples
        x_mean = x.values.mean(axis=0)
        x_scale = x.values.std(axis=0)
        x_scale[x_scale == 0] = 1
        y_mean = float(y.mean())
        y_scale = float(y.std()) or 1
        features = torch.as_tensor((x.values - x_mean) / x_scale, dtype=torch.float32)
        target = torch.as_tensor((y.values - y_mean) / y_scale, dtype=torch.float32)

        # Use the training normalization for held-out evaluation
        report_metrics = self.verbose or record_history or on_report is not None
        report_norms = norm_report is not None and (record_history or on_report is not None)
        if report_metrics and test_data is not None:
            test_x, test_y = test_data
            test_x, test_y = xr.align(test_x.transpose('sample', 'feature'),
                                     test_y.transpose('sample'), join='exact')
            if not test_x.get_index('feature').equals(x.get_index('feature')):
                raise ValueError('Use the same feature labels and order for training and test samples.')
            test_features = torch.as_tensor((test_x.values - x_mean) / x_scale, dtype=torch.float32)
            test_target = torch.as_tensor((test_y.values - y_mean) / y_scale, dtype=torch.float32)

        # Set up minibatch training with optional input-derivative penalties
        net = self._make_net(x.sizes['feature'])
        rng = torch.Generator().manual_seed(self.seed)
        hutchinson_rng = None
        if self.hessian_penalty_weight > 0 and self.hessian_method == 'hutchinson':
            hutchinson_rng = torch.Generator().manual_seed(self.seed)
        optimizer = torch.optim.Adam(
            net.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay,
            betas=(self.beta1, self.beta2), eps=self.eps, amsgrad=self.amsgrad,
        )
        loss_fn = nn.MSELoss()
        penalize_derivatives = self.grad_penalty_weight > 0 or self.hessian_penalty_weight > 0
        history = []
        updates = 0

        # Allow enough epochs to reach the update budget, including a partial final epoch
        epochs = self.epochs
        budget = f'{epochs} epochs'
        batches = (n_samples + self.batch_size - 1) // self.batch_size
        if self.max_updates is not None:
            epochs = (self.max_updates + batches - 1) // batches
            budget = f'{self.max_updates} updates'
        if self.verbose:
            print(f'Training MLP on {n_samples} samples for {budget}.', flush=True)

        # Report after selected epochs and at the final update
        for epoch in range(1, epochs + 1):
            report = report_metrics and (epoch == 1 or epoch % self.report_every == 0 or epoch == epochs)
            norm_totals: dict[str, float] = {}
            measured_samples = 0
            order = torch.randperm(n_samples, generator=rng)
            for batch_number, batch in enumerate(order.split(self.batch_size), 1):
                budget_reached = updates + 1 == self.max_updates
                measure_batch = report and report_norms and (
                    norm_report == 'epoch_mean' or batch_number == batches or budget_reached
                )
                norms: Optional[TrainingNorms] = {} if measure_batch else None
                optimizer.zero_grad()
                batch_features = features[batch]
                if penalize_derivatives:
                    batch_features.requires_grad_()
                prediction = net(batch_features).squeeze(-1)
                loss = loss_fn(prediction, target[batch])
                if penalize_derivatives:
                    loss = loss + _derivative_penalty(prediction, batch_features,
                                                      self.grad_penalty_weight, self.hessian_penalty_weight,
                                                      hutchinson_rng=hutchinson_rng, norms=norms)

                # Measure the parameters before the update, alongside the derivative norms
                if norms is not None:
                    with torch.no_grad():
                        norms['param_norm_sq'] = sum(p.square().sum() for p in net.parameters()).item()
                    measured_samples += len(batch)
                    for name, value in norms.items():
                        norm_totals[name] = norm_totals.get(name, 0) + value * len(batch)

                loss.backward()
                optimizer.step()
                updates += 1
                if budget_reached:
                    break
            if report:
                # Score both sets with the same checkpoint parameters
                net.eval()
                with torch.inference_mode():
                    train_rmse = loss_fn(net(features).squeeze(-1), target).sqrt().item() * y_scale
                    test_rmse = None
                    if test_data is not None:
                        test_rmse = loss_fn(net(test_features).squeeze(-1), test_target).sqrt().item() * y_scale
                net.train()
                metrics: FitReport = {'epoch': epoch, 'updates': updates,
                                      'train_rmse': train_rmse, 'test_rmse': test_rmse}
                if measured_samples:
                    metrics.update(cast(TrainingNorms, {
                        name: total / measured_samples for name, total in norm_totals.items()
                    }))
                if record_history:
                    history.append(metrics)
                if on_report is not None:
                    on_report(metrics.copy())
                if self.verbose:
                    message = f'Epoch {epoch:3d}/{epochs}'
                    if self.max_updates is not None:
                        message += f'  Updates {updates}/{self.max_updates}'
                    message += f'  Training RMSE: {train_rmse:.4f}'
                    if test_rmse is not None:
                        message += f'  Test RMSE: {test_rmse:.4f}'
                    print(message, flush=True)

        # Keep the fitted network and the data needed to apply it
        self.net = net.eval()
        self.history = history
        self.n_updates = updates
        self.feature_index = x.get_index('feature')
        self.x_mean, self.x_scale = x_mean, x_scale
        self.y_mean, self.y_scale = y_mean, y_scale

    def save(self, path) -> None:
        """Save the fitted weights, feature order, and normalization for inference. """
        if self.net is None:
            raise RuntimeError('Fit the predictor before saving.')
        torch.save({
            'hidden_sizes': self.hidden_sizes,
            'gain_fn': self.gain_fn,
            'state_dict': self.net.state_dict(),
            'features': self.feature_index.tolist(),
            'x_mean': torch.as_tensor(self.x_mean),
            'x_scale': torch.as_tensor(self.x_scale),
            'y_mean': self.y_mean,
            'y_scale': self.y_scale,
        }, path)

    @classmethod
    def load(cls, path):
        """Restore a saved predictor for inference on CPU. """
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        predictor = cls(hidden_sizes=checkpoint['hidden_sizes'],
                        gain_fn=checkpoint.get('gain_fn', DEFAULT_GAIN_FN))
        features = checkpoint['features']
        predictor.feature_index = xr.IndexVariable('feature', features).to_index()
        predictor.x_mean = checkpoint['x_mean'].numpy()
        predictor.x_scale = checkpoint['x_scale'].numpy()
        predictor.y_mean = checkpoint['y_mean']
        predictor.y_scale = checkpoint['y_scale']
        predictor.net = predictor._make_net(len(features))
        predictor.net.load_state_dict(checkpoint['state_dict'])
        predictor.net.eval()
        return predictor

    def predict(self,
                x: xr.DataArray,
                s: Optional[xr.Dataset] = None
                ) -> xr.DataArray:
        """Predict a scalar for each sample using the fitted feature order. """
        if self.net is None:
            raise RuntimeError('Fit the predictor before predicting.')
        x = x.transpose('sample', 'feature')
        if not x.get_index('feature').equals(self.feature_index):
            raise ValueError('Use the same feature labels and order as during fitting.')

        # Map back from standardized targets to the original output scale
        features = torch.as_tensor((x.values - self.x_mean) / self.x_scale, dtype=torch.float32)
        with torch.inference_mode():
            prediction = self.net(features).squeeze(-1).numpy()
        values = prediction * self.y_scale + self.y_mean
        return xr.DataArray(values, dims='sample', coords={'sample': x.sample}, name='y_pred')

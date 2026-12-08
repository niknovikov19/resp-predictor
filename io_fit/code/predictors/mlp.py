"""A reusable PyTorch MLP for labeled feature arrays and scalar targets. """

from collections import deque
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from math import isfinite
from typing import Literal, Optional, TypedDict, cast, get_args

import torch
import xarray as xr
from torch import nn
from torch.nn.functional import mse_loss
from typing_extensions import NotRequired

from ..base import IOPredictor


GainFn = Literal['relu', 'softplus', 'tanh', 'gelu']
HessianMethod = Literal['exact', 'hutchinson']
NormReportMode = Literal['last_batch', 'epoch_mean']
AdamStateField = Literal['step', 'exp_avg', 'exp_avg_sq', 'max_exp_avg_sq']
DEFAULT_GAIN_FN: GainFn = 'relu'
_GAIN_MODULES = {'relu': nn.ReLU, 'softplus': nn.Softplus, 'tanh': nn.Tanh, 'gelu': nn.GELU}

PARAMETER_ONLY_BACKWARD = True
DEFER_METRIC_READS = False
ASYNC_METRIC_READS = False
PRECOMPUTE_SHUFFLES = False
FUSED_ADAM = False
CUDA_GRAPHS = False

_ReportScalar = float | torch.Tensor


class TrainingNorms(TypedDict, total=False):
    jacobian_norm_sq: float
    hessian_norm_sq: float
    param_norm_sq: float


class FitReport(TrainingNorms):
    epoch: int
    updates: int
    train_rmse: float
    test_rmse: Optional[float]
    backtracked_steps: NotRequired[int]
    skipped_steps: NotRequired[int]


def _report_scalar(value: torch.Tensor, defer_reads: bool) -> _ReportScalar:
    """Keep a detached scalar on-device or read it immediately. """
    return value.detach() if defer_reads else value.item()


def _hutchinson_hessian_sq(
        gradient: torch.Tensor,  # (sample, feature)
        features: torch.Tensor,  # (sample, feature), standardized
        signs: torch.Tensor,  # (sample, feature), Rademacher probe
        *, create_graph: bool
    ) -> torch.Tensor:
    """Estimate the mean squared Frobenius norm of the per-sample Hessians. """
    product, = torch.autograd.grad(gradient, features, grad_outputs=signs,
                                   create_graph=create_graph, allow_unused=True)
    if product is None:
        return features.new_zeros(())
    return product.square().sum(dim=-1).mean()


def _derivative_penalty(
        prediction: torch.Tensor,  # (sample,)
        features: torch.Tensor,  # (sample, feature), standardized
        grad_weight: float, hessian_weight: float,
        *, hutchinson_signs: Optional[torch.Tensor] = None,
        norms: Optional[dict[str, _ReportScalar]] = None, create_graph: bool = True,
        defer_reads: bool = False
    ) -> torch.Tensor:
    """Return weighted squared input derivatives and optionally record the unweighted norms. """
    # The network predicts each sample independently, so summing preserves its input derivatives
    gradient, = torch.autograd.grad(prediction.sum(), features,
                                    create_graph=create_graph or hessian_weight > 0)
    penalty = features.new_zeros(())
    if grad_weight:
        jacobian_sq = gradient.square().sum(dim=-1).mean()
        penalty = grad_weight * jacobian_sq
        if norms is not None:
            norms['jacobian_norm_sq'] = _report_scalar(jacobian_sq, defer_reads)

    if hessian_weight and gradient.requires_grad:
        if hutchinson_signs is not None:
            hessian_sq = _hutchinson_hessian_sq(gradient, features, hutchinson_signs,
                                               create_graph=create_graph)
        else:
            # Accumulate Hessian rows without stacking them, treating unused derivatives as zero
            hessian_sq = features.new_zeros(())
            for component in gradient.unbind(dim=-1):
                row, = torch.autograd.grad(component.sum(), features, create_graph=create_graph,
                                           retain_graph=True, allow_unused=True)
                if row is not None:
                    hessian_sq = hessian_sq + row.square().sum(dim=-1).mean()
        penalty = penalty + hessian_weight * hessian_sq
        if norms is not None:
            norms['hessian_norm_sq'] = _report_scalar(hessian_sq, defer_reads)
    return penalty


class MLPPredictor(IOPredictor):
    """Fit a point predictor to a feature array with sample and feature dimensions. """

    def __init__(self, width: int = 64, epochs: int = 100, seed: int = 0, verbose: bool = False,
                 *, hidden_sizes=None, gain_fn: GainFn = DEFAULT_GAIN_FN,
                 learning_rate: float = 0.003, weight_decay: float = 0,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8, amsgrad: bool = False,
                 grad_penalty_weight: float = 0, hessian_penalty_weight: float = 0,
                 hessian_method: HessianMethod = 'exact',
                 step_reject_rel_tol: Optional[float] = None,
                 step_reject_keep_adam_state: Sequence[AdamStateField] = (),
                 batch_size: int = 128, report_every: int = 10, max_updates: Optional[int] = None,
                 device: str = 'cpu'):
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
        if step_reject_rel_tol is not None and (not isfinite(step_reject_rel_tol) or step_reject_rel_tol < 0):
            raise ValueError('Use a finite, nonnegative step_reject_rel_tol or None.')
        keep_adam_state = frozenset(step_reject_keep_adam_state)
        if not keep_adam_state.issubset(get_args(AdamStateField)):
            raise ValueError('Use step, exp_avg, exp_avg_sq, or max_exp_avg_sq as Adam state fields.')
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
        self.step_reject_rel_tol = step_reject_rel_tol
        self.step_reject_keep_adam_state = keep_adam_state
        self.batch_size = batch_size
        self.report_every = report_every
        self.epochs = epochs
        self.max_updates = max_updates
        self.seed = seed
        self.verbose = verbose
        self.device = torch.device(device)
        if self.device.type not in ('cpu', 'cuda'):
            raise ValueError("Set device to 'cpu', 'cuda', or 'cuda:N'.")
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

    def _batch_loss(
            self, net: nn.Module,
            features: torch.Tensor,  # (sample, feature), standardized
            target: torch.Tensor,  # (sample,), standardized
            hutchinson_signs: Optional[torch.Tensor],
            *, norms: Optional[dict[str, _ReportScalar]] = None, create_graph: bool = True,
            defer_reads: bool = False
        ) -> torch.Tensor:
        """Compute standardized minibatch MSE plus the enabled derivative penalties. """
        prediction = net(features).squeeze(-1)
        loss = mse_loss(prediction, target)
        if self.grad_penalty_weight > 0 or self.hessian_penalty_weight > 0:
            loss = loss + _derivative_penalty(prediction, features,
                                              self.grad_penalty_weight, self.hessian_penalty_weight,
                                              hutchinson_signs=hutchinson_signs, norms=norms,
                                              create_graph=create_graph, defer_reads=defer_reads)
        return loss

    def _adam_objective(self, loss: torch.Tensor, parameters: Sequence[nn.Parameter]) -> float:
        """Add the L2 term whose gradient Adam applies through weight decay. """
        value = loss.item()
        if self.weight_decay:
            value += 0.5 * self.weight_decay * sum(p.square().sum() for p in parameters).item()
        return value

    @torch.no_grad()
    def _try_adam_step(
            self, net: nn.Module, optimizer: torch.optim.Adam, loss: torch.Tensor,
            features: torch.Tensor, target: torch.Tensor,
            hutchinson_signs: Optional[torch.Tensor], rel_tol: float
        ) -> Literal['accepted', 'backtracked', 'skipped']:
        """Try the Adam step at full, half, and quarter size, then roll back if needed. """
        parameters = tuple(net.parameters())
        before = self._adam_objective(loss, parameters)
        if not isfinite(before):
            raise FloatingPointError('The minibatch objective is nonfinite before the Adam step.')
        limit = before * (1 + rel_tol)

        def acceptable() -> bool:
            """Score the trial with the same derivatives and Hutchinson probe as the baseline. """
            if not all(p.isfinite().all() for p in parameters):
                return False
            with torch.set_grad_enabled(features.requires_grad):
                trial_loss = self._batch_loss(net, features, target, hutchinson_signs, create_graph=False)
            objective = self._adam_objective(trial_loss, parameters)
            return isfinite(objective) and objective <= limit

        # Adam updates its moments once regardless of the parameter change we accept
        loss.backward(inputs=parameters if PARAMETER_ONLY_BACKWARD else None)
        original = [p.clone() for p in parameters]
        original_state = {p: {field: value.clone() for field, value in optimizer.state[p].items()}
                          for p in parameters if p in optimizer.state}
        optimizer.step()
        finite_state = all(value.isfinite().all()
                           for state in optimizer.state.values() for value in state.values())
        if finite_state:
            if acceptable():
                return 'accepted'
            proposed = [p.clone() for p in parameters]
            for fraction in (0.5, 0.25):
                for p, start, end in zip(parameters, original, proposed):
                    torch.lerp(start, end, fraction, out=p)
                if acceptable():
                    return 'backtracked'

        # Keep selected finite state fields, using Adam's zero defaults on the first step
        keep = self.step_reject_keep_adam_state if finite_state else ()
        for p, start in zip(parameters, original):
            p.copy_(start)
            state = optimizer.state.get(p, {})
            old_state = original_state.get(p)
            if old_state is None and not any(field in keep for field in state):
                optimizer.state.pop(p, None)
                continue
            for field, value in state.items():
                if field not in keep:
                    if old_state is None:
                        value.zero_()
                    else:
                        value.copy_(old_state[field])
        return 'skipped'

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
        step_reject_rel_tol = self.step_reject_rel_tol
        if CUDA_GRAPHS and (self.device.type != 'cuda' or step_reject_rel_tol is not None):
            raise ValueError('CUDA Graphs require CUDA and step rejection disabled.')

        # Keep seeded initialization on CPU, then use the network's concrete device
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError(f'CUDA is unavailable for device {self.device}. Use a CUDA-enabled PyTorch runtime.')
        net = self._make_net(x.sizes['feature']).to(self.device)
        device = next(net.parameters()).device

        # Standardize the inputs and target using the training samples
        x_mean = x.values.mean(axis=0)
        x_scale = x.values.std(axis=0)
        x_scale[x_scale == 0] = 1
        y_mean = float(y.mean())
        y_scale = float(y.std()) or 1
        features = torch.as_tensor((x.values - x_mean) / x_scale, dtype=torch.float32, device=device)
        target = torch.as_tensor((y.values - y_mean) / y_scale, dtype=torch.float32, device=device)

        # Use the training normalization for held-out evaluation
        report_metrics = self.verbose or record_history or on_report is not None
        report_norms = norm_report is not None and (record_history or on_report is not None)
        async_reads = report_metrics and device.type == 'cuda' and ASYNC_METRIC_READS
        defer_reads = DEFER_METRIC_READS or async_reads
        if report_metrics and test_data is not None:
            test_x, test_y = test_data
            test_x, test_y = xr.align(test_x.transpose('sample', 'feature'),
                                     test_y.transpose('sample'), join='exact')
            if not test_x.get_index('feature').equals(x.get_index('feature')):
                raise ValueError('Use the same feature labels and order for training and test samples.')
            test_features = torch.as_tensor((test_x.values - x_mean) / x_scale,
                                            dtype=torch.float32, device=device)
            test_target = torch.as_tensor((test_y.values - y_mean) / y_scale, dtype=torch.float32, device=device)

        # Set up minibatch training with optional input-derivative penalties
        rng = torch.Generator().manual_seed(self.seed)
        hutchinson_rng = None
        if self.hessian_penalty_weight > 0 and self.hessian_method == 'hutchinson':
            hutchinson_rng = torch.Generator(device=device).manual_seed(self.seed)
        params = tuple(net.parameters())
        backward_inputs = params if PARAMETER_ONLY_BACKWARD else None
        optimizer = torch.optim.Adam(
            params, lr=self.learning_rate, weight_decay=self.weight_decay,
            betas=(self.beta1, self.beta2), eps=self.eps, amsgrad=self.amsgrad,
            fused=True if FUSED_ADAM else None, capturable=CUDA_GRAPHS,
        )
        penalize_derivatives = self.grad_penalty_weight > 0 or self.hessian_penalty_weight > 0
        history = []
        updates = 0
        backtracked_steps = skipped_steps = 0

        # Allow enough epochs to reach the update budget, including a partial final epoch
        epochs = self.epochs
        budget = f'{epochs} epochs'
        batches = (n_samples + self.batch_size - 1) // self.batch_size
        if self.max_updates is not None:
            epochs = (self.max_updates + batches - 1) // batches
            unit = 'updates' if step_reject_rel_tol is None else 'step attempts'
            budget = f'{self.max_updates} {unit}'
        if self.verbose:
            print(f'Training MLP on {device} with {n_samples} samples for {budget}.', flush=True)

        # Reserve one pinned row per possible checkpoint and keep each row until its copy completes
        report_buffer = None
        pending_reports: deque[tuple[torch.cuda.Event, torch.Tensor, tuple[str, ...], FitReport]] = deque()
        report_index = 0
        if async_reads:
            report_buffer = torch.empty((epochs // self.report_every + 2, len(TrainingNorms.__annotations__) + 2),
                                        dtype=torch.float64, device='cpu', pin_memory=True)

        def publish_report(metrics: FitReport, values: dict[str, float]) -> None:
            """Publish completed CPU metrics to history, the callback, and the progress log. """
            train_rmse = values.pop('train_rmse') * y_scale
            test_rmse = values.pop('test_rmse', None)
            if test_rmse is not None:
                test_rmse *= y_scale
            metrics.update(train_rmse=train_rmse, test_rmse=test_rmse)
            metrics.update(cast(TrainingNorms, values))
            if record_history:
                history.append(metrics)
            if on_report is not None:
                on_report(metrics.copy())
            if self.verbose:
                message = f"Epoch {metrics['epoch']:3d}/{epochs}"
                if self.max_updates is not None:
                    message += f"  {unit.capitalize()} {metrics['updates']}/{self.max_updates}"
                message += f'  Training RMSE: {train_rmse:.4f}'
                if test_rmse is not None:
                    message += f'  Test RMSE: {test_rmse:.4f}'
                print(message, flush=True)

        def publish_ready_reports() -> None:
            """Read pinned rows in order once their copies have completed. """
            while pending_reports and pending_reports[0][0].query():
                _, row, names, metrics = pending_reports.popleft()
                publish_report(metrics, dict(zip(names, row.tolist())))

        # Preserve the seeded CPU shuffle sequence with one transfer when requested
        orders = None
        if PRECOMPUTE_SHUFFLES:
            orders = torch.stack([
                torch.randperm(n_samples, generator=rng, device='cpu') for _ in range(epochs)
            ]).to(device)

        def batch_data(batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            """Gather the minibatch features and targets. """
            return features[batch].requires_grad_(penalize_derivatives), target[batch]

        def update(loss: torch.Tensor) -> None:
            """Apply an unconditional Adam update. """
            loss.backward(inputs=backward_inputs)
            optimizer.step()

        # Keep autograd on the capture stream for warmup and eager updates
        training_stream = torch.cuda.Stream(device=device) if CUDA_GRAPHS else None
        if training_stream is not None:
            caller_stream = torch.cuda.current_stream(device)
            training_stream.wait_stream(caller_stream)
        graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor, Optional[torch.Tensor]]] = {}

        def replay_update(batch: torch.Tensor) -> None:
            """Capture once per batch size and replay an update with new indices and probe. """
            size = len(batch)
            cached = graphs.get(size)
            if cached is None:
                graph = torch.cuda.CUDAGraph()
                indices = torch.empty_like(batch)
                signs = None if hutchinson_rng is None else features.new_empty((size, features.shape[1]))
            else:
                graph, indices, signs = cached
            indices.copy_(batch)
            if signs is not None:
                signs.bernoulli_(0.5, generator=hutchinson_rng).mul_(2).sub_(1)
            if cached is None:
                # Capture records the update and replay executes it on this minibatch
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.device(device), torch.cuda.graph(graph, stream=training_stream):
                    batch_features, batch_target = batch_data(indices)
                    update(self._batch_loss(net, batch_features, batch_target, signs))
                graphs[size] = graph, indices, signs
            graph.replay()

        # Report after selected epochs and at the final update
        for epoch in range(1, epochs + 1):
            report = report_metrics and (epoch == 1 or epoch % self.report_every == 0 or epoch == epochs)
            norm_totals: dict[str, float] = {}
            norm_rows: list[tuple[int, dict[str, torch.Tensor]]] = []
            measured_samples = 0
            with torch.cuda.stream(training_stream) if training_stream is not None else nullcontext():
                order = (torch.randperm(n_samples, generator=rng, device='cpu').to(device)
                         if orders is None else orders[epoch - 1])
                for batch_number, batch in enumerate(order.split(self.batch_size), 1):
                    budget_reached = updates + 1 == self.max_updates
                    measure_batch = report and report_norms and (
                        norm_report == 'epoch_mean' or batch_number == batches or budget_reached
                    )
                    if training_stream is not None and epoch > 3 and not measure_batch:
                        replay_update(batch)
                    else:
                        norms: Optional[dict[str, _ReportScalar]] = {} if measure_batch else None
                        optimizer.zero_grad(set_to_none=True)
                        batch_features, batch_target = batch_data(batch)
                        # Draw one input probe and reuse it across trials
                        signs = None
                        if hutchinson_rng is not None:
                            signs = torch.empty_like(batch_features)
                            signs.bernoulli_(0.5, generator=hutchinson_rng).mul_(2).sub_(1)
                        loss = self._batch_loss(net, batch_features, batch_target, signs,
                                                norms=norms, defer_reads=defer_reads)

                        # Measure the parameters before the update, alongside the derivative norms
                        if norms is not None:
                            with torch.no_grad():
                                norms['param_norm_sq'] = _report_scalar(sum(p.square().sum() for p in params),
                                                                        defer_reads)
                            measured_samples += len(batch)
                            if defer_reads:
                                norm_rows.append((len(batch), cast(dict[str, torch.Tensor], norms)))
                            else:
                                for name, value in cast(dict[str, float], norms).items():
                                    norm_totals[name] = norm_totals.get(name, 0) + value * len(batch)

                        if step_reject_rel_tol is None:
                            update(loss)
                        else:
                            result = self._try_adam_step(net, optimizer, loss, batch_features, batch_target,
                                                         signs, step_reject_rel_tol)
                            backtracked_steps += result == 'backtracked'
                            skipped_steps += result == 'skipped'
                    updates += 1
                    if budget_reached:
                        break
            if report:
                metrics: FitReport = {'epoch': epoch, 'updates': updates, 'train_rmse': 0, 'test_rmse': None}
                if step_reject_rel_tol is not None:
                    metrics['backtracked_steps'] = backtracked_steps
                    metrics['skipped_steps'] = skipped_steps

                # Async reporting stays on the training stream, ordered with optimizer updates
                report_stream = (torch.cuda.stream(training_stream)
                                 if async_reads and training_stream is not None else nullcontext())
                with torch.profiler.record_function('fit report metrics'), report_stream:
                    if training_stream is not None and not async_reads:
                        caller_stream.wait_stream(training_stream)
                    net.eval()
                    with torch.inference_mode():
                        train_error = _report_scalar(mse_loss(net(features).squeeze(-1), target).sqrt(), defer_reads)
                        test_error = None
                        if test_data is not None:
                            test_error = _report_scalar(mse_loss(net(test_features).squeeze(-1), test_target).sqrt(),
                                                        defer_reads)
                    net.train()

                    if defer_reads:
                        weighted_norms: dict[str, torch.Tensor] = {}
                        for count, row_norms in norm_rows:
                            for name, value in row_norms.items():
                                weighted_norms[name] = weighted_norms.get(name, 0) + value.double() * count
                        scalars = {name: value / measured_samples for name, value in weighted_norms.items()}
                        scalars['train_rmse'] = cast(torch.Tensor, train_error)
                        if test_error is not None:
                            scalars['test_rmse'] = cast(torch.Tensor, test_error)
                        packed = torch.stack(tuple(scalars.values()))
                        if report_buffer is not None:
                            row = report_buffer[report_index, :len(scalars)]
                            row.copy_(packed.double(), non_blocking=True)
                            event = torch.cuda.current_stream(device).record_event()
                            pending_reports.append((event, row, tuple(scalars), metrics))
                            report_index += 1
                        else:
                            publish_report(metrics, dict(zip(scalars, packed.cpu().tolist())))
                    else:
                        values = {name: total / measured_samples for name, total in norm_totals.items()}
                        values['train_rmse'] = cast(float, train_error)
                        if test_error is not None:
                            values['test_rmse'] = cast(float, test_error)
                        publish_report(metrics, values)
                    if training_stream is not None and not async_reads:
                        training_stream.wait_stream(caller_stream)
            if pending_reports:
                publish_ready_reports()

        # Only the final drain may wait on a report copy
        if pending_reports:
            pending_reports[-1][0].synchronize()
            publish_ready_reports()

        # Keep the fitted network and the data needed to apply it
        if training_stream is not None:
            caller_stream.wait_stream(training_stream)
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
            'state_dict': {name: value.cpu() for name, value in self.net.state_dict().items()},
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
        device = next(self.net.parameters()).device
        features = torch.as_tensor((x.values - self.x_mean) / self.x_scale,
                                   dtype=torch.float32, device=device)
        with torch.inference_mode():
            prediction = self.net(features).squeeze(-1).cpu().numpy()
        values = prediction * self.y_scale + self.y_mean
        return xr.DataArray(values, dims='sample', coords={'sample': x.sample}, name='y_pred')

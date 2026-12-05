"""Parameter dictionaries for the sigmoid fitting experiment. """

from typing import Iterable, Literal, Mapping, Optional, Sequence, TypedDict, cast

from typing_extensions import NotRequired

from io_fit.code.predictors.mlp import AdamStateField, GainFn, HessianMethod


class WXModelParams(TypedDict):
    gain: float
    n_channels: int


class MLPPredParams(TypedDict, total=False):
    device: str
    width: int
    hidden_sizes: Optional[Iterable[int]]
    gain_fn: GainFn

    epochs: int
    learning_rate: float
    weight_decay: float
    beta1: float
    beta2: float
    eps: float
    amsgrad: bool
    grad_penalty_weight: float
    hessian_penalty_weight: float
    hessian_method: HessianMethod
    step_reject_rel_tol: Optional[float]
    step_reject_keep_adam_state: Sequence[AdamStateField]
    batch_size: int
    max_updates: Optional[int]

    seed: int
    verbose: bool
    report_every: int


class WXSampleParams(TypedDict):
    train_sampling_method: Literal['by_w', 'by_y']
    n_train: int
    n_test: int
    input_range: tuple[float, float]
    weight_range: tuple[float, float]

    yband_edges: tuple[float, float, float, float]
    yband_fractions: tuple[float, float, float]
    max_sampling_attempts: int

    train_seed: int
    test_seed: int


class FitParams(TypedDict):
    model: WXModelParams
    sampling: WXSampleParams
    predictor: MLPPredParams
    plots: NotRequired[Mapping[str, object]]


def get_train_sampling_method(sample_params: Mapping[str, object]) -> Literal['by_w', 'by_y']:
    """Read the training sampling method, including from older saved parameters. """
    method = sample_params.get('train_sampling_method', sample_params.get('train_sampling'))
    if method not in ('by_w', 'by_y'):
        raise ValueError("Set train_sampling_method to 'by_y' or 'by_w'.")
    return cast(Literal['by_w', 'by_y'], method)

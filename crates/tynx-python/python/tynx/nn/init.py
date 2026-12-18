"""Native-RNG parameter initialization helpers.

Values are drawn and scaled in float32; float16 state receives them rounded once.
"""

import math as _math
from typing import Literal as _Literal
from typing import Optional as _Optional

from .._tynx import Tensor, full, rand, randn, where

_FanMode = _Literal["fan_in", "fan_out"]
_StateDType = _Literal["float32", "float16"]


def constant_(tensor: Tensor, value: float) -> Tensor:
    """Fill a stable Parameter or Buffer with one value."""
    dtype = _state_dtype(tensor)
    tensor.copy_(full(tensor.shape, value, dtype=dtype, device=tensor.device))
    return tensor


def zeros_(tensor: Tensor) -> Tensor:
    """Fill a stable Parameter or Buffer with zeros."""
    return constant_(tensor, 0.0)


def ones_(tensor: Tensor) -> Tensor:
    """Fill a stable Parameter or Buffer with ones."""
    return constant_(tensor, 1.0)


def uniform_(tensor: Tensor, a: float = 0.0, b: float = 1.0) -> Tensor:
    """Fill a stable Parameter or Buffer from a uniform distribution."""
    dtype = _state_dtype(tensor)
    if a > b:
        raise ValueError(f"uniform_ requires a <= b, got {a} > {b}")
    tensor.copy_(_as_dtype(rand(tensor.shape, device=tensor.device) * (b - a) + a, dtype))
    return tensor


def normal_(tensor: Tensor, mean: float = 0.0, std: float = 1.0) -> Tensor:
    """Fill a stable Parameter or Buffer from a normal distribution."""
    dtype = _state_dtype(tensor)
    if std < 0:
        raise ValueError(f"normal_ requires std >= 0, got {std}")
    tensor.copy_(_as_dtype(randn(tensor.shape, device=tensor.device) * std + mean, dtype))
    return tensor


def trunc_normal_(
    tensor: Tensor,
    mean: float = 0.0,
    std: float = 1.0,
    a: float = -2.0,
    b: float = 2.0,
) -> Tensor:
    """Fill from a normal distribution truncated to the inclusive interval ``[a, b]``."""
    dtype = _state_dtype(tensor)
    if not all(_math.isfinite(value) for value in (mean, std)):
        raise ValueError("trunc_normal_ mean and std must be finite")
    if std <= 0:
        raise ValueError(f"trunc_normal_ requires std > 0, got {std}")
    if _math.isnan(a) or _math.isnan(b) or a >= b:
        raise ValueError(f"trunc_normal_ requires a < b, got {a} >= {b}")

    probability = _normal_cdf((b - mean) / std) - _normal_cdf((a - mean) / std)
    if probability <= 0.0:
        raise ValueError("trunc_normal_ interval has no representable probability mass")
    rounds = _rejection_rounds(probability)

    def draw() -> Tensor:
        return randn(tensor.shape, device=tensor.device) * std + mean

    samples = draw()
    for _ in range(rounds - 1):
        invalid = (samples < a) | (samples > b)
        samples = where(invalid, draw(), samples)
    tensor.copy_(_as_dtype(samples.clamp(a, b), dtype))
    return tensor


def xavier_uniform_(tensor: Tensor, gain: float = 1.0) -> Tensor:
    """Fill using Glorot uniform initialization."""
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    std = gain * _math.sqrt(2.0 / float(fan_in + fan_out))
    bound = _math.sqrt(3.0) * std
    return uniform_(tensor, -bound, bound)


def xavier_normal_(tensor: Tensor, gain: float = 1.0) -> Tensor:
    """Fill using Glorot normal initialization."""
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    std = gain * _math.sqrt(2.0 / float(fan_in + fan_out))
    return normal_(tensor, 0.0, std)


def kaiming_uniform_(
    tensor: Tensor,
    a: float = 0.0,
    mode: _FanMode = "fan_in",
    nonlinearity: str = "leaky_relu",
) -> Tensor:
    """Fill using He uniform initialization."""
    fan = _calculate_correct_fan(tensor, mode)
    gain = calculate_gain(nonlinearity, a)
    std = gain / _math.sqrt(float(fan))
    bound = _math.sqrt(3.0) * std
    return uniform_(tensor, -bound, bound)


def kaiming_normal_(
    tensor: Tensor,
    a: float = 0.0,
    mode: _FanMode = "fan_in",
    nonlinearity: str = "leaky_relu",
) -> Tensor:
    """Fill using He normal initialization."""
    fan = _calculate_correct_fan(tensor, mode)
    gain = calculate_gain(nonlinearity, a)
    return normal_(tensor, 0.0, gain / _math.sqrt(float(fan)))


def calculate_gain(nonlinearity: str, param: _Optional[float] = None) -> float:
    """Return the recommended scaling factor for an activation."""
    if nonlinearity in {
        "linear",
        "conv1d",
        "conv2d",
        "conv3d",
        "conv_transpose1d",
        "conv_transpose2d",
        "conv_transpose3d",
        "sigmoid",
    }:
        return 1.0
    if nonlinearity == "tanh":
        return 5.0 / 3.0
    if nonlinearity == "relu":
        return _math.sqrt(2.0)
    if nonlinearity == "leaky_relu":
        slope = 0.01 if param is None else param
        if isinstance(slope, bool) or not isinstance(slope, (int, float)):
            raise ValueError(f"negative_slope {slope!r} is not a valid number")
        return _math.sqrt(2.0 / (1.0 + float(slope) ** 2))
    if nonlinearity == "selu":
        return 3.0 / 4.0
    raise ValueError(f"unsupported nonlinearity {nonlinearity!r}")


def _calculate_fan_in_and_fan_out(tensor: Tensor) -> tuple[int, int]:
    if tensor.ndim < 2:
        raise ValueError(
            "fan-in and fan-out require a tensor with at least two dimensions, "
            f"got shape {tensor.shape}"
        )
    receptive_field_size = _math.prod(tensor.shape[2:])
    return tensor.shape[1] * receptive_field_size, tensor.shape[0] * receptive_field_size


def _calculate_correct_fan(tensor: Tensor, mode: _FanMode) -> int:
    if mode not in {"fan_in", "fan_out"}:
        raise ValueError(f"mode must be 'fan_in' or 'fan_out', got {mode!r}")
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    return fan_in if mode == "fan_in" else fan_out


def _state_dtype(tensor: Tensor) -> _StateDType:
    if tensor.dtype not in ("float32", "float16"):
        raise TypeError(f"initialization requires a float32 or float16 tensor, got {tensor.dtype}")
    return tensor.dtype


def _as_dtype(value: Tensor, dtype: _StateDType) -> Tensor:
    return value if dtype == "float32" else value.cast(dtype)


def _normal_cdf(value: float) -> float:
    return (1.0 + _math.erf(value / _math.sqrt(2.0))) / 2.0


def _rejection_rounds(probability: float) -> int:
    if probability >= 1.0:
        return 1
    rounds = _math.ceil(_math.log(1e-7) / _math.log1p(-probability))
    if rounds > 128:
        raise ValueError(
            "trunc_normal_ interval is too narrow for the bounded native rejection sampler"
        )
    return max(1, rounds)


__all__ = [
    "calculate_gain",
    "constant_",
    "kaiming_normal_",
    "kaiming_uniform_",
    "normal_",
    "ones_",
    "trunc_normal_",
    "uniform_",
    "xavier_normal_",
    "xavier_uniform_",
    "zeros_",
]

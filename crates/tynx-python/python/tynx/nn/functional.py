"""Composable eager neural-network functions."""

from typing import Literal as _Literal
from typing import Optional as _Optional

from .._tynx import (
    Tensor,
    _adaptive_avg_pool2d,
    _avg_pool2d,
    _conv2d,
    _embedding,
    _grid_sample,
    _max_pool2d,
    maximum,
)
from ._utils import _bool, _IntOrPair, _pair

_Reduction = _Literal["none", "mean", "sum"]
_GridSampleMode = _Literal["bilinear", "nearest", "bicubic"]
_GridSamplePaddingMode = _Literal["zeros", "border", "reflection"]


def conv2d(
    input: Tensor,
    weight: Tensor,
    bias: _Optional[Tensor] = None,
    stride: _IntOrPair = 1,
    padding: _IntOrPair = 0,
    dilation: _IntOrPair = 1,
    groups: int = 1,
) -> Tensor:
    """Apply a two-dimensional convolution to an NCHW input."""
    if type(groups) is not int or groups <= 0:
        raise ValueError(f"groups must be a positive integer, got {groups!r}")
    return _conv2d(
        input,
        weight,
        bias,
        _pair(stride, "stride", positive=True),
        _pair(padding, "padding", positive=False),
        _pair(dilation, "dilation", positive=True),
        groups,
    )


def max_pool2d(
    input: Tensor,
    kernel_size: _IntOrPair,
    stride: _Optional[_IntOrPair] = None,
    padding: _IntOrPair = 0,
    dilation: _IntOrPair = 1,
    ceil_mode: bool = False,
) -> Tensor:
    """Apply two-dimensional max pooling to an NCHW input."""
    kernel = _pair(kernel_size, "kernel_size", positive=True)
    return _max_pool2d(
        input,
        kernel,
        kernel if stride is None else _pair(stride, "stride", positive=True),
        _pair(padding, "padding", positive=False),
        _pair(dilation, "dilation", positive=True),
        _bool(ceil_mode, "ceil_mode"),
    )


def avg_pool2d(
    input: Tensor,
    kernel_size: _IntOrPair,
    stride: _Optional[_IntOrPair] = None,
    padding: _IntOrPair = 0,
    ceil_mode: bool = False,
    count_include_pad: bool = True,
    divisor_override: _Optional[int] = None,
) -> Tensor:
    """Apply two-dimensional average pooling to an NCHW input."""
    if divisor_override is not None:
        raise NotImplementedError("avg_pool2d divisor_override is not supported")
    kernel = _pair(kernel_size, "kernel_size", positive=True)
    return _avg_pool2d(
        input,
        kernel,
        kernel if stride is None else _pair(stride, "stride", positive=True),
        _pair(padding, "padding", positive=False),
        _bool(ceil_mode, "ceil_mode"),
        _bool(count_include_pad, "count_include_pad"),
    )


def adaptive_avg_pool2d(input: Tensor, output_size: _IntOrPair) -> Tensor:
    """Pool an NCHW input to an explicit spatial size."""
    return _adaptive_avg_pool2d(input, _pair(output_size, "output_size", positive=True))


def grid_sample(
    input: Tensor,
    grid: Tensor,
    mode: _GridSampleMode = "bilinear",
    padding_mode: _GridSamplePaddingMode = "zeros",
    align_corners: _Optional[bool] = None,
) -> Tensor:
    """Sample an image or volume at normalized grid coordinates."""
    if input.dtype != "float32" or grid.dtype != "float32":
        raise TypeError(
            "grid_sample input and grid must be float32 Tensors, "
            f"got {input.dtype} and {grid.dtype}"
        )
    if input.ndim not in (4, 5) or grid.ndim != input.ndim:
        raise ValueError(
            "grid_sample input and grid must have the same rank, either 4 or 5, "
            f"got {input.ndim} and {grid.ndim}"
        )
    coordinate_size = 2 if input.ndim == 4 else 3
    if grid.shape[-1] != coordinate_size:
        raise ValueError(
            f"grid_sample rank-{input.ndim} grid must end in {coordinate_size}, "
            f"got shape {grid.shape}"
        )
    if input.shape[0] != grid.shape[0]:
        raise ValueError(
            "grid_sample input and grid batch dimensions must match, "
            f"got {input.shape[0]} and {grid.shape[0]}"
        )
    if mode not in ("bilinear", "nearest", "bicubic"):
        raise ValueError(
            f"grid_sample mode must be 'bilinear', 'nearest', or 'bicubic', got {mode!r}"
        )
    if padding_mode not in ("zeros", "border", "reflection"):
        raise ValueError(
            "grid_sample padding_mode must be 'zeros', 'border', or 'reflection', "
            f"got {padding_mode!r}"
        )
    if mode == "bicubic" and input.ndim != 4:
        raise ValueError("grid_sample bicubic mode requires a rank-4 input")
    align = False if align_corners is None else _bool(align_corners, "align_corners")
    return _grid_sample(input, grid, mode, padding_mode, align)


def embedding(
    input: Tensor,
    weight: Tensor,
    padding_idx: _Optional[int] = None,
    max_norm: _Optional[float] = None,
    norm_type: float = 2.0,
    scale_grad_by_freq: bool = False,
    sparse: bool = False,
) -> Tensor:
    """Select rows from a dense embedding table."""
    if max_norm is not None:
        raise NotImplementedError("embedding max_norm is not supported")
    if norm_type != 2.0:
        raise NotImplementedError("embedding norm_type is only meaningful with max_norm")
    if scale_grad_by_freq:
        raise NotImplementedError("embedding scale_grad_by_freq=True is not supported")
    if sparse:
        raise NotImplementedError("embedding sparse gradients are not supported")
    if input.dtype != "int64":
        raise TypeError(f"embedding input must be int64, got {input.dtype}")
    if weight.dtype != "float32" or weight.ndim != 2:
        raise ValueError(
            f"embedding weight must be rank-2 float32, got {weight.dtype} {weight.shape}"
        )
    padding_idx = _padding_index(padding_idx, weight.shape[0])
    return _embedding(input, weight, padding_idx)


def relu(input: Tensor, inplace: bool = False) -> Tensor:
    """Apply rectified linear activation elementwise."""
    if _bool(inplace, "inplace"):
        raise NotImplementedError("relu inplace=True is not supported")
    return input.relu()


def silu(input: Tensor, inplace: bool = False) -> Tensor:
    """Apply the sigmoid linear unit, ``input * sigmoid(input)``, elementwise."""
    if _bool(inplace, "inplace"):
        raise NotImplementedError("silu inplace=True is not supported")
    return input * input.sigmoid()


def mse_loss(input: Tensor, target: Tensor, reduction: _Reduction = "mean") -> Tensor:
    """Return elementwise, mean, or summed squared error for exactly matching shapes."""
    _require_same_shape(input, target, "mse_loss")
    error = input - target
    return _reduce(error * error, reduction)


def cross_entropy(input: Tensor, target: Tensor, reduction: _Reduction = "mean") -> Tensor:
    """Return cross entropy for rank-2 logits and rank-1 int64 class targets."""
    if input.dtype != "float32" or input.ndim != 2:
        raise ValueError(
            f"cross_entropy input must be rank-2 float32 logits, got {input.dtype} {input.shape}"
        )
    if target.dtype != "int64" or target.shape != (input.shape[0],):
        raise ValueError(
            "cross_entropy target must be a rank-1 int64 Tensor with one class index per row, "
            f"got {target.dtype} {target.shape}"
        )
    selected = input.log_softmax(1).gather(1, target.unsqueeze(1)).squeeze(1)
    return _reduce(-selected, reduction)


def binary_cross_entropy_with_logits(
    input: Tensor,
    target: Tensor,
    reduction: _Reduction = "mean",
) -> Tensor:
    """Return stable binary cross entropy from logits for exactly matching float32 tensors."""
    _require_same_shape(input, target, "binary_cross_entropy_with_logits")
    if input.dtype != "float32" or target.dtype != "float32":
        raise TypeError("binary_cross_entropy_with_logits requires float32 input and target")
    absolute = maximum(input, -input)
    loss = maximum(input, 0.0) - input * target + ((-absolute).exp() + 1.0).log()
    return _reduce(loss, reduction)


def _require_same_shape(input: Tensor, target: Tensor, operation: str) -> None:
    if input.shape != target.shape:
        raise ValueError(
            f"{operation} requires exactly matching shapes, got {input.shape} and {target.shape}"
        )


def _reduce(input: Tensor, reduction: _Reduction) -> Tensor:
    if reduction == "none":
        return input
    if reduction == "mean":
        return input.mean()
    if reduction == "sum":
        return input.sum()
    raise ValueError(f"reduction must be 'none', 'mean', or 'sum', got {reduction!r}")


def _padding_index(value: _Optional[int], rows: int) -> _Optional[int]:
    if value is None:
        return None
    if type(value) is not int or not -rows <= value < rows:
        raise ValueError(f"padding_idx must be within [-{rows}, {rows - 1}], got {value!r}")
    return value + rows if value < 0 else value


__all__ = [
    "adaptive_avg_pool2d",
    "avg_pool2d",
    "binary_cross_entropy_with_logits",
    "conv2d",
    "cross_entropy",
    "embedding",
    "grid_sample",
    "max_pool2d",
    "mse_loss",
    "relu",
    "silu",
]

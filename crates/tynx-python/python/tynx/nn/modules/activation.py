"""Callable activation layers."""

from ..._tynx import Tensor
from .._utils import _bool
from ..functional import silu
from .module import Module


class ReLU(Module):
    """Apply rectified linear activation elementwise."""

    inplace: bool

    def __init__(self, inplace: bool = False) -> None:
        super().__init__()
        if _bool(inplace, "inplace"):
            raise NotImplementedError("in-place ReLU is not supported")
        self.inplace = inplace

    def forward(self, input: Tensor) -> Tensor:
        return input.relu()


class SiLU(Module):
    """Apply the sigmoid linear unit activation elementwise."""

    inplace: bool

    def __init__(self, inplace: bool = False) -> None:
        super().__init__()
        if _bool(inplace, "inplace"):
            raise NotImplementedError("in-place SiLU is not supported")
        self.inplace = inplace

    def forward(self, input: Tensor) -> Tensor:
        return silu(input)


__all__ = ["ReLU", "SiLU"]

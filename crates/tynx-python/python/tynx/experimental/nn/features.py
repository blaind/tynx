"""Deterministic feature encoders."""

import math

from ..._tynx import Tensor, cat
from ...nn.modules.module import Module

# With more bands, the highest band of a unit input rounds by over 1/8 radian.
_MAX_FREQUENCIES = 20
_MAX_FLOAT16_FREQUENCIES = 7


class FourierFeatures(Module):
    """Append fixed power-of-two sine/cosine features on the final dimension.

    This is the deterministic NeRF-style positional encoding: band ``k`` appends
    ``sin(2**k * pi * x)`` and then ``cos(2**k * pi * x)``, after the input when
    ``include_input`` is true. ``num_frequencies`` counts the bands, at most 20, or at most 7
    for float16 input, which computes in float16.
    """

    def __init__(
        self,
        in_features: int,
        *,
        num_frequencies: int,
        include_input: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = _positive_integer(in_features, "in_features")
        self.num_frequencies = _positive_integer(num_frequencies, "num_frequencies")
        if self.num_frequencies > _MAX_FREQUENCIES:
            raise ValueError(
                f"num_frequencies must be at most {_MAX_FREQUENCIES}, got {num_frequencies}: "
                "float32 cannot resolve the phase of higher bands"
            )
        if type(include_input) is not bool:
            raise TypeError(f"include_input must be a bool, got {type(include_input).__qualname__}")
        self.include_input = include_input
        self.out_features = self.in_features * (2 * self.num_frequencies + int(self.include_input))

    def forward(self, input: Tensor) -> Tensor:
        if input.dtype not in ("float32", "float16"):
            raise TypeError(
                f"FourierFeatures requires a float32 or float16 Tensor, got {input.dtype}"
            )
        if input.dtype == "float16" and self.num_frequencies > _MAX_FLOAT16_FREQUENCIES:
            raise ValueError(
                f"float16 FourierFeatures supports at most {_MAX_FLOAT16_FREQUENCIES} "
                f"num_frequencies, got {self.num_frequencies}: float16 cannot resolve the phase "
                "of higher bands; use float32 input"
            )
        if not input.shape or input.shape[-1] != self.in_features:
            raise ValueError(
                "FourierFeatures expected final dimension "
                f"{self.in_features}, got shape {input.shape}"
            )
        encoded = [input] if self.include_input else []
        for exponent in range(self.num_frequencies):
            scaled = input * (math.pi * float(2**exponent))
            encoded.extend((scaled.sin(), scaled.cos()))
        return cat(encoded, dim=-1)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, num_frequencies={self.num_frequencies}, "
            f"include_input={self.include_input}, out_features={self.out_features}"
        )


def _positive_integer(value: int, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


__all__ = ["FourierFeatures"]

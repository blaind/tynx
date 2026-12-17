import math
from typing import Union

import pytest
import tynx


def test_silu_eager_autograd_and_capture_agree() -> None:
    layer = tynx.nn.SiLU()
    eager_input = tynx.Tensor([[-1.0, 0.0, 2.0]], requires_grad=True)
    eager = layer(eager_input)
    eager.sum().backward()

    compiled = tynx.compile(layer.forward, fullgraph=True)
    captured_input = tynx.Tensor([[-1.0, 0.0, 2.0]], requires_grad=True)
    captured = compiled(captured_input)
    captured.sum().backward()

    assert captured.flatten().tolist() == pytest.approx(eager.flatten().tolist())
    assert captured_input.grad is not None
    assert eager_input.grad is not None
    assert captured_input.grad.flatten().tolist() == pytest.approx(
        eager_input.grad.flatten().tolist()
    )
    assert compiled.compile_count == 1


def test_functional_silu_forwards_and_backpropagates() -> None:
    points = [-2.0, 0.0, 3.0]
    input = tynx.Tensor(points, requires_grad=True)

    output = tynx.nn.functional.silu(input, inplace=False)
    output.sum().backward()

    sigmoids = [1.0 / (1.0 + math.exp(-point)) for point in points]
    assert output.tolist() == pytest.approx(
        [point * sigmoid for point, sigmoid in zip(points, sigmoids)]
    )
    assert input.grad is not None
    assert input.grad.tolist() == pytest.approx(
        [sigmoid * (1.0 + point * (1.0 - sigmoid)) for point, sigmoid in zip(points, sigmoids)]
    )
    with pytest.raises(NotImplementedError, match="inplace=True"):
        tynx.nn.functional.silu(input, inplace=True)
    with pytest.raises(TypeError, match="inplace"):
        tynx.nn.functional.silu(input, inplace=0)  # type: ignore[arg-type]


@pytest.mark.parametrize("layer_type", [tynx.nn.ReLU, tynx.nn.SiLU])
def test_activation_layers_accept_only_the_default_inplace_flag(
    layer_type: Union[type[tynx.nn.ReLU], type[tynx.nn.SiLU]],
) -> None:
    layer = layer_type(inplace=False)

    assert layer.inplace is False
    assert repr(layer) == f"{layer_type.__name__}()"
    with pytest.raises(NotImplementedError, match="in-place"):
        layer_type(inplace=True)
    with pytest.raises(TypeError, match="inplace"):
        layer_type(inplace=0)  # type: ignore[arg-type]

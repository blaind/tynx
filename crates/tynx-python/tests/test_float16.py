"""float16 eager inference: casts, factories, state, layers, and the refusals around them.

References are float64 NumPy computations over the same float16 inputs and weights. Tolerances
allow float16 rounding of each operation, which backends may accumulate differently.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import cast

import numpy as np
import pytest
import tynx
from tynx.experimental.nn import FourierFeatures

# float16 keeps 11 significant bits.
HALF_EPSILON = 2.0**-10


def _half(values: object) -> list[float]:
    """Round to float16 like PyTorch: through float32, to nearest even."""
    return cast(list[float], np.asarray(values, dtype=np.float32).astype(np.float16).tolist())


def _array(tensor: tynx.Tensor) -> np.ndarray:
    return cast(np.ndarray, tensor.numpy()).astype(np.float64)


def _assert_close(actual: np.ndarray, expected: np.ndarray, *, steps: float) -> float:
    """Assert a float16 result within `steps` float16 roundings of the reference scale."""
    scale = max(1.0, float(np.abs(expected).max()))
    error = float(np.abs(actual - expected).max())
    assert error <= steps * HALF_EPSILON * scale, (error, steps * HALF_EPSILON * scale)
    return error


def _silu(value: np.ndarray) -> np.ndarray:
    return value / (1.0 + np.exp(-value))


def _linear(layer: tynx.nn.Linear, value: np.ndarray) -> np.ndarray:
    output = value @ _array(layer.weight).T
    if layer.bias is not None:
        output = output + _array(layer.bias)
    return output


def _fourier(value: np.ndarray, bands: int) -> np.ndarray:
    encoded = [value]
    for exponent in range(bands):
        scaled = value * (math.pi * 2.0**exponent)
        encoded.extend((np.sin(scaled), np.cos(scaled)))
    return np.concatenate(encoded, axis=-1)


class _Mlp(tynx.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = FourierFeatures(4, num_frequencies=4)
        self.hidden = tynx.nn.Linear(36, 64)
        self.middle = tynx.nn.Linear(64, 64)
        self.output = tynx.nn.Linear(64, 4)
        self.activation = tynx.nn.SiLU()

    def forward(self, input: tynx.Tensor) -> tynx.Tensor:
        hidden = self.activation(self.hidden(self.features(input)))
        return self.output(self.activation(self.middle(hidden)))

    def reference(self, input: np.ndarray) -> np.ndarray:
        hidden = _silu(_linear(self.hidden, _fourier(input, 4)))
        return _linear(self.output, _silu(_linear(self.middle, hidden)))


def test_cast_to_and_from_float16_rounds_to_nearest_even() -> None:
    values = [0.1, -2.5, 1.0 / 3.0, 1000.7, 2049.0, -65504.0, 6.2e-5]
    floats = tynx.Tensor(values)

    for converted in (
        floats.half(),
        floats.cast("float16"),
        floats.to("float16"),
        floats.to(dtype=tynx.float16),
        tynx.Tensor(floats, dtype="float16"),
    ):
        assert converted.dtype == "float16"
        assert not converted.requires_grad
        assert converted.tolist() == _half(values)
    half = floats.half()
    assert half.half() is half
    assert half.cast("float16") is half
    assert half.to(dtype=tynx.float16) is half

    widened = half.float()
    assert widened.dtype == "float32"
    assert widened.tolist() == _half(values)
    assert tynx.Tensor([1.5, -2.75, 0.0]).half().long().tolist() == [1, -2, 0]
    assert tynx.Tensor([1.5, 0.0]).half().bool().tolist() == [True, False]
    assert tynx.Tensor([1, -3, 2049], dtype="int64").half().tolist() == [1.0, -3.0, 2048.0]
    assert tynx.Tensor([True, False]).half().tolist() == [1.0, 0.0]


def test_float16_tensors_come_from_python_and_numpy_data() -> None:
    values = [[0.1, 0.2], [-3.3, 1e4]]

    from_list = tynx.Tensor(values, dtype="float16")
    inferred = tynx.tensor(values, dtype=tynx.float16)
    from_numpy = tynx.Tensor(np.asarray(values, dtype=np.float16))

    for tensor in (from_list, inferred, from_numpy):
        assert tensor.dtype == "float16"
        assert tensor.shape == (2, 2)
        assert tensor.tolist() == [_half(row) for row in values]
    array = from_numpy.numpy()
    assert array.dtype == np.float16
    assert array.tolist() == [_half(row) for row in values]
    with pytest.raises(TypeError, match="NumPy array dtype float16 must match"):
        tynx.Tensor(np.ones(2, dtype=np.float16), dtype="float32")
    with pytest.raises(TypeError, match="float16 Tensor data must contain compatible scalar"):
        tynx.Tensor(["a"], dtype="float16")
    with pytest.raises(ValueError, match="'float16'"):
        tynx.Tensor([1.0]).cast("float64")  # type: ignore[arg-type]


def test_factories_create_float16_tensors() -> None:
    reference = tynx.ones(2, 3)
    created = {
        "empty": tynx.empty(2, 3, dtype="float16"),
        "zeros": tynx.zeros(2, 3, dtype="float16"),
        "ones": tynx.ones((2, 3), dtype="float16"),
        "full": tynx.full((2, 3), 0.1, dtype="float16"),
        "arange": tynx.arange(6, dtype="float16").reshape(2, 3),
        "empty_like": tynx.empty_like(reference, dtype="float16"),
        "zeros_like": tynx.zeros_like(reference, dtype="float16"),
        "ones_like": tynx.ones_like(reference, dtype="float16"),
        "full_like": tynx.full_like(reference, -2.5, dtype="float16"),
        "rand": tynx.rand(2, 3, dtype="float16"),
        "randn": tynx.randn(2, 3, dtype="float16"),
        "rand_like": tynx.rand_like(reference, dtype="float16"),
        "randn_like": tynx.randn_like(reference, dtype="float16"),
    }
    for name, tensor in created.items():
        assert (name, tensor.dtype, tensor.shape) == (name, "float16", (2, 3))

    assert created["zeros"].tolist() == [[0.0] * 3] * 2
    assert created["ones"].tolist() == [[1.0] * 3] * 2
    assert created["full"].tolist() == [_half([0.1] * 3)] * 2
    assert created["arange"].tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    assert created["full_like"].tolist() == [[-2.5] * 3] * 2
    half = tynx.zeros(3, dtype="float16")
    assert tynx.ones_like(half).dtype == "float16"
    assert tynx.zeros_like(half, dtype="float32").dtype == "float32"


def test_float16_uniform_samples_stay_below_one_on_the_float16_grid() -> None:
    tynx.manual_seed(3)
    samples = _array(tynx.rand(4096, dtype="float16"))
    normal = _array(tynx.randn(4096, dtype="float16"))

    assert samples.min() >= 0.0
    assert samples.max() < 1.0
    # Like PyTorch, float16 uniform samples are multiples of 2^-11.
    assert np.array_equal(samples * 2048.0, np.floor(samples * 2048.0))
    assert len(np.unique(samples)) > 1000
    assert np.isfinite(normal).all()
    assert abs(float(normal.mean())) < 0.1
    assert 0.9 < float(normal.std()) < 1.1


def test_float16_parameters_and_buffers_hold_float16_state() -> None:
    parameter = tynx.Parameter(tynx.Tensor([0.1, 0.2]).half(), name="weight")
    from_numpy = tynx.Parameter(np.asarray([0.5, 0.25], dtype=np.float16))
    buffer = tynx.Buffer(tynx.zeros(2, dtype="float16"))

    for state in (parameter, from_numpy, buffer):
        assert state.dtype == "float16"
        assert not state.requires_grad
        assert state.is_leaf
        assert state.grad is None
    assert parameter.tolist() == _half([0.1, 0.2])
    assert from_numpy.tolist() == [0.5, 0.25]

    parameter.copy_(tynx.Tensor([1.0, -1.0], dtype="float16"))
    assert parameter.tolist() == [1.0, -1.0]
    with pytest.raises(
        TypeError, match=r'requires a float16 Tensor, got float32.*cast\("float16"\)'
    ):
        parameter.copy_(tynx.Tensor([1.0, 2.0]))
    with pytest.raises(TypeError, match="requires a float32 Tensor, got int64"):
        tynx.Parameter(tynx.Tensor([1, 2], dtype="int64"))


def test_init_draws_in_float32_and_rounds_into_float16_state() -> None:
    half = tynx.Parameter(tynx.empty((16, 8), dtype="float16"))
    full = tynx.Parameter(tynx.empty((16, 8)))

    initializers: list[tuple[int, Callable[[tynx.Tensor], tynx.Tensor]]] = [
        (5, lambda tensor: tynx.nn.init.uniform_(tensor, -0.3, 0.7)),
        (6, lambda tensor: tynx.nn.init.normal_(tensor, 1.0, 0.25)),
        (7, lambda tensor: tynx.nn.init.kaiming_uniform_(tensor, a=math.sqrt(5.0))),
        (8, lambda tensor: tynx.nn.init.trunc_normal_(tensor, std=0.5)),
        (9, lambda tensor: tynx.nn.init.xavier_normal_(tensor)),
    ]
    for seed, initialize in initializers:
        tynx.manual_seed(seed)
        assert initialize(half) is half
        tynx.manual_seed(seed)
        initialize(full)
        assert half.dtype == "float16"
        assert half.tolist() == [_half(row) for row in cast(list[list[float]], full.tolist())]

    tynx.nn.init.constant_(half, 0.1)
    assert half.tolist() == [_half([0.1] * 8)] * 16
    tynx.nn.init.ones_(half)
    assert half.tolist() == [[1.0] * 8] * 16
    with pytest.raises(TypeError, match="float32 or float16 tensor, got int64"):
        tynx.nn.init.zeros_(tynx.Tensor([1], dtype="int64"))


def test_module_half_converts_state_in_place_and_float_restores_training() -> None:
    model = tynx.nn.Sequential(tynx.nn.Linear(3, 4), tynx.nn.SiLU(), tynx.nn.Linear(4, 2))
    model.register_buffer("scale", tynx.Tensor([0.1, 3.0]))
    parameters = model.parameters()
    before = [parameter.tolist() for parameter in parameters]

    assert model.half() is model
    assert all(a is b for a, b in zip(model.parameters(), parameters))
    assert [parameter.dtype for parameter in parameters] == ["float16"] * 4
    assert not any(parameter.requires_grad for parameter in parameters)
    assert model.buffers()[0].dtype == "float16"
    assert model.buffers()[0].tolist() == _half([0.1, 3.0])
    for parameter, values in zip(parameters, before):
        rows = values if isinstance(values[0], list) else [values]
        expected = [_half(row) for row in cast(list[list[float]], rows)]
        assert parameter.reshape(len(rows), -1).tolist() == expected
    with pytest.raises(TypeError, match="SGD optimization is not supported for float16"):
        tynx.optim.SGD(model.parameters(), lr=0.1)

    assert model.float() is model
    assert [parameter.dtype for parameter in parameters] == ["float32"] * 4
    assert all(parameter.requires_grad for parameter in parameters)
    assert model.buffers()[0].dtype == "float32"
    optimizer = tynx.optim.SGD(model.parameters(), lr=0.1)
    first = cast(list[list[float]], parameters[0].tolist())
    loss = model(tynx.Tensor([[1.0, 2.0, 3.0]])).sum()
    loss.backward()
    assert parameters[0].grad is not None
    optimizer.step()
    assert parameters[0].tolist() != first


def test_module_to_accepts_a_dtype_and_refuses_other_conversions() -> None:
    layer = tynx.nn.Linear(2, 2)

    assert layer.to("float16") is layer
    assert layer.weight.dtype == "float16"
    assert layer.to(dtype="float32").weight.dtype == "float32"
    assert layer.to(dtype="float16").half().weight.dtype == "float16"
    with pytest.raises(NotImplementedError, match="cannot move modules between devices"):
        layer.to(tynx.Device("cpu"))  # type: ignore[call-overload]
    with pytest.raises(ValueError, match="'float32' or 'float16', got \"int64\""):
        layer.to("int64")  # type: ignore[call-overload]
    with pytest.raises(TypeError, match="requires a dtype"):
        layer.to()  # type: ignore[call-overload]
    with pytest.raises(TypeError, match="both positionally and by keyword"):
        layer.to("float16", dtype="float16")  # type: ignore[call-overload]
    assert layer.weight.dtype == "float16"


def test_optimizers_refuse_parameters_converted_after_construction() -> None:
    layer = tynx.nn.Linear(2, 2)
    optimizers: list[tynx.optim.SGD | tynx.optim.Adam | tynx.optim.AdamW] = [
        tynx.optim.SGD(layer.parameters(), lr=0.1),
        tynx.optim.Adam(layer.parameters()),
        tynx.optim.AdamW(layer.parameters()),
    ]

    layer.half()

    for optimizer, name in zip(optimizers, ["SGD", "Adam", "AdamW"]):
        with pytest.raises(TypeError, match=rf"{name}\.step\(\) is not supported for float16"):
            optimizer.step()
    for optimizer_type in (tynx.optim.Adam, tynx.optim.AdamW):
        with pytest.raises(TypeError, match="optimization is not supported for float16"):
            optimizer_type(layer.parameters())
    layer.float()
    for optimizer in optimizers:
        optimizer.step()


def test_linear_runs_in_float16_against_a_float64_reference() -> None:
    tynx.manual_seed(11)
    layer = tynx.nn.Linear(5, 3, dtype="float16")
    tynx.manual_seed(11)
    converted = tynx.nn.Linear(5, 3).half()
    input = tynx.Tensor(np.linspace(-2.0, 2.0, 40, dtype=np.float32).reshape(2, 4, 5)).half()

    output = layer(input)

    assert layer.weight.dtype == "float16"
    assert layer.bias is not None
    assert layer.bias.dtype == "float16"
    assert layer.weight.tolist() == converted.weight.tolist()
    assert output.dtype == "float16"
    assert output.shape == (2, 4, 3)
    assert not output.requires_grad
    _assert_close(_array(output), _linear(layer, _array(input)), steps=4)
    with pytest.raises(TypeError, match="Linear requires a float16 Tensor, got float32"):
        layer(input.float())
    with pytest.raises(TypeError, match="Linear requires a float32 Tensor, got float16"):
        layer.float()(input)


def test_fourier_mlp_runs_in_float16_against_a_float64_reference() -> None:
    tynx.manual_seed(21)
    model = _Mlp()
    input = tynx.rand(256, 4)
    full = _array(model(input))

    model.half()
    half_input = input.half()
    output = model(half_input)

    assert output.dtype == "float16"
    assert output.shape == (256, 4)
    _assert_close(_array(output), model.reference(_array(half_input)), steps=4)
    _assert_close(_array(output), full, steps=4)
    features = model.features(half_input)
    assert features.dtype == "float16"
    # Band 3 scales by 8*pi, a float16 scalar; its phase near 25 rounds by up to one ulp, 2^-6.
    _assert_close(_array(features), _fourier(_array(half_input), 4), steps=20)
    with pytest.raises(ValueError, match="at most 7 num_frequencies"):
        FourierFeatures(4, num_frequencies=8)(half_input)
    with pytest.raises(TypeError, match="float32 or float16 Tensor, got int64"):
        model.features(tynx.Tensor([[1, 2, 3, 4]], dtype="int64"))


def test_cat_and_stack_keep_float16() -> None:
    left = tynx.Tensor([[0.1, 0.2]], dtype="float16")
    right = tynx.Tensor([[0.3]], dtype="float16")

    joined = tynx.cat([left, right], dim=-1)
    stacked = tynx.stack([left, left * 2], dim=0)

    assert joined.dtype == "float16"
    assert joined.tolist() == [_half([0.1, 0.2, 0.3])]
    assert stacked.dtype == "float16"
    assert stacked.shape == (2, 1, 2)
    assert stacked.tolist() == [[_half([0.1, 0.2])], [_half([0.2, 0.4])]]
    with pytest.raises(TypeError, match="cat cannot mix float16 and float32"):
        tynx.cat([left, tynx.Tensor([[1.0]])], dim=-1)
    with pytest.raises(TypeError, match="cannot mix float32 and float16"):
        tynx.cat([tynx.Tensor([[1.0]]), left], dim=-1)


def test_mixed_float16_and_float32_operands_raise_type_error() -> None:
    half = tynx.Tensor([1.0, 2.0], dtype="float16")
    full = tynx.Tensor([1.0, 2.0])

    calls: list[Callable[[], tynx.Tensor]] = [
        lambda: half + full,
        lambda: full * half,
        lambda: half.reshape(1, 2) @ full.reshape(2, 1),
        lambda: tynx.where(half > 0, half, full),
    ]
    for call in calls:
        with pytest.raises(TypeError, match="cannot mix"):
            call()


def test_float16_autograd_is_refused_before_any_graph_exists() -> None:
    tracked = tynx.Tensor([1.0, 2.0], requires_grad=True)

    for call in (
        lambda: tynx.Tensor([1.0], dtype="float16", requires_grad=True),
        lambda: tynx.zeros(2, dtype="float16", requires_grad=True),
        lambda: tynx.rand(2, dtype="float16", requires_grad=True),
        lambda: tynx.Tensor(tynx.zeros(2, dtype="float16"), requires_grad=True),
        lambda: tracked.half(),
        lambda: (tracked * 2).to(dtype="float16"),
        lambda: tynx.ones(2, dtype="float16").sum().backward(),
    ):
        with pytest.raises(TypeError, match="not supported for float16"):
            call()
    with tynx.no_grad():
        assert tracked.half().tolist() == [1.0, 2.0]
    assert tracked.detach().half().dtype == "float16"
    layer = tynx.nn.Linear(2, 1).half()
    output = layer(tynx.ones(1, 2, dtype="float16"))
    assert not output.requires_grad
    with pytest.raises(TypeError, match=r"backward\(\) is not supported for float16"):
        output.sum().backward()


def test_compile_runs_float16_eagerly_and_fullgraph_refuses_it() -> None:
    tynx.manual_seed(4)
    model = _Mlp().half()
    input = tynx.rand(8, 4, dtype="float16")
    expected = model(input).tolist()

    compiled = tynx.compile(model.forward)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = compiled(input)
    assert result.tolist() == expected
    assert compiled.compile_count == 0
    assert compiled.fallback_count == 1
    assert compiled.last_fallback_reason == "float16 Tensor argument 'input'"
    assert [warning.category for warning in caught] == [RuntimeWarning]
    with pytest.raises(RuntimeError, match="cannot capture float16 Tensor argument"):
        tynx.compile(model.forward, fullgraph=True)(input)

    weight = model.hidden.weight

    def closes_over_state(x: tynx.Tensor) -> tynx.Tensor:
        return x + weight.reshape(-1)[0:2].float()

    with pytest.raises(RuntimeError, match="cannot capture float16 Parameter or Buffer state"):
        tynx.compile(closes_over_state, fullgraph=True)(tynx.ones(2))


def test_compile_captures_float32_calls_again_after_float() -> None:
    tynx.manual_seed(5)
    model = _Mlp()
    input = tynx.rand(8, 4)
    step = tynx.compile(model.forward)
    step(input)
    assert step.compile_count == 1

    model.half()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        halves = [step(input.half()) for _ in range(2)]
    assert [output.dtype for output in halves] == ["float16", "float16"]
    assert step.fallback_count == 2
    assert step.last_fallback_reason == "float16 Tensor argument 'input'"
    assert [warning.category for warning in caught] == [RuntimeWarning]

    model.float()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        step(input)
        output = step(input)
    assert step.compile_count == 2
    assert step.invalidation_count == 1
    assert step.replay_count == 1
    assert step.fallback_count == 2
    np.testing.assert_allclose(_array(output), _array(model(input)), rtol=1e-5, atol=1e-5)
    output.sum().backward()
    assert model.hidden.weight.grad is not None


def test_compile_keeps_float32_graphs_through_float16_calls_and_state() -> None:
    layer = tynx.nn.Linear(2, 2)

    def scaled(x: tynx.Tensor) -> tuple[tynx.Tensor, tynx.Tensor]:
        return x * 2, layer.weight.reshape(-1)

    compiled = tynx.compile(scaled)
    floats = tynx.Tensor([1.0, 2.0])
    compiled(floats)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        doubled, _ = compiled(floats.half())
        compiled(floats)
        layer.half()
        _, weights = compiled(floats)
    assert (doubled.dtype, doubled.tolist()) == ("float16", [2.0, 4.0])
    assert weights.dtype == "float16"
    assert compiled.replay_count == 1
    assert compiled.fallback_count == 2
    assert compiled.last_fallback_reason == "float16 Parameter or Buffer state"
    assert [warning.category for warning in caught] == [RuntimeWarning]

    layer.float()
    compiled(floats)
    compiled(floats)
    assert compiled.compile_count == 2
    assert compiled.replay_count == 2
    assert compiled.graph_count == 1


def test_compiled_float32_graph_is_invalidated_by_half() -> None:
    layer = tynx.nn.Linear(2, 2)
    compiled = tynx.compile(layer.forward)
    compiled(tynx.ones(1, 2))
    assert compiled.compile_count == 1

    layer.half()

    with pytest.raises(TypeError, match="Linear requires a float16 Tensor, got float32"):
        compiled(tynx.ones(1, 2))
    assert compiled.invalidation_count == 1


def test_state_dict_round_trips_float16_state() -> None:
    source = tynx.nn.Linear(3, 2).half()
    target = tynx.nn.Linear(3, 2).half()

    state = source.state_dict()
    target.load_state_dict(state)

    assert {value.dtype for value in state.values()} == {"float16"}
    assert target.weight.tolist() == source.weight.tolist()
    with pytest.raises(ValueError, match="dtype float32; expected shape"):
        target.load_state_dict(tynx.nn.Linear(3, 2).state_dict())


def test_module_half_and_float_keep_accumulated_gradients() -> None:
    layer = tynx.nn.Linear(2, 1)
    layer(tynx.Tensor([[1.0, 2.0]])).sum().backward()

    layer.half()
    half_gradient = layer.weight.grad
    assert half_gradient is not None
    assert half_gradient.dtype == "float16"
    assert half_gradient.tolist() == [[1.0, 2.0]]

    layer.float()
    gradient = layer.weight.grad
    assert gradient is not None
    assert gradient.dtype == "float32"
    assert gradient.tolist() == [[1.0, 2.0]]

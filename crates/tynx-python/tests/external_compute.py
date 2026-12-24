"""Same-dtype float16 and int32 computation, driven by ``external_embedding.rs``.

Only a Rust embedding can hand Python float16 or int32 tensors, so pytest does not collect this
module; the embedding test wraps engine-device tensors and calls these checks.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from functools import partial

import tynx

HALF = [0.5, -1.0, 0.25, 2.0, -3.5, 1.5, 0.125]
MATRIX = [[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]]
RIGHT = [[1.0, -1.0], [0.5, 2.0], [-2.0, 0.25]]
INTS = [-7, 16_777_217, 0, 3, 46_340]
MORE_INTS = [2, -1, 5, 3, 46_340]
# float16 keeps 11 significant bits; kernels round a few times and cancel near zero.
RELATIVE = 2.0**-8
ABSOLUTE = 2.0**-9


def flat(values: object) -> list[float]:
    if isinstance(values, list):
        return [item for value in values for item in flat(value)]
    assert isinstance(values, (int, float)), values
    return [float(values)]


def close(name: str, tensor: tynx.Tensor, expected: Sequence[float]) -> None:
    assert tensor.dtype == "float16", (name, tensor.dtype)
    assert not tensor.requires_grad, name
    actual = flat(tensor.tolist())
    assert len(actual) == len(expected), (name, actual, expected)
    for value, reference in zip(actual, expected):
        assert abs(value - reference) <= ABSOLUTE + RELATIVE * abs(reference), (
            name,
            actual,
            list(expected),
        )


def exact(name: str, tensor: tynx.Tensor, dtype: str, expected: object) -> None:
    assert tensor.dtype == dtype, (name, tensor.dtype)
    assert tensor.tolist() == expected, (name, tensor.tolist(), expected)


def raises(error: type[Exception], fragments: Sequence[str], call: Callable[[], object]) -> str:
    """Return the message of the expected exception; a Rust panic propagates and fails the test."""
    try:
        call()
    except error as caught:
        message = str(caught)
        missing = [fragment for fragment in fragments if fragment not in message]
        assert not missing, (message, missing)
        return message
    raise AssertionError(f"expected {error.__name__} containing {list(fragments)}")


def gelu(value: float) -> float:
    return 0.5 * value * (1.0 + math.erf(value / math.sqrt(2.0)))


def softmax(values: Sequence[float]) -> list[float]:
    total = sum(math.exp(value) for value in values)
    return [math.exp(value) / total for value in values]


def check_float16(half: tynx.Tensor, matrix: tynx.Tensor, right: tynx.Tensor) -> None:
    """Float16 computes with float16 tensors and Python scalars, and stays float16."""
    assert half.dtype == "float16"
    cases: list[tuple[str, tynx.Tensor, list[float]]] = [
        ("add", half + half, [2 * v for v in HALF]),
        ("subtract", half - half * 0.5, [v / 2 for v in HALF]),
        ("multiply", half * half, [v * v for v in HALF]),
        ("divide", half / (half.abs() + 1.0), [v / (abs(v) + 1) for v in HALF]),
        ("power", half**2, [v**2 for v in HALF]),
        ("tensor power", half.abs() ** half, [abs(v) ** v for v in HALF]),
        ("integer scalar", half + 3, [v + 3 for v in HALF]),
        ("reflected add", 3 + half, [3 + v for v in HALF]),
        ("reflected subtract", 1.0 - half, [1 - v for v in HALF]),
        ("reflected multiply", 0.5 * half, [0.5 * v for v in HALF]),
        ("reflected divide", 1.0 / half, [1 / v for v in HALF]),
        ("reflected power", 2.0**half, [2**v for v in HALF]),
        ("negate", -half, [-v for v in HALF]),
        ("abs", abs(half), [abs(v) for v in HALF]),
        ("relu", half.relu(), [max(v, 0.0) for v in HALF]),
        ("sigmoid", half.sigmoid(), [1 / (1 + math.exp(-v)) for v in HALF]),
        ("tanh", half.tanh(), [math.tanh(v) for v in HALF]),
        ("exp", half.exp(), [math.exp(v) for v in HALF]),
        ("log", half.abs().log(), [math.log(abs(v)) for v in HALF]),
        ("sqrt", half.abs().sqrt(), [math.sqrt(abs(v)) for v in HALF]),
        ("gelu", half.gelu(), [gelu(v) for v in HALF]),
        ("softmax", half.softmax(0), softmax(HALF)),
        ("log_softmax", half.log_softmax(0), [math.log(p) for p in softmax(HALF)]),
        ("clamp", half.clamp(-1.0, 1.0), [min(max(v, -1.0), 1.0) for v in HALF]),
        ("maximum with a scalar", tynx.maximum(half, 0.0), [max(v, 0.0) for v in HALF]),
        ("minimum with a tensor", tynx.minimum(half, -half), [-abs(v) for v in HALF]),
        ("where with a scalar", tynx.where(half > 0, half, 0.0), [max(v, 0.0) for v in HALF]),
        ("where with tensors", tynx.where(half > 0, half, -half), [abs(v) for v in HALF]),
        ("sum", half.sum(), [sum(HALF)]),
        ("mean", half.mean(), [sum(HALF) / len(HALF)]),
        ("max", half.max(), [max(HALF)]),
        ("min", half.min(), [min(HALF)]),
        ("row sums", matrix.sum(1), [sum(row) for row in MATRIX]),
        ("column means", matrix.mean(0), [(a + b) / 2 for a, b in zip(*MATRIX)]),
        ("row maxima", matrix.max(1), [max(row) for row in MATRIX]),
        (
            "matmul",
            matrix @ right,
            [sum(MATRIX[i][k] * RIGHT[k][j] for k in range(3)) for i in range(2) for j in range(2)],
        ),
    ]
    for name, result, expected in cases:
        close(name, result, expected)

    exact("argmax", half.argmax(), "int64", [HALF.index(max(HALF))])
    exact("argmin", half.argmin(), "int64", [HALF.index(min(HALF))])
    exact("greater", half > 0, "bool", [v > 0 for v in HALF])
    exact("less or equal", half <= 0.25, "bool", [v <= 0.25 for v in HALF])
    exact("equal", half == half, "bool", [True] * len(HALF))
    exact("not equal", half != -half, "bool", [True] * len(HALF))

    transposed = [[0.5, 2.0], [1.0, 2.5], [1.5, 3.0]]
    views: list[tuple[str, tynx.Tensor, object]] = [
        ("reshape", half.reshape(7, 1), [[v] for v in HALF]),
        ("view", half.view(1, 7), [HALF]),
        ("T", matrix.T, transposed),
        ("transpose", matrix.transpose(0, 1), transposed),
        ("permute", matrix.permute(1, 0), transposed),
        ("flatten", matrix.flatten(), [v for row in MATRIX for v in row]),
        ("unsqueeze", matrix.unsqueeze(0), [MATRIX]),
        ("squeeze", matrix.unsqueeze(0).squeeze(0), MATRIX),
        ("slice", half[1:4], HALF[1:4]),
        ("row", matrix[1], MATRIX[1]),
        ("expand", half.reshape(1, 7).expand(2, 7), [HALF, HALF]),
        ("contiguous", half.contiguous(), HALF),
        ("cat", tynx.cat([half, half]), HALF + HALF),
        ("stack", tynx.stack([half, half]), [HALF, HALF]),
        ("round trip", half.float().half(), HALF),
        ("cast", tynx.Tensor(HALF, device=half.device).cast("float16"), HALF),
        ("factory", tynx.full((2,), 0.5, dtype="float16", device=half.device), [0.5, 0.5]),
    ]
    for name, result, values in views:
        exact(name, result, "float16", values)

    # Adopted float16 computes like any float16 tensor, and never joins autograd.
    raises(
        TypeError,
        ["requires_grad=True", "float16"],
        lambda: tynx.Tensor(half, requires_grad=True),
    )
    # Operations outside the same-dtype set still refuse instead of converting.
    raises(TypeError, ["Tensor ordering", "float16"], lambda: half.sort())


def check_int32(ints: tynx.Tensor, more: tynx.Tensor) -> None:
    """Int32 computes exactly with int32 tensors and Python integers, and stays int32."""
    assert ints.dtype == "int32"
    columns = list(zip(INTS, MORE_INTS))
    cases: list[tuple[str, tynx.Tensor, list[int]]] = [
        # 16777218 has no float32 representation, so this proves the kernel is integral.
        ("add a scalar", ints + 1, [v + 1 for v in INTS]),
        ("reflected add", 1 + ints, [v + 1 for v in INTS]),
        ("subtract a scalar", ints - 2, [v - 2 for v in INTS]),
        ("reflected subtract", 10 - ints, [10 - v for v in INTS]),
        ("multiply by a scalar", ints * 3, [3 * v for v in INTS]),
        ("add a tensor", ints + more, [a + b for a, b in columns]),
        ("subtract a tensor", ints - more, [a - b for a, b in columns]),
        ("multiply by a tensor", ints * more, [a * b for a, b in columns]),
        ("negate", -ints, [-v for v in INTS]),
        ("abs", abs(ints), [abs(v) for v in INTS]),
        ("maximum", tynx.maximum(ints, more), [max(a, b) for a, b in columns]),
        ("minimum with a scalar", tynx.minimum(ints, 0), [min(v, 0) for v in INTS]),
        ("where", tynx.where(ints > 0, ints, 0), [max(v, 0) for v in INTS]),
        ("max", ints.max(), [max(INTS)]),
        ("min", ints.min(), [min(INTS)]),
        ("slice", ints[1:3], INTS[1:3]),
        ("flatten", ints.reshape(5, 1).flatten(), INTS),
    ]
    for name, result, expected in cases:
        exact(name, result, "int32", expected)
    assert not (ints + 1).requires_grad

    # Like PyTorch, sums are int64, so totals beyond the int32 range stay exact.
    exact("sum", ints.sum(), "int64", [sum(INTS)])
    largest = ints * 0 + 2_147_483_647
    exact("large sum", largest.sum(), "int64", [5 * 2_147_483_647])
    exact("argmax", ints.argmax(), "int64", [INTS.index(max(INTS))])
    exact("greater", ints > 0, "bool", [v > 0 for v in INTS])
    exact("equal", ints == more, "bool", [a == b for a, b in columns])
    exact("T", ints.reshape(5, 1).T, "int32", [INTS])
    exact("expand", ints.reshape(1, 5).expand(2, 5), "int32", [INTS, INTS])

    # A float scalar would promote in PyTorch; Tynx refuses instead.
    raises(TypeError, ["int32", "not float", '.cast("float32")'], lambda: ints + 1.5)
    raises(TypeError, ["int32", "not bool"], lambda: ints * True)
    raises(ValueError, ["int32 range", '.cast("int64")'], lambda: ints + 2**40)
    raises(ValueError, ["int32 range"], lambda: ints < 2**40)
    raises(TypeError, ["Tensor division", "int32"], lambda: ints / 2)
    raises(TypeError, ["Tensor power", "int32"], lambda: ints**2)
    raises(TypeError, ["mean", "floating-point", "int32"], lambda: ints.mean())
    raises(TypeError, ["floating-point", "int32"], lambda: ints.relu())
    raises(
        TypeError,
        ["requires_grad=True", "int32"],
        lambda: tynx.Tensor(ints, requires_grad=True),
    )


def check_mixed_dtypes(
    half: tynx.Tensor,
    matrix: tynx.Tensor,
    floats: tynx.Tensor,
    float_matrix: tynx.Tensor,
    ints: tynx.Tensor,
    longs: tynx.Tensor,
) -> None:
    """Every operation that would pair dtypes in one kernel raises first.

    Burn panics on such a kernel (DTypeMismatch), so without these checks each call would panic
    inside the binding instead of raising TypeError.
    """
    float_cases: list[tuple[str, Callable[[], object]]] = [
        ("add", lambda: half + floats),
        ("reflected add", lambda: floats + half),
        ("subtract", lambda: half - floats),
        ("multiply", lambda: floats * half),
        ("divide", lambda: half / floats),
        ("power", lambda: half**floats),
        ("matmul", lambda: matrix @ float_matrix),
        ("reflected matmul", lambda: float_matrix.T @ matrix.T),
        ("comparison", lambda: half == floats),
        ("maximum", lambda: tynx.maximum(half, floats)),
        ("minimum", lambda: tynx.minimum(floats, half)),
        ("where", lambda: tynx.where(half > 0, half, floats)),
        ("cat", lambda: tynx.cat([half, floats])),
    ]
    for name, call in float_cases:
        message = raises(TypeError, ["float16", "float32", '.cast("float32")'], call)
        assert "cannot mix" in message, (name, message)

    int_cases: list[tuple[str, Callable[[], object]]] = [
        ("add", lambda: ints + longs),
        ("reflected add", lambda: longs + ints),
        ("subtract", lambda: ints - longs),
        ("multiply", lambda: ints * longs),
        ("comparison", lambda: ints == longs),
        ("maximum", lambda: tynx.maximum(ints, longs)),
        ("where", lambda: tynx.where(ints > 0, ints, longs)),
        ("cat", lambda: tynx.cat([ints, longs])),
    ]
    for name, call in int_cases:
        message = raises(TypeError, ["int32", "int64", '.cast("int64")'], call)
        assert "cannot mix" in message, (name, message)

    raises(TypeError, ["int32", "float32", '.cast("float32")'], lambda: ints + floats[0:5])
    raises(TypeError, ["float16", "int64"], lambda: half[0:5] + longs)
    raises(TypeError, ["float16", "int32"], lambda: half[0:5] * ints)


def check_capture(half: tynx.Tensor, ints: tynx.Tensor, floats: tynx.Tensor) -> None:
    """Compiled functions run float16 and int32 calls eagerly or refuse them; others capture."""

    def double(x: tynx.Tensor) -> tynx.Tensor:
        return x * 2

    for value, dtype in [(half, "float16"), (ints, "int32")]:
        compiled = tynx.compile(double)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = compiled(value)
        assert result.dtype == dtype
        assert flat(result.tolist()) == [2 * v for v in flat(value.tolist())]
        assert compiled.fallback_count == 1
        assert compiled.compile_count == 0
        assert compiled.last_fallback_reason == f"{dtype} Tensor argument 'x'"
        assert [warning.category for warning in caught] == [RuntimeWarning]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            captured = compiled(floats)
        assert flat(captured.tolist()) == [2 * v for v in flat(floats.tolist())]
        assert compiled.compile_count == 1

        strict = tynx.compile(double, fullgraph=True)
        expected = f"cannot capture {dtype} Tensor argument 'x'"
        raises(RuntimeError, [expected], partial(strict, value))

    def mixed(x: tynx.Tensor) -> tynx.Tensor:
        return x + half

    raises(TypeError, ["float32", "float16", "cannot mix"], lambda: tynx.compile(mixed)(floats))

    def converted(x: tynx.Tensor) -> tynx.Tensor:
        return x + half.float()

    closed = tynx.compile(converted)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        result = closed(floats)
    assert result.dtype == "float32"
    assert result.tolist() == [a + b for a, b in zip(flat(floats.tolist()), HALF)]
    assert closed.fallback_count == 1


def check_float16_refused(half: tynx.Tensor, floats: tynx.Tensor) -> None:
    """A device that cannot run float16 kernels refuses float16 work before any kernel runs."""
    assert half.dtype == "float16"
    assert floats.dtype == "float32"
    device = floats.device
    model = tynx.nn.Module()
    model.register_buffer("state", floats)
    calls: list[Callable[[], object]] = [
        lambda: floats.half(),
        lambda: floats.cast("float16"),
        lambda: floats.to(dtype="float16"),
        lambda: tynx.Tensor(floats, dtype="float16"),
        lambda: half.float(),
        lambda: tynx.zeros(2, dtype="float16", device=device),
        lambda: tynx.full((2,), 1.0, dtype="float16", device=device),
        lambda: tynx.rand(2, dtype="float16", device=device),
        lambda: tynx.arange(2, dtype="float16", device=device),
        lambda: tynx.Tensor([1.0], dtype="float16", device=device),
        lambda: tynx.cat([half, half]),
        lambda: model.half(),
        lambda: half + half,
        lambda: half * 2.0,
        lambda: half.relu(),
        lambda: half.sum(),
        lambda: half > 0,
        lambda: half.reshape(2, 1),
        lambda: half[0:1],
        lambda: tynx.maximum(half, 0.0),
    ]
    for call in calls:
        raises(TypeError, ["float16", "half-precision kernels", "SHADER_F16"], call)
    # The refused conversion left the module's state as it was.
    assert model.buffers()[0].dtype == "float32"


def fill_a_small_device(ones: tynx.Tensor) -> list[tynx.Tensor] | None:
    """Compute until the device has no memory for the last result, or return None after 2 GiB."""
    kept: list[tynx.Tensor] = []
    for step in range(1, 129):
        kept.append(ones * float(step))
        try:
            values = kept[-1].numpy()
        except RuntimeError as error:
            assert "out of device memory" in str(error), error
            return kept
        assert (values == step).all(), step
    return None


def check_after_a_failed_allocation(kept: list[tynx.Tensor]) -> None:
    def assert_fails(read: Callable[[], object]) -> None:
        try:
            read()
        except RuntimeError as error:
            assert "out of device memory" in str(error), error
        else:
            raise AssertionError("a tensor that was never computed has values")

    failed = kept[-1]
    assert_fails(failed.numpy)
    assert_fails(failed.tolist)
    assert_fails(failed.mean().item)
    assert_fails(lambda: bool(failed.mean() > 0.0))

    # Everything else goes on.
    assert (kept[0].numpy() == 1.0).all()
    assert kept[0].mean().item() == 1.0

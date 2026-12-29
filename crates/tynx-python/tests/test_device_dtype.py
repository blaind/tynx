from __future__ import annotations

import os
import subprocess
import sys

import pytest
import tynx


def test_public_dtype_constants_work_across_dtype_entry_points() -> None:
    assert tynx.float32 == "float32"
    assert tynx.int64 == "int64"
    assert tynx.bool == "bool"
    assert tynx.ones((2,), dtype=tynx.float32).dtype == "float32"
    assert tynx.Tensor([1, 2], dtype=tynx.int64).dtype == "int64"
    assert tynx.Tensor([0.0, 1.0]).cast(tynx.bool).tolist() == [False, True]
    assert tynx.Tensor([1, 2], dtype="int64").to(dtype=tynx.float32).dtype == "float32"


def test_tensor_to_accepts_a_positional_dtype() -> None:
    value = tynx.Tensor([1, 2], dtype=tynx.int64)

    converted = value.to(tynx.float32)

    assert converted.dtype == "float32"
    assert converted.tolist() == [1.0, 2.0]


def test_tensor_to_rejects_ambiguous_or_invalid_positional_arguments() -> None:
    value = tynx.Tensor([1.0])

    with pytest.raises(TypeError, match="dtype both positionally and by keyword"):
        value.to(tynx.float32, dtype=tynx.int64)  # type: ignore[call-overload]
    with pytest.raises(TypeError, match="must be a Device or dtype string"):
        value.to(3)  # type: ignore[call-overload]


def test_device_can_be_selected_during_construction_and_factories() -> None:
    cpu = tynx.Device("cpu")

    value = tynx.Tensor([1.0, 2.0], device=cpu)
    created = tynx.ones((2, 3), device=cpu)

    assert value.device == cpu
    assert created.device == cpu
    assert tynx.Device("flex") == cpu


def test_cast_converts_supported_dtype_pairs() -> None:
    floats = tynx.Tensor([-1.5, 0.0, 2.9])
    integers = floats.cast("int64")
    booleans = floats.cast("bool")

    assert integers.dtype == "int64"
    assert integers.tolist() == [-1, 0, 2]
    assert booleans.tolist() == [True, False, True]
    assert integers.cast("float32").tolist() == [-1.0, 0.0, 2.0]
    assert booleans.cast("int64").tolist() == [1, 0, 1]


def test_torch_style_cast_aliases_convert_every_dtype_like_cast() -> None:
    floats = tynx.Tensor([-1.5, 0.0, 2.75])
    integers = tynx.Tensor([3, 0, -2], dtype="int64")
    booleans = tynx.Tensor([True, False])

    assert [floats.float().dtype, floats.long().dtype, floats.bool().dtype] == [
        "float32",
        "int64",
        "bool",
    ]
    assert floats.float().tolist() == [-1.5, 0.0, 2.75]
    assert floats.long().tolist() == [-1, 0, 2]
    assert floats.bool().tolist() == [True, False, True]
    assert integers.float().dtype == "float32"
    assert integers.float().tolist() == [3.0, 0.0, -2.0]
    assert integers.long().tolist() == [3, 0, -2]
    assert integers.bool().tolist() == [True, False, True]
    assert booleans.float().tolist() == [1.0, 0.0]
    assert booleans.long().dtype == "int64"
    assert booleans.long().tolist() == [1, 0]
    assert booleans.bool().tolist() == [True, False]


def test_same_dtype_conversions_return_the_parameter_itself() -> None:
    parameter = tynx.Parameter([1.0, 2.0], name="weight")

    conversions = [
        parameter.float(),
        parameter.cast("float32"),
        parameter.to(),
        parameter.to("float32"),
        parameter.to(dtype="float32"),
        parameter.to(parameter.device),
        parameter.to(parameter.device, dtype="float32"),
    ]
    converted = parameter.long()

    assert [value is parameter for value in conversions] == [True] * len(conversions)
    assert converted.dtype == "int64"
    assert not isinstance(converted, tynx.Parameter)


def test_same_dtype_alias_of_a_parameter_is_the_leaf_holding_its_gradient() -> None:
    parameter = tynx.Parameter([1.0, 2.0], name="weight")

    weight = parameter.float()
    (weight * tynx.Tensor([3.0, 4.0])).sum().backward()

    assert weight.is_leaf
    assert weight.grad is not None
    assert weight.grad.tolist() == [3.0, 4.0]


def test_same_dtype_conversions_keep_requires_grad_under_no_grad() -> None:
    parameter = tynx.Parameter([1.0], name="weight")
    leaf = tynx.Tensor([1.0, 2.0], requires_grad=True)

    with tynx.no_grad():
        weight = parameter.float()
        aliases = [leaf.float(), leaf.cast("float32"), leaf.to("float32")]

    assert weight is parameter
    assert weight.requires_grad
    assert [alias is leaf for alias in aliases] == [True, True, True]
    assert [alias.requires_grad for alias in aliases] == [True, True, True]


def test_same_dtype_discrete_conversions_return_the_tensor_itself() -> None:
    integers = tynx.Tensor([3, -2], dtype="int64")
    booleans = tynx.Tensor([True, False], dtype="bool")

    assert integers.long() is integers
    assert integers.cast("int64") is integers
    assert integers.to("int64") is integers
    assert booleans.bool() is booleans
    assert booleans.cast("bool") is booleans
    assert booleans.to(booleans.device) is booleans


def test_float_alias_keeps_the_gradient_path_while_discrete_aliases_detach() -> None:
    value = tynx.Tensor([1.0, 2.0, 3.0], requires_grad=True)

    converted = value.float()
    (converted * 2.0).sum().backward()

    assert converted.requires_grad
    assert value.grad is not None
    assert value.grad.tolist() == [2.0, 2.0, 2.0]
    assert not value.long().requires_grad
    assert not value.bool().requires_grad
    assert not tynx.Tensor([1, 2], dtype="int64").float().requires_grad


def test_float_operations_explain_how_to_convert_discrete_tensors() -> None:
    floats = tynx.Tensor([1.0, 2.0])
    integers = tynx.Tensor([1, 2], dtype="int64")

    with pytest.raises(
        TypeError,
        match=r'got int64; convert it with \.cast\("float32"\)',
    ):
        _ = floats + integers

    assert (floats + integers.cast("float32")).tolist() == [2.0, 4.0]


def test_tensor_copy_constructor_can_cast_and_select_device() -> None:
    source = tynx.Tensor([1, 2, 3], dtype="int64")

    copied = tynx.Tensor(source, dtype="float32", device=tynx.Device("cpu"))

    assert copied.dtype == "float32"
    assert copied.tolist() == [1.0, 2.0, 3.0]
    assert copied.device == tynx.Device("cpu")


def test_float_to_preserves_gradient_path_while_discrete_cast_detaches() -> None:
    value = tynx.Tensor([1.0, 2.0, 3.0], requires_grad=True)

    moved = value.to(tynx.Device("cpu"), dtype="float32")
    moved.sum().backward()

    assert value.grad is not None
    assert value.grad.tolist() == [1.0, 1.0, 1.0]
    assert not value.cast("int64").requires_grad


def test_dtype_and_device_validation_is_explicit() -> None:
    with pytest.raises(ValueError, match="unsupported device"):
        tynx.Device("cuda")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unsupported Tensor dtype"):
        tynx.Tensor([1.0]).cast("float64")  # type: ignore[arg-type]


def test_invalid_burn_device_fails_cleanly_during_import() -> None:
    environment = os.environ.copy()
    environment["BURN_DEVICE"] = "bogus"

    result = subprocess.run(
        [sys.executable, "-c", "import tynx"],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "unsupported BURN_DEVICE value" in result.stderr
    assert "bogus" in result.stderr
    assert "ValueError" in result.stderr
    assert "PanicException" not in result.stderr
    assert "panicked at" not in result.stderr


def test_flex_burn_device_remains_supported() -> None:
    environment = os.environ.copy()
    environment["BURN_DEVICE"] = "flex"

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import tynx; print(tynx.get_default_device()); print(tynx.ones(1).item())",
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )

    assert "Flex(Cpu)" in result.stdout
    assert result.stdout.rstrip().endswith("1.0")


def _run_with_a_gpu_that_cannot_be_set_up(program: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["CUBECL_WGPU_MAX_TASKS"] = "0"
    return subprocess.run(
        [sys.executable, "-c", program],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )


def test_a_gpu_that_cannot_be_set_up_is_replaced_by_the_cpu() -> None:
    result = _run_with_a_gpu_that_cannot_be_set_up(
        "import tynx; print(tynx.get_default_device()); print(tynx.ones(3).sum().item())"
    )

    assert "Flex(Cpu)" in result.stdout
    assert result.stdout.rstrip().endswith("3.0")
    assert result.stderr.count("falling back") <= 1
    assert "panicked at" not in result.stderr


def test_manual_seed_creates_no_device() -> None:
    result = _run_with_a_gpu_that_cannot_be_set_up(
        "import tynx\n"
        "def draw() -> list[float]:\n"
        "    tynx.manual_seed(7)\n"
        "    return tynx.randn((4,), device=tynx.Device('cpu')).tolist()\n"
        "assert draw() == draw()\n"
    )

    assert result.stderr == ""

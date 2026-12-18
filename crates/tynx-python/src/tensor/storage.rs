//! Same-dtype computation on float16 and int32 tensors.
//!
//! Burn panics when one kernel mixes element types, so these values only ever meet operands of
//! their own dtype. Every entry point that accepts them checks its operands here before any
//! kernel runs, and float16 kernels run only on devices that can execute them.

use pyo3::{
    exceptions::{PyOverflowError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyAny, PyBool, PyFloat},
};
use tynx_capture::BinaryOp;
use tynx_core::{DType, Device, DynInt, DynTensor, supports_dtype};

use super::data::TensorValue;
use crate::to_python_error;

/// Refuse float16 work on a device that cannot run half-precision kernels.
pub(crate) fn ensure_half_device(device: &Device) -> PyResult<()> {
    if supports_dtype(device, DType::F16) {
        return Ok(());
    }
    Err(PyTypeError::new_err(format!(
        "float16 Tensor operations need a device with half-precision kernels, and {device:?} has \
         none (a WGPU device created without SHADER_F16, or a backend without f16 arithmetic)"
    )))
}

/// Return `value` if its device can run float16 kernels.
pub(super) fn half(value: DynTensor) -> PyResult<DynTensor> {
    ensure_half_device(&value.device())?;
    Ok(value)
}

/// The error for gradient work on float16, which inference supports but training does not yet.
pub(crate) fn float16_autograd(operation: &str) -> PyErr {
    PyTypeError::new_err(format!(
        "{operation} is not supported for float16: float16 Tensors and Parameters run eager \
         inference only and do not carry gradients yet; train in float32 and convert with \
         .half() for inference"
    ))
}

/// The error for operands of different dtypes, raised before any kernel sees them.
pub(super) fn mixed_dtypes(operation: &str, left: &str, right: &str) -> PyErr {
    let target = if [left, right].iter().any(|dtype| dtype.starts_with("float")) {
        "float32"
    } else {
        "int64"
    };
    PyTypeError::new_err(format!(
        "{operation} cannot mix {left} and {right} Tensors; convert explicitly with \
         .cast(\"{target}\") so both have one dtype"
    ))
}

/// Run a float16 kernel and classify its output by the dtype it produced.
pub(super) fn float16_unary(
    input: DynTensor,
    operation: impl FnOnce(DynTensor) -> tynx_core::Result<DynTensor>,
) -> PyResult<TensorValue> {
    let output = operation(half(input)?).map_err(to_python_error)?;
    TensorValue::external_float(output)
}

/// Run a kernel over two float16 operands.
pub(super) fn float16_binary(
    left: DynTensor,
    right: DynTensor,
    operation: impl FnOnce(DynTensor, DynTensor) -> tynx_core::Result<DynTensor>,
) -> PyResult<TensorValue> {
    let output = operation(half(left)?, half(right)?).map_err(to_python_error)?;
    TensorValue::external_float(output)
}

/// Extract a Python integer that an int32 kernel can use exactly.
///
/// A float scalar is refused rather than promoting the result, and an integer outside the int32
/// range is refused rather than wrapping inside the kernel.
pub(super) fn int32_scalar(scalar: &Bound<'_, PyAny>, context: &str) -> PyResult<i64> {
    if scalar.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(format!(
            "int32 {context} expects an integer scalar, not bool"
        )));
    }
    if scalar.is_instance_of::<PyFloat>() {
        return Err(PyTypeError::new_err(format!(
            "int32 {context} expects an integer scalar, not float; convert the Tensor explicitly \
             with .cast(\"float32\") for real-valued arithmetic"
        )));
    }
    match scalar.extract::<i64>() {
        Ok(value) if i32::try_from(value).is_ok() => Ok(value),
        Ok(value) => Err(out_of_range(&value.to_string(), context)),
        Err(error) if error.is_instance_of::<PyOverflowError>(scalar.py()) => {
            Err(out_of_range(&scalar.str()?.to_string(), context))
        }
        Err(_) => Err(PyTypeError::new_err(format!(
            "int32 {context} expects an integer scalar"
        ))),
    }
}

fn out_of_range(value: &str, context: &str) -> PyErr {
    PyValueError::new_err(format!(
        "{value} is outside the int32 range of int32 {context}; convert the Tensor explicitly \
         with .cast(\"int64\")"
    ))
}

/// The integer arithmetic int32 tensors support.
#[derive(Debug, Clone, Copy)]
pub(super) enum IntArithmetic {
    Add,
    Subtract,
    Multiply,
}

impl IntArithmetic {
    pub(super) fn from_binary(operation: &BinaryOp) -> Option<Self> {
        match operation {
            BinaryOp::Add => Some(Self::Add),
            BinaryOp::Subtract => Some(Self::Subtract),
            BinaryOp::Multiply => Some(Self::Multiply),
            _ => None,
        }
    }

    pub(super) fn tensors(self, left: DynInt, right: DynInt) -> tynx_core::Result<DynInt> {
        match self {
            Self::Add => left.add_broadcast(right),
            Self::Subtract => left.sub_broadcast(right),
            Self::Multiply => left.mul_broadcast(right),
        }
    }

    pub(super) fn scalar(self, left: DynInt, right: i64) -> DynInt {
        match self {
            Self::Add => left.add_scalar(right),
            Self::Subtract => left.sub_scalar(right),
            Self::Multiply => left.mul_scalar(right),
        }
    }
}

/// Name a binary operation in errors.
pub(super) fn binary_name(operation: &BinaryOp) -> &'static str {
    match operation {
        BinaryOp::Add => "Tensor addition",
        BinaryOp::Subtract => "Tensor subtraction",
        BinaryOp::Multiply => "Tensor multiplication",
        BinaryOp::Divide => "Tensor division",
        BinaryOp::Power => "Tensor power",
        BinaryOp::Matmul => "matmul",
        BinaryOp::Minimum => "minimum",
        BinaryOp::Maximum => "maximum",
        _ => "this Tensor operation",
    }
}

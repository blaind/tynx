//! Typed value-only reductions and elementwise extrema.

use pyo3::{exceptions::PyTypeError, prelude::*};
use tynx_core::DynTensor;

use super::{
    data::{StorageValue, TensorValue},
    storage,
};
use crate::to_python_error;

#[derive(Debug, Clone, Copy)]
pub(super) enum Extremum {
    Minimum,
    Maximum,
}

impl Extremum {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Minimum => "minimum",
            Self::Maximum => "maximum",
        }
    }

    pub(super) fn float_pair(
        self,
        left: DynTensor,
        right: DynTensor,
    ) -> tynx_core::Result<DynTensor> {
        match self {
            Self::Minimum => left.min_broadcast_nan(right),
            Self::Maximum => left.max_broadcast_nan(right),
        }
    }

    pub(super) fn float_reduce(
        self,
        value: DynTensor,
        dims: &[usize],
    ) -> tynx_core::Result<DynTensor> {
        match self {
            Self::Minimum => value.reduce_min_dims_nan(dims),
            Self::Maximum => value.reduce_max_dims_nan(dims),
        }
    }
}

pub(super) fn pair(
    left: TensorValue,
    right: TensorValue,
    extremum: Extremum,
) -> PyResult<TensorValue> {
    let left_dtype = left.dtype_name();
    let right_dtype = right.dtype_name();
    match (left, right) {
        (TensorValue::Float(left), TensorValue::Float(right)) => extremum
            .float_pair(left, right)
            .map(TensorValue::Float)
            .map_err(to_python_error),
        (TensorValue::Int(left), TensorValue::Int(right)) => match extremum {
            Extremum::Minimum => left.min_broadcast(right),
            Extremum::Maximum => left.max_broadcast(right),
        }
        .map(TensorValue::Int)
        .map_err(to_python_error),
        (TensorValue::Bool(left), TensorValue::Bool(right)) => match extremum {
            Extremum::Minimum => left.and_broadcast(right),
            Extremum::Maximum => left.or_broadcast(right),
        }
        .map(TensorValue::Bool)
        .map_err(to_python_error),
        (
            TensorValue::Storage(StorageValue::Float16(left)),
            TensorValue::Storage(StorageValue::Float16(right)),
        ) => storage::float16_binary(left, right, |left, right| extremum.float_pair(left, right)),
        (
            TensorValue::Storage(StorageValue::Int32(left)),
            TensorValue::Storage(StorageValue::Int32(right)),
        ) => match extremum {
            Extremum::Minimum => left.min_broadcast(right),
            Extremum::Maximum => left.max_broadcast(right),
        }
        .map(|value| TensorValue::Storage(StorageValue::Int32(value)))
        .map_err(to_python_error),
        (TensorValue::Storage(_), _) | (_, TensorValue::Storage(_)) => Err(storage::mixed_dtypes(
            extremum.name(),
            left_dtype,
            right_dtype,
        )),
        _ => Err(PyTypeError::new_err(format!(
            "{} requires matching Tensor dtypes, got {left_dtype} and {right_dtype}",
            extremum.name()
        ))),
    }
}

pub(super) fn reduce(
    value: TensorValue,
    dims: &[usize],
    output_shape: Vec<usize>,
    extremum: Extremum,
) -> PyResult<TensorValue> {
    match value {
        TensorValue::Float(value) => extremum
            .float_reduce(value, dims)
            .and_then(|value| value.reshape(output_shape))
            .map(TensorValue::Float)
            .map_err(to_python_error),
        TensorValue::Int(value) => match extremum {
            Extremum::Minimum => value.reduce_min_dims(dims),
            Extremum::Maximum => value.reduce_max_dims(dims),
        }
        .reshape(output_shape)
        .map(TensorValue::Int)
        .map_err(to_python_error),
        TensorValue::Bool(value) => match extremum {
            Extremum::Minimum => value.reduce_min_dims(dims),
            Extremum::Maximum => value.reduce_max_dims(dims),
        }
        .reshape(output_shape)
        .map(TensorValue::Bool)
        .map_err(to_python_error),
        TensorValue::Storage(StorageValue::Float16(value)) => {
            storage::float16_unary(value, |value| {
                extremum
                    .float_reduce(value, dims)
                    .and_then(|value| value.reshape(output_shape))
            })
        }
        TensorValue::Storage(StorageValue::Int32(value)) => match extremum {
            Extremum::Minimum => value.reduce_min_dims(dims),
            Extremum::Maximum => value.reduce_max_dims(dims),
        }
        .reshape(output_shape)
        .map(|value| TensorValue::Storage(StorageValue::Int32(value)))
        .map_err(to_python_error),
    }
}

pub(super) fn arg(
    value: TensorValue,
    dim: usize,
    output_shape: Vec<usize>,
    maximum: bool,
) -> PyResult<TensorValue> {
    let indices = match value {
        TensorValue::Float(value) => value.arg_extreme(dim, maximum, false),
        TensorValue::Int(value) => value.arg_extreme(dim, maximum, false),
        TensorValue::Bool(_) => {
            return Err(PyTypeError::new_err(
                "argmax and argmin do not support bool Tensors",
            ));
        }
        TensorValue::Storage(StorageValue::Float16(value)) => {
            storage::half(value)?.arg_extreme(dim, maximum, false)
        }
        TensorValue::Storage(StorageValue::Int32(value)) => value.arg_extreme(dim, maximum, false),
    };
    indices
        .reshape(output_shape)
        .map(TensorValue::Int)
        .map_err(to_python_error)
}

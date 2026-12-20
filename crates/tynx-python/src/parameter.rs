//! Python parameter and buffer bindings backed by stable training slots.

use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::PyAny,
};
use tynx_core::DType;
use tynx_train::ParameterSlot;

use crate::{
    tensor::{PyTensor, ensure_half_device},
    to_python_error,
};

/// A trainable tensor with stable mutable identity.
#[pyclass(name = "Parameter", extends = PyTensor, frozen)]
pub(crate) struct PyParameter;

pub(crate) fn parameter_from_slot(
    py: Python<'_>,
    slot: ParameterSlot,
) -> PyResult<Py<PyParameter>> {
    Py::new(
        py,
        PyClassInitializer::from(PyTensor::from_parameter(slot)).add_subclass(PyParameter),
    )
}

#[pymethods]
impl PyParameter {
    #[new]
    #[pyo3(signature = (data, *, name=None))]
    fn new(data: &Bound<'_, PyAny>, name: Option<String>) -> PyResult<PyClassInitializer<Self>> {
        let value = PyTensor::tensor_from_python(data)?;
        // A float16 slot cannot be trainable; the Parameter still asks for gradients, which it
        // receives once converted to float32.
        let trainable = value.dtype() == DType::F32;
        let slot = ParameterSlot::new(name, value, trainable).map_err(to_python_error)?;
        Ok(
            PyClassInitializer::from(PyTensor::from_parameter_requiring_grad(slot, true))
                .add_subclass(Self),
        )
    }

    /// Optional stable state-dictionary name.
    #[getter]
    fn name(slf: PyRef<'_, Self>) -> Option<String> {
        slf.as_super().parameter_name()
    }
}

/// A non-trainable tensor with stable mutable identity.
#[pyclass(name = "Buffer", extends = PyTensor, frozen)]
pub(crate) struct PyBuffer;

pub(crate) fn buffer_from_slot(py: Python<'_>, slot: ParameterSlot) -> PyResult<Py<PyBuffer>> {
    Py::new(
        py,
        PyClassInitializer::from(PyTensor::from_parameter(slot)).add_subclass(PyBuffer),
    )
}

#[pymethods]
impl PyBuffer {
    #[new]
    #[pyo3(signature = (data, *, name=None))]
    fn new(data: &Bound<'_, PyAny>, name: Option<String>) -> PyResult<PyClassInitializer<Self>> {
        let value = PyTensor::tensor_from_python(data)?;
        let slot = ParameterSlot::new(name, value, false).map_err(to_python_error)?;
        Ok(PyClassInitializer::from(PyTensor::from_parameter(slot)).add_subclass(Self))
    }

    /// Optional stable state-dictionary name.
    #[getter]
    fn name(slf: PyRef<'_, Self>) -> Option<String> {
        slf.as_super().parameter_name()
    }
}

/// Convert floating-point Parameter and Buffer state in place, keeping every identity.
///
/// Every tensor is checked before any slot changes, so a refused conversion leaves all state as
/// it was. A Parameter that requests gradients becomes trainable again only in float32.
#[pyfunction(name = "_cast_state")]
pub(crate) fn cast_state_py(tensors: Vec<PyRef<'_, PyTensor>>, dtype: &str) -> PyResult<()> {
    let target = match dtype {
        "float32" => DType::F32,
        "float16" => DType::F16,
        other => {
            return Err(PyValueError::new_err(format!(
                "Module dtype conversion supports 'float32' or 'float16', got {other:?}"
            )));
        }
    };
    let mut planned: Vec<(ParameterSlot, bool)> = Vec::new();
    for tensor in &tensors {
        let slot = tensor.parameter_slot()?.ok_or_else(|| {
            PyTypeError::new_err("dtype conversion applies only to Parameter and Buffer state")
        })?;
        if slot.value().dtype() == target || planned.iter().any(|(seen, _)| seen == &slot) {
            continue;
        }
        // Both directions run a kernel that reads or writes float16.
        ensure_half_device(slot.contract().device())?;
        let trainable = target == DType::F32 && tensor.requests_gradients();
        planned.push((slot, trainable));
    }
    for (slot, trainable) in planned {
        let value = slot.value().cast(target);
        slot.rebind(value, trainable).map_err(to_python_error)?;
    }
    Ok(())
}

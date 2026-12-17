//! Narrow CPython embedding interfaces for trusted Rust integrations.

use pyo3::prelude::*;
use tynx_core::{DynInt, DynTensor};

use crate::tensor::PyTensor;

/// Transfer an existing Rust float tensor into an ordinary Python `tynx.Tensor`.
///
/// This is an ownership handoff for trusted Rust integrations. It does not clone, detach, move,
/// read back, cast, or otherwise transform the tensor. Consequently, device storage, autodiff
/// tape, and any external allocation retention carried by `tensor` remain attached to the Python
/// object and to Python operations derived from it.
///
/// A `float32` tensor becomes an ordinary Python tensor. A `float16` tensor keeps its storage and
/// reports `dtype == "float16"`: arithmetic, comparisons, float unary operations, reductions,
/// views, and matmul compute in `float16` with other `float16` tensors and Python scalars, on a
/// device with half-precision kernels. It never requires gradients or enters a captured graph;
/// mixing it with another dtype, and operations outside that set, raise `TypeError` until it is
/// converted explicitly with `cast("float32")`. Any other dtype raises `TypeError` instead of
/// being relabelled.
///
/// The tensor is consumed so one Rust value can be handed to Python only once. External device
/// validation and buffer adoption must already have happened in the backend-neutral Tynx API;
/// ordinary Python callers are intentionally not given an external-buffer constructor.
pub fn wrap_external_tensor(py: Python<'_>, tensor: DynTensor) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, PyTensor::from_external_float(tensor)?)?.into_any())
}

/// Transfer an existing Rust integer tensor into an ordinary Python `tynx.Tensor`.
///
/// Like [`wrap_external_tensor`], this is a retention-preserving ownership handoff. An `int64`
/// tensor becomes an ordinary Python tensor. An `int32` tensor keeps its storage and reports
/// `dtype == "int32"`: `+`, `-`, `*`, negation, `abs`, comparisons, `minimum`/`maximum`,
/// `where`, `min`/`max`/`argmin`/`argmax`, and views compute exactly in `int32` with other
/// `int32` tensors and Python integers in its range, and `sum` returns `int64`. A float scalar,
/// another dtype, or a floating-point operation raises `TypeError` until it is converted
/// explicitly with `cast("int64")` or `cast("float32")`; the latter rounds values beyond 2**24,
/// such as 16777217. Any other dtype raises `TypeError`. Integer tensors never require
/// gradients.
pub fn wrap_external_int_tensor(py: Python<'_>, tensor: DynInt) -> PyResult<Py<PyAny>> {
    Ok(Py::new(py, PyTensor::from_external_int(tensor)?)?.into_any())
}

/// Clone a Python `tynx.Tensor` as an off-tape float tensor for a trusted GPU copy.
///
/// This never reads or casts tensor data. It only removes autodiff metadata from a cloned handle
/// so an embedding can queue a same-device, same-dtype copy into externally owned writable
/// storage. The result keeps the tensor's `float32` or `float16` dtype; integer and bool tensors
/// raise `TypeError`.
pub fn external_copy_source(value: &Bound<'_, PyAny>) -> PyResult<DynTensor> {
    let tensor = value.extract::<PyRef<'_, PyTensor>>()?;
    Ok(tensor.detached_external_float("external GPU copy")?.inner())
}

/// Clone a Python `tynx.Tensor` as an integer tensor for a trusted same-dtype GPU copy.
///
/// The result keeps the tensor's `int64` or `int32` dtype without reading it, on the inference
/// backend; float and bool tensors raise `TypeError`.
pub fn external_int_copy_source(value: &Bound<'_, PyAny>) -> PyResult<DynInt> {
    let tensor = value.extract::<PyRef<'_, PyTensor>>()?;
    Ok(tensor.detached_external_int("external GPU copy")?.inner())
}

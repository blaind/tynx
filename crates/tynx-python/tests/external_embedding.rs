use std::sync::{Arc, Mutex, Weak};

use _tynx::{
    external_copy_source, external_int_copy_source, wrap_external_int_tensor, wrap_external_tensor,
};
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::PyDict,
};
use tynx_core::{
    AcquiredExternalTensorDescriptor, DType, DynInt, DynTensor, ExternalAccess, ExternalSubmission,
    ExternalTensorDescriptor, ExternalWgpuContext, Result, SubmissionToken, TensorData,
};

#[derive(Debug)]
struct AllocationOwner;

struct Submitted;

static PYTHON_TEST: Mutex<()> = Mutex::new(());

impl ExternalSubmission for Submitted {
    fn ensure_visible(&self) -> Result<()> {
        Ok(())
    }
}

fn noop_context() -> (ExternalWgpuContext, wgpu::Device, wgpu::Queue) {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::NOOP,
        backend_options: wgpu::BackendOptions {
            noop: wgpu::NoopBackendOptions {
                enable: true,
                ..Default::default()
            },
            ..Default::default()
        },
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter =
        pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .unwrap();
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
    let context =
        ExternalWgpuContext::from_wgpu_handles(instance, adapter, device.clone(), queue.clone())
            .unwrap();
    (context, device, queue)
}

/// Report that an executing test cannot run here and must return early.
///
/// The harness counts an early return as a pass, so `TYNX_REQUIRE_ACCELERATED=1`, which
/// `cargo xtask external-wgpu test` sets, turns every such skip into a failure.
fn skip(test: &str, reason: &str) {
    assert!(
        std::env::var_os("TYNX_REQUIRE_ACCELERATED").is_none_or(|value| value != "1"),
        "{test} cannot run: {reason}; TYNX_REQUIRE_ACCELERATED=1 requires it to"
    );
    eprintln!("SKIPPED {test}: {reason}");
}

fn executing_context_or_skip(
    test: &str,
) -> Option<(ExternalWgpuContext, wgpu::Device, wgpu::Queue)> {
    let context = executing_context();
    if context.is_none() {
        skip(test, "no executing WGPU adapter");
    }
    context
}

fn supports_f16_or_skip(context: &ExternalWgpuContext, test: &str) -> bool {
    let supported = context.supports_dtype(DType::F16);
    if !supported {
        skip(test, "the device has no SHADER_F16");
    }
    supported
}

fn executing_context() -> Option<(ExternalWgpuContext, wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        force_fallback_adapter: false,
        compatible_surface: None,
        ..Default::default()
    }))
    .ok()?;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("Tynx Python external embedding test"),
        required_features: adapter.features().difference(
            wgpu::Features::MAPPABLE_PRIMARY_BUFFERS | wgpu::Features::all_experimental_mask(),
        ),
        required_limits: adapter.limits(),
        memory_hints: wgpu::MemoryHints::MemoryUsage,
        trace: wgpu::Trace::Off,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
    }))
    .ok()?;
    let context =
        ExternalWgpuContext::from_wgpu_handles(instance, adapter, device.clone(), queue.clone())
            .ok()?;
    Some((context, device, queue))
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

fn descriptor(
    context: &ExternalWgpuContext,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (
    tynx_core::AcquiredExternalTensorDescriptor,
    Weak<AllocationOwner>,
) {
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Tynx Python external tensor"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, &f32_bytes(&[1.0, 2.0, 3.0, 4.0]));
    let owner = Arc::new(AllocationOwner);
    let owner_weak = Arc::downgrade(&owner);
    let lease = context.lease_buffer(buffer, owner).unwrap();
    let capability = context.capability();
    let descriptor = ExternalTensorDescriptor::new(
        capability.clone(),
        lease,
        0,
        16,
        vec![4],
        DType::F32,
        vec![1],
        ExternalAccess::ReadOnly,
        SubmissionToken::new(capability.clone(), Submitted),
    )
    .validate_read_only_dense(&capability)
    .unwrap()
    .acquire()
    .unwrap();
    (descriptor, owner_weak)
}

#[test]
fn wraps_an_adopted_inference_tensor_without_changing_its_storage() {
    let _serial = PYTHON_TEST.lock().unwrap();
    Python::initialize();
    let (context, device, queue) = noop_context();
    let (descriptor, owner) = descriptor(&context, &device, &queue);
    let external = context.adopt_f32(descriptor).unwrap();

    let tensor = Python::attach(|py| -> PyResult<_> {
        let tensor = wrap_external_tensor(py, external)?;
        let value = tensor.bind(py);
        assert_eq!(value.get_type().name()?.extract::<String>()?, "Tensor");
        assert_eq!(value.getattr("shape")?.extract::<Vec<usize>>()?, [4]);
        assert_eq!(value.getattr("dtype")?.extract::<String>()?, "float32");
        Ok(tensor)
    })
    .unwrap();

    assert!(owner.upgrade().is_some());
    Python::attach(|_| drop(tensor));
    context.reclaim_unused_external_buffers().unwrap();
}

#[test]
fn executes_python_inference_over_an_adopted_tensor() {
    let _serial = PYTHON_TEST.lock().unwrap();
    Python::initialize();
    let Some((context, device, queue)) =
        executing_context_or_skip("Python external inference test")
    else {
        return;
    };
    let (descriptor, owner) = descriptor(&context, &device, &queue);
    let external = context.adopt_f32(descriptor).unwrap();

    let tensor = Python::attach(|py| -> PyResult<_> {
        let tensor = wrap_external_tensor(py, external)?;
        let value = tensor.bind(py);
        assert_eq!(
            value
                .call_method0("mean")?
                .call_method0("item")?
                .extract::<f64>()?,
            2.5
        );
        Ok(tensor)
    })
    .unwrap();

    assert!(owner.upgrade().is_some());
    Python::attach(|_| drop(tensor));
    context.reclaim_unused_external_buffers().unwrap();
    assert!(owner.upgrade().is_none());
}

#[test]
fn wraps_an_adopted_autodiff_tensor_as_a_python_constant() {
    let _serial = PYTHON_TEST.lock().unwrap();
    Python::initialize();
    let (context, device, queue) = noop_context();
    let (descriptor, owner) = descriptor(&context, &device, &queue);
    let external = context.adopt_f32_training(descriptor).unwrap();

    let tensor = Python::attach(|py| -> PyResult<_> {
        let tensor = wrap_external_tensor(py, external)?;
        let value = tensor.bind(py);
        assert_eq!(value.get_type().name()?.extract::<String>()?, "Tensor");
        assert_eq!(value.getattr("shape")?.extract::<Vec<usize>>()?, [4]);
        assert!(!value.getattr("requires_grad")?.extract::<bool>()?);
        Ok(tensor)
    })
    .unwrap();

    assert!(owner.upgrade().is_some());
    Python::attach(|_| drop(tensor));
    context.reclaim_unused_external_buffers().unwrap();
}

#[test]
fn pending_python_tensor_is_drop_only_after_context_retirement() {
    let _serial = PYTHON_TEST.lock().unwrap();
    Python::initialize();
    let (context, device, queue) = noop_context();
    let (descriptor, owner) = descriptor(&context, &device, &queue);
    let external = context.adopt_f32_training(descriptor).unwrap();
    let tensor = Python::attach(|py| wrap_external_tensor(py, external)).unwrap();

    context.retire();
    assert!(!context.capability().is_active());
    Python::attach(|py| {
        assert_eq!(
            tensor
                .bind(py)
                .getattr("shape")
                .unwrap()
                .extract::<Vec<usize>>()
                .unwrap(),
            [4]
        );
    });
    assert!(owner.upgrade().is_some());

    let rejected = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rejected retired-context allocation"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    assert!(
        context
            .lease_buffer(rejected, Arc::new(AllocationOwner))
            .unwrap_err()
            .to_string()
            .contains("generation is retired")
    );

    Python::attach(|_| drop(tensor));
    context.reclaim_unused_external_buffers().unwrap();
    assert!(
        owner.upgrade().is_none(),
        "retired external owner was not reclaimed after its Python tensor dropped"
    );
}

#[test]
fn backward_retains_an_external_input_after_its_python_wrapper_drops() {
    let _serial = PYTHON_TEST.lock().unwrap();
    Python::initialize();
    let Some((context, device, queue)) = executing_context_or_skip("Python external autodiff test")
    else {
        return;
    };
    let (descriptor, owner) = descriptor(&context, &device, &queue);
    let external = context.adopt_f32_training(descriptor).unwrap();

    let (input, parameter, loss) = Python::attach(|py| -> PyResult<_> {
        let input = wrap_external_tensor(py, external)?;
        let value = input.bind(py);
        let kwargs = PyDict::new(py);
        kwargs.set_item("device", value.getattr("device")?)?;
        kwargs.set_item("requires_grad", true)?;
        let parameter = value
            .get_type()
            .call((vec![2.0_f32; 4],), Some(&kwargs))?
            .unbind();
        let loss = value
            .call_method1("__mul__", (parameter.bind(py),))?
            .call_method0("mean")?
            .unbind();
        Ok((input, parameter, loss))
    })
    .unwrap();

    Python::attach(|_| drop(input));
    context.reclaim_unused_external_buffers().unwrap();
    assert!(
        owner.upgrade().is_some(),
        "the autodiff tape released the external allocation before backward"
    );

    Python::attach(|py| -> PyResult<()> {
        loss.bind(py).call_method0("backward")?;
        assert_eq!(
            parameter
                .bind(py)
                .getattr("grad")?
                .call_method0("tolist")?
                .extract::<Vec<f64>>()?,
            [0.25, 0.5, 0.75, 1.0]
        );
        Ok(())
    })
    .unwrap();

    Python::attach(|_| {
        drop(loss);
        drop(parameter);
    });
    context.reclaim_unused_external_buffers().unwrap();
    assert!(owner.upgrade().is_none());
}

/// Half-precision bit patterns of 0.5, -1.0, 0.25 and -0.125.
const F16_VALUES: [u16; 4] = [0x3800, 0xBC00, 0x3400, 0xB000];

fn typed_descriptor(
    context: &ExternalWgpuContext,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bytes: &[u8],
    dtype: DType,
    shape: Vec<usize>,
    access: ExternalAccess,
) -> (AcquiredExternalTensorDescriptor, Weak<AllocationOwner>) {
    let length = u64::try_from(bytes.len()).unwrap();
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Tynx Python typed external tensor"),
        size: length.next_multiple_of(4),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut contents = bytes.to_vec();
    contents.resize(usize::try_from(buffer.size()).unwrap(), 0xA5);
    queue.write_buffer(&buffer, 0, &contents);
    let owner = Arc::new(AllocationOwner);
    let owner_weak = Arc::downgrade(&owner);
    let lease = context.lease_buffer(buffer, owner).unwrap();
    let capability = context.capability();
    let strides = (0..shape.len())
        .map(|axis| shape[axis + 1..].iter().product())
        .collect();
    let descriptor = ExternalTensorDescriptor::new(
        capability.clone(),
        lease,
        0,
        length,
        shape,
        dtype,
        strides,
        access,
        SubmissionToken::new(capability.clone(), Submitted),
    );
    let descriptor = match access {
        ExternalAccess::ReadOnly => descriptor.validate_read_only_dense(&capability),
        ExternalAccess::ReadWrite => descriptor.validate_read_write_dense(&capability),
    }
    .unwrap()
    .acquire()
    .unwrap();
    (descriptor, owner_weak)
}

fn f16_input(
    context: &ExternalWgpuContext,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    count: usize,
) -> (DynTensor, Weak<AllocationOwner>) {
    let bytes = F16_VALUES[..count]
        .iter()
        .flat_map(|bits| bits.to_ne_bytes())
        .collect::<Vec<_>>();
    let (descriptor, owner) = typed_descriptor(
        context,
        device,
        queue,
        &bytes,
        DType::F16,
        vec![count],
        ExternalAccess::ReadOnly,
    );
    (context.adopt_f16(descriptor).unwrap(), owner)
}

fn i32_input(
    context: &ExternalWgpuContext,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> (DynInt, Weak<AllocationOwner>) {
    let bytes = [-7_i32, 16_777_217]
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect::<Vec<_>>();
    let (descriptor, owner) = typed_descriptor(
        context,
        device,
        queue,
        &bytes,
        DType::I32,
        vec![2],
        ExternalAccess::ReadOnly,
    );
    (context.adopt_i32(descriptor).unwrap(), owner)
}

fn expect_error<E: pyo3::PyTypeInfo, T: std::fmt::Debug>(
    py: Python<'_>,
    result: PyResult<T>,
    message: &str,
) {
    let error = result.unwrap_err();
    assert!(error.is_instance_of::<E>(py), "{error}");
    assert!(error.to_string().contains(message), "{error}");
}

#[test]
fn wraps_f16_and_i32_adoptions_without_relabelling_them() {
    let _serial = PYTHON_TEST.lock().unwrap();
    Python::initialize();
    let Some((context, device, queue)) = executing_context_or_skip("Python typed external test")
    else {
        return;
    };
    if !supports_f16_or_skip(&context, "Python typed external test") {
        return;
    }
    // Three values: an odd count that ends halfway through a 32-bit word.
    let (normals, normals_owner) = f16_input(&context, &device, &queue, 3);
    let (labels, labels_owner) = i32_input(&context, &device, &queue);

    let derived = Python::attach(|py| -> PyResult<_> {
        let normals = wrap_external_tensor(py, normals)?;
        let normals = normals.bind(py);
        let labels = wrap_external_int_tensor(py, labels)?;
        let labels = labels.bind(py);
        let device_name = format!("{:?}", context.device());

        assert_eq!(normals.getattr("dtype")?.extract::<String>()?, "float16");
        assert_eq!(normals.getattr("shape")?.extract::<Vec<usize>>()?, [3]);
        assert_eq!(normals.getattr("device")?.str()?.to_string(), device_name);
        assert!(!normals.getattr("requires_grad")?.extract::<bool>()?);
        assert_eq!(
            normals.call_method0("tolist")?.extract::<Vec<f64>>()?,
            [0.5, -1.0, 0.25]
        );
        assert_eq!(labels.getattr("dtype")?.extract::<String>()?, "int32");
        assert_eq!(labels.getattr("shape")?.extract::<Vec<usize>>()?, [2]);
        assert_eq!(labels.getattr("device")?.str()?.to_string(), device_name);
        assert_eq!(
            labels.call_method0("tolist")?.extract::<Vec<i64>>()?,
            [-7, 16_777_217]
        );
        expect_error::<PyTypeError, _>(
            py,
            labels.call_method1("__getitem__", (pyo3::types::PySlice::new(py, 1, 2, 1),)),
            "does not support int32 Tensors",
        );

        // Explicit casts compute in the Python dtypes.
        let doubled = normals
            .call_method1("cast", ("float32",))?
            .call_method1("__mul__", (2.0,))?;
        assert_eq!(doubled.getattr("dtype")?.extract::<String>()?, "float32");
        assert_eq!(
            doubled.call_method0("tolist")?.extract::<Vec<f64>>()?,
            [1.0, -2.0, 0.5]
        );
        let widened = labels.call_method1("cast", ("int64",))?;
        assert_eq!(
            widened
                .call_method0("abs")?
                .call_method0("tolist")?
                .extract::<Vec<i64>>()?,
            [7, 16_777_217]
        );
        // 16777217 has no float32 representation, so this only holds for exact integers.
        assert_eq!(
            widened
                .call_method1("__eq__", (16_777_217,))?
                .call_method0("tolist")?
                .extract::<Vec<bool>>()?,
            [false, true]
        );
        assert_eq!(
            normals
                .call_method1("cast", ("float16",))?
                .getattr("dtype")?
                .extract::<String>()?,
            "float16"
        );

        // The PyTorch-style aliases are the same explicit casts.
        let floats = normals.call_method0("float")?;
        assert_eq!(floats.getattr("dtype")?.extract::<String>()?, "float32");
        assert_eq!(
            floats.call_method0("tolist")?.extract::<Vec<f64>>()?,
            [0.5, -1.0, 0.25]
        );
        let longs = labels.call_method0("long")?;
        assert_eq!(longs.getattr("dtype")?.extract::<String>()?, "int64");
        assert_eq!(
            longs.call_method0("tolist")?.extract::<Vec<i64>>()?,
            [-7, 16_777_217]
        );
        assert_eq!(
            normals
                .call_method0("bool")?
                .call_method0("tolist")?
                .extract::<Vec<bool>>()?,
            [true, true, true]
        );
        // int32 to float32 rounds what float32 cannot hold.
        assert_eq!(
            labels
                .call_method0("float")?
                .call_method0("tolist")?
                .extract::<Vec<f64>>()?,
            [-7.0, 16_777_216.0]
        );

        // Everything else is refused instead of running a mixed-dtype kernel.
        expect_error::<PyTypeError, _>(
            py,
            normals.call_method1("__mul__", (2.0,)),
            "convert it explicitly with .cast(\"float32\")",
        );
        expect_error::<PyTypeError, _>(
            py,
            normals.call_method1("__add__", (doubled.clone(),)),
            "float16",
        );
        expect_error::<PyTypeError, _>(py, normals.call_method0("sum"), "float16");
        expect_error::<PyTypeError, _>(
            py,
            labels.call_method1("__add__", (1,)),
            "convert it explicitly with .cast(\"int64\")",
        );
        expect_error::<PyTypeError, _>(
            py,
            labels.call_method1("__eq__", (labels.clone(),)),
            "int32",
        );
        expect_error::<PyTypeError, _>(py, labels.call_method1("reshape", (2, 1)), "int32");
        expect_error::<PyValueError, _>(
            py,
            normals.call_method1("cast", ("int32",)),
            "unsupported Tensor dtype",
        );
        expect_error::<PyTypeError, _>(
            py,
            external_int_copy_source(normals),
            "requires an int64 or int32 Tensor, got float16",
        );
        expect_error::<PyTypeError, _>(
            py,
            external_copy_source(labels),
            "requires a float32 or float16 Tensor, got int32",
        );

        // Same-dtype copy sources keep their storage dtype.
        assert_eq!(external_copy_source(normals)?.dtype(), DType::F16);
        assert_eq!(external_int_copy_source(labels)?.dtype(), DType::I32);

        if py.import("numpy").is_ok() {
            for (tensor, dtype) in [(normals, "float16"), (labels, "int32")] {
                let array = tensor.call_method0("numpy")?;
                assert_eq!(array.getattr("dtype")?.str()?.to_string(), dtype);
            }
        }

        Ok((
            normals.call_method0("detach")?.unbind(),
            labels.call_method0("detach")?.unbind(),
        ))
    })
    .unwrap();

    // The wrappers are gone, but detached views still reach the engine allocations.
    context.reclaim_unused_external_buffers().unwrap();
    assert!(normals_owner.upgrade().is_some());
    assert!(labels_owner.upgrade().is_some());
    Python::attach(|_| drop(derived));
    context.reclaim_unused_external_buffers().unwrap();
    assert!(normals_owner.upgrade().is_none());
    assert!(labels_owner.upgrade().is_none());
}

#[test]
fn refuses_dtypes_python_tensors_cannot_hold() {
    let _serial = PYTHON_TEST.lock().unwrap();
    Python::initialize();
    let Some((context, _, _)) = executing_context_or_skip("Python external dtype test") else {
        return;
    };
    let unsigned =
        DynInt::from_data(TensorData::new(vec![1_u32, 2], [2]), 1, &context.device()).unwrap();
    Python::attach(|py| {
        expect_error::<PyTypeError, _>(
            py,
            wrap_external_int_tensor(py, unsigned),
            "Python tensors cannot hold u32 integer storage; expected int64 or int32",
        );
    });
}

#[test]
fn copies_python_results_into_writable_f16_and_i32_adoptions() {
    let _serial = PYTHON_TEST.lock().unwrap();
    Python::initialize();
    let Some((context, device, queue)) =
        executing_context_or_skip("Python typed external reply test")
    else {
        return;
    };
    if !supports_f16_or_skip(&context, "Python typed external reply test") {
        return;
    }
    let (normals, _) = f16_input(&context, &device, &queue, 4);
    let (labels, _) = i32_input(&context, &device, &queue);
    let (f16_output, f16_owner) = typed_descriptor(
        &context,
        &device,
        &queue,
        &[0; 8],
        DType::F16,
        vec![4],
        ExternalAccess::ReadWrite,
    );
    let f16_output = context.adopt_f16_write(f16_output).unwrap();
    let (passthrough, _) = typed_descriptor(
        &context,
        &device,
        &queue,
        &[0; 6],
        DType::F16,
        vec![3],
        ExternalAccess::ReadWrite,
    );
    assert!(
        context
            .adopt_f16_write(passthrough)
            .unwrap_err()
            .to_string()
            .contains("requires a view of whole 32-bit words, got 6 bytes")
    );
    let (i32_output, i32_owner) = typed_descriptor(
        &context,
        &device,
        &queue,
        &[0; 8],
        DType::I32,
        vec![2],
        ExternalAccess::ReadWrite,
    );
    let i32_output = context.adopt_i32_write(i32_output).unwrap();

    let (scaled, shifted) = Python::attach(|py| -> PyResult<_> {
        let normals = wrap_external_tensor(py, normals)?;
        let labels = wrap_external_int_tensor(py, labels)?;
        let scaled = normals
            .bind(py)
            .call_method1("cast", ("float32",))?
            .call_method1("__mul__", (-4.0,))?;
        let shifted = labels
            .bind(py)
            .call_method1("cast", ("int64",))?
            .call_method0("abs")?;
        Ok((
            external_copy_source(&scaled)?,
            external_int_copy_source(&shifted)?,
        ))
    })
    .unwrap();
    assert_eq!(scaled.dtype(), DType::F32);
    assert_eq!(shifted.dtype(), DType::I64);

    // A reply in another dtype is refused; the cast that makes it fit is the caller's.
    for error in [
        context
            .copy_f16_into(scaled.clone(), f16_output.clone())
            .unwrap_err(),
        context
            .copy_i32_into(shifted.clone(), i32_output.clone())
            .unwrap_err(),
    ] {
        assert!(
            error.to_string().contains("cast the source explicitly"),
            "{error}"
        );
    }
    context
        .copy_f16_into(scaled.cast(DType::F16), f16_output.clone())
        .unwrap();
    context
        .copy_i32_into(shifted.cast(DType::I32), i32_output.clone())
        .unwrap();
    assert_eq!(
        f16_output.into_data().iter::<f32>().collect::<Vec<_>>(),
        [-2.0, 4.0, -1.0, 0.5]
    );
    assert_eq!(
        i32_output.into_data().iter::<i64>().collect::<Vec<_>>(),
        [7, 16_777_217]
    );

    context.reclaim_unused_external_buffers().unwrap();
    assert!(f16_owner.upgrade().is_none());
    assert!(i32_owner.upgrade().is_none());
}

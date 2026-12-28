use std::sync::{Arc, Mutex, Weak};

use _tynx::{
    external_copy_source, external_int_copy_source, init_module, wrap_external_int_tensor,
    wrap_external_tensor,
};
use burn::tensor::Tensor;
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyDict, PySlice},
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
    executing_context_within(None)
}

/// `memory` is the part of the card that the device may use, in percent. The driver counts only
/// this process, so nobody else misses it.
fn executing_context_within(
    memory: Option<u8>,
) -> Option<(ExternalWgpuContext, wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
        memory_budget_thresholds: wgpu::MemoryBudgetThresholds {
            for_resource_creation: memory,
            for_device_loss: None,
        },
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
        assert_eq!(
            labels
                .call_method1("__getitem__", (PySlice::new(py, 1, 2, 1),))?
                .call_method0("tolist")?
                .extract::<Vec<i64>>()?,
            [16_777_217]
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

        // Same-dtype operations compute in the storage dtype, including the odd-length view.
        let scaled = normals.call_method1("__mul__", (2.0,))?;
        assert_eq!(scaled.getattr("dtype")?.extract::<String>()?, "float16");
        assert_eq!(
            scaled.call_method0("tolist")?.extract::<Vec<f64>>()?,
            [1.0, -2.0, 0.5]
        );
        let shifted = labels.call_method1("__add__", (1,))?;
        assert_eq!(shifted.getattr("dtype")?.extract::<String>()?, "int32");
        assert_eq!(
            shifted.call_method0("tolist")?.extract::<Vec<i64>>()?,
            [-6, 16_777_218]
        );
        // Mixing dtypes is refused before Burn, which panics on such a kernel.
        expect_error::<PyTypeError, _>(
            py,
            normals.call_method1("__add__", (doubled.clone(),)),
            "Tensor addition cannot mix float16 and float32 Tensors; convert explicitly with \
             .cast(\"float32\")",
        );
        expect_error::<PyTypeError, _>(
            py,
            labels.call_method1("__eq__", (widened.clone(),)),
            "cannot mix int32 and int64 Tensors; convert explicitly with .cast(\"int64\")",
        );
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

/// Import the same-dtype checks over the public `tynx` package from this checkout.
///
/// The package binds this binary's native module, so `tynx.Tensor` is the class the wrappers
/// create rather than one from an installed extension.
fn compute_checks(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let sys = py.import("sys")?;
    let modules = sys.getattr("modules")?;
    if !modules.contains("tynx._tynx")? {
        let native = PyModule::new(py, "tynx._tynx")?;
        init_module(&native)?;
        modules.set_item("tynx._tynx", native)?;
        let path = sys.getattr("path")?;
        for directory in ["tests", "python"] {
            let directory = format!("{}/{directory}", env!("CARGO_MANIFEST_DIR"));
            path.call_method1("insert", (0, directory))?;
        }
    }
    let package = py
        .import("tynx")?
        .getattr("__file__")?
        .extract::<String>()?;
    assert!(package.starts_with(env!("CARGO_MANIFEST_DIR")), "{package}");
    py.import("external_compute")
}

/// Unwrap a Python check, printing its traceback first.
fn checked<T>(py: Python<'_>, result: PyResult<T>) -> T {
    result.unwrap_or_else(|error| {
        error.display(py);
        panic!("Python checks failed: {error}");
    })
}

/// Encode a value that float16 represents exactly.
fn f16_bits(value: f32) -> u16 {
    if value == 0.0 {
        return 0;
    }
    let bits = value.to_bits();
    let exponent = i64::from((bits >> 23) & 0xff) - 127 + 15;
    assert!(
        (1..31).contains(&exponent) && bits & 0x1fff == 0,
        "{value} is not an exact float16"
    );
    let exponent = u32::try_from(exponent).unwrap();
    u16::try_from(((bits >> 16) & 0x8000) | (exponent << 10) | ((bits >> 13) & 0x3ff)).unwrap()
}

fn adopt_f16_values(
    context: &ExternalWgpuContext,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    values: &[f32],
    shape: Vec<usize>,
) -> DynTensor {
    let bytes = values
        .iter()
        .flat_map(|value| f16_bits(*value).to_ne_bytes())
        .collect::<Vec<_>>();
    let (descriptor, _) = typed_descriptor(
        context,
        device,
        queue,
        &bytes,
        DType::F16,
        shape,
        ExternalAccess::ReadOnly,
    );
    context.adopt_f16(descriptor).unwrap()
}

fn adopt_i32_values(
    context: &ExternalWgpuContext,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    values: &[i32],
    shape: Vec<usize>,
) -> DynInt {
    let bytes = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect::<Vec<_>>();
    let (descriptor, _) = typed_descriptor(
        context,
        device,
        queue,
        &bytes,
        DType::I32,
        shape,
        ExternalAccess::ReadOnly,
    );
    context.adopt_i32(descriptor).unwrap()
}

fn run_same_dtype_checks(
    py: Python<'_>,
    context: &ExternalWgpuContext,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
) -> PyResult<()> {
    let checks = compute_checks(py)?;
    let floats = |name: &str| checks.getattr(name)?.extract::<Vec<Vec<f32>>>();
    let ints = |name: &str| checks.getattr(name)?.extract::<Vec<i32>>();
    let half = checks.getattr("HALF")?.extract::<Vec<f32>>()?;
    let half = adopt_f16_values(context, device, queue, &half, vec![half.len()]);
    let half = wrap_external_tensor(py, half)?.into_bound(py);
    let matrix = adopt_f16_values(
        context,
        device,
        queue,
        &floats("MATRIX")?.concat(),
        vec![2, 3],
    );
    let matrix = wrap_external_tensor(py, matrix)?.into_bound(py);
    let right = adopt_f16_values(
        context,
        device,
        queue,
        &floats("RIGHT")?.concat(),
        vec![3, 2],
    );
    let right = wrap_external_tensor(py, right)?.into_bound(py);
    let labels = ints("INTS")?;
    let labels = adopt_i32_values(context, device, queue, &labels, vec![labels.len()]);
    let labels = wrap_external_int_tensor(py, labels)?.into_bound(py);
    let more = ints("MORE_INTS")?;
    let more = adopt_i32_values(context, device, queue, &more, vec![more.len()]);
    let more = wrap_external_int_tensor(py, more)?.into_bound(py);
    let widened = half.call_method0("float")?;
    let widened_matrix = matrix.call_method0("float")?;
    let longs = labels.call_method0("long")?;

    checks.call_method1("check_float16", (&half, &matrix, &right))?;
    checks.call_method1("check_int32", (&labels, &more))?;
    checks.call_method1(
        "check_mixed_dtypes",
        (&half, &matrix, &widened, &widened_matrix, &labels, &longs),
    )?;
    checks.call_method1("check_capture", (&half, &labels, &widened))?;
    Ok(())
}

#[test]
fn computes_f16_and_i32_with_operands_of_their_own_dtype() {
    let _serial = PYTHON_TEST.lock().unwrap();
    Python::initialize();
    let Some((context, device, queue)) =
        executing_context_or_skip("Python same-dtype compute test")
    else {
        return;
    };
    if !supports_f16_or_skip(&context, "Python same-dtype compute test") {
        return;
    }
    Python::attach(|py| checked(py, run_same_dtype_checks(py, &context, &device, &queue)));
}

#[test]
fn refuses_f16_compute_on_a_device_without_half_precision_kernels() {
    let _serial = PYTHON_TEST.lock().unwrap();
    Python::initialize();
    let (context, _, _) = noop_context();
    assert!(!context.supports_dtype(DType::F16));
    // Adoption refuses float16 on this device, and Tynx keeps such numbers as float32 there, so
    // place the storage with Burn. Every check below must refuse before a kernel runs.
    let bytes = [0x3800_u16, 0xBC00]
        .iter()
        .flat_map(|bits| bits.to_ne_bytes())
        .collect::<Vec<_>>();
    let half = DynTensor::R1(Tensor::from_data(
        TensorData::from_bytes_vec(bytes, [2], DType::F16),
        (&context.device(), DType::F16),
    ));
    let floats = DynTensor::from_data(
        TensorData::new(vec![0.5_f32, -1.0], [2]),
        1,
        &context.device(),
    )
    .unwrap();
    Python::attach(|py| {
        checked(py, {
            compute_checks(py).and_then(|checks| {
                let half = wrap_external_tensor(py, half)?;
                let floats = wrap_external_tensor(py, floats)?;
                checks.call_method1("check_float16_refused", (half, floats))?;
                Ok(())
            })
        });
    });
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

#[test]
fn numpy_raises_for_a_tensor_that_the_device_had_no_memory_for() {
    let _serial = PYTHON_TEST.lock().unwrap();
    Python::initialize();
    let test = "Python full device test";
    let Some((context, device, _queue)) = executing_context_within(Some(2)) else {
        return skip(test, "no executing WGPU adapter");
    };
    // An engine logs such an error and goes on. Without a handler wgpu would panic.
    device.on_uncaptured_error(Arc::new(|error: wgpu::Error| eprintln!("{error}")));
    // What small things need later, such as the arguments of a kernel.
    let spare = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 64 << 20,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let ones = DynTensor::full(&[2048, 2048], 1.0, &context.device(), DType::F32).unwrap();

    let is_full = Python::attach(|py| {
        let checks = checked(py, compute_checks(py));
        let ones = wrap_external_tensor(py, ones).unwrap();
        let kept = checked(py, checks.call_method1("fill_a_small_device", (ones,)));
        if kept.is_none() {
            return false;
        }
        spare.destroy();
        let result = checks.call_method1("check_after_a_failed_allocation", (kept,));
        checked(py, result);
        true
    });

    if !is_full {
        skip(test, "the driver has no memory budget");
    }
}

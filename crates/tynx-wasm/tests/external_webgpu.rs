#![cfg(all(target_arch = "wasm32", feature = "external-wgpu"))]

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use tynx_core::{
    AcquiredExternalTensorDescriptor, DType, DynInt, DynTensor, ExternalAccess, ExternalSubmission,
    ExternalTensorDescriptor, ExternalWgpuContext, Result, SubmissionToken, TensorData,
};
use wasm_bindgen::JsValue;
use wasm_bindgen_test::*;

wasm_bindgen_test_configure!(run_in_browser);

/// The engine's allocation owner, counting how often Tynx releases it.
struct Owner(Arc<AtomicUsize>);

impl Drop for Owner {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

struct Submitted;

impl ExternalSubmission for Submitted {
    fn ensure_visible(&self) -> Result<()> {
        Ok(())
    }
}

/// Fills every engine byte outside the adopted views.
const SENTINEL: u8 = 0xA5;

/// Half-precision bit patterns of signed unit normals and the values they hold.
const NORMALS: [(u16, f32); 7] = [
    (0x0000, 0.0),
    (0xBC00, -1.0),
    (0x3800, 0.5),
    (0xB400, -0.25),
    (0x39A8, 0.707_031_25),
    (0xB9A8, -0.707_031_25),
    (0x3C00, 1.0),
];

/// How the engine requests its WebGPU device.
struct Request {
    /// Ask for `timestamp-query` when the adapter offers it.
    timestamp_query: bool,
    /// Ask for WebGPU's default limits, as a typical host does, instead of the adapter's.
    default_limits: bool,
}

impl Request {
    const ADAPTER_LIMITS: Self = Self {
        timestamp_query: true,
        default_limits: false,
    };
}

struct Handles {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
}

/// Create an engine device the way a WebGPU host would, with half precision if offered.
async fn engine_device(request: Request) -> Handles {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::BROWSER_WEBGPU,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions::default())
        .await
        .expect("browser WebGPU adapter");
    let info = adapter.get_info();
    let mut wanted = wgpu::Features::SHADER_F16;
    if request.timestamp_query {
        wanted |= wgpu::Features::TIMESTAMP_QUERY;
    }
    let features = adapter.features() & wanted;
    console_log!(
        "WebGPU adapter: {:?} vendor {:#x} device {:#x} ({:?}, {:?}), driver {:?}; requesting \
         shader-f16 {}, timestamp-query {}, {} limits",
        info.name,
        info.vendor,
        info.device,
        info.backend,
        info.device_type,
        info.driver,
        features.contains(wgpu::Features::SHADER_F16),
        features.contains(wgpu::Features::TIMESTAMP_QUERY),
        if request.default_limits {
            "default"
        } else {
            "adapter"
        }
    );
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("Tynx external WebGPU engine"),
            required_features: features,
            required_limits: if request.default_limits {
                wgpu::Limits::default()
            } else {
                adapter.limits()
            },
            ..Default::default()
        })
        .await
        .expect("browser WebGPU device");
    Handles {
        instance,
        adapter,
        device,
        queue,
    }
}

struct Engine {
    context: ExternalWgpuContext,
    device: wgpu::Device,
    queue: wgpu::Queue,
}

impl Engine {
    async fn new(request: Request) -> Self {
        let handles = engine_device(request).await;
        let context = ExternalWgpuContext::from_wgpu_handles(
            handles.instance,
            handles.adapter,
            handles.device.clone(),
            handles.queue.clone(),
        )
        .expect("register the engine device with Tynx");
        console_log!(
            "Tynx context: offset alignment {} bytes, binding limit {} bytes",
            context.offset_alignment(),
            context.max_binding_bytes()
        );
        Self {
            context,
            device: handles.device,
            queue: handles.queue,
        }
    }

    /// An engine-owned storage buffer holding exactly `contents`.
    fn buffer(&self, contents: &[u8]) -> wgpu::Buffer {
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tynx external WebGPU input"),
            size: u64::try_from(contents.len()).unwrap(),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buffer, 0, contents);
        buffer
    }

    /// Describe a dense view of `buffer` and lease it to `owner`.
    fn descriptor(
        &self,
        buffer: &wgpu::Buffer,
        view: (u64, u64),
        dtype: DType,
        shape: Vec<usize>,
        access: ExternalAccess,
        owner: Owner,
    ) -> AcquiredExternalTensorDescriptor {
        let (offset, length) = view;
        let lease = self
            .context
            .lease_buffer(buffer.clone(), Arc::new(owner))
            .unwrap();
        let capability = self.context.capability();
        let strides = (0..shape.len())
            .map(|axis| shape[axis + 1..].iter().product())
            .collect();
        let descriptor = ExternalTensorDescriptor::new(
            capability.clone(),
            lease,
            offset,
            length,
            shape,
            dtype,
            strides,
            access,
            SubmissionToken::new(capability.clone(), Submitted),
        );
        match access {
            ExternalAccess::ReadOnly => descriptor.validate_read_only_dense(&capability),
            ExternalAccess::ReadWrite => descriptor.validate_read_write_dense(&capability),
        }
        .unwrap()
        .acquire()
        .unwrap()
    }

    /// Describe a read-only view of a new buffer holding `bytes`, then sentinel bytes up to a
    /// whole word.
    fn read_only(
        &self,
        bytes: &[u8],
        dtype: DType,
        shape: Vec<usize>,
    ) -> (AcquiredExternalTensorDescriptor, wgpu::Buffer, Vec<u8>) {
        let length = u64::try_from(bytes.len()).unwrap();
        let mut contents = bytes.to_vec();
        contents.resize(bytes.len().next_multiple_of(4), SENTINEL);
        let buffer = self.buffer(&contents);
        let descriptor = self.descriptor(
            &buffer,
            (0, length),
            dtype,
            shape,
            ExternalAccess::ReadOnly,
            Owner(Arc::default()),
        );
        (descriptor, buffer, contents)
    }

    /// Read the whole engine buffer through WebGPU, independently of Tynx.
    async fn read(&self, buffer: &wgpu::Buffer) -> Vec<u8> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tynx external WebGPU readback"),
            size: buffer.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
        self.queue.submit([encoder.finish()]);
        let mut resolve = None;
        let mapped = js_sys::Promise::new(&mut |resolve_mapped, _| resolve = Some(resolve_mapped));
        let resolve = resolve.unwrap();
        staging.map_async(wgpu::MapMode::Read, .., move |result| {
            result.expect("map the engine readback");
            resolve.call0(&JsValue::NULL).unwrap();
        });
        wasm_bindgen_futures::JsFuture::from(mapped).await.unwrap();
        let bytes = staging.get_mapped_range(..).unwrap().to_vec();
        staging.unmap();
        bytes
    }
}

fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

async fn floats(tensor: DynTensor) -> Vec<f32> {
    let data = match tensor {
        DynTensor::R1(tensor) => tensor.into_data_async().await,
        DynTensor::R2(tensor) => tensor.into_data_async().await,
        DynTensor::R3(tensor) => tensor.into_data_async().await,
        DynTensor::R4(tensor) => tensor.into_data_async().await,
        DynTensor::R5(tensor) => tensor.into_data_async().await,
        DynTensor::R6(tensor) => tensor.into_data_async().await,
    };
    data.unwrap().iter::<f32>().collect()
}

async fn integers(tensor: DynInt) -> Vec<i64> {
    let data = match tensor {
        DynInt::R1(tensor) => tensor.into_data_async().await,
        DynInt::R2(tensor) => tensor.into_data_async().await,
        DynInt::R3(tensor) => tensor.into_data_async().await,
        DynInt::R4(tensor) => tensor.into_data_async().await,
        DynInt::R5(tensor) => tensor.into_data_async().await,
        DynInt::R6(tensor) => tensor.into_data_async().await,
    };
    data.unwrap().iter::<i64>().collect()
}

#[wasm_bindgen_test]
async fn refuses_an_engine_device_without_timestamp_query() {
    let handles = engine_device(Request {
        timestamp_query: false,
        default_limits: true,
    })
    .await;
    assert!(
        !handles
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
    );

    let error = ExternalWgpuContext::from_wgpu_handles(
        handles.instance,
        handles.adapter,
        handles.device,
        handles.queue,
    )
    .unwrap_err()
    .to_string();

    console_log!("device without timestamp-query refused: {error}");
    assert!(error.contains("timestamp-query"), "{error}");
}

#[wasm_bindgen_test]
async fn adopts_i32_webgpu_storage_exactly() {
    let engine = Engine::new(Request::ADAPTER_LIMITS).await;
    let values = [-7, 16_777_217, i32::MIN + 1];
    let (descriptor, buffer, contents) = engine.read_only(&i32_bytes(&values), DType::I32, vec![3]);
    let adopted = engine.context.adopt_i32(descriptor).unwrap();

    assert_eq!(adopted.dtype(), DType::I32);
    assert_eq!(
        integers(adopted.clone()).await,
        [-7, 16_777_217, i64::from(i32::MIN) + 1]
    );
    // 16777217 + 1 is exact only if the kernel never passes through f32.
    let next = adopted.add_scalar(1);
    assert_eq!(next.dtype(), DType::I32);
    assert_eq!(
        integers(next).await,
        [-6, 16_777_218, i64::from(i32::MIN) + 2]
    );
    assert_eq!(engine.read(&buffer).await, contents);
}

#[wasm_bindgen_test]
async fn adopts_odd_length_f16_webgpu_storage_or_refuses_it() {
    let engine = Engine::new(Request::ADAPTER_LIMITS).await;
    let bytes = NORMALS
        .iter()
        .flat_map(|(bits, _)| bits.to_ne_bytes())
        .collect::<Vec<_>>();
    let normals = NORMALS.map(|(_, value)| value);

    if !engine.context.supports_dtype(DType::F16) {
        let (descriptor, _, _) = engine.read_only(&bytes, DType::F16, vec![7]);
        let error = engine
            .context
            .adopt_f16(descriptor)
            .unwrap_err()
            .to_string();
        console_log!("browser F16: not run, adoption refused: {error}");
        assert!(error.contains("cannot bind f16 storage"), "{error}");
        return;
    }
    console_log!("browser F16: running on a device with shader-f16");

    // Seven halves end halfway through a word; the padding half holds the sentinel.
    let (descriptor, buffer, contents) = engine.read_only(&bytes, DType::F16, vec![7]);
    let adopted = engine.context.adopt_f16(descriptor).unwrap();
    assert_eq!(adopted.dtype(), DType::F16);
    assert_eq!(floats(adopted.clone()).await, normals);
    let doubled = adopted.clone().mul_scalar(2.0);
    assert_eq!(doubled.dtype(), DType::F16);
    assert_eq!(floats(doubled).await, normals.map(|value| value * 2.0));
    assert_eq!(floats(adopted.clone().sum_dims(&[0])).await, [0.25]);
    assert_eq!(
        floats(adopted.negated().cast(DType::F32)).await,
        normals.map(|value| -value)
    );
    assert_eq!(engine.read(&buffer).await, contents);

    // A single half: the smallest odd length.
    let (descriptor, buffer, contents) =
        engine.read_only(&0xB600_u16.to_ne_bytes(), DType::F16, vec![1]);
    let one = engine.context.adopt_f16(descriptor).unwrap();
    assert_eq!(floats(one.add_scalar(1.0)).await, [0.625]);
    assert_eq!(engine.read(&buffer).await, contents);
}

/// Adopt views at non-zero offsets of one engine buffer on a device with WebGPU's default limits,
/// and observe through WebGPU that Tynx reads and writes that buffer in place, never writes a
/// read-only view, and returns each owner exactly once.
#[wasm_bindgen_test]
async fn adopts_webgpu_storage_in_place_at_offsets_and_reclaims_it_once() {
    let engine = Engine::new(Request {
        timestamp_query: true,
        default_limits: true,
    })
    .await;
    let offset = engine.context.offset_alignment();
    let storage_alignment = u64::from(engine.device.limits().min_storage_buffer_offset_alignment);
    assert!(offset >= storage_alignment && offset.is_multiple_of(storage_alignment));
    let input_at = usize::try_from(offset).unwrap();
    let output_at = 2 * input_at;
    let mut contents = vec![SENTINEL; 3 * input_at];
    let buffer = engine.buffer(&contents);
    let input_releases = Arc::new(AtomicUsize::new(0));
    let output_releases = Arc::new(AtomicUsize::new(0));

    // Read-only input at one offset.
    let frame = [-7, 16_777_217, i32::MIN + 1, 42];
    engine
        .queue
        .write_buffer(&buffer, offset, &i32_bytes(&frame));
    contents[input_at..input_at + 16].copy_from_slice(&i32_bytes(&frame));
    let input = engine
        .context
        .adopt_i32(engine.descriptor(
            &buffer,
            (offset, 16),
            DType::I32,
            vec![4],
            ExternalAccess::ReadOnly,
            Owner(input_releases.clone()),
        ))
        .unwrap();
    assert_eq!(integers(input.clone()).await, frame.map(i64::from));

    // The tensor aliases the engine's storage: a write by the engine is what Tynx reads next.
    let next_frame = [1, -2, 3, 16_777_219];
    engine
        .queue
        .write_buffer(&buffer, offset, &i32_bytes(&next_frame));
    contents[input_at..input_at + 16].copy_from_slice(&i32_bytes(&next_frame));
    assert_eq!(integers(input.clone()).await, next_frame.map(i64::from));

    // Operations that consume the last handle leave the read-only view unchanged.
    let view = input.clone().reshape(vec![2, 2]).unwrap();
    assert_eq!(
        integers(input.add_scalar(1).mul_scalar(2)).await,
        next_frame.map(|value| (i64::from(value) + 1) * 2)
    );
    assert_eq!(engine.read(&buffer).await, contents);

    // Writable output at another offset: an external copy writes the engine buffer in place.
    let output = engine
        .context
        .adopt_i32_write(engine.descriptor(
            &buffer,
            (2 * offset, 16),
            DType::I32,
            vec![4],
            ExternalAccess::ReadWrite,
            Owner(output_releases.clone()),
        ))
        .unwrap();
    let reply = [5, -6, 16_777_219, i32::MIN];
    let source = DynInt::from_data(
        TensorData::new(reply.to_vec(), [4]),
        1,
        &engine.context.device(),
    )
    .unwrap();
    engine
        .context
        .copy_i32_into(source, output.clone())
        .unwrap();
    // Reading the destination flushes the queued copy before the engine reads its buffer.
    assert_eq!(integers(output).await, reply.map(i64::from));
    contents[output_at..output_at + 16].copy_from_slice(&i32_bytes(&reply));
    assert_eq!(engine.read(&buffer).await, contents);

    // A derived view still reaches the input; the output is released.
    engine
        .context
        .reclaim_unused_external_buffers_async()
        .await
        .unwrap();
    assert_eq!(input_releases.load(Ordering::SeqCst), 0);
    assert_eq!(output_releases.load(Ordering::SeqCst), 1);

    assert_eq!(integers(view).await, next_frame.map(i64::from));
    engine
        .context
        .reclaim_unused_external_buffers_async()
        .await
        .unwrap();
    assert_eq!(input_releases.load(Ordering::SeqCst), 1);
    engine
        .context
        .reclaim_unused_external_buffers_async()
        .await
        .unwrap();
    assert_eq!(input_releases.load(Ordering::SeqCst), 1);
    assert_eq!(output_releases.load(Ordering::SeqCst), 1);
    assert_eq!(engine.read(&buffer).await, contents);
}

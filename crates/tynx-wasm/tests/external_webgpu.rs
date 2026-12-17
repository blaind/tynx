#![cfg(all(target_arch = "wasm32", feature = "external-wgpu"))]

use std::sync::Arc;

use tynx_core::{
    AcquiredExternalTensorDescriptor, DType, DynInt, DynTensor, ExternalAccess, ExternalSubmission,
    ExternalTensorDescriptor, ExternalWgpuContext, Result, SubmissionToken,
};
use wasm_bindgen_test::*;

wasm_bindgen_test_configure!(run_in_browser);

struct Owner;

struct Submitted;

impl ExternalSubmission for Submitted {
    fn ensure_visible(&self) -> Result<()> {
        Ok(())
    }
}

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

struct Engine {
    context: ExternalWgpuContext,
    device: wgpu::Device,
    queue: wgpu::Queue,
}

impl Engine {
    /// Create the engine device the way a WebGPU host would, with half precision and timestamp
    /// queries if offered: CubeCL's autotune cannot time kernels on wasm without them.
    async fn new() -> Self {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::BROWSER_WEBGPU,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
            .expect("browser WebGPU adapter");
        let info = adapter.get_info();
        let features =
            adapter.features() & (wgpu::Features::SHADER_F16 | wgpu::Features::TIMESTAMP_QUERY);
        console_log!(
            "WebGPU adapter: {:?} vendor {:#x} device {:#x} ({:?}, {:?}), driver {:?}, shader-f16 {}, timestamp-query {}",
            info.name,
            info.vendor,
            info.device,
            info.backend,
            info.device_type,
            info.driver,
            features.contains(wgpu::Features::SHADER_F16),
            features.contains(wgpu::Features::TIMESTAMP_QUERY)
        );
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("Tynx external WebGPU engine"),
                required_features: features,
                required_limits: adapter.limits(),
                ..Default::default()
            })
            .await
            .expect("browser WebGPU device");
        let context = ExternalWgpuContext::from_wgpu_handles(
            instance,
            adapter,
            device.clone(),
            queue.clone(),
        )
        .expect("register the engine device with Tynx");
        Self {
            context,
            device,
            queue,
        }
    }

    /// Fill an engine-owned storage buffer and describe a dense view of its first `length` bytes.
    fn descriptor(
        &self,
        bytes: &[u8],
        dtype: DType,
        shape: Vec<usize>,
    ) -> AcquiredExternalTensorDescriptor {
        let length = u64::try_from(bytes.len()).unwrap();
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tynx external WebGPU input"),
            size: length.next_multiple_of(4),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut contents = bytes.to_vec();
        contents.resize(usize::try_from(buffer.size()).unwrap(), 0xA5);
        self.queue.write_buffer(&buffer, 0, &contents);
        let lease = self.context.lease_buffer(buffer, Arc::new(Owner)).unwrap();
        let capability = self.context.capability();
        let strides = (0..shape.len())
            .map(|axis| shape[axis + 1..].iter().product())
            .collect();
        ExternalTensorDescriptor::new(
            capability.clone(),
            lease,
            0,
            length,
            shape,
            dtype,
            strides,
            ExternalAccess::ReadOnly,
            SubmissionToken::new(capability.clone(), Submitted),
        )
        .validate_read_only_dense(&capability)
        .unwrap()
        .acquire()
        .unwrap()
    }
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
async fn adopts_i32_webgpu_storage_exactly() {
    let engine = Engine::new().await;
    let values = [-7, 16_777_217, i32::MIN + 1];
    let bytes = values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect::<Vec<_>>();
    let adopted = engine
        .context
        .adopt_i32(engine.descriptor(&bytes, DType::I32, vec![3]))
        .unwrap();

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
}

#[wasm_bindgen_test]
async fn adopts_odd_length_f16_webgpu_storage_or_refuses_it() {
    let engine = Engine::new().await;
    let bytes = NORMALS
        .iter()
        .flat_map(|(bits, _)| bits.to_ne_bytes())
        .collect::<Vec<_>>();
    let normals = NORMALS.map(|(_, value)| value);

    if !engine.context.supports_dtype(DType::F16) {
        let error = engine
            .context
            .adopt_f16(engine.descriptor(&bytes, DType::F16, vec![7]))
            .unwrap_err()
            .to_string();
        console_log!("F16 adoption refused: {error}");
        assert!(error.contains("cannot bind f16 storage"), "{error}");
        return;
    }

    // Seven halves end halfway through a word; the padding half holds a sentinel.
    let adopted = engine
        .context
        .adopt_f16(engine.descriptor(&bytes, DType::F16, vec![7]))
        .unwrap();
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

    // A single half: the smallest odd length.
    let one = engine
        .context
        .adopt_f16(engine.descriptor(&0xB600_u16.to_ne_bytes(), DType::F16, vec![1]))
        .unwrap();
    assert_eq!(floats(one.add_scalar(1.0)).await, [0.625]);
}

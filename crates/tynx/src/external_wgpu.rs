//! Zero-copy adoption of externally owned WGPU storage.

use std::{
    any::Any,
    fmt::{Debug, Formatter},
    sync::{Arc, Mutex, PoisonError},
};

#[cfg(feature = "training")]
use burn::backend::{Autodiff, AutodiffBackend};
use burn::{
    backend::wgpu::{CubeBackend, CubeTensor},
    prelude::{DeviceKind, Shape, Tensor},
};
use burn_fusion::{Fusion, FusionTensor, NoOp, get_client, stream::StreamId};
use burn_ir::{BackendIr, InitOperationIr, OperationIr};
use cubecl::{
    ir::{ElemType, FloatKind},
    server::Handle,
    wgpu::{
        AutoCompiler, RuntimeOptions, WgpuDevice, WgpuDeviceKind, WgpuResource, WgpuServer,
        WgpuSetup,
    },
};

use crate::{
    AcquiredExternalTensorDescriptor, Device, DeviceContextCapability, DynTensor,
    ExternalBufferLease, ExternalBufferUsage, Result, TynxError,
};

type FusedWgpu = Fusion<CubeBackend>;

/// Storage bindings are bound in whole 32-bit words.
const BINDING_WORD_BYTES: u64 = 4;

/// An engine-owned WGPU buffer paired with its logical allocation lease.
///
/// Cloning a [`wgpu::Buffer`] keeps the GPU object alive but does not stop an engine allocator
/// from recycling the logical slot. The private owner is therefore retained until CubeCL releases
/// every managed handle and queued binding that can access the buffer.
struct ExternalWgpuBuffer {
    buffer: wgpu::Buffer,
    _owner: Arc<dyn Any + Send + Sync>,
}

/// One extra CubeCL handle for every read-only registration that tensors may still reach.
///
/// Burn reuses an input allocation for a kernel's output once nothing else holds its handle.
/// For an adopted read-only buffer that would write into engine storage, so the context holds
/// one more handle until every tensor derived from the registration is gone.
#[derive(Clone, Default)]
struct ReadOnlyPins {
    handles: Arc<Mutex<Vec<Handle>>>,
}

impl ReadOnlyPins {
    fn pin(&self, handle: &Handle) {
        self.handles
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(handle.clone());
    }

    /// Drop the pins whose registration no tensor holds any longer.
    ///
    /// A registration reports itself mutable once only the memory pool and this pin hold it.
    fn release_unused(&self) {
        self.handles
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|handle| !handle.can_mut());
    }

    fn len(&self) -> usize {
        self.handles
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }
}

impl Debug for ReadOnlyPins {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ReadOnlyPins")
            .field("pinned", &self.len())
            .finish()
    }
}

/// Whether an adoption may write into the external buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Adoption {
    ReadOnly,
    Writable,
}

macro_rules! copy_rank_f32 {
    ($source:expr, $destination:expr) => {{
        let source = $source
            .try_into_primitive::<FusedWgpu>()
            .map_err(|error| external_error(format!("invalid external copy source: {error:?}")))?;
        let destination = $destination
            .try_into_primitive::<FusedWgpu>()
            .map_err(|error| {
                external_error(format!("invalid external copy destination: {error:?}"))
            })?;
        let source_client = source.client.clone();
        let source = source_client.resolve_tensor_float::<CubeBackend>(source);
        let destination_client = destination.client.clone();
        let destination = destination_client.resolve_tensor_float::<CubeBackend>(destination);
        let client = source.client.clone();
        cubecl::std::tensor::copy_into(
            &client,
            source.binding(),
            destination.binding(),
            ElemType::Float(FloatKind::F32),
        );
        Ok(())
    }};
}

macro_rules! copy_dyn_f32 {
    ($source:expr, $destination:expr) => {{
        match ($source, $destination) {
            (DynTensor::R1(source), DynTensor::R1(destination)) => {
                copy_rank_f32!(source, destination)
            }
            (DynTensor::R2(source), DynTensor::R2(destination)) => {
                copy_rank_f32!(source, destination)
            }
            (DynTensor::R3(source), DynTensor::R3(destination)) => {
                copy_rank_f32!(source, destination)
            }
            (DynTensor::R4(source), DynTensor::R4(destination)) => {
                copy_rank_f32!(source, destination)
            }
            (DynTensor::R5(source), DynTensor::R5(destination)) => {
                copy_rank_f32!(source, destination)
            }
            (DynTensor::R6(source), DynTensor::R6(destination)) => {
                copy_rank_f32!(source, destination)
            }
            _ => Err(external_error(
                "external copy requires source and destination to have the same rank",
            )),
        }
    }};
}

impl Debug for ExternalWgpuBuffer {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ExternalWgpuBuffer")
            .field("buffer", &self.buffer)
            .finish_non_exhaustive()
    }
}

/// A Tynx execution context initialized from an engine-owned WGPU device and queue.
///
/// The context capability must be cloned into every external buffer lease, tensor descriptor, and
/// producer submission token submitted to this context. Adoption registers a view of the original
/// WGPU buffer with CubeCL; it does not allocate a staging buffer or copy tensor data.
///
/// Kernels never write into a read-only adopted buffer, including when Burn would otherwise
/// reuse a dropped input for an output.
///
/// Adoption needs WGSL kernels. SPIR-V kernels address buffers by device address, which an
/// engine-allocated buffer does not carry, so a build that also enables Tynx's `vulkan` feature
/// rejects adoption on Vulkan adapters that run SPIR-V.
#[derive(Debug, Clone)]
pub struct ExternalWgpuContext {
    capability: DeviceContextCapability,
    runtime_device: WgpuDevice,
    device: Device,
    binding_alignment: u64,
    read_only_pins: ReadOnlyPins,
}

impl ExternalWgpuContext {
    /// Initialize the automatic compiler from an engine's exact WGPU handles.
    ///
    /// This is the integration-oriented convenience form of [`Self::from_wgpu_setup`]. It avoids
    /// requiring downstream engines to depend on CubeCL merely to construct its setup value.
    pub fn from_wgpu_handles(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
    ) -> Result<Self> {
        let backend = adapter.get_info().backend;
        Self::from_wgpu_setup(
            WgpuSetup {
                instance,
                adapter,
                device,
                queue,
                backend,
            },
            RuntimeOptions::default(),
        )
    }

    /// Initialize the automatic WGPU compiler on an existing engine device and queue.
    ///
    /// Create at most one Tynx context for each engine device generation. Other runtimes may use
    /// the same underlying device and queue through their own CubeCL runtime identities.
    pub fn from_wgpu_setup(setup: WgpuSetup, options: RuntimeOptions) -> Result<Self> {
        let storage_alignment =
            u64::from(setup.device.limits().min_storage_buffer_offset_alignment);
        let runtime_device = cubecl::wgpu::try_init_device(setup, options).map_err(|error| {
            external_error(format!(
                "CubeCL could not register the engine device: {error}"
            ))
        })?;
        // CubeCL registers external views at its own memory alignment, which can exceed the
        // storage offset alignment (it also honours the uniform one). Validation must use the
        // stricter of the two so a misaligned view never reaches registration.
        let binding_alignment = storage_alignment
            .max(
                runtime_client(&runtime_device)
                    .properties()
                    .memory
                    .alignment,
            )
            .max(BINDING_WORD_BYTES);
        let device = Device::wgpu(existing_device_kind(&runtime_device)?);
        Ok(Self {
            capability: DeviceContextCapability::new(),
            runtime_device,
            device,
            binding_alignment,
            read_only_pins: ReadOnlyPins::default(),
        })
    }

    /// Return the opaque identity required by descriptors targeting this context.
    pub fn capability(&self) -> DeviceContextCapability {
        self.capability.clone()
    }

    /// Retire this engine device/queue generation after device loss or runtime replacement.
    ///
    /// New leases, adoptions, and context-routed copies fail after retirement. Already adopted
    /// tensors cannot be cancelled or retroactively guarded, so they become drop-only: callers
    /// must not execute them or run their pending autodiff tapes. Drop every derived tensor and
    /// tape, then call [`Self::reclaim_unused_external_buffers`] or drop the old context.
    pub fn retire(&self) {
        self.capability.retire();
    }

    /// Return the inference device backed by the shared engine context.
    pub fn device(&self) -> Device {
        self.device.clone()
    }

    /// Return the byte-offset alignment that every adopted view must satisfy.
    ///
    /// This is the larger of the device's minimum storage-buffer offset alignment and the
    /// alignment CubeCL registers buffers at, and at least one 32-bit word. Leases created by
    /// [`Self::lease_buffer`] carry it, so descriptor validation rejects other offsets.
    pub fn offset_alignment(&self) -> u64 {
        self.binding_alignment
    }

    /// Bind an engine buffer and its logical allocation owner to this context.
    ///
    /// The returned lease derives its byte length, storage usage, and binding alignment from the
    /// actual WGPU objects. The owner can release an engine read lease from its `Drop`
    /// implementation; Tynx keeps it alive through asynchronous execution and autodiff.
    ///
    /// Adoption requires `STORAGE`, `COPY_SRC` and `COPY_DST` usage: kernels bind the buffer,
    /// reads copy out of it and writes copy into it. CubeCL refuses a buffer that lacks any of
    /// them when it is adopted.
    pub fn lease_buffer<R>(
        &self,
        buffer: wgpu::Buffer,
        owner: Arc<R>,
    ) -> Result<ExternalBufferLease>
    where
        R: Any + Send + Sync,
    {
        let byte_length = buffer.size();
        let usage = if buffer.usage().contains(wgpu::BufferUsages::STORAGE) {
            ExternalBufferUsage::Storage
        } else {
            ExternalBufferUsage::NonStorage
        };
        ExternalBufferLease::new(
            self.capability(),
            Arc::new(ExternalWgpuBuffer {
                buffer,
                _owner: owner,
            }),
            byte_length,
            self.offset_alignment(),
            usage,
        )
    }

    /// Return the autodiff device backed by the shared engine context.
    #[cfg(feature = "training")]
    pub fn training_device(&self) -> Device {
        self.device.clone().autodiff()
    }

    /// Release external allocations whose Tynx handles and queued bindings are no longer live.
    ///
    /// CubeCL deliberately keeps external registrations out of its reusable allocation pools.
    /// Calling this at an engine transaction boundary lets the external owner recycle completed
    /// slots without waiting for an unrelated later dispatch. This is the only context operation
    /// intentionally allowed after retirement. Live tensors and autodiff tapes remain retained.
    /// If the adapter is actually lost, synchronization may return a visible device error; the
    /// integration must still drop the old context after dropping its tensors and tapes.
    pub fn reclaim_unused_external_buffers(&self) -> Result<()> {
        // Complete queued bindings before asking CubeCL which external registrations are unused.
        // Cleaning first leaves the just-submitted binding live until an unrelated later cleanup.
        crate::synchronize(&self.device)?;
        // Synchronization also processed the drops of fused tensors, so a read-only registration
        // that no tensor reaches now holds only its pin.
        self.read_only_pins.release_unused();
        runtime_client(&self.runtime_device)
            .memory_cleanup()
            .map_err(|error| external_error(format!("CubeCL memory cleanup failed: {error}")))?;
        // Process the allocator release queued by cleanup so external owners observe reclamation
        // before this explicit transaction boundary returns.
        crate::synchronize(&self.device)
    }

    /// Adopt an acquired descriptor as a read-only inference tensor without copying.
    ///
    /// The adopted tensor never writes into the buffer.
    pub fn adopt_f32(&self, descriptor: AcquiredExternalTensorDescriptor) -> Result<DynTensor> {
        let (tensor, shape) = self.register(descriptor, Adoption::ReadOnly)?;
        into_dyn_inference::<FusedWgpu>(into_fusion(tensor, &shape), &shape)
    }

    /// Adopt a writable engine-owned f32 buffer.
    ///
    /// The returned tensor may be populated with eager in-place operations such as
    /// `Tensor.copy_`. Publication and downstream visibility remain the owner's
    /// responsibility; Tynx only retains the allocation through queued work.
    pub fn adopt_f32_write(
        &self,
        descriptor: AcquiredExternalTensorDescriptor,
    ) -> Result<DynTensor> {
        let (tensor, shape) = self.register(descriptor, Adoption::Writable)?;
        into_dyn_inference::<FusedWgpu>(into_fusion(tensor, &shape), &shape)
    }

    /// Copy one dense inference tensor into a writable adopted tensor on the shared GPU queue.
    ///
    /// Both tensors must be f32, have the same shape, and belong to this context's inference
    /// backend. This queues a device-to-device CubeCL copy; it never maps either allocation or
    /// stages through host memory. A training result should be detached and converted with
    /// [`DynTensor::inner`] before calling this method.
    pub fn copy_f32_into(&self, source: DynTensor, destination: DynTensor) -> Result<()> {
        self.ensure_active()?;
        if source.dims() != destination.dims() {
            return Err(external_error(format!(
                "external copy requires matching shapes, got {:?} and {:?}",
                source.dims(),
                destination.dims()
            )));
        }
        if source.dtype() != crate::DType::F32 || destination.dtype() != crate::DType::F32 {
            return Err(external_error(format!(
                "external copy requires f32 tensors, got {} and {}",
                source.dtype().name(),
                destination.dtype().name()
            )));
        }
        if source.device().inner() != self.device.clone().inner()
            || destination.device().inner() != self.device.clone().inner()
        {
            return Err(external_error(format!(
                "external copy tensors must use context device {:?}, got {:?} and {:?}",
                self.device,
                source.device(),
                destination.device()
            )));
        }

        copy_dyn_f32!(source, destination)
    }

    /// Adopt an acquired descriptor as a read-only tensor on the autodiff backend.
    ///
    /// The external input does not require its own gradient, but operations that combine it with
    /// trainable parameters are recorded normally.
    #[cfg(feature = "training")]
    pub fn adopt_f32_training(
        &self,
        descriptor: AcquiredExternalTensorDescriptor,
    ) -> Result<DynTensor> {
        let (tensor, shape) = self.register(descriptor, Adoption::ReadOnly)?;
        into_dyn_training::<FusedWgpu>(into_fusion(tensor, &shape), &shape)
    }

    /// Register a descriptor's buffer view, pinning it when the adoption is read-only.
    fn register(
        &self,
        descriptor: AcquiredExternalTensorDescriptor,
        adoption: Adoption,
    ) -> Result<(CubeTensor, Vec<usize>)> {
        self.ensure_context(&descriptor)?;
        self.read_only_pins.release_unused();
        let (tensor, handle, shape) = register_external(descriptor, &self.runtime_device)?;
        if adoption == Adoption::ReadOnly {
            self.read_only_pins.pin(&handle);
        }
        Ok((tensor, shape))
    }

    fn ensure_context(&self, descriptor: &AcquiredExternalTensorDescriptor) -> Result<()> {
        if !descriptor.belongs_to(&self.capability) {
            return Err(external_error(
                "external tensor was validated for a different WGPU context",
            ));
        }
        self.ensure_active()
    }

    fn ensure_active(&self) -> Result<()> {
        if !self.capability.is_active() {
            return Err(external_error(
                "external device/queue context generation is retired",
            ));
        }
        Ok(())
    }
}

fn runtime_client(device: &WgpuDevice) -> cubecl::client::Client {
    cubecl::Device::from(device.clone()).client()
}

fn existing_device_kind(device: &WgpuDevice) -> Result<DeviceKind> {
    match &device.kind {
        WgpuDeviceKind::Existing(id) => Ok(DeviceKind::Existing(*id)),
        other => Err(external_error(format!(
            "CubeCL external-device initialization returned unexpected device {other:?}"
        ))),
    }
}

fn register_external(
    descriptor: AcquiredExternalTensorDescriptor,
    device: &WgpuDevice,
) -> Result<(CubeTensor, Handle, Vec<usize>)> {
    let buffer = descriptor
        .buffer()
        .resource::<ExternalWgpuBuffer>()
        .ok_or_else(|| {
            external_error("external buffer was not created by ExternalWgpuContext::lease_buffer")
        })?;
    let shape = descriptor.shape().to_vec();
    let client = runtime_client(device);
    let resource = WgpuResource::from_external_buffer_with_retention(
        buffer.buffer.clone(),
        descriptor.offset_bytes(),
        descriptor.length_bytes(),
        Arc::new(descriptor.retain()),
    );
    let handle = client
        .register_external::<WgpuServer<AutoCompiler>>(resource)
        .map_err(|error| external_error(format!("CubeCL rejected external buffer: {error}")))?;
    let tensor = CubeTensor::new_contiguous(
        client,
        cubecl::Device::from(device.clone()),
        Shape::from(shape.clone()),
        handle.clone(),
        descriptor.dtype(),
    );
    Ok((tensor, handle, shape))
}

fn into_fusion(
    tensor: CubeTensor,
    shape: &[usize],
) -> FusionTensor<<CubeBackend as burn_fusion::FusionBackend>::FusionRuntime> {
    let device = tensor.device.clone();
    let dtype = tensor.dtype;
    let handle = <CubeBackend as BackendIr>::float_tensor_handle(tensor);
    let client = get_client::<CubeBackend>(&device);
    let descriptor = InitOperationIr::create(Shape::from(shape.to_vec()), dtype, || {
        client.register_tensor_handle(handle)
    });
    client
        .register(
            StreamId::current(),
            OperationIr::Init(descriptor),
            NoOp::<CubeBackend>::new(),
        )
        .remove(0)
}

fn into_dyn_inference<B>(tensor: B::FloatTensorPrimitive, shape: &[usize]) -> Result<DynTensor>
where
    B: burn::backend::Backend,
    burn::backend::DispatchTensor: burn::backend::DispatchKindConversion<B>,
{
    match shape.len() {
        1 => Ok(DynTensor::R1(Tensor::<1>::from_primitive::<B>(tensor))),
        2 => Ok(DynTensor::R2(Tensor::<2>::from_primitive::<B>(tensor))),
        3 => Ok(DynTensor::R3(Tensor::<3>::from_primitive::<B>(tensor))),
        4 => Ok(DynTensor::R4(Tensor::<4>::from_primitive::<B>(tensor))),
        5 => Ok(DynTensor::R5(Tensor::<5>::from_primitive::<B>(tensor))),
        6 => Ok(DynTensor::R6(Tensor::<6>::from_primitive::<B>(tensor))),
        rank => Err(TynxError::RankOverflow {
            rank,
            max: crate::MAX_RANK,
        }),
    }
}

#[cfg(feature = "training")]
fn into_dyn_training<B>(tensor: B::FloatTensorPrimitive, shape: &[usize]) -> Result<DynTensor>
where
    B: burn::backend::Backend,
    Autodiff<B>: burn::backend::Backend,
    burn::backend::DispatchTensor: burn::backend::DispatchKindConversion<Autodiff<B>>,
{
    let tensor = <Autodiff<B> as AutodiffBackend>::from_inner(tensor);
    match shape.len() {
        1 => Ok(DynTensor::R1(Tensor::<1>::from_primitive::<Autodiff<B>>(
            tensor,
        ))),
        2 => Ok(DynTensor::R2(Tensor::<2>::from_primitive::<Autodiff<B>>(
            tensor,
        ))),
        3 => Ok(DynTensor::R3(Tensor::<3>::from_primitive::<Autodiff<B>>(
            tensor,
        ))),
        4 => Ok(DynTensor::R4(Tensor::<4>::from_primitive::<Autodiff<B>>(
            tensor,
        ))),
        5 => Ok(DynTensor::R5(Tensor::<5>::from_primitive::<Autodiff<B>>(
            tensor,
        ))),
        6 => Ok(DynTensor::R6(Tensor::<6>::from_primitive::<Autodiff<B>>(
            tensor,
        ))),
        rank => Err(TynxError::RankOverflow {
            rank,
            max: crate::MAX_RANK,
        }),
    }
}

fn external_error(message: impl Into<String>) -> TynxError {
    TynxError::ExternalTensor(message.into())
}

#[cfg(all(test, feature = "wgpu"))]
mod tests {
    use std::sync::{
        Weak,
        atomic::{AtomicUsize, Ordering},
    };

    use burn::backend::Wgpu;

    use super::*;
    use crate::{
        DType, ExternalAccess, ExternalSubmission, ExternalTensorDescriptor, SubmissionToken,
    };

    #[derive(Debug)]
    struct Owner;

    #[derive(Debug)]
    struct RecyclingOwner {
        releases: Arc<AtomicUsize>,
    }

    impl Drop for RecyclingOwner {
        fn drop(&mut self) {
            self.releases.fetch_add(1, Ordering::SeqCst);
        }
    }

    struct Submission {
        calls: Arc<AtomicUsize>,
    }

    impl ExternalSubmission for Submission {
        fn ensure_visible(&self) -> Result<()> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    fn noop_setup() -> WgpuSetup {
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
        let backend = adapter.get_info().backend;
        WgpuSetup {
            instance,
            adapter,
            device,
            queue,
            backend,
        }
    }

    fn executing_setup() -> Option<WgpuSetup> {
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
            label: Some("Tynx external WGPU execution test"),
            required_features: adapter.features().difference(
                wgpu::Features::MAPPABLE_PRIMARY_BUFFERS | wgpu::Features::all_experimental_mask(),
            ),
            required_limits: adapter.limits(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .ok()?;
        let backend = adapter.get_info().backend;
        Some(WgpuSetup {
            instance,
            adapter,
            device,
            queue,
            backend,
        })
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect()
    }

    fn descriptor(
        context: &ExternalWgpuContext,
        buffer: wgpu::Buffer,
    ) -> (
        AcquiredExternalTensorDescriptor,
        wgpu::Buffer,
        Weak<Owner>,
        Arc<AtomicUsize>,
    ) {
        let owner = Arc::new(Owner);
        let owner_weak = Arc::downgrade(&owner);
        let lease = context.lease_buffer(buffer.clone(), owner).unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let capability = context.capability();
        let token = SubmissionToken::new(
            capability.clone(),
            Submission {
                calls: calls.clone(),
            },
        );
        let descriptor = ExternalTensorDescriptor::new(
            capability.clone(),
            lease,
            0,
            16,
            vec![4],
            DType::F32,
            vec![1],
            ExternalAccess::ReadOnly,
            token,
        )
        .validate_read_only_dense(&capability)
        .unwrap()
        .acquire()
        .unwrap();
        (descriptor, buffer, owner_weak, calls)
    }

    fn writable_descriptor(
        context: &ExternalWgpuContext,
        buffer: wgpu::Buffer,
    ) -> AcquiredExternalTensorDescriptor {
        let lease = context.lease_buffer(buffer, Arc::new(Owner)).unwrap();
        let capability = context.capability();
        ExternalTensorDescriptor::new(
            capability.clone(),
            lease,
            0,
            16,
            vec![4],
            DType::F32,
            vec![1],
            ExternalAccess::ReadWrite,
            SubmissionToken::new(
                capability.clone(),
                Submission {
                    calls: Arc::new(AtomicUsize::new(0)),
                },
            ),
        )
        .validate_read_write_dense(&capability)
        .unwrap()
        .acquire()
        .unwrap()
    }

    fn context_and_buffer() -> (ExternalWgpuContext, wgpu::Buffer) {
        context_and_buffer_with_usage(
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        )
    }

    fn context_and_buffer_with_usage(
        usage: wgpu::BufferUsages,
    ) -> (ExternalWgpuContext, wgpu::Buffer) {
        let setup = noop_setup();
        let buffer = setup.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tynx external adoption test"),
            size: 256,
            usage,
            mapped_at_creation: false,
        });
        (
            ExternalWgpuContext::from_wgpu_setup(setup, RuntimeOptions::default()).unwrap(),
            buffer,
        )
    }

    #[test]
    fn initializes_from_engine_wgpu_handles_without_exposing_cubecl_setup() {
        let setup = noop_setup();
        let context = ExternalWgpuContext::from_wgpu_handles(
            setup.instance,
            setup.adapter,
            setup.device,
            setup.queue,
        )
        .unwrap();

        assert!(context.capability().same_context(&context.capability()));
    }

    fn executing_context_and_buffer() -> Option<(ExternalWgpuContext, wgpu::Buffer, wgpu::Queue)> {
        let setup = executing_setup()?;
        let queue = setup.queue.clone();
        let buffer = setup.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tynx external execution test"),
            size: 256,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let context =
            ExternalWgpuContext::from_wgpu_setup(setup, RuntimeOptions::default()).unwrap();
        Some((context, buffer, queue))
    }

    #[test]
    fn adopts_the_original_buffer_and_retains_its_logical_owner() {
        let (context, buffer) = context_and_buffer();
        let (descriptor, buffer, owner, calls) = descriptor(&context, buffer);

        let adopted = context.adopt_f32(descriptor).unwrap();

        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(adopted.device(), context.device());
        assert!(owner.upgrade().is_some());
        let primitive = match adopted {
            DynTensor::R1(tensor) => tensor.try_into_primitive::<Wgpu>().unwrap(),
            _ => panic!("expected rank-1 external tensor"),
        };
        let client = primitive.client.clone();
        let primitive = client.resolve_tensor_float::<CubeBackend>(primitive);
        let resource = primitive
            .client
            .get_resource::<WgpuServer<AutoCompiler>>(primitive.handle.clone())
            .unwrap();
        assert_eq!(resource.resource().buffer, buffer);
        assert_eq!(resource.resource().offset, 0);
        assert_eq!(resource.resource().size, 16);
    }

    #[test]
    fn executes_a_reduction_over_the_original_buffer_contents() {
        let Some((context, buffer, queue)) = executing_context_and_buffer() else {
            eprintln!("skipping external WGPU execution test: no executing adapter");
            return;
        };
        queue.write_buffer(&buffer, 0, &f32_bytes(&[1.0, 2.0, 3.0, 4.0]));
        let (descriptor, _, owner, calls) = descriptor(&context, buffer);

        let mean = context
            .adopt_f32(descriptor)
            .unwrap()
            .mean_dims(&[0])
            .reshape(vec![1])
            .unwrap()
            .into_data()
            .iter::<f32>()
            .collect::<Vec<_>>();

        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(mean, [2.5]);
        context.reclaim_unused_external_buffers().unwrap();
        assert!(owner.upgrade().is_none());
    }

    #[test]
    fn copies_inference_results_into_writable_external_storage_without_host_staging() {
        let Some((context, buffer, _queue)) = executing_context_and_buffer() else {
            eprintln!("skipping external WGPU copy test: no executing adapter");
            return;
        };
        let destination = context
            .adopt_f32_write(writable_descriptor(&context, buffer))
            .unwrap();
        let source = DynTensor::from_data(
            crate::TensorData::new(vec![1.5_f32, -2.0, 3.25, 8.0], [4]),
            1,
            &context.device(),
        )
        .unwrap();

        context.copy_f32_into(source, destination.clone()).unwrap();
        let values = destination.into_data().iter::<f32>().collect::<Vec<_>>();

        assert_eq!(values, [1.5, -2.0, 3.25, 8.0]);
    }

    #[cfg(feature = "training")]
    #[test]
    fn adopts_external_inputs_on_the_autodiff_backend_without_requiring_input_gradients() {
        let (context, buffer) = context_and_buffer();
        let (descriptor, _, owner, _) = descriptor(&context, buffer);

        let adopted = context.adopt_f32_training(descriptor).unwrap();

        assert_eq!(adopted.device(), context.training_device());
        assert!(!adopted.is_require_grad());
        assert!(owner.upgrade().is_some());
        match adopted {
            DynTensor::R1(tensor) => {
                tensor.try_into_primitive::<Autodiff<Wgpu>>().unwrap();
            }
            _ => panic!("expected rank-1 external tensor"),
        }
    }

    #[cfg(feature = "training")]
    #[test]
    fn retains_the_engine_slot_through_external_forward_and_backward() {
        let Some((context, buffer, queue)) = executing_context_and_buffer() else {
            eprintln!("skipping external WGPU autodiff test: no executing adapter");
            return;
        };
        queue.write_buffer(&buffer, 0, &f32_bytes(&[1.0, 2.0, 3.0, 4.0]));

        let releases = Arc::new(AtomicUsize::new(0));
        let owner = Arc::new(RecyclingOwner {
            releases: releases.clone(),
        });
        let owner_weak = Arc::downgrade(&owner);
        let lease = context.lease_buffer(buffer, owner).unwrap();
        let capability = context.capability();
        let calls = Arc::new(AtomicUsize::new(0));
        let descriptor = ExternalTensorDescriptor::new(
            capability.clone(),
            lease,
            0,
            16,
            vec![4],
            DType::F32,
            vec![1],
            ExternalAccess::ReadOnly,
            SubmissionToken::new(
                capability.clone(),
                Submission {
                    calls: calls.clone(),
                },
            ),
        )
        .validate_read_only_dense(&capability)
        .unwrap()
        .acquire()
        .unwrap();

        let input = context.adopt_f32_training(descriptor).unwrap();
        let parameter = DynTensor::from_data(
            crate::TensorData::new(vec![2.0_f32, 2.0, 2.0, 2.0], [4]),
            1,
            &context.training_device(),
        )
        .unwrap()
        .require_grad();
        let loss = input
            .clone()
            .mul_broadcast(parameter.clone())
            .unwrap()
            .mean_dims(&[0])
            .reshape(vec![1])
            .unwrap();
        drop(input);

        assert!(owner_weak.upgrade().is_some());
        assert_eq!(releases.load(Ordering::SeqCst), 0);
        let gradients = loss.backward();
        crate::synchronize(&context.training_device()).unwrap();
        assert_eq!(
            parameter
                .grad(&gradients)
                .unwrap()
                .into_data()
                .iter::<f32>()
                .collect::<Vec<_>>(),
            [0.25, 0.5, 0.75, 1.0]
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(owner_weak.upgrade().is_some());
        assert_eq!(releases.load(Ordering::SeqCst), 0);

        drop(gradients);
        drop(loss);
        drop(parameter);
        context.reclaim_unused_external_buffers().unwrap();
        assert!(owner_weak.upgrade().is_none());
        assert_eq!(releases.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn rejects_a_descriptor_from_a_replaced_device_generation() {
        let (context, buffer) = context_and_buffer();
        let (descriptor, _, _, _) = descriptor(&context, buffer);
        let replacement =
            ExternalWgpuContext::from_wgpu_setup(noop_setup(), RuntimeOptions::default()).unwrap();

        let error = replacement.adopt_f32(descriptor).unwrap_err();

        assert!(
            error
                .to_string()
                .contains("validated for a different WGPU context")
        );
    }

    #[test]
    fn rejects_an_acquired_descriptor_after_the_context_is_retired() {
        let (context, buffer) = context_and_buffer();
        let (descriptor, _, _, calls) = descriptor(&context, buffer);

        context.retire();
        let error = context.adopt_f32(descriptor).unwrap_err();

        assert!(error.to_string().contains("generation is retired"));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn refuses_an_engine_buffer_without_copy_usages() {
        let (context, buffer) = context_and_buffer_with_usage(wgpu::BufferUsages::STORAGE);
        let (descriptor, _, owner, calls) = descriptor(&context, buffer);

        let error = context.adopt_f32(descriptor).unwrap_err().to_string();

        assert!(error.contains("CubeCL rejected external buffer"), "{error}");
        assert!(
            error.contains("lacks BufferUsages(COPY_SRC | COPY_DST)"),
            "{error}"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(owner.upgrade().is_none());
    }

    #[test]
    fn retired_context_reclaims_an_external_owner_only_after_tensor_drop() {
        let (context, buffer) = context_and_buffer();
        let (descriptor, _, owner, _) = descriptor(&context, buffer);
        let adopted = context.adopt_f32(descriptor).unwrap();

        context.retire();
        context.reclaim_unused_external_buffers().unwrap();
        assert!(
            owner.upgrade().is_some(),
            "cleanup reclaimed an external allocation still held by a retired tensor"
        );

        drop(adopted);
        context.reclaim_unused_external_buffers().unwrap();
        assert!(
            owner.upgrade().is_none(),
            "cleanup did not reclaim a dropped retired tensor"
        );
    }

    #[test]
    fn retired_context_rejects_external_copies() {
        let (context, buffer) = context_and_buffer();
        let destination = context
            .adopt_f32_write(writable_descriptor(&context, buffer))
            .unwrap();
        let source = DynTensor::from_data(
            crate::TensorData::new(vec![1.0_f32, 2.0, 3.0, 4.0], [4]),
            1,
            &context.device(),
        )
        .unwrap();

        context.retire();
        let error = context.copy_f32_into(source, destination).unwrap_err();

        assert!(error.to_string().contains("generation is retired"));
    }

    #[test]
    fn read_only_adoption_never_writes_into_engine_storage() {
        let Some((context, buffer, queue)) = executing_context_and_buffer() else {
            eprintln!("skipping external WGPU read-only test: no executing adapter");
            return;
        };
        queue.write_buffer(&buffer, 0, &f32_bytes(&[1.0, -2.0, 3.0, -4.0]));
        let (input, buffer, owner, _) = descriptor(&context, buffer);
        let adopted = context.adopt_f32(input).unwrap();

        // Each operation consumes the only handle to its input, which Burn would otherwise
        // reuse as the output allocation.
        let values = adopted
            .relu()
            .mul_scalar(3.0)
            .into_data()
            .iter::<f32>()
            .collect::<Vec<_>>();
        assert_eq!(values, [3.0, 0.0, 9.0, 0.0]);
        context.reclaim_unused_external_buffers().unwrap();
        assert!(owner.upgrade().is_none());
        assert_eq!(context.read_only_pins.len(), 0);

        let (reread, _, _, _) = descriptor(&context, buffer);
        let engine = context
            .adopt_f32(reread)
            .unwrap()
            .into_data()
            .iter::<f32>()
            .collect::<Vec<_>>();
        assert_eq!(engine, [1.0, -2.0, 3.0, -4.0]);
    }

    #[test]
    fn validates_offsets_at_the_alignment_cubecl_registers_with() {
        let Some(setup) = executing_setup() else {
            eprintln!("skipping external WGPU alignment test: no executing adapter");
            return;
        };
        let device = setup.device.clone();
        let storage_alignment = u64::from(device.limits().min_storage_buffer_offset_alignment);
        let context =
            ExternalWgpuContext::from_wgpu_setup(setup, RuntimeOptions::default()).unwrap();
        let cubecl_alignment = runtime_client(&context.runtime_device)
            .properties()
            .memory
            .alignment;
        let offset = context.offset_alignment();
        assert!(offset.is_multiple_of(cubecl_alignment));
        assert!(offset.is_multiple_of(storage_alignment));
        assert!(offset.is_multiple_of(4));
        if storage_alignment >= cubecl_alignment {
            return;
        }
        // An offset that only the storage limit allows fails validation, not registration.
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tynx misaligned external view"),
            size: offset + 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let owner = Arc::new(Owner);
        let owner_weak = Arc::downgrade(&owner);
        let lease = context.lease_buffer(buffer, owner).unwrap();
        let capability = context.capability();
        let error = ExternalTensorDescriptor::new(
            capability.clone(),
            lease,
            storage_alignment,
            16,
            vec![4],
            DType::F32,
            vec![1],
            ExternalAccess::ReadOnly,
            SubmissionToken::new(
                capability.clone(),
                Submission {
                    calls: Arc::new(AtomicUsize::new(0)),
                },
            ),
        )
        .validate_read_only_dense(&capability)
        .unwrap_err()
        .to_string();
        assert!(error.contains("is not aligned to"), "{error}");
        assert!(owner_weak.upgrade().is_none());
    }
}

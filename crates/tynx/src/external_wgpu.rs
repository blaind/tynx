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
    prelude::{DeviceKind, Int, Shape, Tensor},
};
use burn_fusion::{Fusion, FusionTensor, NoOp, get_client, stream::StreamId};
use burn_ir::{BackendIr, InitOperationIr, OperationIr};
use cubecl::{
    ir::{ElemType, FloatKind, IntKind},
    server::{Handle, ServerError},
    wgpu::{
        AutoCompiler, RuntimeOptions, WgpuDevice, WgpuDeviceKind, WgpuResource, WgpuServer,
        WgpuSetup,
    },
};
use cubecl_runtime::memory_management::{
    ManagedMemoryDescriptor, ManagedMemoryId, WeakMemoryBinding,
};

use crate::{
    AcquiredExternalTensorDescriptor, DType, Device, DeviceContextCapability, DynInt, DynTensor,
    ExternalAccess, ExternalBufferLease, ExternalBufferUsage, Result, TynxError,
};

type FusedWgpu = Fusion<CubeBackend>;

// Only CubeCL keeps operations from writing their outputs over adopted buffers: from fork commit
// 5fb24d94 on, no external handle is `can_mut`. That commit also added `is_external`, so naming it
// fails the build against an older fork, which a downstream `[patch.crates-io]` table can select.
const _: fn(&ManagedMemoryDescriptor) -> bool = ManagedMemoryDescriptor::is_external;

/// What the kernels on an engine device can use, which depends on the features it was created with.
#[derive(Clone, Copy)]
pub(crate) struct EngineFeatures {
    /// CubeCL derives its type support from the adapter, so Burn reports f16 for an engine device
    /// created without `SHADER_F16` even though its kernels cannot use half precision.
    pub(crate) f16: bool,
    pub(crate) subgroups: bool,
}

/// The features of every engine device a context registered.
static ENGINE_DEVICES: Mutex<Vec<(Device, EngineFeatures)>> = Mutex::new(Vec::new());

fn same_device(left: &Device, right: &Device) -> bool {
    left.clone().inner() == right.clone().inner()
}

fn register_engine_device(device: &Device, features: EngineFeatures) {
    let mut devices = ENGINE_DEVICES
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    devices.retain(|(known, _)| !same_device(known, device));
    devices.push((device.clone(), features));
}

/// The features of `device` if a context registered it.
pub(crate) fn engine_features(device: &Device) -> Option<EngineFeatures> {
    let devices = ENGINE_DEVICES
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    devices
        .iter()
        .find(|(known, _)| same_device(known, device))
        .map(|(_, features)| *features)
}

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

/// The registrations of this context that tensors may still reach, and how each was adopted.
///
/// Records hold no handle, so they keep nothing alive; CubeCL itself never lets an operation
/// reuse an external registration for its output. They tell external copies which registrations
/// were adopted for writing.
#[derive(Clone, Default)]
struct Registrations {
    records: Arc<Mutex<Vec<Registration>>>,
}

struct Registration {
    id: ManagedMemoryId,
    memory: WeakMemoryBinding,
    adoption: Adoption,
}

impl Registrations {
    fn record(&self, handle: &Handle, adoption: Adoption) {
        self.lock().push(Registration {
            id: handle.memory.descriptor().id,
            memory: handle.memory.clone().binding().downgrade(),
            adoption,
        });
    }

    /// Drop the records of registrations nothing but CubeCL's memory pool holds any longer.
    fn release_unused(&self) {
        self.lock()
            .retain(|registration| registration.memory.upgrade().is_some());
    }

    /// Return whether `handle` addresses memory of a live writable registration.
    fn is_writable(&self, handle: &Handle) -> bool {
        let id = handle.memory.descriptor().id;
        self.lock().iter().any(|registration| {
            registration.adoption == Adoption::Writable && registration.id == id
        })
    }

    fn len(&self) -> usize {
        self.lock().len()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<Registration>> {
        self.records.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Debug for Registrations {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Registrations")
            .field("live", &self.len())
            .finish()
    }
}

/// What [`ExternalWgpuContext::release_unused_external_buffers`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub enum ExternalBufferRelease {
    /// CubeCL handed back every adopted buffer that nothing held.
    ///
    /// The counts cover the context's CubeCL device. Tynx registers that device for the context
    /// alone, so they count its adoptions unless other code registers external buffers on it.
    Released {
        /// Registrations this call handed back to their owners.
        released: u64,
        /// Registrations still held, which a later call hands back once nothing holds them. A
        /// count that keeps growing means a program keeps tensors or tapes of its adoptions.
        remaining: u64,
    },
    /// Nothing was released, because a CubeCL stream on the device was recording a graph, which
    /// holds the buffers it records until it seals. Nothing went wrong: call again later, such as
    /// at the next transaction boundary.
    Deferred,
}

/// Whether an adoption may write into the external buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Adoption {
    ReadOnly,
    Writable,
}

macro_rules! copy_rank {
    ($context:expr, $source:expr, $destination:expr, $resolve:ident, $element:expr) => {{
        let source = $source
            .try_into_primitive::<FusedWgpu>()
            .map_err(|error| external_error(format!("invalid external copy source: {error:?}")))?;
        let destination = $destination
            .try_into_primitive::<FusedWgpu>()
            .map_err(|error| {
                external_error(format!("invalid external copy destination: {error:?}"))
            })?;
        let source_client = source.client.clone();
        let source = source_client.$resolve::<CubeBackend>(source);
        let destination_client = destination.client.clone();
        let destination = destination_client.$resolve::<CubeBackend>(destination);
        if !$context.registrations.is_writable(&destination.handle) {
            return Err(external_error(
                "external copy destination must be a tensor adopted for writing by this context",
            ));
        }
        let client = source.client.clone();
        let written = destination.handle.clone();
        cubecl::std::tensor::copy_into(&client, source.binding(), destination.binding(), $element);
        // CubeCL skips a copy whose source was never computed, and keeps the reason with the
        // destination. This asks for it without waiting for the device. Unlike a check it encodes
        // the queued copy first, which finds out whether there is memory for its arguments.
        client
            .get_resource::<WgpuServer<AutoCompiler>>(written)
            .map(drop)
            .map_err(|error| external_error(format!("nothing was copied: {error}")))
    }};
}

macro_rules! copy_dyn {
    ($context:expr, $kind:ident, $source:expr, $destination:expr, $resolve:ident, $element:expr) => {{
        match ($source, $destination) {
            ($kind::R1(source), $kind::R1(destination)) => {
                copy_rank!($context, source, destination, $resolve, $element)
            }
            ($kind::R2(source), $kind::R2(destination)) => {
                copy_rank!($context, source, destination, $resolve, $element)
            }
            ($kind::R3(source), $kind::R3(destination)) => {
                copy_rank!($context, source, destination, $resolve, $element)
            }
            ($kind::R4(source), $kind::R4(destination)) => {
                copy_rank!($context, source, destination, $resolve, $element)
            }
            ($kind::R5(source), $kind::R5(destination)) => {
                copy_rank!($context, source, destination, $resolve, $element)
            }
            ($kind::R6(source), $kind::R6(destination)) => {
                copy_rank!($context, source, destination, $resolve, $element)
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
/// Adoptions keep their element type: `F32` and `F16` storage become float tensors with that
/// dtype and `I32` storage becomes an integer tensor. Converting to another dtype is an explicit
/// cast that produces a new tensor.
///
/// Adoption needs WGSL kernels. SPIR-V kernels address buffers by device address, which an
/// engine-allocated buffer does not carry, so a build that also enables Tynx's `vulkan` feature
/// rejects adoption on Vulkan adapters that run SPIR-V.
///
/// # Contract
///
/// - **Dtypes.** `F32` and `I32` storage are always accepted and `F16` storage where
///   [`Self::supports_dtype`] allows it. Each entry point refuses a descriptor of another dtype
///   before registering anything.
/// - **Writes.** Kernels never write into an adopted buffer, whether it was adopted read-only or
///   for writing, including when Burn would otherwise reuse a consumed input for an output:
///   CubeCL never offers external storage for in-place writes, so operations return new tensors.
///   Only `copy_*_into` writes engine storage, and only into a tensor adopted for writing by this
///   context from a descriptor validated for `ReadWrite` access.
/// - **Offsets and bindings.** Every view starts at a multiple of [`Self::offset_alignment`] and
///   binds its logical length rounded up to whole 32-bit words. The rounded binding must lie
///   inside the buffer and fit [`Self::max_binding_bytes`]; adoption refuses it otherwise.
/// - **Release.** Adopted buffers return to their owners once no tensor reaches them, at
///   [`Self::release_unused_external_buffers`], which does not wait for the device and hands a
///   buffer back once Tynx's work on it was *submitted*, or at
///   [`Self::reclaim_unused_external_buffers`] (asynchronous on wasm), which waits until that
///   work has *finished*.
/// - **WebGPU.** On wasm the engine device needs `timestamp-query`; see [`Self::from_wgpu_setup`].
#[derive(Debug, Clone)]
pub struct ExternalWgpuContext {
    capability: DeviceContextCapability,
    runtime_device: WgpuDevice,
    device: Device,
    binding_alignment: u64,
    max_binding_bytes: u64,
    supports_f16: bool,
    registrations: Registrations,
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
    ///
    /// On wasm the device must have been created with WebGPU's optional `timestamp-query`
    /// feature ([`wgpu::Features::TIMESTAMP_QUERY`]). Without it CubeCL would time kernels on the
    /// host, which needs blocking and panics in the browser, so such a device is refused before
    /// CubeCL registers it.
    pub fn from_wgpu_setup(setup: WgpuSetup, options: RuntimeOptions) -> Result<Self> {
        // CubeCL picks host timing for a device without timestamp queries and creates that timer
        // with the first stream; on wasm that panics. Registration cannot be undone, so check
        // first.
        #[cfg(target_family = "wasm")]
        if !setup
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
        {
            return Err(external_error(
                "the engine WebGPU device must be created with the timestamp-query feature \
                 (wgpu::Features::TIMESTAMP_QUERY); CubeCL cannot run kernels in the browser \
                 without it",
            ));
        }
        let limits = setup.device.limits();
        let storage_alignment = u64::from(limits.min_storage_buffer_offset_alignment);
        let max_binding_bytes = limits.max_storage_buffer_binding_size;
        // CubeCL derives its type support from the adapter. Half-precision kernels also need the
        // feature on the device the engine actually created.
        let device_f16 = setup.device.features().contains(wgpu::Features::SHADER_F16);
        let subgroups = setup.device.features().contains(wgpu::Features::SUBGROUP);
        let runtime_device = cubecl::wgpu::try_init_device(setup, options).map_err(|error| {
            external_error(format!(
                "CubeCL could not register the engine device: {error}"
            ))
        })?;
        crate::kernels::register_guesses();
        let client = runtime_client(&runtime_device);
        let properties = client.properties();
        // CubeCL registers external views at its own memory alignment, which can exceed the
        // storage offset alignment (it also honours the uniform one). Validation must use the
        // stricter of the two so a misaligned view never reaches registration.
        let binding_alignment = storage_alignment
            .max(properties.memory.alignment)
            .max(BINDING_WORD_BYTES);
        let supports_f16 = device_f16 && properties.supports_type(ElemType::Float(FloatKind::F16));
        let device = Device::wgpu(existing_device_kind(&runtime_device)?);
        let features = EngineFeatures {
            f16: supports_f16,
            subgroups,
        };
        register_engine_device(&device, features);
        Ok(Self {
            capability: DeviceContextCapability::new(),
            runtime_device,
            device,
            binding_alignment,
            max_binding_bytes,
            supports_f16,
            registrations: Registrations::default(),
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
    /// tape first, then call [`Self::reclaim_unused_external_buffers`] to hand the buffers back.
    pub fn retire(&self) {
        self.capability.retire();
    }

    /// Tell CubeCL that the engine's device is lost, so that no read returns what it never computed.
    ///
    /// wgpu tells only the handlers of the device's owner. Call this from the engine's device-lost
    /// callback, and then [`Self::retire`]. Every read, every wait and every buffer that leaves
    /// the device fails from then on, and nothing undoes that. So do not call it for an error after
    /// which the device goes on: without memory for a tensor, reading that tensor and what was
    /// computed from it fails by itself.
    pub fn report_device_lost(&self, reason: impl Into<String>) {
        cubecl::wgpu::report_device_lost(&self.runtime_device, reason);
    }

    /// Return the inference device backed by the shared engine context.
    pub fn device(&self) -> Device {
        self.device.clone()
    }

    /// Return whether this context can adopt external storage of `dtype`.
    ///
    /// `F32` and `I32` storage are always supported. `F16` storage needs a device created with
    /// [`wgpu::Features::SHADER_F16`] and a CubeCL runtime that compiles half-precision kernels
    /// for it. Every other dtype is unsupported.
    pub fn supports_dtype(&self, dtype: DType) -> bool {
        match dtype {
            DType::F32 | DType::I32 => true,
            DType::F16 => self.supports_f16,
            _ => false,
        }
    }

    /// Return the byte-offset alignment that every adopted view must satisfy.
    ///
    /// This is the larger of the device's minimum storage-buffer offset alignment and the
    /// alignment CubeCL registers buffers at, and at least one 32-bit word. CubeCL registers at
    /// the larger of the device's uniform and storage offset alignments, so the result can exceed
    /// `min_storage_buffer_offset_alignment`: 64 rather than 32 on an RTX 5090 under Vulkan, and
    /// 256 under WebGPU's default limits. Leases created by [`Self::lease_buffer`] carry it, so
    /// descriptor validation rejects other offsets.
    ///
    /// Earlier versions returned the storage offset alignment alone, which let offsets through
    /// validation that CubeCL then refused at registration.
    pub fn offset_alignment(&self) -> u64 {
        self.binding_alignment
    }

    /// Return the largest storage binding, in bytes, the device accepts.
    ///
    /// An adopted view binds its logical byte length rounded up to whole 32-bit words, so an odd
    /// number of `F16` elements binds two bytes beyond the tensor. Those bytes must lie inside
    /// the buffer, and the whole binding must fit this limit.
    pub fn max_binding_bytes(&self) -> u64 {
        self.max_binding_bytes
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

    /// Hand adopted buffers that nothing holds any longer back to their owners, without waiting
    /// for the device.
    ///
    /// Runs the operations fusion has queued on this thread, including tensor drops, has CubeCL
    /// submit the work queued on each of its streams and release the external registrations
    /// that nothing holds, and returns. It does not wait for submitted work to finish, so a host
    /// can call it at every transaction boundary while the GPU is busy, on wasm too. Running the
    /// queued operations costs host time for the work they encode, and CubeCL's submission
    /// throttling, which applies to every CubeCL submit, can wait for an older submission when
    /// very many kernels are queued. Like the blocking form, it releases those registrations and
    /// nothing else, each owner exactly once, and it is allowed after retirement.
    ///
    /// # Submitted, not finished
    ///
    /// A buffer goes back once the Tynx work that uses it has been *submitted* to the engine's
    /// queue, not once that work has *finished*. The owner may reuse it at once through the same
    /// [`wgpu::Queue`], where submission order runs the owner's later work after Tynx's, or
    /// through a wgpu operation that waits for in-flight use, such as mapping the buffer. Any
    /// other use must first wait for the device; [`Self::reclaim_unused_external_buffers`] does
    /// that wait and hands buffers back only once their work has *finished*.
    ///
    /// # What stays registered
    ///
    /// A buffer that a live tensor, a derived tensor or an autodiff tape still reaches stays
    /// registered. So does one whose tensor was dropped on another thread while the drop is still
    /// queued on that thread's fusion stream, one read to the host lazily (see
    /// [`Self::reclaim_unused_external_buffers`]), and one CubeCL keeps for work it shares between
    /// its streams until the GPU has finished that work. A later call releases them.
    ///
    /// # Outcome
    ///
    /// [`ExternalBufferRelease::Released`] counts the registrations handed back and those that
    /// remain. [`ExternalBufferRelease::Deferred`] means that a CubeCL stream on the device was
    /// recording a graph: nothing was released, and a later call retries.
    ///
    /// # Errors
    ///
    /// Fails when fusion cannot run the queued operations or CubeCL's release fails. It does not
    /// report asynchronous device errors, which surface at the next synchronization.
    pub fn release_unused_external_buffers(&self) -> Result<ExternalBufferRelease> {
        self.run_queued_operations()?;
        self.release_unused_registrations()
    }

    /// Release external allocations whose Tynx handles and queued bindings are no longer live,
    /// once the work that used them has finished.
    ///
    /// CubeCL keeps external registrations out of its reusable allocation pools and hands one
    /// back only when asked, once no handle reaches it. This call waits for the device before
    /// and after the release, so an owner gets back buffers that no Tynx work still uses: the
    /// work has *finished*, not only been submitted. Use it for shutdown, for retirement and
    /// wherever the owner needs that; a host that reclaims every transaction should call
    /// [`Self::release_unused_external_buffers`], which does not wait for the device.
    ///
    /// It releases those registrations and nothing else: CubeCL's own pools and caches keep their
    /// memory, so the work after a reclaim does not allocate again. Each owner is released
    /// exactly once. The reclaims are the only context operations intentionally allowed after
    /// retirement. Live tensors and autodiff tapes remain retained. So does a tensor dropped on
    /// another thread while its drop is still queued on that thread's fusion stream, and host
    /// data read from an adopted tensor with no kernel in between (`into_data` of the tensor
    /// itself or of a view), which Burn copies from the buffer lazily until the data is dropped.
    /// A later reclaim releases them.
    /// If the adapter is actually lost, synchronization may return a visible device error; the
    /// integration must still drop the old context after dropping its tensors and tapes.
    ///
    /// This blocks on the device. On wasm, where a browser cannot block, use
    /// [`Self::reclaim_unused_external_buffers_async`].
    ///
    /// # Errors
    ///
    /// Besides device errors, fails without releasing anything while a CubeCL stream on the
    /// device records a graph; reclaim again once it seals.
    pub fn reclaim_unused_external_buffers(&self) -> Result<()> {
        // Complete queued bindings before asking CubeCL which external registrations are unused.
        // Releasing first leaves the just-submitted binding live until a later reclaim.
        crate::synchronize(&self.device)?;
        require_released(self.release_unused_registrations()?)?;
        // CubeCL submits the work other threads queued on a buffer before handing it back. Wait
        // for that work too, so owners get back buffers that no Tynx work still uses.
        crate::synchronize(&self.device)
    }

    /// Release unused external allocations without blocking on the device.
    ///
    /// The asynchronous form of [`Self::reclaim_unused_external_buffers`], with the same effect,
    /// for targets that cannot block, such as wasm in a browser. It runs Tynx's queued work and
    /// then awaits the device instead of waiting for it.
    pub async fn reclaim_unused_external_buffers_async(&self) -> Result<()> {
        self.synchronize_async().await?;
        require_released(self.release_unused_registrations()?)?;
        self.synchronize_async().await
    }

    /// Hand back the registrations nothing holds, then forget them.
    ///
    /// CubeCL runs the tasks still queued on its streams first, so a registration whose last
    /// binding was one of them goes back too. Its release hands back those registrations alone
    /// and leaves its other memory as it is.
    fn release_unused_registrations(&self) -> Result<ExternalBufferRelease> {
        let released = runtime_client(&self.runtime_device).release_unused_external();
        // After the release, so the records of registrations it just handed back go too.
        self.registrations.release_unused();
        match released {
            Ok(released) => Ok(ExternalBufferRelease::Released {
                released: released.released,
                remaining: released.remaining,
            }),
            Err(ServerError::GraphRecording { .. }) => Ok(ExternalBufferRelease::Deferred),
            Err(error) => Err(external_error(format!(
                "CubeCL external release failed: {error}"
            ))),
        }
    }

    /// Run the operations fusion has queued on this thread's stream, including tensor drops,
    /// without waiting for the device to execute them.
    fn run_queued_operations(&self) -> Result<()> {
        let device = cubecl::Device::from(self.runtime_device.clone());
        get_client::<CubeBackend>(&device)
            .try_sync(|| ())
            .map_err(|error| TynxError::DeviceSynchronization(format!("{error:?}")))
    }

    /// Run the operations fusion has queued on this thread's stream, including tensor drops, and
    /// await the device's completion of all submitted work.
    async fn synchronize_async(&self) -> Result<()> {
        self.run_queued_operations()?;
        let synchronized = runtime_client(&self.runtime_device).sync().await;
        if let Some(error) = crate::take_device_error() {
            return Err(TynxError::AsynchronousDevice(error));
        }
        synchronized.map_err(|error| TynxError::DeviceSynchronization(error.to_string()))
    }

    /// Adopt an acquired `F32` descriptor as a read-only inference tensor without copying.
    ///
    /// The descriptor may have been validated for either access; the adopted tensor never
    /// writes into the buffer. A descriptor of another dtype is refused, as is a view whose
    /// word-rounded binding passes the end of the buffer or exceeds [`Self::max_binding_bytes`];
    /// every refusal happens before registration and releases the lease.
    pub fn adopt_f32(&self, descriptor: AcquiredExternalTensorDescriptor) -> Result<DynTensor> {
        let (tensor, shape) =
            self.register(descriptor, DType::F32, Adoption::ReadOnly, "adopt_f32")?;
        into_dyn_inference::<FusedWgpu>(into_fusion(tensor, PrimitiveKind::Float, &shape), &shape)
    }

    /// Adopt an acquired `F16` descriptor as a read-only `F16` inference tensor without copying.
    ///
    /// The tensor keeps half-precision storage; operations on it run half-precision kernels and
    /// mixing it with `F32` tensors needs an explicit [`DynTensor::cast`]. A device without
    /// half-precision support (see [`Self::supports_dtype`]) rejects the descriptor before any
    /// registration.
    pub fn adopt_f16(&self, descriptor: AcquiredExternalTensorDescriptor) -> Result<DynTensor> {
        let (tensor, shape) =
            self.register(descriptor, DType::F16, Adoption::ReadOnly, "adopt_f16")?;
        into_dyn_inference::<FusedWgpu>(into_fusion(tensor, PrimitiveKind::Float, &shape), &shape)
    }

    /// Adopt an acquired `I32` descriptor as a read-only `I32` integer tensor without copying.
    ///
    /// Values keep their 32-bit integer storage and never pass through floating point.
    pub fn adopt_i32(&self, descriptor: AcquiredExternalTensorDescriptor) -> Result<DynInt> {
        let (tensor, shape) =
            self.register(descriptor, DType::I32, Adoption::ReadOnly, "adopt_i32")?;
        into_dyn_int::<FusedWgpu>(into_fusion(tensor, PrimitiveKind::Int, &shape), &shape)
    }

    /// Adopt a writable engine-owned `F32` buffer as the destination of external copies.
    ///
    /// The descriptor must have been validated for `ReadWrite` access; a read-only descriptor is
    /// refused before registration. Populate the tensor with [`Self::copy_f32_into`], the only
    /// operation that writes into the buffer. Like a read-only adoption, the registration is
    /// guarded against in-place reuse, so other operations on the tensor, including ones Burn
    /// would otherwise run in place, return new tensors and leave the buffer unchanged.
    /// Publication and downstream visibility remain the owner's responsibility; Tynx only
    /// retains the allocation through queued work.
    pub fn adopt_f32_write(
        &self,
        descriptor: AcquiredExternalTensorDescriptor,
    ) -> Result<DynTensor> {
        let (tensor, shape) = self.register(
            descriptor,
            DType::F32,
            Adoption::Writable,
            "adopt_f32_write",
        )?;
        into_dyn_inference::<FusedWgpu>(into_fusion(tensor, PrimitiveKind::Float, &shape), &shape)
    }

    /// Adopt a writable engine-owned `F16` buffer, keeping half-precision storage.
    ///
    /// The descriptor must have been validated for read-write access, and the device must
    /// support `F16` storage (see [`Self::supports_dtype`]). Populate it with
    /// [`Self::copy_f16_into`].
    pub fn adopt_f16_write(
        &self,
        descriptor: AcquiredExternalTensorDescriptor,
    ) -> Result<DynTensor> {
        let (tensor, shape) = self.register(
            descriptor,
            DType::F16,
            Adoption::Writable,
            "adopt_f16_write",
        )?;
        into_dyn_inference::<FusedWgpu>(into_fusion(tensor, PrimitiveKind::Float, &shape), &shape)
    }

    /// Adopt a writable engine-owned `I32` buffer as an integer tensor.
    ///
    /// The descriptor must have been validated for read-write access. Populate it with
    /// [`Self::copy_i32_into`].
    pub fn adopt_i32_write(&self, descriptor: AcquiredExternalTensorDescriptor) -> Result<DynInt> {
        let (tensor, shape) = self.register(
            descriptor,
            DType::I32,
            Adoption::Writable,
            "adopt_i32_write",
        )?;
        into_dyn_int::<FusedWgpu>(into_fusion(tensor, PrimitiveKind::Int, &shape), &shape)
    }

    /// Copy one dense inference tensor into a writable adopted tensor on the shared GPU queue.
    ///
    /// Both tensors must be f32, have the same shape, and belong to this context's inference
    /// backend. The destination must address a live registration this context adopted for
    /// writing, such as the tensor [`Self::adopt_f32_write`] returned or a reshape of it; a
    /// read-only adoption or an ordinary tensor is refused. This queues a device-to-device
    /// CubeCL copy; it never maps either allocation or stages through host memory. A training
    /// result should be detached and converted with [`DynTensor::inner`] before calling this
    /// method.
    ///
    /// If an operation before the copy could not be queued, for example because its kernel did not
    /// compile, the destination keeps its content and this returns the reason. The call does not
    /// wait for the device, so a fault while the device works is not part of the answer.
    pub fn copy_f32_into(&self, source: DynTensor, destination: DynTensor) -> Result<()> {
        self.ensure_copy(
            DType::F32,
            (source.dims(), source.dtype(), source.device()),
            (
                destination.dims(),
                destination.dtype(),
                destination.device(),
            ),
        )?;
        copy_dyn!(
            self,
            DynTensor,
            source,
            destination,
            resolve_tensor_float,
            ElemType::Float(FloatKind::F32)
        )
    }

    /// Copy one `F16` inference tensor into a writable adopted `F16` tensor.
    ///
    /// The same rules as [`Self::copy_f32_into`] apply, with `F16` on both sides: a float32
    /// result must be converted explicitly, for example with `source.cast(DType::F16)`.
    pub fn copy_f16_into(&self, source: DynTensor, destination: DynTensor) -> Result<()> {
        self.ensure_copy(
            DType::F16,
            (source.dims(), source.dtype(), source.device()),
            (
                destination.dims(),
                destination.dtype(),
                destination.device(),
            ),
        )?;
        copy_dyn!(
            self,
            DynTensor,
            source,
            destination,
            resolve_tensor_float,
            ElemType::Float(FloatKind::F16)
        )
    }

    /// Copy one `I32` inference tensor into a writable adopted `I32` tensor.
    ///
    /// The same rules as [`Self::copy_f32_into`] apply, with `I32` on both sides: an `I64`
    /// result must be converted explicitly with [`DynInt::cast`], and an autodiff-associated one
    /// with [`DynInt::inner`].
    pub fn copy_i32_into(&self, source: DynInt, destination: DynInt) -> Result<()> {
        self.ensure_copy(
            DType::I32,
            (source.dims(), source.dtype(), source.device()),
            (
                destination.dims(),
                destination.dtype(),
                destination.device(),
            ),
        )?;
        copy_dyn!(
            self,
            DynInt,
            source,
            destination,
            resolve_tensor_int,
            ElemType::Int(IntKind::I32)
        )
    }

    /// Adopt an acquired `F32` descriptor as a read-only tensor on the autodiff backend.
    ///
    /// The external input does not require its own gradient, but operations that combine it with
    /// trainable parameters are recorded normally.
    #[cfg(feature = "training")]
    pub fn adopt_f32_training(
        &self,
        descriptor: AcquiredExternalTensorDescriptor,
    ) -> Result<DynTensor> {
        let (tensor, shape) = self.register(
            descriptor,
            DType::F32,
            Adoption::ReadOnly,
            "adopt_f32_training",
        )?;
        into_dyn_training::<FusedWgpu>(into_fusion(tensor, PrimitiveKind::Float, &shape), &shape)
    }

    /// Adopt an acquired `F16` descriptor as a read-only `F16` tensor on the autodiff backend.
    ///
    /// Like [`Self::adopt_f32_training`], the input requires no gradient of its own. Operations
    /// that combine it with `F16` parameters run and differentiate in half precision; combining
    /// it with `F32` parameters needs an explicit [`DynTensor::cast`].
    #[cfg(feature = "training")]
    pub fn adopt_f16_training(
        &self,
        descriptor: AcquiredExternalTensorDescriptor,
    ) -> Result<DynTensor> {
        let (tensor, shape) = self.register(
            descriptor,
            DType::F16,
            Adoption::ReadOnly,
            "adopt_f16_training",
        )?;
        into_dyn_training::<FusedWgpu>(into_fusion(tensor, PrimitiveKind::Float, &shape), &shape)
    }

    /// Adopt an acquired `I32` descriptor as a read-only integer tensor on the autodiff device.
    ///
    /// Integer tensors never carry gradients. The result can meet autodiff float tensors, for
    /// example as labels or gather indices, without leaving the training device.
    #[cfg(feature = "training")]
    pub fn adopt_i32_training(
        &self,
        descriptor: AcquiredExternalTensorDescriptor,
    ) -> Result<DynInt> {
        let (tensor, shape) = self.register(
            descriptor,
            DType::I32,
            Adoption::ReadOnly,
            "adopt_i32_training",
        )?;
        into_dyn_int::<FusedWgpu>(into_fusion(tensor, PrimitiveKind::Int, &shape), &shape)
            .map(DynInt::to_autodiff)
    }

    /// Check a descriptor against one adoption entry point and register its buffer view.
    ///
    /// Every check runs before CubeCL sees the buffer, so a rejected descriptor registers
    /// nothing and its lease is released when the descriptor drops.
    fn register(
        &self,
        descriptor: AcquiredExternalTensorDescriptor,
        dtype: DType,
        adoption: Adoption,
        operation: &str,
    ) -> Result<(CubeTensor, Vec<usize>)> {
        self.ensure_context(&descriptor)?;
        if descriptor.dtype() != dtype {
            return Err(external_error(format!(
                "{operation} requires a {} descriptor, got {}; adopt it with the entry point for \
                 its dtype and cast explicitly",
                dtype.name(),
                descriptor.dtype().name()
            )));
        }
        if adoption == Adoption::Writable && descriptor.access() != ExternalAccess::ReadWrite {
            return Err(external_error(format!(
                "{operation} requires a descriptor validated for ReadWrite access, got {:?}",
                descriptor.access()
            )));
        }
        if adoption == Adoption::Writable
            && !descriptor.length_bytes().is_multiple_of(BINDING_WORD_BYTES)
        {
            // Kernels bound to the word-rounded view write up to its end, not the logical one.
            return Err(external_error(format!(
                "{operation} requires a view of whole 32-bit words, got {} bytes; kernels would \
                 write the padding after an odd number of {} elements",
                descriptor.length_bytes(),
                dtype.name()
            )));
        }
        if !self.supports_dtype(dtype) {
            return Err(external_error(format!(
                "{operation}: this WGPU device cannot bind {} storage; it needs a device created \
                 with SHADER_F16 on a backend whose kernels support half precision",
                dtype.name()
            )));
        }
        let binding_bytes = self.binding_bytes(&descriptor)?;
        self.registrations.release_unused();
        let (tensor, handle, shape) =
            register_external(descriptor, &self.runtime_device, binding_bytes)?;
        self.registrations.record(&handle, adoption);
        Ok((tensor, shape))
    }

    /// Return the bytes a descriptor binds: its logical length rounded up to whole words.
    ///
    /// CubeCL's WGPU storage repeats these bounds checks at registration; running them first
    /// gives clearer errors, so keep the two in step.
    fn binding_bytes(&self, descriptor: &AcquiredExternalTensorDescriptor) -> Result<u64> {
        let length = descriptor.length_bytes();
        let offset = descriptor.offset_bytes();
        let binding = length
            .checked_next_multiple_of(BINDING_WORD_BYTES)
            .ok_or_else(|| external_error("external tensor binding length overflowed u64"))?;
        let buffer_length = descriptor.buffer().byte_length();
        if offset
            .checked_add(binding)
            .is_none_or(|end| end > buffer_length)
        {
            return Err(external_error(format!(
                "external {} view of {length} bytes at offset {offset} binds {binding} bytes of \
                 whole 32-bit words, which exceeds the buffer's {buffer_length} bytes; allocate \
                 the padding word",
                descriptor.dtype().name()
            )));
        }
        if binding > self.max_binding_bytes {
            return Err(external_error(format!(
                "external tensor binding of {binding} bytes exceeds the device's storage binding \
                 limit of {} bytes",
                self.max_binding_bytes
            )));
        }
        Ok(binding)
    }

    /// Check the metadata of an external copy; write authority is checked on the handles.
    fn ensure_copy(
        &self,
        dtype: DType,
        source: (Vec<usize>, DType, Device),
        destination: (Vec<usize>, DType, Device),
    ) -> Result<()> {
        self.ensure_active()?;
        let (source_dims, source_dtype, source_device) = source;
        let (destination_dims, destination_dtype, destination_device) = destination;
        if source_dims != destination_dims {
            return Err(external_error(format!(
                "external copy requires matching shapes, got {source_dims:?} and \
                 {destination_dims:?}"
            )));
        }
        if source_dtype != dtype || destination_dtype != dtype {
            return Err(external_error(format!(
                "external copy requires {} tensors, got {} and {}; cast the source explicitly",
                dtype.name(),
                source_dtype.name(),
                destination_dtype.name()
            )));
        }
        let device = self.device.clone().inner();
        if source_device.clone().inner() != device || destination_device.clone().inner() != device {
            return Err(external_error(format!(
                "external copy tensors must use context device {:?}, got {:?} and {:?}",
                self.device, source_device, destination_device
            )));
        }
        Ok(())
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

/// Register `binding_bytes` of the descriptor's buffer and wrap them as a tensor of its dtype.
///
/// The tensor's shape carries the logical element count; the binding may end in one padding
/// word that no kernel indexes.
fn register_external(
    descriptor: AcquiredExternalTensorDescriptor,
    device: &WgpuDevice,
    binding_bytes: u64,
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
        binding_bytes,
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

/// The kind of primitive a registered CubeCL tensor becomes in the fusion backend.
#[derive(Debug, Clone, Copy)]
enum PrimitiveKind {
    Float,
    Int,
}

fn into_fusion(
    tensor: CubeTensor,
    kind: PrimitiveKind,
    shape: &[usize],
) -> FusionTensor<<CubeBackend as burn_fusion::FusionBackend>::FusionRuntime> {
    let device = tensor.device.clone();
    let dtype = tensor.dtype;
    let handle = match kind {
        PrimitiveKind::Float => <CubeBackend as BackendIr>::float_tensor_handle(tensor),
        PrimitiveKind::Int => <CubeBackend as BackendIr>::int_tensor_handle(tensor),
    };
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

fn into_dyn_int<B>(tensor: B::IntTensorPrimitive, shape: &[usize]) -> Result<DynInt>
where
    B: burn::backend::Backend,
    burn::backend::DispatchTensor: burn::backend::DispatchKindConversion<B>,
{
    match shape.len() {
        1 => Ok(DynInt::R1(Tensor::<1, Int>::from_primitive::<B>(tensor))),
        2 => Ok(DynInt::R2(Tensor::<2, Int>::from_primitive::<B>(tensor))),
        3 => Ok(DynInt::R3(Tensor::<3, Int>::from_primitive::<B>(tensor))),
        4 => Ok(DynInt::R4(Tensor::<4, Int>::from_primitive::<B>(tensor))),
        5 => Ok(DynInt::R5(Tensor::<5, Int>::from_primitive::<B>(tensor))),
        6 => Ok(DynInt::R6(Tensor::<6, Int>::from_primitive::<B>(tensor))),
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

/// Refuse a deferred release where the caller needs the buffers back now.
fn require_released(outcome: ExternalBufferRelease) -> Result<()> {
    match outcome {
        ExternalBufferRelease::Released { .. } => Ok(()),
        ExternalBufferRelease::Deferred => Err(external_error(
            "CubeCL external release deferred: a stream on the device is recording a graph, \
             which holds the buffers it records until it seals; reclaim again once it does",
        )),
    }
}

#[cfg(all(test, feature = "wgpu"))]
mod tests {
    use std::{
        sync::{
            Weak,
            atomic::{AtomicUsize, Ordering},
            mpsc,
        },
        thread,
        time::{Duration, Instant},
    };

    use burn::{backend::Wgpu, tensor::Slice};
    use cubecl_runtime::memory_management::MemoryScope;

    use super::*;
    use crate::{
        DType, ExternalAccess, ExternalSubmission, ExternalTensorDescriptor, SubmissionToken,
        supports_dtype,
    };

    type Heard = Arc<Mutex<Vec<String>>>;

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

    fn storage_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// A context on a device of its own, with a limit of 64 MiB, and what the error handler of the
    /// device's owner hears.
    fn small_context(test: &str) -> Option<(ExternalWgpuContext, wgpu::Device, Heard)> {
        let Some(setup) = executing_setup() else {
            skip(test, "no executing WGPU adapter");
            return None;
        };
        let device = setup.device.clone();
        let heard = Heard::default();
        let errors = heard.clone();
        device.on_uncaptured_error(Arc::new(move |error: wgpu::Error| {
            errors.lock().unwrap().push(error.to_string());
        }));
        let options = RuntimeOptions {
            max_memory: Some(64 << 20),
            ..RuntimeOptions::default()
        };
        let context = ExternalWgpuContext::from_wgpu_setup(setup, options).unwrap();
        Some((context, device, heard))
    }

    /// Take the rest of the limit, so that a kernel finds no memory for its arguments either.
    fn fill(context: &ExternalWgpuContext) -> Vec<Handle> {
        let client = runtime_client(&context.runtime_device);
        let take = |()| {
            let mut taken = Vec::new();
            for size in [1 << 20, 1 << 10, 32] {
                loop {
                    let buffer = client.empty(size);
                    if client.check([&buffer]).is_err() {
                        break;
                    }
                    taken.push(buffer);
                }
            }
            taken
        };
        client.memory_dedicated_allocation((), take)
    }

    fn first_four(tensor: &DynTensor) -> DynTensor {
        let part = [Slice::new(0, Some(1), 1), Slice::new(0, Some(4), 1)];
        tensor.clone().slice(&part).reshape(vec![4]).unwrap()
    }

    fn numbers(tensor: DynTensor) -> Vec<f32> {
        tensor.try_into_data().unwrap().iter::<f32>().collect()
    }

    fn executing_setup() -> Option<WgpuSetup> {
        executing_setup_without(wgpu::Features::empty())
    }

    fn executing_setup_without(unwanted: wgpu::Features) -> Option<WgpuSetup> {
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
                wgpu::Features::MAPPABLE_PRIMARY_BUFFERS
                    | wgpu::Features::all_experimental_mask()
                    | unwanted,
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

    fn executing_context_and_buffer(
        test: &str,
    ) -> Option<(ExternalWgpuContext, wgpu::Buffer, wgpu::Queue)> {
        let Some(setup) = executing_setup() else {
            skip(test, "no executing WGPU adapter");
            return None;
        };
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

    /// The kernel of Burn that works everywhere adds up all values one after the other. A 32-bit
    /// float cannot count on from 16,777,216, so the ones would be lost. Without subgroups there
    /// is no other kernel, and without tuning it must not be the guess. The others still lose the
    /// ones that a thread adds to the large number itself.
    #[test]
    fn a_long_sum_keeps_its_digits() {
        let subgroups = wgpu::Features::SUBGROUP | wgpu::Features::SUBGROUP_BARRIER;
        for unwanted in [wgpu::Features::empty(), subgroups] {
            let Some(setup) = executing_setup_without(unwanted) else {
                return skip("long sum test", "no executing WGPU adapter");
            };
            let context =
                ExternalWgpuContext::from_wgpu_setup(setup, RuntimeOptions::default()).unwrap();
            let tuned = StreamId::current();
            for stream in [tuned.untuned(), tuned] {
                let mut values = vec![1.0_f32; 1 << 16];
                values[0] = 16_777_216.0;
                let data = crate::TensorData::new(values, [1 << 16]);
                let sums = stream.executes(|| {
                    let values = DynTensor::from_data(data, 1, &context.device()).unwrap();
                    [
                        values.clone().sum_dims(&[0]),
                        values.mean_dims(&[0]).mul_scalar(65_536.0),
                    ]
                    .map(|sum| sum.into_data().iter::<f32>().next().unwrap())
                });

                let missing = sums.map(|sum| 16_777_216 + (1 << 16) - 1 - sum as i64);
                assert!(
                    missing.iter().all(|missing| missing.abs() < 1024),
                    "{missing:?} are missing without {unwanted:?} on {stream:?}"
                );
            }
        }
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
        let Some((context, buffer, queue)) =
            executing_context_and_buffer("external WGPU execution test")
        else {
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
        let Some((context, buffer, _queue)) =
            executing_context_and_buffer("external WGPU copy test")
        else {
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

    #[test]
    fn reports_a_copy_of_a_tensor_that_was_never_computed() {
        let (context, buffer) = context_and_buffer();
        let device = context.device();
        let destination = context
            .adopt_f32_write(writable_descriptor(&context, buffer))
            .unwrap();
        let tensor = |dtype| {
            let data = crate::TensorData::new(vec![1.5_f32, -2.0, 3.25, 8.0], [4]);
            Tensor::<1>::from_data(data.convert_dtype(dtype), (&device, dtype))
        };
        // The device has no `SHADER_F16`, so a kernel with half precision does not compile. Tynx
        // keeps such numbers as f32 there, and a tensor made with Burn does not.
        let failed = DynTensor::R1(tensor(DType::F16).exp().cast(DType::F32));

        let error = context
            .copy_f32_into(failed, destination.clone())
            .unwrap_err()
            .to_string();

        assert!(error.contains("nothing was copied"), "{error}");
        // The next good result is copied again.
        context
            .copy_f32_into(DynTensor::R1(tensor(DType::F32).exp()), destination)
            .unwrap();
    }

    #[test]
    fn nothing_leaves_a_full_device_that_it_never_computed() {
        let Some((context, device, heard)) = small_context("full engine device test") else {
            return;
        };
        let destination = context
            .adopt_f32_write(writable_descriptor(&context, storage_buffer(&device, 256)))
            .unwrap();
        let ones = DynTensor::full(&[1024, 1024], 1.0, &context.device(), DType::F32).unwrap();
        let first = ones.clone().mul_scalar(3.0);
        let part = first_four(&first);
        assert_eq!(numbers(part.clone()), [3.0; 4]);

        // Twice the limit
        let kept = (0..32)
            .map(|step| ones.clone().mul_scalar(f64::from(step)))
            .collect::<Vec<_>>();
        let failed = kept
            .iter()
            .find(|result| (*result).clone().try_into_data().is_err())
            .unwrap();
        let ways_out = [
            failed.clone().try_into_data(),
            failed.clone().read(),
            pollster::block_on(failed.clone().into_data_async()),
            first_four(failed).try_into_data(),
        ];
        for way_out in ways_out {
            let error = way_out.unwrap_err().to_string();
            assert!(error.contains("out of device memory"), "{error}");
        }
        let error = context
            .copy_f32_into(first_four(failed), destination.clone())
            .unwrap_err()
            .to_string();
        assert!(error.contains("out of device memory"), "{error}");

        // What the device computed before is still right.
        assert_eq!(numbers(first), vec![3.0; 1024 * 1024]);
        context.copy_f32_into(part, destination.clone()).unwrap();
        assert_eq!(numbers(destination), [3.0; 4]);
        assert_eq!(*heard.lock().unwrap(), Vec::<String>::new());
    }

    /// A program that keeps many results, reads them at the end and then drops them, twice.
    #[test]
    fn a_run_that_filled_the_device_leaves_no_trace() {
        let Some((context, device, heard)) = small_context("filled engine device test") else {
            return;
        };
        let destination = context
            .adopt_f32_write(writable_descriptor(&context, storage_buffer(&device, 256)))
            .unwrap();
        let full = |dims: &[usize], value: f64| {
            DynTensor::full(dims, value, &context.device(), DType::F32).unwrap()
        };
        for _ in 0..2 {
            let ones = full(&[1024, 1024], 1.0);
            let kept = (1..=100_u8)
                .map(|step| ones.clone().mul_scalar(f64::from(step)))
                .collect::<Vec<_>>();
            let mut right = 0;
            for (step, result) in (1..=100_u8).zip(&kept) {
                match first_four(result).try_into_data() {
                    Ok(data) => {
                        let values = data.iter::<f32>().collect::<Vec<_>>();
                        assert_eq!(values, [f32::from(step); 4]);
                        right += 1;
                    }
                    Err(error) => {
                        let error = error.to_string();
                        assert!(error.contains("out of device memory"), "{error}");
                    }
                }
            }
            assert!(right < 50, "{right} of 100 fit into the limit");
            drop((ones, kept));

            assert_eq!(numbers(full(&[4], 2.0).mul_scalar(3.0)), [6.0; 4]);
            let large = full(&[2048, 2048], 2.0).mul_scalar(4.0);
            context
                .copy_f32_into(first_four(&large), destination.clone())
                .unwrap();
            assert_eq!(numbers(destination.clone()), [8.0; 4]);
        }
        assert_eq!(*heard.lock().unwrap(), Vec::<String>::new());
    }

    /// A copy is a kernel, and there may be no memory for its arguments.
    #[test]
    fn copies_on_a_full_device() {
        let Some((context, device, heard)) = small_context("full device copy test") else {
            return;
        };
        let destination = context
            .adopt_f32_write(writable_descriptor(&context, storage_buffer(&device, 256)))
            .unwrap();
        let data = crate::TensorData::new(vec![1.5_f32, -2.0, 3.25, 8.0], [4]);
        let source = DynTensor::from_data(data, 1, &context.device()).unwrap();
        assert!(source.clone().try_into_data().is_ok());
        let _taken = fill(&context);

        context.copy_f32_into(source, destination.clone()).unwrap();

        assert_eq!(numbers(destination), [1.5, -2.0, 3.25, 8.0]);
        assert_eq!(*heard.lock().unwrap(), Vec::<String>::new());
    }

    #[test]
    fn nothing_leaves_a_device_after_its_engine_reported_it_lost() {
        let Some(setup) = executing_setup() else {
            return skip("lost engine device test", "no executing WGPU adapter");
        };
        let context =
            ExternalWgpuContext::from_wgpu_setup(setup, RuntimeOptions::default()).unwrap();
        let tensor = DynTensor::full(&[4], 1.0, &context.device(), DType::F32).unwrap();
        assert!(tensor.clone().try_into_data().is_ok());

        context.report_device_lost("the driver was reset");

        let error = tensor.try_into_data().unwrap_err().to_string();
        assert!(error.contains("the driver was reset"), "{error}");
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
        let Some((context, buffer, queue)) =
            executing_context_and_buffer("external WGPU autodiff test")
        else {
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

    #[derive(Clone)]
    struct TypedView {
        dtype: DType,
        offset: u64,
        length: u64,
        shape: Vec<usize>,
        access: ExternalAccess,
    }

    impl TypedView {
        fn read_only(dtype: DType, length: u64, shape: Vec<usize>) -> Self {
            Self {
                dtype,
                offset: 0,
                length,
                shape,
                access: ExternalAccess::ReadOnly,
            }
        }
    }

    fn dense_strides(shape: &[usize]) -> Vec<usize> {
        let mut strides = vec![1; shape.len()];
        for index in (0..shape.len().saturating_sub(1)).rev() {
            strides[index] = strides[index + 1] * shape[index + 1];
        }
        strides
    }

    fn typed_descriptor(
        context: &ExternalWgpuContext,
        buffer: wgpu::Buffer,
        view: TypedView,
        owner: Arc<RecyclingOwner>,
    ) -> AcquiredExternalTensorDescriptor {
        let lease = context.lease_buffer(buffer, owner).unwrap();
        let capability = context.capability();
        let descriptor = ExternalTensorDescriptor::new(
            capability.clone(),
            lease,
            view.offset,
            view.length,
            view.shape.clone(),
            view.dtype,
            dense_strides(&view.shape),
            view.access,
            SubmissionToken::new(
                capability.clone(),
                Submission {
                    calls: Arc::new(AtomicUsize::new(0)),
                },
            ),
        );
        match view.access {
            ExternalAccess::ReadOnly => descriptor.validate_read_only_dense(&capability),
            ExternalAccess::ReadWrite => descriptor.validate_read_write_dense(&capability),
        }
        .unwrap()
        .acquire()
        .unwrap()
    }

    fn recycling_owner() -> (Arc<RecyclingOwner>, Weak<RecyclingOwner>, Arc<AtomicUsize>) {
        let releases = Arc::new(AtomicUsize::new(0));
        let owner = Arc::new(RecyclingOwner {
            releases: releases.clone(),
        });
        let weak = Arc::downgrade(&owner);
        (owner, weak, releases)
    }

    /// `bytes` followed by sentinel bytes up to `size`.
    fn with_sentinel(bytes: &[u8], size: u64) -> Vec<u8> {
        let mut contents = bytes.to_vec();
        contents.resize(usize::try_from(size).unwrap(), SENTINEL);
        contents
    }

    /// An engine buffer and the bytes it must still hold after every test operation.
    struct EngineInput {
        buffer: wgpu::Buffer,
        contents: Vec<u8>,
        view: TypedView,
    }

    fn f16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| half::f16::from_f32(*value).to_ne_bytes())
            .collect()
    }

    fn i32_bytes(values: &[i32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_ne_bytes())
            .collect()
    }

    struct Executing {
        context: ExternalWgpuContext,
        device: wgpu::Device,
        queue: wgpu::Queue,
    }

    /// Fills every engine byte outside a test's view, including the padding half of an odd
    /// `F16` view.
    const SENTINEL: u8 = 0xA5;

    impl Executing {
        fn new(test: &str) -> Option<Self> {
            let Some(setup) = executing_setup() else {
                skip(test, "no executing WGPU adapter");
                return None;
            };
            let info = setup.adapter.get_info();
            eprintln!(
                "external WGPU test adapter: {} ({:?}, {:?})",
                info.name, info.backend, info.device_type
            );
            let device = setup.device.clone();
            let queue = setup.queue.clone();
            let context =
                ExternalWgpuContext::from_wgpu_setup(setup, RuntimeOptions::default()).unwrap();
            Some(Self {
                context,
                device,
                queue,
            })
        }

        /// Return whether the device adopts `F16` storage, reporting a skip if it does not.
        fn supports_f16(&self, test: &str) -> bool {
            let supported = self.context.supports_dtype(DType::F16);
            if !supported {
                skip(test, "the device has no SHADER_F16");
            }
            supported
        }

        /// A producer-owned buffer holding `bytes`, followed by `size - bytes.len()` sentinel
        /// bytes.
        fn buffer(&self, bytes: &[u8], size: u64) -> wgpu::Buffer {
            self.storage(&with_sentinel(bytes, size))
        }

        /// A producer-owned buffer holding exactly `contents`.
        fn storage(&self, contents: &[u8]) -> wgpu::Buffer {
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Tynx typed external input"),
                size: u64::try_from(contents.len()).unwrap(),
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.queue.write_buffer(&buffer, 0, contents);
            buffer
        }

        /// An engine buffer holding `bytes` at the context's offset alignment, which is never
        /// zero, with sentinel bytes before and after the view.
        fn input(
            &self,
            dtype: DType,
            access: ExternalAccess,
            bytes: &[u8],
            elements: usize,
        ) -> EngineInput {
            let offset = self.context.offset_alignment();
            let start = usize::try_from(offset).unwrap();
            let mut contents = vec![SENTINEL; start + bytes.len().next_multiple_of(4) + 32];
            contents[start..start + bytes.len()].copy_from_slice(bytes);
            EngineInput {
                buffer: self.storage(&contents),
                contents,
                view: TypedView {
                    dtype,
                    offset,
                    length: u64::try_from(bytes.len()).unwrap(),
                    shape: vec![elements],
                    access,
                },
            }
        }

        /// Read the whole engine buffer through WGPU, independently of Tynx.
        fn read(&self, buffer: &wgpu::Buffer) -> Vec<u8> {
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Tynx typed external readback"),
                size: buffer.size(),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut encoder = self
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
            self.queue.submit([encoder.finish()]);
            staging.map_async(wgpu::MapMode::Read, .., |result| result.unwrap());
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            let bytes = staging.get_mapped_range(..).unwrap().to_vec();
            staging.unmap();
            bytes
        }
    }

    fn registered_view(tensor: burn::prelude::Tensor<1>) -> (wgpu::Buffer, u64, u64) {
        let primitive = tensor.try_into_primitive::<Wgpu>().unwrap();
        let client = primitive.client.clone();
        let primitive = client.resolve_tensor_float::<CubeBackend>(primitive);
        let resource = primitive
            .client
            .get_resource::<WgpuServer<AutoCompiler>>(primitive.handle.clone())
            .unwrap();
        (
            resource.resource().buffer.clone(),
            resource.resource().offset,
            resource.resource().size,
        )
    }

    #[test]
    fn f32_entry_points_reject_other_external_dtypes_before_registration() {
        let (context, buffer) = context_and_buffer();
        let cases = [
            (
                DType::F16,
                8,
                vec![4],
                "adopt_f32 requires a f32 descriptor, got f16",
            ),
            (
                DType::I32,
                16,
                vec![4],
                "adopt_f32 requires a f32 descriptor, got i32",
            ),
        ];
        for (dtype, length, shape, message) in cases {
            let (owner, weak, releases) = recycling_owner();
            let descriptor = typed_descriptor(
                &context,
                buffer.clone(),
                TypedView::read_only(dtype, length, shape),
                owner,
            );
            let error = context.adopt_f32(descriptor).unwrap_err().to_string();
            assert!(error.contains(message), "{error}");
            assert!(weak.upgrade().is_none());
            assert_eq!(releases.load(Ordering::SeqCst), 1);
        }

        let (owner, _, _) = recycling_owner();
        let descriptor = typed_descriptor(
            &context,
            buffer.clone(),
            TypedView::read_only(DType::F32, 16, vec![4]),
            owner,
        );
        let error = context.adopt_i32(descriptor).unwrap_err().to_string();
        assert!(error.contains("adopt_i32 requires a i32 descriptor, got f32"));

        let (owner, _, _) = recycling_owner();
        let descriptor = typed_descriptor(
            &context,
            buffer,
            TypedView::read_only(DType::I32, 16, vec![4]),
            owner,
        );
        let error = context.adopt_f16(descriptor).unwrap_err().to_string();
        assert!(error.contains("adopt_f16 requires a f16 descriptor, got i32"));
    }

    #[test]
    fn adopts_i32_storage_as_an_integer_view_of_the_original_buffer() {
        let (context, buffer) = context_and_buffer();
        let (owner, weak, releases) = recycling_owner();
        let descriptor = typed_descriptor(
            &context,
            buffer.clone(),
            TypedView::read_only(DType::I32, 12, vec![3]),
            owner,
        );

        let adopted = context.adopt_i32(descriptor).unwrap();

        assert_eq!(adopted.dtype(), DType::I32);
        assert_eq!(adopted.dims(), [3]);
        assert_eq!(adopted.device(), context.device());
        let DynInt::R1(tensor) = adopted else {
            panic!("expected a rank-1 integer tensor");
        };
        let primitive = tensor.try_into_primitive::<Wgpu>().unwrap();
        let client = primitive.client.clone();
        let primitive = client.resolve_tensor_int::<CubeBackend>(primitive);
        assert_eq!(primitive.dtype, DType::I32);
        let resource = primitive
            .client
            .get_resource::<WgpuServer<AutoCompiler>>(primitive.handle.clone())
            .unwrap();
        assert_eq!(resource.resource().buffer, buffer);
        assert_eq!(resource.resource().offset, 0);
        assert_eq!(resource.resource().size, 12);
        drop(resource);
        drop(primitive);

        context.reclaim_unused_external_buffers().unwrap();
        assert!(weak.upgrade().is_none());
        assert_eq!(releases.load(Ordering::SeqCst), 1);
        assert_eq!(context.registrations.len(), 0);
    }

    #[test]
    fn reports_no_f16_compute_for_an_engine_device_without_shader_f16() {
        let (context, _buffer) = context_and_buffer();
        let device = context.device();

        // Burn reads CubeCL's adapter-derived support, which still lists f16 here.
        assert!(device.supports_dtype(DType::F16));
        assert!(!supports_dtype(&device, DType::F16));
        assert!(!supports_dtype(&device.clone().autodiff(), DType::F16));
        assert!(supports_dtype(&device, DType::F32));
        assert!(supports_dtype(&Device::flex(), DType::F16));
    }

    #[test]
    fn rejects_f16_storage_on_a_device_without_shader_f16() {
        let (context, buffer) = context_and_buffer();
        assert!(!context.supports_dtype(DType::F16));
        assert!(context.supports_dtype(DType::F32));
        assert!(context.supports_dtype(DType::I32));
        assert!(!context.supports_dtype(DType::I64));
        let (owner, weak, releases) = recycling_owner();
        let descriptor = typed_descriptor(
            &context,
            buffer,
            TypedView::read_only(DType::F16, 6, vec![3]),
            owner,
        );

        let error = context.adopt_f16(descriptor).unwrap_err().to_string();

        assert!(error.contains("cannot bind f16 storage"), "{error}");
        assert!(weak.upgrade().is_none());
        assert_eq!(releases.load(Ordering::SeqCst), 1);
        assert_eq!(context.registrations.len(), 0);
    }

    #[test]
    fn rejects_bindings_past_the_buffer_or_the_device_limit_before_registration() {
        let setup = noop_setup();
        let short = setup.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tynx odd-length external input"),
            size: 6,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let large = setup.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Tynx external input"),
            size: 256,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut context =
            ExternalWgpuContext::from_wgpu_setup(setup, RuntimeOptions::default()).unwrap();
        // The noop device has no half precision; force it so the binding check is reached.
        context.supports_f16 = true;

        let (owner, weak, releases) = recycling_owner();
        let descriptor = typed_descriptor(
            &context,
            short,
            TypedView::read_only(DType::F16, 6, vec![3]),
            owner,
        );
        let error = context.adopt_f16(descriptor).unwrap_err().to_string();
        assert!(
            error.contains("binds 8 bytes of whole 32-bit words, which exceeds the buffer's 6"),
            "{error}"
        );
        assert!(weak.upgrade().is_none());
        assert_eq!(releases.load(Ordering::SeqCst), 1);

        context.max_binding_bytes = 12;
        let (owner, weak, _) = recycling_owner();
        let descriptor = typed_descriptor(
            &context,
            large,
            TypedView::read_only(DType::I32, 16, vec![4]),
            owner,
        );
        let error = context.adopt_i32(descriptor).unwrap_err().to_string();
        assert!(
            error.contains("binding of 16 bytes exceeds the device's storage binding limit of 12"),
            "{error}"
        );
        assert!(weak.upgrade().is_none());
        assert_eq!(context.registrations.len(), 0);
    }

    #[test]
    fn writable_adoption_requires_a_read_write_descriptor() {
        let (context, buffer) = context_and_buffer();
        let (descriptor, _, owner, _) = descriptor(&context, buffer);

        let error = context.adopt_f32_write(descriptor).unwrap_err().to_string();

        assert!(
            error.contains("adopt_f32_write requires a descriptor validated for ReadWrite"),
            "{error}"
        );
        assert!(owner.upgrade().is_none());
    }

    /// One operation that consumes its input, read back to the host for comparison.
    type Case<T> = (&'static str, fn(T) -> crate::TensorData);

    /// Run each case on a fresh adoption of `input` and on an ordinary tensor holding the same
    /// values. Every case consumes the last handle to the adoption, so Burn would write its output
    /// into the engine buffer if the registration let it. Results must agree, the whole engine
    /// buffer must be unchanged, and reclaiming must release the adoption's owner exactly once.
    fn assert_engine_storage_untouched<T>(
        gpu: &Executing,
        label: &str,
        input: &EngineInput,
        adopt: impl Fn(AcquiredExternalTensorDescriptor) -> Result<T>,
        ordinary: impl Fn() -> T,
        cases: &[Case<T>],
    ) {
        for (name, case) in cases {
            let (owner, weak, releases) = recycling_owner();
            let adopted = adopt(typed_descriptor(
                &gpu.context,
                input.buffer.clone(),
                input.view.clone(),
                owner,
            ))
            .unwrap();
            // Host data read straight from an adoption retains it until dropped, so compare
            // temporaries.
            assert_eq!(case(adopted), case(ordinary()), "{label}, {name}: result");
            crate::synchronize(&gpu.context.device()).unwrap();
            assert_eq!(
                gpu.read(&input.buffer),
                input.contents,
                "{label}, {name}: the engine buffer changed"
            );
            gpu.context.reclaim_unused_external_buffers().unwrap();
            assert!(weak.upgrade().is_none(), "{label}, {name}: owner retained");
            assert_eq!(releases.load(Ordering::SeqCst), 1, "{label}, {name}");
            assert_eq!(gpu.context.registrations.len(), 0, "{label}, {name}");
        }
    }

    /// An ordinary tensor with `like`'s device and dtype.
    fn float_operand(like: &DynTensor, values: &[f32]) -> DynTensor {
        DynTensor::from_data(
            crate::TensorData::new(values.to_vec(), [values.len()]),
            1,
            &like.device(),
        )
        .unwrap()
        .cast(like.dtype())
    }

    /// An ordinary tensor shaped like the rank-1 `like`, holding 0.5, 1.0, 1.5, ...
    fn float_ramp(like: &DynTensor) -> DynTensor {
        let values = (1..=like.dims()[0])
            .map(|index| index as f32 * 0.5)
            .collect::<Vec<_>>();
        float_operand(like, &values)
    }

    fn int_operand(like: &DynInt, values: &[i32]) -> DynInt {
        DynInt::from_data(
            crate::TensorData::new(values.to_vec(), [values.len()]),
            1,
            &like.device(),
        )
        .unwrap()
        .cast(like.dtype())
    }

    /// An ordinary tensor shaped like the rank-1 `like`, holding 1, 2, 3, ...
    fn int_ramp(like: &DynInt) -> DynInt {
        let values = (1..=like.dims()[0])
            .map(|index| i32::try_from(index).unwrap())
            .collect::<Vec<_>>();
        int_operand(like, &values)
    }

    fn slices(start: usize, end: usize) -> [crate::Slice; 1] {
        [crate::Slice::new(start as isize, Some(end as isize), 1)]
    }

    /// Operations on a rank-1 float tensor of at least seven elements, covering every family in
    /// which Burn or its fusion planner may reuse an input allocation for the output.
    fn float_cases() -> Vec<Case<DynTensor>> {
        vec![
            ("relu", |x| x.relu().into_data()),
            ("negated", |x| x.negated().into_data()),
            ("abs", |x| x.abs().into_data()),
            ("clip", |x| x.clip(Some(-1.0), Some(2.0)).into_data()),
            ("mul_scalar", |x| x.mul_scalar(3.0).into_data()),
            ("add_scalar", |x| x.add_scalar(1.5).into_data()),
            ("add a tensor", |x| {
                let other = float_ramp(&x);
                x.add_broadcast(other).unwrap().into_data()
            }),
            ("subtract from a tensor", |x| {
                float_ramp(&x).sub_broadcast(x).unwrap().into_data()
            }),
            ("multiply by a broadcast tensor", |x| {
                let other = float_operand(&x, &[2.0]);
                x.mul_broadcast(other).unwrap().into_data()
            }),
            ("maximum with a tensor", |x| {
                let other = float_ramp(&x);
                x.max_broadcast(other).unwrap().into_data()
            }),
            ("greater_scalar", |x| {
                x.greater_scalar(0.0).to_int(DType::I32).into_data()
            }),
            ("equal to a tensor", |x| {
                let other = float_ramp(&x);
                x.equal_broadcast(other)
                    .unwrap()
                    .to_int(DType::I32)
                    .into_data()
            }),
            ("where, as the otherwise operand", |x| {
                let condition = float_ramp(&x).greater_scalar(2.0);
                let then = float_ramp(&x);
                DynTensor::where_select(condition, then, x)
                    .unwrap()
                    .into_data()
            }),
            ("where, as the then operand", |x| {
                let condition = float_ramp(&x).greater_scalar(2.0);
                let otherwise = float_ramp(&x);
                DynTensor::where_select(condition, x, otherwise)
                    .unwrap()
                    .into_data()
            }),
            ("slice_assign", |x| {
                let values = float_operand(&x, &[9.0, 9.0]);
                x.slice_assign(&slices(1, 3), values).unwrap().into_data()
            }),
            ("scatter", |x| {
                let device = x.device();
                let indices =
                    DynInt::from_data(crate::TensorData::new(vec![0_i32, 2], [2]), 1, &device)
                        .unwrap();
                let values = float_operand(&x, &[9.0, 9.0]);
                x.scatter(0, indices, values, burn::tensor::IndexingUpdateOp::Add)
                    .unwrap()
                    .into_data()
            }),
            ("sum", |x| x.sum_dims(&[0]).into_data()),
            ("mean", |x| x.mean_dims(&[0]).into_data()),
            ("max", |x| x.reduce_max_dims(&[0]).into_data()),
            ("argmax", |x| x.arg_extreme(0, true, false).into_data()),
            ("relu of a reshaped view", |x| {
                let elements = x.dims()[0];
                x.reshape(vec![1, elements]).unwrap().relu().into_data()
            }),
            ("add_scalar on an aligned slice", |x| {
                x.slice(&slices(0, 4)).add_scalar(1.0).into_data()
            }),
            ("add_scalar on an offset slice", |x| {
                x.slice(&slices(1, 6)).add_scalar(1.0).into_data()
            }),
            ("cast to f32, then add_scalar", |x| {
                x.cast(DType::F32).add_scalar(0.5).into_data()
            }),
            ("to i32", |x| x.to_int(DType::I32).into_data()),
            ("fused chain", |x| {
                x.mul_scalar(2.0)
                    .add_scalar(1.0)
                    .relu()
                    .sub_scalar(0.5)
                    .into_data()
            }),
            ("fused chain into a sum", |x| {
                x.mul_scalar(2.0).add_scalar(1.0).sum_dims(&[0]).into_data()
            }),
        ]
    }

    /// Backward passes over an adopted training input, which autodiff keeps for the gradient.
    #[cfg(feature = "training")]
    fn float_backward_cases() -> Vec<Case<DynTensor>> {
        vec![
            ("backward of a product", |x| {
                let parameter = float_ramp(&x).require_grad();
                let gradients = x
                    .mul_broadcast(parameter.clone())
                    .unwrap()
                    .sum_dims(&[0])
                    .backward();
                parameter.grad(&gradients).unwrap().into_data()
            }),
            ("backward through relu", |x| {
                let parameter = float_ramp(&x).require_grad();
                let gradients = x
                    .mul_scalar(2.0)
                    .mul_broadcast(parameter.clone())
                    .unwrap()
                    .relu()
                    .sum_dims(&[0])
                    .backward();
                parameter.grad(&gradients).unwrap().into_data()
            }),
        ]
    }

    /// The integer counterpart of [`float_cases`].
    fn int_cases() -> Vec<Case<DynInt>> {
        vec![
            ("add_scalar", |x| x.add_scalar(1).into_data()),
            ("mul_scalar", |x| x.mul_scalar(3).into_data()),
            ("abs", |x| x.abs().into_data()),
            ("bitwise_not", |x| x.bitwise_not().into_data()),
            ("add a tensor", |x| {
                let other = int_ramp(&x);
                x.add_broadcast(other).unwrap().into_data()
            }),
            ("subtract from a tensor", |x| {
                int_ramp(&x).sub_broadcast(x).unwrap().into_data()
            }),
            ("maximum with a tensor", |x| {
                let other = int_ramp(&x);
                x.max_broadcast(other).unwrap().into_data()
            }),
            ("equal_scalar", |x| {
                x.equal_scalar(3).to_int(DType::I32).into_data()
            }),
            ("greater than a tensor", |x| {
                let other = int_ramp(&x);
                x.greater_broadcast(other)
                    .unwrap()
                    .to_int(DType::I32)
                    .into_data()
            }),
            ("where, as the otherwise operand", |x| {
                let condition = int_ramp(&x).greater_scalar(2);
                let then = int_ramp(&x);
                DynInt::where_select(condition, then, x)
                    .unwrap()
                    .into_data()
            }),
            ("where, as the then operand", |x| {
                let condition = int_ramp(&x).greater_scalar(2);
                let otherwise = int_ramp(&x);
                DynInt::where_select(condition, x, otherwise)
                    .unwrap()
                    .into_data()
            }),
            ("slice_assign", |x| {
                let values = int_operand(&x, &[9, 9]);
                x.slice_assign(&slices(1, 3), values).unwrap().into_data()
            }),
            ("scatter", |x| {
                let indices = int_operand(&x, &[0, 2]);
                let values = int_operand(&x, &[9, 9]);
                x.scatter(0, indices, values, burn::tensor::IndexingUpdateOp::Add)
                    .unwrap()
                    .into_data()
            }),
            ("sum", |x| x.sum_dims(&[0]).into_data()),
            ("max", |x| x.reduce_max_dims(&[0]).into_data()),
            ("argmax", |x| x.arg_extreme(0, true, false).into_data()),
            ("add_scalar on a reshaped view", |x| {
                let elements = x.dims()[0];
                x.reshape(vec![1, elements])
                    .unwrap()
                    .add_scalar(1)
                    .into_data()
            }),
            ("add_scalar on an aligned slice", |x| {
                x.slice(&slices(0, 4)).add_scalar(1).into_data()
            }),
            ("add_scalar on an offset slice", |x| {
                x.slice(&slices(1, 6)).add_scalar(1).into_data()
            }),
            ("cast to i64", |x| x.cast(DType::I64).into_data()),
            ("to f32", |x| x.to_float(DType::F32).into_data()),
            ("fused chain", |x| {
                x.add_scalar(1).mul_scalar(2).abs().into_data()
            }),
        ]
    }

    /// Small dyadic values, exact in f16, with both signs.
    const FLOAT_INPUT: [f32; 8] = [1.0, -2.0, 3.0, -4.0, 0.5, -0.25, 6.0, -8.0];

    /// Values that a round trip through f32 would change.
    const INT_INPUT: [i32; 8] = [-7, 16_777_217, 0, 3, -2, 100, 5, -9];

    fn ordinary_float(values: &[f32], dtype: DType, device: &Device) -> DynTensor {
        let data = match dtype {
            DType::F16 => crate::TensorData::new(
                values
                    .iter()
                    .map(|value| half::f16::from_f32(*value))
                    .collect(),
                [values.len()],
            ),
            _ => crate::TensorData::new(values.to_vec(), [values.len()]),
        };
        DynTensor::from_data(data, 1, device).unwrap()
    }

    fn ordinary_int(device: &Device) -> DynInt {
        DynInt::from_data(
            crate::TensorData::new(INT_INPUT.to_vec(), [INT_INPUT.len()]),
            1,
            device,
        )
        .unwrap()
    }

    #[test]
    fn f32_adoptions_are_never_written_by_operations() {
        let Some(gpu) = Executing::new("external WGPU f32 no-write test") else {
            return;
        };
        let bytes = f32_bytes(&FLOAT_INPUT);
        let elements = FLOAT_INPUT.len();
        let device = gpu.context.device();
        let mut cases = float_cases();
        if gpu.context.supports_dtype(DType::F16) {
            cases.push(("cast to f16", |x| x.cast(DType::F16).into_data()));
        }

        let read_only = gpu.input(DType::F32, ExternalAccess::ReadOnly, &bytes, elements);
        assert_engine_storage_untouched(
            &gpu,
            "f32 read-only",
            &read_only,
            |descriptor| gpu.context.adopt_f32(descriptor),
            || ordinary_float(&FLOAT_INPUT, DType::F32, &device),
            &cases,
        );
        // A writable adoption is written by external copies only.
        let writable = gpu.input(DType::F32, ExternalAccess::ReadWrite, &bytes, elements);
        assert_engine_storage_untouched(
            &gpu,
            "f32 writable",
            &writable,
            |descriptor| gpu.context.adopt_f32_write(descriptor),
            || ordinary_float(&FLOAT_INPUT, DType::F32, &device),
            &cases,
        );
        #[cfg(feature = "training")]
        {
            let device = gpu.context.training_device();
            cases.extend(float_backward_cases());
            assert_engine_storage_untouched(
                &gpu,
                "f32 training",
                &read_only,
                |descriptor| gpu.context.adopt_f32_training(descriptor),
                || ordinary_float(&FLOAT_INPUT, DType::F32, &device),
                &cases,
            );
        }
    }

    #[test]
    fn f16_adoptions_are_never_written_by_operations() {
        let test = "external WGPU f16 no-write test";
        let Some(gpu) = Executing::new(test) else {
            return;
        };
        if !gpu.supports_f16(test) {
            return;
        }
        let device = gpu.context.device();
        let mut cases = float_cases();
        cases.push(("cast to f16", |x| x.cast(DType::F16).into_data()));

        // Seven halves end halfway through a word, so the binding includes a sentinel half.
        let odd = &FLOAT_INPUT[..7];
        let read_only = gpu.input(DType::F16, ExternalAccess::ReadOnly, &f16_bytes(odd), 7);
        assert_engine_storage_untouched(
            &gpu,
            "f16 read-only",
            &read_only,
            |descriptor| gpu.context.adopt_f16(descriptor),
            || ordinary_float(odd, DType::F16, &device),
            &cases,
        );
        // Writable F16 views must be whole words.
        let writable = gpu.input(
            DType::F16,
            ExternalAccess::ReadWrite,
            &f16_bytes(&FLOAT_INPUT),
            FLOAT_INPUT.len(),
        );
        assert_engine_storage_untouched(
            &gpu,
            "f16 writable",
            &writable,
            |descriptor| gpu.context.adopt_f16_write(descriptor),
            || ordinary_float(&FLOAT_INPUT, DType::F16, &device),
            &cases,
        );
        #[cfg(feature = "training")]
        {
            let device = gpu.context.training_device();
            cases.extend(float_backward_cases());
            assert_engine_storage_untouched(
                &gpu,
                "f16 training",
                &read_only,
                |descriptor| gpu.context.adopt_f16_training(descriptor),
                || ordinary_float(odd, DType::F16, &device),
                &cases,
            );
        }
    }

    #[test]
    fn i32_adoptions_are_never_written_by_operations() {
        let Some(gpu) = Executing::new("external WGPU i32 no-write test") else {
            return;
        };
        let bytes = i32_bytes(&INT_INPUT);
        let elements = INT_INPUT.len();
        let device = gpu.context.device();
        let cases = int_cases();

        let read_only = gpu.input(DType::I32, ExternalAccess::ReadOnly, &bytes, elements);
        assert_engine_storage_untouched(
            &gpu,
            "i32 read-only",
            &read_only,
            |descriptor| gpu.context.adopt_i32(descriptor),
            || ordinary_int(&device),
            &cases,
        );
        let writable = gpu.input(DType::I32, ExternalAccess::ReadWrite, &bytes, elements);
        assert_engine_storage_untouched(
            &gpu,
            "i32 writable",
            &writable,
            |descriptor| gpu.context.adopt_i32_write(descriptor),
            || ordinary_int(&device),
            &cases,
        );
        #[cfg(feature = "training")]
        {
            let device = gpu.context.training_device();
            assert_engine_storage_untouched(
                &gpu,
                "i32 training",
                &read_only,
                |descriptor| gpu.context.adopt_i32_training(descriptor),
                || ordinary_int(&device),
                &cases,
            );
        }
    }

    #[test]
    fn odd_f16_views_never_read_or_write_their_padding_half() {
        let test = "external WGPU f16 padding test";
        let Some(gpu) = Executing::new(test) else {
            return;
        };
        if !gpu.supports_f16(test) {
            return;
        }
        // Folding this padding half into a result would move a max, a sum or a mean far
        // outside its expected value.
        let padding = half::f16::from_f32(1000.0).to_ne_bytes();
        type Check = (&'static str, fn(DynTensor) -> DynTensor);
        let checks: [Check; 8] = [
            ("read", |x| x),
            ("cast to f32", |x| x.cast(DType::F32)),
            ("sum", |x| x.sum_dims(&[0])),
            ("mean", |x| x.mean_dims(&[0])),
            ("max", |x| x.reduce_max_dims(&[0])),
            ("min", |x| x.reduce_min_dims(&[0])),
            ("fused chain into a sum", |x| {
                x.abs().mul_scalar(2.0).sum_dims(&[0])
            }),
            ("cast to f32, then sum", |x| {
                x.cast(DType::F32).sum_dims(&[0])
            }),
        ];
        for elements in [1_usize, 3, 5, 7, 9] {
            let values = (0..elements)
                .map(|index| -1.0 - 0.5 * index as f32)
                .collect::<Vec<_>>();
            let sum = values.iter().sum::<f32>();
            let mut bytes = f16_bytes(&values);
            bytes.extend(padding);
            let contents = with_sentinel(&bytes, 32);
            let buffer = gpu.storage(&contents);
            let expected = [
                values.clone(),
                values.clone(),
                vec![sum],
                vec![sum / elements as f32],
                vec![-1.0],
                vec![values[elements - 1]],
                vec![-2.0 * sum],
                vec![sum],
            ];
            for ((name, check), expected) in checks.iter().zip(expected) {
                let (owner, weak, releases) = recycling_owner();
                let adopted = gpu
                    .context
                    .adopt_f16(typed_descriptor(
                        &gpu.context,
                        buffer.clone(),
                        TypedView::read_only(DType::F16, 2 * elements as u64, vec![elements]),
                        owner,
                    ))
                    .unwrap();
                let result = check(adopted).into_data().iter::<f32>().collect::<Vec<_>>();
                // A mean may round through a reciprocal; the padding would shift it by over 100.
                assert_eq!(result.len(), expected.len(), "{elements} halves, {name}");
                for (value, expected) in result.iter().zip(&expected) {
                    assert!(
                        (value - expected).abs() <= 0.01,
                        "{elements} halves, {name}: {result:?}, expected {expected:?}"
                    );
                }
                if *name != "mean" {
                    assert_eq!(result, expected, "{elements} halves, {name}");
                }
                crate::synchronize(&gpu.context.device()).unwrap();
                assert_eq!(gpu.read(&buffer), contents, "{elements} halves, {name}");
                gpu.context.reclaim_unused_external_buffers().unwrap();
                assert!(weak.upgrade().is_none());
                assert_eq!(releases.load(Ordering::SeqCst), 1);
            }
        }
        assert_eq!(gpu.context.registrations.len(), 0);
    }

    #[test]
    fn reclaims_asynchronously_exactly_once() {
        let Some(gpu) = Executing::new("external WGPU asynchronous reclaim test") else {
            return;
        };
        let (owner, weak, releases) = recycling_owner();
        let input = gpu.input(
            DType::I32,
            ExternalAccess::ReadOnly,
            &i32_bytes(&INT_INPUT),
            INT_INPUT.len(),
        );
        let adopted = gpu
            .context
            .adopt_i32(typed_descriptor(
                &gpu.context,
                input.buffer.clone(),
                input.view.clone(),
                owner,
            ))
            .unwrap();
        let view = adopted.clone().reshape(vec![2, 4]).unwrap();
        assert_eq!(
            adopted
                .add_scalar(1)
                .into_data()
                .iter::<i64>()
                .collect::<Vec<_>>(),
            INT_INPUT.map(|value| i64::from(value) + 1)
        );

        // The reshaped view still reaches the registration.
        pollster::block_on(gpu.context.reclaim_unused_external_buffers_async()).unwrap();
        assert!(weak.upgrade().is_some());
        assert_eq!(releases.load(Ordering::SeqCst), 0);

        drop(view);
        pollster::block_on(gpu.context.reclaim_unused_external_buffers_async()).unwrap();
        assert!(weak.upgrade().is_none());
        assert_eq!(releases.load(Ordering::SeqCst), 1);
        assert_eq!(gpu.context.registrations.len(), 0);
        pollster::block_on(gpu.context.reclaim_unused_external_buffers_async()).unwrap();
        assert_eq!(releases.load(Ordering::SeqCst), 1);
        assert_eq!(gpu.read(&input.buffer), input.contents);
    }

    /// The bytes CubeCL reserves for its own allocations on the context's device: every pool but
    /// the external one, on every stream.
    fn managed_bytes_reserved(context: &ExternalWgpuContext) -> u64 {
        let report = runtime_client(&context.runtime_device).memory_report(MemoryScope::Device);
        report
            .streams
            .iter()
            .flat_map(|stream| {
                let pools = &stream.pools;
                pools
                    .dynamic
                    .iter()
                    .chain([&pools.persistent, &pools.dedicated])
            })
            .map(|pool| pool.usage.bytes_reserved)
            .sum()
    }

    /// A reclaim hands back the adoptions no tensor reaches and nothing else. CubeCL keeps its own
    /// pages, even one no tensor uses any more, so the next frame does not allocate its working
    /// set again, and each owner is released once.
    #[test]
    fn reclaims_unused_adoptions_and_keeps_managed_memory() {
        let Some(gpu) = Executing::new("external WGPU reclaim memory test") else {
            return;
        };
        let device = gpu.context.device();
        let (owner, weak, releases) = recycling_owner();
        let input = gpu.input(
            DType::F32,
            ExternalAccess::ReadOnly,
            &f32_bytes(&FLOAT_INPUT),
            FLOAT_INPUT.len(),
        );
        let adopted = gpu
            .context
            .adopt_f32(typed_descriptor(
                &gpu.context,
                input.buffer.clone(),
                input.view.clone(),
                owner,
            ))
            .unwrap();
        // A managed tensor computed from the adoption, which outlives it.
        let doubled = adopted.mul_scalar(2.0);
        let expected = FLOAT_INPUT.map(|value| value * 2.0);
        assert_eq!(
            doubled
                .clone()
                .into_data()
                .iter::<f32>()
                .collect::<Vec<_>>(),
            expected
        );
        // A large tensor no tensor uses after this frame, which leaves its page free.
        let scratch = ordinary_float(&vec![1.0; 1 << 22], DType::F32, &device);
        assert_eq!(
            scratch
                .sum_dims(&[0])
                .into_data()
                .iter::<f32>()
                .collect::<Vec<_>>(),
            [4_194_304.0]
        );
        crate::synchronize(&device).unwrap();
        let reserved = managed_bytes_reserved(&gpu.context);

        gpu.context.reclaim_unused_external_buffers().unwrap();
        assert!(weak.upgrade().is_none());
        assert_eq!(releases.load(Ordering::SeqCst), 1);
        assert_eq!(gpu.context.registrations.len(), 0);
        assert_eq!(
            managed_bytes_reserved(&gpu.context),
            reserved,
            "CubeCL kept its own pages"
        );
        assert_eq!(
            doubled.into_data().iter::<f32>().collect::<Vec<_>>(),
            expected
        );

        gpu.context.reclaim_unused_external_buffers().unwrap();
        assert_eq!(releases.load(Ordering::SeqCst), 1);
        assert_eq!(gpu.read(&input.buffer), input.contents);
    }

    /// The non-waiting release keeps an adoption a derived tensor still reaches and counts it as
    /// remaining, then hands it back on a later call once the tensor is gone. Each owner goes back
    /// once.
    #[test]
    fn releases_a_held_adoption_on_a_later_call() {
        let (context, buffer) = context_and_buffer();
        let view = TypedView::read_only(DType::F32, 16, vec![4]);
        let (held_owner, held, held_releases) = recycling_owner();
        let (unused_owner, unused, unused_releases) = recycling_owner();
        let derived = context
            .adopt_f32(typed_descriptor(
                &context,
                buffer.clone(),
                view.clone(),
                held_owner,
            ))
            .unwrap()
            .reshape(vec![2, 2])
            .unwrap();
        drop(
            context
                .adopt_f32(typed_descriptor(&context, buffer, view, unused_owner))
                .unwrap(),
        );

        assert_eq!(
            context.release_unused_external_buffers().unwrap(),
            ExternalBufferRelease::Released {
                released: 1,
                remaining: 1
            }
        );
        assert!(unused.upgrade().is_none());
        assert!(held.upgrade().is_some(), "the derived tensor holds it");
        assert_eq!(
            context.release_unused_external_buffers().unwrap(),
            ExternalBufferRelease::Released {
                released: 0,
                remaining: 1
            }
        );
        assert_eq!(context.registrations.len(), 1);

        drop(derived);
        assert_eq!(
            context.release_unused_external_buffers().unwrap(),
            ExternalBufferRelease::Released {
                released: 1,
                remaining: 0
            }
        );
        assert!(held.upgrade().is_none());
        assert_eq!(
            context.release_unused_external_buffers().unwrap(),
            ExternalBufferRelease::Released {
                released: 0,
                remaining: 0
            }
        );
        assert_eq!(held_releases.load(Ordering::SeqCst), 1);
        assert_eq!(unused_releases.load(Ordering::SeqCst), 1);
        assert_eq!(context.registrations.len(), 0);
    }

    /// One GPU thread stepping a counter, to keep the queue busy for as long as a test needs.
    struct BusyWork {
        pipeline: wgpu::ComputePipeline,
        bind_group: wgpu::BindGroup,
        state: wgpu::Buffer,
    }

    const BUSY_SHADER: &str = "
        @group(0) @binding(0) var<storage, read_write> state: array<u32, 2>;

        @compute @workgroup_size(1)
        fn main() {
            let steps = state[0];
            var value = state[1];
            for (var step = 0u; step < steps; step++) {
                value = value * 1664525u + 1013904223u;
            }
            state[1] = value;
        }
    ";

    impl BusyWork {
        fn new(gpu: &Executing) -> Self {
            let module = gpu
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("Tynx busy work"),
                    source: wgpu::ShaderSource::Wgsl(BUSY_SHADER.into()),
                });
            let pipeline = gpu
                .device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("Tynx busy work"),
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    cache: None,
                });
            let state = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Tynx busy work state"),
                size: 8,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Tynx busy work"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: state.as_entire_binding(),
                }],
            });
            Self {
                pipeline,
                bind_group,
                state,
            }
        }

        /// Submit `steps` steps to the queue without waiting for them.
        fn submit(&self, gpu: &Executing, steps: u32) {
            gpu.queue.write_buffer(&self.state, 0, &steps.to_ne_bytes());
            let mut encoder = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &self.bind_group, &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            gpu.queue.submit([encoder.finish()]);
        }

        /// The number of steps that keeps this device busy for at least `duration`.
        fn steps_lasting(&self, gpu: &Executing, duration: Duration) -> u32 {
            let mut steps = 1 << 20;
            loop {
                let start = Instant::now();
                self.submit(gpu, steps);
                gpu.device
                    .poll(wgpu::PollType::wait_indefinitely())
                    .unwrap();
                if start.elapsed() >= duration || steps >= 1 << 30 {
                    return steps;
                }
                steps *= 2;
            }
        }
    }

    /// The non-waiting release hands back an unused adoption while the queue still runs work
    /// submitted before it, so it returned without waiting for the device. The owner may reuse
    /// the buffer through the same queue at once: Tynx's submitted read still sees the values it
    /// was adopted with. The blocking form, by contrast, returns with the queue empty.
    #[test]
    fn releases_without_waiting_for_the_device() {
        let Some(gpu) = Executing::new("external WGPU non-waiting release test") else {
            return;
        };
        let busy = BusyWork::new(&gpu);
        // Far longer than the release takes, so the queue is still busy when it returns.
        let steps = busy.steps_lasting(&gpu, Duration::from_millis(200));
        let (owner, weak, releases) = recycling_owner();
        let input = gpu.input(
            DType::F32,
            ExternalAccess::ReadOnly,
            &f32_bytes(&FLOAT_INPUT),
            FLOAT_INPUT.len(),
        );
        let adopted = gpu
            .context
            .adopt_f32(typed_descriptor(
                &gpu.context,
                input.buffer.clone(),
                input.view.clone(),
                owner,
            ))
            .unwrap();
        let expected = FLOAT_INPUT.map(|value| value * 2.0);
        // Compile the kernel first, so the release only submits it.
        assert_eq!(
            adopted
                .clone()
                .mul_scalar(2.0)
                .into_data()
                .iter::<f32>()
                .collect::<Vec<_>>(),
            expected
        );

        busy.submit(&gpu, steps);
        let doubled = adopted.mul_scalar(2.0);
        let release = gpu.context.release_unused_external_buffers().unwrap();
        let status = gpu.device.poll(wgpu::PollType::Poll).unwrap();
        assert!(
            !status.is_queue_empty(),
            "the release waited for the queue to empty"
        );
        assert_eq!(
            release,
            ExternalBufferRelease::Released {
                released: 1,
                remaining: 0
            }
        );
        assert!(weak.upgrade().is_none());
        assert_eq!(releases.load(Ordering::SeqCst), 1);

        let reused = [0.0_f32; FLOAT_INPUT.len()];
        gpu.queue
            .write_buffer(&input.buffer, input.view.offset, &f32_bytes(&reused));
        gpu.queue.submit([]);
        assert_eq!(
            doubled.into_data().iter::<f32>().collect::<Vec<_>>(),
            expected,
            "Tynx's read ran before the owner's later write on the same queue"
        );
        let start = usize::try_from(input.view.offset).unwrap();
        let mut contents = input.contents.clone();
        contents[start..start + reused.len() * 4].copy_from_slice(&f32_bytes(&reused));
        assert_eq!(gpu.read(&input.buffer), contents);

        busy.submit(&gpu, steps);
        gpu.context.reclaim_unused_external_buffers().unwrap();
        let status = gpu.device.poll(wgpu::PollType::Poll).unwrap();
        assert!(
            status.is_queue_empty(),
            "the blocking reclaim waits for the device"
        );
        assert_eq!(releases.load(Ordering::SeqCst), 1);
    }

    /// While a CubeCL stream records a graph, the non-waiting release is deferred rather than
    /// failed and hands nothing back. A call after the recording seals releases the adoption.
    #[test]
    fn defers_the_release_while_a_stream_records_a_graph() {
        let Some(gpu) = Executing::new("external WGPU deferred release test") else {
            return;
        };
        let (owner, weak, releases) = recycling_owner();
        let input = gpu.input(
            DType::F32,
            ExternalAccess::ReadOnly,
            &f32_bytes(&FLOAT_INPUT),
            FLOAT_INPUT.len(),
        );
        drop(
            gpu.context
                .adopt_f32(typed_descriptor(
                    &gpu.context,
                    input.buffer.clone(),
                    input.view.clone(),
                    owner,
                ))
                .unwrap(),
        );

        let context = &gpu.context;
        thread::scope(|scope| {
            let (recording, recording_started) = mpsc::channel();
            let (seal, sealed) = mpsc::channel::<()>();
            // Its own thread, so the recording is on a CubeCL stream of its own.
            let recorder = scope.spawn(move || {
                let client = runtime_client(&context.runtime_device);
                client.graph_prepare().unwrap();
                client.start_capture().unwrap();
                recording.send(()).unwrap();
                sealed.recv().unwrap();
                client.stop_capture()
            });
            recording_started.recv().unwrap();
            assert_eq!(
                context.release_unused_external_buffers().unwrap(),
                ExternalBufferRelease::Deferred
            );
            assert!(
                weak.upgrade().is_some(),
                "a deferred release hands nothing back"
            );
            seal.send(()).unwrap();
            drop(recorder.join().unwrap().unwrap());
        });

        assert_eq!(
            gpu.context.release_unused_external_buffers().unwrap(),
            ExternalBufferRelease::Released {
                released: 1,
                remaining: 0
            }
        );
        assert!(weak.upgrade().is_none());
        assert_eq!(releases.load(Ordering::SeqCst), 1);
        assert_eq!(gpu.read(&input.buffer), input.contents);
    }

    #[test]
    fn adopts_f16_normals_and_motion_vectors_without_casting() {
        let Some(gpu) = Executing::new("external WGPU f16 test") else {
            return;
        };
        if !gpu.supports_f16("external WGPU f16 test") {
            return;
        }
        // Signed unit normals, odd length, packed two to a word with one padding half.
        let normals = [0.0, -1.0, 0.5, -0.25, 0.70703125, -0.70703125, 1.0];
        let normal_bytes = f16_bytes(&normals);
        let normal_buffer = gpu.buffer(&normal_bytes, 16);
        // Motion vectors in pixels, rank 3: [height, width, xy].
        let motion = [
            -0.5, 12.25, 3.0, -7.75, 0.0, 0.125, -1024.0, 512.5, 2.0, -2.0, 65504.0, -65504.0,
        ];
        let motion_bytes = f16_bytes(&motion);
        let motion_buffer = gpu.buffer(&motion_bytes, 256);
        let (normal_owner, normal_weak, normal_releases) = recycling_owner();
        let (motion_owner, motion_weak, motion_releases) = recycling_owner();

        let adopted_normals = gpu
            .context
            .adopt_f16(typed_descriptor(
                &gpu.context,
                normal_buffer.clone(),
                TypedView::read_only(DType::F16, 14, vec![7]),
                normal_owner,
            ))
            .unwrap();
        let adopted_motion = gpu
            .context
            .adopt_f16(typed_descriptor(
                &gpu.context,
                motion_buffer.clone(),
                TypedView::read_only(DType::F16, 24, vec![2, 3, 2]),
                motion_owner,
            ))
            .unwrap();

        assert_eq!(adopted_normals.dtype(), DType::F16);
        assert_eq!(adopted_normals.dims(), [7]);
        assert_eq!(adopted_motion.dtype(), DType::F16);
        assert_eq!(adopted_motion.dims(), [2, 3, 2]);
        let (buffer, offset, size) = match adopted_normals.clone() {
            DynTensor::R1(tensor) => registered_view(tensor),
            _ => panic!("expected rank-1 normals"),
        };
        assert_eq!((buffer, offset, size), (normal_buffer.clone(), 0, 16));

        let read_normals = adopted_normals
            .clone()
            .into_data()
            .iter::<f32>()
            .collect::<Vec<_>>();
        assert_eq!(read_normals, normals);
        // Reductions cover the logical elements only, never the sentinel padding half.
        assert_eq!(
            adopted_normals
                .clone()
                .sum_dims(&[0])
                .into_data()
                .iter::<f32>()
                .collect::<Vec<_>>(),
            [0.25]
        );
        // A half-precision kernel over the adopted storage, then an explicit cast.
        let doubled = adopted_normals.clone().mul_scalar(2.0);
        assert_eq!(doubled.dtype(), DType::F16);
        assert_eq!(
            doubled.into_data().iter::<f32>().collect::<Vec<_>>(),
            normals.map(|value| value * 2.0)
        );
        let negated = adopted_normals.negated().cast(DType::F32);
        assert_eq!(negated.dtype(), DType::F32);
        assert_eq!(
            negated.into_data().iter::<f32>().collect::<Vec<_>>(),
            normals.map(|value| -value)
        );
        let flows = adopted_motion.clone().sum_dims(&[2]);
        assert_eq!(flows.dtype(), DType::F16);
        assert_eq!(flows.dims(), [2, 3, 1]);
        assert_eq!(
            flows.into_data().iter::<f32>().collect::<Vec<_>>(),
            [11.75, -4.75, 0.125, -511.5, 0.0, 0.0]
        );

        // The whole buffer, including the padding half after the seven normals.
        assert_eq!(gpu.read(&normal_buffer), with_sentinel(&normal_bytes, 16));
        assert_eq!(gpu.read(&motion_buffer), with_sentinel(&motion_bytes, 256));
        drop(adopted_motion);
        gpu.context.reclaim_unused_external_buffers().unwrap();
        assert!(normal_weak.upgrade().is_none());
        assert!(motion_weak.upgrade().is_none());
        assert_eq!(normal_releases.load(Ordering::SeqCst), 1);
        assert_eq!(motion_releases.load(Ordering::SeqCst), 1);
        assert_eq!(gpu.context.registrations.len(), 0);
    }

    #[test]
    fn adopts_odd_f16_lengths_and_both_rank_boundaries() {
        let Some(gpu) = Executing::new("external WGPU f16 shape test") else {
            return;
        };
        if !gpu.supports_f16("external WGPU f16 shape test") {
            return;
        }
        let one = gpu.buffer(&f16_bytes(&[-0.375]), 4);
        let one_tensor = gpu
            .context
            .adopt_f16(typed_descriptor(
                &gpu.context,
                one.clone(),
                TypedView::read_only(DType::F16, 2, vec![1]),
                recycling_owner().0,
            ))
            .unwrap();
        assert_eq!(one_tensor.rank(), 1);
        assert_eq!(
            one_tensor
                .add_scalar(1.0)
                .into_data()
                .iter::<f32>()
                .collect::<Vec<_>>(),
            [0.625]
        );
        assert_eq!(gpu.read(&one), with_sentinel(&f16_bytes(&[-0.375]), 4));

        let values = [1.0, -2.0, 3.0, -4.0, 5.0];
        let offset = gpu.context.offset_alignment();
        let mut bytes = vec![0_u8; usize::try_from(offset).unwrap()];
        bytes.extend(f16_bytes(&values));
        let buffer = gpu.buffer(&bytes, offset + 12);
        let deepest = gpu
            .context
            .adopt_f16(typed_descriptor(
                &gpu.context,
                buffer.clone(),
                TypedView {
                    dtype: DType::F16,
                    offset,
                    length: 10,
                    shape: vec![1, 1, 1, 1, 1, 5],
                    access: ExternalAccess::ReadOnly,
                },
                recycling_owner().0,
            ))
            .unwrap();
        assert_eq!(deepest.rank(), crate::MAX_RANK);
        assert_eq!(
            deepest
                .clone()
                .abs()
                .sum_dims(&[5])
                .into_data()
                .iter::<f32>()
                .collect::<Vec<_>>(),
            [15.0]
        );
        let reshaped = deepest.reshape(vec![5]).unwrap();
        assert_eq!(
            reshaped.into_data().iter::<f32>().collect::<Vec<_>>(),
            values
        );
        assert_eq!(gpu.read(&buffer), with_sentinel(&bytes, offset + 12));
        gpu.context.reclaim_unused_external_buffers().unwrap();
        assert_eq!(gpu.context.registrations.len(), 0);
    }

    #[test]
    fn adopts_i32_values_that_float_conversion_would_change() {
        let Some(gpu) = Executing::new("external WGPU i32 test") else {
            return;
        };
        let values = [-7, 16_777_217, 0, i32::MAX, i32::MIN + 1];
        let bytes = i32_bytes(&values);
        let buffer = gpu.buffer(&bytes, 20);
        let (owner, weak, releases) = recycling_owner();

        let adopted = gpu
            .context
            .adopt_i32(typed_descriptor(
                &gpu.context,
                buffer.clone(),
                TypedView::read_only(DType::I32, 20, vec![5]),
                owner,
            ))
            .unwrap();

        assert_eq!(adopted.dtype(), DType::I32);
        assert_eq!(
            adopted
                .clone()
                .into_data()
                .iter::<i64>()
                .collect::<Vec<_>>(),
            values.map(i64::from)
        );
        let shifted = adopted.clone().add_scalar(1);
        assert_eq!(shifted.dtype(), DType::I32);
        assert_eq!(
            shifted
                .slice(&[crate::Slice::new(0, Some(3), 1)])
                .into_data()
                .iter::<i64>()
                .collect::<Vec<_>>(),
            [-6, 16_777_218, 1]
        );
        let matches = adopted
            .clone()
            .equal_scalar(16_777_217)
            .into_data()
            .iter::<bool>()
            .collect::<Vec<_>>();
        assert_eq!(matches, [false, true, false, false, false]);
        let widened = adopted.clone().cast(DType::I64);
        assert_eq!(widened.dtype(), DType::I64);
        assert_eq!(
            widened.into_data().iter::<i64>().collect::<Vec<_>>(),
            values.map(i64::from)
        );

        // A view derived from the adoption keeps the lease after the adopted tensor is gone.
        let view = adopted.reshape(vec![1, 5]).unwrap();
        gpu.context.reclaim_unused_external_buffers().unwrap();
        assert!(weak.upgrade().is_some());
        assert_eq!(releases.load(Ordering::SeqCst), 0);
        assert_eq!(view.dtype(), DType::I32);
        assert_eq!(
            view.into_data().iter::<i64>().collect::<Vec<_>>(),
            values.map(i64::from)
        );
        assert_eq!(gpu.read(&buffer), bytes);
        gpu.context.reclaim_unused_external_buffers().unwrap();
        assert!(weak.upgrade().is_none());
        assert_eq!(releases.load(Ordering::SeqCst), 1);
        assert_eq!(gpu.context.registrations.len(), 0);
    }

    #[test]
    fn validates_offsets_at_the_alignment_cubecl_registers_with() {
        let Some(setup) = executing_setup() else {
            skip("external WGPU alignment test", "no executing WGPU adapter");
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

    impl TypedView {
        fn read_write(dtype: DType, length: u64, shape: Vec<usize>) -> Self {
            Self {
                access: ExternalAccess::ReadWrite,
                ..Self::read_only(dtype, length, shape)
            }
        }
    }

    #[test]
    fn copies_same_dtype_replies_into_writable_f16_and_i32_storage() {
        let Some(gpu) = Executing::new("external WGPU typed reply test") else {
            return;
        };
        if !gpu.supports_f16("external WGPU typed reply test") {
            return;
        }
        let device = gpu.context.device();
        let normals = [0.5, -1.0, 0.25, -0.125, 2.0, -0.0, 1.0, -0.5];

        // A CubeCL copy writes up to the end of the bound words, so a writable view must not end
        // halfway through one.
        let (owner, odd_owner, odd_releases) = recycling_owner();
        let error = gpu
            .context
            .adopt_f16_write(typed_descriptor(
                &gpu.context,
                gpu.buffer(&[], 16),
                TypedView::read_write(DType::F16, 14, vec![7]),
                owner,
            ))
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("adopt_f16_write requires a view of whole 32-bit words, got 14 bytes"),
            "{error}"
        );
        assert!(odd_owner.upgrade().is_none());
        assert_eq!(odd_releases.load(Ordering::SeqCst), 1);

        let (owner, f16_owner, f16_releases) = recycling_owner();
        let f16_buffer = gpu.buffer(&[], 20);
        let f16_destination = gpu
            .context
            .adopt_f16_write(typed_descriptor(
                &gpu.context,
                f16_buffer.clone(),
                TypedView::read_write(DType::F16, 16, vec![8]),
                owner,
            ))
            .unwrap();
        let f32_source =
            DynTensor::from_data(crate::TensorData::new(normals.to_vec(), [8]), 1, &device)
                .unwrap();
        for (result, expected) in [
            (
                gpu.context
                    .copy_f16_into(f32_source.clone(), f16_destination.clone()),
                "external copy requires f16 tensors, got f32 and f16; cast the source explicitly",
            ),
            (
                gpu.context
                    .copy_f32_into(f32_source.clone(), f16_destination.clone()),
                "external copy requires f32 tensors, got f32 and f16",
            ),
        ] {
            let error = result.unwrap_err().to_string();
            assert!(error.contains(expected), "{error}");
        }
        gpu.context
            .copy_f16_into(f32_source.cast(DType::F16), f16_destination.clone())
            .unwrap();
        // The copy is queued on Tynx's stream; the engine reads after Tynx flushes it.
        crate::synchronize(&device).unwrap();
        let mut expected = f16_bytes(&normals);
        expected.extend([0xA5; 4]);
        assert_eq!(gpu.read(&f16_buffer), expected);

        let (owner, i32_owner, i32_releases) = recycling_owner();
        let i32_buffer = gpu.buffer(&[], 12);
        let i32_destination = gpu
            .context
            .adopt_i32_write(typed_descriptor(
                &gpu.context,
                i32_buffer.clone(),
                TypedView::read_write(DType::I32, 12, vec![3]),
                owner,
            ))
            .unwrap();
        let labels = [-7_i64, 16_777_217, i64::from(i32::MIN)];
        let i64_source =
            DynInt::from_data(crate::TensorData::new(labels.to_vec(), [3]), 1, &device).unwrap();
        let error = gpu
            .context
            .copy_i32_into(i64_source.clone(), i32_destination.clone())
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("external copy requires i32 tensors, got i64 and i32"),
            "{error}"
        );
        gpu.context
            .copy_i32_into(i64_source.cast(DType::I32), i32_destination.clone())
            .unwrap();
        crate::synchronize(&device).unwrap();
        assert_eq!(
            gpu.read(&i32_buffer),
            i32_bytes(&[-7, 16_777_217, i32::MIN])
        );

        let shape_error = gpu
            .context
            .copy_i32_into(
                DynInt::from_data(crate::TensorData::new(vec![1_i32, 2], [2]), 1, &device).unwrap(),
                i32_destination.clone(),
            )
            .unwrap_err()
            .to_string();
        assert!(shape_error.contains("matching shapes"), "{shape_error}");

        drop(f16_destination);
        drop(i32_destination);
        gpu.context.reclaim_unused_external_buffers().unwrap();
        assert!(f16_owner.upgrade().is_none());
        assert!(i32_owner.upgrade().is_none());
        assert_eq!(f16_releases.load(Ordering::SeqCst), 1);
        assert_eq!(i32_releases.load(Ordering::SeqCst), 1);
        assert_eq!(gpu.context.registrations.len(), 0);
    }

    #[test]
    fn copies_never_write_into_storage_adopted_read_only() {
        let Some(gpu) = Executing::new("external WGPU copy authority test") else {
            return;
        };
        let device = gpu.context.device();
        let engine = [1.0_f32, -2.0, 3.0, -4.0];
        let (owner, weak, releases) = recycling_owner();
        let buffer = gpu.buffer(&f32_bytes(&engine), 16);
        // Validated for writing, but adopted through the read-only entry point.
        let read_only = gpu
            .context
            .adopt_f32(typed_descriptor(
                &gpu.context,
                buffer.clone(),
                TypedView::read_write(DType::F32, 16, vec![4]),
                owner,
            ))
            .unwrap();
        let source =
            DynTensor::from_data(crate::TensorData::new(vec![9.0_f32; 4], [4]), 1, &device)
                .unwrap();
        let unrelated =
            DynTensor::from_data(crate::TensorData::new(vec![0.0_f32; 4], [4]), 1, &device)
                .unwrap();

        for destination in [read_only.clone(), unrelated] {
            let error = gpu
                .context
                .copy_f32_into(source.clone(), destination)
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("must be a tensor adopted for writing by this context"),
                "{error}"
            );
        }
        crate::synchronize(&device).unwrap();
        assert_eq!(gpu.read(&buffer), f32_bytes(&engine));

        drop(read_only);
        gpu.context.reclaim_unused_external_buffers().unwrap();
        assert!(weak.upgrade().is_none());
        assert_eq!(releases.load(Ordering::SeqCst), 1);
    }

    #[cfg(feature = "training")]
    #[test]
    fn adopts_i32_labels_on_the_training_device_without_gradients() {
        let Some(gpu) = Executing::new("external WGPU integer training test") else {
            return;
        };
        let (owner, weak, releases) = recycling_owner();
        let labels = gpu
            .context
            .adopt_i32_training(typed_descriptor(
                &gpu.context,
                gpu.buffer(&i32_bytes(&[3, 0, 2]), 12),
                TypedView::read_only(DType::I32, 12, vec![3]),
                owner,
            ))
            .unwrap();
        assert_eq!(labels.dtype(), DType::I32);
        assert_eq!(labels.device(), gpu.context.training_device());

        let logits = DynTensor::from_data(
            crate::TensorData::new(
                vec![
                    0.0_f32, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0,
                ],
                [3, 4],
            ),
            2,
            &gpu.context.training_device(),
        )
        .unwrap()
        .require_grad();
        let picked = logits
            .clone()
            .gather(1, labels.clone().reshape(vec![3, 1]).unwrap())
            .unwrap();
        assert_eq!(
            picked.clone().into_data().iter::<f32>().collect::<Vec<_>>(),
            [3.0, 10.0, 22.0]
        );
        let gradients = picked
            .sum_dims(&[0, 1])
            .reshape(vec![1])
            .unwrap()
            .backward();
        assert_eq!(
            logits
                .grad(&gradients)
                .unwrap()
                .into_data()
                .iter::<f32>()
                .collect::<Vec<_>>(),
            [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        );

        drop(gradients);
        drop(logits);
        drop(labels);
        gpu.context.reclaim_unused_external_buffers().unwrap();
        assert!(weak.upgrade().is_none());
        assert_eq!(releases.load(Ordering::SeqCst), 1);
    }

    #[cfg(feature = "training")]
    #[test]
    fn differentiates_through_f16_training_inputs() {
        let Some(gpu) = Executing::new("external WGPU F16 training test") else {
            return;
        };
        if !gpu.supports_f16("external WGPU F16 training test") {
            return;
        }
        let device = gpu.context.training_device();
        let values = [0.5_f32, -1.0, 0.25, -0.125, 2.0];
        let (owner, weak, releases) = recycling_owner();
        let input = gpu
            .context
            .adopt_f16_training(typed_descriptor(
                &gpu.context,
                gpu.buffer(&f16_bytes(&values), 12),
                TypedView::read_only(DType::F16, 10, vec![5]),
                owner,
            ))
            .unwrap();
        assert_eq!(input.dtype(), DType::F16);
        assert!(!input.is_require_grad());

        // Half-precision parameters differentiate in half precision.
        let half = DynTensor::from_data(crate::TensorData::new(vec![3.0_f32; 5], [5]), 1, &device)
            .unwrap()
            .cast(DType::F16)
            .require_grad();
        let gradients = input
            .clone()
            .mul_broadcast(half.clone())
            .unwrap()
            .sum_dims(&[0])
            .backward();
        let gradient = half.grad(&gradients).unwrap();
        assert_eq!(gradient.dtype(), DType::F16);
        assert_eq!(
            gradient
                .cast(DType::F32)
                .into_data()
                .iter::<f32>()
                .collect::<Vec<_>>(),
            values
        );

        // Single-precision parameters meet the input through an explicit cast.
        let single =
            DynTensor::from_data(crate::TensorData::new(vec![3.0_f32; 5], [5]), 1, &device)
                .unwrap()
                .require_grad();
        let gradients = input
            .clone()
            .cast(DType::F32)
            .mul_broadcast(single.clone())
            .unwrap()
            .sum_dims(&[0])
            .backward();
        assert_eq!(
            single
                .grad(&gradients)
                .unwrap()
                .into_data()
                .iter::<f32>()
                .collect::<Vec<_>>(),
            values
        );

        drop(gradients);
        drop((half, single, input));
        gpu.context.reclaim_unused_external_buffers().unwrap();
        assert!(weak.upgrade().is_none());
        assert_eq!(releases.load(Ordering::SeqCst), 1);
    }
}

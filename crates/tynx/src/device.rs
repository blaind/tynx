//! Process-default device selection with GPU-to-CPU fallback.

use std::sync::Mutex;

use burn::tensor::DType;

use crate::error::{Result, TynxError};
#[cfg(all(feature = "external-wgpu", feature = "wgpu"))]
use crate::external_wgpu::engine_features;

static LAST_DEVICE_ERROR: Mutex<Option<String>> = Mutex::new(None);

#[cfg(any(
    test,
    all(
        any(feature = "wgpu", feature = "vulkan"),
        feature = "flex",
        not(target_family = "wasm")
    )
))]
fn record_device_error(message: String) {
    if let Ok(mut error) = LAST_DEVICE_ERROR.lock() {
        // Preserve the first failure: later validation errors may only be consequences of it.
        if error.is_none() {
            *error = Some(message);
        }
    }
}

/// Take the first pending asynchronous device error, if one was reported.
///
/// Reading clears the stored error. This is primarily useful for GPU memory pressure, which wgpu
/// can report from a device thread after the Python or Rust call that queued the allocation has
/// returned.
pub fn take_device_error() -> Option<String> {
    LAST_DEVICE_ERROR.lock().ok()?.take()
}

/// Wait for queued work and report any pending asynchronous error of that device.
///
/// Asynchronous errors are recorded for the process-default device only. Synchronizing another
/// device, such as the Flex CPU device or an external engine device whose owner keeps its error
/// callbacks, leaves a pending default-device error for the default device's next
/// synchronization or [`take_device_error`].
pub fn synchronize(device: &burn::tensor::Device) -> Result<()> {
    let synchronized = device.sync();
    if *device == burn::tensor::Device::default()
        && let Some(error) = take_device_error()
    {
        return Err(TynxError::AsynchronousDevice(error));
    }
    synchronized.map_err(|error| TynxError::DeviceSynchronization(error.to_string()))
}

/// Wait for the process-default GPU only when Tynx initialized it previously.
///
/// This is intended for interpreter shutdown. Importing Tynx without using a device must not
/// initialize WGPU merely because a shutdown callback runs.
pub fn synchronize_initialized_default_device() -> Result<()> {
    #[cfg(all(
        any(feature = "wgpu", feature = "vulkan"),
        feature = "flex",
        not(target_family = "wasm")
    ))]
    {
        if probe::default_device_configured() {
            return synchronize(&burn::tensor::Device::default());
        }
    }
    Ok(())
}

#[cfg(all(
    any(feature = "wgpu", feature = "vulkan"),
    feature = "flex",
    not(target_family = "wasm")
))]
mod probe {
    use std::sync::{Arc, OnceLock};

    #[cfg(not(feature = "vulkan"))]
    use burn::backend::wgpu::graphics::AutoGraphicsApi as Api;
    #[cfg(feature = "vulkan")]
    use burn::backend::wgpu::graphics::Vulkan as Api;
    use burn::backend::wgpu::{
        RuntimeOptions, WgpuDevice, WgpuInitError, WgpuSetup, graphics::GraphicsApi, try_init_setup,
    };

    use super::record_device_error;

    static USABLE: OnceLock<bool> = OnceLock::new();
    static DEFAULT_BUFFER_SIZE_LIMIT: OnceLock<u64> = OnceLock::new();
    static DEFAULT_HAS_SUBGROUPS: OnceLock<bool> = OnceLock::new();
    #[cfg(all(test, feature = "vulkan"))]
    static CONFIGURED_SETUP: OnceLock<WgpuSetup> = OnceLock::new();

    /// Set up the default GPU at the first call. Without one that works, say so and why.
    pub(super) fn default_device_usable() -> bool {
        *USABLE.get_or_init(|| {
            let setup = RuntimeOptions::try_default()
                .and_then(|options| try_init_setup::<Api>(&WgpuDevice::default(), options));
            let Err(reason) = use_setup(setup) else {
                return true;
            };
            let message = format!(
                "tynx: no usable GPU device found; falling back to the Flex CPU backend \
                 (tried {:?}: {reason})",
                Api::backend()
            );
            log::warn!("{message}");
            // Also print directly: Python and CLI users rarely have a log backend
            // installed, and silent CPU fallback would misrepresent performance.
            eprintln!("{message}");
            false
        })
    }

    /// Take over a device that was set up, or tell why there is none.
    pub(super) fn use_setup(setup: Result<WgpuSetup, WgpuInitError>) -> Result<(), WgpuInitError> {
        let setup = match setup {
            Ok(setup) => setup,
            // Burn may already have initialized the default device lazily; keep using it.
            Err(error @ WgpuInitError::Registration { .. }) => {
                log::warn!("tynx: default wgpu device was not configured by Tynx: {error}");
                return Ok(());
            }
            Err(error) => return Err(error),
        };

        let limits = setup.device.limits();
        let buffer_size_limit = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        let _ = DEFAULT_BUFFER_SIZE_LIMIT.set(buffer_size_limit);
        let features = setup.device.features();
        let _ = DEFAULT_HAS_SUBGROUPS.set(features.contains(wgpu::Features::SUBGROUP));

        setup.device.on_uncaptured_error(Arc::new(|error| {
            record_device_error(error.to_string());
            log::error!("asynchronous wgpu device error: {error}");
        }));

        #[cfg(all(test, feature = "vulkan"))]
        let _ = CONFIGURED_SETUP.set(setup);
        Ok(())
    }

    /// Whether the default GPU was set up before. This does not do it.
    pub(super) fn default_device_configured() -> bool {
        USABLE.get() == Some(&true)
    }

    /// Whether that is known.
    pub(super) fn default_device_lacks_subgroups() -> bool {
        DEFAULT_HAS_SUBGROUPS.get() == Some(&false)
    }

    pub(super) fn default_buffer_size_limit() -> Option<u64> {
        DEFAULT_BUFFER_SIZE_LIMIT.get().copied()
    }

    #[cfg(all(test, feature = "vulkan"))]
    pub(super) fn configured_setup() -> &'static burn::backend::wgpu::WgpuSetup {
        CONFIGURED_SETUP
            .get()
            .expect("default_device must initialize the CubeCL wgpu setup first")
    }
}

/// The process-default execution device, verified usable.
///
/// With a GPU backend compiled in, [`Device::default`](burn::tensor::Device::default) prefers
/// the GPU but aborts deep in the device server when it cannot be set up: there is no adapter
/// (headless hosts, containers, CI), or its driver gives no device that can compute. This sets it
/// up once per process and falls back to the Flex CPU device with a warning instead of crashing.
pub fn default_device() -> burn::tensor::Device {
    #[cfg(feature = "guess")]
    crate::kernels::register_guesses();
    #[cfg(all(
        any(feature = "wgpu", feature = "vulkan"),
        feature = "flex",
        not(target_family = "wasm")
    ))]
    {
        if !probe::default_device_usable() {
            return burn::tensor::Device::flex();
        }
    }
    burn::tensor::Device::default()
}

/// Seed the random numbers of all devices.
///
/// This creates no device. A program that computes on the device of an engine, for example, would
/// otherwise get a second one that it never uses.
#[cfg(not(target_family = "wasm"))]
pub fn seed(seed: u64) {
    #[cfg(all(any(feature = "wgpu", feature = "vulkan"), feature = "flex"))]
    {
        if probe::default_device_configured() {
            // This also finishes its queued work, which has to get numbers of the old seed.
            burn::tensor::Device::default().seed(seed);
        }
        // All GPU devices share this state, also the one of an engine.
        cubek_random::seed(seed);
    }
    if let Some(host) = host_device() {
        host.seed(seed);
    }
}

/// Whether `device` can compute in `dtype`, not only store it.
///
/// This is Burn's report for the backend, narrowed for an engine-owned WGPU device registered
/// by `ExternalWgpuContext`: CubeCL derives half precision from the adapter, while kernels can
/// only use what the engine enabled on its device.
pub fn supports_dtype(device: &burn::tensor::Device, dtype: DType) -> bool {
    #[cfg(all(feature = "external-wgpu", feature = "wgpu"))]
    if dtype == DType::F16
        && let Some(features) = engine_features(device)
    {
        return features.f16;
    }
    device.supports_dtype(dtype)
}

/// Whether Burn adds up all values of a result on one thread of `device`.
///
/// Its better kernels for a sum need subgroups, and in a browser it does not take them.
pub(crate) fn sums_on_one_thread(device: &burn::tensor::Device) -> bool {
    if cfg!(target_family = "wasm") {
        return !is_host(device);
    }
    #[cfg(all(feature = "external-wgpu", feature = "wgpu"))]
    if let Some(features) = engine_features(device) {
        return !features.subgroups;
    }
    #[cfg(all(
        any(feature = "wgpu", feature = "vulkan"),
        feature = "flex",
        not(target_family = "wasm")
    ))]
    if probe::default_device_lacks_subgroups() {
        return device.clone().inner() == burn::tensor::Device::default();
    }
    false
}

/// The device whose tensors live in host memory, so that reading one waits for nothing.
///
/// A build without the CPU backend has none.
pub(crate) fn host_device() -> Option<burn::tensor::Device> {
    #[cfg(feature = "flex")]
    return Some(burn::tensor::Device::flex());
    #[cfg(not(feature = "flex"))]
    return None;
}

/// Whether tensors of `device` live in host memory.
pub(crate) fn is_host(device: &burn::tensor::Device) -> bool {
    host_device().is_some_and(|host| device.clone().inner() == host)
}

/// Return the maximum single storage allocation for the selected default GPU.
///
/// CPU devices and builds without the WGPU-backed default return `None`. This limit catches
/// statically impossible allocations before CubeCL dispatch; it is not an estimate of currently
/// available device memory.
pub fn allocation_size_limit(device: &burn::tensor::Device) -> Option<u64> {
    #[cfg(all(
        any(feature = "wgpu", feature = "vulkan"),
        feature = "flex",
        not(target_family = "wasm")
    ))]
    {
        let limit = probe::default_buffer_size_limit()?;
        if device == &burn::tensor::Device::default() {
            return Some(limit);
        }
    }
    let _ = device;
    None
}

#[cfg(test)]
mod tests {
    use std::sync::{Mutex, PoisonError};

    use super::{default_device, record_device_error, synchronize, take_device_error};
    use crate::TynxError;

    #[cfg(any(feature = "wgpu", feature = "vulkan"))]
    trait FusionBackendMarker {}

    #[cfg(any(feature = "wgpu", feature = "vulkan"))]
    impl<B: burn_fusion::FusionBackend> FusionBackendMarker for burn_fusion::Fusion<B> {}

    #[cfg(any(feature = "wgpu", feature = "vulkan"))]
    fn assert_fusion_backend<B: FusionBackendMarker>() {}

    #[cfg(feature = "wgpu")]
    #[test]
    fn wgpu_backend_is_fusion_wrapped() {
        assert_fusion_backend::<burn::backend::wgpu::Wgpu>();
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_backend_is_fusion_wrapped() {
        // Burn 0.22 selects the graphics API through the device; `Vulkan` only aliases `Wgpu`.
        assert_fusion_backend::<burn::backend::wgpu::Wgpu>();
    }

    #[cfg(all(
        any(feature = "wgpu", feature = "vulkan"),
        feature = "flex",
        not(target_family = "wasm")
    ))]
    #[test]
    fn only_a_device_that_exists_already_survives_a_failed_setup() {
        use burn::backend::wgpu::{WgpuDevice, WgpuInitError};

        use super::probe::use_setup;

        let message = || "the reason".to_string();
        let exists = WgpuInitError::Registration { message: message() };
        assert!(use_setup(Err(exists)).is_ok());
        for error in [
            WgpuInitError::RequestDevice { message: message() },
            WgpuInitError::AdapterUnavailable {
                device: WgpuDevice::default(),
                message: message(),
            },
            WgpuInitError::InvalidConfiguration { message: message() },
        ] {
            let error = use_setup(Err(error)).unwrap_err().to_string();
            assert!(error.contains("the reason"), "{error}");
        }
    }

    #[test]
    fn default_device_never_panics() {
        let device = default_device();
        let tensor = burn::tensor::Tensor::<1>::from_data(
            burn::tensor::TensorData::new(vec![2.0_f32], [1]),
            (&device, burn::tensor::DType::F32),
        );
        assert_eq!(tensor.into_data().try_to_vec::<f32>().unwrap(), vec![2.0]);
    }

    // Serializes the tests that inject errors into the process-wide slot.
    static INJECTED_ERRORS: Mutex<()> = Mutex::new(());

    #[test]
    fn asynchronous_device_errors_can_be_observed_once() {
        let _slot = INJECTED_ERRORS
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let _ = take_device_error();
        record_device_error("Out of Memory".to_string());
        record_device_error("cascading validation error".to_string());

        assert_eq!(
            synchronize(&default_device()),
            Err(TynxError::AsynchronousDevice("Out of Memory".to_string()))
        );
        assert_eq!(take_device_error(), None);
    }

    #[cfg(any(feature = "wgpu", feature = "vulkan"))]
    #[test]
    fn synchronizing_another_device_leaves_the_default_device_error_pending() {
        let _slot = INJECTED_ERRORS
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let _ = take_device_error();
        record_device_error("Out of Memory".to_string());

        assert_eq!(synchronize(&burn::tensor::Device::flex()), Ok(()));
        assert_eq!(
            synchronize(&burn::tensor::Device::default()),
            Err(TynxError::AsynchronousDevice("Out of Memory".to_string()))
        );
        assert_eq!(take_device_error(), None);
    }

    #[cfg(all(feature = "vulkan", not(target_family = "wasm")))]
    #[test]
    fn allocation_limit_matches_configured_vulkan_storage_limits() {
        let device = default_device();
        let limits = super::probe::configured_setup().device.limits();
        let expected = limits
            .max_buffer_size
            .min(limits.max_storage_buffer_binding_size);
        assert_eq!(super::allocation_size_limit(&device), Some(expected));
    }

    #[cfg(all(feature = "vulkan", not(target_family = "wasm")))]
    #[test]
    #[ignore = "requires a dedicated Vulkan GPU and deliberately exhausts its memory"]
    fn real_vulkan_oom_is_reported_and_the_device_recovers() {
        const ALLOCATION_BYTES: u64 = 256 * 1024 * 1024;
        const MAX_ALLOCATIONS: usize = 512;

        assert!(
            super::probe::default_device_usable(),
            "the OOM acceptance test requires a usable Vulkan GPU"
        );
        let burn_device = default_device();
        let setup = super::probe::configured_setup();
        let adapter = setup.adapter.get_info();
        assert_eq!(
            adapter.device_type,
            wgpu::DeviceType::DiscreteGpu,
            "refusing to exhaust memory on non-discrete adapter {:?}",
            adapter.name
        );

        let _ = take_device_error();
        let allocation_size = ALLOCATION_BYTES.min(setup.device.limits().max_buffer_size);
        let mut buffers = Vec::new();
        for _ in 0..MAX_ALLOCATIONS {
            buffers.push(setup.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("tynx forced OOM acceptance allocation"),
                size: allocation_size,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
            setup.device.poll(wgpu::PollType::Poll).unwrap();
            if super::LAST_DEVICE_ERROR
                .lock()
                .expect("device error mutex must not be poisoned")
                .is_some()
            {
                break;
            }
        }

        assert_eq!(
            synchronize(&burn_device),
            Err(TynxError::AsynchronousDevice("Out of Memory".to_string()))
        );

        drop(buffers);
        setup
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();

        let tensor = burn::tensor::Tensor::<1>::from_data(
            burn::tensor::TensorData::new(vec![2.0_f32], [1]),
            (&burn_device, burn::tensor::DType::F32),
        );
        assert_eq!(tensor.into_data().try_to_vec::<f32>().unwrap(), vec![2.0]);
        assert_eq!(take_device_error(), None);
    }
}

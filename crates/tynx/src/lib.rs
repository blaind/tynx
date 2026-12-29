#![forbid(unsafe_code)]

mod device;
mod error;
mod external;
#[cfg(all(feature = "external-wgpu", feature = "wgpu"))]
mod external_wgpu;
mod host;
mod initializer;
mod interpreter;
#[cfg(feature = "guess")]
mod kernels;
mod session;
mod sums;
mod tensor;
mod value;
mod workspace;

#[cfg(feature = "training")]
pub use burn::tensor::Gradients;
pub use burn::tensor::{BoolStore, DType, Device, Distribution, Slice, TensorData};
#[cfg(not(target_family = "wasm"))]
pub use device::seed;
pub use device::{
    allocation_size_limit, default_device, supports_dtype, synchronize,
    synchronize_initialized_default_device, take_device_error,
};
pub use error::{Result, TynxError};
pub use external::{
    AcquiredExternalTensorDescriptor, DeviceContextCapability, ExternalAccess, ExternalBufferLease,
    ExternalBufferUsage, ExternalSubmission, ExternalTensorDescriptor, ExternalTensorRetention,
    SubmissionToken, ValidatedExternalTensorDescriptor,
};
#[cfg(all(feature = "external-wgpu", feature = "wgpu"))]
pub use external_wgpu::{ExternalBufferRelease, ExternalWgpuContext};
pub use initializer::InitializerId;
pub use interpreter::{
    Env,
    binary::prelu_values as execute_onnx_prelu,
    convolution::{
        conv_transpose1d_values as execute_onnx_conv_transpose1d,
        conv_transpose2d_values as execute_onnx_conv_transpose2d,
        conv_transpose3d_values as execute_onnx_conv_transpose3d,
        conv1d_values as execute_onnx_conv1d, conv3d_values as execute_onnx_conv3d,
    },
    execute,
    gather::gather_values as execute_onnx_gather,
    grid_sample::{GridSampleMode, GridSamplePaddingMode, grid_sample_values},
    matrix::matmul_values as execute_onnx_matmul,
    normalization::{
        group_normalization_values as execute_onnx_group_normalization,
        instance_normalization_values as execute_onnx_instance_normalization,
        layer_normalization_values as execute_onnx_layer_normalization,
    },
    passes_input_on,
    spatial::padding2d as resolve_onnx_padding2d,
};
pub use onnx_ir;
pub use session::{CancelToken, PreparedSession, RunOptions, Session};
pub use tensor::{DynBool, DynInt, DynTensor, MAX_RANK};
pub use value::{Scalar, Value};

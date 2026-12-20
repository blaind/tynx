# Changelog

User-visible changes to the `tynx` Rust crate, the `tynx` Python package and the build requirements.
Entries under "Breaking changes" need a change in code that uses Tynx.

## [Unreleased]

### Breaking changes

- **Rust:** `TynxError` has two new variants, `Cancelled` and `WorkspaceLimit { node, live_bytes,
  limit }`. The enum is not `#[non_exhaustive]`, so an exhaustive `match` on it no longer compiles:
  add an arm for each or a wildcard arm. Only `PreparedSession::run_with` returns them. (#117)
- **Rust:** the Burn types that `tynx` re-exports now come from Burn 0.22.1. `TensorData` no longer
  has public `bytes`, `shape` and `dtype` fields: call `bytes()`, `shape()`, `dtype()` or
  `into_parts()`. `TensorData::to_vec` and `into_vec` are deprecated: call `try_to_vec` and
  `try_into_vec`. `Device::wgpu_async` no longer exists: call `Device::wgpu_options().init_async()`.
  (#108)
- **Rust:** `tynx::onnx_ir` is now onnx-ir 0.22.0. Code that builds or matches node configurations
  must follow its changes: the `ConvTranspose1dConfig`, `ConvTranspose2dConfig` and
  `ConvTranspose3dConfig` constructors take two more arguments (`auto_pad`, `output_shape`);
  `ReduceConfig` has `axes: ReduceAxes` and `noop_with_empty_axes` instead of `dims`;
  `Col2ImConfig::image_shape` and `block_shape` are `Col2ImShape`; `TriluConfig::diagonal` is
  `TriluDiagonal`; `RangeInput` has a new `StaticFloat` variant; `LpPool1dConfig::p` and
  `LpPool2dConfig::p` are `f64`; `GlobalMaxPoolNode` moved from `node::unsupported` to
  `node::global_max_pool`; `node::einsum::ParsedEinsum` is no longer public. (#108)
- **ONNX:** a model that uses `Scan` at opset 8 no longer loads; `Session::from_bytes` returns
  `TynxError::Parse`. Before, it loaded and ran. onnx-ir 0.22.0 supports `Scan` from opset 9.
  Re-export the model at opset 9 or later. (#108)
- **Python:** `Tensor.cast(dtype)`, `Tensor.to(dtype=...)` and `Tensor.to()` return the tensor
  itself when the requested dtype is the one it already has. Before, they returned a new tensor. For
  a `Parameter` the old result was a separate non-leaf tensor holding the value at the time of the
  call; the new result is the `Parameter` itself, so it follows later `copy_` and optimizer updates,
  and under `no_grad()` it still reports `requires_grad=True`. Call `detach()` where a separate
  tensor is needed. (#109)
- **Python embedding (Rust API of `tynx-python`):** `wrap_external_tensor` keeps the dtype of the
  tensor it receives: an F16 tensor becomes a `float16` Python tensor, and a dtype other than F32 or
  F16 returns `TypeError`. Before, every tensor was wrapped as `float32` whatever its storage.
  (#109)

Engine buffer sharing (the `external-wgpu` feature). These concern only a host that shares its
wgpu device and buffers with Tynx:

- `ExternalWgpuContext::from_vulkan_setup` is removed. Create the context with `from_wgpu_setup` or
  `from_wgpu_handles`. Adoption now needs WGSL kernels: in a build that also enables `vulkan`,
  adopting a buffer on a Vulkan adapter where CubeCL runs SPIR-V kernels returns
  `TynxError::ExternalTensor`. (#108)
- `ExternalWgpuContext` is compiled only when both `external-wgpu` and `wgpu` are enabled. Before,
  `external-wgpu` with `vulkan` alone was enough. Add `wgpu` to the feature list; without it the
  type is missing and the import fails to compile. (#108)
- An engine buffer must be created with `STORAGE | COPY_SRC | COPY_DST` usage. Before, `STORAGE` was
  enough. A buffer that lacks one of the three is refused when it is adopted, with
  `ExternalTensor("CubeCL rejected external buffer: ...")`. (#108)
- `adopt_f32_write` requires a descriptor validated with `validate_read_write_dense`. Before, it
  accepted a read-only descriptor and behaved exactly like `adopt_f32`. (#109)
- Operations on an adopted tensor never write into the engine buffer, for read-only and writable
  adoptions alike; they return new tensors. Before, Burn could reuse an adopted buffer for an
  operation's output when nothing else held the tensor, and the 0.2.0 docs told callers to fill a
  writable adoption with in-place operations. Write into engine storage with `copy_f32_into`,
  `copy_f16_into` or `copy_i32_into` only. (#109)
- `copy_f32_into` refuses a destination that is not a tensor this context adopted for writing, or a
  view of one. Before, any f32 tensor on the context device was accepted, including a read-only
  adoption. (#109)
- An adopted view must start at a multiple of the new `ExternalWgpuContext::offset_alignment()`: the
  larger of the device's storage offset alignment and the alignment CubeCL registers buffers at (the
  rustdoc gives 64 instead of 32 on an RTX 5090 under Vulkan, and 256 under WebGPU default limits).
  Leases from `lease_buffer` carry that value, so `validate_read_only_dense` and
  `validate_read_write_dense` reject offsets that 0.2.0 validated. Before, the lease carried the
  storage offset alignment alone. (#109)
- `reclaim_unused_external_buffers` returns an error and releases nothing while a CubeCL stream on
  the device is recording a graph. Before, it had no such failure. Call it again later, or call the
  new `release_unused_external_buffers`, which reports that case as
  `ExternalBufferRelease::Deferred` instead of an error. (#114)
- On wasm, `from_wgpu_setup` and `from_wgpu_handles` return an error unless the engine's WebGPU
  device was created with `wgpu::Features::TIMESTAMP_QUERY`. Before, the context was created and
  CubeCL panicked in the browser when it first timed a kernel. Request the `timestamp-query` feature
  when creating the device. (#109)
- Wgpu is pinned to `=30.0.1` (was `=29.0.3`). An engine that shares its device, queue and buffers
  with Tynx must use wgpu 30.0.1, the version Bevy 0.20 uses (0.2.0 matched Bevy 0.19). (#108)
- A workspace that depends on `tynx` with this feature must replace its CubeCL patch table. Before:
  `[patch."https://github.com/tracel-ai/cubecl"]` pointing 16 CubeCL crates at `blaind/cubecl` rev
  `74718177`. Now: `[patch.crates-io]` pointing the 21 CubeCL crates listed in Tynx's root
  `Cargo.toml` at `https://github.com/blaind/cubecl` rev `75695c5317d60df68343f97282ada2c4bebb722c`.
  Cargo ignores the patch table of a dependency, so the consuming workspace needs its own copy.
  (#108, #109, #114)

### Added

- **Rust:** `PreparedSession::run_with(env, &RunOptions)` with
  `RunOptions::with_cancel(CancelToken)` and `RunOptions::with_workspace_limit(bytes)`. A cancelled
  run returns `TynxError::Cancelled`; the token is checked before every graph node, inside `If`,
  `Loop` and `Scan` bodies and once per LSTM, GRU and RNN step, and a kernel that is already running
  is not interrupted. A run whose retained tensor values exceed the limit returns
  `TynxError::WorkspaceLimit` naming the node; the count covers the run's inputs and the node
  outputs a later node or a graph output still needs, not the model's own values or a kernel's
  temporaries. The session can run again after either error. `PreparedSession::run` is unchanged.
  (#117)
- **Rust:** `tynx::supports_dtype(device, dtype)` reports whether a device can compute in a dtype.
  It corrects Burn's answer for an engine device registered through `ExternalWgpuContext` that was
  created without `SHADER_F16`. (#109)
- **Rust:** `tynx::grid_sample_values(input, grid, mode, padding_mode, align_corners)` with the
  enums `GridSampleMode { Bilinear, Nearest, Bicubic }` and `GridSamplePaddingMode { Zeros, Border,
  Reflection }`, for rank-4 images and rank-5 volumes. (#104)
- **Rust:** `DynTensor::is_tracked()` (with the `training` feature), `DynInt::inner()` and
  `DynInt::to_autodiff()`. (#108, #109)
- **Rust:** Cargo features `multithread` (Rayon threads in the Flex CPU backend), `simd` (Flex SIMD
  kernels) and `x86-v4` (AVX-512 matrix kernels, selected at run time on CPUs that have them; off by
  default). (#111)
- **Rust, `external-wgpu`:** engine buffers holding `F16` and `I32` data can be adopted without
  casting. `validate_read_only_dense` and `validate_read_write_dense` accept `F32`, `F16` and `I32`
  descriptors (before: `F32` only). New methods: `adopt_f16`, `adopt_i32`, `adopt_f16_write`,
  `adopt_i32_write`, `copy_f16_into`, `copy_i32_into`, and with `training` `adopt_f16_training` and
  `adopt_i32_training`. `F16` needs a device created with `SHADER_F16`. (#109)
- **Rust, `external-wgpu`:** `ExternalWgpuContext::supports_dtype(dtype)`, `offset_alignment()`,
  `max_binding_bytes()` and `AcquiredExternalTensorDescriptor::access()`. (#109)
- **Rust, `external-wgpu`:** `ExternalWgpuContext::release_unused_external_buffers()` hands adopted
  buffers that nothing holds back to their owners without waiting for the device, and returns
  `ExternalBufferRelease::Released { released, remaining }` or `ExternalBufferRelease::Deferred`. A
  buffer goes back once Tynx's work on it has been submitted to the queue, not once it has finished;
  use `reclaim_unused_external_buffers` where the owner needs the work finished. (#114)
- **Rust, `external-wgpu`:** `ExternalWgpuContext::reclaim_unused_external_buffers_async()`, the
  same reclaim for targets that cannot block, such as wasm in a browser. (#109)
- **ONNX:** `LSTM` with `direction="bidirectional"`. Before, it returned
  `UnsupportedOp("bidirectional LSTM")`. (#112)
- **ONNX:** `Resize` on rank-3 (NCW) tensors. Before, only rank 4 (NCHW) was accepted. (#112)
- **ONNX:** `Concat` accepts a shape value together with tensors and produces an int64 tensor.
  (#108)
- **Python:** `float16` tensors for eager inference: `dtype="float16"` on `tynx.tensor`,
  `Tensor(...)`, `empty`, `full`, `zeros`, `ones`, `rand`, `randn`, `rand_like`, `randn_like` and
  `arange`; the constant `tynx.float16`; NumPy `float16` arrays in and out; `float16` `Parameter`
  and `Buffer` state. `float16` computes only with `float16` operands and Python scalars, carries no
  gradients, is not captured by `tynx.compile`, and raises `TypeError` on a device without
  half-precision kernels. `docs/python-training.md` lists the supported operations. (#115)
- **Python:** `Tensor.float()`, `Tensor.half()`, `Tensor.long()` and `Tensor.bool()`, equal to
  `cast("float32")`, `cast("float16")`, `cast("int64")` and `cast("bool")`. (#109, #115)
- **Python:** `Tensor.sin()` and `Tensor.cos()`, differentiable and captured by `tynx.compile`.
  (#99)
- **Python:** `tynx.roll(input, shifts, dims=None)`. (#103)
- **Python:** `tynx.meshgrid(*tensors, indexing=None)`; `indexing` defaults to `"ij"`. (#105)
- **Python:** `tynx.nn.functional.grid_sample(input, grid, mode="bilinear", padding_mode="zeros",
  align_corners=None)` for rank-4 and rank-5 `float32` input. Gradients are supported for rank-4
  bilinear sampling only; the other modes raise `NotImplementedError` when an input requires grad.
  (#104)
- **Python:** `tynx.nn.SiLU`, `tynx.nn.functional.silu`, and an `inplace=False` argument on
  `nn.ReLU` and `nn.SiLU` (`inplace=True` raises `NotImplementedError`). (#99)
- **Python:** `nn.Module.half()`, `nn.Module.float()` and `nn.Module.to(dtype=...)` convert every
  floating-point `Parameter` and `Buffer` in place and keep each object's identity.
  `Module.to(device)` raises `NotImplementedError`. (#115)
- **Python:** `nn.Linear(..., dtype="float16")`, and `nn.init` functions accept `float16` state.
  `Linear` requires its input dtype to equal its weight dtype. (#115)
- **Python:** the `tynx.experimental` package with
  `tynx.experimental.nn.FourierFeatures(in_features, *, num_frequencies, include_input=True)`, at
  most 20 bands, or 7 for `float16` input. Experimental APIs may change between minor releases.
  (#99, #115)
- **Python:** tensors handed over by an embedding host can hold `int32`. `Tensor.dtype` can now
  report `"float16"` and `"int32"` in addition to `"float32"`, `"int64"` and `"bool"`. `int32`
  tensors compute only with `int32` operands (`+`, `-`, `*`, negation, `abs`, comparisons, extrema,
  `where`, views; `sum` returns `int64`) and convert with `cast()` or `long()`. Tensors cannot be
  cast to `int32`. (#109)
- **Python:** type stub aliases `FloatDType`, `StorageDType` and `ReportedDType`; `TensorDType`
  includes `"float16"`; `Tensor.dtype` is typed as `ReportedDType` instead of `str`. (#109, #115)
- **Python embedding (Rust API of `tynx-python`):** `wrap_external_int_tensor` and
  `external_int_copy_source` for integer tensors; `external_copy_source` now returns `float16`
  tensors as `float16` instead of refusing them. (#109)

### Changed

- **Rust:** default features are `["flex", "multithread", "simd"]` (was `["flex"]`). In a default
  build the Flex CPU backend now uses Rayon threads and SIMD kernels; before, it ran on one thread.
  Bound the thread count with `RAYON_NUM_THREADS` or by calling inside `ThreadPool::install`. A
  build with `default-features = false` stays single-threaded unless it names the two features.
  (#111)
- **Rust:** `synchronize(device)` returns and clears a pending asynchronous device error only when
  `device` is the process-default device. Before, synchronizing any device, such as Flex or an
  engine device, returned the default GPU's error and consumed it. (#113)
- **Rust:** support for 8-bit and 16-bit integer tensors is decided by asking the device. Before,
  `Value::from_tensor_data` refused `I8`, `I16`, `U8` and `U16` on every device except Flex, and
  `DynInt::empty`, `random`, `arange` and `full` did not check. Now all of them return
  `UnsupportedOp` exactly when the device cannot store the dtype, so uploads succeed on GPU devices
  that can. (#113)
- **Rust, `external-wgpu`:** `reclaim_unused_external_buffers` releases adopted buffers only and
  leaves CubeCL's own memory pools alone. Before, it ran CubeCL's full memory cleanup on every call.
  (#114)
- **Rust, `external-wgpu`:** `adopt_f32`, `adopt_f32_write` and `adopt_f32_training` refuse a
  descriptor whose dtype is not `F32`, and every adoption refuses, before registering anything, a
  view whose length rounded up to whole 32-bit words passes the end of the buffer or exceeds
  `max_binding_bytes()`. (#109)
- **Rust, `external-wgpu`:** `from_wgpu_setup` and `from_wgpu_handles` return
  `ExternalTensor("CubeCL could not register the engine device: ...")` when CubeCL refuses the
  device. (#108)
- **Rust, `external-wgpu`:** the engine keeps its own wgpu error and device-lost callbacks on a
  device it owns. An engine that loses its device should report it with
  `cubecl::wgpu::report_device_lost`, which is new in the CubeCL fork. (#108)
- **ONNX:** 39 models of the ONNX node test suite that `Session::from_bytes` rejected at 0.2.0 now
  load and return their error from `prepare` or `run` instead. They cover `TopK` with `largest=0`,
  `ConvTranspose` with `auto_pad` or `output_shape`, `Col2Im`, `NonMaxSuppression`, `Unique`,
  `Upsample`, four `Einsum` forms, inverse `DFT`, the optimizer operators and three `ai.onnx.ml`
  operators. Code that tested support by loading a model must also prepare and run it. (#108)
- **ONNX:** `Attention` follows the ONNX 1.22 definition. The soft cap is applied to the query-key
  product before the masks (before: after them, so masked positions became `-softcap` instead of
  staying at negative infinity). In grouped-query attention each key-value head serves consecutive
  query heads, `[h0, h0, h1, h1]` (before: `[h0, h1, h0, h1]`). The causal mask is offset by the
  length of the past keys. The optional fourth output for `MatmulAfterSoftcap` is the soft-capped
  product and for `MatmulPlusAttentionMask` the soft-capped product plus masks. (#108)
- **ONNX:** `LpNormalization` returns 0 for a slice whose norm is 0. Before, it returned NaN. (#108)
- **ONNX:** `QLinearMatMul` clamps the requantized product to the range of the output type, for
  example to -128 for int8. Before, it cast without clamping. (#108)
- **ONNX:** `Resize` computes the output size from `scales` as `floor(input * scale)` in float32,
  and the `half_pixel`, `pytorch_half_pixel` and `asymmetric` source coordinates in float32. Before,
  both used float64. Example: an axis of length 10 with scale 0.7 gives 7 elements (before: 6); with
  scale 1/300 and `asymmetric`, output index 1 reads source index 300 (before: 299). (#112)
- **ONNX:** `Resize` returns `UnsupportedOp` when full-rank `sizes` or `scales` change the batch or
  channel dimension (before: those two entries were ignored), and a `Shape` error when a spatial
  input dimension is 0 or a scale produces a dimension below 1. (#112)
- **ONNX:** `STFT` with a frame length that is not a power of two uses exact values where the
  transform angle is a multiple of a quarter turn. The imaginary part of a real signal is exactly 0
  at the DC and Nyquist bins (before: around 1e-15 with a sign that depended on the data). A graph
  that branches on that sign, as an exported `atan2` does, changes its output. (#112)
- **ONNX:** the texts of errors that come from onnx-ir changed with the upgrade, for example the
  message for a model without a default-domain opset import. The opset limit is unchanged (default
  domain 1 to 24). Do not match on message text. (#108)
- **Python:** CPU execution uses multiple threads by default (see the default features above). Set
  `RAYON_NUM_THREADS` to bound it. (#111)
- **Python:** in `tynx.compile`, a `cast()`, `to()`, `float()`, `long()` or `bool()` call that does
  not change the dtype no longer stops capture. Before, any `cast()` or `to()` made the whole
  function run eagerly, or raise with `fullgraph=True`. A call that changes the dtype still does.
  Calls with `float16` or `int32` tensor arguments, or that read `float16` parameter state, run
  eagerly for that call only, with one `RuntimeWarning`, and keep the graphs captured for other
  calls. (#109, #115)
- **Python embedding (`tynx-python` crate):** the Python limited API (`pyo3/abi3-py39`) is behind a
  new default Cargo feature, `abi3`. A host that builds the crate with `default-features = false` no
  longer gets the limited API unless it enables `abi3`. Wheels are unchanged. (#108)
- **WASM:** `Session.withWebGpu` rejects with an `Error` when the WebGPU device cannot be
  initialized, and every WebGPU session after the first reuses the first session's device. The
  JavaScript API has no signature change. (#108)
- **Python:** the wheel is larger. The Linux x86-64 wheel is 25.1 MiB (0.2.0: 17.9 MiB), from the
  GPU kernel libraries of Burn 0.22. The release check allows 30 MiB (was 20). (#108)

### Fixed

- **Rust, `external-wgpu`:** a read-only adopted buffer could be overwritten by the output of an
  operation on its tensor (the pull request shows `relu().mul_scalar(3)` on an adopted `[1, -2, 3,
  -4]` leaving `[3, 0, 9, 0]` in the engine buffer). Adopted buffers are no longer reused for
  outputs. (#109)
- **ONNX:** `ScatterND` and `ScatterElements` with a reduction (`add`, `mul`, `min`, `max`) apply
  every update when indices repeat. Before, repeated indices were undefined and on WGPU only one of
  the colliding updates took effect. Plain assignment with repeated indices stays undefined, as in
  ONNX. (#113)
- **ONNX:** `ScatterND` and `ScatterElements` accept boolean data. Before, they panicked inside
  Burn. `add` and `max` act as logical or, `mul` and `min` as logical and. (#113)
- **ONNX:** `GridSample` with `mode="nearest"` on rank-4 input works on WGPU devices. Before, it
  panicked there when the output was read; Flex was not affected. (#113)
- **ONNX:** `Cast`, `CastLike`, `QuantizeLinear`, `QLinearMatMul`, `EyeLike`, `ConstantOfShape`,
  `OneHot` and `Pad` return `UnsupportedOp` for an 8-bit or 16-bit integer dtype the device cannot
  store. Before, on WGPU devices using WGSL the kernel failed to compile and the failure appeared as
  a panic when the result was read. (#113)
- **ONNX:** `Pow` with an integer base and a whole, non-negative float exponent computes exact
  integer powers. Before, it used a float power and truncated, which on WGPU gave 124 for `5 **
  3.0`. Fractional and negative exponents still truncate the float power. (#113)
- **ONNX:** `Loop` and `Scan` give stacked scalar scan outputs the element type declared by the
  body. Before, they were float64. (#108)
- **ONNX:** `LSTM` returns zero final states for a batch entry whose sequence length is 0. Before,
  such an entry kept its initial state. (#112)
- **ONNX:** `GatherND` and `ScatterND` handle an empty set of index tuples: `GatherND` returns an
  empty result with the right shape and dtype, `ScatterND` returns the data unchanged. `ScatterND`
  now checks the shape and dtype of `updates` and returns `Shape` or `TypeMismatch` errors. (#112)
- **ONNX:** a `Resize` whose requested output exceeds 2^31 - 1 elements returns a `Shape` error.
  Before, it tried to allocate the index buffers, which could abort the process. (#112)
- **ONNX:** on the unchanged models of the ONNX node test suite, 10 cases that panicked now return a
  `Parse` error from `Session::from_bytes` (expanded `AffineGrid`, `If` and `Loop` with sequence or
  optional values, interleaved `RotaryEmbedding`), 3 expanded `RotaryEmbedding` cases that panicked
  now pass, and 19 `LayerNormalization` cases that failed to load now pass. (#108)

### Performance

- **Rust, Python:** Flex CPU kernels run on Rayon threads with SIMD by default. Measured in the pull
  request on a Ryzen 9 9950X3D: Conv1d over `[1, 128, 12961]` with a 128x128x11 kernel takes 11.3 ms
  on four threads, down from 37.9 ms. (#111)
- **Python:** a function compiled with `tynx.compile` drops each intermediate value after its last
  use during replay. Measured in the pull request on a per-pixel MLP over 1920x1080 inputs on an RTX
  5090 through Vulkan: 4.19 ms per frame, down from 6.25 ms. (#110)
- **Rust, `external-wgpu`:** reclaiming adopted buffers no longer makes CubeCL allocate its working
  memory again on the next frame. Measured in the pull request on an RTX 5090 for a host that adopts
  and reclaims every frame: 4.2 ms per frame, down from 20 ms. `release_unused_external_buffers`
  also avoids waiting for the device. (#114)
- **Python:** `nn.Linear` in eager mode lets Burn combine the bias addition and a following
  activation with the matrix product in one kernel. Measured in the pull request on the same MLP:
  3.95 ms, down from 4.94 ms, in float32. (#115)
- **ONNX:** `ScatterND` and `ScatterElements` with `mul`, `min` or `max` now run one GPU thread per
  output row, so a reduction into few rows is slower on the GPU than before. This is the cost of the
  duplicate-index fix above. (#113)

### Build and dependencies

- Burn: `0.22.1` from crates.io (was a pinned git revision, `78f10ae`, version 0.22.0-pre.1). (#108)
- onnx-ir: `0.22.0` from crates.io (was a pinned git revision of burn-onnx, `af2dfb4`, version
  0.22.0-pre.1). (#108)
- CubeCL: `0.11.4` (was 0.11.0-pre.1 from a fork of a git revision). The workspace still redirects
  every CubeCL crate to `blaind/cubecl`, now through `[patch.crates-io]` at rev `75695c53`, which is
  CubeCL v0.11.4 plus the eight patches in `patches/cubecl-external-wgpu/` (was six patches on an
  unreleased upstream revision). Only the `external-wgpu` feature needs the fork. (#108, #109, #114)
- wgpu: `=30.0.1` (was `=29.0.3`). (#108)
- Rust toolchain: Tynx declares no `rust-version`. Burn 0.22.1 declares `rust-version = "1.95"` (the
  Burn revision used by 0.2.0 declared 1.92), so Rust 1.95 or newer is required. (#108)
- `external-wgpu` now also enables the optional dependency `cubecl-runtime`, and the crate refuses
  to compile against a CubeCL fork revision that lacks `ManagedMemoryDescriptor::is_external`, so
  that an older fork cannot be selected by mistake. (#109)
- `tynx-python` Cargo features: new `abi3`, `multithread` and `simd`, all three in its default
  features, and `x86-v4`. The crate no longer takes the default features of `tynx`, so a host that
  builds it with `default-features = false` gets the single-threaded Flex backend unless it names
  `multithread` and `simd`. (#108, #111)
- `tynx-wasm` has a new Cargo feature, `external-wgpu`, used by its browser tests of buffer
  adoption. The JavaScript bindings do not adopt buffers. (#109)

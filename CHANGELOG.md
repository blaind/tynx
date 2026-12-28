# Changelog

## [Unreleased]

### Breaking changes

#### Rust

- Prepared runs can wrap an operator failure in `TynxError::Node { node, operator, source }`
  at each level of a nested graph. Display the outer error for the node names and match
  on `error.cause()` to handle the underlying error.
- Exhaustive matches must also handle `TynxError::Cancelled` and
  `TynxError::WorkspaceLimit { node, live_bytes, needed_bytes, limit }`. For a rejected
  allocation, `live_bytes` includes the request. Use `live_bytes.saturating_sub(needed_bytes)`
  for the amount held beforehand.
- With Burn 0.22.1, read `TensorData` through `bytes()`, `shape()`, `dtype()` or `into_parts()`.
  Migrate the deprecated `to_vec` and `into_vec` to `try_to_vec` and `try_into_vec`. Replace
  `Device::wgpu_async` with `Device::wgpu_options().init_async()`. (#108)
- The re-exported `tynx::onnx_ir` now uses onnx-ir 0.22.0. Update code that constructs or
  matches nodes using these types. (#108)

| Type | Migration |
|---|---|
| `ConvTranspose1dConfig`, `ConvTranspose2dConfig`, `ConvTranspose3dConfig` | Pass `auto_pad` and `output_shape` to the constructor. |
| `ReduceConfig` | Replace `dims` with `axes: ReduceAxes` and `noop_with_empty_axes`. |
| `Col2ImConfig` | Use `Col2ImShape` for `image_shape` and `block_shape`. |
| `TriluConfig` | Use `TriluDiagonal` for `diagonal`. |
| `RangeInput` | Handle `StaticFloat`. |
| `LpPool1dConfig`, `LpPool2dConfig` | Use `f64` for `p`. |
| `GlobalMaxPoolNode` | Import it from `node::global_max_pool`. |
| `node::einsum::ParsedEinsum` | This type is now private. |

#### Python and ONNX

- A same-dtype `Tensor.cast(dtype)`, `Tensor.to(dtype=...)` or `Tensor.to()` returns the
  original object. For a `Parameter`, the result follows subsequent optimizer updates and
  retains its `requires_grad` flag even under `no_grad()`. Use `detach()` when a separate
  tensor is needed. (#109)
- In the Rust embedding API, `wrap_external_tensor` preserves float16 and float32 storage
  and raises `TypeError` for other dtypes. (#109)
- Re-export models that use `Scan` at opset 8 with opset 9 or later. Loading the old form
  now returns `TynxError::Parse`. Some other unsupported graphs now fail later. For
  example, `ConvTranspose` with `auto_pad` or `output_shape` can load but fails during
  execution. Check model support by preparing and running it. (#108)

#### Hosts sharing GPU buffers

- Enable both `external-wgpu` and `wgpu`. Replace `ExternalWgpuContext::from_vulkan_setup`
  with `from_wgpu_setup` or `from_wgpu_handles`. Adoption requires WGSL kernels. A Vulkan
  device using CubeCL's SPIR-V kernels returns `TynxError::ExternalTensor`. (#108)
- Use wgpu 30.0.1. Copy the 21 CubeCL entries in the root `[patch.crates-io]` table to the
  consuming workspace. Cargo ignores a dependency's patch table. The previous table of
  16 Git patches at `74718177` is obsolete. The new fork revision is
  `fcda5e3fae93b460d3b64a7b9d53e064778b4587`. (#108, #109, #114)
- Direct users of the fork must set `RuntimeOptions::max_memory` to a cap or `None`.
  Handle the `Result` from the throughput runner's `build_kernel`.
- Create buffers with `STORAGE | COPY_SRC | COPY_DST`. Use a multiple of
  `context.offset_alignment()` for each lease offset. The larger of the device and CubeCL
  alignments applies. Each view, rounded up to whole 32-bit words, must fit in the
  buffer and in `max_binding_bytes()`. (#108, #109)
- Operations always produce a separate result when their input is an adopted buffer.
  For engine writes, validate the descriptor with `validate_read_write_dense`, adopt it
  with the matching `adopt_*_write` method and copy into it using `copy_f32_into`,
  `copy_f16_into` or `copy_i32_into`. The destination must be a writable adoption from
  that context or a view of one. (#109)
- On WebGPU, request `timestamp-query` when creating the engine device. Context creation
  fails without it. (#109)
- During graph recording, blocking reclaim returns an error and releases nothing.
  Retry later or use `release_unused_external_buffers` and handle `Deferred`. (#114)

### Added

#### Rust and JavaScript

- `PreparedSession::run_with` accepts `RunOptions`. Use `with_cancel(CancelToken)` for
  cancellation between nodes and recurrent steps, including inside control-flow bodies.
  A running kernel finishes first. Use `with_workspace_limit(bytes)` to bound retained
  inputs, live outputs and values in nested graphs. The limit excludes prepared model
  weights and kernel temporaries. The session remains reusable after either error. (#117)
- `run_async` and `run_async_with` return futures. Set `with_poll_budget` to yield between
  operations. One kernel may exceed the budget. `PreparedSession::read_outputs` schedules
  reads together and restores declared output types. For a single value, use
  `Value::into_data_async`. Tensor reads have a fallible `try_into_data` method.
- In JavaScript, `Session.runTensors` accepts named inputs and returns named outputs.
  Use `Tensor`, `inputTypes` and `outputTypes` to describe the data. The existing
  single-input `Session.run` signature is unchanged.
- `tynx::supports_dtype` checks whether a device can compute with a dtype.
  `DynTensor::is_tracked()` is available with `training`. Integer tensors expose
  `DynInt::inner()` and `DynInt::to_autodiff()`. (#108, #109)
- `tynx::grid_sample_values` accepts rank-4 images and rank-5 volumes, with
  `GridSampleMode` and `GridSamplePaddingMode`. (#104)

#### External buffers

- Adopt float16 and int32 buffers using `adopt_f16`, `adopt_i32`, their `_write` variants
  or, with the training feature, their `_training` variants. Use `descriptor.access()`
  to inspect access. Float16 needs `SHADER_F16` on the actual device. (#109)
- `ExternalWgpuContext::release_unused_external_buffers()` returns
  `ExternalBufferRelease::Released { released, remaining }` after submission or
  `ExternalBufferRelease::Deferred` during recording. Order subsequent work through the
  same queue. For completion, use `reclaim_unused_external_buffers` or
  `reclaim_unused_external_buffers_async`. Reclaim leaves CubeCL's working pools intact.
  (#109, #114)
- Engines retain their device callbacks and can notify the context with
  `report_device_lost`. Failed device allocations can surface as errors during a run or copy.
- Python embedders can use `wrap_external_int_tensor` and `external_int_copy_source`.
  `external_copy_source` preserves float16 tensors. (#109)

#### Python

- Use `tynx.float16` for eager inference, including factories, NumPy interchange,
  `Parameter`, `Buffer`, `nn.init` and `nn.Linear`. Use matching tensor dtypes or Python
  scalars. Float16 tensors have no gradients and require half-precision kernels.
  See the [training guide](docs/python-training.md) for individual operations. (#115)
- `Tensor.float()`, `.half()`, `.long()` and `.bool()` convert tensor dtypes.
  `nn.Module.half()`, `.float()` and `.to(dtype=...)` preserve parameter and buffer identity
  and accumulated gradients. Moving modules with `.to(device)` remains unsupported.
  (#109, #115)
- Host-supplied int32 tensors support same-dtype arithmetic, comparisons, extrema,
  `where` and views. Their `sum` returns int64. Convert with `cast()` or `long()`.
  Casting other types to int32 remains unsupported. Type stubs expose `FloatDType`,
  `StorageDType`, `ReportedDType` and an expanded `TensorDType`. (#109, #115)
- `Tensor.sin()` and `.cos()` support gradients and capture. Use `nn.SiLU` or
  `nn.functional.silu`. `nn.SiLU` and `nn.ReLU` accept `inplace=False`.
  `tynx.experimental.nn.FourierFeatures` accepts `num_frequencies` up to 20 bands
  for float32 and 7 for float16. (#99, #115)
- Added `tynx.roll`, `tynx.meshgrid` with default indexing `"ij"` and
  `nn.functional.grid_sample` for rank-4 and rank-5 float32 inputs. Gradients are
  supported for rank-4 bilinear sampling only. (#103, #104, #105)

#### ONNX

- Models through opset 27 can use `Upsample`, `RMSNormalization`, `RotaryEmbedding`
  and `NonMaxSuppression`. LSTM supports bidirectional execution.
  LSTM, GRU and RNN accept per-sequence lengths.
- `Resize` supports rank-3 NCW data. `Concat` can combine a shape value with tensors
  into an int64 tensor. (#108, #112)

### Changed

- Flex uses multiple threads and SIMD by default. Set `RAYON_NUM_THREADS` or run inside
  `ThreadPool::install` to bound parallelism. Default features are `flex`,
  `multithread` and `simd`. Opt in to `x86-v4` for runtime-selected AVX-512 kernels. (#111)
- Python operator exceptions name the node and keep their exception class. Failed
  device reads in `tolist()`, `item()` and `numpy()` raise `RuntimeError`.
- Python ONNX inference binds scalars and floating inputs to the graph's declared
  types. It preserves float16 outputs and converts double tensor outputs to float32.
- Same-dtype conversions can stay in a compiled graph. A call with float16 or int32
  tensor arguments or float16 parameter state runs eagerly for that call. Other
  captured signatures stay cached. (#109, #115)
- Prepared sessions reuse weights in control-flow bodies. Long browser reductions
  use shorter steps. The first `Session.withWebGpu` initializes the device, which
  subsequent sessions reuse. Initialization failure rejects the promise. (#108)

### Fixed

- `Range` constructs exactly the checked number of elements. Fractional steps no longer
  add an extra element or stall when the next addition would repeat the current value.
- A graph with no nodes checks input storage against its workspace limit.
  `NonMaxSuppression` checks each new output row before adding it.
- Recurrent networks ignore NaNs in padded steps. LSTM returns zero final states for
  sequences of length zero. (#112, #127)
- Staged float16 and bfloat16 means use float32 for the sum and divisor. On Flex,
  float16 convolutions and transposed convolutions in one, two and three dimensions
  accumulate in float32 and round the output once. This preserves finite results
  when intermediate products overflow float16.
- `Categorical(probs=...)` excludes zero-probability classes. Generators decorated
  with `no_grad` restore the caller's gradient mode between yields. The type stub for
  `no_grad` reflects exception propagation.
- `maximum` and `minimum` propagate NaNs from either operand. Float conversion to
  int64 covers the full range. `Linear` accepts empty batches, and empty tensors
  keep their shapes through reshaping and promotion.
- `Attention` applies the soft cap before masking and accounts for cached keys in
  the causal mask. Grouped-query attention assigns consecutive query heads to each
  key-value head. `LpNormalization` returns zero for a zero-norm slice. (#108)
- `Resize` computes sizes and coordinates in float32. An invalid spatial extent or
  more than 2³¹ − 1 output elements returns a shape error. Changing batch or channel
  dimensions through `sizes` or `scales` remains unsupported. (#112)
- For frame lengths other than powers of two, `STFT` evaluates quarter turns exactly, including
  zero imaginary parts at DC and Nyquist. (#112)
- `ScatterND` and `ScatterElements` apply every repeated-index update with a reduction.
  Plain assignments with duplicate indices remain undefined. Boolean reductions use OR
  for `add` and `max`, AND for `mul` and `min`. Empty index sets work in `GatherND` and
  `ScatterND`. Scatter updates are checked for matching shape and dtype. (#112, #113)
- `QLinearMatMul` clamps to the output type. Integer `Pow` with a whole nonnegative
  float exponent computes integer powers. `Loop` and `Scan` preserve the declared type
  of stacked scalar outputs. (#108, #113)
- Nearest-neighbor `GridSample` works on rank-4 WGPU inputs. Unsupported 8-bit and
  16-bit integer storage returns `UnsupportedOp` before dispatch. Synchronizing another
  device leaves pending default-device errors intact. (#113)

### Performance

- Captured Python graphs release intermediate values after their last use. Eager
  `nn.Linear` can fuse bias and a following activation with the matrix product. (#110, #115)
- GPU scatter reductions using `mul`, `min` or `max` process one output row per thread.
  Reducing into a small number of rows can take longer. (#113)

### Build and dependencies

- CI and release builds allow up to 30 MiB per wheel, up from 20 MiB.

- Burn 0.22.1 requires Rust 1.95 or newer. The workspace uses onnx-ir 0.22.0 and
  wgpu 30.0.1. (#108)
- The `guess` feature requires the CubeCL fork. `external-wgpu` enables it.
  Consumers using only `wgpu` or `vulkan` can depend on released CubeCL. The fork's
  [patch record](patches/cubecl-external-wgpu/README.md) lists its changes.
- `tynx-python` enables `extension-module` and `abi3` by default. Its dependency on
  `tynx` enables Flex defaults even with the Python crate's defaults disabled.
  Embedding hosts can disable the limited Python ABI. (#108)
- `tynx-wasm` has an `external-wgpu` feature for browser adoption tests. JavaScript
  sessions do not expose buffer adoption. (#109)

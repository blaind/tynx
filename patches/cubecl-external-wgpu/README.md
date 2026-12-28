# CubeCL external WGPU patch series

These twenty patches are the reviewable source record for the CubeCL changes in
the pinned commit. Most of them are what Tynx's `external-wgpu` adapter needs:
registering a buffer another wgpu user allocated as a CubeCL handle that operations
never write their output over, releasing unused registrations without emptying
CubeCL's own memory pools and reporting how many went back and how many remain,
leaving the error and device-lost callbacks of a device CubeCL did not create to its
owner, failing every read of what depends on an allocation the device had no memory
for, and going on after that once the memory is free. The tenth lets a stream run
without kernel tuning, which PyBevy uses, and the last three choose better kernels
for it. Tynx rates some of them through `set_guess_hint`. The sixteenth and the
seventeenth let a caller that only polls a run wait less for the compiler.
Applied in lexical order to CubeCL `v0.11.4` (`d092bd99`), they produce the tree of
the `pybevy/next` branch of [blaind/cubecl](https://github.com/blaind/cubecl) at
`fcda5e3f`:

```text
d9f242cdec2531cb08ac57b2c06c66280f23b02a
```

Tynx builds do not apply these files. The workspace `[patch.crates-io]` table
points every CubeCL crate at that commit. For `external-wgpu` or `guess`, copy that
table into the consuming workspace. The pinned revision above supplies
`set_guess_hint` and the device error handling that Tynx uses. Ordinary `wgpu`
and `vulkan` builds can use released CubeCL.

The following minimum applies only to the original buffer registration API.
Cargo ignores the patch table of a
dependency, so a workspace that builds Tynx as a dependency must point CubeCL
at this branch itself, at `5fb24d94` or later. That commit is the only thing
that keeps operations from writing their outputs into adopted engine buffers.
Tynx names `ManagedMemoryDescriptor::is_external`, which the same commit added,
so it fails to compile against an earlier fork revision instead of letting
operations write engine storage. To work on the change locally,
recreate the branch and point the table at the checkout with path entries:

```console
git clone --branch v0.11.4 https://github.com/tracel-ai/cubecl ../cubecl-upstream
git -C ../cubecl-upstream am "$PWD"/patches/cubecl-external-wgpu/*.patch
```

Validate the dependency topology and external-WGPU behavior with:

```console
cargo xtask external-wgpu check
cargo xtask external-wgpu test
```

The adapter remains gated by Tynx's `external-wgpu` and `wgpu` features. CubeCL
refuses an engine buffer without `STORAGE`, `COPY_SRC` and `COPY_DST` usage. It
needs CubeCL's WGSL compiler: SPIR-V kernels address buffers by device address,
which an engine-allocated buffer does not carry, so builds that also enable
`vulkan` reject adoption on Vulkan adapters that run SPIR-V. An engine that
owns the device keeps its own error and device-lost callbacks; it should forward
a device loss through `ExternalWgpuContext::report_device_lost` so CubeCL's sync
points fail instead of waiting on a dead device. A failed allocation needs no
report: only what depends on it fails, and the device goes on. A browser tells of
it too late for that, so there the engine has to watch its error handler.
`CUBECL_WGPU_MAX_MEMORY` limits the bytes that CubeCL takes from a device, to leave
some to the engine or to test what a program does without memory. On wasm the
engine's WebGPU device must enable `timestamp-query`: without it CubeCL times
kernels on the host, which panics in a browser, so Tynx refuses the device at
context creation.
Bevy 0.20's default `WgpuSettings` (`WgpuSettingsPriority::Functionality`, no
`disabled_features`) requests every feature the adapter offers, so a default
Bevy app has it wherever the browser exposes it. A host on another priority,
with the feature in `disabled_features`, or with its own feature list must
request it, and a browser that does not expose `timestamp-query` cannot adopt
engine buffers at all.

The xtask verifies that every CubeCL crate resolves to that commit at 0.11.4
and that the WGPU family has one released version identity. It does not apply
or hash this patch series. `cargo xtask external-wgpu test` sets
`TYNX_REQUIRE_ACCELERATED=1`, so a test that needs a GPU or `SHADER_F16` fails
instead of passing as a skip; set `TYNX_REQUIRE_ACCELERATED=0` to allow skips.

## Adoption contract

`ExternalWgpuContext`'s rustdoc is the reference. These rules changed with the
F16 and I32 work:

- `adopt_f32*` refuse descriptors of another dtype; `adopt_f16*` and
  `adopt_i32*` adopt those without casting.
- `adopt_f32_write` (like the F16 and I32 forms) requires a descriptor
  validated for `ReadWrite` access.
- No adoption, read-only or writable, is ever reused for an operation's
  output: CubeCL reports no external handle as mutable in place, so
  operations return new tensors. Only `copy_*_into` writes engine storage,
  and only into a tensor this context adopted for writing.
- `offset_alignment()` is the larger of the storage offset alignment and
  CubeCL's registration alignment, which also honours the uniform one: 64
  rather than 32 on some Vulkan devices, 256 under WebGPU's default limits.
- Adoption refuses a view whose binding, its length rounded up to whole
  32-bit words, passes the buffer's end or exceeds the device's storage
  binding limit.
- `tynx-python`'s `wrap_external_tensor` raises `TypeError` for dtypes other
  than F32 and F16 instead of labelling them `float32`. Python computes on F16
  and I32 only with operands of the same dtype, raising `TypeError` before any
  mixed-dtype kernel, and runs F16 only where `tynx::supports_dtype` reports
  half-precision kernels for the engine device.
- `release_unused_external_buffers` hands back the adoptions nothing holds
  without waiting for the device, once Tynx's work on them was submitted, and
  reports how many went back and how many remain, or that a CubeCL graph
  recording deferred the release. `reclaim_unused_external_buffers` waits until
  that work has finished; on wasm use
  `reclaim_unused_external_buffers_async` for that, since a browser cannot
  block.

An open idea for the first run of a model: a caller that polls it still waits when
the 32 places in the queue of CubeCL's device thread are taken while a kernel
compiles. On a desktop GPU the longest step of a first run without tuning takes 423 ms
for MobileNetV2 with a cold shader cache and 38 ms with a warm one, and 163 and 19 to
22 ms for Candy. A trial with 512 places brought MobileNetV2 to 45 ms cold and 41 to
44 ms warm, but moved the wait of Candy into the read of the outputs, 265 ms cold and
90 to 95 ms warm. That read waits in `burn-fusion`, whose `GlobalFusionClient` calls
`submit_blocking` for it. So the longer queue only pays together with a change in Burn
that queues the read and waits in its future, as `Client::read_async` of CubeCL does
since the sixteenth patch. Until then a program can run a model once while it loads.

Once a CubeCL release contains the external buffer API, drop the workspace
Cargo patch and retire this directory.

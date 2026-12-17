# CubeCL external WGPU patch series

These five patches are the reviewable source record for the CubeCL changes Tynx's
`external-wgpu` adapter needs: registering a buffer another wgpu user allocated
as a CubeCL handle, and leaving the error and device-lost callbacks of a device
CubeCL did not create to its owner. Applied in lexical order to CubeCL `v0.11.4`
(`d092bd99`), they produce the tree of the `feat/external-wgpu-buffers-0.11`
branch of [blaind/cubecl](https://github.com/blaind/cubecl) at `4e4edd77`:

```text
2edbb631fe6095d3aa37b0d8dcd74c7d08f08355
```

Tynx builds do not apply these files. The workspace `[patch.crates-io]` table
points every CubeCL crate at that commit. To work on the change locally,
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
a device loss through `cubecl::wgpu::report_device_lost` so CubeCL's sync points
fail instead of waiting on a dead device. The xtask verifies
that every CubeCL crate resolves to that commit at 0.11.4 and that the
WGPU family has one released version identity. It does not apply or hash this
patch series.

Once a CubeCL release contains the external buffer API, drop the workspace
Cargo patch and retire this directory.

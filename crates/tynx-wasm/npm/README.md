# tynxjs

Typed browser bindings for the Tynx ONNX runtime.

```sh
npm install tynxjs
```

```ts
import { Session } from "tynxjs";

const model = new Uint8Array(await (await fetch("model.onnx")).arrayBuffer());
const session = await Session.create(model, { backend: "webgpu" });
const output = await session.run(new Float32Array([1, 2, 3]), [3]);
session.free();
```

A model with several inputs or outputs, or with other number types, takes named tensors:

```ts
const outputs = await session.runTensors({
  ids: { type: "int64", data: new BigInt64Array([1n, 2n, 3n]), dims: [1, 3] },
  mask: { type: "float32", data: new Float32Array([1, 1, 0]), dims: [1, 3] },
});
for (const [name, { type, dims, data }] of Object.entries(outputs)) {
  console.log(name, type, dims, data);
}
```

`inputs` and `outputs` list the names, `inputTypes` and `outputTypes` the types.
A run never blocks the page, and several runs may be under way at once.

An image may go in as `uint8`, also on WebGPU, which has no 8-bit integers, if the
model first turns it into floats with `Cast` or `DequantizeLinear`.

The portable default is `backend: "cpu"`. WebGPU requires browser support for WebGPU.

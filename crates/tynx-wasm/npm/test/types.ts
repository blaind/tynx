import { initialize, Session } from "tynxjs";
import type { Backend, SessionOptions, Tensor } from "tynxjs";

async function example(model: ArrayBuffer, backend: Backend): Promise<void> {
  await initialize();
  const options: SessionOptions = { backend };
  const session = await Session.create(model, options);
  const output: Float32Array = await session.run([-1, 0, 1], [3]);
  console.log(session.inputs, session.outputs, output);
  const outputs: Record<string, Tensor> = await session.runTensors({
    ids: { type: "int64", data: new BigInt64Array([1n, 2n]), dims: [1, 2] },
    mask: { type: "bool", data: new Uint8Array([1, 0]), dims: [2] },
  });
  for (const tensor of Object.values(outputs)) {
    if (tensor.type === "int64") {
      const first: bigint | undefined = tensor.data[0];
      console.log(first, tensor.dims);
    }
  }
  await session.runTensors({
    // @ts-expect-error The array has to fit the type.
    ids: { type: "int64", data: new Float32Array([1]), dims: [1] },
  });
  session.free();
}

void example;

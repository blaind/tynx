import initWasm, {
  Session as WasmSession,
  Tensor as WasmTensor,
} from "../wasm/tynx_wasm.js";
import type { InitInput } from "../wasm/tynx_wasm.js";

export type Backend = "cpu" | "webgpu";

export interface SessionOptions {
  /** Execution backend. CPU is the portable default. */
  backend?: Backend;
}

/** The array that holds the elements of each tensor type. */
export interface TensorArrays {
  float32: Float32Array;
  float64: Float64Array;
  /** Bit patterns, because not every engine has Float16Array. */
  float16: Uint16Array;
  bfloat16: Uint16Array;
  int8: Int8Array;
  int16: Int16Array;
  int32: Int32Array;
  int64: BigInt64Array;
  uint8: Uint8Array;
  uint16: Uint16Array;
  uint32: Uint32Array;
  uint64: BigUint64Array;
  /** One byte per element, zero or one. */
  bool: Uint8Array;
}

export type TensorType = keyof TensorArrays;

/** A tensor that goes into or comes out of a model. */
export type Tensor = {
  [Type in TensorType]: {
    type: Type;
    data: TensorArrays[Type];
    dims: readonly number[];
  };
}[TensorType];

const ARRAYS = {
  float32: Float32Array,
  float64: Float64Array,
  float16: Uint16Array,
  bfloat16: Uint16Array,
  int8: Int8Array,
  int16: Int16Array,
  int32: Int32Array,
  int64: BigInt64Array,
  uint8: Uint8Array,
  uint16: Uint16Array,
  uint32: Uint32Array,
  uint64: BigUint64Array,
  bool: Uint8Array,
} satisfies Record<TensorType, unknown>;

function toWasm({ type, data, dims }: Tensor): WasmTensor {
  const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  return new WasmTensor(type, bytes, Uint32Array.from(dims));
}

function fromWasm(tensor: WasmTensor): Tensor {
  const type = tensor.type as TensorType;
  // The bytes are a fresh copy, so they fill a buffer of their own that is never shared.
  const buffer = tensor.bytes.buffer as ArrayBuffer;
  const dims = Array.from(tensor.dims);
  tensor.free();
  return { type, data: new ARRAYS[type](buffer), dims } as Tensor;
}

let initialization: Promise<void> | undefined;

/** Initialize the WebAssembly module. Calling this more than once is safe. */
export function initialize(
  moduleOrPath?: InitInput | Promise<InitInput>,
): Promise<void> {
  const input =
    moduleOrPath === undefined ? undefined : { module_or_path: moduleOrPath };
  initialization ??= initWasm(input).then(
    () => undefined,
    (error: unknown) => {
      initialization = undefined;
      throw error;
    },
  );
  return initialization;
}

/** A parsed ONNX model running in WebAssembly. */
export class Session {
  readonly #inner: WasmSession;

  private constructor(inner: WasmSession) {
    this.#inner = inner;
  }

  /** Initialize Tynx, parse an ONNX model, and select an execution backend. */
  static async create(
    model: Uint8Array | ArrayBuffer,
    options: SessionOptions = {},
  ): Promise<Session> {
    await initialize();
    const bytes = model instanceof Uint8Array ? model : new Uint8Array(model);
    const inner =
      options.backend === "webgpu"
        ? await WasmSession.withWebGpu(bytes)
        : new WasmSession(bytes);
    return new Session(inner);
  }

  /** Names of the model's declared inputs. */
  get inputs(): readonly string[] {
    return this.#inner.inputs;
  }

  /** Names of the model's declared outputs. */
  get outputs(): readonly string[] {
    return this.#inner.outputs;
  }

  /** Element types of the model's declared inputs, in the order of `inputs`. */
  get inputTypes(): readonly TensorType[] {
    return this.#inner.inputTypes as TensorType[];
  }

  /** Element types of the model's declared outputs, in the order of `outputs`. */
  get outputTypes(): readonly TensorType[] {
    return this.#inner.outputTypes as TensorType[];
  }

  /** Run a model with named tensors. Several runs may be under way at once. */
  async runTensors(
    inputs: Readonly<Record<string, Tensor>>,
  ): Promise<Record<string, Tensor>> {
    const names = Object.keys(inputs);
    const tensors = Object.values(inputs).map(toWasm);
    const outputs = await this.#inner.runTensors(names, tensors);
    return Object.fromEntries(
      this.outputs.map((name, index) => [name, fromWasm(outputs[index]!)]),
    );
  }

  /** Run a single-input, single-output f32 model. */
  run(
    input: Float32Array | readonly number[],
    shape: Uint32Array | readonly number[],
  ): Promise<Float32Array> {
    return this.#inner.run(Float32Array.from(input), Uint32Array.from(shape));
  }

  /** Release the model's WebAssembly resources. */
  free(): void {
    this.#inner.free();
  }
}

//! WebAssembly bindings for Tynx.

#[cfg(target_family = "wasm")]
mod constructors;

#[cfg(all(feature = "webgpu", target_family = "wasm"))]
use std::sync::OnceLock;

use burn::tensor::{BoolStore, DType, Device, TensorData};
#[cfg(all(feature = "webgpu", target_family = "wasm"))]
use burn::tensor::{DeviceKind, wgpu::WgpuInitError};
use js_sys::Error;
use tynx_core::{
    Env, PreparedSession, Session, Value,
    onnx_ir::ir::{ArgType, Argument},
};
use wasm_bindgen::prelude::*;

/// Install a panic hook that reports Rust panics in the browser console, and prepare the module.
#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
    #[cfg(target_family = "wasm")]
    constructors::run();
}

/// The element types that JavaScript can pass, by the names that `Tensor.type` uses.
const ELEMENT_TYPES: [(&str, DType); 13] = [
    ("float32", DType::F32),
    ("float64", DType::F64),
    ("float16", DType::F16),
    ("bfloat16", DType::BF16),
    ("int8", DType::I8),
    ("int16", DType::I16),
    ("int32", DType::I32),
    ("int64", DType::I64),
    ("uint8", DType::U8),
    ("uint16", DType::U16),
    ("uint32", DType::U32),
    ("uint64", DType::U64),
    ("bool", DType::Bool(BoolStore::Native)),
];

/// A tensor in JavaScript memory: an element type, dimensions and the little-endian bytes.
#[wasm_bindgen(js_name = Tensor)]
#[derive(Debug)]
pub struct WasmTensor {
    data: TensorData,
}

#[wasm_bindgen(js_class = Tensor)]
impl WasmTensor {
    /// Describe tensor data. A boolean takes one byte per element.
    #[wasm_bindgen(constructor)]
    pub fn new(element_type: &str, bytes: Vec<u8>, dims: &[u32]) -> Result<WasmTensor, JsValue> {
        let (_, dtype) = ELEMENT_TYPES
            .into_iter()
            .find(|(name, _)| *name == element_type)
            .ok_or_else(|| js_error(format!("unknown tensor type '{element_type}'")))?;
        if !bytes.len().is_multiple_of(dtype.size()) {
            return Err(js_error(format!(
                "{} bytes are no whole number of {element_type} elements",
                bytes.len()
            )));
        }
        let dims = checked_shape(dims, bytes.len() / dtype.size())?;
        let data = if dtype.is_bool() {
            TensorData::new(
                bytes.iter().map(|&byte| byte != 0).collect::<Vec<_>>(),
                dims,
            )
        } else {
            TensorData::from_bytes_vec(bytes, dims, dtype)
        };
        Ok(Self { data })
    }

    /// The element type, for example `float32`.
    #[wasm_bindgen(getter, js_name = type)]
    pub fn element_type(&self) -> String {
        type_name(self.data.dtype()).to_string()
    }

    /// The dimensions. A scalar has none.
    #[wasm_bindgen(getter)]
    pub fn dims(&self) -> Vec<u32> {
        self.data.shape().iter().map(|&dim| dim as u32).collect()
    }

    /// The elements as little-endian bytes.
    #[wasm_bindgen(getter)]
    pub fn bytes(&self) -> Vec<u8> {
        self.data.as_bytes().to_vec()
    }
}

/// A parsed ONNX model running on a browser-compatible backend.
#[wasm_bindgen(js_name = Session)]
pub struct WasmSession {
    inner: PreparedSession,
}

#[wasm_bindgen(js_class = Session)]
impl WasmSession {
    /// Parse an ONNX model and use the CPU WASM backend.
    #[wasm_bindgen(constructor)]
    pub fn new(model: &[u8]) -> Result<WasmSession, JsValue> {
        Self::on_device(model, &Device::flex())
    }

    /// Parse an ONNX model and use the browser WebGPU backend.
    #[cfg(all(feature = "webgpu", target_family = "wasm"))]
    #[wasm_bindgen(js_name = withWebGpu)]
    pub async fn with_webgpu(model: &[u8]) -> Result<WasmSession, JsValue> {
        Self::on_device(model, &webgpu_device().await?)
    }

    /// Names of the model's declared inputs.
    #[wasm_bindgen(getter)]
    pub fn inputs(&self) -> Vec<String> {
        self.inner
            .inputs()
            .iter()
            .map(|input| input.name.clone())
            .collect()
    }

    /// Names of the model's declared outputs.
    #[wasm_bindgen(getter)]
    pub fn outputs(&self) -> Vec<String> {
        self.inner
            .outputs()
            .iter()
            .map(|output| output.name.clone())
            .collect()
    }

    /// Element types of the model's declared inputs, in the order of `inputs`.
    #[wasm_bindgen(getter, js_name = inputTypes)]
    pub fn input_types(&self) -> Vec<String> {
        type_names(self.inner.inputs())
    }

    /// Element types of the model's declared outputs, in the order of `outputs`.
    #[wasm_bindgen(getter, js_name = outputTypes)]
    pub fn output_types(&self) -> Vec<String> {
        type_names(self.inner.outputs())
    }

    /// Run a model with any number of inputs and outputs.
    ///
    /// `names` and `tensors` describe the inputs in pairs. The result has one tensor for each
    /// name in `outputs`, with the element type that the model declares.
    #[wasm_bindgen(js_name = runTensors)]
    pub async fn run_tensors(
        &self,
        names: Vec<String>,
        tensors: Vec<WasmTensor>,
    ) -> Result<Vec<WasmTensor>, JsValue> {
        if names.len() != tensors.len() {
            return Err(js_error(format!(
                "received {} input names for {} tensors",
                names.len(),
                tensors.len()
            )));
        }
        let mut env = Env::new();
        for (name, tensor) in names.into_iter().zip(tensors) {
            let declared = self.inner.inputs().iter().find(|input| input.name == name);
            let declared = declared
                .ok_or_else(|| js_error(format!("the model has no input named '{name}'")))?;
            let expected = declared_type(&declared.ty);
            if !same_type(expected, tensor.data.dtype()) {
                return Err(js_error(format!(
                    "input '{name}' must be {}, but received {}",
                    type_name(expected),
                    type_name(tensor.data.dtype())
                )));
            }
            let value = self.input_value(declared, tensor.data)?;
            if env.insert(name.clone(), value).is_some() {
                return Err(js_error(format!("input '{name}' was given twice")));
            }
        }
        for input in self.inner.inputs() {
            if !env.contains_key(&input.name) {
                return Err(js_error(format!("input '{}' is missing", input.name)));
            }
        }

        let outputs = self.inner.run_async(env).await.map_err(js_error)?;
        let mut outputs = self.inner.read_outputs(outputs).await.map_err(js_error)?;
        self.inner
            .outputs()
            .iter()
            .map(|output| {
                let data = outputs.remove(&output.name).ok_or_else(|| {
                    js_error(format!("model did not produce output '{}'", output.name))
                })?;
                Ok(WasmTensor { data })
            })
            .collect()
    }

    /// Run a single-input, single-output floating-point model.
    pub async fn run(&self, input: Vec<f32>, shape: Vec<u32>) -> Result<Vec<f32>, JsValue> {
        let shape = checked_shape(&shape, input.len())?;
        let input_name = only_name(self.inner.inputs(), "input")?;
        let output_name = only_name(self.inner.outputs(), "output")?;
        let input_data = TensorData::new(input, shape);
        let mut env = Env::new();
        env.insert(
            input_name,
            self.input_value(&self.inner.inputs()[0], input_data)?,
        );

        let outputs = self.inner.run_async(env).await.map_err(js_error)?;
        let mut outputs = self.inner.read_outputs(outputs).await.map_err(js_error)?;
        let data = outputs
            .remove(&output_name)
            .ok_or_else(|| js_error(format!("model did not produce output '{output_name}'")))?;
        if !data.dtype().is_float() {
            return Err(js_error("model output is not a floating-point tensor"));
        }
        data.convert::<f32>().try_to_vec::<f32>().map_err(js_error)
    }
}

impl WasmSession {
    fn on_device(model: &[u8], device: &Device) -> Result<Self, JsValue> {
        let session = Session::from_bytes(model).map_err(js_error)?;
        Ok(Self {
            inner: session.prepare(device).map_err(js_error)?,
        })
    }

    fn input_value(&self, declared: &Argument, data: TensorData) -> Result<Value, JsValue> {
        // A graph may keep a one-dimensional integer input as a shape, which lives on the host.
        if matches!(declared.ty, ArgType::Shape(_)) && data.rank() == 1 {
            return Ok(Value::Shape(data.iter::<i64>().collect()));
        }
        let rank = data.rank();
        Value::from_input_data(data, rank, self.inner.device()).map_err(js_error)
    }
}

fn declared_type(ty: &ArgType) -> DType {
    match ty {
        ArgType::Shape(_) => DType::I64,
        ty => ty.elem_type(),
    }
}

fn same_type(left: DType, right: DType) -> bool {
    left == right || left.is_bool() && right.is_bool()
}

fn type_name(dtype: DType) -> &'static str {
    ELEMENT_TYPES
        .into_iter()
        .find(|(_, candidate)| same_type(*candidate, dtype))
        .map_or("unsupported", |(name, _)| name)
}

fn type_names(arguments: &[Argument]) -> Vec<String> {
    arguments
        .iter()
        .map(|argument| type_name(declared_type(&argument.ty)).to_string())
        .collect()
}

/// The browser WebGPU device, registered by the first WebGPU session and shared by later ones.
#[cfg(all(feature = "webgpu", target_family = "wasm"))]
static WEBGPU_DEVICE: OnceLock<Device> = OnceLock::new();

#[cfg(all(feature = "webgpu", target_family = "wasm"))]
async fn webgpu_device() -> Result<Device, JsValue> {
    if let Some(device) = WEBGPU_DEVICE.get() {
        return Ok(device.clone());
    }
    let device = match Device::wgpu_options().init_async().await {
        Ok(device) => device,
        // A session created concurrently registered the default runtime first.
        Err(WgpuInitError::Registration { .. }) => Device::wgpu(DeviceKind::DefaultDevice),
        Err(error) => return Err(js_error(error)),
    };
    Ok(WEBGPU_DEVICE.get_or_init(|| device).clone())
}

fn checked_shape(shape: &[u32], elements: usize) -> Result<Vec<usize>, JsValue> {
    let shape: Vec<usize> = shape.iter().map(|&dimension| dimension as usize).collect();
    let expected = shape
        .iter()
        .try_fold(1_usize, |size, &dimension| size.checked_mul(dimension))
        .ok_or_else(|| js_error("input shape overflows usize"))?;

    if expected != elements {
        return Err(js_error(format!(
            "input shape contains {expected} elements, but received {elements}"
        )));
    }
    Ok(shape)
}

fn only_name(arguments: &[Argument], kind: &str) -> Result<String, JsValue> {
    match arguments {
        [argument] => Ok(argument.name.clone()),
        _ => Err(js_error(format!(
            "run() requires exactly one model {kind}; use runTensors() for this model"
        ))),
    }
}

fn js_error(error: impl std::fmt::Display) -> JsValue {
    Error::new(&error.to_string()).into()
}

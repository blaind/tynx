//! ONNX models built in memory, and futures polled by hand.
#![allow(dead_code)]

use std::{
    future::Future,
    pin::{Pin, pin},
    task::{Context, Poll, Waker},
    time::Duration,
};

use burn::tensor::{DType, Device, TensorData};
use half::f16;
use protobuf::{Message, MessageField};
use tynx::{
    Env, PreparedSession, Session, Value,
    onnx_ir::{
        AttributeProto, AttributeType, GraphProto, ModelProto, NodeProto, TensorProto,
        TensorShapeProto, TypeProto, ValueInfoProto,
    },
};

pub const FLOAT: i32 = 1;
pub const UINT8: i32 = 2;
pub const INT32: i32 = 6;
pub const INT64: i32 = 7;
pub const BOOL: i32 = 9;
pub const FLOAT16: i32 = 10;

/// A named tensor of a model: an input with its value, or a constant.
#[derive(Clone)]
pub struct Tensor {
    pub name: &'static str,
    pub data: TensorData,
}

pub fn floats(name: &'static str, dims: &[usize], values: &[f32]) -> Tensor {
    Tensor {
        name,
        data: TensorData::new(values.to_vec(), dims),
    }
}

/// `count` distinct values around zero.
pub fn ramp(name: &'static str, dims: &[usize]) -> Tensor {
    let count = dims.iter().product::<usize>();
    let values = (0..count)
        .map(|index| (index * 7 % 11) as f32 * 0.25 - 1.0)
        .collect::<Vec<_>>();
    floats(name, dims, &values)
}

pub fn ints(name: &'static str, values: &[i64]) -> Tensor {
    Tensor {
        name,
        data: TensorData::new(values.to_vec(), [values.len()]),
    }
}

pub fn int_matrix(name: &'static str, dims: &[usize], values: &[i64]) -> Tensor {
    Tensor {
        name,
        data: TensorData::new(values.to_vec(), dims),
    }
}

/// An output of a model with its element type and rank.
pub type Output = (&'static str, i32, usize);

pub struct Model {
    pub name: &'static str,
    pub inputs: Vec<Tensor>,
    pub constants: Vec<Tensor>,
    pub nodes: Vec<NodeProto>,
    pub outputs: Vec<Output>,
}

pub fn node(op: &str, inputs: &[&str], outputs: &[&str]) -> NodeProto {
    let mut node = NodeProto::new();
    node.op_type = op.to_string();
    node.name = format!("{op}_{}", outputs[0]);
    node.input = inputs.iter().map(|name| name.to_string()).collect();
    node.output = outputs.iter().map(|name| name.to_string()).collect();
    node
}

pub trait Attributes {
    fn attribute(
        self,
        name: &str,
        kind: AttributeType,
        set: impl FnOnce(&mut AttributeProto),
    ) -> Self;
    fn int(self, name: &str, value: i64) -> Self;
    fn ints(self, name: &str, values: &[i64]) -> Self;
    fn text(self, name: &str, value: &str) -> Self;
    fn graph(self, name: &str, graph: GraphProto) -> Self;
}

impl Attributes for NodeProto {
    fn attribute(
        mut self,
        name: &str,
        kind: AttributeType,
        set: impl FnOnce(&mut AttributeProto),
    ) -> Self {
        let mut attribute = AttributeProto::new();
        attribute.name = name.to_string();
        attribute.type_ = kind.into();
        set(&mut attribute);
        self.attribute.push(attribute);
        self
    }

    fn int(self, name: &str, value: i64) -> Self {
        self.attribute(name, AttributeType::INT, |attribute| attribute.i = value)
    }

    fn ints(self, name: &str, values: &[i64]) -> Self {
        self.attribute(name, AttributeType::INTS, |attribute| {
            attribute.ints = values.to_vec();
        })
    }

    fn text(self, name: &str, value: &str) -> Self {
        self.attribute(name, AttributeType::STRING, |attribute| {
            attribute.s = value.as_bytes().to_vec().into();
        })
    }

    fn graph(self, name: &str, graph: GraphProto) -> Self {
        self.attribute(name, AttributeType::GRAPH, |attribute| {
            attribute.g = MessageField::some(graph);
        })
    }
}

pub fn value_info(name: &str, element: i32, dims: &[Option<usize>]) -> ValueInfoProto {
    let mut shape = TensorShapeProto::new();
    for (index, dim) in dims.iter().enumerate() {
        shape.dim.push(Default::default());
        match dim {
            Some(dim) => shape.dim[index].set_dim_value(*dim as i64),
            None => shape.dim[index].set_dim_param(format!("{name}_{index}")),
        }
    }
    let mut ty = TypeProto::new();
    ty.mut_tensor_type().elem_type = element;
    ty.mut_tensor_type().shape = MessageField::some(shape);
    let mut info = ValueInfoProto::new();
    info.name = name.to_string();
    info.type_ = MessageField::some(ty);
    info
}

pub fn initializer(tensor: &Tensor) -> TensorProto {
    let mut proto = TensorProto::new();
    proto.name = tensor.name.to_string();
    proto.dims = tensor.data.shape().iter().map(|&dim| dim as i64).collect();
    proto.data_type = element(tensor);
    match proto.data_type {
        FLOAT => proto.float_data = tensor.data.iter::<f32>().collect(),
        FLOAT16 => {
            proto.raw_data = tensor
                .data
                .iter::<f16>()
                .flat_map(f16::to_le_bytes)
                .collect()
        }
        INT64 => proto.int64_data = tensor.data.iter::<i64>().collect(),
        BOOL => proto.int32_data = tensor.data.iter::<bool>().map(i32::from).collect(),
        _ => proto.int32_data = tensor.data.iter::<i32>().collect(),
    }
    proto
}

pub fn element(tensor: &Tensor) -> i32 {
    match tensor.data.dtype() {
        DType::F16 => FLOAT16,
        dtype if dtype.is_float() => FLOAT,
        dtype if dtype.is_bool() => BOOL,
        DType::U8 => UINT8,
        DType::I32 => INT32,
        _ => INT64,
    }
}

/// A body of a control-flow operator. Its inputs and outputs have the given ranks.
pub fn body(inputs: &[Output], nodes: Vec<NodeProto>, outputs: &[Output]) -> GraphProto {
    let info = |&(name, element, rank): &Output| value_info(name, element, &vec![None; rank]);
    let mut graph = GraphProto::new();
    graph.name = "body".to_string();
    graph.input = inputs.iter().map(info).collect();
    graph.output = outputs.iter().map(info).collect();
    graph.node = nodes;
    graph
}

impl Model {
    pub fn bytes(&self) -> Vec<u8> {
        self.proto().write_to_bytes().unwrap()
    }

    pub fn proto(&self) -> ModelProto {
        let mut graph = body(&[], self.nodes.clone(), &self.outputs);
        graph.name = self.name.to_string();
        graph.input = self
            .inputs
            .iter()
            .map(|input| {
                let dims = input.data.shape().iter().map(|&dim| Some(dim));
                value_info(input.name, element(input), &dims.collect::<Vec<_>>())
            })
            .collect();
        graph.initializer = self.constants.iter().map(initializer).collect();
        let mut model = ModelProto::new();
        model.ir_version = 10;
        model.graph = MessageField::some(graph);
        model.opset_import.push(Default::default());
        model.opset_import[0].version = 23;
        model
    }

    pub fn prepare(&self, device: &Device) -> PreparedSession {
        // Without simplification a computed setting stays computed.
        Session::from_bytes_with(&self.bytes(), false)
            .and_then(|session| session.prepare(device))
            .unwrap_or_else(|error| panic!("{}: {error}", self.name))
    }

    pub fn env(&self, device: &Device) -> Env {
        self.inputs
            .iter()
            .map(|input| {
                let rank = input.data.rank();
                let value = Value::from_tensor_data(input.data.clone(), rank, device).unwrap();
                (input.name.to_string(), value)
            })
            .collect()
    }
}

pub fn poll<T>(future: Pin<&mut (impl Future<Output = T> + ?Sized)>) -> Poll<T> {
    future.poll(&mut Context::from_waker(Waker::noop()))
}

/// Poll a future to its end like a frame loop, and count how often it was pending.
pub fn drive<T>(future: impl Future<Output = T>) -> (T, usize) {
    let mut future = pin!(future);
    for pending in 0..100_000 {
        if let Poll::Ready(output) = poll(future.as_mut()) {
            return (output, pending);
        }
        std::thread::sleep(Duration::from_micros(50));
    }
    panic!("the run never finished");
}

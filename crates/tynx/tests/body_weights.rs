//! Weights inside the bodies of `If`, `Loop` and `Scan` stay apart from those of the outer graph.
//!
//! Every graph numbers its own weights from zero. All weights here have one shape, so a mix-up
//! changes the numbers and nothing else.

use burn::tensor::{Device, TensorData};
use protobuf::{Message, MessageField};
use tynx::{
    Env, Session, Value,
    onnx_ir::{
        AttributeProto, AttributeType, GraphProto, ModelProto, NodeProto, TensorProto,
        TensorShapeProto, TypeProto, ValueInfoProto,
    },
};

const FLOAT: i32 = 1;
const INT64: i32 = 7;
const BOOL: i32 = 9;

/// A named tensor of a model: an input with its value, or a constant.
#[derive(Clone)]
struct Tensor {
    name: &'static str,
    data: TensorData,
}

fn floats(name: &'static str, dims: &[usize], values: &[f32]) -> Tensor {
    Tensor {
        name,
        data: TensorData::new(values.to_vec(), dims),
    }
}

fn int_matrix(name: &'static str, dims: &[usize], values: &[i64]) -> Tensor {
    Tensor {
        name,
        data: TensorData::new(values.to_vec(), dims),
    }
}

/// An output of a model with its element type and rank.
type Output = (&'static str, i32, usize);

struct Model {
    name: &'static str,
    inputs: Vec<Tensor>,
    constants: Vec<Tensor>,
    nodes: Vec<NodeProto>,
    outputs: Vec<Output>,
}

fn node(op: &str, inputs: &[&str], outputs: &[&str]) -> NodeProto {
    let mut node = NodeProto::new();
    node.op_type = op.to_string();
    node.name = format!("{op}_{}", outputs[0]);
    node.input = inputs.iter().map(|name| name.to_string()).collect();
    node.output = outputs.iter().map(|name| name.to_string()).collect();
    node
}

trait Attributes {
    fn attribute(
        self,
        name: &str,
        kind: AttributeType,
        set: impl FnOnce(&mut AttributeProto),
    ) -> Self;
    fn int(self, name: &str, value: i64) -> Self;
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

    fn graph(self, name: &str, graph: GraphProto) -> Self {
        self.attribute(name, AttributeType::GRAPH, |attribute| {
            attribute.g = MessageField::some(graph);
        })
    }
}

fn value_info(name: &str, element: i32, dims: &[Option<usize>]) -> ValueInfoProto {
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

fn initializer(tensor: &Tensor) -> TensorProto {
    let mut proto = TensorProto::new();
    proto.name = tensor.name.to_string();
    proto.dims = tensor.data.shape().iter().map(|&dim| dim as i64).collect();
    proto.data_type = element(tensor);
    match proto.data_type {
        FLOAT => proto.float_data = tensor.data.iter::<f32>().collect(),
        INT64 => proto.int64_data = tensor.data.iter::<i64>().collect(),
        _ => proto.int32_data = tensor.data.iter::<bool>().map(i32::from).collect(),
    }
    proto
}

fn element(tensor: &Tensor) -> i32 {
    match tensor.data.dtype() {
        dtype if dtype.is_float() => FLOAT,
        dtype if dtype.is_bool() => BOOL,
        _ => INT64,
    }
}

/// A body of a control-flow operator. Its inputs and outputs have the given ranks.
fn body(inputs: &[Output], nodes: Vec<NodeProto>, outputs: &[Output]) -> GraphProto {
    let info = |&(name, element, rank): &Output| value_info(name, element, &vec![None; rank]);
    let mut graph = GraphProto::new();
    graph.name = "body".to_string();
    graph.input = inputs.iter().map(info).collect();
    graph.output = outputs.iter().map(info).collect();
    graph.node = nodes;
    graph
}

impl Model {
    fn bytes(&self) -> Vec<u8> {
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
        model.write_to_bytes().unwrap()
    }

    fn env(&self, device: &Device) -> Env {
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

fn with_weights(mut graph: GraphProto, weights: &[Tensor]) -> GraphProto {
    graph.initializer = weights.iter().map(initializer).collect();
    graph
}

/// `y` of one run each: prepared and not prepared.
fn runs(model: &Model, simplify: bool) -> Vec<(&'static str, Vec<f32>)> {
    let device = Device::flex();
    let session = Session::from_bytes_with(&model.bytes(), simplify)
        .unwrap_or_else(|error| panic!("{}: {error}", model.name));
    let prepared = session.prepare(&device).unwrap();
    [
        ("prepared", prepared.run(model.env(&device))),
        ("not prepared", session.run(&device, model.env(&device))),
    ]
    .into_iter()
    .map(|(kind, outputs)| {
        let y = outputs
            .unwrap_or_else(|error| panic!("{} {kind}: {error}", model.name))
            .remove("y")
            .unwrap();
        let data = y.into_tensor().unwrap().into_data();
        (kind, data.iter::<f32>().collect())
    })
    .collect()
}

fn assert_runs(model: &Model, expected: &[f32]) {
    let mut wrong = Vec::new();
    for simplify in [false, true] {
        for (kind, y) in runs(model, simplify) {
            if y != expected {
                wrong.push(format!("{kind}, simplify {simplify}: {y:?}"));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{}: expected {expected:?}, got\n{}",
        model.name,
        wrong.join("\n")
    );
}

/// `x` times 100 with a weight of the outer graph, so that number zero is taken.
fn outer(name: &'static str) -> Model {
    Model {
        name,
        inputs: vec![floats("x", &[2], &[1.0, 2.0])],
        constants: vec![floats("outer", &[2], &[100.0, 100.0])],
        nodes: vec![node("Mul", &["x", "outer"], &["scaled"])],
        outputs: vec![("y", FLOAT, 1)],
    }
}

#[test]
fn branches_of_an_if_use_their_own_weights() {
    let branch = |weight: [f32; 2]| {
        let nodes = vec![node("Add", &["scaled", "inner"], &["sum"])];
        with_weights(
            body(&[], nodes, &[("sum", FLOAT, 1)]),
            &[floats("inner", &[2], &weight)],
        )
    };
    for (threshold, expected) in [(0.0, [101.0, 202.0]), (1e6, [103.0, 204.0])] {
        let mut model = outer("If");
        model.constants.push(floats("threshold", &[], &[threshold]));
        model.nodes.extend([
            node("ReduceSum", &["scaled"], &["total"]).int("keepdims", 0),
            node("Greater", &["total", "threshold"], &["large"]),
            node("If", &["large"], &["y"])
                .graph("then_branch", branch([1.0, 2.0]))
                .graph("else_branch", branch([3.0, 4.0])),
        ]);

        assert_runs(&model, &expected);
    }
}

#[test]
fn the_body_of_a_loop_uses_its_own_weights() {
    let loop_body = with_weights(
        body(
            &[("i", INT64, 0), ("go", BOOL, 0), ("state", FLOAT, 1)],
            vec![
                node("Identity", &["go"], &["go_on"]),
                node("Add", &["state", "inner"], &["next"]),
            ],
            &[("go_on", BOOL, 0), ("next", FLOAT, 1)],
        ),
        &[floats("inner", &[2], &[1.0, 2.0])],
    );
    let mut model = outer("Loop");
    model.constants.push(int_matrix("trips", &[], &[3]));
    model
        .nodes
        .push(node("Loop", &["trips", "", "scaled"], &["y"]).graph("body", loop_body));

    assert_runs(&model, &[103.0, 206.0]);
}

#[test]
fn the_body_of_a_scan_uses_its_own_weights() {
    let scan_body = with_weights(
        body(
            &[("sum", FLOAT, 1), ("row", FLOAT, 1)],
            vec![
                node("Add", &["row", "inner"], &["shifted"]),
                node("Add", &["sum", "shifted"], &["sum_out"]),
            ],
            &[("sum_out", FLOAT, 1)],
        ),
        &[floats("inner", &[2], &[1.0, 2.0])],
    );
    let mut model = outer("Scan");
    model
        .constants
        .push(floats("rows", &[2, 2], &[10.0, 20.0, 30.0, 40.0]));
    model.nodes.push(
        node("Scan", &["scaled", "rows"], &["y"])
            .int("num_scan_inputs", 1)
            .graph("body", scan_body),
    );

    assert_runs(&model, &[142.0, 264.0]);
}

#[test]
fn a_body_reads_weights_of_the_graph_around_it() {
    // One branch uses both: a weight of the outer graph by its name, and its own.
    let nodes = |own: &str| {
        vec![
            node("Mul", &["scaled", "outer"], &["squared"]),
            node("Add", &["squared", own], &["sum"]),
        ]
    };
    let branch = |weight: [f32; 2]| {
        with_weights(
            body(&[], nodes("inner"), &[("sum", FLOAT, 1)]),
            &[floats("inner", &[2], &weight)],
        )
    };
    let mut model = outer("If with a weight from outside");
    model.constants.push(floats("threshold", &[], &[0.0]));
    model.nodes.extend([
        node("ReduceSum", &["scaled"], &["total"]).int("keepdims", 0),
        node("Greater", &["total", "threshold"], &["large"]),
        node("If", &["large"], &["y"])
            .graph("then_branch", branch([1.0, 2.0]))
            .graph("else_branch", branch([3.0, 4.0])),
    ]);

    assert_runs(&model, &[10_001.0, 20_002.0]);
}

#[test]
fn a_body_inside_a_body_uses_its_own_weights() {
    let innermost = |weight: [f32; 2]| {
        with_weights(
            body(
                &[],
                vec![node("Add", &["next", "deepest"], &["deep"])],
                &[("deep", FLOAT, 1)],
            ),
            &[floats("deepest", &[2], &weight)],
        )
    };
    let loop_body = with_weights(
        body(
            &[("i", INT64, 0), ("go", BOOL, 0), ("state", FLOAT, 1)],
            vec![
                node("Identity", &["go"], &["go_on"]),
                node("Add", &["state", "inner"], &["next"]),
                node("If", &["go"], &["state_out"])
                    .graph("then_branch", innermost([0.25, 0.5]))
                    .graph("else_branch", innermost([7.0, 7.0])),
            ],
            &[("go_on", BOOL, 0), ("state_out", FLOAT, 1)],
        ),
        &[floats("inner", &[2], &[1.0, 2.0])],
    );
    let mut model = outer("If inside of a Loop");
    model.constants.push(int_matrix("trips", &[], &[2]));
    model
        .nodes
        .push(node("Loop", &["trips", "", "scaled"], &["y"]).graph("body", loop_body));

    assert_runs(&model, &[102.5, 205.0]);
}

//! Values inside of control-flow bodies count against the workspace limit of a run.

mod common;

use burn::tensor::{Device, TensorData};
use common::*;
use protobuf::MessageField;
use tynx::{
    Env, PreparedSession, Result, RunOptions, TynxError, Value,
    onnx_ir::{AttributeType, GraphProto, NodeProto},
};

fn op(kind: &str, inputs: &[&str]) -> NodeProto {
    node(kind, inputs, &["y"])
}

fn constant_of_shape(value: f32) -> NodeProto {
    op("ConstantOfShape", &["to"]).attribute("value", AttributeType::TENSOR, |attribute| {
        attribute.t = MessageField::some(initializer(&floats("value", &[1], &[value])));
    })
}

fn value_bytes(value: &Value) -> u64 {
    let (dims, element) = match value {
        Value::Tensor(tensor) => (tensor.dims(), tensor.dtype().size()),
        Value::Int(tensor) => (tensor.dims(), tensor.dtype().size()),
        Value::Bool(tensor) => (tensor.dims(), tensor.dtype().size()),
        _ => return 0,
    };
    (dims.iter().product::<usize>() * element) as u64
}

fn total(values: &Env) -> u64 {
    values.values().map(value_bytes).sum()
}

fn run(session: &PreparedSession, env: Env, limit: u64, asynchronous: bool) -> Result<Env> {
    let options = RunOptions::new().with_workspace_limit(limit);
    if asynchronous {
        drive(session.run_async_with(env, &options)).0
    } else {
        session.run_with(env, &options)
    }
}

/// The node, the bytes held and the bytes needed of a run that its limit stopped.
fn refusal(result: Result<Env>, limit: u64) -> (String, u64, u64) {
    match result.map(|_| "a result") {
        Err(TynxError::WorkspaceLimit {
            node,
            live_bytes,
            needed_bytes,
            limit: reported,
        }) => {
            assert_eq!(reported, limit);
            assert!(live_bytes > limit);
            (node, live_bytes - needed_bytes, needed_bytes)
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

const MIB: u64 = 1 << 20;

#[test]
fn a_node_counts_what_the_run_keeps_beside_its_result() {
    let device = Device::flex();
    // `x` stays for the last node, and `a` goes away with the second.
    let model = Model {
        name: "a run that keeps its input",
        inputs: vec![ramp("x", &[4, 1])],
        constants: vec![ramp("w", &[1, 8])],
        nodes: vec![
            node("Relu", &["x"], &["a"]),
            node("MatMul", &["a", "w"], &["b"]),
            node("Add", &["b", "x"], &["y"]),
        ],
        outputs: vec![("y", FLOAT, 2)],
    };
    let session = model.prepare(&device);

    let refused = refusal(run(&session, model.env(&device), 143, false), 143);

    assert_eq!(refused, ("MatMul_b".to_string(), 16, 128));
    let error = run(&session, model.env(&device), 143, false).unwrap_err();
    assert_eq!(
        error.to_string(),
        "node 'MatMul_b' needs 128 bytes and the run holds 16, above the workspace limit of 143 \
         bytes"
    );
    assert!(run(&session, model.env(&device), 144, false).is_ok());
}

/// `y` is one row for each row of `x`, computed by one node of `nodes` after another.
fn chain(first: &str, names: &[&str]) -> Vec<NodeProto> {
    let mut input = first.to_string();
    let mut nodes = Vec::new();
    for name in names {
        nodes.push(node("Relu", &[&input], &[name]));
        input = name.to_string();
    }
    nodes
}

fn yes() -> Tensor {
    Tensor {
        name: "yes",
        data: TensorData::new(vec![true], [1]),
    }
}

/// `x` has 1,024 bytes. The values around the body are `x` and `outer`.
fn around(name: &'static str, constants: Vec<Tensor>, operator: NodeProto, rank: usize) -> Model {
    Model {
        name,
        inputs: vec![ramp("x", &[256])],
        constants,
        nodes: vec![node("Relu", &["x"], &["outer"]), operator],
        outputs: vec![("y", FLOAT, rank)],
    }
}

/// The smallest limit with which a model runs: every refusal says what the run would hold.
fn smallest_limit(model: &Model) -> (u64, Vec<(String, u64, u64)>) {
    let device = Device::flex();
    let session = model.prepare(&device);
    let mut limit = 0;
    let mut refusals = Vec::new();
    loop {
        match run(&session, model.env(&device), limit, false) {
            Ok(outputs) => {
                let expected = session.run(model.env(&device)).unwrap();
                assert_eq!(total(&outputs), total(&expected));
                assert!(run(&session, model.env(&device), limit, true).is_ok());
                return (limit, refusals);
            }
            result => {
                let (node, held, needed) = refusal(result, limit);
                limit = held + needed;
                refusals.push((node, held, needed));
            }
        }
    }
}

fn if_model(nodes: Vec<NodeProto>) -> Model {
    let last = nodes.last().unwrap().output[0].clone();
    let last: &'static str = last.leak();
    let branch = |nodes| body(&[], nodes, &[(last, FLOAT, 1)]);
    let operator = node("If", &["yes"], &["y"])
        .graph("then_branch", branch(nodes))
        .graph("else_branch", branch(vec![node("Relu", &["x"], &[last])]));
    around("If", vec![yes()], operator, 1)
}

#[test]
fn values_of_a_branch_count_with_those_around_it() {
    let (limit, refusals) = smallest_limit(&if_model(chain("outer", &["a", "b", "c"])));

    // `x`, `outer`, `a`, `b` and `c`.
    assert_eq!(limit, 5 * 1024);
    let (node, held, needed) = refusals.last().unwrap();
    assert!(node.starts_with("If_y > relu"), "{node}");
    assert_eq!((*held, *needed), (4 * 1024, 1024));
}

fn loop_model(trips: i64, nodes: Vec<NodeProto>, outputs: &[Output], names: &[&str]) -> Model {
    let mut nodes = nodes;
    nodes.push(node("Identity", &["go"], &["go_on"]));
    let mut all = vec![("go_on", BOOL, 0)];
    all.extend(outputs);
    let inputs = [("i", INT64, 0), ("go", BOOL, 0), ("state", FLOAT, 1)];
    let operator =
        node("Loop", &["trips", "", "outer"], names).graph("body", body(&inputs, nodes, &all));
    around(
        "Loop",
        vec![int_matrix("trips", &[], &[trips])],
        operator,
        1,
    )
}

#[test]
fn the_state_of_a_loop_counts_while_it_grows() {
    // The state doubles, so the last one alone would have a petabyte.
    let nodes = vec![node("Concat", &["state", "state"], &["next"]).int("axis", 0)];
    let model = loop_model(40, nodes, &[("next", FLOAT, 1)], &["y"]);
    let device = Device::flex();
    let session = model.prepare(&device);

    let (node, held, needed) = refusal(run(&session, model.env(&device), MIB, false), MIB);

    assert!(node.starts_with("Loop_y > concat"), "{node}");
    // The run holds `x`, `outer` and the state of 512 KiB, and needs the next one.
    assert_eq!((held, needed), (2 * 1024 + MIB / 2, MIB));
}

#[test]
fn a_loop_counts_its_state_and_what_it_collects() {
    let nodes = || {
        let mut nodes = chain("state", &["next"]);
        nodes.push(node("Relu", &["next"], &["part"]));
        nodes
    };
    let outputs = [("next", FLOAT, 1), ("part", FLOAT, 1)];
    let mut model = loop_model(3, nodes(), &outputs, &["last", "y"]);
    model.outputs = vec![("y", FLOAT, 2)];

    let (limit, refusals) = smallest_limit(&model);

    // In the last round: `x`, `outer`, the state, two parts, and the new state and part.
    assert_eq!(limit, 7 * 1024);
    assert!(
        refusals.last().unwrap().0.starts_with("Loop_y > ")
            || refusals.last().unwrap().0.starts_with("Loop_last > ")
    );

    // It fails in the round that goes too far, not after the last.
    let mut endless = loop_model(1_000_000, nodes(), &outputs, &["last", "y"]);
    endless.outputs = vec![("y", FLOAT, 2)];
    let device = Device::flex();
    let session = endless.prepare(&device);
    let (_, held, needed) = refusal(run(&session, endless.env(&device), MIB, false), MIB);
    assert_eq!((held, needed), (MIB, 1024));
}

fn scan_model(rows: usize, nodes: Vec<NodeProto>, outputs: &[Output], names: &[&str]) -> Model {
    let inputs = [("state", FLOAT, 1), ("row", FLOAT, 1)];
    let operator = node("Scan", &["outer", "rows"], names)
        .int("num_scan_inputs", 1)
        .graph("body", body(&inputs, nodes, outputs));
    let rows = floats("rows", &[rows, 256], &vec![1.0; rows * 256]);
    let mut model = around("Scan", vec![rows], operator, 2);
    model.outputs = vec![(if names[0] == "y" { "y" } else { "all" }, FLOAT, 2)];
    model
}

#[test]
fn a_scan_counts_its_state_its_row_and_what_it_collects() {
    let nodes = vec![
        node("Add", &["state", "row"], &["next"]),
        node("Relu", &["next"], &["part"]),
    ];
    let outputs = [("next", FLOAT, 1), ("part", FLOAT, 1)];
    let model = scan_model(3, nodes, &outputs, &["last", "all"]);

    let (limit, refusals) = smallest_limit(&model);

    // In the last round: `x`, `outer`, the state, the row, two parts, the new state and part.
    assert_eq!(limit, 8 * 1024);
    assert!(refusals.last().unwrap().0.starts_with("Scan_last > "));
}

#[test]
fn the_state_of_a_scan_counts_while_it_grows() {
    let nodes = vec![
        node("Concat", &["state", "state"], &["next"]).int("axis", 0),
        node("Relu", &["row"], &["part"]),
    ];
    let outputs = [("next", FLOAT, 1), ("part", FLOAT, 1)];
    let model = scan_model(40, nodes, &outputs, &["last", "all"]);
    let device = Device::flex();
    let session = model.prepare(&device);

    let (node, _, needed) = refusal(run(&session, model.env(&device), MIB, false), MIB);

    assert!(node.starts_with("Scan_last > concat"), "{node}");
    assert_eq!(needed, MIB);
}

#[test]
fn a_body_inside_of_a_body_counts_all_values_around_it() {
    let inner =
        |name| -> GraphProto { body(&[], chain("next", &["a", name]), &[(name, FLOAT, 1)]) };
    let nodes = vec![
        node("Relu", &["state"], &["next"]),
        node("If", &["yes"], &["final"])
            .graph("then_branch", inner("b"))
            .graph("else_branch", inner("c")),
    ];
    let mut model = loop_model(2, nodes, &[("final", FLOAT, 1)], &["y"]);
    model.constants.push(yes());

    let (limit, refusals) = smallest_limit(&model);

    // In the second round: `x`, `outer`, the state, `next`, `a` and `b`.
    assert_eq!(limit, 6 * 1024);
    let (node, _, _) = refusals.last().unwrap();
    assert_eq!(node.matches(" > ").count(), 2, "{node}");
}

#[test]
fn a_session_runs_again_after_a_refusal() {
    let device = Device::flex();
    let mut model = if_model(chain("outer", &["a", "b", "c"]));
    model.inputs = vec![ramp("x", &[4096])];
    let session = model.prepare(&device);
    let expected = total(&session.run(model.env(&device)).unwrap());

    for asynchronous in [false, true] {
        refusal(
            run(&session, model.env(&device), 40_000, asynchronous),
            40_000,
        );
        let small = run(&session, model.env(&device), 5 * 16_384, asynchronous).unwrap();
        assert_eq!(total(&small), expected);
    }
}

#[test]
fn a_constant_of_the_model_does_not_count() {
    // The weights stay prepared for the next run and take no room from this one.
    let model = Model {
        name: "constants",
        inputs: vec![ramp("x", &[2, 2])],
        constants: vec![ramp("w", &[2, 4096]), ints("to", &[2, 2])],
        nodes: vec![
            constant_of_shape(2.0),
            node("MatMul", &["x", "w"], &["wide"]),
            node("ReduceSum", &["wide"], &["all"]),
        ],
        outputs: vec![("y", FLOAT, 2), ("all", FLOAT, 2)],
    };

    let (limit, refusals) = smallest_limit(&model);

    // `y` and the product. The weight has as many bytes as the product.
    assert_eq!(limit, 16 + 32_768);
    assert_eq!(refusals.last().unwrap().0, "MatMul_wide");
}

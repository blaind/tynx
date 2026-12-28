//! Weights inside the bodies of `If`, `Loop` and `Scan` stay apart from those of the outer graph.
//!
//! Every graph numbers its own weights from zero. All weights here have one shape, so a mix-up
//! changes the numbers and nothing else.

mod common;

use burn::tensor::Device;
use common::*;
use tynx::{Session, onnx_ir::GraphProto};

fn with_weights(mut graph: GraphProto, weights: &[Tensor]) -> GraphProto {
    graph.initializer = weights.iter().map(initializer).collect();
    graph
}

/// `y` of one run each: prepared, prepared and asynchronous, and not prepared.
fn runs(model: &Model, simplify: bool) -> Vec<(&'static str, Vec<f32>)> {
    let device = Device::flex();
    let session = Session::from_bytes_with(&model.bytes(), simplify)
        .unwrap_or_else(|error| panic!("{}: {error}", model.name));
    let prepared = session.prepare(&device).unwrap();
    [
        ("prepared", prepared.run(model.env(&device))),
        (
            "asynchronous",
            drive(prepared.run_async(model.env(&device))).0,
        ),
        ("not prepared", session.run(&device, model.env(&device))),
    ]
    .into_iter()
    .map(|(kind, outputs)| {
        let y = outputs
            .unwrap_or_else(|error| panic!("{} {kind}: {error}", model.name))
            .remove("y")
            .unwrap();
        let data = drive(y.into_data_async()).0.unwrap();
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

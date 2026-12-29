//! Sizes that a model asks for behind an operator that changes them.
//!
//! The parser gives some operators the fixed dimensions of their input, and its simplifier turns
//! `Shape -> Gather` and `Shape -> Slice` into numbers with them.
mod common;

use common::*;
use onnx_ir::Node;
use tynx::{Session, onnx_ir, onnx_ir::NodeProto};

/// `x` is 1x2x4x4 and `large` the output of an operator. The model returns the height and the
/// channels of `large`, each asked for in one of the two ways, and `large` itself.
fn sizes_of(name: &'static str, nodes: Vec<NodeProto>, constants: &[Tensor]) -> Model {
    let ask = vec![
        node("Relu", &["large"], &["behind"]),
        node("Shape", &["behind"], &["shape"]),
        node("Gather", &["shape", "two"], &["height"]),
        node("Slice", &["shape", "one", "two"], &["channels"]),
    ];
    let mut model = Model {
        name,
        inputs: vec![ramp("x", &[1, 2, 4, 4])],
        constants: vec![
            ints("zero", &[0]),
            ints("one", &[1]),
            ints("two", &[2]),
            ints("three", &[3]),
        ],
        nodes: [nodes, ask].concat(),
        outputs: vec![
            ("height", INT64, 1),
            ("channels", INT64, 1),
            ("large", FLOAT, 4),
        ],
    };
    model.constants.extend_from_slice(constants);
    model
}

fn models() -> Vec<(Model, usize)> {
    let large = |op, inputs: &[&str]| node(op, inputs, &["large"]);
    let kernel = floats("kernel", &[2, 2, 3, 3], &[0.5; 36]);
    let nearest = |inputs: &[&str]| large("Resize", inputs).text("mode", "nearest");
    let branch = |nodes| body(&[], nodes, &[("out", FLOAT, 4)]);
    let grow = |of: &str, to: &str| node("Concat", &[of, of], &[to]).int("axis", 2);
    // The size of `x` as a list of one number that the parser does not know.
    let runtime_end = |then: NodeProto| {
        vec![
            node("ReduceMax", &["x"], &["highest"]).int("keepdims", 0),
            node("Cast", &["highest"], &["end_number"]).int("to", INT64.into()),
            node("Unsqueeze", &["end_number", "zero"], &["end"]),
            then,
        ]
    };
    let pads = ints("pads", &[0, 0, 2, 2, 0, 0, 2, 2]);
    vec![
        (
            sizes_of("Pad", vec![large("Pad", &["x", "pads"])], &[pads]),
            8,
        ),
        (
            sizes_of(
                "Pad of some axes",
                vec![large("Pad", &["x", "pads", "", "axes"])],
                &[ints("pads", &[1, 2]), ints("axes", &[-2])],
            ),
            7,
        ),
        (
            sizes_of(
                "Tile",
                vec![large("Tile", &["x", "repeats"])],
                &[ints("repeats", &[1, 1, 3, 3])],
            ),
            12,
        ),
        (
            sizes_of(
                "Resize to sizes",
                vec![nearest(&["x", "", "", "sizes"])],
                &[ints("sizes", &[1, 2, 7, 7])],
            ),
            7,
        ),
        (
            sizes_of(
                "Resize by scales",
                vec![nearest(&["x", "", "scales"])],
                &[floats("scales", &[4], &[1.0, 1.0, 2.0, 2.0])],
            ),
            8,
        ),
        (
            // The largest value of `x` is 1.5, so the end is one.
            sizes_of(
                "Slice to a computed end",
                runtime_end(large("Slice", &["x", "zero", "end", "two"])),
                &[],
            ),
            1,
        ),
        (
            // Without axes, the settings are for the first three.
            sizes_of(
                "Slice with steps and no axes",
                vec![large("Slice", &["x", "from", "to", "", "steps"])],
                &[
                    ints("from", &[0, 0, 0]),
                    ints("to", &[1, 2, 4]),
                    ints("steps", &[1, 1, 3]),
                ],
            ),
            2,
        ),
        (
            sizes_of(
                "Slice with an empty name for the steps",
                vec![large("Slice", &["x", "one", "three", "two", ""])],
                &[],
            ),
            2,
        ),
        (
            sizes_of(
                "Conv that pads itself",
                vec![
                    large("Conv", &["x", "kernel"])
                        .text("auto_pad", "SAME_UPPER")
                        .ints("kernel_shape", &[3, 3]),
                ],
                &[kernel],
            ),
            4,
        ),
        (
            sizes_of(
                "If with branches of two sizes",
                vec![
                    node("ReduceMax", &["x"], &["highest"]).int("keepdims", 0),
                    node("Less", &["highest", "limit"], &["is_low"]),
                    large("If", &["is_low"])
                        .graph(
                            "then_branch",
                            branch(vec![node("Identity", &["x"], &["out"])]),
                        )
                        .graph("else_branch", branch(vec![grow("x", "out")])),
                ],
                &[floats("limit", &[], &[0.0])],
            ),
            8,
        ),
        (
            sizes_of(
                "Loop that grows its state",
                vec![large("Loop", &["trips", "", "x"]).graph(
                    "body",
                    body(
                        &[("i", INT64, 0), ("go", BOOL, 0), ("state", FLOAT, 4)],
                        vec![node("Identity", &["go"], &["go_on"]), grow("state", "next")],
                        &[("go_on", BOOL, 0), ("next", FLOAT, 4)],
                    ),
                )],
                &[int_matrix("trips", &[], &[2])],
            ),
            16,
        ),
        (
            // Inside of a body too, and by an operator that takes its setting from the shape.
            sizes_of(
                "Pad and Split in a branch",
                vec![
                    node("ReduceMax", &["x"], &["highest"]).int("keepdims", 0),
                    node("Less", &["highest", "limit"], &["is_low"]),
                    large("If", &["is_low"])
                        .graph(
                            "then_branch",
                            branch(vec![node("Identity", &["x"], &["out"])]),
                        )
                        .graph(
                            "else_branch",
                            branch(vec![
                                node("Pad", &["x", "pads"], &["padded"]),
                                node("Split", &["padded"], &["out", "rest"])
                                    .int("axis", 2)
                                    .int("num_outputs", 2),
                            ]),
                        ),
                ],
                &[
                    floats("limit", &[], &[0.0]),
                    ints("pads", &[0, 0, 2, 2, 0, 0, 2, 2]),
                ],
            ),
            4,
        ),
    ]
}

#[test]
fn a_model_gets_the_size_that_an_operator_really_returns() {
    let device = tynx::default_device();
    let mut wrong = Vec::new();
    for (model, height) in models() {
        for simplify in [false, true] {
            let outputs = Session::from_bytes_with(&model.bytes(), simplify)
                .and_then(|session| session.prepare(&device))
                .and_then(|session| {
                    let outputs = session.run(model.env(&device))?;
                    drive(session.read_outputs(outputs)).0
                });
            let outputs = match outputs {
                Ok(outputs) => outputs,
                Err(error) => {
                    wrong.push(format!("{}, simplify {simplify}: {error}", model.name));
                    continue;
                }
            };
            let number = |name: &str| outputs[name].iter::<i64>().collect::<Vec<_>>();
            let real = outputs["large"].shape();
            assert_eq!(real[2], height, "{}", model.name);
            if number("height") != [real[2] as i64] || number("channels") != [real[1] as i64] {
                wrong.push(format!(
                    "{}, simplify {simplify}: {:?} and {:?} for {real:?}",
                    model.name,
                    number("height"),
                    number("channels"),
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_slice_without_axes_takes_the_first_ones() {
    let device = tynx::default_device();
    for (inputs, expected) in [
        (&["x", "from", "to", "", "steps"][..], [0.0, 2.0, 8.0, 10.0]),
        (&["x", "from", "to", "", ""], [0.0, 1.0, 4.0, 5.0]),
    ] {
        let mut constants = vec![ints("from", &[0, 0]), ints("to", &[3, 3])];
        if inputs.contains(&"steps") {
            constants.push(ints("steps", &[2, 2]));
        } else {
            constants[1] = ints("to", &[2, 2]);
        }
        let model = Model {
            name: "Slice without axes",
            inputs: vec![floats(
                "x",
                &[3, 4],
                &std::array::from_fn::<_, 12, _>(|i| i as f32),
            )],
            constants,
            nodes: vec![node("Slice", inputs, &["y"])],
            outputs: vec![("y", FLOAT, 2)],
        };
        for simplify in [false, true] {
            let session = Session::from_bytes_with(&model.bytes(), simplify).unwrap();
            let session = session.prepare(&device).unwrap();
            let outputs = session.run(model.env(&device)).unwrap();
            let outputs = drive(session.read_outputs(outputs)).0.unwrap();
            assert_eq!(outputs["y"].shape().to_vec(), [2, 2]);
            assert_eq!(outputs["y"].iter::<f32>().collect::<Vec<_>>(), expected);
        }
    }
}

/// What a Loop collects has one dimension more than an iteration, so the last one is another.
#[test]
fn the_last_axis_of_what_a_loop_collects_is_its_own() {
    let device = tynx::default_device();
    let model = Model {
        name: "collect",
        inputs: vec![floats("x", &[2], &[1.0, 10.0])],
        constants: vec![int_matrix("trips", &[], &[3]), ints("last", &[-1])],
        nodes: vec![
            node("Loop", &["trips", "", "x"], &["state", "rows"]).graph(
                "body",
                body(
                    &[("i", INT64, 0), ("go", BOOL, 0), ("before", FLOAT, 1)],
                    vec![
                        node("Identity", &["go"], &["go_on"]),
                        node("Add", &["before", "before"], &["after"]),
                        node("Identity", &["before"], &["row"]),
                    ],
                    &[("go_on", BOOL, 0), ("after", FLOAT, 1), ("row", FLOAT, 1)],
                ),
            ),
            node("ReduceSum", &["rows", "last"], &["y"]).int("keepdims", 0),
        ],
        outputs: vec![("y", FLOAT, 1)],
    };
    for simplify in [false, true] {
        let session = Session::from_bytes_with(&model.bytes(), simplify).unwrap();
        let session = session.prepare(&device).unwrap();

        let outputs = session.run(model.env(&device)).unwrap();

        let y = drive(session.read_outputs(outputs)).0.unwrap();
        let sums = y["y"].iter::<f32>().collect::<Vec<_>>();
        assert_eq!(sums, [11.0, 22.0, 44.0], "simplify {simplify}");
    }
}

/// The simplifier still replaces sizes that follow from the model.
#[test]
fn sizes_that_follow_from_the_model_are_known_before_the_run() {
    let computed = [
        "Slice to a computed end",
        // The parser does not know the axes here.
        "Slice with steps and no axes",
        "If with branches of two sizes",
        "Loop that grows its state",
        "Pad and Split in a branch",
    ];
    for (model, _) in models() {
        let session = Session::from_bytes(&model.bytes()).unwrap();
        let mut nodes = session.graph().nodes.iter();

        let asks = nodes.any(|node| matches!(node, Node::Shape(_)));

        assert_eq!(asks, computed.contains(&model.name), "{}", model.name);
    }
}

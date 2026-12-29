//! Values whose names the parser would take for one. They used to give wrong numbers.
//!
//! The parser writes names in small letters with `_` for everything else, and calls the outputs of
//! its own nodes `relu1_out1`.
mod common;

use burn::tensor::{Device, TensorData};
use common::*;
use protobuf::Message;
use tynx::{
    Session,
    onnx_ir::{ModelProto, NodeProto},
};

/// All outputs of a model, by their names in the file, with and without simplification.
fn run(model: &Model) -> Vec<(String, Vec<f32>)> {
    let runs = [false, true].map(|simplify| {
        let device = Device::flex();
        let session = Session::from_bytes_with(&model.bytes(), simplify).unwrap();
        let inputs: Vec<_> = session.inputs().iter().map(|input| &input.name).collect();
        let declared: Vec<_> = model.inputs.iter().map(|input| input.name).collect();
        assert_eq!(inputs, declared);
        let prepared = session.prepare(&device).unwrap();
        let outputs = prepared.run(model.env(&device)).unwrap();
        let outputs = drive(prepared.read_outputs(outputs)).0.unwrap();
        let numbers = |name: &str| outputs[name].clone().convert::<f32>().iter().collect();
        let names = model.outputs.iter().map(|(name, ..)| *name);
        names
            .map(|name| (name.to_string(), numbers(name)))
            .collect::<Vec<_>>()
    });
    assert_eq!(runs[0], runs[1], "{}", model.name);
    runs[0].clone()
}

/// The output `y` of a model with the inputs `x` = [1, 2] and `others`.
fn y(others: Vec<Tensor>, weights: Vec<Tensor>, nodes: Vec<NodeProto>) -> Vec<f32> {
    let mut inputs = vec![floats("x", &[2], &[1.0, 2.0])];
    inputs.extend(others);
    let model = Model {
        name: "names",
        inputs,
        constants: weights,
        nodes,
        outputs: vec![("y", FLOAT, 1)],
    };
    run(&model).remove(0).1
}

/// Two names in the writing of exporters and of people.
const PAIRS: [(&str, &str); 9] = [
    ("a", "b"),
    ("a", "A"),
    ("t.0", "t_0"),
    ("layers.1.weight", "layers_1_weight"),
    ("/block/Relu_output_0", "/block/relu_output_0"),
    ("onnx::Add_1", "onnx_Add_1"),
    ("/c/[-1]", "/c/[1]"),
    ("zeros_D_H_W", "zeros_D_H_W_"),
    ("hiddenState", "hidden_state"),
];

#[test]
fn values_weights_and_inputs_stay_apart() {
    let tens = |name| floats(name, &[2], &[10.0, 20.0]);
    for (one, other) in PAIRS {
        for (first, second) in [(one, other), (other, one)] {
            let difference = node("Sub", &[first, second], &["y"]);
            let neg = || node("Neg", &["x"], &[first]);
            let double = node("Add", &["x", "x"], &[second]);
            let two_values = vec![neg(), double, difference.clone()];
            assert_eq!(y(vec![], vec![], two_values), [-3.0, -6.0], "{first}");
            let nodes = || vec![neg(), difference.clone()];
            let input = y(vec![tens(second)], vec![], nodes());
            assert_eq!(input, [-11.0, -22.0], "{first} and the input {second}");
            let weight = y(vec![], vec![tens(second)], nodes());
            assert_eq!(weight, [-11.0, -22.0], "{first} and the weight {second}");
            let weights = vec![floats(first, &[2], &[1.0, 1.0]), tens(second)];
            let nodes = vec![
                node("Mul", &["x", first], &["z"]),
                node("Sub", &["z", second], &["y"]),
            ];
            assert_eq!(y(vec![], weights, nodes), [-9.0, -18.0], "two weights");
            let nodes = vec![
                node("Mul", &["x", first], &["z"]),
                node("Sub", &["z", second], &["y"]),
            ];
            let inputs = vec![floats(first, &[2], &[1.0, 1.0]), tens(second)];
            assert_eq!(y(inputs, vec![], nodes), [-9.0, -18.0], "two inputs");
        }
    }
}

#[test]
fn an_input_can_have_a_name_that_the_parser_gives_to_its_nodes() {
    for name in [
        "relu1_out1",
        "Relu1.Out1",
        "add1_out1",
        "constant1_out1",
        "custom1_out1",
    ] {
        let input = floats(name, &[2], &[10.0, 20.0]);
        let nodes = vec![
            node("Relu", &["x"], &["a"]),
            node("Add", &["a", name], &["b"]),
            node("Mul", &["b", "two"], &["y"]),
        ];
        let two = floats("two", &[1], &[2.0]);
        assert_eq!(y(vec![input], vec![two], nodes), [22.0, 44.0], "{name}");
    }
}

/// A body sees the values around it, and has names of its own.
#[test]
fn values_stay_apart_in_the_bodies_of_if_and_loop() {
    let truth = |name, value: bool| Tensor {
        name,
        data: TensorData::new(vec![value], [0_usize; 0]),
    };
    for (outer, inner) in [
        ("a", "b"),
        ("a", "A"),
        ("relu1_out1", "z"),
        ("z", "neg1_out1"),
        ("t.0", "t_0"),
    ] {
        // The node of the second branch is also the first Neg of its graph, like the one outside.
        let branch = |operator: &str, input: &str| {
            let nodes = vec![
                node(operator, &[input], &[inner]),
                node("Sub", &[outer, inner], &["out"]),
            ];
            body(&[], nodes, &[("out", FLOAT, 1)])
        };
        let nodes = vec![
            node("Neg", &["x"], &[outer]),
            node("If", &["yes"], &["y"])
                .graph("then_branch", branch("Relu", "x"))
                .graph("else_branch", branch("Neg", outer)),
        ];
        for yes in [true, false] {
            let result = y(vec![truth("yes", yes)], vec![], nodes.clone());
            assert_eq!(result, [-2.0, -4.0], "If {yes} with {outer} and {inner}");
        }

        let again = body(
            &[("i", INT64, 0), ("go", BOOL, 0), (inner, FLOAT, 1)],
            vec![
                node("Identity", &["go"], &["go_on"]),
                node("Add", &[inner, outer], &["next"]),
            ],
            &[("go_on", BOOL, 0), ("next", FLOAT, 1)],
        );
        let nodes = vec![
            node("Neg", &["x"], &[outer]),
            node("Loop", &["trips", "", "x"], &["y"]).graph("body", again),
        ];
        let trips = int_matrix("trips", &[], &[3]);
        let result = y(vec![], vec![trips], nodes);
        assert_eq!(result, [-2.0, -4.0], "Loop with {outer} and {inner}");
    }
}

/// Names that Tynx itself makes up, and those that it takes if they are in use.
#[test]
fn a_model_can_already_have_the_names_that_tynx_adds() {
    let list = |name, values: &[i64]| ints(name, values);
    for taken in [
        "to",
        "y__tynx_before_shape",
        "Y::tynx::before::shape",
        "y__tynx_before_shape_2",
    ] {
        let nodes = vec![
            node("Slice", &["x", "from", "until"], &["y"]),
            node("Identity", &[taken], &["until"]),
        ];
        let nodes = nodes.into_iter().rev().collect();
        let others = vec![list(taken, &[1])];
        assert_eq!(y(others, vec![list("from", &[0])], nodes), [1.0], "{taken}");
        // The end of the slice has the name itself.
        let nodes = vec![node("Slice", &["x", "from", taken], &["y"])];
        let others = vec![list(taken, &[1])];
        assert_eq!(y(others, vec![list("from", &[0])], nodes), [1.0], "{taken}");
    }
    for state in ["state", "y__tynx_sequences", "Y_tynx_sequences"] {
        let lengths = Tensor {
            name: "lengths",
            data: TensorData::new(vec![2_i32], [1]),
        };
        let nodes = vec![
            node("Reshape", &["x", "form"], &["steps"]),
            node("RNN", &["steps", "w", "r", "", "lengths", state], &["y"]).int("hidden_size", 1),
        ];
        let weights = vec![
            list("form", &[2, 1, 1]),
            floats("w", &[1, 1, 1], &[1.0]),
            floats("r", &[1, 1, 1], &[1.0]),
        ];
        let start = floats(state, &[1, 1, 1], &[0.5]);
        let result = y(vec![lengths, start], weights, nodes);
        let first = 1.5_f32.tanh();
        let expected = [first, (2.0 + first).tanh()];
        let close = result
            .iter()
            .zip(expected)
            .all(|(a, b)| (a - b).abs() < 1e-6);
        assert!(result.len() == 2 && close, "{state}: {result:?}");
    }
}

#[test]
fn inputs_outputs_and_weights_keep_their_names() {
    let weights = || {
        vec![
            floats("layers.1.weight", &[2], &[1.0, 2.0]),
            floats("layers_1_weight", &[2], &[10.0, 20.0]),
        ]
    };
    let mut model = Model {
        name: "public names",
        inputs: vec![
            floats("X", &[2], &[1.0, 1.0]),
            floats("x", &[2], &[5.0, 5.0]),
        ],
        constants: weights(),
        nodes: vec![
            node("Add", &["X", "layers.1.weight"], &["Y"]),
            node("Add", &["x", "layers_1_weight"], &["y"]),
            node("Add", &["Y", "y"], &["relu1_out1"]),
        ],
        outputs: vec![("Y", FLOAT, 1), ("y", FLOAT, 1), ("relu1_out1", FLOAT, 1)],
    };
    let expected = [
        ("Y", vec![2.0, 3.0]),
        ("y", vec![15.0, 25.0]),
        ("relu1_out1", vec![17.0, 28.0]),
    ];
    let expected = expected.map(|(name, numbers)| (name.to_string(), numbers));
    assert_eq!(run(&model), expected);

    let session = Session::from_bytes(&model.bytes()).unwrap();
    let mut names: Vec<_> = session.initializer_names().values().cloned().collect();
    names.sort();
    names.dedup();
    assert_eq!(names, ["layers.1.weight", "layers_1_weight"]);

    let device = Device::flex();
    let prepared = session.prepare(&device).unwrap();
    let input = model.inputs.remove(0);
    assert_eq!(input.name, "X");
    let error = prepared.run(model.env(&device)).unwrap_err();
    let error = error.to_string();
    assert!(error.contains("value 'X' not found"), "{error}");
}

/// What a run without an input says, and what the parser says about a broken weight.
#[test]
fn errors_have_the_names_of_the_file() {
    let device = Device::flex();
    let missing = |nodes: Vec<NodeProto>| {
        let mut model = Model {
            name: "missing",
            inputs: vec![
                floats("X", &[2], &[1.0, 1.0]),
                floats("x", &[2], &[5.0, 5.0]),
            ],
            constants: vec![ints("one", &[1])],
            nodes,
            outputs: vec![("y", FLOAT, 1)],
        };
        let session = Session::from_bytes(&model.bytes()).unwrap();
        model.inputs.remove(0);
        let error = session.run(&device, model.env(&device)).unwrap_err();
        error.to_string()
    };
    let sum = || node("Add", &["X", "x"], &["sum"]);
    let again = body(
        &[("i", INT64, 0), ("go", BOOL, 0)],
        vec![node("Identity", &["go"], &["go_on"]), sum()],
        &[("go_on", BOOL, 0), ("sum", FLOAT, 1)],
    );
    let nodes = [
        vec![node("Add", &["X", "x"], &["y"])],
        vec![node("Identity", &["X"], &["y"])],
        vec![
            node("Squeeze", &["one"], &["trips"]),
            node("Loop", &["trips", ""], &["all"]).graph("body", again),
            node("ReduceSum", &["all"], &["y"]).int("keepdims", 0),
        ],
    ];
    for nodes in nodes {
        let error = missing(nodes);
        assert!(error.contains("value 'X' not found"), "{error}");
    }

    let model = Model {
        name: "broken",
        inputs: vec![floats("x", &[2], &[5.0, 5.0])],
        constants: vec![
            floats("w_1", &[2], &[1.0, 2.0]),
            floats("W.1", &[2], &[1.0, 2.0]),
        ],
        nodes: vec![
            node("Add", &["x", "w_1"], &["z"]),
            node("Add", &["z", "W.1"], &["y"]),
        ],
        outputs: vec![("y", FLOAT, 1)],
    };
    let mut model = ModelProto::parse_from_bytes(&model.bytes()).unwrap();
    model.graph.as_mut().unwrap().initializer[1].dims = vec![3];
    let error = Session::from_bytes(&model.write_to_bytes().unwrap()).unwrap_err();
    assert!(error.to_string().contains("'W.1'"), "{error}");
}

/// The weights of a Conv that is an input go a way of their own through the parser.
#[test]
fn a_kernel_from_an_input_stays_apart_from_another_input() {
    let model = Model {
        name: "kernels",
        inputs: vec![
            floats("w", &[1, 1, 1, 2], &[1.0, 2.0]),
            floats("W", &[1, 1, 1, 1], &[3.0]),
        ],
        constants: vec![],
        nodes: vec![node("Conv", &["w", "W"], &["y"])],
        outputs: vec![("y", FLOAT, 4)],
    };
    assert_eq!(run(&model)[0].1, [3.0, 6.0]);
}

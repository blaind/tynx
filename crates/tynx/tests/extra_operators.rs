//! Operators that the parser does not know, against the same computation in simple operators.
mod common;

use burn::tensor::Device;
use common::*;
use tynx::{
    Session,
    onnx_ir::{AttributeType, NodeProto},
};

/// `y` of a model, prepared and in an asynchronous run.
fn run(model: &Model) -> (Vec<usize>, Vec<f32>) {
    let device = tynx::default_device();
    let session = model.prepare(&device);
    let read = |outputs| {
        let y = drive(session.read_outputs(outputs))
            .0
            .unwrap()
            .remove("y")
            .unwrap();
        (y.shape().to_vec(), y.iter::<f32>().collect::<Vec<_>>())
    };
    let waiting = read(session.run(model.env(&device)).unwrap());
    let polled = read(drive(session.run_async(model.env(&device))).0.unwrap());
    assert_eq!(waiting, polled, "{}", model.name);
    waiting
}

fn assert_close(
    name: &str,
    (dims, values): &(Vec<usize>, Vec<f32>),
    expected: &(Vec<usize>, Vec<f32>),
) {
    assert_eq!(dims, &expected.0, "{name}");
    for (value, expected) in values.iter().zip(&expected.1) {
        assert!(
            (value - expected).abs() < 1e-5,
            "{name}: {values:?}, expected {:?}",
            expected
        );
    }
}

fn model(name: &'static str, x: Tensor, constants: &[Tensor], nodes: Vec<NodeProto>) -> Model {
    let rank = x.data.rank();
    Model {
        name,
        inputs: vec![x],
        constants: constants.to_vec(),
        nodes,
        outputs: vec![("y", FLOAT, rank)],
    }
}

#[test]
fn rms_normalization_matches_its_definition() {
    let x = ramp("x", &[2, 3, 4]);
    let scale = floats("scale", &[4], &[1.0, 0.5, -2.0, 3.0]);
    for (axis, axes) in [(-1, vec![2]), (1, vec![1, 2]), (0, vec![0, 1, 2])] {
        let operator = node("RMSNormalization", &["x", "scale"], &["y"])
            .int("axis", axis)
            .attribute("epsilon", AttributeType::FLOAT, |attribute| {
                attribute.f = 0.01
            });
        let simple = vec![
            node("Mul", &["x", "x"], &["squares"]),
            node("ReduceMean", &["squares", "axes"], &["mean"]),
            node("Add", &["mean", "epsilon"], &["positive"]),
            node("Sqrt", &["positive"], &["rms"]),
            node("Div", &["x", "rms"], &["normalized"]),
            node("Mul", &["normalized", "scale"], &["y"]),
        ];
        let constants = [
            scale.clone(),
            floats("epsilon", &[], &[0.01]),
            ints("axes", &axes),
        ];

        let actual = run(&model(
            "operator",
            x.clone(),
            &constants[..1],
            vec![operator],
        ));

        let expected = run(&model("simple", x.clone(), &constants, simple));
        assert_close(&format!("axis {axis}"), &actual, &expected);
    }
}

/// The definition of ONNX, for an input of batch, heads, sequence and values.
fn rotate(
    x: &[f32],
    dims: [usize; 4],
    rotated: usize,
    is_interleaved: bool,
    angle: impl Fn(usize, usize, usize) -> f32,
) -> Vec<f32> {
    let [batches, heads, steps, values] = dims;
    let mut y = x.to_vec();
    for (batch, head, step, pair) in (0..batches * heads * steps * rotated / 2).map(|index| {
        let half = rotated / 2;
        (
            index / (heads * steps * half),
            index / (steps * half) % heads,
            index / half % steps,
            index % half,
        )
    }) {
        let start = ((batch * heads + head) * steps + step) * values;
        let (first, second) = if is_interleaved {
            (start + 2 * pair, start + 2 * pair + 1)
        } else {
            (start + pair, start + pair + rotated / 2)
        };
        let (sin, cos) = angle(batch, step, pair).sin_cos();
        y[first] = cos * x[first] - sin * x[second];
        y[second] = sin * x[first] + cos * x[second];
    }
    y
}

#[test]
fn rotary_embedding_matches_its_definition() {
    // Angles for five positions and three pairs of values.
    let angles = (0..15).map(|index| index as f32 * 0.3).collect::<Vec<_>>();
    let positions = [4_usize, 0, 2, 1, 1, 3];
    let cache = |name, of: fn(f32) -> f32| {
        floats(
            name,
            &[5, 3],
            &angles.iter().map(|angle| of(*angle)).collect::<Vec<_>>(),
        )
    };
    let constants = [
        cache("cos", f32::cos),
        cache("sin", f32::sin),
        int_matrix(
            "positions",
            &[2, 3],
            &positions.map(|position| position as i64),
        ),
    ];
    let dims = [2, 2, 3, 6];
    let x = ramp("x", &dims);
    let flat = x.data.iter::<f32>().collect::<Vec<_>>();
    for (rotated, is_interleaved) in [(0, false), (0, true), (4, false), (4, true)] {
        let operator = node("RotaryEmbedding", &["x", "cos", "sin", "positions"], &["y"])
            .int("interleaved", is_interleaved.into())
            .int("rotary_embedding_dim", rotated);

        let actual = run(&model(
            "four dimensions",
            x.clone(),
            &constants,
            vec![operator.clone()],
        ));

        let rotated = if rotated == 0 { 6 } else { rotated as usize };
        let angle = |batch, step, pair| angles[positions[batch * 3 + step] * 3 + pair];
        let expected = (
            dims.to_vec(),
            rotate(&flat, dims, rotated, is_interleaved, angle),
        );
        let name = format!("{rotated} values, interleaved {is_interleaved}");
        assert_close(&name, &actual, &expected);

        // The same input as batch, sequence and all values of the heads.
        let nodes = vec![
            node("Transpose", &["x"], &["by_step"]).ints("perm", &[0, 2, 1, 3]),
            node("Reshape", &["by_step", "joined_dims"], &["joined"]),
            NodeProto {
                input: vec![
                    "joined".into(),
                    "cos".into(),
                    "sin".into(),
                    "positions".into(),
                ],
                output: vec!["rotated".into()],
                ..operator.int("num_heads", 2)
            },
            node("Reshape", &["rotated", "split_dims"], &["split"]),
            node("Transpose", &["split"], &["y"]).ints("perm", &[0, 2, 1, 3]),
        ];
        let mut constants = constants.to_vec();
        constants.extend([
            ints("joined_dims", &[2, 3, 12]),
            ints("split_dims", &[2, 3, 2, 6]),
        ]);

        let actual = run(&model("three dimensions", x.clone(), &constants, nodes));

        assert_close(&format!("{name}, joined heads"), &actual, &expected);
    }
}

#[test]
fn inputs_that_do_not_fit_are_errors_with_the_name_of_the_operator() {
    let table = floats("table", &[5, 3], &[0.5; 15]);
    let positions = int_matrix("positions", &[2, 3], &[0; 6]);
    let rotary = |inputs: &[&str]| node("RotaryEmbedding", inputs, &["y"]);
    let cases = [
        (
            "a scale of another size",
            node("RMSNormalization", &["x", "scale"], &["y"]),
        ),
        (
            "an axis outside of the input",
            node("RMSNormalization", &["x", "one"], &["y"]).int("axis", 4),
        ),
        (
            "a table without positions",
            rotary(&["x", "table", "table"]),
        ),
        (
            "more values than there are",
            rotary(&["x", "table", "table", "positions"]).int("rotary_embedding_dim", 8),
        ),
        (
            "an odd number of values",
            rotary(&["x", "table", "table", "positions"]).int("rotary_embedding_dim", 3),
        ),
    ];
    for (name, operator) in cases {
        let kind = operator.op_type.clone();
        let constants = [
            table.clone(),
            positions.clone(),
            floats("scale", &[5], &[1.0; 5]),
            floats("one", &[1], &[1.0]),
        ];
        let model = model(name, ramp("x", &[2, 2, 3, 6]), &constants, vec![operator]);
        let device = Device::flex();

        let error = Session::from_bytes(&model.bytes())
            .and_then(|session| session.prepare(&device))
            .and_then(|session| session.run(model.env(&device)))
            .unwrap_err()
            .to_string();

        assert!(error.contains(&kind), "{name}: {error}");
    }
}

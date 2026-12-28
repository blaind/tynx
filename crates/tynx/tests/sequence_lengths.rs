//! LSTM, GRU and RNN with sequences of several lengths in one batch, as speech models use them.
mod common;

use common::*;
use tynx::onnx_ir::NodeProto;

const STEPS: usize = 4;
const VALUES: usize = 2;
const HIDDEN: usize = 3;

/// Dimensions and values of an output.
type Output = (Vec<usize>, Vec<f32>);

/// Values between -0.5 and 0.5 that do not repeat.
fn weights(name: &'static str, dims: &[usize]) -> Tensor {
    let count = dims.iter().product::<usize>();
    let values = (0..count).map(|index| (index as f32 * 0.37).sin() / 2.0);
    floats(name, dims, &values.collect::<Vec<_>>())
}

/// All outputs of an operator for sequences of the same number of steps.
fn run(
    operator: &NodeProto,
    directions: usize,
    sequences: &[Vec<f32>],
    lengths: Option<&[i64]>,
) -> Vec<Output> {
    let steps = sequences[0].len() / VALUES;
    let gates = match operator.op_type.as_str() {
        "LSTM" => 4,
        "GRU" => 3,
        _ => 1,
    };
    let by_step = (0..steps)
        .flat_map(|step| {
            let values = sequences.iter();
            values.flat_map(move |values| &values[step * VALUES..][..VALUES])
        })
        .copied()
        .collect::<Vec<_>>();
    let mut operator = operator.clone();
    let mut inputs = vec![floats("x", &[steps, sequences.len(), VALUES], &by_step)];
    if let Some(lengths) = lengths {
        operator.input.push("lengths".to_string());
        inputs.push(ints("lengths", lengths));
    }
    let outputs = [("y", FLOAT, 4), ("last", FLOAT, 3), ("cell", FLOAT, 3)];
    let model = Model {
        name: "recurrent",
        inputs,
        constants: vec![
            weights("w", &[directions, gates * HIDDEN, VALUES]),
            weights("r", &[directions, gates * HIDDEN, HIDDEN]),
            weights("b", &[directions, 2 * gates * HIDDEN]),
        ],
        outputs: outputs[..operator.output.len()].to_vec(),
        nodes: vec![operator],
    };
    let device = tynx::default_device();
    let session = model.prepare(&device);
    let mut outputs = drive(session.run_async(model.env(&device))).0.unwrap();
    let read = |(name, ..): &(&str, i32, usize)| {
        let value = outputs.remove(*name).unwrap();
        let data = drive(value.into_data_async()).0.unwrap();
        (data.shape().to_vec(), data.iter::<f32>().collect())
    };
    model.outputs.iter().map(read).collect()
}

/// The values of one sequence in one row of an output, whose last dimensions are batch and values.
fn of_sequence(output: &Output, row: usize, sequence: usize) -> &[f32] {
    let sequences = output.0[output.0.len() - 2];
    &output.1[(row * sequences + sequence) * HIDDEN..][..HIDDEN]
}

fn assert_close(name: &str, actual: &[f32], expected: &[f32]) {
    let mut pairs = actual.iter().zip(expected);
    let is_close = pairs.all(|(value, expected)| (value - expected).abs() < 1e-5);
    assert!(is_close, "{name}: {actual:?}, expected {expected:?}");
}

#[test]
fn every_sequence_of_a_batch_ends_at_its_own_length() {
    let lengths = [2_usize, 4, 1];
    let sequences = lengths.map(|length| {
        let values = (0..STEPS * VALUES).map(|index| {
            // Padding must not affect the output or the final states, even if it is NaN.
            let is_part = index < length * VALUES;
            if is_part {
                index as f32 * 0.4 - 1.0
            } else {
                f32::NAN
            }
        });
        values.collect::<Vec<_>>()
    });
    let operators = [
        ("LSTM", "forward", 1),
        ("LSTM", "reverse", 1),
        ("LSTM", "bidirectional", 2),
        ("GRU", "forward", 1),
        ("GRU", "reverse", 1),
        ("RNN", "forward", 1),
        ("RNN", "reverse", 1),
    ];
    for (op, direction, directions) in operators {
        let outputs = ["y", "last", "cell"];
        let outputs = &outputs[..if op == "LSTM" { 3 } else { 2 }];
        let operator = node(op, &["x", "w", "r", "b"], outputs)
            .int("hidden_size", HIDDEN as i64)
            .text("direction", direction);

        let given = lengths.map(|length| length as i64);
        let together = run(&operator, directions, &sequences, Some(&given));

        assert_eq!(together[0].0, [STEPS, directions, 3, HIDDEN]);
        for (index, length) in lengths.into_iter().enumerate() {
            let alone = [sequences[index][..length * VALUES].to_vec()];
            let alone = run(&operator, directions, &alone, None);
            let name = format!("{op} {direction}, length {length}");
            for row in 0..STEPS * directions {
                let expected = if row < length * directions {
                    of_sequence(&alone[0], row, 0)
                } else {
                    &[0.0; HIDDEN]
                };
                let actual = of_sequence(&together[0], row, index);
                assert_close(&format!("{name}, row {row}"), actual, expected);
            }
            for (state, expected) in together[1..].iter().zip(&alone[1..]) {
                for row in 0..directions {
                    let actual = of_sequence(state, row, index);
                    let expected = of_sequence(expected, row, 0);
                    assert_close(&format!("{name}, last state"), actual, expected);
                }
            }
        }
    }
}

/// The lengths may come from the model, and the operator may be inside of a body.
#[test]
fn lengths_reach_an_operator_inside_of_a_body() {
    let lstm = node("LSTM", &["x", "w", "r", "b", "lengths"], &["y"]);
    let lstm = lstm.int("hidden_size", HIDDEN as i64);
    let other = node("Mul", &["other", "nothing"], &["y"]);
    let branch = |node| body(&[], vec![node], &[("y", FLOAT, 4)]);
    let model = Model {
        name: "branch",
        inputs: vec![weights("x", &[STEPS, 2, VALUES])],
        constants: vec![
            weights("w", &[1, 4 * HIDDEN, VALUES]),
            weights("r", &[1, 4 * HIDDEN, HIDDEN]),
            weights("b", &[1, 8 * HIDDEN]),
            weights("other", &[STEPS, 1, 2, HIDDEN]),
            floats("nothing", &[], &[0.0]),
            ints("one", &[1]),
            ints("two", &[2]),
        ],
        nodes: vec![
            node("Shape", &["x"], &["dims"]),
            node("Slice", &["dims", "one", "two"], &["batch"]),
            node("Concat", &["batch", "one"], &["lengths"]).int("axis", 0),
            node("ReduceMax", &["x"], &["highest"]).int("keepdims", 0),
            node("Greater", &["highest", "nothing"], &["is_positive"]),
            node("If", &["is_positive"], &["y"])
                .graph("then_branch", branch(lstm))
                .graph("else_branch", branch(other)),
        ],
        outputs: vec![("y", FLOAT, 4)],
    };
    let device = tynx::default_device();
    let session = model.prepare(&device);

    let mut outputs = session.run(model.env(&device)).unwrap();

    let y = drive(outputs.remove("y").unwrap().into_data_async())
        .0
        .unwrap();
    let y = (y.shape().to_vec(), y.iter::<f32>().collect());
    let has_values = |step, sequence| of_sequence(&y, step, sequence).iter().any(|x| *x != 0.0);
    // The sequences are two steps and one step long.
    for step in 0..STEPS {
        let actual = [has_values(step, 0), has_values(step, 1)];
        assert_eq!(actual, [step < 2, step < 1], "step {step}");
    }
}

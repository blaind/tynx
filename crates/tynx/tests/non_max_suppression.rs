//! Selection of boxes by score and overlap, behind a small detector as PyTorch exports it.
mod common;

use burn::tensor::Device;
use common::*;
use tynx::{Session, onnx_ir::NodeProto};

/// Boxes along one row: 0 and 1 overlap by two thirds, 2 is apart, 3 lies on 2.
const BOXES: [f32; 16] = [
    0.0, 0.0, 1.0, 5.0, //
    0.0, 1.0, 1.0, 6.0, //
    0.0, 10.0, 1.0, 15.0, //
    0.0, 10.0, 1.0, 15.0,
];

fn model(name: &'static str, boxes: &[f32], scores: &[f32], operator: NodeProto) -> Model {
    let count = boxes.len() / 4;
    let classes = scores.len() / count;
    Model {
        name,
        inputs: vec![
            floats("boxes", &[1, count, 4], boxes),
            floats("scores", &[1, classes, count], scores),
        ],
        constants: vec![
            int_matrix("limit", &[], &[10]),
            int_matrix("one", &[1], &[1]),
            floats("half", &[1], &[0.5]),
            floats("most", &[], &[0.7]),
            floats("low", &[1], &[0.3]),
        ],
        nodes: vec![operator],
        outputs: vec![("y", INT64, 2)],
    }
}

fn select(model: &Model, device: &Device) -> tynx::Result<Vec<[i64; 3]>> {
    let session = Session::from_bytes(&model.bytes())?.prepare(device)?;
    let read = |outputs| {
        let y = drive(session.read_outputs(outputs)).0?.remove("y").unwrap();
        assert_eq!(y.shape()[1], 3);
        let values = y.iter::<i64>().collect::<Vec<_>>();
        tynx::Result::Ok(
            values
                .chunks(3)
                .map(|row| [row[0], row[1], row[2]])
                .collect::<Vec<_>>(),
        )
    };
    let waiting = read(session.run(model.env(device))?)?;
    let polled = read(drive(session.run_async(model.env(device))).0?)?;
    assert_eq!(waiting, polled, "{}", model.name);
    Ok(waiting)
}

#[test]
fn keeps_the_best_of_overlapping_boxes() {
    let device = tynx::default_device();
    let scores = [0.8, 0.9, 0.2, 0.4];
    let operator = |inputs: &[&str]| node("NonMaxSuppression", inputs, &["y"]);
    let selections = [
        (vec!["boxes", "scores", "limit", "half"], vec![1, 3]),
        // Boxes 0 and 1 overlap less than that, and 2 and 3 completely.
        (vec!["boxes", "scores", "limit", "most"], vec![1, 0, 3]),
        (vec!["boxes", "scores", "limit", "half", "low"], vec![1, 3]),
        (vec!["boxes", "scores", "one", "half"], vec![1]),
        // Without a limit, ONNX selects nothing.
        (vec!["boxes", "scores"], vec![]),
    ];
    for (inputs, expected) in selections {
        let selected = select(
            &model("corners", &BOXES, &scores, operator(&inputs)),
            &device,
        )
        .unwrap();

        let expected = expected
            .iter()
            .map(|&index| [0, 0, index])
            .collect::<Vec<_>>();
        assert_eq!(selected, expected, "{inputs:?}");
    }
}

#[test]
fn classes_do_not_suppress_each_other() {
    let device = tynx::default_device();
    let scores = [0.8, 0.9, 0.2, 0.4, 0.7, 0.1, 0.6, 0.5];
    // The middle and the size of every box instead of two corners.
    let centers = BOXES
        .chunks(4)
        .flat_map(|side| {
            let middle = |axis: usize| (side[axis] + side[axis + 2]) / 2.0;
            [middle(0), middle(1), side[2] - side[0], side[3] - side[1]]
        })
        .collect::<Vec<_>>();
    let operator = node(
        "NonMaxSuppression",
        &["boxes", "scores", "limit", "half"],
        &["y"],
    );
    for (name, boxes, operator) in [
        ("corners", &BOXES[..], operator.clone()),
        ("centers", &centers, operator.int("center_point_box", 1)),
    ] {
        let selected = select(&model(name, boxes, &scores, operator), &device).unwrap();

        assert_eq!(
            selected,
            [[0, 0, 1], [0, 0, 3], [0, 1, 0], [0, 1, 2]],
            "{name}"
        );
    }
}

#[test]
fn scores_for_another_number_of_boxes_are_an_error() {
    let mut model = model(
        "misfit",
        &BOXES,
        &[0.5; 4],
        node(
            "NonMaxSuppression",
            &["boxes", "scores", "limit", "half"],
            &["y"],
        ),
    );
    model.inputs[1] = floats("scores", &[2, 1, 2], &[0.5; 4]);

    let error = select(&model, &Device::flex()).unwrap_err().to_string();

    assert!(error.contains("NonMaxSuppression"), "{error}");
}

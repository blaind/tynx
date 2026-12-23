//! Sizes that a model computes from its input shapes stay on the host.
//!
//! The models follow what PyTorch exports for open dimensions. On a graphics card a run must not
//! read anything back for them, because an asynchronous run would have to wait for each value.

mod common;

use burn::tensor::Device;
use common::*;
use tynx::{Env, Session, Value, onnx_ir::NodeProto};

/// The shape of `x`, one of its dimensions, and that dimension as a list.
fn dimension(axis: &'static str, number: &str, list: &str) -> [NodeProto; 2] {
    [
        node("Gather", &["shape", axis], &[number]).int("axis", 0),
        node("Unsqueeze", &[number, "zero_list"], &[list]),
    ]
}

fn model(name: &'static str, x: Tensor, nodes: Vec<NodeProto>, outputs: &[Output]) -> Model {
    let mut all = vec![node("Shape", &["x"], &["shape"])];
    all.extend(nodes);
    Model {
        name,
        inputs: vec![x],
        constants: vec![
            int_matrix("zero", &[], &[0]),
            int_matrix("one", &[], &[1]),
            int_matrix("two", &[], &[2]),
            ints("zero_list", &[0]),
            ints("one_list", &[1]),
            ints("two_list", &[2]),
            ints("rest", &[-1]),
        ],
        nodes: all,
        outputs: outputs.to_vec(),
    }
}

fn models() -> Vec<(Model, Vec<usize>)> {
    let view = [
        dimension("zero", "n", "n_list").to_vec(),
        vec![
            node("Concat", &["n_list", "rest"], &["to"]).int("axis", 0),
            node("Reshape", &["x", "to"], &["y"]),
        ],
    ]
    .concat();
    // Attention heads: view(b, t, 2, c // 2).
    let heads = [
        dimension("zero", "b", "b_list").to_vec(),
        dimension("one", "t", "t_list").to_vec(),
        vec![
            node("Gather", &["shape", "two"], &["c"]).int("axis", 0),
            node("Div", &["c", "two"], &["half"]),
            node("Cast", &["half"], &["half_int"]).int("to", INT64.into()),
            node("Unsqueeze", &["half_int", "zero_list"], &["half_list"]),
            node(
                "Concat",
                &["b_list", "t_list", "two_list", "half_list"],
                &["to"],
            )
            .int("axis", 0),
            node("Reshape", &["x", "to"], &["y"]),
        ],
    ]
    .concat();
    // expand(b, -1): every -1 becomes a one before Expand sees it.
    let expand = [
        dimension("one", "b", "b_list").to_vec(),
        vec![
            node("Concat", &["b_list", "rest"], &["wanted"]).int("axis", 0),
            node("Shape", &["wanted"], &["length"]),
            node("ConstantOfShape", &["length"], &["zeros"]),
            node("Cast", &["zeros"], &["zeros_int"]).int("to", INT64.into()),
            node("Add", &["zeros_int", "one"], &["ones"]),
            node("Mul", &["ones", "rest"], &["minus_ones"]),
            node("Equal", &["wanted", "minus_ones"], &["open"]),
            node("Where", &["open", "ones", "wanted"], &["to"]),
            node("Expand", &["x", "to"], &["y"]),
        ],
    ]
    .concat();
    // interpolate(scale_factor=1.5) with sizes that the model computes.
    let resize = vec![
        node("Slice", &["shape", "zero_list", "two_list"], &["front"]),
        node("Slice", &["shape", "two_list", "four"], &["spatial"]),
        node("Cast", &["spatial"], &["spatial_float"]).int("to", FLOAT.into()),
        node("Mul", &["spatial_float", "scale"], &["scaled"]),
        node("Floor", &["scaled"], &["floored"]),
        node("Cast", &["floored"], &["target"]).int("to", INT64.into()),
        node("Concat", &["front", "target"], &["sizes"]).int("axis", 0),
        node("Resize", &["x", "", "", "sizes"], &["y"]).text("mode", "nearest"),
    ];
    // Upsample of an old export: every dimension is a single number, Floor(size * scale).
    let upsample = [vec![
        node("Gather", &["shape", "two"], &["h"]).int("axis", 0),
        node("Cast", &["h"], &["h_float"]).int("to", FLOAT.into()),
        node("Mul", &["h_float", "scale"], &["h_scaled"]),
        node("Floor", &["h_scaled"], &["h_floor"]),
        node("Neg", &["h_floor"], &["h_negative"]),
        node("Abs", &["h_negative"], &["h_positive"]),
        node("Cast", &["h_positive"], &["h_int"]).int("to", INT64.into()),
        node("Unsqueeze", &["h_int", "zero_list"], &["h_list"]),
        node("Slice", &["shape", "zero_list", "two_list"], &["front"]),
        node("Concat", &["front", "h_list", "h_list"], &["sizes"]).int("axis", 0),
        node("Resize", &["x", "", "", "sizes"], &["y"]).text("mode", "nearest"),
    ]]
    .concat();
    // Positions 0..t as indices into a table on the device.
    let positions = [
        dimension("one", "t", "t_list").to_vec(),
        vec![
            node("Range", &["zero", "t", "one"], &["positions"]),
            node("Gather", &["table", "positions"], &["y"]).int("axis", 0),
        ],
    ]
    .concat();
    // x.numel() // 2 as the size of a slice.
    let count = vec![
        node("Size", &["x"], &["count"]),
        node("Div", &["count", "two"], &["half"]),
        node("Unsqueeze", &["half", "zero_list"], &["end"]),
        node("Reshape", &["x", "rest"], &["flat"]),
        node("Slice", &["flat", "zero_list", "end"], &["y"]),
    ];
    let y = |rank| [("y", FLOAT, rank)];
    let mut interpolate = model("interpolate", ramp("x", &[1, 2, 4, 6]), resize, &y(4));
    interpolate
        .constants
        .extend([ints("four", &[4]), floats("scale", &[], &[1.5])]);
    let mut old_upsample = model("upsample", ramp("x", &[1, 2, 3, 3]), upsample, &y(4));
    old_upsample.constants.push(floats("scale", &[], &[2.5]));
    let mut table = model("positions", ramp("x", &[2, 5]), positions, &y(2));
    table.constants.push(ramp("table", &[8, 3]));
    vec![
        (
            model("view", ramp("x", &[2, 3, 4]), view, &y(2)),
            vec![2, 12],
        ),
        (
            model("heads", ramp("x", &[2, 3, 4]), heads, &y(4)),
            vec![2, 3, 2, 2],
        ),
        (
            model("expand", ramp("x", &[1, 3]), expand, &y(2)),
            vec![3, 3],
        ),
        (interpolate, vec![1, 2, 6, 9]),
        (old_upsample, vec![1, 2, 7, 7]),
        (table, vec![5, 3]),
        (
            model("numel", ramp("x", &[2, 3, 4]), count, &y(1)),
            vec![12],
        ),
    ]
}

fn read(mut outputs: Env, name: &str) -> (Vec<usize>, Vec<f64>) {
    let value = outputs.remove(name).unwrap();
    let data = drive(value.into_data_async()).0.unwrap();
    (data.shape().to_vec(), data.iter::<f64>().collect())
}

#[test]
fn sizes_are_not_read_back_from_the_device() {
    let device = tynx::default_device();
    for (model, dims) in models() {
        for simplify in [false, true] {
            let name = model.name;
            let run_on = |device: &Device| {
                let session = Session::from_bytes_with(&model.bytes(), simplify)
                    .and_then(|session| session.prepare(device))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                let mut outputs = None;
                // A fast device may answer within one poll, but not in every one of these runs.
                for _ in 0..5 {
                    let (result, pending) = drive(session.run_async(model.env(device)));
                    outputs = Some(result.unwrap_or_else(|error| panic!("{name}: {error}")));
                    assert_eq!(pending, 0, "{name} waited for the device");
                }
                read(outputs.unwrap(), "y")
            };

            let actual = run_on(&device);

            assert_eq!(actual.0, dims, "{name}");
            assert_eq!(actual, run_on(&Device::flex()), "{name}");
        }
    }
}

#[test]
fn sizes_that_a_model_returns_are_on_its_device() {
    let device = tynx::default_device();
    let nodes = [
        dimension("one", "n", "n_list").to_vec(),
        vec![
            node("Add", &["n_list", "one_list"], &["larger"]),
            node("Greater", &["larger", "two_list"], &["is_larger"]),
        ],
    ]
    .concat();
    let model = model(
        "outputs",
        ramp("x", &[2, 3]),
        nodes,
        &[("larger", INT64, 1), ("is_larger", BOOL, 1)],
    );
    let session = model.prepare(&device);

    for outputs in [
        session.run(model.env(&device)).unwrap(),
        session.session().run(&device, model.env(&device)).unwrap(),
    ] {
        for value in outputs.values() {
            let on_device = match value {
                Value::Tensor(tensor) => tensor.device() == device,
                Value::Int(tensor) => tensor.device() == device,
                Value::Bool(tensor) => tensor.device() == device,
                Value::Scalar(_) | Value::Shape(_) => true,
            };
            assert!(on_device, "{value:?}");
        }
        assert_eq!(read(outputs.clone(), "larger"), (vec![1], vec![4.0]));
        assert_eq!(read(outputs, "is_larger"), (vec![1], vec![1.0]));
    }
}

/// A list from the host and one from the device meet in every way: as operands and in a loop.
#[test]
fn sizes_mix_with_values_of_the_device() {
    let device = tynx::default_device();
    let loop_body = body(
        &[("i", INT64, 0), ("go", BOOL, 0), ("state", INT64, 1)],
        vec![
            node("Identity", &["go"], &["go_on"]),
            node("Add", &["state", "n_list"], &["next"]),
            node("Mul", &["next", "from_device"], &["seen"]),
        ],
        &[("go_on", BOOL, 0), ("next", INT64, 1), ("seen", INT64, 1)],
    );
    let nodes = [
        dimension("one", "n", "n_list").to_vec(),
        vec![
            node("Cast", &["x"], &["x_int"]).int("to", INT64.into()),
            node("ReduceMax", &["x_int", "zero_list"], &["from_device_2"]),
            node("Reshape", &["from_device_2", "rest"], &["from_device_all"]),
            node(
                "Slice",
                &["from_device_all", "zero_list", "one_list"],
                &["from_device"],
            ),
            node("Add", &["n_list", "from_device"], &["sum"]),
            node("Concat", &["n_list", "from_device"], &["both"]).int("axis", 0),
            node("Loop", &["two", "", "n_list"], &["last", "all"]).graph("body", loop_body),
        ],
    ]
    .concat();
    let model = model(
        "mixed",
        floats("x", &[2, 3], &[7.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        nodes,
        &[
            ("sum", INT64, 1),
            ("both", INT64, 1),
            ("last", INT64, 1),
            ("all", INT64, 2),
        ],
    );

    let outputs = model.prepare(&device).run(model.env(&device)).unwrap();

    assert_eq!(read(outputs.clone(), "sum"), (vec![1], vec![10.0]));
    assert_eq!(read(outputs.clone(), "both"), (vec![2], vec![3.0, 7.0]));
    assert_eq!(read(outputs.clone(), "last"), (vec![1], vec![9.0]));
    assert_eq!(read(outputs, "all"), (vec![2, 1], vec![42.0, 63.0]));
}

//! Images as 8-bit integers on devices that do not have them, such as WebGPU.
//!
//! The device decides whether there is anything to do, so build this with `wgpu` and not `vulkan`.
mod common;

use burn::tensor::{DType, Device, TensorData};
use common::*;
use tynx::{Env, Result, Session, Value, onnx_ir::NodeProto};

const UINT8: i32 = 2;

fn image() -> TensorData {
    let values = (0..2 * 3 * 3).map(|index| (index * 53 % 256) as u8);
    TensorData::new(values.collect::<Vec<_>>(), [1, 2, 3, 3])
}

/// Run a model with an image of batch, height, width and colors as `x`.
fn run(nodes: &[NodeProto], output: i32, rank: usize, device: &Device) -> Result<TensorData> {
    let mut model = Model {
        name: "image",
        inputs: vec![ramp("x", &[1, 2, 3, 3])],
        constants: vec![
            floats("scale", &[], &[0.5]),
            floats("scales", &[3], &[0.5, 2.0, 0.1]),
            floats("kernel", &[2, 3, 1, 1], &[1.0, 2.0, 3.0, -1.0, 0.5, 0.0]),
            floats("most", &[], &[255.0]),
            ints("flat", &[1, -1]),
        ],
        nodes: nodes.to_vec(),
        outputs: vec![("y", output, rank)],
    }
    .proto();
    let graph = model.graph.as_mut().unwrap();
    graph.input[0]
        .type_
        .as_mut()
        .unwrap()
        .mut_tensor_type()
        .elem_type = UINT8;
    let bytes = |name: &str, dims: &[i64], values: &[i32]| {
        let mut zero = tynx::onnx_ir::TensorProto::new();
        zero.name = name.to_string();
        zero.dims = dims.to_vec();
        zero.data_type = UINT8;
        zero.int32_data = values.to_vec();
        zero
    };
    graph.initializer.push(bytes("zero", &[], &[128]));
    graph.initializer.push(bytes("zeros", &[3], &[1, 128, 255]));
    let session = Session::from_bytes(&protobuf::Message::write_to_bytes(&model).unwrap())?;
    let env = || -> Result<Env> {
        let x = Value::from_input_data(image(), 4, device)?;
        Ok(Env::from([("x".to_string(), x)]))
    };
    let prepared = session.prepare(device)?;
    let read = |mut outputs: Env| drive(outputs.remove("y").unwrap().into_data_async()).0;
    let waiting = read(prepared.run(env()?)?)?;
    let polled = read(drive(prepared.run_async(env()?)).0?)?;
    let unprepared = read(session.run(device, env()?)?)?;
    assert_eq!(waiting, polled);
    assert_eq!(waiting, unprepared);
    Ok(waiting)
}

#[test]
fn a_model_takes_an_image_of_bytes() {
    let to_float = |from: &str, to: &str| node("Cast", &[from], &[to]).int("to", FLOAT.into());
    let to_planes =
        |from: &str, to: &str| node("Transpose", &[from], &[to]).ints("perm", &[0, 3, 1, 2]);
    let models = [
        (
            "Cast",
            vec![
                to_float("x", "float"),
                node("Div", &["float", "most"], &["y"]),
            ],
            FLOAT,
            4,
        ),
        (
            "Transpose, Cast and a convolution",
            vec![
                to_planes("x", "planes"),
                to_float("planes", "float"),
                node("Conv", &["float", "kernel"], &["y"]),
            ],
            FLOAT,
            4,
        ),
        (
            "DequantizeLinear",
            vec![
                node("DequantizeLinear", &["x", "scale", "zero"], &["float"]),
                node("Relu", &["float"], &["y"]),
            ],
            FLOAT,
            4,
        ),
        (
            "DequantizeLinear for every color",
            vec![
                node("DequantizeLinear", &["x", "scales", "zeros"], &["float"]).int("axis", 3),
                node("Abs", &["float"], &["y"]),
            ],
            FLOAT,
            4,
        ),
        (
            "Reshape and the size of the image",
            vec![
                node("Reshape", &["x", "flat"], &["list"]),
                to_float("list", "float"),
                node("Shape", &["x"], &["dims"]),
                to_float("dims", "sizes"),
                node("ReduceSum", &["sizes"], &["sum"]).int("keepdims", 0),
                node("Mul", &["float", "sum"], &["y"]),
            ],
            FLOAT,
            2,
        ),
        ("the image itself", vec![to_planes("x", "y")], UINT8, 4),
    ];
    for (name, nodes, output, rank) in models {
        let expected = run(&nodes, output, rank, &Device::flex())
            .unwrap_or_else(|error| panic!("{name}: {error}"));

        let actual = run(&nodes, output, rank, &tynx::default_device())
            .unwrap_or_else(|error| panic!("{name}: {error}"));

        assert_eq!(actual.shape(), expected.shape(), "{name}");
        for (actual, expected) in actual.iter::<f32>().zip(expected.iter::<f32>()) {
            assert!(
                (actual - expected).abs() < 1e-4,
                "{name}: {actual}, expected {expected}"
            );
        }
    }
}

#[test]
fn other_operators_name_the_type_that_the_device_does_not_have() {
    let device = tynx::default_device();
    let nodes = [node("Add", &["x", "x"], &["y"])];

    let result = run(&nodes, UINT8, 4, &device);

    if tynx::supports_dtype(&device, DType::U8) {
        result.unwrap();
        return;
    }
    let error = result.unwrap_err().to_string();
    assert!(error.contains("Add") && error.contains("U8"), "{error}");
}

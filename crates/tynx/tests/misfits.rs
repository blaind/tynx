//! Inputs that do not fit a model are an error that names the node, never a panic.
//!
//! A panic ends the whole program in a browser, so every operator that images, audio and speech
//! need appears here with a wrong channel count, a wrong rank, an index out of range or sizes that
//! do not broadcast.

mod common;

use std::panic::{AssertUnwindSafe, catch_unwind};

use burn::tensor::Device;
use common::*;
use tynx::{PreparedSession, Session, TynxError, Value, onnx_ir::NodeProto};

/// An operator, the inputs it fits, and inputs of the same names that it does not fit.
struct Misfit {
    name: &'static str,
    fits: Vec<Tensor>,
    misfits: Vec<Vec<Tensor>>,
    constants: Vec<Tensor>,
    operator: NodeProto,
    output: (i32, usize),
}

fn misfit(name: &'static str, operator: NodeProto, fits: Vec<Tensor>) -> Misfit {
    let rank = fits[0].data.rank();
    Misfit {
        name,
        fits,
        misfits: Vec::new(),
        constants: Vec::new(),
        operator,
        output: (FLOAT, rank),
    }
}

impl Misfit {
    fn constants(mut self, constants: Vec<Tensor>) -> Self {
        self.constants = constants;
        self
    }

    fn output(mut self, element: i32, rank: usize) -> Self {
        self.output = (element, rank);
        self
    }

    /// Dimensions of `x` that do not fit.
    fn x(mut self, dims: &[&[usize]]) -> Self {
        for dims in dims {
            let mut inputs = self.fits.clone();
            inputs[0] = ramp("x", dims);
            self.misfits.push(inputs);
        }
        self
    }

    /// Another second input that does not fit.
    fn second(mut self, input: Tensor) -> Self {
        let mut inputs = self.fits.clone();
        inputs[1] = input;
        self.misfits.push(inputs);
        self
    }

    fn model(&self) -> Model {
        Model {
            name: self.name,
            inputs: self.fits.clone(),
            constants: self.constants.clone(),
            nodes: vec![self.operator.clone()],
            outputs: vec![("y", self.output.0, self.output.1)],
        }
    }
}

fn operators() -> Vec<Misfit> {
    let x = |dims: &[usize]| vec![ramp("x", dims)];
    let op = |kind: &str, inputs: &[&str]| node(kind, inputs, &["y"]);
    vec![
        misfit("Conv 1d", op("Conv", &["x", "w", "b"]), x(&[1, 2, 8]))
            .constants(vec![ramp("w", &[4, 2, 3]), ramp("b", &[4])])
            .x(&[&[1, 3, 8], &[2, 8], &[1, 2, 2], &[1, 2, 1, 8]]),
        misfit("Conv 2d", op("Conv", &["x", "w"]), x(&[1, 3, 8, 8]))
            .constants(vec![ramp("w", &[4, 3, 3, 3])])
            .x(&[&[1, 1, 8, 8], &[3, 8, 8], &[1, 3, 2, 8], &[1, 3, 0, 8]]),
        misfit(
            "Conv 2d with groups",
            op("Conv", &["x", "w"]).int("group", 2),
            x(&[1, 4, 8, 8]),
        )
        .constants(vec![ramp("w", &[4, 2, 3, 3])])
        .x(&[&[1, 6, 8, 8], &[1, 3, 8, 8]]),
        misfit("Conv 3d", op("Conv", &["x", "w"]), x(&[1, 2, 4, 4, 4]))
            .constants(vec![ramp("w", &[2, 2, 3, 3, 3])])
            .x(&[&[1, 1, 4, 4, 4], &[2, 4, 4, 4], &[1, 2, 4, 2, 4]]),
        misfit(
            "ConvTranspose 1d",
            op("ConvTranspose", &["x", "w"]),
            x(&[1, 2, 8]),
        )
        .constants(vec![ramp("w", &[2, 4, 3])])
        .x(&[&[1, 3, 8], &[2, 8], &[1, 2, 0]]),
        misfit(
            "ConvTranspose 2d",
            op("ConvTranspose", &["x", "w"]),
            x(&[1, 2, 4, 4]),
        )
        .constants(vec![ramp("w", &[2, 4, 3, 3])])
        .x(&[&[1, 4, 4, 4], &[2, 4, 4]]),
        misfit(
            "MaxPool",
            op("MaxPool", &["x"]).ints("kernel_shape", &[3, 3]),
            x(&[1, 2, 6, 6]),
        )
        .x(&[&[2, 6, 6], &[1, 2, 2, 6]]),
        misfit(
            "AveragePool",
            op("AveragePool", &["x"]).ints("kernel_shape", &[3, 3]),
            x(&[1, 2, 6, 6]),
        )
        .x(&[&[2, 6, 6], &[1, 2, 6, 1]]),
        misfit(
            "AveragePool 1d",
            op("AveragePool", &["x"]).ints("kernel_shape", &[4]),
            x(&[1, 2, 8]),
        )
        .x(&[&[2, 8], &[1, 2, 3]]),
        misfit(
            "BatchNormalization",
            op("BatchNormalization", &["x", "s", "s", "s", "s"]),
            x(&[2, 3, 4]),
        )
        .constants(vec![floats("s", &[3], &[1.0, 1.0, 1.0])])
        .x(&[&[2, 4, 4], &[3]]),
        misfit(
            "InstanceNormalization",
            op("InstanceNormalization", &["x", "s", "s"]),
            x(&[2, 3, 4]),
        )
        .constants(vec![floats("s", &[3], &[1.0, 1.0, 1.0])])
        .x(&[&[2, 4, 4], &[2, 3]]),
        misfit(
            "GroupNormalization",
            op("GroupNormalization", &["x", "s", "s"]).int("num_groups", 2),
            x(&[1, 4, 4]),
        )
        .constants(vec![floats("s", &[4], &[1.0, 1.0, 1.0, 1.0])])
        .x(&[&[1, 3, 4], &[1, 6, 4]]),
        misfit(
            "LayerNormalization",
            op("LayerNormalization", &["x", "s"]),
            x(&[2, 4]),
        )
        .constants(vec![floats("s", &[4], &[1.0, 1.0, 1.0, 1.0])])
        .x(&[&[2, 5]]),
        misfit("MatMul", op("MatMul", &["x", "w"]), x(&[2, 3]))
            .constants(vec![ramp("w", &[3, 4])])
            .x(&[&[2, 4], &[5, 2, 2]]),
        misfit(
            "Gemm",
            op("Gemm", &["x", "w", "b"]).int("transB", 1),
            x(&[2, 3]),
        )
        .constants(vec![ramp("w", &[4, 3]), ramp("b", &[4])])
        .x(&[&[2, 4], &[3]]),
        misfit(
            "Add",
            op("Add", &["x", "z"]),
            vec![ramp("x", &[2, 3]), ramp("z", &[2, 3])],
        )
        .x(&[&[2, 4], &[5, 2, 2]])
        .second(ramp("z", &[4])),
        misfit(
            "Where",
            op("Where", &["c", "x", "z"]),
            vec![ramp("x", &[2, 3]), ramp("z", &[2, 3])],
        )
        .constants(vec![Tensor {
            name: "c",
            data: burn::tensor::TensorData::new(vec![true, false, true], [3]),
        }])
        .x(&[&[2, 4]]),
        misfit(
            "Concat",
            op("Concat", &["x", "z"]).int("axis", 1),
            vec![ramp("x", &[2, 3]), ramp("z", &[2, 3])],
        )
        .x(&[&[3, 3], &[2, 3, 1]]),
        misfit("Reshape", op("Reshape", &["x", "to"]), x(&[2, 3]))
            .constants(vec![ints("to", &[3, 2])])
            .x(&[&[2, 4]]),
        misfit(
            "Reshape to a computed shape",
            op("Reshape", &["x", "to"]),
            vec![ramp("x", &[2, 3]), ints("to", &[3, 2])],
        )
        .second(ints("to", &[4, 2]))
        .second(ints("to", &[-1, 4]))
        .second(ints("to", &[-5, 1])),
        misfit(
            "Transpose",
            op("Transpose", &["x"]).ints("perm", &[1, 0]),
            x(&[2, 3]),
        )
        .x(&[&[2, 3, 4], &[6]]),
        misfit(
            "Expand",
            op("Expand", &["x", "to"]),
            vec![ramp("x", &[1, 3]), ints("to", &[2, 3])],
        )
        .x(&[&[2, 2]])
        .second(ints("to", &[2, 4]))
        .second(ints("to", &[2, -3])),
        misfit(
            "Squeeze",
            op("Squeeze", &["x", "axes"]),
            vec![ramp("x", &[1, 3]), ints("axes", &[0])],
        )
        .output(FLOAT, 1)
        .x(&[&[2, 3]])
        .second(ints("axes", &[5])),
        misfit(
            "Split",
            op("Split", &["x", "sizes"]),
            vec![ramp("x", &[3, 2]), ints("sizes", &[3])],
        )
        .x(&[&[4, 2]])
        .second(ints("sizes", &[7])),
        misfit(
            "Pad",
            op("Pad", &["x", "pads"]),
            vec![ramp("x", &[2, 3]), ints("pads", &[0, 1, 0, 1])],
        )
        .second(ints("pads", &[1, 1]))
        .second(ints("pads", &[0, -9, 0, 0])),
        misfit(
            "Resize",
            op("Resize", &["x", "", "", "sizes"]).text("mode", "nearest"),
            vec![ramp("x", &[1, 1, 4, 4]), ints("sizes", &[1, 1, 8, 8])],
        )
        .x(&[&[1, 4, 4], &[1, 1, 0, 4]])
        .second(ints("sizes", &[1, 1, 0, 8]))
        .second(ints("sizes", &[2, 1, 8, 8])),
        misfit(
            "TopK",
            node("TopK", &["x", "k"], &["y", "indices"]),
            vec![ramp("x", &[2, 5]), ints("k", &[3])],
        )
        .second(ints("k", &[6]))
        .second(ints("k", &[-1])),
        misfit(
            "Gather",
            op("Gather", &["x", "i"]),
            vec![ramp("x", &[4, 2]), ints("i", &[0, -4, 3])],
        )
        .second(ints("i", &[4]))
        .second(ints("i", &[0, -5])),
        misfit(
            "GatherElements",
            op("GatherElements", &["x", "i"]),
            vec![ramp("x", &[3, 2]), int_matrix("i", &[1, 2], &[2, 0])],
        )
        .x(&[&[2, 2]])
        .second(int_matrix("i", &[1, 2], &[3, 0]))
        .second(int_matrix("i", &[1, 3], &[0, 0, 0])),
        misfit(
            "GatherND",
            op("GatherND", &["x", "i"]),
            vec![ramp("x", &[3, 2]), int_matrix("i", &[2, 1], &[2, 0])],
        )
        .second(int_matrix("i", &[2, 1], &[3, 0]))
        .second(int_matrix("i", &[1, 3], &[0, 0, 0])),
        misfit(
            "ScatterElements",
            op("ScatterElements", &["x", "i", "u"]),
            vec![ramp("x", &[3, 2]), int_matrix("i", &[1, 2], &[2, 0])],
        )
        .constants(vec![ramp("u", &[1, 2])])
        .second(int_matrix("i", &[1, 2], &[3, 0]))
        .second(int_matrix("i", &[1, 3], &[0, 0, 0])),
        misfit(
            "ScatterND",
            op("ScatterND", &["x", "i", "u"]),
            vec![ramp("x", &[3, 2]), int_matrix("i", &[1, 1], &[2])],
        )
        .constants(vec![ramp("u", &[1, 2])])
        .second(int_matrix("i", &[1, 1], &[-4]))
        .second(int_matrix("i", &[2, 1], &[0, 1])),
        misfit(
            "LSTM",
            op("LSTM", &["x", "w", "r"]).int("hidden_size", 3),
            x(&[4, 1, 2]),
        )
        .constants(vec![ramp("w", &[1, 12, 2]), ramp("r", &[1, 12, 3])])
        .output(FLOAT, 4)
        .x(&[&[4, 1, 3], &[4, 2]]),
        misfit(
            "GRU",
            op("GRU", &["x", "w", "r"]).int("hidden_size", 3),
            x(&[4, 1, 2]),
        )
        .constants(vec![ramp("w", &[1, 9, 2]), ramp("r", &[1, 9, 3])])
        .output(FLOAT, 4)
        .x(&[&[4, 1, 3], &[4, 2]]),
        misfit(
            "GridSample",
            op("GridSample", &["x", "grid"]),
            vec![ramp("x", &[1, 1, 4, 4]), ramp("grid", &[1, 2, 2, 2])],
        )
        .x(&[&[2, 1, 4, 4], &[1, 4, 4]])
        .second(ramp("grid", &[1, 2, 2, 3])),
        misfit(
            "DepthToSpace",
            op("DepthToSpace", &["x"]).int("blocksize", 2),
            x(&[1, 4, 2, 2]),
        )
        .x(&[&[1, 6, 2, 2], &[4, 2, 2]]),
        misfit(
            "Softmax",
            op("Softmax", &["x"]).int("axis", 2),
            x(&[1, 2, 3]),
        )
        .x(&[&[2, 3]]),
        misfit("ArgMax", op("ArgMax", &["x"]).int("axis", 2), x(&[1, 2, 3]))
            .output(INT64, 3)
            .x(&[&[2, 3]]),
        misfit(
            "ReduceMean",
            op("ReduceMean", &["x", "axes"]),
            vec![ramp("x", &[1, 2, 3]), ints("axes", &[2])],
        )
        .x(&[&[2, 3]])
        .second(ints("axes", &[3])),
    ]
}

/// What is wrong with the answer to inputs that do not fit, if anything.
fn complaint(
    session: &PreparedSession,
    model: &Model,
    asynchronous: bool,
    device: &Device,
) -> Option<String> {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if asynchronous {
            drive(session.run_async(model.env(device))).0
        } else {
            session.run(model.env(device))
        }
    }));
    match result {
        Err(_) => Some("panicked".to_string()),
        Ok(Ok(outputs)) => {
            let dims = outputs.values().map(|value| match value {
                Value::Tensor(tensor) => tensor.dims(),
                Value::Int(tensor) => tensor.dims(),
                _ => Vec::new(),
            });
            Some(format!("gave {:?}", dims.collect::<Vec<_>>()))
        }
        Ok(Err(error)) => {
            let name = &model.nodes[0].name;
            let named = matches!(error, TynxError::Node { .. })
                && error.to_string().contains(name.as_str());
            (!named).then(|| format!("does not name the node: {error}"))
        }
    }
}

#[test]
fn inputs_that_do_not_fit_are_an_error_that_names_the_node() {
    // On a graphics card an index out of range does not panic and is not read back.
    let device = Device::flex();
    let mut complaints = Vec::new();
    for operator in operators() {
        let mut model = operator.model();
        let session = model.prepare(&device);
        for inputs in &operator.misfits {
            model.inputs = inputs.clone();
            for asynchronous in [false, true] {
                if let Some(complaint) = complaint(&session, &model, asynchronous, &device) {
                    let dims = inputs.iter().map(|input| {
                        let data = &input.data;
                        match data.dtype().is_float() {
                            true => format!("{} {:?}", input.name, data.shape().to_vec()),
                            false => {
                                format!(
                                    "{} = {:?}",
                                    input.name,
                                    data.iter::<i64>().collect::<Vec<_>>()
                                )
                            }
                        }
                    });
                    let dims = dims.collect::<Vec<_>>().join(", ");
                    complaints.push(format!("{} with {dims} {complaint}", operator.name));
                }
            }
        }
        // The session still works with inputs that fit.
        model.inputs = operator.fits.clone();
        if let Err(error) = session.run(model.env(&device)) {
            complaints.push(format!("{} with inputs that fit: {error}", operator.name));
        }
    }
    assert!(complaints.is_empty(), "\n{}", complaints.join("\n"));
}

#[test]
fn an_error_inside_a_body_names_both_nodes() {
    let device = Device::flex();
    let branch = |op: &str| {
        body(
            &[],
            vec![node(op, &["x", "wide"], &["inner"])],
            &[("inner", FLOAT, 2)],
        )
    };
    let model = Model {
        name: "If",
        inputs: vec![ramp("x", &[2, 3])],
        constants: vec![
            ramp("wide", &[1, 4]),
            Tensor {
                name: "yes",
                data: burn::tensor::TensorData::new(vec![true], [1]),
            },
        ],
        nodes: vec![
            node("If", &["yes"], &["y"])
                .graph("then_branch", branch("Add"))
                .graph("else_branch", branch("Sub")),
        ],
        outputs: vec![("y", FLOAT, 2)],
    };

    let error = Session::from_bytes_with(&model.bytes(), false)
        .and_then(|session| session.prepare(&device))
        .and_then(|session| session.run(model.env(&device)))
        .unwrap_err();

    assert!(matches!(error.cause(), TynxError::Shape(_)), "{error}");
    let text = error.to_string();
    assert!(text.starts_with("If node 'If_y': Add node '"), "{text}");
    assert!(text.contains("cannot broadcast"), "{text}");
}

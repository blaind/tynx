//! A run with a workspace limit refuses a result that is too large before it computes it.
//!
//! An allocation that fails ends the whole program. A product or a broadcast of two small inputs
//! can ask for any amount at once, so a limit that only looks at finished results is too late.

mod common;

use burn::tensor::{Device, TensorData};
use common::*;
use protobuf::MessageField;
use tynx::{
    Env, PreparedSession, Result, RunOptions, TynxError, Value,
    onnx_ir::{AttributeType, GraphProto, NodeProto},
};

/// A node, its inputs, and what its results need.
struct Case {
    name: &'static str,
    operator: NodeProto,
    inputs: Vec<Tensor>,
    constants: Vec<Tensor>,
    outputs: Vec<Output>,
    /// Bytes of all results together.
    needed: usize,
    /// Bytes of a larger value on the way to them.
    on_the_way: usize,
}

fn case(name: &'static str, operator: NodeProto, inputs: Vec<Tensor>, needed: usize) -> Case {
    Case {
        name,
        operator,
        inputs,
        constants: Vec::new(),
        outputs: vec![("y", FLOAT, 2)],
        needed,
        on_the_way: 0,
    }
}

impl Case {
    fn constants(mut self, constants: Vec<Tensor>) -> Self {
        self.constants = constants;
        self
    }

    fn output(mut self, element: i32, rank: usize) -> Self {
        self.outputs = vec![("y", element, rank)];
        self
    }

    fn outputs(mut self, outputs: &[Output]) -> Self {
        self.outputs = outputs.to_vec();
        self
    }

    fn on_the_way(mut self, bytes: usize) -> Self {
        self.on_the_way = bytes;
        self
    }

    fn model(&self) -> Model {
        Model {
            name: self.name,
            inputs: self.inputs.clone(),
            constants: self.constants.clone(),
            nodes: vec![self.operator.clone()],
            outputs: self.outputs.clone(),
        }
    }
}

fn op(kind: &str, inputs: &[&str]) -> NodeProto {
    node(kind, inputs, &["y"])
}

fn filled<T: burn::tensor::Element>(name: &'static str, dims: &[usize], value: T) -> Tensor {
    Tensor {
        name,
        data: TensorData::new(vec![value; dims.iter().product()], dims),
    }
}

fn constant_of_shape(value: f32) -> NodeProto {
    op("ConstantOfShape", &["to"]).attribute("value", AttributeType::TENSOR, |attribute| {
        attribute.t = MessageField::some(initializer(&floats("value", &[1], &[value])));
    })
}

/// Operators whose results can be larger than their inputs.
///
/// Inputs have about `long` elements, and results `long * long` or `side * side` of them.
fn growing(long: usize, side: usize) -> Vec<Case> {
    let square = long * long;
    let area = side * side;
    let size = side as i64;
    let column = || floats("x", &[long, 1], &vec![1.0; long]);
    let row = || floats("z", &[1, long], &vec![1.0; long]);
    let line = |name| floats(name, &[long], &vec![1.0; long]);
    let point = || ramp("x", &[1, 1]);
    let image = || ramp("x", &[1, 1, 2, 2]);
    let (int_column, int_row) = (
        || filled("x", &[long, 1], 3_i64),
        || filled("z", &[1, long], 2_i64),
    );
    let (byte_column, byte_row) = (
        || filled("x", &[long, 1], 3_u8),
        || filled("z", &[1, long], 2_u8),
    );
    let flags = |name, dims: &[usize]| filled(name, dims, true);
    let zeros = |dims: &[usize]| filled("i", dims, 0_i64);
    let one = || ramp("w", &[1, 1, 1, 1]);

    vec![
        // Products
        case(
            "MatMul",
            op("MatMul", &["x", "z"]),
            vec![column(), row()],
            square * 4,
        ),
        case(
            "MatMul of batches",
            op("MatMul", &["x", "z"]),
            vec![floats("x", &[long, 1, 1], &vec![1.0; long]), row()],
            square * 4,
        )
        .output(FLOAT, 3),
        case(
            "Gemm",
            op("Gemm", &["x", "z"]),
            vec![column(), row()],
            square * 4,
        ),
        case(
            "Gemm with constants",
            op("Gemm", &["x", "z", "b"]),
            vec![column()],
            square * 4,
        )
        .constants(vec![row(), floats("b", &[long], &vec![1.0; long])]),
        case(
            "MatMulInteger",
            op("MatMulInteger", &["x", "z"]),
            vec![byte_column(), byte_row()],
            square * 4,
        )
        .output(INT32, 2),
        case(
            "QLinearMatMul",
            op("QLinearMatMul", &["x", "s", "o", "z", "s", "o", "s", "o"]),
            vec![byte_column(), byte_row()],
            square,
        )
        .constants(vec![floats("s", &[], &[1.0]), filled("o", &[], 0_u8)])
        .output(UINT8, 2)
        .on_the_way(square * 4),
        case(
            "Einsum",
            op("Einsum", &["x", "z"]).text("equation", "i,j->ij"),
            vec![line("x"), line("z")],
            square * 4,
        ),
        // Broadcasts
        case(
            "Add",
            op("Add", &["x", "z"]),
            vec![column(), row()],
            square * 4,
        ),
        case(
            "Sub of integers",
            op("Sub", &["x", "z"]),
            vec![int_column(), int_row()],
            square * 8,
        )
        .output(INT64, 2),
        case(
            "Pow",
            op("Pow", &["x", "z"]),
            vec![column(), row()],
            square * 4,
        ),
        case(
            "Mod",
            op("Mod", &["x", "z"]),
            vec![int_column(), int_row()],
            square * 8,
        )
        .output(INT64, 2),
        case(
            "BitwiseAnd",
            op("BitwiseAnd", &["x", "z"]),
            vec![int_column(), int_row()],
            square * 8,
        )
        .output(INT64, 2),
        case(
            "Greater",
            op("Greater", &["x", "z"]),
            vec![column(), row()],
            square,
        )
        .output(BOOL, 2),
        case(
            "And",
            op("And", &["x", "z"]),
            vec![flags("x", &[long, 1]), flags("z", &[1, long])],
            square,
        )
        .output(BOOL, 2),
        case(
            "Max",
            op("Max", &["x", "z"]),
            vec![column(), row()],
            square * 4,
        ),
        case(
            "Mean",
            op("Mean", &["x", "z"]),
            vec![column(), row()],
            square * 4,
        ),
        case(
            "Where",
            op("Where", &["c", "x", "x"]),
            vec![column(), flags("c", &[1, long])],
            square * 4,
        ),
        // Sizes that are settings
        case(
            "Expand",
            op("Expand", &["x", "to"]),
            vec![point(), ints("to", &[size, size])],
            area * 4,
        ),
        case(
            "Tile",
            op("Tile", &["x", "by"]),
            vec![point(), ints("by", &[size, size])],
            area * 4,
        ),
        case(
            "ConstantOfShape",
            constant_of_shape(2.0),
            vec![ints("to", &[size, size])],
            area * 4,
        ),
        case(
            "Range",
            op("Range", &["from", "to", "by"]),
            vec![int_matrix("to", &[], &[size * size])],
            area * 8,
        )
        .constants(vec![
            int_matrix("from", &[], &[0]),
            int_matrix("by", &[], &[1]),
        ])
        .output(INT64, 1),
        case(
            "Pad",
            op("Pad", &["x", "pads", "value"]),
            vec![point(), ints("pads", &[size - 1, 0, 0, size - 1])],
            area * 4,
        )
        .constants(vec![floats("value", &[], &[2.0])]),
        case(
            "Pad with the edge",
            op("Pad", &["x", "pads"]).text("mode", "edge"),
            vec![point(), ints("pads", &[size - 1, 0, 0, size - 1])],
            area * 4,
        ),
        case(
            "OneHot",
            op("OneHot", &["i", "depth", "values"]),
            vec![zeros(&[side]), int_matrix("depth", &[], &[size])],
            area * 4,
        )
        .constants(vec![floats("values", &[2], &[0.0, 1.0])]),
        case(
            "Resize",
            op("Resize", &["x", "", "", "to"]).text("mode", "nearest"),
            vec![image(), ints("to", &[1, 1, size, size])],
            area * 4,
        )
        .output(FLOAT, 4),
        case(
            "Resize with interpolation",
            op("Resize", &["x", "", "", "to"]).text("mode", "linear"),
            vec![image(), ints("to", &[1, 1, size, size])],
            area * 4,
        )
        .output(FLOAT, 4),
        case(
            "MelWeightMatrix",
            op(
                "MelWeightMatrix",
                &["bins", "length", "rate", "low", "high"],
            ),
            vec![int_matrix("bins", &[], &[size])],
            (side + 1) * side * 4,
        )
        .constants(vec![
            int_matrix("length", &[], &[2 * size]),
            int_matrix("rate", &[], &[8192]),
            floats("low", &[], &[0.0]),
            floats("high", &[], &[4096.0]),
        ]),
        case(
            "HannWindow",
            op("HannWindow", &["size"]),
            vec![int_matrix("size", &[], &[size * size])],
            area * 4,
        )
        .output(FLOAT, 1),
        case(
            "RandomNormal",
            op("RandomNormal", &[]).ints("shape", &[size, size]),
            vec![],
            area * 4,
        ),
        case(
            "RandomUniform",
            op("RandomUniform", &[]).ints("shape", &[size, size]),
            vec![],
            area * 4,
        ),
        // Collecting
        case(
            "Concat",
            op("Concat", &vec!["x"; side.min(512)]).int("axis", 0),
            vec![floats("x", &[4 * long, 1], &vec![1.0; 4 * long])],
            side.min(512) * 4 * long * 4,
        ),
        case(
            "Gather",
            op("Gather", &["x", "i"]),
            vec![floats("x", &[1, long], &vec![1.0; long]), zeros(&[side])],
            side * long * 4,
        ),
        case(
            "GatherND",
            op("GatherND", &["x", "i"]),
            vec![floats("x", &[1, long], &vec![1.0; long]), zeros(&[side, 1])],
            side * long * 4,
        ),
        // Kernels
        case(
            "Conv",
            op("Conv", &["x", "w"]).ints("pads", &[size, 0, 0, size]),
            vec![image()],
            (side + 2) * (side + 2) * 4,
        )
        .constants(vec![one()])
        .output(FLOAT, 4),
        case(
            "Conv with many channels",
            op("Conv", &["x", "w"]),
            vec![floats("x", &[1, 1, long], &vec![1.0; long])],
            side * long * 4,
        )
        .constants(vec![floats("w", &[side, 1, 1], &vec![1.0; side])])
        .output(FLOAT, 3),
        case(
            "ConvTranspose",
            op("ConvTranspose", &["x", "w"]).ints("strides", &[long as i64, long as i64]),
            vec![image()],
            (long + 1) * (long + 1) * 4,
        )
        .constants(vec![one()])
        .output(FLOAT, 4),
        case(
            "DeformConv",
            op("DeformConv", &["x", "w", "offset"]),
            vec![
                floats("x", &[1, 1, 1, long], &vec![1.0; long]),
                floats("offset", &[1, 2, 1, long], &vec![0.0; 2 * long]),
            ],
            side * long * 4,
        )
        .constants(vec![floats("w", &[side, 1, 1, 1], &vec![1.0; side])])
        .output(FLOAT, 4),
        case(
            "MaxPool",
            op("MaxPool", &["x"])
                .ints("kernel_shape", &[1, 1])
                .ints("pads", &[size, 0, 0, size]),
            vec![image()],
            (side + 2) * (side + 2) * 4,
        )
        .output(FLOAT, 4),
        case(
            "AveragePool",
            op("AveragePool", &["x"])
                .ints("kernel_shape", &[1, 1])
                .ints("pads", &[size, 0, 0, size])
                .int("count_include_pad", 1),
            vec![image()],
            (side + 2) * (side + 2) * 4,
        )
        .output(FLOAT, 4),
        case(
            "Col2Im",
            op("Col2Im", &["x", "image", "block"])
                .ints("strides", &[long as i64 - 1, long as i64 - 1]),
            vec![ramp("x", &[1, 1, 4])],
            square * 4,
        )
        .constants(vec![
            ints("image", &[long as i64, long as i64]),
            ints("block", &[1, 1]),
        ])
        .output(FLOAT, 4),
        case(
            "GridSample",
            op("GridSample", &["x", "grid"]),
            vec![
                floats("x", &[1, side, 1, 1], &vec![1.0; side]),
                floats("grid", &[1, 1, long, 2], &vec![0.0; 2 * long]),
            ],
            side * long * 4,
        )
        .output(FLOAT, 4),
        // Sequences and signals
        case(
            "RNN",
            op("RNN", &["x", "w", "r"]).int("hidden_size", 512),
            vec![floats("x", &[4, long, 1], &vec![1.0; 4 * long])],
            4 * long * 512 * 4,
        )
        .constants(vec![ramp("w", &[1, 512, 1]), ramp("r", &[1, 512, 512])])
        .output(FLOAT, 4),
        case(
            "GRU",
            op("GRU", &["x", "w", "r"]).int("hidden_size", 512),
            vec![floats("x", &[4, long, 1], &vec![1.0; 4 * long])],
            4 * long * 512 * 4,
        )
        .constants(vec![ramp("w", &[1, 1536, 1]), ramp("r", &[1, 1536, 512])])
        .output(FLOAT, 4),
        case(
            "LSTM",
            op("LSTM", &["x", "w", "r"]).int("hidden_size", 512),
            vec![floats("x", &[4, long, 1], &vec![1.0; 4 * long])],
            4 * long * 512 * 4,
        )
        .constants(vec![ramp("w", &[1, 2048, 1]), ramp("r", &[1, 2048, 512])])
        .output(FLOAT, 4),
        case(
            "Attention",
            op("Attention", &["x", "k", "v"]),
            vec![
                floats("x", &[1, 1, long, 1], &vec![1.0; long]),
                ramp("k", &[1, 1, 1, 1]),
                floats("v", &[1, 1, 1, long], &vec![1.0; long]),
            ],
            square * 4,
        )
        .output(FLOAT, 4),
        case(
            "STFT",
            op("STFT", &["x", "step", "", "length"]),
            vec![floats("x", &[1, long + 256, 1], &vec![1.0; long + 256])],
            (long + 1) * 129 * 2 * 4,
        )
        .constants(vec![
            int_matrix("step", &[], &[1]),
            int_matrix("length", &[], &[256]),
        ])
        .output(FLOAT, 4),
    ]
}

/// Operators whose results are not larger than their inputs, or only by a constant factor.
fn others() -> Vec<Case> {
    let x = |dims: &[usize]| vec![ramp("x", dims)];
    vec![
        case("Relu", op("Relu", &["x"]), x(&[2, 3]), 24),
        case(
            "Cast",
            op("Cast", &["x"]).int("to", INT64.into()),
            x(&[2, 3]),
            48,
        )
        .output(INT64, 2),
        case("IsNaN", op("IsNaN", &["x"]), x(&[2, 3]), 6).output(BOOL, 2),
        case("Softmax", op("Softmax", &["x"]), x(&[2, 3]), 24),
        case("Reshape", op("Reshape", &["x", "to"]), x(&[2, 3]), 24)
            .constants(vec![ints("to", &[3, 2])]),
        case("Transpose", op("Transpose", &["x"]), x(&[2, 3]), 24),
        case("Unsqueeze", op("Unsqueeze", &["x", "axes"]), x(&[2, 3]), 24)
            .constants(vec![ints("axes", &[0])])
            .output(FLOAT, 3),
        case(
            "DepthToSpace",
            op("DepthToSpace", &["x"]).int("blocksize", 2),
            x(&[1, 4, 2, 2]),
            64,
        )
        .output(FLOAT, 4),
        case("Trilu", op("Trilu", &["x"]), x(&[3, 3]), 36),
        case(
            "EyeLike",
            op("EyeLike", &["x"]).int("dtype", INT64.into()),
            x(&[3, 3]),
            72,
        )
        .output(INT64, 2),
        case(
            "Dropout with a mask",
            node("Dropout", &["x"], &["y", "mask"]),
            x(&[2, 3]),
            30,
        )
        .outputs(&[("y", FLOAT, 2), ("mask", BOOL, 2)]),
        case(
            "LayerNormalization with statistics",
            node("LayerNormalization", &["x", "s"], &["y", "mean", "scale"]),
            x(&[2, 4]),
            32 + 8 + 8,
        )
        .constants(vec![floats("s", &[4], &[1.0; 4])])
        .outputs(&[("y", FLOAT, 2), ("mean", FLOAT, 2), ("scale", FLOAT, 2)]),
        case(
            "ReduceSum",
            op("ReduceSum", &["x", "axes"]).int("keepdims", 0),
            x(&[2, 3, 4]),
            24,
        )
        .constants(vec![ints("axes", &[2])]),
        case(
            "ArgMax",
            op("ArgMax", &["x"]).int("axis", 1),
            x(&[2, 3]),
            16,
        )
        .output(INT64, 2),
        case(
            "GlobalAveragePool",
            op("GlobalAveragePool", &["x"]),
            x(&[2, 3, 4]),
            24,
        )
        .output(FLOAT, 3),
        case(
            "Slice",
            op("Slice", &["x", "from", "to", "axes", "by"]),
            x(&[2, 7]),
            32,
        )
        .constants(vec![
            ints("from", &[0]),
            ints("to", &[7]),
            ints("axes", &[1]),
            ints("by", &[2]),
        ]),
        case(
            "Split",
            node("Split", &["x", "sizes"], &["y", "z"]),
            x(&[3, 2]),
            24,
        )
        .constants(vec![ints("sizes", &[1, 2])])
        .outputs(&[("y", FLOAT, 2), ("z", FLOAT, 2)]),
        case(
            "TopK",
            node("TopK", &["x", "k"], &["y", "i"]),
            x(&[2, 5]),
            2 * 3 * (4 + 8),
        )
        .constants(vec![ints("k", &[3])])
        .outputs(&[("y", FLOAT, 2), ("i", INT64, 2)]),
        case(
            "GatherElements",
            op("GatherElements", &["x", "i"]),
            vec![ramp("x", &[3, 2]), int_matrix("i", &[1, 2], &[2, 0])],
            8,
        ),
        case(
            "ScatterElements",
            op("ScatterElements", &["x", "i", "u"]),
            vec![
                ramp("x", &[3, 2]),
                int_matrix("i", &[1, 2], &[2, 0]),
                ramp("u", &[1, 2]),
            ],
            24,
        )
        // Their coordinates.
        .on_the_way(2 * 2 * 8),
        case(
            "MaxPool with indices and a last window that is not full",
            node("MaxPool", &["x"], &["y", "i"])
                .ints("kernel_shape", &[2, 2])
                .ints("strides", &[2, 2])
                .int("ceil_mode", 1),
            x(&[1, 1, 5, 4]),
            3 * 2 * (4 + 8),
        )
        .outputs(&[("y", FLOAT, 4), ("i", INT64, 4)]),
        case(
            "AveragePool with a last window that is not full",
            op("AveragePool", &["x"])
                .ints("kernel_shape", &[2, 2])
                .ints("strides", &[2, 2])
                .int("ceil_mode", 1),
            x(&[1, 1, 5, 4]),
            3 * 2 * 4,
        )
        .output(FLOAT, 4)
        // The padded input.
        .on_the_way(6 * 4 * 4),
        case(
            "LSTM with its last states",
            node("LSTM", &["x", "w", "r"], &["y", "h", "c"]).int("hidden_size", 3),
            x(&[4, 1, 2]),
            4 * 3 * 4 + 2 * 3 * 4,
        )
        .constants(vec![ramp("w", &[1, 12, 2]), ramp("r", &[1, 12, 3])])
        .outputs(&[("y", FLOAT, 4), ("h", FLOAT, 3), ("c", FLOAT, 3)]),
        case(
            "Attention with a cache and its scores",
            node(
                "Attention",
                &["x", "k", "v", "", "pk", "pv"],
                &["y", "k2", "v2", "scores"],
            ),
            vec![
                ramp("x", &[1, 2, 3, 4]),
                ramp("k", &[1, 2, 5, 4]),
                ramp("v", &[1, 2, 5, 6]),
                ramp("pk", &[1, 2, 1, 4]),
                ramp("pv", &[1, 2, 1, 6]),
            ],
            2 * (3 * 6 + 6 * 4 + 6 * 6 + 3 * 6) * 4,
        )
        .outputs(&[
            ("y", FLOAT, 4),
            ("k2", FLOAT, 4),
            ("v2", FLOAT, 4),
            ("scores", FLOAT, 4),
        ]),
        case(
            "QuantizeLinear",
            op("QuantizeLinear", &["x", "s", "o"]).int("axis", 1),
            vec![
                ramp("x", &[2, 3]),
                floats("s", &[3], &[0.5; 3]),
                filled("o", &[3], 1_u8),
            ],
            6,
        )
        .output(UINT8, 2)
        // The numbers before they are rounded.
        .on_the_way(2 * 3 * 4),
        case(
            "DequantizeLinear",
            op("DequantizeLinear", &["x", "s"]).int("axis", 1),
            vec![filled("x", &[2, 3], 3_u8)],
            24,
        )
        .constants(vec![floats("s", &[3], &[0.5, 1.0, 2.0])]),
        case(
            "NonZero",
            op("NonZero", &["x"]),
            vec![floats("x", &[2, 3], &[0.0, 1.0, 0.0, 2.0, 0.0, 0.0])],
            2 * 2 * 8,
        )
        .output(INT64, 2),
        case("Det", op("Det", &["x"]), x(&[2, 3, 3]), 8).output(FLOAT, 1),
        case(
            "RMSNormalization",
            op("RMSNormalization", &["x", "s"]),
            vec![ramp("x", &[2, 4]), floats("s", &[4], &[1.0; 4])],
            32,
        ),
        case(
            "RotaryEmbedding",
            op("RotaryEmbedding", &["x", "cos", "sin"]),
            vec![
                ramp("x", &[1, 2, 3, 4]),
                ramp("cos", &[1, 3, 2]),
                ramp("sin", &[1, 3, 2]),
            ],
            96,
        )
        .output(FLOAT, 4),
        case(
            "NonMaxSuppression",
            op("NonMaxSuppression", &["x", "scores", "most"]),
            vec![
                floats("x", &[1, 1, 4], &[0.0, 0.0, 1.0, 1.0]),
                floats("scores", &[1, 1, 1], &[0.5]),
                ints("most", &[2]),
            ],
            3 * 8,
        )
        .output(INT64, 2),
    ]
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

/// The most memory that this process has used, if the system tells.
fn peak_memory() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|line| line.starts_with("VmHWM:"))?;
    let kibibytes = line.split_whitespace().nth(1)?.parse::<u64>().ok()?;
    Some(kibibytes * 1024)
}

const MIB: u64 = 1 << 20;

#[test]
fn a_huge_result_is_refused_before_it_is_computed() {
    let device = Device::flex();
    let limit = 64 * MIB;
    for case in growing(1 << 20, 1 << 15) {
        let session = case.model().prepare(&device);
        for asynchronous in [false, true] {
            let result = run(&session, case.model().env(&device), limit, asynchronous);

            let (node, held, needed) = refusal(result, limit);
            assert_eq!(node, case.operator.name, "{}", case.name);
            assert_eq!(held, 0, "{}: the only node frees its inputs", case.name);
            assert_eq!(needed, case.needed as u64, "{}", case.name);
        }
        // The smallest of the results has a gibibyte. The inputs have a few megabytes.
        let peak = peak_memory().unwrap_or(0);
        assert!(peak < 700 * MIB, "{} used {peak} bytes", case.name);
    }
}

#[test]
fn a_result_that_just_fits_is_computed() {
    let device = Device::flex();
    for case in growing(6, 5).into_iter().chain(others()) {
        let session = case.model().prepare(&device);
        let env = || case.model().env(&device);
        let needed = case.needed as u64;

        let outputs = session
            .run(env())
            .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        assert_eq!(total(&outputs), needed, "{} without a limit", case.name);

        let (_, held, reported) = refusal(run(&session, env(), needed - 1, false), needed - 1);
        assert_eq!((held, reported), (0, needed), "{}", case.name);
        let limit = needed.max(case.on_the_way as u64);
        let outputs = run(&session, env(), limit, false)
            .unwrap_or_else(|error| panic!("{} with its limit: {error}", case.name));
        assert_eq!(total(&outputs), needed, "{} with its limit", case.name);
    }
}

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

#[test]
fn a_value_on_the_way_to_a_result_is_refused_as_well() {
    let device = Device::flex();
    // 65,537 numbers come from two matrices of 32 GiB.
    let model = Model {
        name: "DFT",
        inputs: vec![ramp("x", &[1, 4, 1])],
        constants: vec![
            int_matrix("length", &[], &[1 << 16]),
            int_matrix("axis", &[], &[1]),
        ],
        nodes: vec![op("DFT", &["x", "length", "axis"])],
        outputs: vec![("y", FLOAT, 3)],
    };
    let session = model.prepare(&device);

    let (node, _, needed) = refusal(run(&session, model.env(&device), 64 * MIB, false), 64 * MIB);

    assert_eq!((node.as_str(), needed), ("DFT_y", 8 << 32));
}

#[test]
fn a_limit_explains_a_size_that_the_program_cannot_address() {
    // A browser has 32-bit addresses, so there a product of 5 GB is such a size already.
    let device = Device::flex();
    let long = 1 << 20;
    let case = case(
        "Sum",
        op("Sum", &["a", "b", "c"]),
        vec![
            floats("a", &[long, 1, 1], &vec![1.0; long]),
            floats("b", &[1, long, 1], &vec![1.0; long]),
            floats("c", &[1, 1, 2 * long], &vec![1.0; 2 * long]),
        ],
        1 << 63,
    )
    .output(FLOAT, 3);
    let session = case.model().prepare(&device);
    let env = || case.model().env(&device);

    let refused = refusal(run(&session, env(), 64 * MIB, false), 64 * MIB);
    let error = session.run(env()).unwrap_err();

    assert_eq!(refused, ("Sum_y".to_string(), 0, 1 << 63));
    assert!(matches!(error.cause(), TynxError::Shape(_)), "{error}");
}

#[test]
fn a_size_that_no_memory_has_is_an_error_without_a_limit() {
    let device = Device::flex();
    let long = 1 << 18;
    let ones = |name, dims: &[usize]| floats(name, dims, &vec![1.0; long]);
    let mut cases = vec![
        case(
            "Sum",
            op("Sum", &["a", "b", "c", "d"]),
            vec![
                ones("a", &[long, 1, 1, 1]),
                ones("b", &[1, long, 1, 1]),
                ones("c", &[1, 1, long, 1]),
                ones("d", &[1, 1, 1, long]),
            ],
            0,
        ),
        case(
            "RandomNormal",
            op("RandomNormal", &[]).ints("shape", &[1 << 40, 1 << 40]),
            vec![],
            0,
        ),
        case(
            "Conv",
            op("Conv", &["x", "w"]).ints("pads", &[1 << 40, 1 << 40, 1 << 40, 1 << 40]),
            vec![ramp("x", &[1, 1, 2, 2])],
            0,
        )
        .constants(vec![ramp("w", &[1, 1, 1, 1])]),
        case(
            "ConvTranspose",
            op("ConvTranspose", &["x", "w"]).ints("strides", &[1 << 40, 1 << 40]),
            vec![ramp("x", &[1, 1, 2, 2])],
            0,
        )
        .constants(vec![ramp("w", &[1, 1, 1, 1])]),
        case(
            "MaxPool",
            op("MaxPool", &["x"])
                .ints("kernel_shape", &[1, 1])
                .ints("pads", &[1 << 40, 1 << 40, 1 << 40, 1 << 40]),
            vec![ramp("x", &[1, 1, 2, 2])],
            0,
        ),
    ];
    for case in &mut cases {
        if case.name != "RandomNormal" {
            case.outputs = vec![("y", FLOAT, 4)];
        }
        let session = case.model().prepare(&device);

        let error = session.run(case.model().env(&device)).unwrap_err();

        assert!(
            matches!(error.cause(), TynxError::Shape(_)),
            "{}: {error}",
            case.name
        );
        assert!(error.to_string().contains(&case.operator.name), "{error}");
    }
}

// Bodies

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

#[test]
fn a_loop_fits_what_it_collects_as_numbers() {
    // Numbers of a body stay on the host, but the list of them is a tensor.
    let nodes = vec![
        node("Identity", &["state"], &["next"]),
        node("Identity", &["i"], &["number"]),
    ];
    let outputs = [("next", FLOAT, 1), ("number", INT64, 0)];
    let mut model = loop_model(1000, nodes, &outputs, &["last", "y"]);
    model.outputs = vec![("y", INT64, 1)];

    let (_, refusals) = smallest_limit(&model);

    let (node, held, needed) = refusals.last().unwrap();
    // The state and the thousand numbers of eight bytes.
    assert_eq!(
        (node.as_str(), *held, *needed),
        ("Loop_last", 3 * 1024, 8000)
    );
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

#[test]
fn a_graph_returning_its_input_checks_the_limit() {
    let device = Device::flex();
    let model = Model {
        name: "pass",
        inputs: vec![ramp("x", &[16])],
        constants: vec![],
        nodes: vec![],
        outputs: vec![("x", FLOAT, 1)],
    };
    let session = model.prepare(&device);
    for asynchronous in [false, true] {
        let limited = |limit| run(&session, model.env(&device), limit, asynchronous);
        assert_eq!(
            refusal(limited(63), 63),
            ("graph inputs".to_string(), 0, 64)
        );
        assert_eq!(total(&limited(64).unwrap()), 64);
    }
}

#[test]
fn suppression_stops_at_the_first_row_that_does_not_fit() {
    let device = Device::flex();
    let model = Model {
        name: "boxes",
        inputs: vec![
            floats("boxes", &[1, 1, 4], &[0., 0., 1., 1.]),
            ramp("scores", &[1, 4, 1]),
        ],
        constants: vec![int_matrix("one", &[], &[1])],
        nodes: vec![op("NonMaxSuppression", &["boxes", "scores", "one"])],
        outputs: vec![("y", INT64, 2)],
    };
    let session = model.prepare(&device);
    for asynchronous in [false, true] {
        let limited = |limit| run(&session, model.env(&device), limit, asynchronous);
        // One row of three int64 values per class. Refuse row two before selecting all four.
        assert_eq!(refusal(limited(47), 47).2, 48);
        assert_eq!(total(&limited(96).unwrap()), 96);
    }
}

//! Runtime dispatch for individual ONNX nodes.

mod attention;
pub(crate) mod binary;
mod broadcasting;
mod cast;
mod classification;
mod clip;
mod col2im;
mod comparison;
mod concat;
pub(crate) mod control_flow;
pub(crate) mod convolution;
mod cumsum;
mod deform_conv;
mod dft;
mod dropout;
mod einsum;
mod extra;
mod extrema;
mod eye_like;
pub(crate) mod gather;
pub(crate) mod grid_sample;
mod hardmax;
mod imputer;
mod integer;
mod known_shape;
mod logical;
pub(crate) mod matrix;
mod mel_weight_matrix;
mod names;
mod non_max_suppression;
pub(crate) mod normalization;
mod pad;
mod pooling;
mod pow;
mod quantization;
mod random;
mod range_op;
mod recurrent;
mod reduction;
mod resize;
pub(crate) mod resolve;
mod results;
mod scaler;
mod scatter;
mod selection;
mod shape;
mod slice;
mod softmax;
pub(crate) mod spatial;
mod spatial_layout;
mod split;
mod stft;
mod svm_regressor;
mod trilu;
mod unary;
mod variadic;
mod where_op;
mod window;

use std::collections::HashMap;

use burn::tensor::Device;
use onnx_ir::{
    CustomNode, GraphProto, ModelProto,
    ir::{ArgType, Argument, Node, OnnxGraph},
};
use protobuf::Message;

pub(crate) use known_shape::NodeTypes;

use crate::{
    InitializerId, Result, TynxError, Value,
    device::{host_device, is_host},
    host,
    initializer::env_key,
    session::BodyValues,
    workspace::{RoomScope, Workspace},
};

/// Values available to nodes, keyed by ONNX argument name.
pub type Env = HashMap<String, Value>;

/// A model rewritten for the parser.
pub(crate) struct PreparedModel {
    pub(crate) data: Vec<u8>,
    /// The model before the rewrites, if the parser would have confused some of its values.
    pub(crate) renamed: Option<Vec<u8>>,
    /// The names that these values had, by their new ones.
    old_names: HashMap<String, String>,
    /// Whether [`restore_dynamic_conv_inputs`] has to put weights back.
    pub(crate) has_placeholders: bool,
}

impl PreparedModel {
    /// The name in the model of a value that may have a new one.
    pub(crate) fn old_name<'a>(&'a self, name: &'a str) -> &'a str {
        self.old_names.get(name).map_or(name, String::as_str)
    }

    /// An error of the parser with the names in the model.
    pub(crate) fn with_old_names(&self, error: impl std::fmt::Display) -> TynxError {
        let mut message = error.to_string();
        for (new, old) in &self.old_names {
            message = message.replace(&format!("'{new}'"), &format!("'{old}'"));
        }
        TynxError::Parse(message)
    }
}

/// Rewrite what the parser refuses or gets wrong, or return `None` if there is nothing.
pub(crate) fn prepare_model(data: &[u8]) -> Result<Option<PreparedModel>> {
    let mut model =
        ModelProto::parse_from_bytes(data).map_err(|error| TynxError::Parse(error.to_string()))?;
    let write = |model: &ModelProto| {
        let data = model.write_to_bytes();
        data.map_err(|error| TynxError::Parse(error.to_string()))
    };
    let (mut names, old_names) = names::make_distinct(&mut model);
    let renamed = (!old_names.is_empty()).then(|| write(&model)).transpose()?;
    let has_placeholders = convolution::prepare_model(&mut model);
    let mut changed = has_placeholders || renamed.is_some();
    changed |= scatter::prepare_model(&mut model);
    changed |= pooling::prepare_model(&mut model)?;
    changed |= extra::prepare_model(&mut model);
    visit_graphs(&mut model, &mut |graph| {
        changed |= recurrent::lengths::prepare_graph(graph, &mut names);
    });
    changed |= known_shape::prepare_model(&mut model, &mut names);
    if !changed {
        return Ok(None);
    }
    Ok(Some(PreparedModel {
        data: write(&model)?,
        renamed,
        old_names,
        has_placeholders,
    }))
}

/// Visit the graph of a model and the bodies inside of it.
fn visit_graphs(model: &mut ModelProto, visit: &mut dyn FnMut(&mut GraphProto)) {
    fn visit_graph(graph: &mut GraphProto, visit: &mut dyn FnMut(&mut GraphProto)) {
        visit(graph);
        let attributes = graph.node.iter_mut().flat_map(|node| &mut node.attribute);
        for body in attributes.filter_map(|attribute| attribute.g.as_mut()) {
            visit_graph(body, visit);
        }
    }
    if let Some(graph) = model.graph.as_mut() {
        visit_graph(graph, visit);
    }
}

/// Whether a node only passes its first input on, see [`known_shape`] and [`recurrent::lengths`].
fn is_passing(node: &CustomNode) -> bool {
    [known_shape::DOMAIN, recurrent::lengths::DOMAIN].contains(&node.domain.as_str())
}

/// Whether a node that Tynx added for the parser returns its first input unchanged.
pub fn passes_input_on(node: &Node) -> bool {
    matches!(node, Node::Custom(node) if is_passing(node))
}

/// Undo in a parsed graph what [`prepare_model`] did only for the parser.
pub(crate) fn finish_model(graph: &mut OnnxGraph) {
    recurrent::lengths::restore(graph);
    for node in &mut graph.nodes {
        match node {
            // The settings behind the value would only stay alive longer in a run.
            Node::Custom(node) if is_passing(node) => node.inputs.truncate(1),
            Node::If(node) => {
                finish_model(&mut node.config.then_branch);
                finish_model(&mut node.config.else_branch);
            }
            Node::Loop(node) => finish_model(&mut node.config.body),
            Node::Scan(node) => finish_model(&mut node.config.body),
            _ => {}
        }
    }
}

pub(crate) fn restore_dynamic_conv_inputs(data: &[u8], graph: &mut OnnxGraph) -> Result<()> {
    convolution::restore_dynamic_inputs(data, graph)
}

pub(crate) fn preserve_attributes(data: &[u8], graph: &mut OnnxGraph) -> Result<()> {
    reduction::preserve_attributes(data, graph)?;
    pooling::preserve_attributes(data, graph)?;
    random::preserve_attributes(data, graph)
}

/// Execute one ONNX node using values from the runtime environment.
///
/// The call waits for device tensors that the operator reads on the host.
pub fn execute(node: &Node, env: &Env, device: &Device) -> Result<Vec<Value>> {
    host::waiting(execute_async(node, env, device, None, None))
}

/// Execute one ONNX node, awaiting what it reads on the host if the run is asynchronous.
pub(crate) async fn execute_async(
    node: &Node,
    env: &Env,
    device: &Device,
    bodies: Option<&BodyValues>,
    workspace: Option<&Workspace>,
) -> Result<Vec<Value>> {
    match node {
        Node::If(node) => control_flow::if_node(node, env, device, bodies, workspace).await,
        Node::Loop(node) => control_flow::loop_node(node, env, device, bodies, workspace).await,
        Node::Scan(node) => control_flow::scan(node, env, device, bodies, workspace).await,
        node => {
            let room = workspace.map(Workspace::room);
            host::step(|| {
                let _room = RoomScope::enter(room);
                execute_operator(node, env, device)
            })
            .await
        }
    }
}

/// Largest embedded list that counts as a setting of a node on the host, in elements.
const MAX_SETTING_ELEMENTS: usize = 1024;

/// Whether a node runs on the host although the session is on another device.
///
/// Models compute sizes with the same operators as data. If the host knows all inputs of a node,
/// then computing a list or a number on the device would upload the inputs, and whoever needs the
/// result as a setting would have to wait for it. A result that a node needs on the device is
/// uploaded there.
pub(crate) fn runs_on_host(node: &Node, env: &Env, device: &Device) -> bool {
    let is_small = |ty: &ArgType| match ty {
        ArgType::Tensor(tensor) => tensor.rank <= 1,
        ArgType::Shape(_) | ArgType::ScalarNative(_) | ArgType::ScalarTensor(_) => true,
    };
    let is_known = |(index, input): (usize, &Argument)| {
        if input.is_optional() {
            return true;
        }
        if InitializerId::from_argument(input, 0, index).is_none() {
            return env.get(&input.name).is_some_and(Value::is_known);
        }
        let dims = input.ty.static_shape();
        let elements = dims.and_then(|dims| dims.iter().copied().product::<Option<usize>>());
        is_small(&input.ty) && elements.is_none_or(|count| count <= MAX_SETTING_ELEMENTS)
    };
    // A session has its constants on the device already, and random numbers come from its seed.
    let stays = matches!(
        node,
        Node::Constant(_)
            | Node::Bernoulli(_)
            | Node::RandomNormalLike(_)
            | Node::RandomUniformLike(_)
            | Node::If(_)
            | Node::Loop(_)
            | Node::Scan(_)
    );
    !stays
        && host_device().is_some()
        && !is_host(device)
        && !node.inputs().is_empty()
        && node.outputs().iter().all(|output| is_small(&output.ty))
        && node.inputs().iter().enumerate().all(is_known)
}

/// Whether a node takes integers from the host that the device does not have.
///
/// An image often comes as 8-bit integers, and one of these operators turns it into floats.
pub(crate) fn takes_missing_integers(node: &Node, env: &Env, device: &Device) -> bool {
    let can_run = matches!(
        node,
        Node::Cast(_)
            | Node::CastLike(_)
            | Node::Constant(_)
            | Node::DequantizeLinear(_)
            | Node::Flatten(_)
            | Node::Reshape(_)
            | Node::Shape(_)
            | Node::Size(_)
            | Node::Squeeze(_)
            | Node::Transpose(_)
            | Node::Unsqueeze(_)
    );
    let embedded = |(index, input): (usize, &Argument)| {
        InitializerId::from_argument(input, 0, index).map(|id| env_key(&id))
    };
    let mut inputs = node.inputs().iter().enumerate();
    let is_missing = |input: (usize, &Argument)| {
        let value = env.get(&input.1.name);
        let value = value.or_else(|| env.get(&embedded(input)?));
        value.is_some_and(|value| value.is_missing_on(device))
    };
    can_run
        && inputs.next().is_some_and(is_missing)
        && inputs.all(|input| {
            input.1.is_optional()
                || embedded(input).is_some()
                || env.get(&input.1.name).is_some_and(Value::is_known)
        })
}

fn execute_operator(node: &Node, env: &Env, device: &Device) -> Result<Vec<Value>> {
    if let Some(value) = unary::on_number(node, env, device)? {
        return Ok(vec![value]);
    }
    results::check(node, env, device)?;
    dispatch(node, env, device)
}

fn dispatch(node: &Node, env: &Env, device: &Device) -> Result<Vec<Value>> {
    match node {
        Node::Abs(node) => unary::abs(node, env, device),
        Node::Acos(node) => unary::acos(node, env, device),
        Node::Acosh(node) => unary::acosh(node, env, device),
        Node::Add(node) => binary::add(node, env, device),
        Node::And(node) => logical::and(node, env, device),
        Node::ArgMax(node) => extrema::argmax(node, env, device),
        Node::ArgMin(node) => extrema::argmin(node, env, device),
        Node::Asin(node) => unary::asin(node, env, device),
        Node::Asinh(node) => unary::asinh(node, env, device),
        Node::Atan(node) => unary::atan(node, env, device),
        Node::Atanh(node) => unary::atanh(node, env, device),
        Node::Attention(node) => attention::attention(node, env, device),
        Node::AveragePool1d(node) => pooling::average_pool1d(node, env, device),
        Node::AveragePool2d(node) => pooling::average_pool2d(node, env, device),
        Node::AveragePool3d(node) => pooling::average_pool3d(node, env, device),
        Node::BatchNormalization(node) => normalization::batch_normalization(node, env, device),
        Node::Bernoulli(node) => random::bernoulli(node, env, device),
        Node::BlackmanWindow(node) => window::blackman_window(node, env, device),
        Node::BitShift(node) => integer::bitshift(node, env, device),
        Node::BitwiseAnd(node) => integer::bitwise_and(node, env, device),
        Node::BitwiseNot(node) => integer::bitwise_not(node, env, device),
        Node::BitwiseOr(node) => integer::bitwise_or(node, env, device),
        Node::BitwiseXor(node) => integer::bitwise_xor(node, env, device),
        Node::Cast(node) => cast::cast(node, env, device),
        Node::CastLike(node) => cast::cast_like(node, env, device),
        Node::Ceil(node) => unary::ceil(node, env, device),
        Node::Celu(node) => unary::celu(node, env, device),
        Node::Clip(node) => clip::clip(node, env, device),
        Node::Col2Im(node) => col2im::col2im(node, env, device),
        Node::Concat(node) => concat::concat(node, env, device),
        Node::Constant(node) => Ok(vec![resolve::first(env, &node.name, &node.inputs, device)?]),
        Node::ConstantOfShape(node) => shape::constant_of_shape(node, env, device),
        Node::Conv1d(node) => convolution::conv1d(node, env, device),
        Node::Conv2d(node) => convolution::conv2d(node, env, device),
        Node::Conv3d(node) => convolution::conv3d(node, env, device),
        Node::ConvTranspose1d(node) => convolution::conv_transpose1d(node, env, device),
        Node::ConvTranspose2d(node) => convolution::conv_transpose2d(node, env, device),
        Node::ConvTranspose3d(node) => convolution::conv_transpose3d(node, env, device),
        Node::Cos(node) => unary::cos(node, env, device),
        Node::Cosh(node) => unary::cosh(node, env, device),
        Node::Custom(node) if node.domain == extra::DOMAIN => extra::run(node, env, device),
        Node::Custom(node) if is_passing(node) => {
            Ok(vec![resolve::unmoved(env, &node.inputs[0], 0, device)?])
        }
        Node::CumSum(node) => cumsum::cumsum(node, env, device),
        Node::DequantizeLinear(node) => quantization::dequantize_linear(node, env, device),
        Node::DeformConv(node) => deform_conv::deform_conv(node, env, device),
        Node::DepthToSpace(node) => spatial_layout::depth_to_space(node, env, device),
        Node::Det(node) => matrix::det(node, env, device),
        Node::Dft(node) => dft::dft(node, env, device),
        Node::Div(node) => binary::div(node, env, device),
        Node::Dropout(node) => dropout::dropout(node, env, device),
        Node::Elu(node) => unary::elu(node, env, device),
        Node::Einsum(node) => einsum::einsum(node, env, device),
        Node::Equal(node) => comparison::equal(node, env, device),
        Node::Erf(node) => unary::erf(node, env, device),
        Node::EyeLike(node) => eye_like::eye_like(node, env, device),
        Node::Exp(node) => unary::exp(node, env, device),
        Node::Expand(node) => broadcasting::expand(node, env, device),
        Node::Floor(node) => unary::floor(node, env, device),
        Node::Flatten(node) => shape::flatten(node, env, device),
        Node::Gelu(node) => unary::gelu(node, env, device),
        Node::Gather(node) => gather::gather(node, env, device),
        Node::GatherElements(node) => gather::gather_elements(node, env, device),
        Node::GatherND(node) => gather::gather_nd(node, env, device),
        Node::GlobalAveragePool(node) => pooling::global_average_pool(node, env, device),
        Node::GlobalMaxPool(node) => pooling::global_max_pool(node, env, device),
        Node::GroupNormalization(node) => normalization::group_normalization(node, env, device),
        Node::Greater(node) => comparison::greater(node, env, device),
        Node::GreaterOrEqual(node) => comparison::greater_or_equal(node, env, device),
        Node::GridSample(node) => grid_sample::execute_node(node, env, device),
        Node::Gru(node) => recurrent::gru(node, env, device),
        Node::HardSigmoid(node) => unary::hard_sigmoid(node, env, device),
        Node::Hardmax(node) => hardmax::hardmax(node, env, device),
        Node::HardSwish(node) => unary::hard_swish(node, env, device),
        Node::HammingWindow(node) => window::hamming_window(node, env, device),
        Node::HannWindow(node) => window::hann_window(node, env, device),
        Node::Identity(node) => Ok(vec![resolve::first(env, &node.name, &node.inputs, device)?]),
        Node::Imputer(node) => imputer::imputer(node, env, device),
        Node::InstanceNormalization(node) => {
            normalization::instance_normalization(node, env, device)
        }
        Node::IsInf(node) => classification::is_inf(node, env, device),
        Node::IsNaN(node) => classification::is_nan(node, env, device),
        Node::LeakyRelu(node) => unary::leaky_relu(node, env, device),
        Node::LayerNormalization(node) => normalization::layer_normalization(node, env, device),
        Node::Less(node) => comparison::less(node, env, device),
        Node::LessOrEqual(node) => comparison::less_or_equal(node, env, device),
        Node::Linear(node) => matrix::linear(node, env, device),
        Node::Log(node) => unary::log(node, env, device),
        Node::LogSoftmax(node) => softmax::log_softmax(node, env, device),
        Node::Lstm(node) => recurrent::lstm(node, env, device),
        Node::LpNormalization(node) => normalization::lp_normalization(node, env, device),
        Node::LpPool1d(node) => pooling::lp_pool1d(node, env, device),
        Node::LpPool2d(node) => pooling::lp_pool2d(node, env, device),
        Node::Lrn(node) => normalization::lrn(node, env, device),
        Node::Gemm(node) => matrix::gemm(node, env, device),
        Node::Max(node) => variadic::max(node, env, device),
        Node::MatMul(node) => matrix::matmul(node, env, device),
        Node::MatMulInteger(node) => matrix::matmul_integer(node, env, device),
        Node::MaxPool1d(node) => pooling::max_pool1d(node, env, device),
        Node::MaxPool2d(node) => pooling::max_pool2d(node, env, device),
        Node::MaxPool3d(node) => pooling::max_pool3d(node, env, device),
        Node::Mean(node) => variadic::mean(node, env, device),
        Node::MeanVarianceNormalization(node) => {
            normalization::mean_variance_normalization(node, env, device)
        }
        Node::MelWeightMatrix(node) => mel_weight_matrix::mel_weight_matrix(node, env, device),
        Node::Min(node) => variadic::min(node, env, device),
        Node::Mish(node) => unary::mish(node, env, device),
        Node::Mod(node) => integer::modulo(node, env, device),
        Node::Mul(node) => binary::mul(node, env, device),
        Node::Neg(node) => unary::neg(node, env, device),
        Node::Not(node) => logical::not(node, env, device),
        Node::NonMaxSuppression(node) => {
            non_max_suppression::non_max_suppression(node, env, device)
        }
        Node::NonZero(node) => selection::nonzero(node, env, device),
        Node::OneHot(node) => selection::one_hot(node, env, device),
        Node::Or(node) => logical::or(node, env, device),
        Node::Pad(node) => pad::pad(node, env, device),
        Node::PRelu(node) => binary::prelu(node, env, device),
        Node::Pow(node) => pow::pow(node, env, device),
        Node::QLinearMatMul(node) => quantization::qlinear_matmul(node, env, device),
        Node::QuantizeLinear(node) => quantization::quantize_linear(node, env, device),
        Node::RandomNormal(node) => random::random_normal(node, device),
        Node::RandomNormalLike(node) => random::random_normal_like(node, env, device),
        Node::RandomUniform(node) => random::random_uniform(node, device),
        Node::RandomUniformLike(node) => random::random_uniform_like(node, env, device),
        Node::Range(node) => range_op::range(node, env, device),
        Node::Reciprocal(node) => unary::reciprocal(node, env, device),
        Node::ReduceL1(node) => reduction::reduce_l1(node, env, device),
        Node::ReduceL2(node) => reduction::reduce_l2(node, env, device),
        Node::ReduceLogSum(node) => reduction::reduce_log_sum(node, env, device),
        Node::ReduceLogSumExp(node) => reduction::reduce_log_sum_exp(node, env, device),
        Node::ReduceMax(node) => reduction::reduce_max(node, env, device),
        Node::ReduceMean(node) => reduction::reduce_mean(node, env, device),
        Node::ReduceMin(node) => reduction::reduce_min(node, env, device),
        Node::ReduceProd(node) => reduction::reduce_prod(node, env, device),
        Node::ReduceSum(node) => reduction::reduce_sum(node, env, device),
        Node::ReduceSumSquare(node) => reduction::reduce_sum_square(node, env, device),
        Node::Reshape(node) => shape::reshape(node, env, device),
        Node::Resize(node) => resize::resize(node, env, device),
        Node::Relu(node) => unary::relu(node, env, device),
        Node::Rnn(node) => recurrent::rnn(node, env, device),
        Node::Round(node) => unary::round(node, env, device),
        Node::Selu(node) => unary::selu(node, env, device),
        Node::ScatterElements(node) => scatter::scatter_elements(node, env, device),
        Node::ScatterND(node) => scatter::scatter_nd(node, env, device),
        Node::Scaler(node) => scaler::scaler(node, env, device),
        Node::Shape(node) => shape::shape_of(node, env, device),
        Node::Shrink(node) => unary::shrink(node, env, device),
        Node::Size(node) => shape::size(node, env, device),
        Node::Sigmoid(node) => unary::sigmoid(node, env, device),
        Node::Sign(node) => unary::sign(node, env, device),
        Node::Sin(node) => unary::sin(node, env, device),
        Node::Sinh(node) => unary::sinh(node, env, device),
        Node::Slice(node) => slice::slice(node, env, device),
        Node::Softplus(node) => unary::softplus(node, env, device),
        Node::Softmax(node) => softmax::softmax(node, env, device),
        Node::Softsign(node) => unary::softsign(node, env, device),
        Node::SpaceToDepth(node) => spatial_layout::space_to_depth(node, env, device),
        Node::Split(node) => split::split(node, env, device),
        Node::Sqrt(node) => unary::sqrt(node, env, device),
        Node::Stft(node) => stft::stft_node(node, env, device),
        Node::Squeeze(node) => shape::squeeze(node, env, device),
        Node::Sub(node) => binary::sub(node, env, device),
        Node::Sum(node) => variadic::sum(node, env, device),
        Node::Swish(node) => unary::swish(node, env, device),
        Node::SVMRegressor(node) => svm_regressor::svm_regressor(node, env, device),
        Node::Tan(node) => unary::tan(node, env, device),
        Node::Tanh(node) => unary::tanh(node, env, device),
        Node::ThresholdedRelu(node) => unary::thresholded_relu(node, env, device),
        Node::Tile(node) => broadcasting::tile(node, env, device),
        Node::TopK(node) => selection::topk(node, env, device),
        Node::Transpose(node) => shape::transpose(node, env, device),
        Node::Trilu(node) => trilu::trilu(node, env, device),
        Node::Unsqueeze(node) => shape::unsqueeze(node, env, device),
        // The parser gives the older operator the configuration of a Resize.
        Node::Upsample(node) => resize::resize(node, env, device),
        Node::Where(node) => where_op::where_op(node, env, device),
        Node::Xor(node) => logical::xor(node, env, device),
        _ => Err(TynxError::UnsupportedOp(operator_kind(node))),
    }
}

pub(crate) fn operator_kind(node: &Node) -> String {
    if let Node::Custom(node) = node
        && node.domain == extra::DOMAIN
    {
        return node.op_type.clone();
    }
    node.to_string()
        .split_whitespace()
        .next()
        .unwrap_or("unknown")
        .to_string()
}

#[cfg(test)]
mod tests {
    use onnx_ir::{
        DType, Node,
        node::{identity::IdentityNodeBuilder, unsupported::StringNormalizerNode},
    };

    use super::*;
    use crate::Scalar;

    #[test]
    fn identity_returns_its_input() {
        let node = Node::Identity(
            IdentityNodeBuilder::new("identity")
                .input_scalar("x", DType::I64)
                .output_scalar("y", DType::I64)
                .build(),
        );
        let mut env = Env::new();
        env.insert("x".to_string(), Value::Scalar(Scalar::I64(42)));

        let outputs = execute(&node, &env, &Device::default()).unwrap();

        assert!(matches!(
            outputs.as_slice(),
            [Value::Scalar(Scalar::I64(42))]
        ));
    }

    #[test]
    fn unsupported_errors_name_the_operator() {
        let node = Node::StringNormalizer(StringNormalizerNode {
            name: String::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
        });

        let error = execute(&node, &Env::new(), &Device::default()).unwrap_err();

        assert_eq!(
            error,
            TynxError::UnsupportedOp("StringNormalizer".to_string())
        );
    }
}

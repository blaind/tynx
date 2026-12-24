//! Sizes of results that follow from the inputs of a node alone.
//!
//! A run with a workspace limit refuses a result before it computes it, see [`crate::workspace`].
//! For the operators below the shapes of the inputs say everything. The others pass the shapes of
//! their results to [`check_results`] themselves, after they have read their settings.

use burn::tensor::{BoolStore, DType, Device};
use onnx_ir::ir::{ArgType, Argument, Node};

use super::{Env, extra, resolve, shape::value_dims};
use crate::{
    Result, Scalar, Value,
    tensor::broadcast_shape,
    workspace::{check_result, check_results, is_limited},
};

/// How the shape of a result follows from the inputs.
enum Rule {
    /// Every result has as many elements as the first input.
    LikeFirst,
    /// The result has the shape to which all inputs broadcast.
    Broadcast,
}

fn rule(node: &Node) -> Option<Rule> {
    Some(match node {
        Node::Abs(_)
        | Node::Acos(_)
        | Node::Acosh(_)
        | Node::Asin(_)
        | Node::Asinh(_)
        | Node::Atan(_)
        | Node::Atanh(_)
        | Node::BatchNormalization(_)
        | Node::Bernoulli(_)
        | Node::BitwiseNot(_)
        | Node::Cast(_)
        | Node::CastLike(_)
        | Node::Ceil(_)
        | Node::Celu(_)
        | Node::Clip(_)
        | Node::Cos(_)
        | Node::Cosh(_)
        | Node::CumSum(_)
        | Node::DepthToSpace(_)
        | Node::Dropout(_)
        | Node::Elu(_)
        | Node::Erf(_)
        | Node::Exp(_)
        | Node::EyeLike(_)
        | Node::Flatten(_)
        | Node::Floor(_)
        | Node::Gelu(_)
        | Node::GroupNormalization(_)
        | Node::HardSigmoid(_)
        | Node::HardSwish(_)
        | Node::Hardmax(_)
        | Node::Identity(_)
        | Node::Imputer(_)
        | Node::InstanceNormalization(_)
        | Node::IsInf(_)
        | Node::IsNaN(_)
        | Node::LeakyRelu(_)
        | Node::Log(_)
        | Node::LogSoftmax(_)
        | Node::LpNormalization(_)
        | Node::Lrn(_)
        | Node::MeanVarianceNormalization(_)
        | Node::Mish(_)
        | Node::Neg(_)
        | Node::Not(_)
        | Node::PRelu(_)
        | Node::RandomNormalLike(_)
        | Node::RandomUniformLike(_)
        | Node::Reciprocal(_)
        | Node::Relu(_)
        | Node::Reshape(_)
        | Node::Round(_)
        | Node::Scaler(_)
        | Node::ScatterElements(_)
        | Node::ScatterND(_)
        | Node::Selu(_)
        | Node::Shrink(_)
        | Node::Sigmoid(_)
        | Node::Sign(_)
        | Node::Sin(_)
        | Node::Sinh(_)
        | Node::Softmax(_)
        | Node::Softplus(_)
        | Node::Softsign(_)
        | Node::SpaceToDepth(_)
        | Node::Sqrt(_)
        | Node::Squeeze(_)
        | Node::Swish(_)
        | Node::Tan(_)
        | Node::Tanh(_)
        | Node::ThresholdedRelu(_)
        | Node::Transpose(_)
        | Node::Trilu(_)
        | Node::Unsqueeze(_) => Rule::LikeFirst,
        Node::Add(_)
        | Node::And(_)
        | Node::BitShift(_)
        | Node::BitwiseAnd(_)
        | Node::BitwiseOr(_)
        | Node::BitwiseXor(_)
        | Node::Div(_)
        | Node::Equal(_)
        | Node::Greater(_)
        | Node::GreaterOrEqual(_)
        | Node::Less(_)
        | Node::LessOrEqual(_)
        | Node::Max(_)
        | Node::Mean(_)
        | Node::Min(_)
        | Node::Mod(_)
        | Node::Mul(_)
        | Node::Or(_)
        | Node::Pow(_)
        | Node::Sub(_)
        | Node::Sum(_)
        | Node::Where(_)
        | Node::Xor(_) => Rule::Broadcast,
        Node::Custom(node) if node.domain == extra::DOMAIN => Rule::LikeFirst,
        _ => return None,
    })
}

/// Refuse the results of a node whose sizes follow from its inputs, if they do not fit.
///
/// An input that is missing or does not fit is left to the operator, which describes it better.
pub(super) fn check(node: &Node, env: &Env, device: &Device) -> Result<()> {
    let inputs = node.inputs();
    let count = match rule(node) {
        Some(Rule::LikeFirst) if is_limited() => 1,
        // Of two inputs the operation itself refuses a size that no allocation can have. Of more
        // it would start with the first two.
        Some(Rule::Broadcast) if is_limited() || inputs.len() > 2 => inputs.len(),
        _ => return Ok(()),
    };
    let mut values = Vec::with_capacity(count);
    for (index, input) in inputs.iter().enumerate().take(count) {
        let Some(value) = resolve::present(env, input, index) else {
            return Ok(());
        };
        values.push((input, value));
    }
    // Numbers and shapes stay on the host.
    if !values.iter().any(|(_, value)| is_tensor(value)) {
        return Ok(());
    }
    let mut dims = value_dims(values[0].1);
    for (_, value) in &values[1..] {
        match broadcast_shape(&dims, &value_dims(value)) {
            Ok(shape) => dims = shape,
            Err(_) => return Ok(()),
        }
    }
    let results = node
        .outputs()
        .iter()
        .filter(|output| matches!(&output.ty, ArgType::Tensor(tensor) if tensor.rank > 0))
        .map(|output| (dims.as_slice(), result_type(output, &values)))
        .collect::<Vec<_>>();
    check_results(&results, device)
}

/// The number type of a result: that of an input of the same declared type, which may differ from
/// the declaration, or the declared one.
fn result_type(output: &Argument, values: &[(&Argument, &Value)]) -> DType {
    let declared = output.ty.elem_type();
    let same_type = values.iter().find(|(input, value)| {
        // The parser also takes the comparison of two shapes for a shape.
        let is_shape = matches!(input.ty, ArgType::Shape(_));
        !is_shape && is_tensor(value) && input.ty.elem_type() == declared
    });
    same_type.map_or(declared, |(_, value)| element_type(value))
}

fn is_tensor(value: &Value) -> bool {
    matches!(value, Value::Tensor(_) | Value::Int(_) | Value::Bool(_))
}

/// The number type of a value, or of the tensor that a number or a shape becomes.
pub(super) fn element_type(value: &Value) -> DType {
    match value {
        Value::Tensor(tensor) => tensor.dtype(),
        Value::Int(tensor) => tensor.dtype(),
        Value::Bool(tensor) => tensor.dtype(),
        Value::Shape(_) | Value::Scalar(Scalar::I64(_)) => DType::I64,
        Value::Scalar(Scalar::U64(_)) => DType::U64,
        Value::Scalar(Scalar::F64(_)) => DType::F64,
        Value::Scalar(Scalar::Bool(_)) => DType::Bool(BoolStore::Native),
    }
}

/// Refuse a result that takes its elements from `value`, see [`check_results`].
///
/// What an operator takes from a number or a shape stays on the host like these.
pub(super) fn check_from(value: &Value, dims: &[usize], device: &Device) -> Result<()> {
    if !is_tensor(value) {
        return Ok(());
    }
    check_result(dims, element_type(value), device)
}

#[cfg(test)]
mod tests {
    use burn::tensor::TensorData;
    use onnx_ir::node::{cast::CastConfig, cast::CastNodeBuilder, relu::ReluNodeBuilder};

    use super::*;
    use crate::{TynxError, host, interpreter::execute_async, workspace::Workspace};

    #[test]
    fn a_result_as_large_as_the_input_is_refused_by_the_operator_itself() {
        // A session also looks at the results of a node, but only after it has computed them.
        let relu = ReluNodeBuilder::new("relu")
            .input_tensor("x", 1, DType::F32)
            .output_tensor("y", 1, DType::F32)
            .build();
        let cast = CastNodeBuilder::new("cast")
            .input_tensor("x", 1, DType::F32)
            .output_tensor("y", 1, DType::F64)
            .config(CastConfig::new(DType::F64))
            .build();
        let device = Device::flex();
        let data = TensorData::new(vec![1.0_f32; 8], [8]);
        let input = Value::from_tensor_data(data, 1, &device).unwrap();
        let env = Env::from([("x".to_string(), input)]);

        for (node, needed) in [(Node::Relu(relu), 32), (Node::Cast(cast), 64)] {
            let run = |limit| {
                let workspace = Workspace::new(limit, &env);
                host::waiting(execute_async(&node, &env, &device, None, Some(&workspace)))
            };

            assert_eq!(run(32 + needed).unwrap().len(), 1);
            assert_eq!(
                run(32 + needed - 1).unwrap_err(),
                TynxError::WorkspaceLimit {
                    node: String::new(),
                    live_bytes: 32 + needed,
                    needed_bytes: needed,
                    limit: 32 + needed - 1,
                }
            );
        }
    }
}

//! ONNX convolution execution.

use std::collections::{HashMap, HashSet, VecDeque};

use burn::tensor::{
    DType, Device, Tensor,
    module::{
        conv_transpose1d as burn_conv_transpose1d, conv_transpose2d as burn_conv_transpose2d,
        conv_transpose3d as burn_conv_transpose3d, conv1d as burn_conv1d, conv2d as burn_conv2d,
        conv3d as burn_conv3d,
    },
    ops::{ConvOptions, ConvTransposeOptions, PadMode},
};
use onnx_ir::{
    ModelProto, Node, TensorProto, ValueInfoProto,
    ir::{Argument, OnnxGraph},
    node::{
        conv_transpose1d::{ConvTranspose1dConfig, ConvTranspose1dNode},
        conv_transpose2d::{ConvTranspose2dConfig, ConvTranspose2dNode},
        conv_transpose3d::{ConvTranspose3dConfig, ConvTranspose3dNode},
        conv1d::{Conv1dConfig, Conv1dNode},
        conv2d::Conv2dNode,
        conv3d::{Conv3dConfig, Conv3dNode},
        padding::AutoPad,
    },
};
use protobuf::Message;

use super::{
    Env, resolve,
    spatial::{check_windows, padding1d, padding2d, padding3d, rank3, rank4, rank5},
};
use crate::{
    DynTensor, Result, TynxError, Value,
    workspace::{check_result, check_step, check_tensor},
};

// The pinned onnx-ir revision requires Conv weight data while extracting the
// kernel shape. Supply an allocation-free placeholder for parsing, then restore
// the original dynamic argument before the session can execute the graph.
pub(super) fn prepare_model(model: &mut ModelProto) -> bool {
    let Some(graph) = model.graph.as_mut() else {
        return false;
    };
    let original_initializers = graph
        .initializer
        .iter()
        .map(|initializer| initializer.name.clone())
        .collect::<HashSet<_>>();
    let dynamic_weights = graph
        .node
        .iter()
        .filter(|node| matches!(node.op_type.as_str(), "Conv" | "ConvTranspose"))
        .filter_map(|node| node.input.get(1))
        .filter(|name| !original_initializers.contains(*name))
        .cloned()
        .collect::<HashSet<_>>();

    let mut injected = false;
    for name in dynamic_weights {
        let Some(value_info) = graph.input.iter().find(|value| value.name == name) else {
            continue;
        };
        let Some(initializer) = dummy_initializer(value_info) else {
            continue;
        };
        graph.initializer.push(initializer);
        injected = true;
    }

    injected
}

pub(super) fn restore_dynamic_inputs(data: &[u8], graph: &mut OnnxGraph) -> Result<()> {
    let model =
        ModelProto::parse_from_bytes(data).map_err(|error| TynxError::Parse(error.to_string()))?;
    let raw_graph = &model.graph;
    let initializer_names = raw_graph
        .initializer
        .iter()
        .map(|initializer| initializer.name.as_str())
        .collect::<HashSet<_>>();
    let runtime_inputs = raw_graph
        .input
        .iter()
        .filter(|input| !initializer_names.contains(input.name.as_str()))
        .map(|input| {
            Argument::try_from(input.clone())
                .map(|argument| (input.name.clone(), argument))
                .map_err(|error| TynxError::Parse(format!("{error:?}")))
        })
        .collect::<Result<Vec<_>>>()?;
    let arguments = runtime_inputs
        .iter()
        .map(|(_, argument)| (argument.name.clone(), argument.clone()))
        .collect::<HashMap<_, _>>();
    let raw_arguments = runtime_inputs.iter().cloned().collect::<HashMap<_, _>>();
    graph.inputs = runtime_inputs
        .into_iter()
        .map(|(_, argument)| argument)
        .collect();

    let mut weights = VecDeque::<Option<String>>::new();
    for node in &raw_graph.node {
        if !matches!(node.op_type.as_str(), "Conv" | "ConvTranspose") || node.input.len() < 2 {
            continue;
        }
        let weight = &node.input[1];
        let dynamic = if initializer_names.contains(weight.as_str()) {
            None
        } else {
            raw_arguments
                .get(weight)
                .map(|argument| argument.name.clone())
        };
        weights.push_back(dynamic);
    }

    for node in &mut graph.nodes {
        match node {
            Node::Conv1d(node) => restore_weight(node, &arguments, &mut weights),
            Node::Conv2d(node) => restore_weight(node, &arguments, &mut weights),
            Node::Conv3d(node) => restore_weight(node, &arguments, &mut weights),
            Node::ConvTranspose1d(node) => restore_weight(node, &arguments, &mut weights),
            Node::ConvTranspose2d(node) => restore_weight(node, &arguments, &mut weights),
            Node::ConvTranspose3d(node) => restore_weight(node, &arguments, &mut weights),
            _ => {}
        }
    }
    Ok(())
}

fn dummy_initializer(value_info: &ValueInfoProto) -> Option<TensorProto> {
    let tensor_type = value_info.type_.as_ref()?.tensor_type();
    let shape = tensor_type.shape.as_ref()?;
    let mut dims = shape
        .dim
        .iter()
        .map(|dimension| dimension.has_dim_value().then(|| dimension.dim_value()))
        .collect::<Option<Vec<_>>>()?;
    if dims.iter().any(|dimension| *dimension <= 0)
        || dims.len() < 2
        || !matches!(tensor_type.elem_type, 1 | 10 | 11 | 16)
    {
        return None;
    }
    // Preserve the rank, output channels, and kernel dimensions needed by
    // onnx-ir while keeping the temporary initializer allocation-free.
    dims[1] = 0;
    let mut tensor = TensorProto::new();
    tensor.name = value_info.name.clone();
    tensor.dims = dims;
    tensor.data_type = tensor_type.elem_type;
    Some(tensor)
}

fn restore_weight<N: ConvNode>(
    node: &mut N,
    arguments: &HashMap<String, Argument>,
    weights: &mut VecDeque<Option<String>>,
) {
    let Some(Some(weight_name)) = weights.pop_front() else {
        return;
    };
    if let Some(argument) = arguments.get(&weight_name) {
        node.inputs_mut()[1] = argument.clone();
    }
}

trait ConvNode {
    fn inputs_mut(&mut self) -> &mut [Argument];
}

macro_rules! impl_conv_node {
    ($($type:ty),+ $(,)?) => {
        $(
            impl ConvNode for $type {
                fn inputs_mut(&mut self) -> &mut [Argument] { &mut self.inputs }
            }
        )+
    };
}

impl_conv_node!(
    Conv1dNode,
    Conv2dNode,
    Conv3dNode,
    ConvTranspose1dNode,
    ConvTranspose2dNode,
    ConvTranspose3dNode,
);

fn widen(dtype: DType, device: &Device) -> bool {
    dtype == DType::F16 && crate::device::is_host(device)
}

fn convolve<const D: usize, Options>(
    input: Tensor<D>,
    weight: Tensor<D>,
    bias: Option<Tensor<1>>,
    options: Options,
    run: impl FnOnce(Tensor<D>, Tensor<D>, Option<Tensor<1>>, Options) -> Tensor<D>,
) -> Tensor<D> {
    // Flex can round each product and partial sum to half precision.
    if widen(input.dtype(), &input.device()) {
        run(
            input.cast(DType::F32),
            weight.cast(DType::F32),
            bias.map(|bias| bias.cast(DType::F32)),
            options,
        )
        .cast(DType::F16)
    } else {
        run(input, weight, bias, options)
    }
}

pub(super) fn conv1d(node: &Conv1dNode, env: &Env, device: &Device) -> Result<Vec<Value>> {
    let input = resolve::at(env, &node.name, &node.inputs, 0, device)?.into_tensor()?;
    let weight = resolve::at(env, &node.name, &node.inputs, 1, device)?.into_tensor()?;
    let bias = resolve_bias(&node.name, &node.inputs, env, device)?;
    conv1d_values(input, weight, bias, &node.config)
}

/// Execute ONNX Conv1d from already-resolved tensor values.
pub fn conv1d_values(
    input: DynTensor,
    weight: DynTensor,
    bias: Option<DynTensor>,
    config: &Conv1dConfig,
) -> Result<Vec<Value>> {
    let input = rank3(input)?;
    let dtype = input.dtype();
    let weight = rank3(weight.cast(dtype))?;
    let bias = bias_value(bias, dtype)?;
    let dims = input.dims();
    let [(left, right)] = padding1d(
        dims[2],
        config.kernel_size,
        config.stride,
        config.dilation,
        &config.padding,
        &config.auto_pad,
        false,
    );
    check_convolution(
        &dims,
        &weight.dims(),
        bias.as_ref(),
        dtype,
        &input.device(),
        config.groups,
        &[config.stride],
        &[config.dilation],
        &[(left, right)],
    )?;
    let options = ConvOptions::new_with_padding(
        [config.stride],
        [(left, right)],
        [config.dilation],
        config.groups,
    );
    let output = convolve(input, weight, bias, options, burn_conv1d);
    Ok(vec![Value::Tensor(DynTensor::R3(output))])
}

pub(super) fn conv2d(node: &Conv2dNode, env: &Env, device: &Device) -> Result<Vec<Value>> {
    let input = rank4(resolve::at(env, &node.name, &node.inputs, 0, device)?.into_tensor()?)?;
    let dtype = input.dtype();
    let weight = rank4(
        resolve::at(env, &node.name, &node.inputs, 1, device)?
            .into_tensor()?
            .cast(dtype),
    )?;
    let bias = bias_value(resolve_bias(&node.name, &node.inputs, env, device)?, dtype)?;
    let dims = input.dims();
    let [(top, bottom), (left, right)] = padding2d(
        [dims[2], dims[3]],
        node.config.kernel_size,
        node.config.stride,
        node.config.dilation,
        &node.config.padding,
        &node.config.auto_pad,
        false,
    );
    check_convolution(
        &dims,
        &weight.dims(),
        bias.as_ref(),
        dtype,
        &input.device(),
        node.config.groups,
        &node.config.stride,
        &node.config.dilation,
        &[(top, bottom), (left, right)],
    )?;
    let options = ConvOptions::new_with_padding(
        node.config.stride,
        [(top, bottom), (left, right)],
        node.config.dilation,
        node.config.groups,
    );
    let output = convolve(input, weight, bias, options, burn_conv2d);
    Ok(vec![Value::Tensor(DynTensor::R4(output))])
}

pub(super) fn conv3d(node: &Conv3dNode, env: &Env, device: &Device) -> Result<Vec<Value>> {
    let input = resolve::at(env, &node.name, &node.inputs, 0, device)?.into_tensor()?;
    let weight = resolve::at(env, &node.name, &node.inputs, 1, device)?.into_tensor()?;
    let bias = resolve_bias(&node.name, &node.inputs, env, device)?;
    conv3d_values(input, weight, bias, &node.config)
}

/// Execute ONNX Conv3d from already-resolved tensor values.
pub fn conv3d_values(
    input: DynTensor,
    weight: DynTensor,
    bias: Option<DynTensor>,
    config: &Conv3dConfig,
) -> Result<Vec<Value>> {
    let input = rank5(input)?;
    let dtype = input.dtype();
    let weight = rank5(weight.cast(dtype))?;
    let bias = bias_value(bias, dtype)?;
    let dims = input.dims();
    let padding = padding3d(
        [dims[2], dims[3], dims[4]],
        config.kernel_size,
        config.stride,
        config.dilation,
        &config.padding,
        &config.auto_pad,
        false,
    );
    check_convolution(
        &dims,
        &weight.dims(),
        bias.as_ref(),
        dtype,
        &input.device(),
        config.groups,
        &config.stride,
        &config.dilation,
        &padding,
    )?;
    let input = input.pad(padding, PadMode::Constant(0.0));
    let options = ConvOptions::new(config.stride, [0; 3], config.dilation, config.groups);
    let output = convolve(input, weight, bias, options, burn_conv3d);
    Ok(vec![Value::Tensor(DynTensor::R5(output))])
}

pub(super) fn conv_transpose1d(
    node: &ConvTranspose1dNode,
    env: &Env,
    device: &Device,
) -> Result<Vec<Value>> {
    let input = resolve::at(env, &node.name, &node.inputs, 0, device)?.into_tensor()?;
    let weight = resolve::at(env, &node.name, &node.inputs, 1, device)?.into_tensor()?;
    let bias = resolve_bias(&node.name, &node.inputs, env, device)?;
    conv_transpose1d_values(input, weight, bias, &node.config)
}

/// Execute ONNX ConvTranspose1d from already-resolved tensor values.
pub fn conv_transpose1d_values(
    input: DynTensor,
    weight: DynTensor,
    bias: Option<DynTensor>,
    config: &ConvTranspose1dConfig,
) -> Result<Vec<Value>> {
    reject_derived_transpose_padding(&config.auto_pad, config.output_shape.is_some())?;
    let input = rank3(input)?;
    let dtype = input.dtype();
    let weight = rank3(weight.cast(dtype))?;
    let bias = bias_value(bias, dtype)?;
    check_transposed_convolution(
        &input.dims(),
        &weight.dims(),
        bias.as_ref(),
        dtype,
        &input.device(),
        config.groups,
        &[config.stride],
        &[config.padding],
        &[config.padding_out],
        &[config.dilation],
    )?;
    let options = ConvTransposeOptions::new(
        [config.stride],
        [config.padding],
        [config.padding_out],
        [config.dilation],
        config.groups,
    );
    let output = convolve(input, weight, bias, options, burn_conv_transpose1d);
    Ok(vec![Value::Tensor(DynTensor::R3(output))])
}

pub(super) fn conv_transpose2d(
    node: &ConvTranspose2dNode,
    env: &Env,
    device: &Device,
) -> Result<Vec<Value>> {
    let input = resolve::at(env, &node.name, &node.inputs, 0, device)?.into_tensor()?;
    let weight = resolve::at(env, &node.name, &node.inputs, 1, device)?.into_tensor()?;
    let bias = resolve_bias(&node.name, &node.inputs, env, device)?;
    conv_transpose2d_values(input, weight, bias, &node.config)
}

/// Execute ONNX ConvTranspose2d from already-resolved tensor values.
pub fn conv_transpose2d_values(
    input: DynTensor,
    weight: DynTensor,
    bias: Option<DynTensor>,
    config: &ConvTranspose2dConfig,
) -> Result<Vec<Value>> {
    reject_derived_transpose_padding(&config.auto_pad, config.output_shape.is_some())?;
    let input = rank4(input)?;
    let dtype = input.dtype();
    let weight = rank4(weight.cast(dtype))?;
    let bias = bias_value(bias, dtype)?;
    check_transposed_convolution(
        &input.dims(),
        &weight.dims(),
        bias.as_ref(),
        dtype,
        &input.device(),
        config.groups,
        &config.stride,
        &config.padding,
        &config.padding_out,
        &config.dilation,
    )?;
    let options = ConvTransposeOptions::new(
        config.stride,
        config.padding,
        config.padding_out,
        config.dilation,
        config.groups,
    );
    let output = convolve(input, weight, bias, options, burn_conv_transpose2d);
    Ok(vec![Value::Tensor(DynTensor::R4(output))])
}

pub(super) fn conv_transpose3d(
    node: &ConvTranspose3dNode,
    env: &Env,
    device: &Device,
) -> Result<Vec<Value>> {
    let input = resolve::at(env, &node.name, &node.inputs, 0, device)?.into_tensor()?;
    let weight = resolve::at(env, &node.name, &node.inputs, 1, device)?.into_tensor()?;
    let bias = resolve_bias(&node.name, &node.inputs, env, device)?;
    conv_transpose3d_values(input, weight, bias, &node.config)
}

/// Execute ONNX ConvTranspose3d from already-resolved tensor values.
pub fn conv_transpose3d_values(
    input: DynTensor,
    weight: DynTensor,
    bias: Option<DynTensor>,
    config: &ConvTranspose3dConfig,
) -> Result<Vec<Value>> {
    reject_derived_transpose_padding(&config.auto_pad, config.output_shape.is_some())?;
    let input = rank5(input)?;
    let dtype = input.dtype();
    let weight = rank5(weight.cast(dtype))?;
    let bias = bias_value(bias, dtype)?;
    check_transposed_convolution(
        &input.dims(),
        &weight.dims(),
        bias.as_ref(),
        dtype,
        &input.device(),
        config.groups,
        &config.stride,
        &config.padding,
        &config.padding_out,
        &config.dilation,
    )?;
    let options = ConvTransposeOptions::new(
        config.stride,
        config.padding,
        config.padding_out,
        config.dilation,
        config.groups,
    );
    let output = convolve(input, weight, bias, options, burn_conv_transpose3d);
    Ok(vec![Value::Tensor(DynTensor::R5(output))])
}

// Only explicit `pads` are executed; padding derived from `auto_pad` or `output_shape` is not.
fn reject_derived_transpose_padding(auto_pad: &AutoPad, has_output_shape: bool) -> Result<()> {
    if *auto_pad != AutoPad::NotSet || has_output_shape {
        return Err(TynxError::UnsupportedOp(
            "ConvTranspose with auto_pad or output_shape".to_string(),
        ));
    }
    Ok(())
}

fn check_storage(
    input: &[usize],
    weight: &[usize],
    output: &[usize],
    dtype: DType,
    device: &Device,
) -> Result<()> {
    check_result(output, dtype, device)?;
    if widen(dtype, device) {
        // The workspace retains the half result. Each temporary still has to be addressable.
        for shape in [input, weight, output] {
            check_tensor(shape, DType::F32, device)?;
        }
    }
    Ok(())
}

/// Refuse shapes that do not fit. Burn panics on them, and a panic ends a program in a browser.
///
/// A result that does not fit into the run is refused as well.
#[allow(clippy::too_many_arguments)]
fn check_convolution(
    input: &[usize],
    weight: &[usize],
    bias: Option<&Tensor<1>>,
    dtype: DType,
    device: &Device,
    groups: usize,
    stride: &[usize],
    dilation: &[usize],
    padding: &[(usize, usize)],
) -> Result<()> {
    if groups == 0 || weight[1] * groups != input[1] || !weight[0].is_multiple_of(groups) {
        return Err(TynxError::Shape(format!(
            "a convolution with weight {weight:?} and {groups} groups does not fit input {input:?}"
        )));
    }
    check_bias(bias, weight[0])?;
    let windows = check_windows(&input[2..], &weight[2..], stride, dilation, padding)?;
    let output = [&[input[0], weight[0]], windows.as_slice()].concat();
    check_storage(input, weight, &output, dtype, device)?;
    // Burn's kernels know a padding that is the same on both sides. Any other becomes a copy.
    if input.len() < 5 && padding.iter().all(|(before, after)| before == after) {
        return Ok(());
    }
    let mut padded = input.to_vec();
    for (size, (before, after)) in padded[2..].iter_mut().zip(padding) {
        *size = size.saturating_add(*before).saturating_add(*after);
    }
    if padded == input {
        return Ok(());
    }
    check_step(&padded, dtype, device)?;
    if widen(dtype, device) {
        check_tensor(&padded, DType::F32, device)?;
    }
    Ok(())
}

/// Refuse shapes that do not fit a transposed convolution, see [`check_convolution`].
#[allow(clippy::too_many_arguments)]
fn check_transposed_convolution(
    input: &[usize],
    weight: &[usize],
    bias: Option<&Tensor<1>>,
    dtype: DType,
    device: &Device,
    groups: usize,
    stride: &[usize],
    padding: &[usize],
    padding_out: &[usize],
    dilation: &[usize],
) -> Result<()> {
    if groups == 0 || weight[0] != input[1] || !weight[0].is_multiple_of(groups) {
        return Err(TynxError::Shape(format!(
            "a transposed convolution with weight {weight:?} and {groups} groups does not fit input {input:?}"
        )));
    }
    check_bias(bias, weight[1] * groups)?;
    let mut output = vec![input[0], weight[1] * groups];
    for axis in 0..stride.len() {
        let extent = kernel_extent(weight[axis + 2], stride[axis], dilation[axis])?;
        let size = input[axis + 2]
            .checked_sub(1)
            .and_then(|steps| steps.checked_mul(stride[axis]))
            .and_then(|size| size.checked_add(extent)?.checked_add(padding_out[axis]))
            .and_then(|size| size.checked_sub(padding[axis])?.checked_sub(padding[axis]))
            .filter(|&size| size > 0);
        output.push(size.ok_or_else(|| {
            TynxError::Shape(format!(
                "a transposed convolution leaves nothing of spatial axis {axis} in input {input:?}"
            ))
        })?);
    }
    check_storage(input, weight, &output, dtype, device)
}

fn check_bias(bias: Option<&Tensor<1>>, channels: usize) -> Result<()> {
    match bias.map(Tensor::dims) {
        Some([length]) if length != channels => Err(TynxError::Shape(format!(
            "a convolution with {channels} output channels has a bias of length {length}"
        ))),
        _ => Ok(()),
    }
}

fn kernel_extent(kernel: usize, stride: usize, dilation: usize) -> Result<usize> {
    if kernel == 0 || stride == 0 || dilation == 0 {
        return Err(TynxError::Shape(
            "a convolution needs a positive kernel, stride and dilation".to_string(),
        ));
    }
    (kernel - 1)
        .checked_mul(dilation)
        .and_then(|extent| extent.checked_add(1))
        .ok_or_else(|| TynxError::Shape("a convolution kernel is too large".to_string()))
}

fn resolve_bias(
    node_name: &str,
    inputs: &[Argument],
    env: &Env,
    device: &Device,
) -> Result<Option<DynTensor>> {
    if !inputs.get(2).is_some_and(|input| !input.is_optional()) {
        return Ok(None);
    }
    resolve::at(env, node_name, inputs, 2, device)?
        .into_tensor()
        .map(Some)
}

fn bias_value(bias: Option<DynTensor>, dtype: DType) -> Result<Option<Tensor<1>>> {
    match bias.map(|bias| bias.cast(dtype)) {
        None => Ok(None),
        Some(DynTensor::R1(tensor)) => Ok(Some(tensor)),
        Some(tensor) => Err(TynxError::Shape(format!(
            "convolution bias must have rank 1, got rank {}",
            tensor.rank()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use burn::tensor::TensorData;
    use onnx_ir::{
        DType,
        node::{
            conv_transpose1d::{ConvTranspose1dConfig, ConvTranspose1dNodeBuilder},
            conv_transpose2d::{ConvTranspose2dConfig, ConvTranspose2dNodeBuilder},
            conv_transpose3d::{ConvTranspose3dConfig, ConvTranspose3dNodeBuilder},
            conv2d::{Conv2dConfig, Conv2dNodeBuilder},
            padding::{AutoPad, PaddingConfig2d},
        },
    };

    use super::*;

    #[test]
    fn convolves_with_asymmetric_padding() {
        let node = Conv2dNodeBuilder::new("conv")
            .input_tensor("x", 4, DType::F32)
            .input_tensor("weight", 4, DType::F32)
            .output_tensor("y", 4, DType::F32)
            .config(Conv2dConfig::new(
                [2, 2],
                [1, 1],
                PaddingConfig2d::Explicit(1, 0, 0, 1),
                [1, 1],
                1,
                AutoPad::NotSet,
            ))
            .build();
        let device = Device::default();
        let mut env = Env::new();
        env.insert(
            "x".into(),
            Value::from_tensor_data(
                TensorData::new(vec![1.0_f32, 2.0, 3.0, 4.0], [1, 1, 2, 2]),
                4,
                &device,
            )
            .unwrap(),
        );
        env.insert(
            "weight".into(),
            Value::from_tensor_data(TensorData::new(vec![1.0_f32; 4], [1, 1, 2, 2]), 4, &device)
                .unwrap(),
        );

        let output = conv2d(&node, &env, &device)
            .unwrap()
            .pop()
            .unwrap()
            .into_tensor()
            .unwrap()
            .into_data()
            .iter::<f32>()
            .collect::<Vec<_>>();

        assert_eq!(output, [3.0, 2.0, 10.0, 6.0]);
    }

    #[test]
    fn transposed_convolution_expands_one_dimension() {
        let node = ConvTranspose1dNodeBuilder::new("conv_transpose")
            .input_tensor("x", 3, DType::F32)
            .input_tensor("weight", 3, DType::F32)
            .output_tensor("y", 3, DType::F32)
            .config(ConvTranspose1dConfig::new(
                2,
                1,
                1,
                1,
                0,
                0,
                AutoPad::NotSet,
                None,
            ))
            .build();
        let device = Device::default();
        let mut env = Env::new();
        env.insert(
            "x".into(),
            Value::from_tensor_data(TensorData::new(vec![2.0_f32], [1, 1, 1]), 3, &device).unwrap(),
        );
        env.insert(
            "weight".into(),
            Value::from_tensor_data(TensorData::new(vec![1.0_f32; 2], [1, 1, 2]), 3, &device)
                .unwrap(),
        );

        let output = conv_transpose1d(&node, &env, &device)
            .unwrap()
            .pop()
            .unwrap()
            .into_tensor()
            .unwrap()
            .into_data()
            .iter::<f32>()
            .collect::<Vec<_>>();

        assert_eq!(output, [2.0, 2.0]);
    }

    #[test]
    fn transposed_convolution_expands_two_dimensions() {
        let node = ConvTranspose2dNodeBuilder::new("conv_transpose")
            .input_tensor("x", 4, DType::F32)
            .input_tensor("weight", 4, DType::F32)
            .output_tensor("y", 4, DType::F32)
            .config(ConvTranspose2dConfig::new(
                [2, 2],
                [1, 1],
                [1, 1],
                [0, 0],
                [0, 0],
                1,
                AutoPad::NotSet,
                None,
            ))
            .build();
        let device = Device::default();
        let mut env = Env::new();
        env.insert(
            "x".into(),
            Value::from_tensor_data(TensorData::new(vec![2.0_f32], [1, 1, 1, 1]), 4, &device)
                .unwrap(),
        );
        env.insert(
            "weight".into(),
            Value::from_tensor_data(TensorData::new(vec![1.0_f32; 4], [1, 1, 2, 2]), 4, &device)
                .unwrap(),
        );

        let output = conv_transpose2d(&node, &env, &device)
            .unwrap()
            .pop()
            .unwrap()
            .into_tensor()
            .unwrap()
            .into_data()
            .iter::<f32>()
            .collect::<Vec<_>>();

        assert_eq!(output, [2.0; 4]);
    }

    #[test]
    fn transposed_convolution_expands_three_dimensions() {
        let node = ConvTranspose3dNodeBuilder::new("conv_transpose")
            .input_tensor("x", 5, DType::F32)
            .input_tensor("weight", 5, DType::F32)
            .output_tensor("y", 5, DType::F32)
            .config(ConvTranspose3dConfig::new(
                [2, 2, 2],
                [1, 1, 1],
                [1, 1, 1],
                [0, 0, 0],
                [0, 0, 0],
                1,
                AutoPad::NotSet,
                None,
            ))
            .build();
        let device = Device::default();
        let mut env = Env::new();
        env.insert(
            "x".into(),
            Value::from_tensor_data(TensorData::new(vec![2.0_f32], [1, 1, 1, 1, 1]), 5, &device)
                .unwrap(),
        );
        env.insert(
            "weight".into(),
            Value::from_tensor_data(
                TensorData::new(vec![1.0_f32; 8], [1, 1, 2, 2, 2]),
                5,
                &device,
            )
            .unwrap(),
        );

        let output = conv_transpose3d(&node, &env, &device)
            .unwrap()
            .pop()
            .unwrap()
            .into_tensor()
            .unwrap()
            .into_data()
            .iter::<f32>()
            .collect::<Vec<_>>();

        assert_eq!(output, [2.0; 8]);
    }
}

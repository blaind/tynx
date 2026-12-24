//! ONNX If, Loop, and Scan execution.

use burn::tensor::{DType, Device, Slice};
use onnx_ir::{
    ir::{ArgType, Argument, Node, OnnxGraph},
    node::{if_node::IfNode, loop_node::LoopNode, scan_node::ScanNode},
};

use super::{Env, cast::cast_value, resolve, results, shape};
use crate::{
    DynBool, DynInt, DynTensor, Result, Scalar, TynxError, Value, host,
    initializer::is_env_key,
    session::{BodyValues, run_graph},
    workspace::{Room, RoomScope, Workspace, check_result, check_results, value_bytes},
};

pub(super) async fn if_node(
    node: &IfNode,
    env: &Env,
    device: &Device,
    bodies: Option<&BodyValues>,
    workspace: Option<&Workspace>,
) -> Result<Vec<Value>> {
    let condition =
        host::step(|| condition(resolve::setting(env, &node.name, &node.inputs, 0, device)?))
            .await?;
    let branch = if condition {
        &node.config.then_branch
    } else {
        &node.config.else_branch
    };
    let mut branch_env = body_env(env);
    bind_scope(
        env,
        &mut branch_env,
        &node.inputs,
        1,
        &node.config.scope_ref_names,
        device,
    )?;
    let workspace = workspace.map(|outer| outer.of_body(0));
    run_graph(branch, &mut branch_env, device, bodies, workspace).await?;
    graph_outputs(branch, &branch_env)
}

pub(super) async fn loop_node(
    node: &LoopNode,
    env: &Env,
    device: &Device,
    bodies: Option<&BodyValues>,
    workspace: Option<&Workspace>,
) -> Result<Vec<Value>> {
    let body = &node.config.body;
    if body.inputs.len() < 2 {
        return Err(TynxError::Shape(
            "Loop body requires iteration and condition inputs".to_string(),
        ));
    }
    let carried_count = body.inputs.len() - 2;
    if body.outputs.len() < carried_count + 1 {
        return Err(TynxError::Shape(
            "Loop body has too few outputs for its carried values".to_string(),
        ));
    }
    let scan_count = body.outputs.len() - carried_count - 1;
    let max_trip = host::step(|| optional_i64(env, &node.name, &node.inputs, 0, device)).await?;
    let mut keep_going = match node.inputs.get(1).filter(|input| !input.is_optional()) {
        Some(_) => {
            host::step(|| condition(resolve::setting(env, &node.name, &node.inputs, 1, device)?))
                .await?
        }
        None => true,
    };
    let mut carried = (0..carried_count)
        .map(|index| resolve::at(env, &node.name, &node.inputs, index + 2, device))
        .collect::<Result<Vec<_>>>()?;
    let mut scans = vec![Vec::new(); scan_count];
    let mut iteration = 0_i64;
    // The first iteration gets values of the graph around it, which count there.
    let mut carried_bytes = 0;
    let mut collected_bytes = 0;

    while keep_going && max_trip.is_none_or(|limit| iteration < limit) {
        if iteration >= 1_000_000 {
            return Err(TynxError::Shape(
                "Loop exceeded the runtime limit of 1000000 iterations".to_string(),
            ));
        }
        let mut inner_env = body_env(env);
        bind_scope(
            env,
            &mut inner_env,
            &node.inputs,
            2 + carried_count,
            &node.config.scope_ref_names,
            device,
        )?;
        inner_env.insert(
            body.inputs[0].name.clone(),
            Value::Scalar(Scalar::I64(iteration)),
        );
        inner_env.insert(
            body.inputs[1].name.clone(),
            Value::Scalar(Scalar::Bool(keep_going)),
        );
        for (input, value) in body.inputs[2..].iter().zip(&carried) {
            inner_env.insert(input.name.clone(), value.clone());
        }
        let inside = workspace.map(|outer| outer.of_body(carried_bytes + collected_bytes));
        run_graph(body, &mut inner_env, device, bodies, inside).await?;

        keep_going = host::step(|| condition(output(&inner_env, &body.outputs[0])?)).await?;
        for (index, value) in carried.iter_mut().enumerate() {
            *value = output(&inner_env, &body.outputs[index + 1])?;
        }
        for (index, values) in scans.iter_mut().enumerate() {
            values.push(output(
                &inner_env,
                &body.outputs[1 + carried_count + index],
            )?);
        }
        if workspace.is_some() {
            carried_bytes = held_bytes(&carried);
            collected_bytes += last_bytes(&scans);
        }
        iteration += 1;
    }

    let mut values = carried;
    let stacks = scans
        .into_iter()
        .zip(&body.outputs[1 + carried_count..])
        .map(|(scan, element)| Stack::new(scan, 0, element))
        .collect::<Result<Vec<_>>>()?;
    let room = workspace.map(|outer| outer.room().without(carried_bytes));
    values.extend(stack_all(stacks, room, device)?);
    Ok(values)
}

pub(super) async fn scan(
    node: &ScanNode,
    env: &Env,
    device: &Device,
    bodies: Option<&BodyValues>,
    workspace: Option<&Workspace>,
) -> Result<Vec<Value>> {
    let config = &node.config;
    let body = &config.body;
    let scan_input_count = usize::try_from(config.num_scan_inputs)
        .map_err(|_| TynxError::Shape("Scan num_scan_inputs must be non-negative".to_string()))?;
    if body.inputs.len() < scan_input_count {
        return Err(TynxError::Shape(
            "Scan body has fewer inputs than num_scan_inputs".to_string(),
        ));
    }
    let state_count = body.inputs.len() - scan_input_count;
    let leading = node
        .inputs
        .len()
        .saturating_sub(state_count + scan_input_count + config.scope_ref_names.len());
    if leading > 1 {
        return Err(TynxError::UnsupportedOp(
            "Scan has an unsupported leading-input layout".to_string(),
        ));
    }

    let state = (0..state_count)
        .map(|index| resolve::at(env, &node.name, &node.inputs, leading + index, device))
        .collect::<Result<Vec<_>>>()?;
    let sequences = (0..scan_input_count)
        .map(|index| {
            resolve::at(
                env,
                &node.name,
                &node.inputs,
                leading + state_count + index,
                device,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    if leading == 0 {
        return scan_core(
            node,
            env,
            state,
            sequences,
            state_count,
            leading,
            device,
            bodies,
            workspace,
        )
        .await;
    }

    let batch = sequences
        .first()
        .or(state.first())
        .and_then(|value| shape::value_dims(value).first().copied())
        .ok_or_else(|| {
            TynxError::Shape("Scan has no batched state or sequence input".to_string())
        })?;
    let mut batched_outputs = vec![Vec::new(); body.outputs.len()];
    let mut collected_bytes = 0;
    for batch_index in 0..batch {
        let room = workspace.map(|outer| outer.room().without(collected_bytes));
        let batch_state = host::step(|| {
            let _room = RoomScope::enter(room);
            state
                .iter()
                .map(|value| scan_element(value, 0, batch_index, device))
                .collect::<Result<Vec<_>>>()
        })
        .await?;
        let state_bytes = held_bytes(&batch_state);
        let batch_sequences = host::step(|| {
            let _room = RoomScope::enter(room.map(|room| room.without(state_bytes)));
            sequences
                .iter()
                .map(|value| scan_element(value, 0, batch_index, device))
                .collect::<Result<Vec<_>>>()
        })
        .await?;
        let batch_bytes = state_bytes + held_bytes(&batch_sequences);
        let batch_workspace = workspace.map(|outer| outer.of_body(collected_bytes + batch_bytes));
        let outputs = scan_core(
            node,
            env,
            batch_state,
            batch_sequences,
            state_count,
            leading,
            device,
            bodies,
            batch_workspace.as_ref(),
        )
        .await?;
        collected_bytes += held_bytes(&outputs);
        for (values, value) in batched_outputs.iter_mut().zip(outputs) {
            values.push(value);
        }
    }
    let stacks = batched_outputs
        .into_iter()
        .zip(&body.outputs)
        .map(|(values, element)| Stack::new(values, 0, element))
        .collect::<Result<Vec<_>>>()?;
    stack_all(stacks, workspace.map(Workspace::room), device)
}

#[allow(clippy::too_many_arguments)]
async fn scan_core(
    node: &ScanNode,
    env: &Env,
    mut state: Vec<Value>,
    sequences: Vec<Value>,
    state_count: usize,
    leading: usize,
    device: &Device,
    bodies: Option<&BodyValues>,
    workspace: Option<&Workspace>,
) -> Result<Vec<Value>> {
    let config = &node.config;
    let body = &config.body;
    let scan_output_count = body.outputs.len().saturating_sub(state_count);
    let mut outputs = vec![Vec::new(); scan_output_count];
    let mut axes = Vec::with_capacity(sequences.len());
    for (index, sequence) in sequences.iter().enumerate() {
        axes.push(normalize_axis(
            config.scan_input_axes.get(index).copied().unwrap_or(0),
            shape::value_dims(sequence).len(),
        )?);
    }
    let iterations = sequences
        .first()
        .map(|sequence| shape::value_dims(sequence)[axes[0]])
        .unwrap_or(0);
    for (sequence, axis) in sequences.iter().zip(&axes) {
        if shape::value_dims(sequence)[*axis] != iterations {
            return Err(TynxError::Shape(
                "Scan inputs have different sequence lengths".to_string(),
            ));
        }
    }

    // The first iteration gets values of the graph around it, which count there.
    let mut state_bytes = 0;
    let mut collected_bytes = 0;
    for iteration in 0..iterations {
        let mut inside = workspace.map(|outer| outer.of_body(state_bytes + collected_bytes));
        let mut inner_env = body_env(env);
        bind_scope(
            env,
            &mut inner_env,
            &node.inputs,
            leading + state_count + sequences.len(),
            &config.scope_ref_names,
            device,
        )?;
        for (input, value) in body.inputs.iter().take(state_count).zip(&state) {
            inner_env.insert(input.name.clone(), value.clone());
        }
        for (index, sequence) in sequences.iter().enumerate() {
            let sequence_index = if config.scan_input_directions.get(index) == Some(&1) {
                iterations - iteration - 1
            } else {
                iteration
            };
            let room = inside.as_ref().map(Workspace::room);
            let element = host::step(|| {
                let _room = RoomScope::enter(room);
                scan_element(sequence, axes[index], sequence_index, device)
            })
            .await?;
            let name = &body.inputs[state_count + index].name;
            if let Some(inside) = &mut inside {
                inside.insert(name, &element);
            }
            inner_env.insert(name.clone(), element);
        }
        run_graph(body, &mut inner_env, device, bodies, inside).await?;
        for (index, value) in state.iter_mut().enumerate() {
            *value = output(&inner_env, &body.outputs[index])?;
        }
        for (index, values) in outputs.iter_mut().enumerate() {
            values.push(output(&inner_env, &body.outputs[state_count + index])?);
        }
        if workspace.is_some() {
            state_bytes = held_bytes(&state);
            collected_bytes += last_bytes(&outputs);
        }
    }

    let mut values = state;
    let mut stacks = Vec::with_capacity(scan_output_count);
    let scan_elements = &body.outputs[state_count..];
    for (index, (mut scan_values, element)) in outputs.into_iter().zip(scan_elements).enumerate() {
        if config.scan_output_directions.get(index) == Some(&1) {
            scan_values.reverse();
        }
        let output_rank = scan_values
            .first()
            .map(|value| shape::value_dims(value).len() + 1)
            .unwrap_or(1);
        let axis = normalize_axis(
            config.scan_output_axes.get(index).copied().unwrap_or(0),
            output_rank,
        )?;
        stacks.push(Stack::new(scan_values, axis, element)?);
    }
    let room = workspace.map(|outer| outer.room().without(state_bytes));
    values.extend(stack_all(stacks, room, device)?);
    Ok(values)
}

/// The bodies that a node may run.
pub(crate) fn bodies(node: &Node) -> Vec<&OnnxGraph> {
    match node {
        Node::If(node) => vec![&node.config.then_branch, &node.config.else_branch],
        Node::Loop(node) => vec![&node.config.body],
        Node::Scan(node) => vec![&node.config.body],
        _ => Vec::new(),
    }
}

/// The values around a body, as it sees them.
///
/// Every graph numbers its embedded values from zero, so those of the outer graph stay outside.
/// The body gets the ones it refers to under their names, see [`bind_scope`].
fn body_env(outer: &Env) -> Env {
    outer
        .iter()
        .filter(|(name, _)| !is_env_key(name))
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect()
}

fn bind_scope(
    outer: &Env,
    inner: &mut Env,
    inputs: &[Argument],
    offset: usize,
    names: &[String],
    device: &Device,
) -> Result<()> {
    for (index, name) in names.iter().enumerate() {
        if let Some(input) = inputs.get(offset + index)
            && let Ok(value) = resolve::unmoved(outer, input, offset + index, device)
        {
            inner.insert(name.clone(), value);
        }
    }
    Ok(())
}

fn optional_i64(
    env: &Env,
    node_name: &str,
    inputs: &[Argument],
    index: usize,
    device: &Device,
) -> Result<Option<i64>> {
    if inputs.get(index).is_none_or(Argument::is_optional) {
        return Ok(None);
    }
    let value = resolve::setting(env, node_name, inputs, index, device)?;
    let value = match value {
        Value::Scalar(Scalar::I64(value)) => value,
        Value::Scalar(Scalar::U64(value)) => i64::try_from(value)
            .map_err(|_| TynxError::Shape("Loop trip count exceeds i64".to_string()))?,
        Value::Int(value) => value
            .read()?
            .iter::<i64>()
            .next()
            .ok_or_else(|| TynxError::Shape("Loop trip count is empty".to_string()))?,
        other => {
            return Err(TynxError::TypeMismatch(format!(
                "Loop trip count must be an integer scalar, got {other:?}"
            )));
        }
    };
    Ok(Some(value.max(0)))
}

fn condition(value: Value) -> Result<bool> {
    match value {
        Value::Scalar(Scalar::Bool(value)) => Ok(value),
        Value::Bool(value) => value
            .read()?
            .iter::<bool>()
            .next()
            .ok_or_else(|| TynxError::Shape("condition tensor is empty".to_string())),
        Value::Scalar(value) => Ok(value.as_f64() != 0.0),
        Value::Int(value) => Ok(value.read()?.iter::<i64>().next().is_some_and(|v| v != 0)),
        Value::Tensor(value) => Ok(value.read()?.iter::<f64>().next().is_some_and(|v| v != 0.0)),
        Value::Shape(value) => Ok(value.first().is_some_and(|value| *value != 0)),
    }
}

fn graph_outputs(graph: &OnnxGraph, env: &Env) -> Result<Vec<Value>> {
    graph
        .outputs
        .iter()
        .map(|argument| output(env, argument))
        .collect()
}

fn output(env: &Env, argument: &Argument) -> Result<Value> {
    env.get(&argument.name)
        .cloned()
        .ok_or_else(|| TynxError::MissingValue(argument.name.clone()))
}

fn held_bytes(values: &[Value]) -> u64 {
    values.iter().map(value_bytes).sum()
}

fn last_bytes(collected: &[Vec<Value>]) -> u64 {
    let last = collected.iter().filter_map(|values| values.last());
    last.map(value_bytes).sum()
}

fn scan_element(value: &Value, axis: usize, index: usize, device: &Device) -> Result<Value> {
    let mut dims = shape::value_dims(value);
    let mut slices = vec![Slice::full(); dims.len()];
    dims.remove(axis);
    check_result(&dims, results::element_type(value), device)?;
    let start = isize::try_from(index)
        .map_err(|_| TynxError::Shape("Scan index exceeds isize".to_string()))?;
    let end = start
        .checked_add(1)
        .ok_or_else(|| TynxError::Shape("Scan index overflow".to_string()))?;
    slices[axis] = Slice::new(start, Some(end), 1);
    let sliced = match value.clone() {
        Value::Tensor(value) => Value::Tensor(value.slice(&slices)),
        Value::Int(value) => Value::Int(value.slice(&slices)),
        Value::Bool(value) => Value::Bool(value.slice(&slices)),
        other => {
            return Err(TynxError::TypeMismatch(format!(
                "Scan input must be a tensor, got {other:?}"
            )));
        }
    };
    shape::reshape_value(sliced, dims, device)
}

/// The values of all iterations for one output of a control-flow node.
struct Stack {
    values: Vec<Value>,
    axis: usize,
    dims: Vec<usize>,
    dtype: DType,
}

impl Stack {
    /// Stack `values` along `axis`; `element` is the body output that produced them.
    fn new(values: Vec<Value>, axis: usize, element: &Argument) -> Result<Self> {
        let Some(first) = values.first() else {
            return Err(TynxError::Shape(
                "cannot materialize an empty control-flow scan output".to_string(),
            ));
        };
        let mut dims = shape::value_dims(first);
        if axis > dims.len() {
            return Err(TynxError::Shape(format!(
                "scan output axis {axis} exceeds rank {}",
                dims.len() + 1
            )));
        }
        dims.insert(axis, values.len());
        let dtype = match (first, &element.ty) {
            // Scalars do not keep their element type, so restore the declared one.
            (Value::Scalar(_), ty) if !matches!(ty, ArgType::Shape(_)) => ty.elem_type(),
            (value, _) => results::element_type(value),
        };
        Ok(Self {
            values,
            axis,
            dims,
            dtype,
        })
    }

    fn into_value(self, device: &Device) -> Result<Value> {
        let scalars = matches!(self.values.first(), Some(Value::Scalar(_)));
        let expanded = self
            .values
            .into_iter()
            .map(|value| {
                let value = value.on_device(device)?.ok_or_else(|| {
                    TynxError::Shape("a scan output is on another device".to_string())
                })?;
                let mut dims = shape::value_dims(&value);
                if self.axis > dims.len() {
                    return Err(TynxError::Shape(format!(
                        "scan output axis {} exceeds rank {}",
                        self.axis,
                        dims.len() + 1
                    )));
                }
                dims.insert(self.axis, 1);
                shape::reshape_value(value, dims, device)
            })
            .collect::<Result<Vec<_>>>()?;
        let stacked = concat(expanded, self.axis)?;
        if scalars {
            cast_value(stacked, self.dtype, device)
        } else {
            Ok(stacked)
        }
    }
}

/// Build all stacks if they fit into `room`. The values that they are made of go away with that.
fn stack_all(stacks: Vec<Stack>, room: Option<Room>, device: &Device) -> Result<Vec<Value>> {
    let _room = RoomScope::enter(room);
    let sizes = stacks
        .iter()
        .map(|stack| (stack.dims.as_slice(), stack.dtype))
        .collect::<Vec<_>>();
    check_results(&sizes, device)?;
    stacks
        .into_iter()
        .map(|stack| stack.into_value(device))
        .collect()
}

fn concat(values: Vec<Value>, axis: usize) -> Result<Value> {
    match values.first() {
        Some(Value::Tensor(_)) => values
            .into_iter()
            .map(Value::into_tensor)
            .collect::<Result<Vec<DynTensor>>>()
            .and_then(|values| DynTensor::concat(values, axis))
            .map(Value::Tensor),
        Some(Value::Int(_)) => values
            .into_iter()
            .map(Value::into_int)
            .collect::<Result<Vec<DynInt>>>()
            .and_then(|values| DynInt::concat(values, axis))
            .map(Value::Int),
        Some(Value::Bool(_)) => values
            .into_iter()
            .map(Value::into_bool)
            .collect::<Result<Vec<DynBool>>>()
            .and_then(|values| DynBool::concat(values, axis))
            .map(Value::Bool),
        _ => Err(TynxError::TypeMismatch(
            "scan outputs must have one consistent tensor type".to_string(),
        )),
    }
}

fn normalize_axis(axis: i64, rank: usize) -> Result<usize> {
    let rank_i64 =
        i64::try_from(rank).map_err(|_| TynxError::Shape("tensor rank exceeds i64".to_string()))?;
    let axis = if axis < 0 { axis + rank_i64 } else { axis };
    if !(0..rank_i64).contains(&axis) {
        return Err(TynxError::Shape(format!(
            "control-flow scan axis {axis} is outside rank {rank}"
        )));
    }
    Ok(axis as usize)
}

#[cfg(test)]
mod tests {
    use burn::tensor::{DType, TensorData};
    use onnx_ir::ir::TensorType;

    use super::*;

    #[test]
    fn reads_boolean_scalar_and_tensor_conditions() {
        let device = Device::default();
        assert!(condition(Value::Scalar(Scalar::Bool(true))).unwrap());
        assert!(
            !condition(
                Value::from_tensor_data(TensorData::new(vec![false], [1]), 1, &device).unwrap()
            )
            .unwrap()
        );
    }

    #[test]
    fn stacks_scan_values_on_a_new_axis() {
        let device = Device::default();
        let values = [1.0_f32, 2.0]
            .into_iter()
            .map(|value| {
                Value::from_tensor_data(TensorData::new(vec![value], [1]), 1, &device).unwrap()
            })
            .collect();

        let element = Argument::new(
            "scan_out",
            ArgType::Tensor(TensorType::new(DType::F32, 1, None)),
        );

        let output = Stack::new(values, 0, &element)
            .and_then(|stack| stack.into_value(&device))
            .unwrap()
            .into_tensor()
            .unwrap();

        assert_eq!(output.dims(), [2, 1]);
        assert_eq!(
            output.into_data().iter::<f32>().collect::<Vec<_>>(),
            [1.0, 2.0]
        );
    }

    #[test]
    fn stacks_scalars_with_the_declared_element_type() {
        let device = Device::default();
        let values = vec![
            Value::Scalar(Scalar::F64(1.0)),
            Value::Scalar(Scalar::F64(3.0)),
        ];
        let element = Argument::new("scan_out", ArgType::ScalarNative(DType::F32));

        let output = Stack::new(values, 0, &element)
            .and_then(|stack| stack.into_value(&device))
            .unwrap()
            .into_tensor()
            .unwrap();

        assert_eq!(output.dims(), [2]);
        assert_eq!(output.dtype(), DType::F32);
        assert_eq!(
            output.into_data().iter::<f32>().collect::<Vec<_>>(),
            [1.0, 3.0]
        );
    }
}

//! Resolution of runtime and embedded ONNX inputs.

use burn::tensor::{DType, Device};
use onnx_ir::ir::{ArgType, Argument};

use super::Env;
use crate::{
    InitializerId, Result, TynxError, Value, device::host_device, initializer::env_key,
    tensor::stored_dtype,
};

pub(super) fn first(
    env: &Env,
    node_name: &str,
    inputs: &[Argument],
    device: &Device,
) -> Result<Value> {
    at(env, node_name, inputs, 0, device)
}

pub(super) fn at(
    env: &Env,
    node_name: &str,
    inputs: &[Argument],
    index: usize,
    device: &Device,
) -> Result<Value> {
    let argument = inputs.get(index).ok_or_else(|| {
        TynxError::Shape(format!("node '{node_name}' has no input at index {index}"))
    })?;

    input_at(env, argument, index, device)
}

pub(super) fn input_at(
    env: &Env,
    argument: &Argument,
    input_index: usize,
    device: &Device,
) -> Result<Value> {
    input_impl(env, argument, input_index, device)
}

/// Resolve a setting that the operator reads on the host.
///
/// If the host knows it, because it is embedded in the model or was computed there, it does not
/// take the way over the device and back.
pub(super) fn setting(
    env: &Env,
    node_name: &str,
    inputs: &[Argument],
    index: usize,
    device: &Device,
) -> Result<Value> {
    let argument = inputs.get(index).ok_or_else(|| {
        TynxError::Shape(format!("node '{node_name}' has no input at index {index}"))
    })?;
    // The environment may hold an embedded value too, but as a tensor of the device.
    let embedded = InitializerId::from_argument(argument, 0, index).and_then(|_| argument.value());
    match (embedded, env.get(&argument.name), host_device()) {
        (Some(data), _, Some(host)) => materialize(argument, data, &host),
        (_, Some(value), _) => Ok(value.clone()),
        _ => input_at(env, argument, index, device),
    }
}

/// The value of an input, wherever it is, if the environment has it.
pub(super) fn present<'a>(
    env: &'a Env,
    argument: &Argument,
    input_index: usize,
) -> Option<&'a Value> {
    env.get(&argument.name).or_else(|| {
        let id = InitializerId::from_argument(argument, 0, input_index)?;
        env.get(&env_key(&id))
    })
}

/// Resolve a value for another graph, which stays on the host if it is there.
pub(super) fn unmoved(
    env: &Env,
    argument: &Argument,
    input_index: usize,
    device: &Device,
) -> Result<Value> {
    match env.get(&argument.name) {
        Some(value) => Ok(value.clone()),
        None => input_at(env, argument, input_index, device),
    }
}

fn input_impl(
    env: &Env,
    argument: &Argument,
    input_index: usize,
    device: &Device,
) -> Result<Value> {
    if let Some(value) = present(env, argument, input_index)
        && let Some(value) = value.clone().on_device(device)?
    {
        return Ok(value);
    }
    if let Some(data) = argument.value() {
        return materialize(argument, data, device);
    }

    let name = if argument.name.is_empty() {
        "<static/absent>"
    } else {
        &argument.name
    };
    Err(TynxError::MissingValue(name.to_string()))
}

pub(crate) fn materialize(
    argument: &Argument,
    data: burn::tensor::TensorData,
    device: &Device,
) -> Result<Value> {
    if matches!(argument.ty, ArgType::Shape(_)) {
        return Ok(Value::Shape(data.iter::<i64>().collect()));
    }
    let rank = data.rank();
    // Exporters write an open end of a slice as the largest i64. Such a list stays on the host if
    // the device has only 32 bits for it.
    if rank == 1
        && data.dtype() == DType::I64
        && stored_dtype(DType::I64, device) != DType::I64
        && data
            .iter::<i64>()
            .any(|value| i32::try_from(value).is_err())
    {
        return Ok(Value::Shape(data.iter::<i64>().collect()));
    }
    Value::from_tensor_data(data, rank, device)
}

#[cfg(test)]
mod tests {
    use onnx_ir::ArgType;

    use super::*;
    use crate::Scalar;

    #[test]
    fn reports_a_missing_runtime_input() {
        let argument = Argument::new("missing", ArgType::ScalarNative(DType::I64));

        let error = input_at(&Env::new(), &argument, 0, &Device::default()).unwrap_err();

        assert_eq!(error, TynxError::MissingValue("missing".to_string()));
    }

    #[test]
    fn materializes_a_static_input() {
        let argument = Argument::from_const_i64("constant", 42);

        let value = input_at(&Env::new(), &argument, 0, &Device::default()).unwrap();

        assert!(matches!(value, Value::Scalar(Scalar::I64(42))));
    }
}

//! Linear quantization operator execution.

use burn::tensor::{DType, Device};
use onnx_ir::node::{
    dequantize_linear::DequantizeLinearNode, qlinear_matmul::QLinearMatMulNode,
    quantize_linear::QuantizeLinearNode,
};

use super::{Env, matrix, resolve, shape};
use crate::{
    DynInt, DynTensor, Result, TynxError, Value,
    tensor::{broadcast_shape, ensure_dtype_supported},
    workspace::check_result,
};

pub(super) fn dequantize_linear(
    node: &DequantizeLinearNode,
    env: &Env,
    device: &Device,
) -> Result<Vec<Value>> {
    let input = resolve::at(env, &node.name, &node.inputs, 0, device)?.into_int()?;
    let scale = resolve::at(env, &node.name, &node.inputs, 1, device)?;
    let zero = optional_input(&node.name, &node.inputs, 2, env, device)?;
    let dtype = node.outputs[0].ty.elem_type();
    let axis = node.config.axis;
    check_scaled(
        &input.dims(),
        [Some(&scale), zero.as_ref()],
        axis,
        dtype,
        device,
    )?;
    Ok(vec![Value::Tensor(dequantize(
        input,
        scale,
        zero,
        node.config.axis,
        dtype,
    )?)])
}

pub(super) fn quantize_linear(
    node: &QuantizeLinearNode,
    env: &Env,
    device: &Device,
) -> Result<Vec<Value>> {
    let input = resolve::at(env, &node.name, &node.inputs, 0, device)?.into_tensor()?;
    let scale = resolve::at(env, &node.name, &node.inputs, 1, device)?;
    let zero = optional_input(&node.name, &node.inputs, 2, env, device)?;
    let dtype = node.outputs[0].ty.elem_type();
    let axis = node.config.axis;
    check_scaled(
        &input.dims(),
        [Some(&scale), zero.as_ref()],
        axis,
        dtype,
        device,
    )?;
    Ok(vec![Value::Int(quantize(
        input,
        scale,
        zero,
        node.config.axis,
        dtype,
    )?)])
}

pub(super) fn qlinear_matmul(
    node: &QLinearMatMulNode,
    env: &Env,
    device: &Device,
) -> Result<Vec<Value>> {
    let a = resolve::at(env, &node.name, &node.inputs, 0, device)?.into_int()?;
    let b = resolve::at(env, &node.name, &node.inputs, 3, device)?.into_int()?;
    if let Some(dims) = matrix::product_dims(&a.dims(), &b.dims()) {
        check_result(&dims, node.outputs[0].ty.elem_type(), device)?;
    }
    let a = dequantize(
        a,
        resolve::at(env, &node.name, &node.inputs, 1, device)?,
        Some(resolve::at(env, &node.name, &node.inputs, 2, device)?),
        None,
        DType::F32,
    )?;
    let b = dequantize(
        b,
        resolve::at(env, &node.name, &node.inputs, 4, device)?,
        Some(resolve::at(env, &node.name, &node.inputs, 5, device)?),
        None,
        DType::F32,
    )?;
    let product =
        matrix::matmul_values(Value::Tensor(a), Value::Tensor(b), device)?.into_tensor()?;
    let output = quantize(
        product,
        resolve::at(env, &node.name, &node.inputs, 6, device)?,
        Some(resolve::at(env, &node.name, &node.inputs, 7, device)?),
        None,
        node.outputs[0].ty.elem_type(),
    )?;

    Ok(vec![Value::Int(output)])
}

/// Refuse a result that does not fit into the run: the input, broadcast to its parameters.
///
/// Parameters that do not fit the input are left to the operator.
fn check_scaled(
    input: &[usize],
    parameters: [Option<&Value>; 2],
    axis: Option<i64>,
    dtype: DType,
    device: &Device,
) -> Result<()> {
    let mut dims = input.to_vec();
    for parameter in parameters.into_iter().flatten() {
        let mut parameter = shape::value_dims(parameter);
        if let [length] = parameter[..]
            && input.len() > 1
        {
            parameter = vec![1; input.len()];
            parameter[normalize_axis(axis.unwrap_or(1), input.len())?] = length;
        }
        match broadcast_shape(&dims, &parameter) {
            Ok(shape) => dims = shape,
            Err(_) => return Ok(()),
        }
    }
    check_result(&dims, dtype, device)
}

fn dequantize(
    input: DynInt,
    scale: Value,
    zero: Option<Value>,
    axis: Option<i64>,
    dtype: DType,
) -> Result<DynTensor> {
    let rank = input.rank();
    let mut output = input.to_float(dtype);
    if let Some(zero) = zero {
        output = match zero {
            Value::Scalar(zero) => output.sub_scalar(zero.as_f64()),
            Value::Int(zero) => {
                let zero = reshape_parameter(zero.to_float(dtype), rank, axis)?;
                output.sub_broadcast(zero)?
            }
            other => return Err(quantization_type_error("zero point", &other)),
        };
    }

    match scale {
        Value::Scalar(scale) => Ok(output.mul_scalar(scale.as_f64())),
        Value::Tensor(scale) => {
            let scale = reshape_parameter(scale.cast(dtype), rank, axis)?;
            output.mul_broadcast(scale)
        }
        other => Err(quantization_type_error("scale", &other)),
    }
}

fn quantize(
    input: DynTensor,
    scale: Value,
    zero: Option<Value>,
    axis: Option<i64>,
    dtype: DType,
) -> Result<DynInt> {
    ensure_dtype_supported(dtype, &input.device())?;
    let rank = input.rank();
    let calculation_dtype = input.dtype();
    let mut output = match scale {
        Value::Scalar(scale) => input.div_scalar(scale.as_f64()),
        Value::Tensor(scale) => {
            let scale = reshape_parameter(scale.cast(calculation_dtype), rank, axis)?;
            input.div_broadcast(scale)?
        }
        other => return Err(quantization_type_error("scale", &other)),
    }
    .round();

    if let Some(zero) = zero {
        output = match zero {
            Value::Scalar(zero) => output.add_scalar(zero.as_f64()),
            Value::Int(zero) => {
                let zero = reshape_parameter(zero.to_float(calculation_dtype), rank, axis)?;
                output.add_broadcast(zero)?
            }
            other => return Err(quantization_type_error("zero point", &other)),
        };
    }

    let (min, max) = quantized_range(dtype)?;
    Ok(output.clip(Some(min), Some(max)).to_int(dtype))
}

fn reshape_parameter(
    parameter: DynTensor,
    input_rank: usize,
    axis: Option<i64>,
) -> Result<DynTensor> {
    shape::check_not_empty("quantization", &parameter.dims())?;
    if parameter.rank() != 1 || input_rank == 1 {
        return Ok(parameter);
    }
    let axis = normalize_axis(axis.unwrap_or(1), input_rank)?;
    let mut dims = vec![1; input_rank];
    dims[axis] = parameter.dims()[0];
    parameter.reshape(dims)
}

fn normalize_axis(axis: i64, rank: usize) -> Result<usize> {
    let rank_i64 = rank as i64;
    let axis = if axis < 0 { axis + rank_i64 } else { axis };
    if !(0..rank_i64).contains(&axis) {
        return Err(TynxError::Shape(format!(
            "quantization axis {axis} is out of range for rank {rank}"
        )));
    }
    Ok(axis as usize)
}

fn quantized_range(dtype: DType) -> Result<(f64, f64)> {
    match dtype {
        DType::U8 => Ok((u8::MIN as f64, u8::MAX as f64)),
        DType::I8 => Ok((i8::MIN as f64, i8::MAX as f64)),
        DType::U16 => Ok((u16::MIN as f64, u16::MAX as f64)),
        DType::I16 => Ok((i16::MIN as f64, i16::MAX as f64)),
        _ => Err(TynxError::TypeMismatch(format!(
            "unsupported quantized output dtype {dtype:?}"
        ))),
    }
}

fn optional_input(
    node_name: &str,
    inputs: &[onnx_ir::Argument],
    index: usize,
    env: &Env,
    device: &Device,
) -> Result<Option<Value>> {
    if !inputs.get(index).is_some_and(|input| !input.is_optional()) {
        return Ok(None);
    }
    resolve::at(env, node_name, inputs, index, device).map(Some)
}

fn quantization_type_error(name: &str, value: &Value) -> TynxError {
    TynxError::TypeMismatch(format!(
        "quantization {name} has unsupported value {value:?}"
    ))
}

#[cfg(test)]
mod tests {
    use burn::tensor::TensorData;
    use onnx_ir::node::qlinear_matmul::QLinearMatMulNodeBuilder;

    use super::*;
    use crate::{
        Scalar,
        tensor::device_support::{assert_unsupported_dtype, test_devices},
    };

    #[test]
    fn quantizes_with_ties_to_even_and_saturation() {
        for device in test_devices() {
            let input = DynTensor::from_data(
                TensorData::new(vec![-1000.0_f32, 0.5, 1.5, 1000.0], [4]),
                1,
                &device,
            )
            .unwrap();

            let output = quantize(
                input,
                Value::Scalar(Scalar::F64(1.0)),
                None,
                None,
                DType::U8,
            );
            if !device.supports_dtype(DType::U8) {
                assert_unsupported_dtype(output.unwrap_err(), DType::U8);
                continue;
            }
            let output = output.unwrap();

            assert_eq!(output.dtype(), DType::U8);
            assert_eq!(
                output.into_data().iter::<u64>().collect::<Vec<_>>(),
                [0, 0, 2, 255]
            );
        }
    }

    #[test]
    fn rounds_before_adding_the_zero_point() {
        for device in test_devices() {
            let input =
                DynTensor::from_data(TensorData::new(vec![0.5_f32], [1]), 1, &device).unwrap();

            let output = quantize(
                input,
                Value::Scalar(Scalar::F64((5.0_f32 / 255.0_f32) as f64)),
                Some(Value::Scalar(Scalar::U64(153))),
                None,
                DType::U8,
            );
            if !device.supports_dtype(DType::U8) {
                assert_unsupported_dtype(output.unwrap_err(), DType::U8);
                continue;
            }

            assert_eq!(
                output
                    .unwrap()
                    .into_data()
                    .iter::<u64>()
                    .collect::<Vec<_>>(),
                [179]
            );
        }
    }

    #[test]
    fn qlinear_matmul_saturates_the_requantized_product() {
        for device in test_devices() {
            if !device.supports_dtype(DType::I8) {
                let upload = Value::from_tensor_data(
                    TensorData::new(vec![100_i8, -100], [2, 1]),
                    2,
                    &device,
                );
                assert_unsupported_dtype(upload.unwrap_err(), DType::I8);
                continue;
            }
            assert_saturates_the_requantized_product(&device);
        }
    }

    fn assert_saturates_the_requantized_product(device: &Device) {
        let node = QLinearMatMulNodeBuilder::new("qlinear_matmul")
            .input_tensor("a", 2, DType::I8)
            .input_scalar("a_scale", DType::F32)
            .input_scalar("a_zero_point", DType::I8)
            .input_tensor("b", 2, DType::I8)
            .input_scalar("b_scale", DType::F32)
            .input_scalar("b_zero_point", DType::I8)
            .input_scalar("y_scale", DType::F32)
            .input_scalar("y_zero_point", DType::I8)
            .output_tensor("y", 2, DType::I8)
            .build();
        let mut env = Env::new();
        env.insert(
            "a".into(),
            Value::from_tensor_data(TensorData::new(vec![100_i8, -100], [2, 1]), 2, device)
                .unwrap(),
        );
        env.insert(
            "b".into(),
            Value::from_tensor_data(TensorData::new(vec![100_i8, 1], [1, 2]), 2, device).unwrap(),
        );
        for name in ["a_scale", "b_scale", "y_scale"] {
            env.insert(name.into(), Value::Scalar(Scalar::F64(1.0)));
        }
        for name in ["a_zero_point", "b_zero_point", "y_zero_point"] {
            env.insert(name.into(), Value::Scalar(Scalar::I64(0)));
        }

        let output = qlinear_matmul(&node, &env, device)
            .unwrap()
            .pop()
            .unwrap()
            .into_int()
            .unwrap();

        assert_eq!(output.dtype(), DType::I8);
        assert_eq!(
            output.into_data().iter::<i64>().collect::<Vec<_>>(),
            [127, 100, -128, -100]
        );
    }
}

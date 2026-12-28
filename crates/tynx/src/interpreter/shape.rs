//! ONNX shape-changing operator execution.

use std::collections::HashSet;

use burn::tensor::{Device, TensorData};
use onnx_ir::{
    ir::ArgType,
    node::{
        constant_of_shape::{ConstantOfShapeNode, ConstantOfShapeShape},
        flatten::FlattenNode,
        reshape::{ReshapeInput, ReshapeNode},
        shape::ShapeNode,
        size::SizeNode,
        squeeze::{SqueezeInput, SqueezeNode},
        transpose::TransposeNode,
        unsqueeze::{UnsqueezeConfig, UnsqueezeNode},
    },
};

use super::{Env, resolve};
use crate::{
    DynBool, DynInt, DynTensor, Result, Scalar, TynxError, Value, workspace::check_result,
};

pub(super) fn shape_of(node: &ShapeNode, env: &Env, device: &Device) -> Result<Vec<Value>> {
    let input = resolve::first(env, &node.name, &node.inputs, device)?;
    let dims = match &node.inputs[0].ty {
        ArgType::Shape(_) => vec![value_to_i64s(input)?.len() as i64],
        ArgType::ScalarTensor(_) => vec![1],
        ArgType::ScalarNative(_) => {
            return Err(TynxError::TypeMismatch(
                "Shape does not support a native scalar".to_string(),
            ));
        }
        ArgType::Tensor(_) => value_dims(&input)
            .into_iter()
            .map(|dim| {
                i64::try_from(dim).map_err(|_| TynxError::Shape("dimension exceeds i64".into()))
            })
            .collect::<Result<Vec<_>>>()?,
    };
    let end = node.config.end.min(dims.len());
    let start = node.config.start.min(end);
    Ok(vec![Value::Shape(dims[start..end].to_vec())])
}

pub(super) fn size(node: &SizeNode, env: &Env, device: &Device) -> Result<Vec<Value>> {
    let input = resolve::first(env, &node.name, &node.inputs, device)?;
    let count = checked_product(&value_dims(&input))?;
    let count = i64::try_from(count)
        .map_err(|_| TynxError::Shape(format!("Size result {count} exceeds i64")))?;
    Ok(vec![Value::Scalar(Scalar::I64(count))])
}

pub(super) fn constant_of_shape(
    node: &ConstantOfShapeNode,
    env: &Env,
    device: &Device,
) -> Result<Vec<Value>> {
    let raw_shape = match &node.config.shape {
        ConstantOfShapeShape::Static(shape) => shape.clone(),
        ConstantOfShapeShape::Runtime(reference) => value_to_i64s(resolve::setting(
            env,
            &node.name,
            &node.inputs,
            reference.input_index,
            device,
        )?)?,
    };
    let dims = raw_shape
        .into_iter()
        .map(|dim| {
            usize::try_from(dim).map_err(|_| {
                TynxError::Shape(format!(
                    "ConstantOfShape dimension must be non-negative, got {dim}"
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;
    check_output("ConstantOfShape", &dims)?;
    let fill_data = node
        .config
        .value
        .clone()
        .unwrap_or_else(|| TensorData::new(vec![0.0_f32], [1]));
    let dtype = fill_data.dtype();
    let fill = Value::from_tensor_data(fill_data, 0, device)?.into_scalar()?;

    if let Some(ArgType::Shape(size)) = node.outputs.first().map(|output| &output.ty) {
        let value = scalar_to_i64(fill)?;
        return Ok(vec![Value::Shape(vec![value; *size])]);
    }
    if dims.is_empty() {
        return Ok(vec![Value::Scalar(fill)]);
    }

    check_result(&dims, dtype, device)?;
    let output = if dtype.is_float() {
        Value::Tensor(DynTensor::full(&dims, fill.as_f64(), device, dtype)?)
    } else if dtype.is_int() || dtype.is_uint() {
        Value::Int(DynInt::full(&dims, scalar_to_i64(fill)?, device, dtype)?)
    } else if dtype.is_bool() {
        Value::Bool(DynBool::full(&dims, fill.as_f64() != 0.0, device)?)
    } else {
        return Err(TynxError::TypeMismatch(format!(
            "ConstantOfShape dtype {dtype:?} is unsupported"
        )));
    };
    Ok(vec![output])
}

fn scalar_to_i64(value: Scalar) -> Result<i64> {
    match value {
        Scalar::I64(value) => Ok(value),
        Scalar::U64(value) => i64::try_from(value)
            .map_err(|_| TynxError::Shape(format!("constant {value} exceeds i64"))),
        Scalar::F64(value) => Ok(value as i64),
        Scalar::Bool(value) => Ok(i64::from(value)),
    }
}

pub(super) fn reshape(node: &ReshapeNode, env: &Env, device: &Device) -> Result<Vec<Value>> {
    let input = resolve::first(env, &node.name, &node.inputs, device)?;
    let input_dims = value_dims(&input);
    let requested = match &node.config.shape {
        ReshapeInput::Static(shape) => shape.clone(),
        ReshapeInput::Runtime(reference) => value_to_i64s(resolve::setting(
            env,
            &node.name,
            &node.inputs,
            reference.input_index,
            device,
        )?)?,
    };
    let dims = reshape_dims(&input_dims, &requested)?;

    Ok(vec![reshape_value(input, dims, device)?])
}

pub(super) fn flatten(node: &FlattenNode, env: &Env, device: &Device) -> Result<Vec<Value>> {
    let input = resolve::first(env, &node.name, &node.inputs, device)?;
    let dims = value_dims(&input);
    if node.config.axis > dims.len() {
        return Err(TynxError::Shape(format!(
            "Flatten axis {} exceeds rank {}",
            node.config.axis,
            dims.len()
        )));
    }
    let left = checked_product(&dims[..node.config.axis])?;
    let right = checked_product(&dims[node.config.axis..])?;

    Ok(vec![reshape_value(input, vec![left, right], device)?])
}

pub(super) fn transpose(node: &TransposeNode, env: &Env, device: &Device) -> Result<Vec<Value>> {
    let input = resolve::first(env, &node.name, &node.inputs, device)?;
    let rank = value_dims(&input).len();
    let axes = permutation(&node.config.perm, rank)?;
    let output = match input {
        Value::Tensor(tensor) => Value::Tensor(tensor.permute(axes)?),
        Value::Int(tensor) => Value::Int(tensor.permute(axes)?),
        Value::Bool(tensor) => Value::Bool(tensor.permute(axes)?),
        Value::Scalar(value) if axes.is_empty() => Value::Scalar(value),
        other => {
            return Err(TynxError::TypeMismatch(format!(
                "Transpose expects a tensor, got {other:?}"
            )));
        }
    };

    Ok(vec![output])
}

pub(super) fn squeeze(node: &SqueezeNode, env: &Env, device: &Device) -> Result<Vec<Value>> {
    let input = resolve::first(env, &node.name, &node.inputs, device)?;
    let input_dims = value_dims(&input);
    let axes = match &node.config.axes {
        None => input_dims
            .iter()
            .enumerate()
            .filter_map(|(axis, &dim)| (dim == 1).then_some(axis))
            .collect(),
        Some(SqueezeInput::Static(axes)) => normalize_axes(axes, input_dims.len())?,
        Some(SqueezeInput::Runtime(reference)) => normalize_axes(
            &value_to_i64s(resolve::setting(
                env,
                &node.name,
                &node.inputs,
                reference.input_index,
                device,
            )?)?,
            input_dims.len(),
        )?,
    };
    for &axis in &axes {
        if input_dims[axis] != 1 {
            return Err(TynxError::Shape(format!(
                "Squeeze axis {axis} has dimension {}, expected 1",
                input_dims[axis]
            )));
        }
    }
    let dims = input_dims
        .into_iter()
        .enumerate()
        .filter_map(|(axis, dim)| (!axes.contains(&axis)).then_some(dim))
        .collect();

    Ok(vec![reshape_value(input, dims, device)?])
}

pub(super) fn unsqueeze(node: &UnsqueezeNode, env: &Env, device: &Device) -> Result<Vec<Value>> {
    let input = resolve::first(env, &node.name, &node.inputs, device)?;
    let mut dims = value_dims(&input);
    let raw_axes = match &node.config {
        UnsqueezeConfig::Static(axes) => axes.clone(),
        UnsqueezeConfig::Runtime(reference) => value_to_i64s(resolve::setting(
            env,
            &node.name,
            &node.inputs,
            reference.input_index,
            device,
        )?)?,
    };
    let output_rank = dims
        .len()
        .checked_add(raw_axes.len())
        .ok_or_else(|| TynxError::Shape("Unsqueeze output rank overflowed usize".to_string()))?;
    let axes = normalize_axes(&raw_axes, output_rank)?;
    for axis in axes {
        dims.insert(axis, 1);
    }

    Ok(vec![reshape_value(input, dims, device)?])
}

pub(super) fn reshape_value(value: Value, dims: Vec<usize>, device: &Device) -> Result<Value> {
    let old_count = checked_product(&value_dims(&value))?;
    let new_count = checked_product(&dims)?;
    if old_count != new_count {
        return Err(TynxError::Shape(format!(
            "cannot reshape {old_count} elements into {dims:?} ({new_count} elements)"
        )));
    }

    if let Value::Shape(values) = value {
        let length = values.len();
        let value = Value::from_tensor_data(TensorData::new(values, [length]), 1, device)?;
        return reshape_value(value, dims, device);
    }

    if dims.is_empty() {
        return match value {
            Value::Tensor(tensor) => Value::from_tensor_data(tensor.read()?, 0, device),
            Value::Int(tensor) => Value::from_tensor_data(tensor.read()?, 0, device),
            Value::Bool(tensor) => Value::from_tensor_data(tensor.read()?, 0, device),
            Value::Scalar(scalar) => Ok(Value::Scalar(scalar)),
            other => Err(TynxError::TypeMismatch(format!(
                "shape operation expects a tensor, got {other:?}"
            ))),
        };
    }

    if dims.contains(&0) {
        let dtype = match value {
            Value::Tensor(tensor) => tensor.dtype(),
            Value::Int(tensor) => tensor.dtype(),
            Value::Bool(tensor) => tensor.dtype(),
            other => {
                return Err(TynxError::TypeMismatch(format!(
                    "empty shape operation expects a tensor, got {other:?}"
                )));
            }
        };
        let data = TensorData::from_bytes_vec(Vec::new(), dims.clone(), dtype);
        return Value::from_tensor_data(data, dims.len(), device);
    }

    match value {
        Value::Tensor(tensor) => Ok(Value::Tensor(tensor.reshape(dims)?)),
        Value::Int(tensor) => Ok(Value::Int(tensor.reshape(dims)?)),
        Value::Bool(tensor) => Ok(Value::Bool(tensor.reshape(dims)?)),
        Value::Scalar(scalar) => {
            Value::from_tensor_data(scalar_data(scalar, &dims), dims.len(), device)
        }
        other => Err(TynxError::TypeMismatch(format!(
            "shape operation expects a tensor, got {other:?}"
        ))),
    }
}

/// Refuse an axis that the input does not have.
pub(super) fn check_axis(operator: &str, axis: usize, dims: &[usize]) -> Result<()> {
    if axis < dims.len() {
        return Ok(());
    }
    Err(TynxError::Shape(format!(
        "{operator} axis {axis} is outside of input {dims:?}"
    )))
}

/// Refuse an input without elements for an operator that cannot compute anything from it.
pub(super) fn check_not_empty(operator: &str, dims: &[usize]) -> Result<()> {
    if dims.contains(&0) {
        return Err(TynxError::Shape(format!(
            "{operator} needs an input with elements, got {dims:?}"
        )));
    }
    Ok(())
}

/// Largest output whose size a model decides with a setting, in elements.
///
/// An allocation that fails ends the program. Tensor indices have 32 bits on a graphics card, and
/// a 32-bit program cannot address more than 2 GiB at once.
const MAX_OUTPUT_ELEMENTS: usize = if cfg!(target_pointer_width = "64") {
    i32::MAX as usize
} else {
    i32::MAX as usize / size_of::<f64>()
};

/// Refuse an output that is too large, before anything is allocated for it.
pub(super) fn check_output(operator: &str, dims: &[usize]) -> Result<()> {
    let elements = dims
        .iter()
        .try_fold(1_usize, |elements, &dim| elements.checked_mul(dim));
    if elements.is_some_and(|elements| elements <= MAX_OUTPUT_ELEMENTS) {
        return Ok(());
    }
    Err(TynxError::Shape(format!(
        "{operator} output {dims:?} exceeds {MAX_OUTPUT_ELEMENTS} elements"
    )))
}

fn scalar_data(scalar: Scalar, dims: &[usize]) -> TensorData {
    match scalar {
        Scalar::F64(value) => TensorData::new(vec![value], dims),
        Scalar::I64(value) => TensorData::new(vec![value], dims),
        Scalar::U64(value) => TensorData::new(vec![value], dims),
        Scalar::Bool(value) => TensorData::new(vec![value], dims),
    }
}

pub(super) fn value_dims(value: &Value) -> Vec<usize> {
    match value {
        Value::Tensor(tensor) => tensor.dims(),
        Value::Int(tensor) => tensor.dims(),
        Value::Bool(tensor) => tensor.dims(),
        Value::Scalar(_) => Vec::new(),
        Value::Shape(shape) => vec![shape.len()],
    }
}

pub(super) fn value_to_i64s(value: Value) -> Result<Vec<i64>> {
    match value {
        Value::Shape(values) => Ok(values),
        Value::Int(tensor) => Ok(tensor.read()?.iter::<i64>().collect()),
        Value::Scalar(Scalar::I64(value)) => Ok(vec![value]),
        Value::Scalar(Scalar::U64(value)) => i64::try_from(value)
            .map(|value| vec![value])
            .map_err(|_| TynxError::Shape(format!("shape value {value} exceeds i64"))),
        other => Err(TynxError::TypeMismatch(format!(
            "shape or axes must be integer values, got {other:?}"
        ))),
    }
}

fn reshape_dims(input: &[usize], requested: &[i64]) -> Result<Vec<usize>> {
    let input_count = checked_product(input)?;
    let mut inferred = None;
    let mut dims = Vec::with_capacity(requested.len());
    for (axis, &dim) in requested.iter().enumerate() {
        match dim {
            -1 if inferred.replace(axis).is_none() => dims.push(1),
            -1 => {
                return Err(TynxError::Shape(
                    "Reshape has more than one -1 dimension".into(),
                ));
            }
            0 => dims.push(*input.get(axis).ok_or_else(|| {
                TynxError::Shape(format!(
                    "Reshape dimension {axis} cannot copy absent input axis"
                ))
            })?),
            dim if dim > 0 => {
                dims.push(usize::try_from(dim).map_err(|_| {
                    TynxError::Shape(format!("Reshape dimension {dim} exceeds usize"))
                })?)
            }
            dim => return Err(TynxError::Shape(format!("invalid Reshape dimension {dim}"))),
        }
    }

    let known = checked_product(&dims)?;
    if let Some(axis) = inferred {
        if known == 0 || !input_count.is_multiple_of(known) {
            return Err(TynxError::Shape(format!(
                "cannot infer Reshape dimension from {input_count} elements and known product {known}"
            )));
        }
        dims[axis] = input_count / known;
    }
    if checked_product(&dims)? != input_count
        && input_count == 0
        && inferred.is_none()
        && requested.contains(&0)
    {
        for (axis, &dim) in requested.iter().enumerate() {
            if dim == 0 {
                dims[axis] = 0;
            }
        }
    }
    if checked_product(&dims)? != input_count {
        return Err(TynxError::Shape(format!(
            "Reshape target {dims:?} does not contain {input_count} elements"
        )));
    }
    Ok(dims)
}

fn normalize_axes(raw_axes: &[i64], rank: usize) -> Result<Vec<usize>> {
    let rank_i64 =
        i64::try_from(rank).map_err(|_| TynxError::Shape(format!("rank {rank} exceeds i64")))?;
    let mut axes = Vec::with_capacity(raw_axes.len());
    let mut seen = HashSet::with_capacity(raw_axes.len());
    for &raw in raw_axes {
        let axis = if raw < 0 { raw + rank_i64 } else { raw };
        if !(0..rank_i64).contains(&axis) {
            return Err(TynxError::Shape(format!(
                "axis {raw} is out of range for rank {rank}"
            )));
        }
        let axis = axis as usize;
        if !seen.insert(axis) {
            return Err(TynxError::Shape(format!("duplicate axis {raw}")));
        }
        axes.push(axis);
    }
    axes.sort_unstable();
    Ok(axes)
}

fn permutation(raw_axes: &[i64], rank: usize) -> Result<Vec<usize>> {
    if raw_axes.len() != rank {
        return Err(TynxError::Shape(format!(
            "Transpose permutation has {} axes for rank {rank}",
            raw_axes.len()
        )));
    }
    normalize_axes(raw_axes, rank).and_then(|_| {
        raw_axes
            .iter()
            .map(|&axis| {
                usize::try_from(axis)
                    .map_err(|_| TynxError::Shape(format!("invalid Transpose axis {axis}")))
            })
            .collect()
    })
}

fn checked_product(dims: &[usize]) -> Result<usize> {
    dims.iter().try_fold(1_usize, |count, &dim| {
        count
            .checked_mul(dim)
            .ok_or_else(|| TynxError::Shape(format!("shape product overflow for {dims:?}")))
    })
}

#[cfg(test)]
mod tests {
    use burn::tensor::TensorData;
    use onnx_ir::{
        DType,
        node::{
            constant_of_shape::{
                ConstantOfShapeConfig, ConstantOfShapeNodeBuilder, ConstantOfShapeShape,
            },
            flatten::{FlattenConfig, FlattenNodeBuilder},
            shape::{ShapeConfig, ShapeNodeBuilder},
            size::SizeNodeBuilder,
        },
    };

    use super::*;

    #[test]
    fn flattens_around_the_configured_axis() {
        let node = FlattenNodeBuilder::new("flatten")
            .input_tensor("x", 3, DType::F32)
            .output_tensor("y", 2, DType::F32)
            .config(FlattenConfig { axis: 1 })
            .build();
        let device = Device::default();
        let mut env = Env::new();
        env.insert(
            "x".into(),
            Value::from_tensor_data(
                TensorData::new(
                    (0..24).map(|value| value as f32).collect::<Vec<_>>(),
                    [2, 3, 4],
                ),
                3,
                &device,
            )
            .unwrap(),
        );

        let output = flatten(&node, &env, &device).unwrap().pop().unwrap();

        assert_eq!(value_dims(&output), [2, 12]);
    }

    #[test]
    fn resolves_reshape_copy_and_inferred_dimensions() {
        assert_eq!(reshape_dims(&[2, 3, 4], &[0, -1]).unwrap(), [2, 12]);
    }

    #[test]
    fn normalizes_negative_axes_and_rejects_duplicates() {
        assert_eq!(normalize_axes(&[-1, 0], 3).unwrap(), [0, 2]);
        assert!(normalize_axes(&[1, -2], 3).is_err());
    }

    #[test]
    fn extracts_partial_shape() {
        let node = ShapeNodeBuilder::new("shape")
            .input_tensor("x", 4, DType::F32)
            .output_shape("y", 2)
            .config(ShapeConfig { start: 1, end: 3 })
            .build();
        let device = Device::default();
        let mut env = Env::new();
        env.insert(
            "x".into(),
            Value::from_tensor_data(
                TensorData::new(vec![0.0_f32; 2 * 3 * 4 * 5], [2, 3, 4, 5]),
                4,
                &device,
            )
            .unwrap(),
        );

        let output = shape_of(&node, &env, &device).unwrap();

        assert!(matches!(output.as_slice(), [Value::Shape(dims)] if dims == &[3, 4]));
    }

    #[test]
    fn counts_tensor_elements() {
        let node = SizeNodeBuilder::new("size")
            .input_tensor("x", 3, DType::F32)
            .output_scalar("y", DType::I64)
            .build();
        let device = Device::default();
        let mut env = Env::new();
        env.insert(
            "x".into(),
            Value::from_tensor_data(TensorData::new(vec![0.0_f32; 24], [2, 3, 4]), 3, &device)
                .unwrap(),
        );

        let output = size(&node, &env, &device).unwrap();

        assert!(matches!(
            output.as_slice(),
            [Value::Scalar(Scalar::I64(24))]
        ));
    }

    #[test]
    fn creates_typed_constant_tensor() {
        let node = ConstantOfShapeNodeBuilder::new("constant_of_shape")
            .input_shape("dims", 2)
            .output_tensor("y", 2, DType::I32)
            .config(ConstantOfShapeConfig::new(
                ConstantOfShapeShape::Static(vec![2, 3]),
                Some(TensorData::new(vec![7_i32], [1])),
            ))
            .build();

        let output = constant_of_shape(&node, &Env::new(), &Device::default())
            .unwrap()
            .pop()
            .unwrap()
            .into_int()
            .unwrap();

        assert_eq!(output.dtype(), DType::I32);
        assert_eq!(output.dims(), [2, 3]);
        assert_eq!(output.into_data().iter::<i64>().collect::<Vec<_>>(), [7; 6]);
    }
}

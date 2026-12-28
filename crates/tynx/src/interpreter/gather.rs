//! ONNX gather operator execution.

use burn::tensor::{Device, Slice, TensorData};
use onnx_ir::node::{
    gather::GatherNode, gather_elements::GatherElementsNode, gathernd::GatherNDNode,
};

use super::{Env, resolve, results, shape};
use crate::{DynBool, DynInt, DynTensor, Result, Scalar, TynxError, Value, tensor::check_index};

pub(super) fn gather(node: &GatherNode, env: &Env, device: &Device) -> Result<Vec<Value>> {
    let data = resolve::first(env, &node.name, &node.inputs, device)?;
    // Indices into a size are a setting. Those into data are data.
    let indices = if matches!(data, Value::Shape(_)) {
        resolve::setting(env, &node.name, &node.inputs, 1, device)?
    } else {
        resolve::at(env, &node.name, &node.inputs, 1, device)?
    };
    gather_values(data, indices, node.config.axis, device).map(|value| vec![value])
}

/// Apply ONNX Gather semantics to already-resolved data and index values.
pub fn gather_values(data: Value, indices: Value, axis: usize, device: &Device) -> Result<Value> {
    let indices_dims = shape::value_dims(&indices);

    if let Value::Shape(values) = data {
        if axis != 0 {
            return Err(TynxError::Shape("Shape Gather only supports axis 0".into()));
        }
        let gathered = gather_shape(&values, shape::value_to_i64s(indices)?)?;
        return Ok(if indices_dims.is_empty() {
            Value::Scalar(Scalar::I64(gathered[0]))
        } else {
            Value::Shape(gathered)
        });
    }

    let data_dims = shape::value_dims(&data);
    let axis_size = *data_dims.get(axis).ok_or_else(|| {
        TynxError::Shape(format!(
            "Gather axis {} is outside rank {}",
            axis,
            data_dims.len()
        ))
    })?;
    let indices_count = indices_dims.iter().product::<usize>();
    let mut output_dims = data_dims[..axis].to_vec();
    output_dims.extend(indices_dims);
    output_dims.extend_from_slice(&data_dims[axis + 1..]);
    results::check_from(&data, &output_dims, device)?;
    let indices = indices_in(indices, axis_size, device)?.reshape(vec![indices_count])?;
    let selected = match data {
        Value::Tensor(data) => Value::Tensor(data.select(axis, indices)?),
        Value::Int(data) => Value::Int(data.select(axis, indices)?),
        Value::Bool(data) => Value::Bool(data.select(axis, indices)?),
        other => {
            return Err(TynxError::TypeMismatch(format!(
                "Gather expects tensor data, got {other:?}"
            )));
        }
    };

    shape::reshape_value(selected, output_dims, device)
}

pub(super) fn gather_elements(
    node: &GatherElementsNode,
    env: &Env,
    device: &Device,
) -> Result<Vec<Value>> {
    let data = resolve::first(env, &node.name, &node.inputs, device)?;
    let indices = resolve::at(env, &node.name, &node.inputs, 1, device)?;
    let data_dims = shape::value_dims(&data);
    let indices_dims = shape::value_dims(&indices);
    if data_dims.len() != indices_dims.len() {
        return Err(TynxError::Shape(format!(
            "GatherElements data rank {} differs from indices rank {}",
            data_dims.len(),
            indices_dims.len()
        )));
    }
    let axis_size = *data_dims.get(node.config.axis).ok_or_else(|| {
        TynxError::Shape(format!(
            "GatherElements axis {} is outside rank {}",
            node.config.axis,
            data_dims.len()
        ))
    })?;
    results::check_from(&data, &indices_dims, device)?;
    let indices = indices_in(indices, axis_size, device)?;
    let output = match data {
        Value::Tensor(data) => Value::Tensor(data.gather(node.config.axis, indices)?),
        Value::Int(data) => Value::Int(data.gather(node.config.axis, indices)?),
        Value::Bool(data) => Value::Bool(data.gather(node.config.axis, indices)?),
        other => {
            return Err(TynxError::TypeMismatch(format!(
                "GatherElements expects tensor data, got {other:?}"
            )));
        }
    };
    Ok(vec![output])
}

pub(super) fn gather_nd(node: &GatherNDNode, env: &Env, device: &Device) -> Result<Vec<Value>> {
    let data = resolve::first(env, &node.name, &node.inputs, device)?;
    let indices = resolve::at(env, &node.name, &node.inputs, 1, device)?;
    let data_dims = shape::value_dims(&data);
    let indices_dims = shape::value_dims(&indices);
    let indices_rank = indices_dims.len();
    let tuple_size = *indices_dims
        .last()
        .ok_or_else(|| TynxError::Shape("GatherND indices must have rank at least 1".into()))?;
    let batch = node.config.batch_dims;
    if batch >= indices_rank
        || tuple_size == 0
        || tuple_size > data_dims.len().saturating_sub(batch)
    {
        return Err(TynxError::Shape(format!(
            "GatherND invalid tuple size {tuple_size} or batch dimensions {batch} for indices rank {indices_rank} and data rank {}",
            data_dims.len()
        )));
    }
    for axis in 0..batch {
        if indices_dims[axis] != data_dims[axis] {
            return Err(TynxError::Shape(format!(
                "GatherND batch dimension {axis} differs: data {}, indices {}",
                data_dims[axis], indices_dims[axis]
            )));
        }
    }

    let mut dims = indices_dims[..indices_rank - 1].to_vec();
    dims.extend_from_slice(&data_dims[batch + tuple_size..]);
    results::check_from(&data, &dims, device)?;
    let mut indices = indices_tensor(indices, device)?;
    // Burn rejects zero index tuples. The result still has the unindexed suffix.
    if indices_dims[..indices_rank - 1].contains(&0) {
        let empty = match data {
            Value::Tensor(t) => Value::Tensor(DynTensor::full(&dims, 0., device, t.dtype())?),
            Value::Int(t) => Value::Int(DynInt::full(&dims, 0, device, t.dtype())?),
            Value::Bool(_) => Value::Bool(DynBool::full(&dims, false, device)?),
            _ => {
                return Err(TynxError::TypeMismatch(
                    "GatherND expects tensor data".into(),
                ));
            }
        };
        return Ok(vec![empty]);
    }
    if batch > 0 {
        indices = prepend_batch_coordinates(indices, &indices_dims, batch, device)?;
    }
    indices = normalize_coordinate_tuples(indices, &data_dims, batch + tuple_size)?;

    let output_rank = indices_rank + data_dims.len() - tuple_size - 1 - batch;
    if output_rank == 0 {
        return Err(TynxError::UnsupportedOp(
            "GatherND with scalar output".into(),
        ));
    }
    let output = match data {
        Value::Tensor(data) => Value::Tensor(data.gather_nd(indices, output_rank)?),
        Value::Int(data) => Value::Int(data.gather_nd(indices, output_rank)?),
        Value::Bool(data) => Value::Bool(data.gather_nd(indices, output_rank)?),
        other => {
            return Err(TynxError::TypeMismatch(format!(
                "GatherND expects tensor data, got {other:?}"
            )));
        }
    };
    Ok(vec![output])
}

/// Indices into a dimension of `size` elements as a tensor without negative values.
///
/// An index outside of the dimension is an error if it is known on the host.
pub(super) fn indices_in(value: Value, size: usize, device: &Device) -> Result<DynInt> {
    match &value {
        Value::Int(indices) => indices.check_indices(size)?,
        Value::Shape(indices) => {
            for &index in indices {
                check_index(index, size)?;
            }
        }
        Value::Scalar(Scalar::I64(index)) => check_index(*index, size)?,
        _ => {}
    }
    let indices = indices_tensor(value, device)?;
    if indices.dims().contains(&0) {
        return Ok(indices);
    }
    indices.normalize_indices(size)
}

pub(super) fn indices_tensor(value: Value, device: &Device) -> Result<DynInt> {
    match value {
        Value::Int(indices) => Ok(indices),
        Value::Shape(values) => {
            DynInt::from_data(TensorData::new(values.clone(), [values.len()]), 1, device)
        }
        Value::Scalar(Scalar::I64(index)) => {
            DynInt::from_data(TensorData::new(vec![index], [1]), 1, device)
        }
        Value::Scalar(Scalar::U64(index)) => {
            DynInt::from_data(TensorData::new(vec![index], [1]), 1, device)
        }
        other => Err(TynxError::TypeMismatch(format!(
            "indices must be integer values, got {other:?}"
        ))),
    }
}

fn gather_shape(values: &[i64], indices: Vec<i64>) -> Result<Vec<i64>> {
    let size = values.len() as i64;
    indices
        .into_iter()
        .map(|index| {
            check_index(index, values.len())?;
            let index = if index < 0 { index + size } else { index };
            Ok(values[index as usize])
        })
        .collect()
}

fn prepend_batch_coordinates(
    indices: DynInt,
    indices_dims: &[usize],
    batch_dims: usize,
    device: &Device,
) -> Result<DynInt> {
    let rank = indices_dims.len();
    let dtype = indices.dtype();
    let mut parts = Vec::with_capacity(batch_dims + 1);
    for axis in 0..batch_dims {
        let size = indices_dims[axis];
        let coordinate = DynInt::from_data(
            TensorData::new((0..size as i64).collect::<Vec<_>>(), [size]),
            1,
            device,
        )?
        .cast(dtype);
        let mut base_dims = vec![1; rank];
        base_dims[axis] = size;
        let mut expanded_dims = indices_dims.to_vec();
        expanded_dims[rank - 1] = 1;
        parts.push(coordinate.reshape(base_dims)?.expand(&expanded_dims)?);
    }
    parts.push(indices);
    DynInt::concat(parts, rank - 1)
}

pub(super) fn normalize_coordinate_tuples(
    indices: DynInt,
    data_dims: &[usize],
    tuple_size: usize,
) -> Result<DynInt> {
    let rank = indices.rank();
    let last_axis = rank - 1;
    let mut coordinates = Vec::with_capacity(tuple_size);
    for (coordinate, &size) in data_dims.iter().take(tuple_size).enumerate() {
        let mut slices = vec![Slice::full(); rank];
        slices[last_axis] = Slice::new(coordinate as isize, Some(coordinate as isize + 1), 1);
        let coordinate = Value::Int(indices.clone().slice(&slices));
        coordinates.push(indices_in(coordinate, size, &indices.device())?);
    }
    DynInt::concat(coordinates, last_axis)
}

#[cfg(test)]
mod tests {
    use burn::tensor::DType;

    use super::*;

    #[test]
    fn gathers_negative_shape_indices() {
        assert_eq!(gather_shape(&[2, 3, 5], vec![-1, 0]).unwrap(), [5, 2]);
    }

    #[test]
    fn gathers_elements_along_an_axis() {
        let device = Device::default();
        let data = crate::DynTensor::from_data(
            TensorData::new(vec![1.0_f32, 2.0, 3.0, 4.0], [2, 2]),
            2,
            &device,
        )
        .unwrap();
        let indices =
            DynInt::from_data(TensorData::new(vec![1_i64, 0, 0, 1], [2, 2]), 2, &device).unwrap();

        let output = data.gather(1, indices).unwrap().into_data();

        assert_eq!(output.dtype(), DType::F32);
        assert_eq!(
            output.iter::<f32>().collect::<Vec<_>>(),
            [2.0, 1.0, 3.0, 4.0]
        );
    }
}

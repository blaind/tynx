//! ONNX scatter operator execution.

use burn::tensor::{DType, Device, IndexingUpdateOp, Slice, TensorData};
use onnx_ir::{
    ModelProto,
    node::{
        scatter_elements::{ScatterElementsNode, ScatterElementsReduction},
        scatter_nd::{ScatterNDNode, ScatterNDReduction},
    },
};
use protobuf::Message;

use super::{Env, gather, resolve, shape};
use crate::{DynInt, Result, TynxError, Value};

// Scatter was renamed to ScatterElements in opset 11 without changing the
// update semantics used by the legacy operator. Rewrite it before onnx-ir
// parsing so the typed ScatterElements processor retains the axis attribute.
pub(super) fn prepare_model(data: &[u8]) -> Result<(Vec<u8>, bool)> {
    let mut model =
        ModelProto::parse_from_bytes(data).map_err(|error| TynxError::Parse(error.to_string()))?;
    let Some(graph) = model.graph.as_mut() else {
        return Ok((Vec::new(), false));
    };
    let mut changed = false;
    for node in &mut graph.node {
        if node.op_type == "Scatter" {
            node.op_type = "ScatterElements".to_string();
            changed = true;
        }
    }
    if !changed {
        return Ok((Vec::new(), false));
    }
    for opset in &mut model.opset_import {
        if (opset.domain.is_empty() || opset.domain == "ai.onnx") && opset.version < 11 {
            opset.version = 11;
        }
    }
    model
        .write_to_bytes()
        .map(|bytes| (bytes, true))
        .map_err(|error| TynxError::Parse(error.to_string()))
}

pub(super) fn scatter_elements(
    node: &ScatterElementsNode,
    env: &Env,
    device: &Device,
) -> Result<Vec<Value>> {
    let data = resolve::first(env, &node.name, &node.inputs, device)?;
    let indices = resolve::at(env, &node.name, &node.inputs, 1, device)?;
    let updates = resolve::at(env, &node.name, &node.inputs, 2, device)?;
    let axis = node.config.axis;
    let data_dims = shape::value_dims(&data);
    let axis_size = *data_dims.get(axis).ok_or_else(|| {
        TynxError::Shape(format!(
            "ScatterElements axis {axis} is outside rank {}",
            data_dims.len()
        ))
    })?;
    let indices_dims = shape::value_dims(&indices);
    let indices = gather::indices_in(indices, axis_size, device)?;
    let update = scatter_elements_update(&node.config.reduction);

    let output = scatter_booleans_as_integers(data, updates, update, |data, updates, update| {
        if update == IndexingUpdateOp::Assign {
            assign_elements(
                data,
                indices,
                updates,
                axis,
                &indices_dims,
                &data_dims,
                device,
            )
        } else {
            reduce_elements(
                data,
                indices,
                updates,
                axis,
                &indices_dims,
                &data_dims,
                update,
            )
        }
    })?;
    Ok(vec![output])
}

fn assign_elements(
    data: Value,
    indices: DynInt,
    updates: Value,
    axis: usize,
    indices_dims: &[usize],
    data_dims: &[usize],
    device: &Device,
) -> Result<Value> {
    let updates_dims = shape::value_dims(&updates);
    if updates_dims != indices_dims || indices_dims.len() != data_dims.len() {
        return Err(TynxError::Shape(format!(
            "ScatterElements indices {indices_dims:?} and updates {updates_dims:?} must have one shape of the data rank {}",
            data_dims.len()
        )));
    }
    if indices_dims.contains(&0) {
        return Ok(data);
    }
    let coordinates = element_coordinates(indices, indices_dims, axis, data_dims, device)?;
    let update_count = checked_product(indices_dims)?;
    Ok(match (data, updates) {
        (Value::Tensor(data), Value::Tensor(updates)) => Value::Tensor(data.scatter_nd(
            coordinates,
            updates.reshape(vec![update_count])?,
            IndexingUpdateOp::Assign,
        )?),
        (Value::Int(data), Value::Int(updates)) => Value::Int(data.scatter_nd(
            coordinates,
            updates.reshape(vec![update_count])?,
            IndexingUpdateOp::Assign,
        )?),
        (data, updates) => return Err(kind_mismatch("ScatterElements", &data, &updates)),
    })
}

// Burn's scatter applies every duplicate index of a reduction in turn. Its scatter_nd leaves
// duplicates undefined, and the GPU kernel races on them and loses updates.
fn reduce_elements(
    data: Value,
    indices: DynInt,
    updates: Value,
    axis: usize,
    indices_dims: &[usize],
    data_dims: &[usize],
    update: IndexingUpdateOp,
) -> Result<Value> {
    let updates_dims = shape::value_dims(&updates);
    if updates_dims != indices_dims || indices_dims.len() != data_dims.len() {
        return Err(TynxError::Shape(format!(
            "ScatterElements indices {indices_dims:?} and updates {updates_dims:?} must have one shape of the data rank {}",
            data_dims.len()
        )));
    }
    if checked_product(indices_dims)? == 0 {
        return Ok(data);
    }
    // Burn's scatter needs the indices to span the data on every other axis, so a smaller
    // index tensor scatters into the matching corner of the data.
    let mut corner = Vec::with_capacity(data_dims.len());
    let mut partial = false;
    for (dim, (&size, &extent)) in indices_dims.iter().zip(data_dims).enumerate() {
        if dim == axis {
            corner.push(Slice::full());
            continue;
        }
        if size > extent {
            return Err(TynxError::Shape(format!(
                "ScatterElements indices dimension {dim} has size {size}, exceeding data size {extent}"
            )));
        }
        partial |= size < extent;
        corner.push(Slice::new(0, Some(size as isize), 1));
    }
    let corner = partial.then_some(corner.as_slice());

    macro_rules! scatter_corner {
        ($data:expr, $updates:expr) => {
            match corner {
                None => $data.scatter(axis, indices, $updates, update)?,
                Some(corner) => {
                    let data = $data;
                    let scattered = data
                        .clone()
                        .slice(corner)
                        .scatter(axis, indices, $updates, update)?;
                    data.slice_assign(corner, scattered)?
                }
            }
        };
    }
    Ok(match (data, updates) {
        (Value::Tensor(data), Value::Tensor(updates)) => {
            Value::Tensor(scatter_corner!(data, updates))
        }
        (Value::Int(data), Value::Int(updates)) => Value::Int(scatter_corner!(data, updates)),
        (data, updates) => return Err(kind_mismatch("ScatterElements", &data, &updates)),
    })
}

fn element_coordinates(
    indices: DynInt,
    indices_dims: &[usize],
    scatter_axis: usize,
    data_dims: &[usize],
    device: &Device,
) -> Result<DynInt> {
    let rank = indices_dims.len();
    if rank == 0 || rank >= crate::MAX_RANK {
        return Err(TynxError::UnsupportedOp(format!(
            "ScatterElements rank {rank} coordinate construction"
        )));
    }
    let dtype = indices.dtype();
    let mut coordinates = Vec::with_capacity(rank);
    for axis in 0..rank {
        let coordinate = if axis == scatter_axis {
            indices.clone()
        } else {
            let size = indices_dims[axis];
            if size > data_dims[axis] {
                return Err(TynxError::Shape(format!(
                    "ScatterElements indices dimension {axis} has size {size}, exceeding data size {}",
                    data_dims[axis]
                )));
            }
            let mut base_dims = vec![1; rank];
            base_dims[axis] = size;
            DynInt::from_data(
                TensorData::new((0..size as i64).collect::<Vec<_>>(), [size]),
                1,
                device,
            )?
            .cast(dtype)
            .reshape(base_dims)?
            .expand(indices_dims)?
        };
        let mut coordinate_dims = indices_dims.to_vec();
        coordinate_dims.push(1);
        coordinates.push(coordinate.reshape(coordinate_dims)?);
    }
    let coordinates = DynInt::concat(coordinates, rank)?;
    coordinates.reshape(vec![checked_product(indices_dims)?, rank])
}

fn checked_product(dims: &[usize]) -> Result<usize> {
    dims.iter().try_fold(1_usize, |product, &dim| {
        product
            .checked_mul(dim)
            .ok_or_else(|| TynxError::Shape("scatter size overflowed usize".into()))
    })
}

pub(super) fn scatter_nd(node: &ScatterNDNode, env: &Env, device: &Device) -> Result<Vec<Value>> {
    let data = resolve::first(env, &node.name, &node.inputs, device)?;
    let indices = resolve::at(env, &node.name, &node.inputs, 1, device)?;
    let updates = resolve::at(env, &node.name, &node.inputs, 2, device)?;
    let data_dims = shape::value_dims(&data);
    let indices_dims = shape::value_dims(&indices);
    let tuple_size = *indices_dims
        .last()
        .ok_or_else(|| TynxError::Shape("ScatterND indices must have rank at least 1".into()))?;
    if tuple_size == 0 || tuple_size > data_dims.len() {
        return Err(TynxError::Shape(format!(
            "ScatterND invalid tuple size {tuple_size} for data rank {}",
            data_dims.len()
        )));
    }
    let prefix = &indices_dims[..indices_dims.len() - 1];
    let update_dims = shape::value_dims(&updates);
    if update_dims.strip_prefix(prefix) != Some(&data_dims[tuple_size..]) {
        return Err(TynxError::Shape(format!(
            "ScatterND updates {update_dims:?} do not match data {data_dims:?} and indices {indices_dims:?}"
        )));
    }
    let indices = gather::indices_tensor(indices, device)?;
    let empty = prefix.contains(&0);
    let indices = if empty {
        indices
    } else {
        gather::normalize_coordinate_tuples(indices, &data_dims, tuple_size)?
    };
    let update = scatter_nd_update(&node.config.reduction);

    let output = scatter_booleans_as_integers(data, updates, update, |data, updates, update| {
        if update != IndexingUpdateOp::Assign {
            return reduce_tuples(
                data,
                indices,
                updates,
                &indices_dims,
                &data_dims,
                update,
                device,
            );
        }
        Ok(match (data, updates) {
            (Value::Tensor(data), Value::Tensor(updates)) if data.dtype() == updates.dtype() => {
                Value::Tensor(if empty {
                    data
                } else {
                    data.scatter_nd(indices, updates, update)?
                })
            }
            (Value::Int(data), Value::Int(updates)) if data.dtype() == updates.dtype() => {
                Value::Int(if empty {
                    data
                } else {
                    data.scatter_nd(indices, updates, update)?
                })
            }
            _ => {
                return Err(TynxError::TypeMismatch(
                    "ScatterND data and updates must have matching tensor dtypes".into(),
                ));
            }
        })
    })?;
    Ok(vec![output])
}

// Burn's scatter_nd leaves duplicate tuples undefined, and the GPU kernel races on them and
// loses updates. Flattening the addressed axes lets Burn's scatter apply each update in turn.
fn reduce_tuples(
    data: Value,
    indices: DynInt,
    updates: Value,
    indices_dims: &[usize],
    data_dims: &[usize],
    update: IndexingUpdateOp,
    device: &Device,
) -> Result<Value> {
    let tuple_size = indices_dims[indices_dims.len() - 1];
    let batch_dims = &indices_dims[..indices_dims.len() - 1];
    let mut expected_updates = batch_dims.to_vec();
    expected_updates.extend(&data_dims[tuple_size..]);
    let updates_dims = shape::value_dims(&updates);
    if updates_dims != expected_updates {
        return Err(TynxError::Shape(format!(
            "ScatterND updates have shape {updates_dims:?}, expected {expected_updates:?}"
        )));
    }
    let update_count = checked_product(batch_dims)?;
    let positions = checked_product(&data_dims[..tuple_size])?;
    let slice_size = checked_product(&data_dims[tuple_size..])?;
    if update_count == 0 || positions == 0 || slice_size == 0 {
        return Ok(data);
    }
    let dtype = indices.dtype();
    if !index_dtype_holds(dtype, positions - 1) {
        return Err(TynxError::UnsupportedOp(format!(
            "ScatterND reduction over {positions} positions overflows {dtype:?} indices"
        )));
    }

    let indices = indices.reshape(vec![update_count, tuple_size])?;
    let mut positions_of_updates = DynInt::full(&[update_count, 1], 0, device, dtype)?;
    let mut stride = 1_i64;
    for axis in (0..tuple_size).rev() {
        let column = indices.clone().slice(&[
            Slice::full(),
            Slice::new(axis as isize, Some(axis as isize + 1), 1),
        ]);
        positions_of_updates = positions_of_updates.add_broadcast(column.mul_scalar(stride))?;
        stride = stride.saturating_mul(data_dims[axis] as i64);
    }
    let positions_of_updates = positions_of_updates.expand(&[update_count, slice_size])?;
    let flat_data = vec![positions, slice_size];
    let flat_updates = vec![update_count, slice_size];

    Ok(match (data, updates) {
        (Value::Tensor(data), Value::Tensor(updates)) => Value::Tensor(
            data.reshape(flat_data)?
                .scatter(
                    0,
                    positions_of_updates,
                    updates.reshape(flat_updates)?,
                    update,
                )?
                .reshape(data_dims.to_vec())?,
        ),
        (Value::Int(data), Value::Int(updates)) => Value::Int(
            data.reshape(flat_data)?
                .scatter(
                    0,
                    positions_of_updates,
                    updates.reshape(flat_updates)?,
                    update,
                )?
                .reshape(data_dims.to_vec())?,
        ),
        (data, updates) => return Err(kind_mismatch("ScatterND", &data, &updates)),
    })
}

fn index_dtype_holds(dtype: DType, position: usize) -> bool {
    let limit = match dtype {
        DType::I8 => i8::MAX as u64,
        DType::I16 => i16::MAX as u64,
        DType::I32 => i32::MAX as u64,
        DType::U8 => u8::MAX.into(),
        DType::U16 => u16::MAX.into(),
        DType::U32 => u32::MAX.into(),
        _ => i64::MAX as u64,
    };
    position as u64 <= limit
}

fn kind_mismatch(operator: &str, data: &Value, updates: &Value) -> TynxError {
    TynxError::TypeMismatch(format!(
        "{operator} data and updates must have matching tensor kinds, got {data:?} and {updates:?}"
    ))
}

// Burn has no boolean scatter_nd and scatters booleans only by logical or, so booleans scatter
// as 0/1 integers. ONNX reduces them as numpy does: add and max are or, mul and min are and.
fn scatter_booleans_as_integers(
    data: Value,
    updates: Value,
    update: IndexingUpdateOp,
    scatter: impl FnOnce(Value, Value, IndexingUpdateOp) -> Result<Value>,
) -> Result<Value> {
    match (data, updates) {
        (Value::Bool(data), Value::Bool(updates)) => {
            let update = match update {
                IndexingUpdateOp::Assign => IndexingUpdateOp::Assign,
                IndexingUpdateOp::Add | IndexingUpdateOp::Max => IndexingUpdateOp::Max,
                IndexingUpdateOp::Mul | IndexingUpdateOp::Min => IndexingUpdateOp::Min,
            };
            let output = scatter(
                Value::Int(data.to_int(DType::I32)),
                Value::Int(updates.to_int(DType::I32)),
                update,
            )?;
            Ok(Value::Bool(output.into_int()?.to_bool()))
        }
        (data, updates) => scatter(data, updates, update),
    }
}

fn scatter_elements_update(reduction: &ScatterElementsReduction) -> IndexingUpdateOp {
    match reduction {
        ScatterElementsReduction::None => IndexingUpdateOp::Assign,
        ScatterElementsReduction::Add => IndexingUpdateOp::Add,
        ScatterElementsReduction::Mul => IndexingUpdateOp::Mul,
        ScatterElementsReduction::Min => IndexingUpdateOp::Min,
        ScatterElementsReduction::Max => IndexingUpdateOp::Max,
    }
}

fn scatter_nd_update(reduction: &ScatterNDReduction) -> IndexingUpdateOp {
    match reduction {
        ScatterNDReduction::None => IndexingUpdateOp::Assign,
        ScatterNDReduction::Add => IndexingUpdateOp::Add,
        ScatterNDReduction::Mul => IndexingUpdateOp::Mul,
        ScatterNDReduction::Min => IndexingUpdateOp::Min,
        ScatterNDReduction::Max => IndexingUpdateOp::Max,
    }
}

#[cfg(test)]
mod tests {
    use onnx_ir::{
        BoolStore, DType,
        node::{
            gathernd::{GatherNDConfig, GatherNDNodeBuilder},
            scatter_elements::{ScatterElementsConfig, ScatterElementsNodeBuilder},
            scatter_nd::{ScatterNDConfig, ScatterNDNodeBuilder},
        },
    };

    use super::*;
    use crate::{DynBool, DynInt, tensor::device_support::test_devices};

    fn select_mask(env: &Env, device: &Device, batch_dims: usize) -> Result<Value> {
        let rank = shape::value_dims(&env["indices"]).len();
        let node = GatherNDNodeBuilder::new("pick")
            .input_tensor("x", 3, DType::F32)
            .input_tensor("indices", rank, DType::I64)
            .output_tensor("y", if rank == 3 { 3 } else { 1 }, DType::F32)
            .config(GatherNDConfig::new(batch_dims))
            .build();
        Ok(gather::gather_nd(&node, env, device)?.remove(0))
    }

    fn write_mask(env: &Env, device: &Device) -> Result<Value> {
        let node = ScatterNDNodeBuilder::new("write")
            .input_tensor("x", 3, DType::F32)
            .input_tensor("indices", 2, DType::I64)
            .input_tensor("updates", 1, DType::F32)
            .output_tensor("y", 3, DType::F32)
            .config(Default::default())
            .build();
        Ok(scatter_nd(&node, env, device)?.remove(0))
    }

    fn mask_env(device: &Device, mask: [bool; 4]) -> Result<Env> {
        let x = TensorData::new(vec![1.0_f32, 2.0, 3.0, 4.0], [1, 2, 2]);
        let mask_count = mask.iter().filter(|&&b| b).count();
        let mask = DynBool::from_data(TensorData::new(mask.to_vec(), [1, 2, 2]), 3, device)?;
        let indices = mask.nonzero().permute(vec![1, 0])?;
        assert_eq!(indices.dims(), [mask_count, 3]);
        let mut env = Env::new();
        env.insert("x".into(), Value::from_tensor_data(x, 3, device)?);
        env.insert("indices".into(), Value::Int(indices));
        Ok(env)
    }

    #[test]
    fn nd_mask_handles_no_matches_and_nonempty_control() -> Result<()> {
        let device = Device::default();
        for selected in [false, true] {
            let mut env = mask_env(&device, [false, selected, false, false])?;
            let values = select_mask(&env, &device, 0)?.into_tensor()?;
            assert_eq!(values.dims(), [usize::from(selected)]);
            let actual = values.clone().into_data().iter::<f32>().collect::<Vec<_>>();
            assert_eq!(actual, if selected { vec![2.] } else { vec![] });
            env.insert("updates".into(), Value::Tensor(values.full_like(9.)));
            let output = write_mask(&env, &device)?.into_tensor()?;
            assert_eq!(output.dims(), [1, 2, 2]);
            assert_eq!(
                output.into_data().iter::<f32>().collect::<Vec<_>>(),
                [1., if selected { 9. } else { 2. }, 3., 4.]
            );
        }
        Ok(())
    }

    #[test]
    fn empty_nd_indices_preserve_suffix_and_validate_inputs() -> Result<()> {
        let device = Device::default();
        let mut env = mask_env(&device, [false; 4])?;
        let wrong_kind = DynInt::from_data(TensorData::new(Vec::<i64>::new(), [0]), 1, &device)?;
        env.insert("updates".into(), Value::Int(wrong_kind));
        assert!(matches!(
            write_mask(&env, &device),
            Err(TynxError::TypeMismatch(_))
        ));
        env.insert("updates".into(), env["x"].clone());
        assert!(matches!(
            write_mask(&env, &device),
            Err(TynxError::Shape(_))
        ));
        assert!(matches!(
            select_mask(&env, &device, 1),
            Err(TynxError::Shape(_))
        ));
        for dims in [vec![0, 0], vec![0, 4], vec![1, 0, 1]] {
            let indices = DynInt::from_data(
                TensorData::new(Vec::<i64>::new(), dims.clone()),
                dims.len(),
                &device,
            )?;
            env.insert("indices".into(), Value::Int(indices));
            if dims.len() == 3 {
                let result = select_mask(&env, &device, 1)?.into_tensor()?;
                assert_eq!(result.dims(), [1, 0, 2]);
            } else {
                assert!(matches!(
                    select_mask(&env, &device, 0),
                    Err(TynxError::Shape(_))
                ));
                assert!(matches!(
                    write_mask(&env, &device),
                    Err(TynxError::Shape(_))
                ));
            }
        }
        Ok(())
    }

    type Reduce = fn(i64, i64) -> i64;
    /// Data dims, axis, indices and index dims.
    type ElementCase = ([usize; 2], usize, &'static [i64], [usize; 2]);

    const REDUCTIONS: [(ScatterNDReduction, Reduce); 4] = [
        (ScatterNDReduction::Add, |left, right| left + right),
        (ScatterNDReduction::Mul, |left, right| left * right),
        (ScatterNDReduction::Min, i64::min),
        (ScatterNDReduction::Max, i64::max),
    ];

    fn scatter_env(
        data: (&[i64], &[usize]),
        indices: (&[i64], &[usize]),
        updates: (&[i64], &[usize]),
        float: bool,
        device: &Device,
    ) -> Env {
        let numbers = |(values, dims): (&[i64], &[usize])| {
            let data = if float {
                TensorData::new(
                    values.iter().map(|&value| value as f32).collect(),
                    dims.to_vec(),
                )
            } else {
                TensorData::new(values.to_vec(), dims.to_vec())
            };
            Value::from_tensor_data(data, dims.len(), device).unwrap()
        };
        let mut env = Env::new();
        env.insert("data".into(), numbers(data));
        env.insert(
            "indices".into(),
            Value::from_tensor_data(
                TensorData::new(indices.0.to_vec(), indices.1.to_vec()),
                indices.1.len(),
                device,
            )
            .unwrap(),
        );
        env.insert("updates".into(), numbers(updates));
        env
    }

    fn output_values(mut outputs: Vec<Value>) -> Vec<f64> {
        match outputs.remove(0) {
            Value::Tensor(tensor) => tensor.into_data().iter::<f64>().collect(),
            Value::Int(tensor) => tensor
                .into_data()
                .iter::<i64>()
                .map(|value| value as f64)
                .collect(),
            other => panic!("unexpected scatter output {other:?}"),
        }
    }

    #[test]
    fn scatter_elements_applies_every_duplicate_index_of_a_reduction() {
        // The first indices cover only part of the other axis, the second cover all of it.
        let cases: [ElementCase; 2] = [
            ([3, 4], 1, &[1, 1, 1, 3, -1, 0], [2, 3]),
            ([2, 3], 0, &[0, 1, 1, 0, 1, 0, -2, 1, 0], [3, 3]),
        ];
        for device in test_devices() {
            for (data_dims, axis, indices, index_dims) in cases {
                let data = (1..=(data_dims[0] * data_dims[1]) as i64).collect::<Vec<_>>();
                let updates = (2..2 + indices.len() as i64).collect::<Vec<_>>();
                for (reduction, reduce) in REDUCTIONS {
                    let mut expected = data.clone();
                    for (flat, (&index, &update)) in indices.iter().zip(&updates).enumerate() {
                        let mut position = [flat / index_dims[1], flat % index_dims[1]];
                        position[axis] = index.rem_euclid(data_dims[axis] as i64) as usize;
                        let target = &mut expected[position[0] * data_dims[1] + position[1]];
                        *target = reduce(*target, update);
                    }
                    for float in [true, false] {
                        let dtype = if float { DType::F32 } else { DType::I64 };
                        let node = ScatterElementsNodeBuilder::new("scatter")
                            .input_tensor("data", 2, dtype)
                            .input_tensor("indices", 2, DType::I64)
                            .input_tensor("updates", 2, dtype)
                            .output_tensor("y", 2, dtype)
                            .config(ScatterElementsConfig::new(
                                axis,
                                element_reduction(&reduction),
                            ))
                            .build();
                        let env = scatter_env(
                            (&data, &data_dims),
                            (indices, &index_dims),
                            (&updates, &index_dims),
                            float,
                            &device,
                        );

                        let output = output_values(scatter_elements(&node, &env, &device).unwrap());

                        assert_eq!(
                            output,
                            expected
                                .iter()
                                .map(|&value| value as f64)
                                .collect::<Vec<_>>(),
                            "{reduction:?} along axis {axis} on {device:?}, float {float}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn scatter_nd_applies_every_duplicate_index_of_a_reduction() {
        // (data dims, indices, index dims); updates take the batch dims of the indices
        // followed by the data dims the tuples do not address.
        let cases: [([usize; 2], &[i64], &[usize]); 2] = [
            ([4, 2], &[0, 2, 0, -4], &[2, 2, 1]),
            ([3, 3], &[0, 0, 1, 2, 0, 0, -2, 2, 0, 0], &[5, 2]),
        ];
        for device in test_devices() {
            for (data_dims, indices, index_dims) in cases {
                let tuple_size = index_dims[index_dims.len() - 1];
                let slice_size = data_dims[tuple_size..].iter().product::<usize>();
                let mut update_dims = index_dims[..index_dims.len() - 1].to_vec();
                update_dims.extend(&data_dims[tuple_size..]);
                let data = (1..=(data_dims[0] * data_dims[1]) as i64).collect::<Vec<_>>();
                let updates =
                    (2..2 + (indices.len() / tuple_size * slice_size) as i64).collect::<Vec<_>>();
                for (reduction, reduce) in REDUCTIONS {
                    let mut expected = data.clone();
                    for (tuple, slice) in indices.chunks(tuple_size).zip(updates.chunks(slice_size))
                    {
                        let position =
                            tuple
                                .iter()
                                .zip(data_dims)
                                .fold(0, |position, (&index, size)| {
                                    position * size + index.rem_euclid(size as i64) as usize
                                });
                        for (offset, &update) in slice.iter().enumerate() {
                            let target = &mut expected[position * slice_size + offset];
                            *target = reduce(*target, update);
                        }
                    }
                    for float in [true, false] {
                        let dtype = if float { DType::F32 } else { DType::I64 };
                        let node = ScatterNDNodeBuilder::new("scatter")
                            .input_tensor("data", 2, dtype)
                            .input_tensor("indices", index_dims.len(), DType::I64)
                            .input_tensor("updates", update_dims.len(), dtype)
                            .output_tensor("y", 2, dtype)
                            .config(ScatterNDConfig::new(reduction.clone()))
                            .build();
                        let env = scatter_env(
                            (&data, &data_dims),
                            (indices, index_dims),
                            (&updates, &update_dims),
                            float,
                            &device,
                        );

                        let output = output_values(scatter_nd(&node, &env, &device).unwrap());

                        assert_eq!(
                            output,
                            expected
                                .iter()
                                .map(|&value| value as f64)
                                .collect::<Vec<_>>(),
                            "{reduction:?} with {tuple_size}-tuples on {device:?}, float {float}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn scatters_booleans_with_logical_reductions() {
        let data = [false, false, true, true];
        let updates = [true, false, false, true];
        let duplicated = [0, 0, 2, 2];
        let or = [true, false, true, true];
        let and = [false, false, false, true];
        let cases = [
            (
                ScatterNDReduction::None,
                [1, 3, 2, 0],
                [true, true, false, false],
            ),
            (ScatterNDReduction::Add, duplicated, or),
            (ScatterNDReduction::Max, duplicated, or),
            (ScatterNDReduction::Mul, duplicated, and),
            (ScatterNDReduction::Min, duplicated, and),
        ];
        for device in test_devices() {
            for (reduction, indices, expected) in &cases {
                let booleans = |values: [bool; 4]| {
                    Value::from_tensor_data(TensorData::new(values.to_vec(), [4]), 1, &device)
                        .unwrap()
                };
                let mut env = Env::new();
                env.insert("data".into(), booleans(data));
                env.insert("updates".into(), booleans(updates));
                let elements = ScatterElementsNodeBuilder::new("elements")
                    .input_tensor("data", 1, DType::Bool(BoolStore::Native))
                    .input_tensor("indices", 1, DType::I64)
                    .input_tensor("updates", 1, DType::Bool(BoolStore::Native))
                    .output_tensor("y", 1, DType::Bool(BoolStore::Native))
                    .config(ScatterElementsConfig::new(0, element_reduction(reduction)))
                    .build();
                env.insert(
                    "indices".into(),
                    Value::from_tensor_data(TensorData::new(indices.to_vec(), [4]), 1, &device)
                        .unwrap(),
                );
                let by_elements = scatter_elements(&elements, &env, &device).unwrap();
                let nd = ScatterNDNodeBuilder::new("nd")
                    .input_tensor("data", 1, DType::Bool(BoolStore::Native))
                    .input_tensor("indices", 2, DType::I64)
                    .input_tensor("updates", 1, DType::Bool(BoolStore::Native))
                    .output_tensor("y", 1, DType::Bool(BoolStore::Native))
                    .config(ScatterNDConfig::new(reduction.clone()))
                    .build();
                env.insert(
                    "indices".into(),
                    Value::from_tensor_data(TensorData::new(indices.to_vec(), [4, 1]), 2, &device)
                        .unwrap(),
                );
                let by_tuples = scatter_nd(&nd, &env, &device).unwrap();

                for (operator, mut output) in
                    [("ScatterElements", by_elements), ("ScatterND", by_tuples)]
                {
                    let Value::Bool(output) = output.remove(0) else {
                        panic!("{operator} returned a non-boolean value");
                    };
                    assert_eq!(
                        output.into_data().iter::<bool>().collect::<Vec<_>>(),
                        expected,
                        "{operator} {reduction:?} on {device:?}"
                    );
                }
            }
        }
    }

    fn element_reduction(reduction: &ScatterNDReduction) -> ScatterElementsReduction {
        match reduction {
            ScatterNDReduction::None => ScatterElementsReduction::None,
            ScatterNDReduction::Add => ScatterElementsReduction::Add,
            ScatterNDReduction::Mul => ScatterElementsReduction::Mul,
            ScatterNDReduction::Min => ScatterElementsReduction::Min,
            ScatterNDReduction::Max => ScatterElementsReduction::Max,
        }
    }

    #[test]
    fn maps_all_scatter_reductions() {
        assert_eq!(
            scatter_elements_update(&ScatterElementsReduction::None),
            IndexingUpdateOp::Assign
        );
        assert_eq!(
            scatter_elements_update(&ScatterElementsReduction::Add),
            IndexingUpdateOp::Add
        );
        assert_eq!(
            scatter_elements_update(&ScatterElementsReduction::Mul),
            IndexingUpdateOp::Mul
        );
        assert_eq!(
            scatter_elements_update(&ScatterElementsReduction::Min),
            IndexingUpdateOp::Min
        );
        assert_eq!(
            scatter_elements_update(&ScatterElementsReduction::Max),
            IndexingUpdateOp::Max
        );
    }
}

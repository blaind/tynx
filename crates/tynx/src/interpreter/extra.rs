//! Operators that the parser does not know.
//!
//! [`prepare_model`] moves them to a domain of their own. The parser hands over operators of a
//! domain that it does not know as they are, and this module runs them.

use burn::tensor::{DType, Device, Slice};
use onnx_ir::{CustomNode, ModelProto, ir::ArgType};

use super::{Env, gather::gather_values, resolve, visit_graphs};
use crate::{DynTensor, Result, TynxError, Value};

/// Domain of the operators of this module.
pub(super) const DOMAIN: &str = "tynx.onnx";

const ROTARY_EMBEDDING: &str = "RotaryEmbedding";
const RMS_NORMALIZATION: &str = "RMSNormalization";

pub(super) fn prepare_model(model: &mut ModelProto) -> bool {
    let mut changed = false;
    visit_graphs(model, &mut |graph| {
        for node in &mut graph.node {
            let is_extra = matches!(node.op_type.as_str(), ROTARY_EMBEDDING | RMS_NORMALIZATION);
            if is_extra && matches!(node.domain.as_str(), "" | "ai.onnx") {
                node.domain = DOMAIN.to_string();
                changed = true;
            }
        }
    });
    changed
}

/// The type of the only output. All operators here keep the type and the shape of the first input.
pub(super) fn output_type(node: &CustomNode) -> Option<ArgType> {
    node.inputs.first().map(|input| input.ty.clone())
}

pub(super) fn run(node: &CustomNode, env: &Env, device: &Device) -> Result<Vec<Value>> {
    let output = match node.op_type.as_str() {
        RMS_NORMALIZATION => rms_normalization(node, env, device)?,
        ROTARY_EMBEDDING => rotary_embedding(node, env, device)?,
        other => return Err(TynxError::UnsupportedOp(other.to_string())),
    };
    Ok(vec![Value::Tensor(output)])
}

fn tensor(node: &CustomNode, env: &Env, index: usize, device: &Device) -> Result<DynTensor> {
    resolve::at(env, &node.name, &node.inputs, index, device)?.into_tensor()
}

/// `x / sqrt(mean(x * x) + epsilon) * scale` over the dimensions from `axis` on.
fn rms_normalization(node: &CustomNode, env: &Env, device: &Device) -> Result<DynTensor> {
    let input = tensor(node, env, 0, device)?;
    let scale = tensor(node, env, 1, device)?;
    let dims = input.dims();
    let axis = node.attrs.get_i64("axis").unwrap_or(-1);
    let first = usize::try_from(if axis < 0 {
        axis + dims.len() as i64
    } else {
        axis
    })
    .ok()
    .filter(|axis| *axis < dims.len())
    .ok_or_else(|| {
        TynxError::Shape(format!(
            "RMSNormalization axis {axis} is outside of input {dims:?}"
        ))
    })?;
    let epsilon = node.attrs.get_f32("epsilon").unwrap_or(1e-5);
    let dtype = input.dtype();
    let computed = match node.attrs.get_i64("stash_type").unwrap_or(1) {
        1 if matches!(dtype, DType::F16 | DType::BF16) => DType::F32,
        _ => dtype,
    };
    let input = input.cast(computed);
    let axes = (first..dims.len()).collect::<Vec<_>>();
    let mean = input.clone().powi_scalar(2).mean_dims(&axes);
    let normalized = input.div_broadcast(mean.add_scalar(f64::from(epsilon)).sqrt())?;
    let scale_dims = scale.dims();
    let output = normalized.cast(dtype).mul_broadcast(scale.cast(dtype))?;
    if output.dims() != dims {
        return Err(TynxError::Shape(format!(
            "RMSNormalization scale {scale_dims:?} does not fit input {dims:?}"
        )));
    }
    Ok(output)
}

/// Rotate pairs of values by the angle of their position in the sequence.
fn rotary_embedding(node: &CustomNode, env: &Env, device: &Device) -> Result<DynTensor> {
    let wrong = |reason: String| TynxError::Shape(format!("RotaryEmbedding {reason}"));
    let setting = |name: &str| {
        let value = node.attrs.get_i64(name).unwrap_or(0);
        usize::try_from(value).map_err(|_| wrong(format!("{name} is {value}")))
    };
    let input = tensor(node, env, 0, device)?;
    let dims = input.dims();
    // The heads are the second dimension of four, or a part of the last one of three.
    let (input, heads_axis, sequence) = match dims[..] {
        [_, _, sequence, _] => (input, 1, sequence),
        [batch, sequence, hidden] => {
            let heads = setting("num_heads")?;
            if heads == 0 || hidden % heads != 0 {
                return Err(wrong(format!(
                    "cannot split input {dims:?} into {heads} heads"
                )));
            }
            let split = vec![batch, sequence, heads, hidden / heads];
            (input.reshape(split)?, 2, sequence)
        }
        _ => {
            return Err(wrong(format!(
                "needs an input of rank 3 or 4, got {dims:?}"
            )));
        }
    };
    let [batch, head] = [dims[0], input.dims()[3]];
    let rotated = match setting("rotary_embedding_dim")? {
        0 => head,
        rotated => rotated,
    };
    if rotated == 0 || rotated % 2 != 0 || rotated > head {
        return Err(wrong(format!("cannot rotate {rotated} of {head} values")));
    }
    let half = rotated / 2;

    let positions = match node.inputs.get(3).filter(|input| !input.is_optional()) {
        Some(input) => Some(resolve::input_at(env, input, 3, device)?),
        None => None,
    };
    let angles = |index: usize| {
        let mut cache = tensor(node, env, index, device)?;
        if let Some(positions) = &positions {
            if cache.rank() != 2 {
                return Err(wrong(format!(
                    "needs a table of rank 2, got {:?}",
                    cache.dims()
                )));
            }
            let table = Value::Tensor(cache);
            cache = gather_values(table, positions.clone(), 0, device)?.into_tensor()?;
        }
        let dims = cache.dims();
        let [batches, steps, values] = dims[..] else {
            return Err(wrong(format!("needs angles of rank 3, got {dims:?}")));
        };
        if batches != batch || steps != sequence || values < half {
            return Err(wrong(format!(
                "needs angles [{batch}, {sequence}, {half}], got {dims:?}"
            )));
        }
        let mut per_head = vec![batches, steps, half];
        per_head.insert(heads_axis, 1);
        last(cache, 0, half, 1).reshape(per_head)
    };
    let (cos, sin) = (angles(1)?, angles(2)?);

    let is_interleaved = setting("interleaved")? != 0;
    let (first, second) = if is_interleaved {
        (
            last(input.clone(), 0, rotated, 2),
            last(input.clone(), 1, rotated, 2),
        )
    } else {
        (
            last(input.clone(), 0, half, 1),
            last(input.clone(), half, rotated, 1),
        )
    };
    let real = cos
        .clone()
        .mul_broadcast(first.clone())?
        .sub_broadcast(sin.clone().mul_broadcast(second.clone())?)?;
    let imaginary = sin
        .mul_broadcast(first)?
        .add_broadcast(cos.mul_broadcast(second)?)?;
    let mut parts = if is_interleaved {
        let mut dims = input.dims();
        dims[3] = rotated;
        vec![DynTensor::stack(vec![real, imaginary], 4)?.reshape(dims)?]
    } else {
        vec![real, imaginary]
    };
    if rotated < head {
        parts.push(last(input, rotated, head, 1));
    }
    DynTensor::concat(parts, 3)?.reshape(dims)
}

/// Values `from..to` of the last dimension, every `step`th of them.
fn last(tensor: DynTensor, from: usize, to: usize, step: isize) -> DynTensor {
    let mut slices = vec![Slice::full(); tensor.rank()];
    slices[tensor.rank() - 1] = Slice::new(from as isize, Some(to as isize), step);
    tensor.slice(&slices)
}

//! ONNX NonMaxSuppression.

use burn::tensor::{DType, Device, TensorData};
use onnx_ir::node::non_max_suppression::{BoxFormat, NonMaxSuppressionNode};

use super::{Env, resolve};
use crate::{DynInt, Result, Scalar, TynxError, Value, workspace::check_result};

/// Select boxes by score that do not overlap a better one of their class too much.
///
/// Every decision depends on the one before it, so this runs on the host.
pub(super) fn non_max_suppression(
    node: &NonMaxSuppressionNode,
    env: &Env,
    device: &Device,
) -> Result<Vec<Value>> {
    let tensor = |index| resolve::at(env, &node.name, &node.inputs, index, device)?.into_tensor();
    let (boxes, scores) = (tensor(0)?, tensor(1)?);
    let (box_dims, score_dims) = (boxes.dims(), scores.dims());
    let ([batches, count, 4], [score_batches, classes, score_count]) =
        (&box_dims[..], &score_dims[..])
    else {
        return Err(misfit(&box_dims, &score_dims));
    };
    if batches != score_batches || count != score_count {
        return Err(misfit(&box_dims, &score_dims));
    }
    let number = |index: usize| -> Result<Option<f64>> {
        if node
            .inputs
            .get(index)
            .is_none_or(|input| input.is_optional())
        {
            return Ok(None);
        }
        one_number(resolve::setting(
            env,
            &node.name,
            &node.inputs,
            index,
            device,
        )?)
        .map(Some)
    };
    // Without a limit, ONNX selects nothing.
    let limit = number(2)?.map_or(0, |limit| limit.max(0.0) as usize);
    let max_overlap = number(3)?.unwrap_or(0.0) as f32;
    let min_score = number(4)?.map(|score| score as f32);
    if !(0.0..=1.0).contains(&max_overlap) {
        return Err(TynxError::Shape(format!(
            "NonMaxSuppression iou_threshold {max_overlap} is not between 0 and 1"
        )));
    }
    let is_center = matches!(node.config.center_point_box, Some(BoxFormat::Center));
    let boxes = boxes.read()?.iter::<f32>().collect::<Vec<_>>();
    let scores = scores.read()?.iter::<f32>().collect::<Vec<_>>();
    let corners = boxes
        .as_chunks()
        .0
        .iter()
        .map(|&sides| Corners::new(sides, is_center))
        .collect::<Vec<_>>();

    let mut selected = Vec::new();
    for batch in 0..*batches {
        let corners = &corners[batch * count..][..*count];
        for class in 0..*classes {
            let scores = &scores[(batch * classes + class) * count..][..*count];
            let mut order = (0..*count)
                .filter(|&index| min_score.is_none_or(|min| scores[index] > min))
                .collect::<Vec<_>>();
            order.sort_by(|&left, &right| scores[right].total_cmp(&scores[left]));
            let mut kept = Vec::<usize>::new();
            for index in order {
                if kept.len() == limit {
                    break;
                }
                let overlaps =
                    |&other: &usize| corners[index].overlap(&corners[other]) > max_overlap;
                if !kept.iter().any(overlaps) {
                    // The number of rows depends on the selections so far.
                    check_result(&[selected.len() / 3 + 1, 3], DType::I64, device)?;
                    kept.push(index);
                    selected.extend([batch as i64, class as i64, index as i64]);
                }
            }
        }
    }
    let dims = [selected.len() / 3, 3];
    check_result(&dims, DType::I64, device)?;
    let selected = DynInt::from_data(TensorData::new(selected, dims), 2, device)?;
    Ok(vec![Value::Int(selected)])
}

fn misfit(boxes: &[usize], scores: &[usize]) -> TynxError {
    TynxError::Shape(format!(
        "NonMaxSuppression needs boxes [batch, count, 4] and scores [batch, class, count], got {boxes:?} and {scores:?}"
    ))
}

fn one_number(value: Value) -> Result<f64> {
    let first = match value {
        Value::Tensor(tensor) => tensor.read()?.iter::<f64>().next(),
        Value::Int(tensor) => tensor
            .read()?
            .iter::<i64>()
            .next()
            .map(|value| value as f64),
        Value::Shape(values) => values.first().map(|value| *value as f64),
        Value::Scalar(Scalar::F64(value)) => Some(value),
        Value::Scalar(Scalar::I64(value)) => Some(value as f64),
        _ => None,
    };
    first.ok_or_else(|| {
        TynxError::TypeMismatch("NonMaxSuppression needs a number for its limits".to_string())
    })
}

/// A box by its smallest and largest coordinates.
#[derive(Debug, Clone, Copy)]
struct Corners {
    low: [f32; 2],
    high: [f32; 2],
}

impl Corners {
    /// `sides` are the middle and the size, or any two opposite corners.
    fn new([a, b, c, d]: [f32; 4], is_center: bool) -> Self {
        let ends = if is_center {
            [[a - c / 2.0, a + c / 2.0], [b - d / 2.0, b + d / 2.0]]
        } else {
            [[a, c], [b, d]]
        };
        Self {
            low: ends.map(|[start, end]| start.min(end)),
            high: ends.map(|[start, end]| start.max(end)),
        }
    }

    fn area(&self) -> f32 {
        (self.high[0] - self.low[0]) * (self.high[1] - self.low[1])
    }

    /// Area of both boxes over the area of either.
    fn overlap(&self, other: &Self) -> f32 {
        let side = |axis: usize| {
            (self.high[axis].min(other.high[axis]) - self.low[axis].max(other.low[axis])).max(0.0)
        };
        let both = side(0) * side(1);
        if both <= 0.0 {
            return 0.0;
        }
        both / (self.area() + other.area() - both)
    }
}

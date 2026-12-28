//! Bounded ONNX Einsum execution through reductions and batched matrix multiplication.

use std::collections::{BTreeMap, HashSet};

use burn::tensor::Device;
use onnx_ir::{ArgType, Argument, node::einsum::EinsumNode};

use super::{Env, resolve, shape};
use crate::{DynTensor, Result, TynxError, Value, workspace::check_result};

pub(super) fn einsum(node: &EinsumNode, env: &Env, device: &Device) -> Result<Vec<Value>> {
    if node.inputs.len() != 2 {
        return Err(TynxError::UnsupportedOp(format!(
            "Einsum with {} operands",
            node.inputs.len()
        )));
    }
    let ranks = [
        operand_rank(&node.inputs[0])?,
        operand_rank(&node.inputs[1])?,
    ];
    let parsed = expand_ellipsis(&node.config.equation, ranks)
        .and_then(|equation| ParsedEinsum::parse(&equation))
        .map_err(|error| {
            TynxError::UnsupportedOp(format!("Einsum '{}': {error}", node.config.equation))
        })?;
    let left = resolve::at(env, &node.name, &node.inputs, 0, device)?.into_tensor()?;
    let right = resolve::at(env, &node.name, &node.inputs, 1, device)?.into_tensor()?;
    if let Some(dims) = parsed.output_dims(&left.dims(), &right.dims()) {
        check_result(&dims, left.dtype(), device)?;
    }
    let output = execute_two(left, right, &parsed)?;
    if parsed.output.is_empty() {
        return Ok(vec![shape::reshape_value(
            Value::Tensor(output),
            Vec::new(),
            device,
        )?]);
    }
    Ok(vec![Value::Tensor(output)])
}

fn operand_rank(argument: &Argument) -> Result<usize> {
    match &argument.ty {
        ArgType::Tensor(tensor) => Ok(tensor.rank),
        ArgType::ScalarNative(_) | ArgType::ScalarTensor(_) => Ok(0),
        other => Err(TynxError::TypeMismatch(format!(
            "Einsum operand must be a tensor or scalar, got {other:?}"
        ))),
    }
}

/// Labels of a two-operand einsum equation without ellipsis or repeated input labels.
struct ParsedEinsum {
    lhs: Vec<char>,
    rhs: Vec<char>,
    output: Vec<char>,
}

impl ParsedEinsum {
    /// Parse the explicit (`ij,jk->ik`) or implicit (`ij,jk`) form. The implicit output is the
    /// alphabetically sorted set of labels that appear exactly once across the inputs.
    fn parse(equation: &str) -> std::result::Result<Self, String> {
        let equation: String = equation.chars().filter(|c| !c.is_whitespace()).collect();
        if equation.contains("...") {
            return Err("ellipsis is not supported".to_string());
        }
        let (inputs, output) = match equation.split_once("->") {
            Some((inputs, output)) => (inputs, output.chars().collect()),
            None => (
                equation.as_str(),
                singleton_labels(&equation.replace(',', "")),
            ),
        };
        let terms: Vec<&str> = inputs.split(',').collect();
        let [lhs, rhs] = terms.as_slice() else {
            return Err(format!("expected exactly 2 inputs, got {}", terms.len()));
        };
        let lhs: Vec<char> = lhs.chars().collect();
        let rhs: Vec<char> = rhs.chars().collect();
        if let Some(c) = lhs
            .iter()
            .chain(&rhs)
            .chain(&output)
            .find(|c| !c.is_ascii_lowercase())
        {
            return Err(format!(
                "invalid character '{c}'; only lowercase letters are allowed"
            ));
        }
        if has_duplicates(&lhs) || has_duplicates(&rhs) {
            return Err("repeated input labels (trace) are not supported".to_string());
        }
        if has_duplicates(&output) {
            return Err("repeated output labels".to_string());
        }
        if let Some(c) = output.iter().find(|c| !lhs.contains(c) && !rhs.contains(c)) {
            return Err(format!("output label '{c}' is not found in any input"));
        }
        Ok(Self { lhs, rhs, output })
    }

    /// The shape of the result, if the operands have the ranks of the equation.
    fn output_dims(&self, lhs: &[usize], rhs: &[usize]) -> Option<Vec<usize>> {
        let size = |label: &char| {
            let find = |labels: &[char], dims: &[usize]| {
                let axis = labels.iter().position(|other| other == label)?;
                dims.get(axis).copied()
            };
            find(&self.lhs, lhs).or_else(|| find(&self.rhs, rhs))
        };
        self.output.iter().map(size).collect()
    }

    fn select(&self, from_lhs: bool, in_other: bool, in_output: bool) -> Vec<char> {
        let (labels, other) = if from_lhs {
            (&self.lhs, &self.rhs)
        } else {
            (&self.rhs, &self.lhs)
        };
        labels
            .iter()
            .filter(|c| other.contains(c) == in_other && self.output.contains(c) == in_output)
            .copied()
            .collect()
    }

    fn batch_axes(&self) -> Vec<char> {
        self.select(true, true, true)
    }

    fn contraction_axes(&self) -> Vec<char> {
        self.select(true, true, false)
    }

    fn free_lhs_axes(&self) -> Vec<char> {
        self.select(true, false, true)
    }

    fn free_rhs_axes(&self) -> Vec<char> {
        self.select(false, false, true)
    }

    fn reduced_lhs_axes(&self) -> Vec<char> {
        self.select(true, false, false)
    }

    fn reduced_rhs_axes(&self) -> Vec<char> {
        self.select(false, false, false)
    }
}

/// Replace each `...` with unused lowercase labels sized from the operand ranks. An implicit
/// equation becomes explicit, with the ellipsis labels leading the output as ONNX specifies.
fn expand_ellipsis(equation: &str, ranks: [usize; 2]) -> std::result::Result<String, String> {
    let equation: String = equation.chars().filter(|c| !c.is_whitespace()).collect();
    if !equation.contains("...") {
        return Ok(equation);
    }
    let (inputs, output) = match equation.split_once("->") {
        Some((inputs, output)) => (inputs, Some(output)),
        None => (equation.as_str(), None),
    };
    let terms: Vec<&str> = inputs.split(',').collect();
    if terms.len() != ranks.len() {
        return Err(format!(
            "{} input terms but {} input tensors",
            terms.len(),
            ranks.len()
        ));
    }

    let mut ellipsis_rank = None;
    for (term, &rank) in terms.iter().zip(&ranks) {
        if term.contains("...") {
            let explicit = term.len() - 3;
            let width = rank.checked_sub(explicit).ok_or_else(|| {
                format!("term '{term}' has {explicit} explicit labels but input has rank {rank}")
            })?;
            if ellipsis_rank.is_some_and(|previous| previous != width) {
                return Err("inconsistent ellipsis dimensions".to_string());
            }
            ellipsis_rank = Some(width);
        }
    }
    let Some(width) = ellipsis_rank else {
        return Ok(equation);
    };

    let used: HashSet<char> = equation.chars().filter(char::is_ascii_lowercase).collect();
    let available: Vec<char> = ('a'..='z').filter(|c| !used.contains(c)).collect();
    if available.len() < width {
        return Err(format!(
            "not enough free labels for {width} ellipsis dimensions"
        ));
    }
    let labels: String = available[..width].iter().collect();
    let output = match output {
        Some(output) => output.to_string(),
        None => {
            let expanded = terms
                .iter()
                .map(|term| term.replace("...", &labels))
                .collect::<String>();
            format!(
                "{labels}{}",
                singleton_labels(&expanded).into_iter().collect::<String>()
            )
        }
    };
    Ok(format!("{inputs}->{output}").replace("...", &labels))
}

fn singleton_labels(labels: &str) -> Vec<char> {
    let mut counts = BTreeMap::new();
    for c in labels.chars() {
        *counts.entry(c).or_insert(0_usize) += 1;
    }
    counts
        .into_iter()
        .filter_map(|(c, count)| (count == 1).then_some(c))
        .collect()
}

fn has_duplicates(labels: &[char]) -> bool {
    let mut seen = HashSet::new();
    labels.iter().any(|c| !seen.insert(c))
}

fn label_permutation(current: &[char], desired: &[char]) -> Result<Vec<usize>> {
    desired
        .iter()
        .map(|desired| {
            current
                .iter()
                .position(|current| current == desired)
                .ok_or_else(|| TynxError::Shape(format!("Einsum axis '{desired}' was not found")))
        })
        .collect()
}

fn sum_out(
    mut tensor: DynTensor,
    labels: &[char],
    reduced: &[char],
) -> Result<(DynTensor, Vec<char>)> {
    let mut labels = labels.to_vec();
    for reduced_label in reduced {
        if let Some(axis) = labels.iter().position(|label| label == reduced_label) {
            tensor = tensor.sum_dims(&[axis]);
            let mut dims = tensor.dims();
            dims.remove(axis);
            if dims.is_empty() {
                dims.push(1);
            }
            tensor = tensor.reshape(dims)?;
            labels.remove(axis);
        }
    }
    Ok((tensor, labels))
}

fn checked_product(dims: &[usize]) -> Result<usize> {
    dims.iter().try_fold(1_usize, |product, dimension| {
        product
            .checked_mul(*dimension)
            .ok_or_else(|| TynxError::Shape(format!("Einsum shape product overflow: {dims:?}")))
    })
}

fn execute_two(left: DynTensor, right: DynTensor, parsed: &ParsedEinsum) -> Result<DynTensor> {
    let batch = parsed.batch_axes();
    let contraction = parsed.contraction_axes();
    let free_left = parsed.free_lhs_axes();
    let free_right = parsed.free_rhs_axes();
    let (left, left_labels) = sum_out(left, &parsed.lhs, &parsed.reduced_lhs_axes())?;
    let (right, right_labels) = sum_out(right, &parsed.rhs, &parsed.reduced_rhs_axes())?;

    let left_order = batch
        .iter()
        .chain(&free_left)
        .chain(&contraction)
        .copied()
        .collect::<Vec<_>>();
    let right_order = batch
        .iter()
        .chain(&contraction)
        .chain(&free_right)
        .copied()
        .collect::<Vec<_>>();
    let left = left.permute(label_permutation(&left_labels, &left_order)?)?;
    let right = right.permute(label_permutation(&right_labels, &right_order)?)?;

    let batch_count = batch.len();
    let free_left_count = free_left.len();
    let contraction_count = contraction.len();
    let free_right_count = free_right.len();
    let left_dims = left.dims();
    let right_dims = right.dims();
    let batch_dims = left_dims[..batch_count].to_vec();
    let free_left_dims = left_dims[batch_count..batch_count + free_left_count].to_vec();
    let free_right_dims = right_dims
        [batch_count + contraction_count..batch_count + contraction_count + free_right_count]
        .to_vec();
    let batch_size = checked_product(&batch_dims)?;
    let rows = checked_product(&free_left_dims)?;
    let shared = checked_product(&left_dims[batch_count + free_left_count..])?;
    let columns = checked_product(&free_right_dims)?;

    let left = left.reshape(vec![batch_size, rows, shared])?;
    let right = right.reshape(vec![batch_size, shared, columns])?;
    let output = left.matmul(right)?;
    let mut output_dims = batch_dims;
    output_dims.extend(free_left_dims);
    output_dims.extend(free_right_dims);
    if output_dims.is_empty() {
        return output.reshape(vec![1]);
    }
    let output_labels = batch
        .iter()
        .chain(&free_left)
        .chain(&free_right)
        .copied()
        .collect::<Vec<_>>();
    output
        .reshape(output_dims)?
        .permute(label_permutation(&output_labels, &parsed.output)?)
}

#[cfg(test)]
mod tests {
    use burn::tensor::TensorData;
    use onnx_ir::{
        DType,
        node::einsum::{EinsumConfig, EinsumNodeBuilder},
    };

    use super::*;
    use crate::Scalar;

    #[test]
    fn contracts_an_inner_product_to_a_scalar() {
        let node = EinsumNodeBuilder::new("einsum")
            .input_tensor("left", 1, DType::F32)
            .input_tensor("right", 1, DType::F32)
            .output_scalar_tensor("output", DType::F32)
            .config(EinsumConfig {
                equation: "i,i->".to_string(),
            })
            .build();
        let device = Device::default();
        let mut env = Env::new();
        env.insert(
            "left".into(),
            Value::from_tensor_data(TensorData::new(vec![1.0_f32, 2.0, 3.0], [3]), 1, &device)
                .unwrap(),
        );
        env.insert(
            "right".into(),
            Value::from_tensor_data(TensorData::new(vec![4.0_f32, 5.0, 6.0], [3]), 1, &device)
                .unwrap(),
        );

        let output = einsum(&node, &env, &device).unwrap();

        assert!(matches!(
            output.as_slice(),
            [Value::Scalar(Scalar::F64(value))] if (*value - 32.0).abs() < 1e-6
        ));
    }
}

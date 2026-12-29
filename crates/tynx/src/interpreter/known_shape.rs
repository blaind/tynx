//! The shapes of values that the parser gets wrong.
//!
//! onnx-ir 0.22 gives the output of some operators the fixed dimensions of the input, although the
//! operator changes them. With them its simplifier turns `Shape -> Gather` behind such an operator
//! into a wrong number, and other operators take wrong settings from them. So [`prepare_model`]
//! puts a node behind each of these operators that passes the value on, and [`NodeTypes`] tells
//! the parser the shape. Dimensions that are not certain are computed in the run.

use std::collections::HashSet;

use onnx_ir::{
    AttributeProto, AttributeType, CustomNode, CustomOpInference, DType, GraphProto, HookCoverage,
    ModelProto, NodeProto, ProcessError, TensorDataExt,
    ir::{ArgType, Argument, TensorType},
};

use super::{extra, recurrent::lengths, resize::scaled_size, visit_graphs};

/// Domain of the nodes that pass a value on. Their inputs are the value, the input of the
/// operator before it, and the settings of that operator that decide the shape.
pub(super) const DOMAIN: &str = "tynx.shape";

const PADDED: &str = "Padded";
const REPEATED: &str = "Repeated";
const SCALED: &str = "Scaled";
const SIZED: &str = "Sized";
const SLICED: &str = "Sliced";
/// A convolution that pads its input so far that only the strides make it smaller.
const STRIDED: &str = "Strided";
/// What a Loop collects from its iterations, which has one dimension more than each of them.
const COLLECTED: &str = "Collected";
const UNKNOWN: &str = "Unknown";

/// Attribute with the number of dimensions of a collected value.
const RANK: &str = "rank";

/// Put a node behind every operator whose output shape the parser may get wrong.
pub(super) fn prepare_model(model: &mut ModelProto) -> bool {
    let mut changed = false;
    visit_graphs(model, &mut |graph| changed |= prepare_graph(graph));
    changed
}

fn prepare_graph(graph: &mut GraphProto) -> bool {
    let embedded = graph.initializer.iter().map(|tensor| &tensor.name);
    let computed = graph
        .node
        .iter()
        .filter(|node| node.op_type == "Constant")
        .flat_map(|node| &node.output);
    let constants = embedded.chain(computed).cloned().collect::<HashSet<_>>();
    let mut changed = false;
    let mut nodes = Vec::with_capacity(graph.node.len());
    for mut node in std::mem::take(&mut graph.node) {
        // The parser takes an empty name at the end for steps that only the run knows.
        while node.op_type == "Slice" && node.input.last().is_some_and(String::is_empty) {
            node.input.pop();
            changed = true;
        }
        let mut passes = Vec::new();
        if let Some((rule, settings)) = rule(&node, &constants) {
            let input = node.input.first().cloned().unwrap_or_default();
            let collected = collected_ranks(&node);
            let outputs = node.output.iter_mut().enumerate();
            for (index, output) in outputs.filter(|(_, name)| !name.is_empty()) {
                let name = output.clone();
                output.push_str("__tynx_before_shape");
                let mut pass = NodeProto::new();
                pass.domain = DOMAIN.to_string();
                pass.op_type = rule.to_string();
                pass.input = vec![output.clone()];
                if rule != UNKNOWN {
                    pass.input.push(input.clone());
                    pass.input.extend(settings.iter().cloned());
                    let decides = |attribute: &&AttributeProto| {
                        matches!(attribute.name.as_str(), "pads" | "paddings" | "strides")
                    };
                    pass.attribute = node.attribute.iter().filter(decides).cloned().collect();
                }
                if let Some(rank) = collected.get(index).copied().flatten() {
                    pass.op_type = COLLECTED.to_string();
                    let mut attribute = AttributeProto::new();
                    attribute.name = RANK.to_string();
                    attribute.type_ = AttributeType::INT.into();
                    attribute.i = rank as i64;
                    pass.attribute.push(attribute);
                }
                pass.output = vec![name];
                passes.push(pass);
            }
        }
        changed |= !passes.is_empty();
        nodes.push(node);
        nodes.append(&mut passes);
    }
    graph.node = nodes;
    changed
}

/// The numbers of dimensions of the outputs that a Loop collects, if its body declares them.
///
/// The parser gives such an output the dimensions of one iteration, so a negative axis behind it
/// would count from the wrong end.
fn collected_ranks(node: &NodeProto) -> Vec<Option<usize>> {
    let body = node
        .attribute
        .iter()
        .find(|attribute| attribute.name == "body");
    let Some(body) = body.filter(|_| node.op_type == "Loop") else {
        return Vec::new();
    };
    // The body gets the iteration, a condition and the state, and returns a condition, the new
    // state and what is collected.
    let states = body.g.input.len().saturating_sub(2);
    let ranks = body
        .g
        .output
        .iter()
        .skip(1)
        .enumerate()
        .map(|(index, output)| {
            let shape = output.type_.as_ref()?.tensor_type().shape.as_ref();
            shape
                .filter(|_| index >= states)
                .map(|shape| shape.dim.len() + 1)
        });
    ranks.collect()
}

/// The rule for the output shape of an operator, with the settings that the rule needs, or `None`
/// if the parser gets the shape right.
fn rule(node: &NodeProto, constants: &HashSet<String>) -> Option<(&'static str, Vec<String>)> {
    if !matches!(node.domain.as_str(), "" | "ai.onnx") {
        return None;
    }
    let input = |index: usize| node.input.get(index).filter(|name| !name.is_empty());
    let known = |index| {
        input(index)
            .filter(|name| constants.contains(*name))
            .cloned()
    };
    let unknown = (UNKNOWN, Vec::new());
    let by = |rule, setting: Option<String>| {
        setting.map_or((UNKNOWN, Vec::new()), |setting| (rule, vec![setting]))
    };
    let rule = match node.op_type.as_str() {
        "Pad" => match (input(1), known(1), input(3), known(3)) {
            (None, ..) => (PADDED, Vec::new()),
            (_, Some(pads), None, _) => (PADDED, vec![pads]),
            (_, Some(pads), _, Some(axes)) => (PADDED, vec![pads, axes]),
            _ => unknown,
        },
        "Tile" => by(REPEATED, known(1)),
        // Before opset 11 the scales were the second input.
        "Resize" if node.input.len() == 2 => by(SCALED, known(1)),
        "Resize" if input(3).is_some() => by(SIZED, known(3)),
        "Resize" => by(SCALED, known(2)),
        // Without axes before the steps, the parser would keep the dimensions of the input.
        "Slice" if input(3).is_none() && input(4).is_some() => unknown,
        "Slice" if (1..5).all(|index| input(index).is_none() || known(index).is_some()) => {
            return None;
        }
        "Slice" => by(SLICED, known(3)),
        "ConvTranspose" if known(1).is_none() => unknown,
        "Conv"
            if node.attribute.iter().any(|attribute| {
                attribute.name == "auto_pad" && attribute.s.starts_with(b"SAME_")
            }) =>
        {
            (STRIDED, Vec::new())
        }
        "If" | "Loop" | "Scan" => unknown,
        _ => return None,
    };
    Some(rule)
}

/// Tells the parser the types of nodes that it does not know.
#[derive(Debug)]
pub(crate) struct NodeTypes;

impl CustomOpInference for NodeTypes {
    fn coverage(&self, _: &str, _: &str, _: usize) -> HookCoverage {
        HookCoverage::Covered
    }

    fn infer(&self, node: &CustomNode) -> Result<Option<Vec<ArgType>>, ProcessError> {
        if node.domain == DOMAIN {
            return Ok(Some(vec![passed_type(node)]));
        }
        // Both keep the type of their first input.
        if [extra::DOMAIN, lengths::DOMAIN].contains(&node.domain.as_str()) {
            return Ok(extra::output_type(node).map(|ty| vec![ty]));
        }
        // An operator that Tynx does not run is an error of the run. Until then its type is the
        // declared one or a guess, as it is in the parser without a hook.
        let guess = node.inputs.first().map(|input| input.ty.clone());
        let types = node.outputs.iter().map(|output| match &guess {
            Some(guess) if output.ty == ArgType::default() => guess.clone(),
            _ => output.ty.clone(),
        });
        Ok(Some(types.collect()))
    }
}

/// The type of a passed value, with the dimensions that are certain.
fn passed_type(node: &CustomNode) -> ArgType {
    let dims = || {
        let input = match &node.inputs.get(1)?.ty {
            ArgType::Tensor(tensor) => tensor.static_shape.clone()?,
            ArgType::Shape(length) => vec![Some(*length)],
            _ => return None,
        };
        dims_after(node, input)
    };
    match &node.inputs[0].ty {
        ArgType::Tensor(tensor) if node.op_type == COLLECTED => {
            let rank = node
                .attrs
                .get_i64(RANK)
                .and_then(|rank| usize::try_from(rank).ok());
            ArgType::Tensor(TensorType {
                dtype: tensor.dtype,
                rank: rank.unwrap_or(tensor.rank),
                static_shape: None,
            })
        }
        ArgType::Tensor(tensor) => ArgType::Tensor(TensorType {
            static_shape: dims().filter(|dims| dims.len() == tensor.rank),
            ..tensor.clone()
        }),
        // A list of sizes. The parser says its length, too.
        ArgType::Shape(_) if node.op_type != UNKNOWN => match dims().as_deref() {
            Some([Some(length)]) => ArgType::Shape(*length),
            _ => ArgType::Tensor(TensorType {
                dtype: DType::I64,
                rank: 1,
                static_shape: None,
            }),
        },
        other => other.clone(),
    }
}

/// The dimensions behind an operator with an input of the dimensions `dims`.
fn dims_after(node: &CustomNode, mut dims: Vec<Option<usize>>) -> Option<Vec<Option<usize>>> {
    let rank = dims.len();
    let setting = |index: usize| node.inputs.get(index).map(integers);
    let axis = |axis: i64| {
        let axis = if axis < 0 { axis + rank as i64 } else { axis };
        usize::try_from(axis).ok().filter(|axis| *axis < rank)
    };
    match node.op_type.as_str() {
        PADDED => {
            let attribute = |name| node.attrs.get_i64s(name).map(<[i64]>::to_vec);
            let pads = match setting(2) {
                Some(pads) => pads?,
                None => attribute("pads").or_else(|| attribute("paddings"))?,
            };
            let axes = setting(3).unwrap_or_else(|| Some((0..rank as i64).collect()))?;
            if pads.len() != 2 * axes.len() {
                return None;
            }
            for (index, padded) in axes.iter().enumerate() {
                let dim = &mut dims[axis(*padded)?];
                let added = pads[index].checked_add(pads[index + axes.len()])?;
                *dim = dim.and_then(|dim| usize::try_from(dim as i64 + added).ok());
            }
        }
        REPEATED => {
            let repeats = setting(2)??;
            if repeats.len() != rank {
                return None;
            }
            for (dim, repeat) in dims.iter_mut().zip(repeats) {
                *dim = dim.and_then(|dim| dim.checked_mul(usize::try_from(repeat).ok()?));
            }
        }
        SCALED => {
            let scales = node.inputs.get(2)?.value()?.to_f32_vec().ok()?;
            if scales.len() != rank {
                return None;
            }
            for (dim, scale) in dims.iter_mut().zip(scales) {
                *dim = dim.map(|dim| {
                    if scale == 1.0 {
                        dim
                    } else {
                        scaled_size(dim, scale) as usize
                    }
                });
            }
        }
        SIZED => {
            let sizes = setting(2)??;
            dims = sizes
                .iter()
                .map(|size| usize::try_from(*size).ok())
                .collect();
        }
        SLICED => {
            for sliced in setting(2)?? {
                dims[axis(sliced)?] = None;
            }
        }
        STRIDED => {
            // The channels come from the weights, which the parser knows.
            dims[1] = *node.inputs[0].ty.static_shape()?.get(1)?;
            let strides = node.attrs.get_i64s("strides");
            for (index, dim) in dims.iter_mut().skip(2).enumerate() {
                let stride = strides.map_or(Some(1), |strides| strides.get(index).copied())?;
                let stride = usize::try_from(stride).ok().filter(|stride| *stride > 0)?;
                *dim = dim.map(|dim| dim.div_ceil(stride));
            }
        }
        _ => return None,
    }
    Some(dims)
}

fn integers(argument: &Argument) -> Option<Vec<i64>> {
    argument.value()?.to_i64_vec().ok()
}

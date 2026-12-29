//! Lengths of the sequences in a batch.
//!
//! The parser refuses them, and the operators here take them. So [`prepare_model`] hides them
//! from the parser in a node that passes the sequences on, and [`restore`] puts them back.

use std::collections::HashMap;

use onnx_ir::{
    GraphProto, Node, NodeProto,
    ir::{Argument, OnnxGraph},
};

use crate::interpreter::names::Names;

/// Domain of the node that holds the lengths. Its inputs are the sequences and their lengths.
pub(in crate::interpreter) const DOMAIN: &str = "tynx.lengths";

/// Input of LSTM, GRU and RNN with the lengths.
const LENGTHS: usize = 4;

pub(in crate::interpreter) fn prepare_graph(graph: &mut GraphProto, names: &mut Names) -> bool {
    let mut changed = false;
    let mut nodes = Vec::with_capacity(graph.node.len());
    for mut node in std::mem::take(&mut graph.node) {
        let is_recurrent = matches!(node.op_type.as_str(), "LSTM" | "GRU" | "RNN")
            && matches!(node.domain.as_str(), "" | "ai.onnx");
        if is_recurrent && node.input.get(LENGTHS).is_some_and(|name| !name.is_empty()) {
            let lengths = std::mem::take(&mut node.input[LENGTHS]);
            let named = node.output.iter().find(|name| !name.is_empty());
            let output = named.map_or("", String::as_str);
            let sequences = names.fresh(&format!("{output}__tynx_sequences"));
            let mut holder = NodeProto::new();
            holder.domain = DOMAIN.to_string();
            holder.op_type = "Lengths".to_string();
            holder.input = vec![node.input[0].clone(), lengths];
            holder.output = vec![sequences.clone()];
            node.input[0] = sequences;
            nodes.push(holder);
            changed = true;
        }
        nodes.push(node);
    }
    graph.node = nodes;
    changed
}

/// Give the operators of a parsed graph the lengths back.
pub(in crate::interpreter) fn restore(graph: &mut OnnxGraph) {
    let lengths = graph
        .nodes
        .iter()
        .filter_map(|node| match node {
            Node::Custom(node) if node.domain == DOMAIN => {
                Some((node.outputs[0].name.clone(), node.inputs[1].clone()))
            }
            _ => None,
        })
        .collect::<HashMap<_, _>>();
    let restore_input = |inputs: &mut Vec<Argument>| {
        let Some(lengths) = inputs.first().and_then(|input| lengths.get(&input.name)) else {
            return;
        };
        while inputs.len() <= LENGTHS {
            let mut absent = lengths.clone();
            absent.name = String::new();
            absent.value_source = onnx_ir::ir::ValueSource::Optional;
            inputs.push(absent);
        }
        inputs[LENGTHS] = lengths.clone();
    };
    for node in &mut graph.nodes {
        match node {
            Node::Lstm(node) => restore_input(&mut node.inputs),
            Node::Gru(node) => restore_input(&mut node.inputs),
            Node::Rnn(node) => restore_input(&mut node.inputs),
            _ => {}
        }
    }
}

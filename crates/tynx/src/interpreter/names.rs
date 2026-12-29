//! Names of values that the parser would take for each other.
//!
//! onnx-ir writes them in small letters, with `_` for everything else, so `a` and `A` are one value
//! for it. It also calls the outputs of its own nodes `relu1_out1`, and does not look whether the
//! model has a value of that name. Both give wrong numbers without an error. [`make_distinct`]
//! renames such values before the parser runs, and [`Names`] finds free names for new ones.

use std::collections::{BTreeSet, HashMap, hash_map::Entry};

use onnx_ir::{GraphProto, ModelProto};

/// The names in a model, by what the parser makes of them.
pub(super) struct Names {
    owners: HashMap<String, String>,
    /// How many names each wish has tried. Without it, many equal wishes would start over.
    tried: HashMap<String, usize>,
}

impl Names {
    /// `wanted`, or that with a number behind it if the model or an earlier rewrite has it.
    pub fn fresh(&mut self, wanted: &str) -> String {
        let tried = self.tried.entry(parsed(wanted)).or_default();
        loop {
            *tried += 1;
            let name = match *tried {
                1 => wanted.to_string(),
                number => format!("{wanted}_{number}"),
            };
            if let Entry::Vacant(entry) = self.owners.entry(parsed(&name)) {
                entry.insert(name.clone());
                return name;
            }
        }
    }
}

/// Rename the values that the parser would take for others. Returns all names of the model, and the
/// old name of each value with a new one.
pub(super) fn make_distinct(model: &mut ModelProto) -> (Names, HashMap<String, String>) {
    let mut owners = HashMap::<String, String>::new();
    let mut unclear = BTreeSet::new();
    if let Some(graph) = model.graph.as_ref() {
        visit_definitions(graph, &mut |name| {
            let parsed = parsed(name);
            if is_own_name(&parsed) {
                unclear.insert(name.to_string());
            }
            match owners.entry(parsed) {
                Entry::Vacant(entry) => {
                    entry.insert(name.to_string());
                }
                Entry::Occupied(owner) if owner.get() == name => {}
                // The one that the parser would not change keeps its name. Otherwise it would be
                // the name of one input in the graph and of another one outside.
                Entry::Occupied(mut owner) if owner.key() == name => {
                    unclear.insert(owner.insert(name.to_string()));
                }
                Entry::Occupied(_) => {
                    unclear.insert(name.to_string());
                }
            }
        });
    }
    let mut names = Names {
        owners,
        tried: HashMap::new(),
    };
    let new_names: HashMap<String, String> = unclear
        .into_iter()
        .map(|old| {
            let new = names.fresh(&format!("{old}__tynx_value"));
            (old, new)
        })
        .collect();
    if let (false, Some(graph)) = (new_names.is_empty(), model.graph.as_mut()) {
        rename(graph, &new_names);
    }
    let old_names = new_names.into_iter().map(|(old, new)| (new, old));
    (names, old_names.collect())
}

/// Every name that a value gets in a graph or in the bodies inside of it.
fn visit_definitions(graph: &GraphProto, visit: &mut impl FnMut(&str)) {
    let inputs = graph.input.iter().map(|value| &value.name);
    let weights = graph.initializer.iter().map(|tensor| &tensor.name);
    let sparse = graph.sparse_initializer.iter();
    let sparse = sparse.map(|tensor| &tensor.values.name);
    let computed = graph.node.iter().flat_map(|node| &node.output);
    let names = inputs.chain(weights).chain(sparse).chain(computed);
    for name in names.filter(|name| !name.is_empty()) {
        visit(name);
    }
    let attributes = graph.node.iter().flat_map(|node| &node.attribute);
    for body in attributes.filter_map(|attribute| attribute.g.as_ref()) {
        visit_definitions(body, visit);
    }
}

fn rename(graph: &mut GraphProto, new_names: &HashMap<String, String>) {
    let change = |name: &mut String| {
        if let Some(new) = new_names.get(name) {
            name.clone_from(new);
        }
    };
    let declared = [&mut graph.input, &mut graph.output, &mut graph.value_info];
    for value in declared.into_iter().flatten() {
        change(&mut value.name);
    }
    for tensor in &mut graph.initializer {
        change(&mut tensor.name);
    }
    for tensor in &mut graph.sparse_initializer {
        if let Some(values) = tensor.values.as_mut() {
            change(&mut values.name);
        }
    }
    for node in &mut graph.node {
        node.input
            .iter_mut()
            .chain(&mut node.output)
            .for_each(change);
        let attributes = node.attribute.iter_mut();
        for body in attributes.filter_map(|attribute| attribute.g.as_mut()) {
            rename(body, new_names);
        }
    }
}

/// A name as the parser writes it: words of small letters and digits with one `_` between them.
fn parsed(name: &str) -> String {
    let mut parsed = String::with_capacity(name.len() + 1);
    let mut was_small = false;
    for (index, character) in name.char_indices() {
        let is_word = character.is_ascii_alphanumeric();
        let begins_word = !is_word || character.is_ascii_uppercase() && was_small;
        // Another sign in front of the name is left out, but a `_` stays.
        if begins_word && !parsed.ends_with('_') && (index > 0 || character == '_') {
            parsed.push('_');
        }
        if is_word {
            parsed.push(character.to_ascii_lowercase());
        }
        was_small = character.is_ascii_lowercase();
    }
    let length = parsed.trim_end_matches('_').len().max(1);
    parsed.truncate(length);
    if parsed.starts_with(|first: char| first.is_ascii_digit()) {
        parsed.insert(0, '_');
    }
    parsed
}

/// Whether the parser can give a name like this to a value: `relu1_out1`, `relu1_out1_const` for
/// one that it computed itself, and `matmul1_k_corrected` in a rewritten attention.
fn is_own_name(parsed: &str) -> bool {
    let is_digit = |character: char| character.is_ascii_digit();
    parsed.split_once('_').is_some_and(|(node, value)| {
        let output = value.strip_prefix("out");
        node.ends_with(is_digit)
            && (output.is_some_and(|number| number.starts_with(is_digit)) || value == "k_corrected")
    })
}

#[cfg(test)]
mod tests {
    use onnx_ir::{NodeProto, OnnxGraphBuilder, ValueInfoProto};
    use protobuf::Message;

    use super::*;

    fn node(operator: &str, inputs: &[&str], output: &str) -> NodeProto {
        let mut node = NodeProto::new();
        node.op_type = operator.to_string();
        node.input = inputs.iter().map(|name| name.to_string()).collect();
        node.output = vec![output.to_string()];
        node
    }

    fn value(name: &str) -> ValueInfoProto {
        let mut value = ValueInfoProto::new();
        value.name = name.to_string();
        let kind = value.type_.mut_or_insert_default().mut_tensor_type();
        kind.elem_type = 1;
        let shape = kind.shape.mut_or_insert_default();
        shape.dim.push(Default::default());
        value
    }

    fn model(inputs: &[&str], nodes: Vec<NodeProto>) -> ModelProto {
        let mut model = ModelProto::new();
        model.opset_import.push(Default::default());
        model.opset_import[0].version = 21;
        let graph = model.graph.mut_or_insert_default();
        graph.input = inputs.iter().map(|name| value(name)).collect();
        graph.output = nodes
            .last()
            .map(|node| value(&node.output[0]))
            .into_iter()
            .collect();
        graph.node = nodes;
        model
    }

    /// The rule here has to be the one of the parser, also after an update.
    #[test]
    fn names_are_written_as_the_parser_writes_them() {
        for name in [
            "a",
            "A",
            "aB",
            "AB",
            "aBC",
            "a1B",
            "a.b",
            "a::b",
            "a__b",
            "_a",
            "__a",
            ".a",
            ":Ab",
            "a_",
            "a..",
            "1a",
            "_1a",
            "onnx::Add_1",
            "/layer.0/Add_output_0",
            "x\u{e9}y",
            "_",
            "é1",
        ] {
            let model = model(&[name], vec![node("Relu", &[name], "out")]);
            let bytes = model.write_to_bytes().unwrap();
            let graph = OnnxGraphBuilder::new().parse_bytes(&bytes).unwrap();
            assert_eq!(parsed(name), graph.inputs[0].name, "{name}");
        }
    }

    #[test]
    fn only_values_that_the_parser_confuses_get_another_name() {
        let clear = vec![
            node("Relu", &["x"], "layer_1"),
            node("Relu", &["layer_1"], "_x"),
        ];
        let mut clear = model(&["x"], clear);
        let before = clear.clone();
        assert!(make_distinct(&mut clear).1.is_empty());
        assert_eq!(clear, before);

        // `a.b` comes first, but `a_b` keeps its name.
        let nodes = vec![
            node("Relu", &["A"], "a.b"),
            node("Add", &["a.b", "relu1_out1"], "a_b"),
        ];
        let mut unclear = model(&["A", "relu1_out1"], nodes);
        let (mut names, old) = make_distinct(&mut unclear);
        let graph = &unclear.graph;
        let inputs: Vec<_> = graph
            .input
            .iter()
            .map(|value| value.name.as_str())
            .collect();
        assert_eq!(inputs, ["A", "relu1_out1__tynx_value"]);
        assert_eq!(
            graph.node[1].input,
            ["a.b__tynx_value", "relu1_out1__tynx_value"]
        );
        assert_eq!(graph.node[1].output, ["a_b"]);
        assert_eq!(old["a.b__tynx_value"], "a.b");
        assert_eq!(old.len(), 2);

        assert_eq!(names.fresh("A::b"), "A::b_2");
        assert_eq!(names.fresh("A::b"), "A::b_3");
        assert_eq!(names.fresh("other"), "other");

        for name in [
            "relu1_out1",
            "conv2d12_out3",
            "add1_out1_const",
            "matmul1_k_corrected",
        ] {
            assert!(is_own_name(name), "{name}");
        }
        for name in [
            "relu1",
            "relu_out1",
            "relu1_out",
            "relu1_output_0",
            "block_relu1_out1",
            "_out1",
        ] {
            assert!(!is_own_name(name), "{name}");
        }
    }
}

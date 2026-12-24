//! What a run holds between graph steps.

use std::collections::HashMap;

use onnx_ir::ir::Node;

use crate::{Env, Result, TynxError, Value};

/// Bytes of the tensor values that a run holds between graph steps.
pub(crate) struct Workspace {
    limit: u64,
    live: u64,
    counted: HashMap<String, u64>,
}

impl Workspace {
    pub(crate) fn new(limit: u64, inputs: &Env) -> Self {
        let mut workspace = Self::holding(limit, 0);
        for (name, value) in inputs {
            workspace.insert(name, value);
        }
        workspace
    }

    fn holding(limit: u64, live: u64) -> Self {
        Self {
            limit,
            live,
            counted: HashMap::new(),
        }
    }

    /// The workspace of a control-flow body of this graph, whose operator holds `bytes` more.
    pub(crate) fn of_body(&self, bytes: u64) -> Self {
        Self::holding(self.limit, self.live.saturating_add(bytes))
    }

    pub(crate) fn insert(&mut self, name: &str, value: &Value) {
        let bytes = value_bytes(value);
        if let Some(previous) = self.counted.insert(name.to_string(), bytes) {
            self.live = self.live.saturating_sub(previous);
        }
        self.live = self.live.saturating_add(bytes);
    }

    pub(crate) fn remove(&mut self, name: &str) {
        if let Some(bytes) = self.counted.remove(name) {
            self.live = self.live.saturating_sub(bytes);
        }
    }

    /// Fail if the run holds more than its limit after `node`.
    pub(crate) fn check(&self, node: &Node) -> Result<()> {
        if self.live <= self.limit {
            return Ok(());
        }
        let results = node.outputs().iter();
        let needed = results.filter_map(|output| self.counted.get(&output.name));
        Err(TynxError::WorkspaceLimit {
            node: node.name().to_string(),
            live_bytes: self.live,
            needed_bytes: needed.fold(0, |sum, &bytes| sum.saturating_add(bytes)),
            limit: self.limit,
        })
    }
}

/// Bytes that a value counts in a workspace.
pub(crate) fn value_bytes(value: &Value) -> u64 {
    let (dims, element) = match value {
        Value::Tensor(tensor) => (tensor.dims(), tensor.dtype().size()),
        Value::Int(tensor) => (tensor.dims(), tensor.dtype().size()),
        Value::Bool(tensor) => (tensor.dims(), tensor.dtype().size()),
        Value::Scalar(_) | Value::Shape(_) => return 0,
    };
    dims.iter().fold(element as u64, |bytes, &dim| {
        bytes.saturating_mul(dim as u64)
    })
}

//! What a run holds, and what the next operator may add to it.
//!
//! An allocation that fails ends the program, so a result that is too large has to be refused
//! before it is computed. A run with a limit counts the values that it holds in a [`Workspace`]
//! and announces them with a [`Room`] while an operator runs. The operator knows the shape of its
//! results as soon as it has read its settings, and passes it to [`check_results`]. A size that no
//! allocation can have is an error in every run.

use std::{cell::Cell, collections::HashMap};

use burn::tensor::{DType, Device};
use onnx_ir::ir::Node;

use crate::{Env, Result, TynxError, Value, device::is_host, tensor::stored_dtype};

/// Bytes of the tensor values that a run holds between graph steps.
pub(crate) struct Workspace {
    limit: u64,
    live: u64,
    // Of the live bytes, those of values that no node after the current one reads.
    dying: u64,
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
            dying: 0,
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

    /// Name the values that go away with the node that runs next.
    pub(crate) fn set_dying<'a>(&mut self, names: impl Iterator<Item = &'a str>) {
        let bytes = names.filter_map(|name| self.counted.get(name));
        self.dying = bytes.fold(0, |sum, &bytes| sum.saturating_add(bytes));
    }

    pub(crate) fn remove(&mut self, name: &str) {
        if let Some(bytes) = self.counted.remove(name) {
            self.live = self.live.saturating_sub(bytes);
        }
    }

    /// The bytes that the next results may use.
    pub(crate) fn room(&self) -> Room {
        Room {
            held: self.live.saturating_sub(self.dying),
            limit: self.limit,
        }
    }

    /// Inputs are the entire workspace when the graph has no nodes.
    pub(crate) fn check_inputs(&self) -> Result<()> {
        if self.live > self.limit {
            return Err(TynxError::WorkspaceLimit {
                node: "graph inputs".to_string(),
                live_bytes: self.live,
                needed_bytes: self.live,
                limit: self.limit,
            });
        }
        Ok(())
    }

    /// Fail if the run holds more than its limit after `node`.
    ///
    /// The operators refuse results before they compute them, see [`check_results`]. This is left
    /// for inputs that exceed the limit and for single numbers.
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

/// Bytes that a run keeps while an operator runs, and its limit.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Room {
    held: u64,
    limit: u64,
}

impl Room {
    /// The room that is left if the operator itself holds `bytes`.
    pub(crate) fn without(self, bytes: u64) -> Self {
        Self {
            held: self.held.saturating_add(bytes),
            ..self
        }
    }

    fn refuse(self, needed: u64) -> TynxError {
        TynxError::WorkspaceLimit {
            // Whoever runs the node fills it in.
            node: String::new(),
            live_bytes: self.held.saturating_add(needed),
            needed_bytes: needed,
            limit: self.limit,
        }
    }
}

thread_local! {
    // The room of the operator on this thread. Operators run without interruption, also in an
    // asynchronous run.
    static ROOM: Cell<Option<Room>> = const { Cell::new(None) };
}

/// Makes a room the calling thread's until dropped, then restores the one before it.
pub(crate) struct RoomScope {
    previous: Option<Room>,
}

impl RoomScope {
    pub(crate) fn enter(room: Option<Room>) -> Self {
        Self {
            previous: ROOM.replace(room),
        }
    }
}

impl Drop for RoomScope {
    fn drop(&mut self) {
        ROOM.set(self.previous);
    }
}

/// Whether the operator on this thread has a limit for its results.
pub(crate) fn is_limited() -> bool {
    ROOM.get().is_some()
}

/// Refuse the results of an operator if they do not fit beside what the run holds.
///
/// The shapes must be those of the results and nothing more: the run counts the results
/// themselves after the operator, and a run that fits must not fail here.
pub(crate) fn check_results(results: &[(&[usize], DType)], device: &Device) -> Result<()> {
    let (mut needed, mut largest) = (0_u64, 0_u64);
    for (dims, dtype) in results {
        let bytes = result_bytes(dims, *dtype, device)?;
        needed = needed.saturating_add(bytes);
        largest = largest.max(bytes);
    }
    match ROOM.get() {
        Some(room) if room.held.saturating_add(needed) > room.limit => Err(room.refuse(needed)),
        _ => check_address(largest, device),
    }
}

/// Refuse one result, see [`check_results`].
pub(crate) fn check_result(dims: &[usize], dtype: DType, device: &Device) -> Result<()> {
    check_results(&[(dims, dtype)], device)
}

/// Refuse a value that an operator only needs on the way if it exceeds the limit on its own.
///
/// What an operator allocates does not count, so a run may exceed its limit by some of it. But a
/// product or a broadcast can be of any size, like a result.
pub(crate) fn check_step(dims: &[usize], dtype: DType, device: &Device) -> Result<()> {
    let bytes = tensor_bytes(dims, dtype)?;
    match ROOM.get() {
        Some(room) if bytes > room.limit => Err(room.refuse(bytes)),
        _ => check_address(bytes, device),
    }
}

/// Refuse a tensor that no allocation can hold.
pub(crate) fn check_tensor(dims: &[usize], dtype: DType, device: &Device) -> Result<()> {
    check_address(tensor_bytes(dims, dtype)?, device)
}

fn result_bytes(dims: &[usize], dtype: DType, device: &Device) -> Result<u64> {
    // A result without dimensions is a number on the host.
    if dims.is_empty() {
        return Ok(0);
    }
    let stored = match dtype {
        DType::Bool(_) if is_limited() => device.settings().bool_dtype.into(),
        dtype => stored_dtype(dtype, device),
    };
    tensor_bytes(dims, stored)
}

fn tensor_bytes(dims: &[usize], dtype: DType) -> Result<u64> {
    if dims.contains(&0) {
        return Ok(0);
    }
    dims.iter()
        .try_fold(dtype.size() as u64, |bytes, &dim| {
            bytes.checked_mul(dim as u64)
        })
        .ok_or_else(|| {
            TynxError::Shape(format!(
                "a tensor of shape {dims:?} is too large for any memory"
            ))
        })
}

fn check_address(bytes: u64, device: &Device) -> Result<()> {
    // Rust allocates at most half of the address space at once.
    let is_addressable =
        isize::try_from(bytes).is_ok() || (usize::try_from(bytes).is_ok() && !is_host(device));
    if is_addressable {
        return Ok(());
    }
    Err(TynxError::Shape(format!(
        "a tensor of {bytes} bytes is larger than this program can address"
    )))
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

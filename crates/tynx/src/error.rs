//! Errors returned while loading and running models.

/// Errors returned by Tynx.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TynxError {
    /// An ONNX model could not be parsed or type-checked.
    #[error("failed to parse or type-check ONNX: {0}")]
    Parse(String),

    /// The model contains an operator that Tynx does not support.
    #[error("unsupported operator: {0}")]
    UnsupportedOp(String),

    /// A tensor rank exceeds the maximum supported rank.
    #[error("tensor rank {rank} exceeds the maximum supported rank {max}")]
    RankOverflow {
        /// Requested tensor rank.
        rank: usize,
        /// Highest rank implemented by the runtime.
        max: usize,
    },

    /// A tensor could not be promoted to the requested rank.
    #[error("cannot promote rank {from} to {to}")]
    RankPromote { from: usize, to: usize },

    /// A named value was not present in the runtime environment.
    #[error("value '{0}' not found in environment")]
    MissingValue(String),

    /// A prepared session received a tensor allocated on another device.
    #[error("input '{name}' is on {actual}, but the prepared session uses {expected}")]
    DeviceMismatch {
        /// Input name.
        name: String,
        /// Prepared device.
        expected: String,
        /// Input tensor device.
        actual: String,
    },

    /// An eager operation received tensors allocated on different physical devices.
    #[error("{operation} requires tensors on the same device, got {left} and {right}")]
    TensorDeviceMismatch {
        /// Operation that rejected the tensors.
        operation: String,
        /// Left or primary tensor device.
        left: String,
        /// Right or secondary tensor device.
        right: String,
    },

    /// A device reported an asynchronous execution failure.
    #[error("asynchronous device error: {0}")]
    AsynchronousDevice(String),

    /// Waiting for queued device work failed.
    #[error("device synchronization failed: {0}")]
    DeviceSynchronization(String),

    /// An external tensor capability, descriptor, or lifecycle contract was invalid.
    #[error("external tensor error: {0}")]
    ExternalTensor(String),

    /// A value had an unexpected type.
    #[error("type mismatch: {0}")]
    TypeMismatch(String),

    /// A shape or index computation was invalid.
    #[error("shape error: {0}")]
    Shape(String),

    /// A tensor index was outside the valid range.
    #[error("{0}")]
    Index(String),

    /// Mutable model state is already participating in another serialized operation.
    #[error("state is busy: {0}")]
    StateBusy(String),

    /// An operator failed during a run.
    #[error("{operator} node '{node}': {source}")]
    Node {
        /// Name of the node in the model, or the parser's name if the model's is unknown.
        node: String,
        /// Operator that failed.
        operator: String,
        /// What went wrong. A failure inside a control-flow body names that node in turn.
        source: Box<TynxError>,
    },

    /// A run stopped because its cancel token was cancelled.
    #[error("run cancelled")]
    Cancelled,

    /// The values a run would hold between graph steps exceed its workspace limit.
    ///
    /// The node has not computed its results.
    #[error(
        "node '{node}' needs {needed_bytes} bytes and the run holds {held}, above the workspace limit of {limit} bytes",
        held = .live_bytes.saturating_sub(*.needed_bytes)
    )]
    WorkspaceLimit {
        /// Node that needs too much. A node inside a control-flow body follows the name of the
        /// node with that body and ` > `.
        node: String,
        /// Bytes of tensor values that would be alive after that node: what the run holds and
        /// `needed_bytes`.
        live_bytes: u64,
        /// Bytes that the node needs for its results, or for one value on the way to them.
        needed_bytes: u64,
        /// Configured limit in bytes.
        limit: u64,
    },
}

impl From<onnx_ir::Error> for TynxError {
    fn from(error: onnx_ir::Error) -> Self {
        Self::Parse(error.to_string())
    }
}

impl TynxError {
    /// The error itself, without the nodes that [`TynxError::Node`] adds around it.
    pub fn cause(&self) -> &Self {
        match self {
            Self::Node { source, .. } => source.cause(),
            error => error,
        }
    }
}

/// A result returned by Tynx.
pub type Result<T> = std::result::Result<T, TynxError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_context() {
        let error = TynxError::RankPromote { from: 4, to: 2 };

        assert_eq!(error.to_string(), "cannot promote rank 4 to 2");

        let error = TynxError::RankOverflow { rank: 7, max: 6 };
        assert_eq!(
            error.to_string(),
            "tensor rank 7 exceeds the maximum supported rank 6"
        );

        let error = TynxError::StateBusy("parameter publication".to_string());
        assert_eq!(error.to_string(), "state is busy: parameter publication");
    }

    #[test]
    fn converts_onnx_errors() {
        let error = TynxError::from(onnx_ir::Error::MissingOpsetVersion);

        assert_eq!(
            error,
            TynxError::Parse(
                "ONNX model uses default-domain operators but its opset_import declares no \
                 version for the default domain (\"\" or \"ai.onnx\")"
                    .to_string()
            )
        );
    }
}

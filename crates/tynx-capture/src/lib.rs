#![forbid(unsafe_code)]

//! Binding-neutral graph capture and replay.
//!
//! This crate owns the small runtime IR used by every future frontend. It intentionally contains
//! no Python callbacks: a frontend records tensor inputs, stable parameter-slot reads, and Tynx
//! operations once, then [`Graph::run`] replays the complete graph in Rust.

use std::{collections::HashSet, fmt::Debug, rc::Rc};

use tynx_core::{DType, Device, Distribution, DynTensor, Result, Slice, TynxError, Value};
use tynx_train::{ParamId, ParameterContract, ParameterSlot, backward_slots};

/// Rust-only optimizer action retained by a captured whole-step program.
///
/// Implementations may share native optimizer state with a language binding, but replay never
/// invokes a Python callback.
pub trait CapturedOptimizer: Debug {
    /// Apply one update using gradients already accumulated in the retained parameter slots.
    fn step(&self) -> Result<()>;
}

/// Native multi-input/multi-output operation retained by a captured graph.
///
/// Implementations own only Rust state and may wrap an imported model executor. Replay never
/// invokes a language callback.
pub trait CapturedOperation: Debug {
    /// Execute the operation using values in declared input order.
    fn run(&self, inputs: &[Value], tracking: bool) -> Result<Vec<Value>>;

    /// Return the fixed number of outputs produced by [`Self::run`].
    fn output_count(&self) -> usize;

    /// Return stable parameter and buffer slots read by this operation.
    fn state_slots(&self) -> Vec<ParameterSlot> {
        Vec::new()
    }
}

/// Identifier of a value produced by one graph node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ValueId(usize);

impl ValueId {
    /// Return the zero-based node index.
    pub fn index(self) -> usize {
        self.0
    }
}

/// Exact tensor signature used by the first capture cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSignature {
    shape: Vec<usize>,
    dtype: DType,
    device: Device,
}

impl TensorSignature {
    /// Capture the shape, dtype, and device of a tensor.
    pub fn from_tensor(tensor: &DynTensor) -> Self {
        Self {
            shape: tensor.dims(),
            dtype: tensor.dtype(),
            device: tensor.device(),
        }
    }

    /// Capture the shape, dtype, and device of any device tensor value.
    pub fn from_value(value: &Value) -> Result<Self> {
        let signature = match value {
            Value::Tensor(tensor) => Self {
                shape: tensor.dims(),
                dtype: tensor.dtype(),
                device: tensor.device(),
            },
            Value::Int(tensor) => Self {
                shape: tensor.dims(),
                dtype: tensor.dtype(),
                device: tensor.device(),
            },
            Value::Bool(tensor) => Self {
                shape: tensor.dims(),
                dtype: tensor.dtype(),
                device: tensor.device(),
            },
            Value::Scalar(_) | Value::Shape(_) => {
                return Err(TynxError::TypeMismatch(
                    "capture inputs must be device tensors".to_string(),
                ));
            }
        };
        Ok(signature)
    }

    /// Return the exact captured shape.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Return the captured element type.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Return the captured execution device.
    pub fn device(&self) -> &Device {
        &self.device
    }

    fn validate_value(&self, value: &Value, label: &str) -> Result<()> {
        let actual = Self::from_value(value)?;
        if actual != *self {
            return Err(TynxError::TypeMismatch(format!(
                "captured {label} expected shape {:?}, dtype {:?}, and device {:?}, got shape {:?}, dtype {:?}, and device {:?}",
                self.shape, self.dtype, self.device, actual.shape, actual.dtype, actual.device,
            )));
        }
        Ok(())
    }
}

/// Unary operations supported by the initial runtime IR.
#[derive(Debug, Clone, PartialEq)]
pub enum UnaryOp {
    /// Arithmetic negation.
    Negate,
    /// Rectified linear activation.
    Relu,
    /// Logistic activation.
    Sigmoid,
    /// Elementwise sine.
    Sin,
    /// Elementwise cosine.
    Cos,
    /// Hyperbolic tangent activation.
    Tanh,
    /// Natural exponential.
    Exp,
    /// Natural logarithm.
    Log,
    /// Elementwise square root.
    Sqrt,
    /// Gaussian error linear unit.
    Gelu,
    /// Add a trace-time scalar constant.
    AddScalar(f64),
    /// Subtract a trace-time scalar constant.
    SubtractScalar(f64),
    /// Subtract the tensor from a trace-time scalar constant.
    ReverseSubtractScalar(f64),
    /// Multiply by a trace-time scalar constant.
    MultiplyScalar(f64),
    /// Divide by a trace-time scalar constant.
    DivideScalar(f64),
    /// Divide a trace-time scalar constant by the tensor.
    ReverseDivideScalar(f64),
    /// Raise the tensor to a trace-time scalar exponent.
    PowerScalar(f64),
    /// Raise a trace-time scalar base to the tensor.
    ReversePowerScalar(f64),
    /// Numerically stable log-softmax along one axis.
    LogSoftmax(usize),
    /// Numerically stable softmax along one axis.
    Softmax(usize),
    /// Clamp to optional trace-time scalar bounds.
    Clamp {
        /// Optional lower bound.
        min: Option<f64>,
        /// Optional upper bound.
        max: Option<f64>,
    },
    /// Reshape without changing element order.
    Reshape(Vec<usize>),
    /// Broadcast singleton dimensions to a larger shape.
    Expand(Vec<usize>),
    /// Materialize repetitions along every dimension.
    Repeat(Vec<usize>),
    /// Permute all tensor axes.
    Permute(Vec<usize>),
    /// Slice and reshape using a trace-time basic Python index specification.
    Slice {
        /// One normalized slice for each input dimension.
        slices: Vec<Slice>,
        /// Binding-visible output shape, including inserted singleton dimensions.
        output_shape: Vec<usize>,
    },
    /// Sum selected axes and apply the binding-visible output shape.
    Sum {
        /// Reduced axes.
        dims: Vec<usize>,
        /// Final shape after keepdim/rank-one-floor handling.
        output_shape: Vec<usize>,
    },
    /// Average selected axes and apply the binding-visible output shape.
    Mean {
        /// Reduced axes.
        dims: Vec<usize>,
        /// Final shape after keepdim/rank-one-floor handling.
        output_shape: Vec<usize>,
    },
    /// Rank-4 NCHW max pooling.
    MaxPool2d {
        /// Spatial kernel size.
        kernel_size: [usize; 2],
        /// Spatial stride.
        stride: [usize; 2],
        /// Symmetric spatial padding.
        padding: [usize; 2],
        /// Spatial dilation.
        dilation: [usize; 2],
        /// Whether to use ceiling output-size calculation.
        ceil_mode: bool,
    },
    /// Rank-4 NCHW average pooling.
    AvgPool2d {
        /// Spatial kernel size.
        kernel_size: [usize; 2],
        /// Spatial stride.
        stride: [usize; 2],
        /// Symmetric spatial padding.
        padding: [usize; 2],
        /// Whether padded values contribute to the divisor.
        count_include_pad: bool,
        /// Whether to use ceiling output-size calculation.
        ceil_mode: bool,
    },
    /// Rank-4 NCHW adaptive average pooling.
    AdaptiveAvgPool2d {
        /// Exact spatial output size.
        output_size: [usize; 2],
    },
    /// Training-mode Dropout driven by the device's advancing native RNG stream.
    Dropout(f64),
    /// Detached categorical sampling using Gumbel-max over the final dimension.
    CategoricalSample {
        /// Optional explicit seed applied before every execution.
        seed: Option<u64>,
    },
}

/// Binary operations supported by the initial runtime IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    /// Broadcasted addition.
    Add,
    /// Broadcasted subtraction.
    Subtract,
    /// Broadcasted multiplication.
    Multiply,
    /// Broadcasted division.
    Divide,
    /// Matrix multiplication.
    Matmul,
    /// Elementwise floating-point exponentiation.
    Power,
    /// Elementwise minimum.
    Minimum,
    /// Elementwise maximum.
    Maximum,
    /// Detached Normal sampling with an optional explicit seed.
    NormalSample {
        /// Optional seed applied before every execution.
        seed: Option<u64>,
    },
}

#[derive(Debug, Clone)]
enum Node {
    Input(usize),
    Parameter(ParameterGuard),
    Unary {
        op: UnaryOp,
        input: ValueId,
    },
    Binary {
        op: BinaryOp,
        left: ValueId,
        right: ValueId,
    },
    Gather {
        input: ValueId,
        dim: usize,
        indices: ValueId,
        validate_indices: bool,
    },
    Embedding {
        weight: ValueId,
        indices: ValueId,
        padding_idx: Option<usize>,
        validate_indices: bool,
    },
    IndexSelect {
        input: ValueId,
        dim: usize,
        indices: ValueId,
        allow_negative: bool,
    },
    Conv2d {
        input: ValueId,
        weight: ValueId,
        bias: Option<ValueId>,
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    },
    Combine {
        inputs: Vec<ValueId>,
        dim: usize,
        stack: bool,
    },
    Split {
        input: ValueId,
        sizes: Vec<usize>,
        dim: usize,
    },
    Operation {
        operation: Rc<dyn CapturedOperation>,
        inputs: Vec<ValueId>,
        guards: Vec<ParameterGuard>,
    },
    Output {
        producer: ValueId,
        output: usize,
    },
}

#[derive(Debug, Clone)]
enum NodeValue {
    Tensor(Box<Value>),
    Outputs(Vec<Value>),
    /// Dropped after its last read, so the operation reading it last holds its only handle.
    Released,
}

#[derive(Debug, Clone)]
enum Effect {
    ZeroGrad(Vec<ParameterSlot>),
    Backward {
        loss: ValueId,
        parameters: Vec<ParameterSlot>,
    },
    OptimizerStep(Rc<dyn CapturedOptimizer>),
}

#[derive(Debug, Clone)]
struct PositionedEffect {
    before_node: usize,
    effect: Effect,
}

#[derive(Debug, Clone)]
struct ParameterGuard {
    slot: ParameterSlot,
    contract: ParameterContract,
    structure_generation: u64,
}

impl ParameterGuard {
    fn validate(&self) -> Result<()> {
        let actual_generation = self.slot.structure_generation();
        let actual_contract = self.slot.contract();
        if actual_generation != self.structure_generation || actual_contract != self.contract {
            return Err(TynxError::TypeMismatch(format!(
                "captured parameter {} changed structure: expected generation {} and contract {:?}, got generation {} and contract {:?}",
                self.slot.id().get(),
                self.structure_generation,
                self.contract,
                actual_generation,
                actual_contract,
            )));
        }
        Ok(())
    }
}

/// Builder used by a frontend while executing its first eager call.
#[derive(Debug, Default)]
pub struct GraphBuilder {
    nodes: Vec<Node>,
    input_signatures: Vec<TensorSignature>,
    effects: Vec<PositionedEffect>,
}

impl GraphBuilder {
    /// Create an empty graph builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one exact-signature runtime input.
    pub fn input(&mut self, tensor: &DynTensor) -> ValueId {
        self.input_value(&Value::Tensor(tensor.clone()))
            .expect("floating-point tensors are valid capture inputs")
    }

    /// Record one exact-signature runtime tensor input of any supported dtype.
    pub fn input_value(&mut self, value: &Value) -> Result<ValueId> {
        let input = self.input_signatures.len();
        self.input_signatures
            .push(TensorSignature::from_value(value)?);
        Ok(self.push(Node::Input(input)))
    }

    /// Record a read from a stable parameter slot.
    pub fn parameter(&mut self, slot: ParameterSlot) -> ValueId {
        let guard = ParameterGuard {
            contract: slot.contract(),
            structure_generation: slot.structure_generation(),
            slot,
        };
        self.push(Node::Parameter(guard))
    }

    /// Record a unary operation.
    pub fn unary(&mut self, op: UnaryOp, input: ValueId) -> Result<ValueId> {
        self.require_value(input)?;
        Ok(self.push(Node::Unary { op, input }))
    }

    /// Record a binary operation.
    pub fn binary(&mut self, op: BinaryOp, left: ValueId, right: ValueId) -> Result<ValueId> {
        self.require_value(left)?;
        self.require_value(right)?;
        Ok(self.push(Node::Binary { op, left, right }))
    }

    /// Record differentiable floating-point gather with integer indices.
    pub fn gather(&mut self, input: ValueId, dim: usize, indices: ValueId) -> Result<ValueId> {
        self.gather_with_validation(input, dim, indices, false)
    }

    /// Record differentiable floating-point gather whose derived indices are checked at replay.
    pub fn gather_checked(
        &mut self,
        input: ValueId,
        dim: usize,
        indices: ValueId,
    ) -> Result<ValueId> {
        self.gather_with_validation(input, dim, indices, true)
    }

    fn gather_with_validation(
        &mut self,
        input: ValueId,
        dim: usize,
        indices: ValueId,
        validate_indices: bool,
    ) -> Result<ValueId> {
        self.require_value(input)?;
        self.require_value(indices)?;
        Ok(self.push(Node::Gather {
            input,
            dim,
            indices,
            validate_indices,
        }))
    }

    /// Record embedding lookup with repeated-index gradient accumulation.
    pub fn embedding(
        &mut self,
        weight: ValueId,
        indices: ValueId,
        padding_idx: Option<usize>,
        validate_indices: bool,
    ) -> Result<ValueId> {
        self.require_value(weight)?;
        self.require_value(indices)?;
        Ok(self.push(Node::Embedding {
            weight,
            indices,
            padding_idx,
            validate_indices,
        }))
    }

    /// Record one-dimensional selection with runtime bounds validation.
    pub fn index_select(
        &mut self,
        input: ValueId,
        dim: usize,
        indices: ValueId,
        allow_negative: bool,
    ) -> Result<ValueId> {
        self.require_value(input)?;
        self.require_value(indices)?;
        Ok(self.push(Node::IndexSelect {
            input,
            dim,
            indices,
            allow_negative,
        }))
    }

    /// Record an NCHW two-dimensional convolution with symmetric padding.
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d(
        &mut self,
        input: ValueId,
        weight: ValueId,
        bias: Option<ValueId>,
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    ) -> Result<ValueId> {
        self.require_value(input)?;
        self.require_value(weight)?;
        if let Some(bias) = bias {
            self.require_value(bias)?;
        }
        Ok(self.push(Node::Conv2d {
            input,
            weight,
            bias,
            stride,
            padding,
            dilation,
            groups,
        }))
    }

    /// Record concatenation or stacking of a non-empty tensor sequence.
    pub fn combine(&mut self, inputs: Vec<ValueId>, dim: usize, stack: bool) -> Result<ValueId> {
        if inputs.is_empty() {
            return Err(TynxError::TypeMismatch(
                "captured tensor combination requires at least one input".to_string(),
            ));
        }
        for input in &inputs {
            self.require_value(*input)?;
        }
        Ok(self.push(Node::Combine { inputs, dim, stack }))
    }

    /// Record an explicitly sized split and return one value identifier per section.
    pub fn split(&mut self, input: ValueId, sizes: Vec<usize>, dim: usize) -> Result<Vec<ValueId>> {
        self.require_value(input)?;
        if sizes.is_empty() {
            return Err(TynxError::TypeMismatch(
                "captured split requires at least one section".to_string(),
            ));
        }
        let output_count = sizes.len();
        let producer = self.push(Node::Split { input, sizes, dim });
        Ok((0..output_count)
            .map(|output| self.push(Node::Output { producer, output }))
            .collect())
    }

    /// Record one native multi-input/multi-output operation.
    pub fn operation(
        &mut self,
        operation: Rc<dyn CapturedOperation>,
        inputs: Vec<ValueId>,
    ) -> Result<Vec<ValueId>> {
        for input in &inputs {
            self.require_value(*input)?;
        }
        let output_count = operation.output_count();
        if output_count == 0 {
            return Err(TynxError::TypeMismatch(
                "a captured operation must have at least one output".to_string(),
            ));
        }
        let guards = operation
            .state_slots()
            .into_iter()
            .map(|slot| ParameterGuard {
                contract: slot.contract(),
                structure_generation: slot.structure_generation(),
                slot,
            })
            .collect();
        let producer = self.push(Node::Operation {
            operation,
            inputs,
            guards,
        });
        Ok((0..output_count)
            .map(|output| self.push(Node::Output { producer, output }))
            .collect())
    }

    /// Record gradient clearing at the current execution position.
    pub fn zero_grad(&mut self, parameters: Vec<ParameterSlot>) {
        self.push_effect(Effect::ZeroGrad(parameters));
    }

    /// Record reverse-mode autodiff from a one-element loss at the current execution position.
    pub fn backward(&mut self, loss: ValueId, parameters: Vec<ParameterSlot>) -> Result<()> {
        self.require_value(loss)?;
        self.push_effect(Effect::Backward { loss, parameters });
        Ok(())
    }

    /// Record a native optimizer update at the current execution position.
    pub fn optimizer_step(&mut self, optimizer: Rc<dyn CapturedOptimizer>) {
        self.push_effect(Effect::OptimizerStep(optimizer));
    }

    /// Finish the graph with one or more output values.
    pub fn finish(self, outputs: Vec<ValueId>) -> Result<Graph> {
        if outputs.is_empty() {
            return Err(TynxError::TypeMismatch(
                "a captured graph must have at least one output".to_string(),
            ));
        }
        for output in &outputs {
            self.require_value(*output)?;
        }
        let differentiable = node_differentiability(&self.nodes);
        let output_differentiability = outputs
            .iter()
            .map(|output| differentiable[output.index()])
            .collect();
        let releases = release_schedule(&self.nodes, &self.effects, &outputs);
        Ok(Graph {
            nodes: self.nodes,
            input_signatures: self.input_signatures,
            outputs,
            output_differentiability,
            effects: self.effects,
            releases,
        })
    }

    fn push(&mut self, node: Node) -> ValueId {
        let id = ValueId(self.nodes.len());
        self.nodes.push(node);
        id
    }

    fn require_value(&self, value: ValueId) -> Result<()> {
        if value.index() >= self.nodes.len() {
            return Err(TynxError::MissingValue(format!(
                "captured node {}",
                value.index()
            )));
        }
        Ok(())
    }

    fn push_effect(&mut self, effect: Effect) {
        self.effects.push(PositionedEffect {
            before_node: self.nodes.len(),
            effect,
        });
    }
}

/// The values each node reads, in the order replay passes them to its operation.
fn node_reads(node: &Node) -> Vec<ValueId> {
    match node {
        Node::Input(_) | Node::Parameter(_) => Vec::new(),
        Node::Unary { input, .. } | Node::Split { input, .. } => vec![*input],
        Node::Binary { left, right, .. } => vec![*left, *right],
        Node::Gather { input, indices, .. } | Node::IndexSelect { input, indices, .. } => {
            vec![*input, *indices]
        }
        Node::Embedding {
            weight, indices, ..
        } => vec![*weight, *indices],
        Node::Conv2d {
            input,
            weight,
            bias,
            ..
        } => [*input, *weight].into_iter().chain(*bias).collect(),
        Node::Combine { inputs, .. } | Node::Operation { inputs, .. } => inputs.clone(),
        Node::Output { producer, .. } => vec![*producer],
    }
}

/// For each node, the values replay drops once that node has fetched its operands.
///
/// A value goes at its last read by a node or an effect, or at the next node when nothing reads
/// it; graph outputs stay until the end. Burn fusion lets an operation consume an operand in place,
/// and elide it from a fused kernel, only when the operation holds its sole handle, as when Rust
/// code passes intermediates by value.
fn release_schedule(
    nodes: &[Node],
    effects: &[PositionedEffect],
    outputs: &[ValueId],
) -> Vec<Vec<ValueId>> {
    let mut last_read = (1..=nodes.len()).collect::<Vec<_>>();
    for (index, node) in nodes.iter().enumerate() {
        for read in node_reads(node) {
            last_read[read.index()] = last_read[read.index()].max(index);
        }
    }
    for effect in effects {
        if let Effect::Backward { loss, .. } = &effect.effect {
            last_read[loss.index()] = last_read[loss.index()].max(effect.before_node);
        }
    }
    let mut schedule = vec![Vec::new(); nodes.len()];
    for (value, step) in last_read.into_iter().enumerate() {
        if step < nodes.len() && !outputs.iter().any(|output| output.index() == value) {
            schedule[step].push(ValueId(value));
        }
    }
    schedule
}

fn node_differentiability(nodes: &[Node]) -> Vec<bool> {
    let mut differentiable = Vec::with_capacity(nodes.len());
    for node in nodes {
        let value = match node {
            Node::Input(_) => true,
            Node::Parameter(guard) => guard.contract.trainable(),
            Node::Unary { op, input } => match op {
                UnaryOp::CategoricalSample { .. } => false,
                _ => differentiable[input.index()],
            },
            Node::Binary { op, left, right } => match op {
                BinaryOp::NormalSample { .. } => false,
                _ => differentiable[left.index()] || differentiable[right.index()],
            },
            Node::Gather { input, .. } => differentiable[input.index()],
            Node::Embedding { weight, .. } => differentiable[weight.index()],
            Node::IndexSelect { input, .. } => differentiable[input.index()],
            Node::Conv2d {
                input,
                weight,
                bias,
                ..
            } => {
                differentiable[input.index()]
                    || differentiable[weight.index()]
                    || bias.is_some_and(|bias| differentiable[bias.index()])
            }
            Node::Combine { inputs, .. } => {
                inputs.iter().any(|input| differentiable[input.index()])
            }
            Node::Split { input, .. } => differentiable[input.index()],
            Node::Operation { inputs, guards, .. } => {
                inputs.iter().any(|input| differentiable[input.index()])
                    || guards.iter().any(|guard| guard.contract.trainable())
            }
            Node::Output { producer, .. } => differentiable[producer.index()],
        };
        differentiable.push(value);
    }
    differentiable
}

/// Immutable captured graph executable wholly in Rust.
#[derive(Debug, Clone)]
pub struct Graph {
    nodes: Vec<Node>,
    input_signatures: Vec<TensorSignature>,
    outputs: Vec<ValueId>,
    output_differentiability: Vec<bool>,
    effects: Vec<PositionedEffect>,
    releases: Vec<Vec<ValueId>>,
}

impl Graph {
    /// Return exact input signatures in call order.
    pub fn input_signatures(&self) -> &[TensorSignature] {
        &self.input_signatures
    }

    /// Return the number of recorded operation and source nodes.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Return whether each graph output may retain a differentiable input or parameter path.
    pub fn output_differentiability(&self) -> &[bool] {
        &self.output_differentiability
    }

    /// Return stable parameter slots read by this graph, deduplicated in first-use order.
    pub fn parameters(&self) -> Vec<ParameterSlot> {
        let mut seen = HashSet::<ParamId>::new();
        self.nodes
            .iter()
            .flat_map(|node| match node {
                Node::Parameter(guard) => vec![guard.slot.clone()],
                Node::Operation { guards, .. } => {
                    guards.iter().map(|guard| guard.slot.clone()).collect()
                }
                _ => Vec::new(),
            })
            .filter(|slot| slot.contract().trainable() && seen.insert(slot.id()))
            .collect()
    }

    /// Replay the graph with exact-signature inputs.
    ///
    /// When `tracking` is true, parameter nodes read the current generation's autodiff leaf.
    /// Ordinary optimizer value updates do not invalidate the graph; structural changes do.
    pub fn run(&self, inputs: &[DynTensor], tracking: bool) -> Result<Vec<DynTensor>> {
        let inputs = inputs
            .iter()
            .cloned()
            .map(Value::Tensor)
            .collect::<Vec<_>>();
        self.run_values(&inputs, tracking)?
            .into_iter()
            .map(Value::into_tensor)
            .collect()
    }

    /// Replay the graph with exact-signature float, integer, or boolean tensor inputs.
    ///
    /// Each intermediate is dropped after its last read, as eager Rust code would drop it.
    pub fn run_values(&self, inputs: &[Value], tracking: bool) -> Result<Vec<Value>> {
        self.validate_value_inputs(inputs)?;

        let mut values = Vec::with_capacity(self.nodes.len());
        let mut effects = self.effects.iter().peekable();
        for (index, node) in self.nodes.iter().enumerate() {
            while effects
                .peek()
                .is_some_and(|effect| effect.before_node == index)
            {
                execute_effect(&effects.next().expect("peeked effect").effect, &values)?;
            }
            let operands = fetch_operands(node, &values)?;
            for released in &self.releases[index] {
                values[released.index()] = NodeValue::Released;
            }
            let value = execute_node(node, operands, inputs, tracking)?;
            debug_assert_eq!(values.len(), index);
            values.push(value);
        }
        for effect in effects {
            debug_assert_eq!(effect.before_node, self.nodes.len());
            execute_effect(&effect.effect, &values)?;
        }

        self.outputs
            .iter()
            .map(|output| value(&values, *output))
            .collect()
    }

    /// Validate exact input signatures and stable parameter structures without executing nodes.
    pub fn validate_inputs(&self, inputs: &[DynTensor]) -> Result<()> {
        let inputs = inputs
            .iter()
            .cloned()
            .map(Value::Tensor)
            .collect::<Vec<_>>();
        self.validate_value_inputs(&inputs)
    }

    /// Validate exact typed input signatures and stable parameter structures without execution.
    pub fn validate_value_inputs(&self, inputs: &[Value]) -> Result<()> {
        if inputs.len() != self.input_signatures.len() {
            return Err(TynxError::TypeMismatch(format!(
                "captured graph expected {} inputs, got {}",
                self.input_signatures.len(),
                inputs.len()
            )));
        }
        for (index, (signature, input)) in
            self.input_signatures.iter().zip(inputs.iter()).enumerate()
        {
            signature.validate_value(input, &format!("input {index}"))?;
        }
        self.validate_parameters()
    }

    /// Validate stable parameter and buffer structures without checking runtime inputs.
    pub fn validate_parameters(&self) -> Result<()> {
        for node in &self.nodes {
            match node {
                Node::Parameter(guard) => guard.validate()?,
                Node::Operation { guards, .. } => {
                    for guard in guards {
                        guard.validate()?;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
}

/// Clone the values `node` reads, in [`node_reads`] order.
fn fetch_operands(node: &Node, values: &[NodeValue]) -> Result<Vec<Value>> {
    if let Node::Output { producer, output } = node {
        let outputs = operation_outputs(values, *producer)?;
        let output = outputs.get(*output).cloned().ok_or_else(|| {
            TynxError::MissingValue(format!(
                "captured output {output} from node {}",
                producer.index()
            ))
        })?;
        return Ok(vec![output]);
    }
    node_reads(node)
        .into_iter()
        .map(|read| value(values, read))
        .collect()
}

fn next_operand(operands: &mut impl Iterator<Item = Value>) -> Result<Value> {
    operands
        .next()
        .ok_or_else(|| TynxError::MissingValue("captured node operand".to_string()))
}

/// Run one node on operands fetched by [`fetch_operands`].
fn execute_node(
    node: &Node,
    operands: Vec<Value>,
    inputs: &[Value],
    tracking: bool,
) -> Result<NodeValue> {
    let mut operands = operands.into_iter();
    let operands = &mut operands;
    let tensor = |value: Value| NodeValue::Tensor(Box::new(value));
    Ok(match node {
        Node::Input(input) => tensor(inputs[*input].clone()),
        Node::Parameter(guard) => {
            guard.validate()?;
            tensor(Value::Tensor(if tracking {
                guard.slot.read()
            } else {
                guard.slot.value()
            }))
        }
        Node::Unary { op, .. } => tensor(execute_unary(op, next_operand(operands)?)?),
        Node::Binary { op, .. } => {
            let left = next_operand(operands)?;
            tensor(execute_binary(*op, left, next_operand(operands)?)?)
        }
        Node::Gather {
            dim,
            validate_indices,
            ..
        } => {
            let input = next_operand(operands)?;
            tensor(execute_gather(
                input,
                *dim,
                next_operand(operands)?,
                *validate_indices,
            )?)
        }
        Node::Embedding {
            padding_idx,
            validate_indices,
            ..
        } => {
            let weight = next_operand(operands)?;
            tensor(execute_embedding(
                weight,
                next_operand(operands)?,
                *padding_idx,
                *validate_indices,
            )?)
        }
        Node::IndexSelect {
            dim,
            allow_negative,
            ..
        } => {
            let input = next_operand(operands)?;
            tensor(execute_index_select(
                input,
                *dim,
                next_operand(operands)?,
                *allow_negative,
            )?)
        }
        Node::Conv2d {
            bias,
            stride,
            padding,
            dilation,
            groups,
            ..
        } => {
            let input = next_operand(operands)?;
            let weight = next_operand(operands)?;
            let bias = bias.map(|_| next_operand(operands)).transpose()?;
            tensor(execute_conv2d(
                input, weight, bias, *stride, *padding, *dilation, *groups,
            )?)
        }
        Node::Combine { dim, stack, .. } => {
            tensor(execute_combine(operands.collect(), *dim, *stack)?)
        }
        Node::Split { sizes, dim, .. } => {
            NodeValue::Outputs(execute_split(next_operand(operands)?, sizes, *dim)?)
        }
        Node::Operation {
            operation, guards, ..
        } => {
            for guard in guards {
                guard.validate()?;
            }
            let outputs = operation.run(&operands.collect::<Vec<_>>(), tracking)?;
            if outputs.len() != operation.output_count() {
                return Err(TynxError::TypeMismatch(format!(
                    "captured operation declared {} outputs but returned {}",
                    operation.output_count(),
                    outputs.len()
                )));
            }
            NodeValue::Outputs(outputs)
        }
        Node::Output { .. } => tensor(next_operand(operands)?),
    })
}

fn released(id: ValueId) -> TynxError {
    TynxError::MissingValue(format!(
        "captured node {} was released after its last read",
        id.index()
    ))
}

fn execute_effect(effect: &Effect, values: &[NodeValue]) -> Result<()> {
    match effect {
        Effect::ZeroGrad(parameters) => {
            for parameter in parameters {
                parameter.zero_grad();
            }
            Ok(())
        }
        Effect::Backward { loss, parameters } => {
            let loss = value(values, *loss)?.into_tensor()?;
            backward_slots(&loss, parameters).map(|_| ())
        }
        Effect::OptimizerStep(optimizer) => optimizer.step(),
    }
}

fn value(values: &[NodeValue], id: ValueId) -> Result<Value> {
    match values.get(id.index()) {
        Some(NodeValue::Tensor(value)) => Ok(value.as_ref().clone()),
        Some(NodeValue::Outputs(_)) => Err(TynxError::TypeMismatch(format!(
            "captured node {} is a multi-output operation",
            id.index()
        ))),
        Some(NodeValue::Released) => Err(released(id)),
        None => Err(TynxError::MissingValue(format!(
            "captured node {}",
            id.index()
        ))),
    }
}

fn operation_outputs(values: &[NodeValue], id: ValueId) -> Result<&[Value]> {
    match values.get(id.index()) {
        Some(NodeValue::Outputs(outputs)) => Ok(outputs),
        Some(NodeValue::Tensor(_)) => Err(TynxError::TypeMismatch(format!(
            "captured node {} is not a multi-output operation",
            id.index()
        ))),
        Some(NodeValue::Released) => Err(released(id)),
        None => Err(TynxError::MissingValue(format!(
            "captured node {}",
            id.index()
        ))),
    }
}

fn execute_unary(op: &UnaryOp, input: Value) -> Result<Value> {
    if let UnaryOp::Reshape(shape) = op {
        return match input {
            Value::Tensor(value) => value.reshape(shape.clone()).map(Value::Tensor),
            Value::Int(value) => value.reshape(shape.clone()).map(Value::Int),
            Value::Bool(value) => value.reshape(shape.clone()).map(Value::Bool),
            Value::Scalar(_) | Value::Shape(_) => Err(TynxError::TypeMismatch(
                "captured reshape requires a device tensor".to_string(),
            )),
        };
    }
    if let UnaryOp::Expand(shape) = op {
        return match input {
            Value::Tensor(value) => value.to_rank(shape.len())?.expand(shape).map(Value::Tensor),
            Value::Int(value) => value.to_rank(shape.len())?.expand(shape).map(Value::Int),
            Value::Bool(value) => value.to_rank(shape.len())?.expand(shape).map(Value::Bool),
            Value::Scalar(_) | Value::Shape(_) => Err(TynxError::TypeMismatch(
                "captured expand requires a device tensor".to_string(),
            )),
        };
    }
    if let UnaryOp::Repeat(repeats) = op {
        return match input {
            Value::Tensor(value) => {
                Ok(Value::Tensor(value.to_rank(repeats.len())?.repeat(repeats)))
            }
            Value::Int(value) => Ok(Value::Int(value.to_rank(repeats.len())?.repeat(repeats))),
            Value::Bool(value) => Ok(Value::Bool(value.to_rank(repeats.len())?.repeat(repeats))),
            Value::Scalar(_) | Value::Shape(_) => Err(TynxError::TypeMismatch(
                "captured repeat requires a device tensor".to_string(),
            )),
        };
    }
    if let UnaryOp::Slice {
        slices,
        output_shape,
    } = op
    {
        return match input {
            Value::Tensor(value) => value
                .slice(slices)
                .reshape(output_shape.clone())
                .map(Value::Tensor),
            Value::Int(value) => value
                .slice(slices)
                .reshape(output_shape.clone())
                .map(Value::Int),
            Value::Bool(value) => value
                .slice(slices)
                .reshape(output_shape.clone())
                .map(Value::Bool),
            Value::Scalar(_) | Value::Shape(_) => Err(TynxError::TypeMismatch(
                "captured slice requires a device tensor".to_string(),
            )),
        };
    }
    if let UnaryOp::CategoricalSample { seed } = op {
        let logits = input.into_tensor()?.detach();
        let rank = logits.rank();
        if rank == 0 {
            return Err(TynxError::Shape(
                "categorical logits must have at least one dimension".to_string(),
            ));
        }
        let dims = logits.dims();
        if dims[rank - 1] == 0 {
            return Err(TynxError::Shape(
                "categorical logits must contain at least one category".to_string(),
            ));
        }
        let device = logits.device();
        if let Some(seed) = seed {
            device.seed(*seed);
        }
        let uniform = DynTensor::random(
            &dims,
            Distribution::Uniform(1.0e-7, 1.0 - 1.0e-7),
            &device,
            DType::F32,
        )?;
        let gumbel = uniform.log().mul_scalar(-1.0).log().mul_scalar(-1.0);
        let perturbed = logits.add_broadcast(gumbel)?;
        let indices = perturbed.arg_extreme(rank - 1, true, false);
        let mut output_shape = dims[..rank - 1].to_vec();
        if output_shape.is_empty() {
            output_shape.push(1);
        }
        return indices.reshape(output_shape).map(Value::Int);
    }
    let input = input.into_tensor()?;
    let output = match op {
        UnaryOp::Negate => Ok(input.negated()),
        UnaryOp::Relu => Ok(input.relu()),
        UnaryOp::Sigmoid => Ok(input.sigmoid()),
        UnaryOp::Sin => Ok(input.sin()),
        UnaryOp::Cos => Ok(input.cos()),
        UnaryOp::Tanh => Ok(input.tanh()),
        UnaryOp::Exp => Ok(input.exp()),
        UnaryOp::Log => Ok(input.log()),
        UnaryOp::Sqrt => Ok(input.sqrt()),
        UnaryOp::Gelu => Ok(input.gelu()),
        UnaryOp::AddScalar(value) => Ok(input.add_scalar(*value)),
        UnaryOp::SubtractScalar(value) => Ok(input.sub_scalar(*value)),
        UnaryOp::ReverseSubtractScalar(value) => Ok(input.negated().add_scalar(*value)),
        UnaryOp::MultiplyScalar(value) => Ok(input.mul_scalar(*value)),
        UnaryOp::DivideScalar(value) => Ok(input.div_scalar(*value)),
        UnaryOp::ReverseDivideScalar(value) => Ok(input.reciprocal().mul_scalar(*value)),
        UnaryOp::PowerScalar(value) => Ok(input.powf_scalar(*value)),
        UnaryOp::ReversePowerScalar(value) => input.clone().full_like(*value).powf_broadcast(input),
        UnaryOp::LogSoftmax(dim) => Ok(input.log_softmax(*dim)),
        UnaryOp::Softmax(dim) => Ok(input.softmax(*dim)),
        UnaryOp::Clamp { min, max } => Ok(input.clip(*min, *max)),
        UnaryOp::Reshape(shape) => input.reshape(shape.clone()),
        UnaryOp::Expand(_) => unreachable!("handled before float unary dispatch"),
        UnaryOp::Repeat(_) => unreachable!("handled before float unary dispatch"),
        UnaryOp::Permute(axes) => input.permute(axes.clone()),
        UnaryOp::Slice { .. } => unreachable!("handled before float unary dispatch"),
        UnaryOp::Sum { dims, output_shape } => input.sum_dims(dims).reshape(output_shape.clone()),
        UnaryOp::Mean { dims, output_shape } => input.mean_dims(dims).reshape(output_shape.clone()),
        UnaryOp::MaxPool2d {
            kernel_size,
            stride,
            padding,
            dilation,
            ceil_mode,
        } => input.max_pool2d(*kernel_size, *stride, *padding, *dilation, *ceil_mode),
        UnaryOp::AvgPool2d {
            kernel_size,
            stride,
            padding,
            count_include_pad,
            ceil_mode,
        } => input.avg_pool2d(
            *kernel_size,
            *stride,
            *padding,
            *count_include_pad,
            *ceil_mode,
        ),
        UnaryOp::AdaptiveAvgPool2d { output_size } => input.adaptive_avg_pool2d(*output_size),
        UnaryOp::Dropout(probability) => {
            if *probability == 1.0 {
                Ok(input.mul_scalar(0.0))
            } else if *probability == 0.0 {
                Ok(input)
            } else {
                let mask = DynTensor::random(
                    &input.dims(),
                    Distribution::Bernoulli(1.0 - probability),
                    &input.device(),
                    DType::F32,
                )?;
                Ok(input
                    .mul_broadcast(mask)?
                    .mul_scalar(1.0 / (1.0 - probability)))
            }
        }
        UnaryOp::CategoricalSample { .. } => unreachable!("handled before float unary dispatch"),
    }?;
    Ok(Value::Tensor(output))
}

fn execute_binary(op: BinaryOp, left: Value, right: Value) -> Result<Value> {
    let left = left.into_tensor()?;
    let right = right.into_tensor()?;
    if let BinaryOp::NormalSample { seed } = op {
        let left = left.detach();
        let right = right.detach();
        let device = left.device();
        if let Some(seed) = seed {
            device.seed(seed);
        }
        let noise = DynTensor::random(
            &left.dims(),
            Distribution::Normal(0.0, 1.0),
            &device,
            DType::F32,
        )?;
        return left
            .add_broadcast(right.mul_broadcast(noise)?)
            .map(|sample| Value::Tensor(sample.detach()));
    }
    let output = match op {
        BinaryOp::Add => left.add_broadcast(right),
        BinaryOp::Subtract => left.sub_broadcast(right),
        BinaryOp::Multiply => left.mul_broadcast(right),
        BinaryOp::Divide => left.div_broadcast(right),
        BinaryOp::Matmul => left.matmul(right),
        BinaryOp::Power => left.powf_broadcast(right),
        BinaryOp::Minimum => left.min_broadcast_nan(right),
        BinaryOp::Maximum => left.max_broadcast_nan(right),
        BinaryOp::NormalSample { .. } => unreachable!("handled before binary dispatch"),
    }?;
    Ok(Value::Tensor(output))
}

fn execute_gather(
    input: Value,
    dim: usize,
    indices: Value,
    validate_indices: bool,
) -> Result<Value> {
    let input = input.into_tensor()?;
    let input_shape = input.dims();
    let size = input_shape.get(dim).copied().ok_or_else(|| {
        TynxError::Shape(format!(
            "captured gather dimension {dim} is out of range for rank {}",
            input_shape.len()
        ))
    })?;
    let indices = indices.into_int()?;
    if validate_indices {
        validate_index_values(indices.clone(), size, dim, "gather")?;
    }
    input.gather(dim, indices).map(Value::Tensor)
}

fn execute_embedding(
    weight: Value,
    indices: Value,
    padding_idx: Option<usize>,
    validate_indices: bool,
) -> Result<Value> {
    let weight = weight.into_tensor()?;
    let weight_shape = weight.dims();
    let embeddings = weight_shape.first().copied().ok_or_else(|| {
        TynxError::Shape("captured embedding weight must have rank 2".to_string())
    })?;
    let indices = indices.into_int()?;
    if validate_indices {
        validate_index_values(indices.clone(), embeddings, 0, "embedding")?;
    }
    weight.embedding(indices, padding_idx).map(Value::Tensor)
}

fn validate_index_values(
    indices: tynx_core::DynInt,
    size: usize,
    dim: usize,
    operation: &str,
) -> Result<()> {
    let size = i64::try_from(size)
        .map_err(|_| TynxError::Shape(format!("{operation} dimension exceeds i64")))?;
    let values = indices.try_into_data()?.iter::<i64>().collect::<Vec<_>>();
    if let Some(error) = tynx_core::take_device_error() {
        return Err(TynxError::AsynchronousDevice(error));
    }
    if let Some(index) = values
        .into_iter()
        .find(|index| *index < 0 || *index >= size)
    {
        return Err(TynxError::Index(format!(
            "{operation} index {index} is out of bounds for dimension {dim} with size {size}"
        )));
    }
    Ok(())
}

fn execute_index_select(
    input: Value,
    dim: usize,
    indices: Value,
    allow_negative: bool,
) -> Result<Value> {
    let indices = indices.into_int()?;
    let input_shape = match &input {
        Value::Tensor(value) => value.dims(),
        Value::Int(value) => value.dims(),
        Value::Bool(value) => value.dims(),
        Value::Scalar(_) | Value::Shape(_) => {
            return Err(TynxError::TypeMismatch(
                "captured index_select requires a device tensor".to_string(),
            ));
        }
    };
    let size = input_shape.get(dim).copied().ok_or_else(|| {
        TynxError::Shape(format!(
            "captured index_select axis {dim} is out of range for rank {}",
            input_shape.len()
        ))
    })?;
    let indices = indices.checked_select_indices(size, allow_negative)?;
    match input {
        Value::Tensor(value) => value.select(dim, indices).map(Value::Tensor),
        Value::Int(value) => value.select(dim, indices).map(Value::Int),
        Value::Bool(value) => value.select(dim, indices).map(Value::Bool),
        Value::Scalar(_) | Value::Shape(_) => unreachable!("input kind was validated above"),
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_conv2d(
    input: Value,
    weight: Value,
    bias: Option<Value>,
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
) -> Result<Value> {
    input
        .into_tensor()?
        .conv2d(
            weight.into_tensor()?,
            bias.map(Value::into_tensor).transpose()?,
            stride,
            padding,
            dilation,
            groups,
        )
        .map(Value::Tensor)
}

fn execute_combine(inputs: Vec<Value>, dim: usize, stack: bool) -> Result<Value> {
    match inputs.first() {
        Some(Value::Tensor(_)) => {
            let inputs = inputs
                .into_iter()
                .map(Value::into_tensor)
                .collect::<Result<Vec<_>>>()?;
            if stack {
                DynTensor::stack(inputs, dim)
            } else {
                DynTensor::concat(inputs, dim)
            }
            .map(Value::Tensor)
        }
        Some(Value::Int(_)) => {
            let inputs = inputs
                .into_iter()
                .map(Value::into_int)
                .collect::<Result<Vec<_>>>()?;
            if stack {
                tynx_core::DynInt::stack(inputs, dim)
            } else {
                tynx_core::DynInt::concat(inputs, dim)
            }
            .map(Value::Int)
        }
        Some(Value::Bool(_)) => {
            let inputs = inputs
                .into_iter()
                .map(Value::into_bool)
                .collect::<Result<Vec<_>>>()?;
            if stack {
                tynx_core::DynBool::stack(inputs, dim)
            } else {
                tynx_core::DynBool::concat(inputs, dim)
            }
            .map(Value::Bool)
        }
        Some(Value::Scalar(_) | Value::Shape(_)) => Err(TynxError::TypeMismatch(
            "captured tensor combination requires device tensors".to_string(),
        )),
        None => Err(TynxError::TypeMismatch(
            "captured tensor combination requires at least one input".to_string(),
        )),
    }
}

fn execute_split(input: Value, sizes: &[usize], dim: usize) -> Result<Vec<Value>> {
    match input {
        Value::Tensor(input) => input
            .split(sizes, dim)
            .map(|outputs| outputs.into_iter().map(Value::Tensor).collect()),
        Value::Int(input) => input
            .split(sizes, dim)
            .map(|outputs| outputs.into_iter().map(Value::Int).collect()),
        Value::Bool(input) => input
            .split(sizes, dim)
            .map(|outputs| outputs.into_iter().map(Value::Bool).collect()),
        Value::Scalar(_) | Value::Shape(_) => Err(TynxError::TypeMismatch(
            "captured split requires a device tensor".to_string(),
        )),
    }
}

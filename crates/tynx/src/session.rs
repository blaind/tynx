//! Loading, preparing, and inspecting ONNX models.

use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    fs,
    future::{Future, poll_fn},
    path::Path,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    task::Poll,
    time::Duration,
};

use burn::tensor::{DType, Device, TensorData};
use onnx_ir::{
    GraphProto, ModelProto, OnnxGraphBuilder,
    ir::{ArgType, Argument, Node, OnnxGraph},
};
use protobuf::Message;

use crate::{
    Env, InitializerId, Result, TynxError, Value,
    device::host_device,
    host,
    initializer::env_key,
    interpreter::{
        NodeTypes, control_flow, execute_async, operator_kind, passes_input_on, resolve,
        runs_on_host, takes_missing_integers,
    },
    workspace::Workspace,
};

/// A parsed ONNX model.
#[derive(Debug, Clone)]
pub struct Session {
    graph: Arc<OnnxGraph>,
    inputs: Arc<Vec<Argument>>,
    outputs: Arc<Vec<Argument>>,
    initializer_names: Arc<HashMap<InitializerId, String>>,
    node_names: Arc<HashMap<String, String>>,
}

/// A parsed model whose embedded values have been materialized on one device.
///
/// Preparing is the intended path for repeated inference. [`Session::run`] remains a
/// deliberately uncached convenience for one-shot execution.
#[derive(Debug, Clone)]
pub struct PreparedSession {
    session: Session,
    device: Device,
    initializers: Arc<HashMap<InitializerId, Value>>,
    bodies: Arc<BodyValues>,
    plan: Arc<ExecutionPlan>,
}

/// The embedded values of a model's control-flow bodies on one device.
#[derive(Debug, Default)]
pub(crate) struct BodyValues {
    // Each body is found by its address, which stays the same while a session holds the model.
    graphs: HashMap<usize, HashMap<InitializerId, Value>>,
}

impl BodyValues {
    /// Materialize the values of all bodies inside of `graph`.
    fn prepare(graph: &OnnxGraph, device: &Device) -> Self {
        let mut values = Self::default();
        values.add_bodies(graph, device);
        values
    }

    fn add_bodies(&mut self, graph: &OnnxGraph, device: &Device) {
        for body in graph.nodes.iter().flat_map(control_flow::bodies) {
            let mut own = HashMap::new();
            for (id, input) in embedded_values(body) {
                // A value that the device refuses is only an error if its branch runs.
                if let Some(data) = input.value()
                    && let Ok(value) = resolve::materialize(input, data, device)
                {
                    own.entry(id).or_insert(value);
                }
            }
            self.graphs.insert(Self::address(body), own);
            self.add_bodies(body, device);
        }
    }

    fn of(&self, body: &OnnxGraph) -> Option<&HashMap<InitializerId, Value>> {
        self.graphs.get(&Self::address(body))
    }

    fn address(body: &OnnxGraph) -> usize {
        std::ptr::from_ref(body).addr()
    }
}

/// The inputs of a graph's nodes that are embedded in the model.
fn embedded_values(graph: &OnnxGraph) -> impl Iterator<Item = (InitializerId, &Argument)> {
    graph
        .nodes
        .iter()
        .enumerate()
        .flat_map(|(node_index, node)| {
            let inputs = node.inputs().iter().enumerate();
            inputs.filter_map(move |(input_index, input)| {
                let id = InitializerId::from_argument(input, node_index, input_index)?;
                Some((id, input))
            })
        })
}

/// A flag that asks a run to stop.
///
/// Clones share one flag, so the code that cancels keeps a clone of the token it gave the run.
/// A run checks the flag before every graph node, inside control-flow bodies and once per
/// recurrent step, and then returns [`TynxError::Cancelled`]. It does not interrupt a kernel
/// that is already running, and on a backend that queues work, operations queued before the
/// check still execute.
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    state: Arc<CancelState>,
}

#[derive(Debug, Default)]
struct CancelState {
    cancelled: AtomicBool,
    // Checks left before the token cancels itself, plus one; zero leaves it to `cancel`.
    #[cfg(test)]
    countdown: std::sync::atomic::AtomicUsize,
}

impl CancelToken {
    /// A token that is not cancelled.
    pub fn new() -> Self {
        Self::default()
    }

    /// Ask every run that holds this token to stop at its next check.
    pub fn cancel(&self) {
        self.state.cancelled.store(true, Ordering::Relaxed);
    }

    /// Whether [`CancelToken::cancel`] has been called.
    pub fn is_cancelled(&self) -> bool {
        #[cfg(test)]
        if self.state.countdown.load(Ordering::Relaxed) > 0
            && self.state.countdown.fetch_sub(1, Ordering::Relaxed) == 1
        {
            self.cancel();
        }
        self.state.cancelled.load(Ordering::Relaxed)
    }

    /// A token that passes `checks` checks and cancels itself at the next one.
    #[cfg(test)]
    pub(crate) fn cancelling_after(checks: usize) -> Self {
        let token = Self::new();
        token.state.countdown.store(checks + 1, Ordering::Relaxed);
        token
    }
}

/// Signals and limits for one [`PreparedSession::run_with`] call.
#[derive(Debug, Clone, Default)]
pub struct RunOptions {
    cancel: Option<CancelToken>,
    workspace_limit: Option<u64>,
    poll_budget: Option<Duration>,
}

impl RunOptions {
    /// Options that neither cancel nor limit a run.
    pub fn new() -> Self {
        Self::default()
    }

    /// Stop the run once `token` is cancelled.
    #[must_use]
    pub fn with_cancel(mut self, token: CancelToken) -> Self {
        self.cancel = Some(token);
        self
    }

    /// Fail the run with [`TynxError::WorkspaceLimit`] before the tensor values that it holds
    /// between graph steps exceed `bytes`.
    ///
    /// The count is of the run's inputs and every node output that a later node or the graph's
    /// outputs still need, at element count times element size. It leaves out the model's prepared
    /// values, and it counts a view and its source separately. A graph with control flow keeps
    /// every value until the run ends. Its bodies keep theirs until they end, and those count
    /// together with the values around the body and with what a `Loop` or `Scan` has collected.
    ///
    /// The limit is checked after each step, or against the inputs if the graph has no steps.
    /// A node checks the size of its results before computing them when their shape is known.
    /// `NonZero` and `NonMaxSuppression` need the input data to determine the size.
    ///
    /// The limit bounds what a run retains, not its peak allocation: the inputs of a node stay
    /// until it has run, and what its operator allocates meanwhile does not count. A product, a
    /// broadcast or a concatenation inside of an operator only fails if it exceeds the limit on
    /// its own.
    #[must_use]
    pub fn with_workspace_limit(mut self, bytes: u64) -> Self {
        self.workspace_limit = Some(bytes);
        self
    }

    /// Hand the thread back between two nodes once a poll of an asynchronous run took `budget`.
    ///
    /// The future is then pending although it waits for nothing, and it wakes its task at once.
    /// Without a budget a poll goes on until the run has to await a value. A synchronous run
    /// ignores the budget.
    ///
    /// A poll can take longer: a node is never interrupted, and the first use of an operator may
    /// compile programs for the device. A task of a browser that is woken runs again before the
    /// page is drawn, so a page has to poll the future from its frames or timers.
    #[must_use]
    pub fn with_poll_budget(mut self, budget: Duration) -> Self {
        self.poll_budget = Some(budget);
        self
    }
}

thread_local! {
    // The token of the run on this thread, for as long as the run is polled. Nested graphs and
    // recurrent loops find their run's token here without every operator carrying it.
    static CANCEL: RefCell<Option<CancelToken>> = const { RefCell::new(None) };
}

/// Makes a token the calling thread's until dropped, then restores the one before it.
pub(crate) struct CancelScope {
    previous: Option<CancelToken>,
}

impl CancelScope {
    pub(crate) fn enter(token: Option<CancelToken>) -> Self {
        Self {
            previous: CANCEL.replace(token),
        }
    }
}

impl Drop for CancelScope {
    fn drop(&mut self) {
        CANCEL.set(self.previous.take());
    }
}

/// Fail with [`TynxError::Cancelled`] if the run on this thread has been cancelled.
pub(crate) fn check_cancelled() -> Result<()> {
    if CANCEL.with_borrow(|token| token.as_ref().is_some_and(CancelToken::is_cancelled)) {
        return Err(TynxError::Cancelled);
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SlotId(usize);

#[derive(Debug, Clone, Default)]
struct NodePlan {
    dead_slots: Vec<SlotId>,
    unnamed_initializers: Vec<(usize, InitializerId)>,
}

#[derive(Debug, Clone, Default)]
struct ExecutionPlan {
    slot_names: Vec<String>,
    nodes: Vec<NodePlan>,
}

impl Session {
    /// Load a model from a file and simplify its graph.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_file_with(path, true)
    }

    /// Load a model from a file with optional graph simplification.
    pub fn from_file_with(path: impl AsRef<Path>, simplify: bool) -> Result<Self> {
        let data = fs::read(path).map_err(|error| TynxError::Parse(error.to_string()))?;
        Self::from_bytes_with(&data, simplify)
    }

    /// Load a model from bytes and simplify its graph.
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        Self::from_bytes_with(data, true)
    }

    /// Load a model from bytes with optional graph simplification.
    pub fn from_bytes_with(data: &[u8], simplify: bool) -> Result<Self> {
        #[cfg(feature = "guess")]
        crate::kernels::register_guesses();
        validate_model(data)?;
        let declared_input_names = declared_input_names(data)?;
        let declared_output_names = declared_output_names(data)?;
        let prepared = crate::interpreter::prepare_model(data)?;
        let parse_data = prepared.as_ref().map_or(data, |model| &model.data);
        let mut initializer_names = declared_initializer_names(parse_data)?;
        if let Some(model) = &prepared {
            for name in initializer_names.values_mut() {
                *name = model.old_name(name).to_string();
            }
        }
        let mut graph = OnnxGraphBuilder::new()
            .simplify(simplify)
            .with_custom_op_inference(Arc::new(NodeTypes))
            .parse_bytes(parse_data)
            .map_err(|error| match &prepared {
                Some(model) => model.with_old_names(error),
                None => error.into(),
            })?;
        let renamed = prepared.as_ref().and_then(|model| model.renamed.as_deref());
        let data = renamed.unwrap_or(data);
        if prepared
            .as_ref()
            .is_some_and(|model| model.has_placeholders)
        {
            crate::interpreter::restore_dynamic_conv_inputs(data, &mut graph)?;
        }
        crate::interpreter::finish_model(&mut graph);
        let node_names = node_names(data, &graph, &initializer_names)?;
        crate::interpreter::preserve_attributes(data, &mut graph)?;

        if declared_input_names.len() != graph.inputs.len() {
            return Err(TynxError::Parse(format!(
                "ONNX graph declares {} runtime inputs but the parsed graph exposes {}",
                declared_input_names.len(),
                graph.inputs.len()
            )));
        }
        let internal_input_names = graph
            .inputs
            .iter()
            .map(|input| input.name.as_str())
            .collect::<HashSet<_>>();
        if internal_input_names.len() != graph.inputs.len() {
            return Err(TynxError::Parse(
                "distinct ONNX input names collide after parser name normalization".to_string(),
            ));
        }
        let inputs = graph
            .inputs
            .iter()
            .cloned()
            .zip(declared_input_names)
            .map(|(mut input, name)| {
                input.name = name;
                input
            })
            .collect();

        if declared_output_names.len() != graph.outputs.len() {
            return Err(TynxError::Parse(format!(
                "ONNX graph declares {} outputs but the parsed graph exposes {}",
                declared_output_names.len(),
                graph.outputs.len()
            )));
        }
        let outputs = graph
            .outputs
            .iter()
            .cloned()
            .zip(declared_output_names)
            .map(|(mut output, name)| {
                output.name = name;
                output
            })
            .collect();

        Ok(Self {
            graph: Arc::new(graph),
            inputs: Arc::new(inputs),
            outputs: Arc::new(outputs),
            initializer_names: Arc::new(initializer_names),
            node_names: Arc::new(node_names),
        })
    }

    /// Return the parsed graph.
    pub fn graph(&self) -> &OnnxGraph {
        &self.graph
    }

    /// Return the model's declared inputs.
    pub fn inputs(&self) -> &[Argument] {
        &self.inputs
    }

    /// Return the model's declared outputs.
    pub fn outputs(&self) -> &[Argument] {
        &self.outputs
    }

    /// Return stable ONNX names keyed by processed initializer identity.
    pub fn initializer_names(&self) -> &HashMap<InitializerId, String> {
        &self.initializer_names
    }

    /// Resolve one declared input name to its processed graph value name.
    pub fn internal_input_name(&self, public_name: &str) -> Option<&str> {
        self.inputs
            .iter()
            .zip(self.graph.inputs.iter())
            .find(|(public, _)| public.name == public_name)
            .map(|(_, internal)| internal.name.as_str())
    }

    /// Iterate declared and processed input names as `(public, internal)` pairs.
    pub fn input_name_mapping(&self) -> impl Iterator<Item = (&str, &str)> {
        self.inputs
            .iter()
            .zip(self.graph.inputs.iter())
            .map(|(public, internal)| (public.name.as_str(), internal.name.as_str()))
    }

    /// Replace declared input names in an environment with processed graph names.
    pub fn internalize_inputs(&self, env: &mut Env) -> Result<()> {
        for (public, internal) in self.input_name_mapping() {
            if public == internal {
                continue;
            }
            let Some(value) = env.remove(public) else {
                continue;
            };
            if env.insert(internal.to_string(), value).is_some() {
                return Err(TynxError::TypeMismatch(format!(
                    "both declared input '{public}' and internal input '{internal}' were provided"
                )));
            }
        }
        Ok(())
    }

    /// Resolve one declared output name to its processed graph value name.
    pub fn internal_output_name(&self, public_name: &str) -> Option<&str> {
        self.outputs
            .iter()
            .zip(self.graph.outputs.iter())
            .find(|(public, _)| public.name == public_name)
            .map(|(_, internal)| internal.name.as_str())
    }

    /// Iterate declared and processed output names as `(public, internal)` pairs.
    pub fn output_name_mapping(&self) -> impl Iterator<Item = (&str, &str)> {
        self.outputs
            .iter()
            .zip(self.graph.outputs.iter())
            .map(|(public, internal)| (public.name.as_str(), internal.name.as_str()))
    }

    /// Materialize all unique embedded graph values on `device` for repeated inference.
    pub fn prepare(&self, device: &Device) -> Result<PreparedSession> {
        let mut initializers = HashMap::new();
        for (id, input) in embedded_values(&self.graph) {
            if initializers.contains_key(&id) {
                continue;
            }
            if let Some(data) = input.value() {
                initializers.insert(id, resolve::materialize(input, data, device)?);
            }
        }

        Ok(PreparedSession {
            session: self.clone(),
            device: device.clone(),
            initializers: Arc::new(initializers),
            bodies: Arc::new(BodyValues::prepare(&self.graph, device)),
            plan: Arc::new(ExecutionPlan::new(&self.graph)),
        })
    }

    /// Run one-shot inference and return the graph outputs by name.
    ///
    /// Embedded values are materialized for every call. Use [`Session::prepare`] when
    /// running a model more than once.
    pub fn run(&self, device: &Device, mut env: Env) -> Result<Env> {
        self.internalize_inputs(&mut env)?;
        host::waiting(run_graph(&self.graph, &mut env, device, None, None))
            .map_err(|error| self.with_model_name(error))?;
        self.outputs_on(&env, device)
    }

    /// The outputs of a run on its device, also those that were computed on the host.
    fn outputs_on(&self, env: &Env, device: &Device) -> Result<Env> {
        let mut outputs = self.collect_outputs(env)?;
        for (name, value) in &mut outputs {
            *value = value
                .clone()
                .moved_to(device)?
                .ok_or_else(|| TynxError::MissingValue(name.clone()))?;
        }
        Ok(outputs)
    }

    /// The name in the model of an input, or `internal` itself for any other value.
    fn public_name(&self, internal: &str) -> String {
        let mut names = self.input_name_mapping();
        let input = names.find(|(_, name)| *name == internal);
        input.map_or(internal, |(public, _)| public).to_string()
    }

    /// Replace the parser's names of a failed node and of a missing input by those in the model.
    fn with_model_name(&self, mut error: TynxError) -> TynxError {
        let mut cause = &mut error;
        loop {
            match cause {
                TynxError::Node { source, .. } => cause = source,
                TynxError::MissingValue(name) => break *name = self.public_name(name),
                _ => break,
            }
        }
        let (TynxError::Node { node, .. } | TynxError::WorkspaceLimit { node, .. }) = &mut error
        else {
            return error;
        };
        // The parser counts the nodes of a body from one again, so only the outer name is known.
        let outer = node.find(BODY_NODE).unwrap_or(node.len());
        if let Some(name) = self.node_names.get(&node[..outer]) {
            node.replace_range(..outer, name);
        }
        error
    }

    /// Collect internal execution values under the model's declared output names.
    pub fn collect_outputs(&self, env: &Env) -> Result<Env> {
        self.graph
            .outputs
            .iter()
            .zip(self.outputs.iter())
            .map(|(internal, public)| {
                let value = env
                    .get(&internal.name)
                    .cloned()
                    .ok_or_else(|| TynxError::MissingValue(self.public_name(&internal.name)))?;
                Ok((public.name.clone(), value))
            })
            .collect()
    }
}

fn validate_model(data: &[u8]) -> Result<()> {
    // onnx-ir 0.22 knows the operators of opset 24. The newer versions up to this one were compared
    // with their definitions, see `validate_newer_versions`.
    const MAX_DEFAULT_OPSET: i64 = 27;

    let model =
        ModelProto::parse_from_bytes(data).map_err(|error| TynxError::Parse(error.to_string()))?;
    let graph = model
        .graph
        .as_ref()
        .ok_or_else(|| TynxError::Parse("ONNX model has no graph".to_string()))?;
    let uses_default_domain = graph
        .node
        .iter()
        .any(|node| node.domain.is_empty() || node.domain == "ai.onnx");
    if uses_default_domain {
        let opset = model
            .opset_import
            .iter()
            .find(|opset| opset.domain.is_empty() || opset.domain == "ai.onnx")
            .map(|opset| opset.version)
            .ok_or_else(|| {
                TynxError::Parse(
                    "default-domain ONNX nodes require a default-domain opset import".to_string(),
                )
            })?;
        if !(1..=MAX_DEFAULT_OPSET).contains(&opset) {
            return Err(TynxError::Parse(format!(
                "unsupported default-domain ONNX opset {opset}; this build supports opsets 1 through {MAX_DEFAULT_OPSET}"
            )));
        }
        if opset > 24 {
            validate_newer_versions(graph)?;
        }
    }
    let mut values = graph
        .input
        .iter()
        .map(|value| value.name.clone())
        .chain(graph.initializer.iter().map(|value| value.name.clone()))
        .filter(|name| !name.is_empty())
        .collect::<HashSet<_>>();
    let mut node_outputs = HashSet::new();
    for node in &graph.node {
        for input in node.input.iter().filter(|name| !name.is_empty()) {
            if !values.contains(input) {
                return Err(TynxError::Parse(format!(
                    "node '{}' input references unknown value '{input}'",
                    node.name
                )));
            }
        }
        for output in node.output.iter().filter(|name| !name.is_empty()) {
            if !node_outputs.insert(output.clone()) || values.contains(output) {
                return Err(TynxError::Parse(format!(
                    "value '{output}' has more than one writer"
                )));
            }
            values.insert(output.clone());
        }
    }
    for output in &graph.output {
        if !values.contains(&output.name) {
            return Err(TynxError::Parse(format!(
                "graph output references unknown value '{}'",
                output.name
            )));
        }
    }
    Ok(())
}

/// Refuse what operators can do since an opset that the parser does not know.
///
/// Opset 25 lets 18 operators take 2-bit integers, which the parser refuses by their type, and
/// gives Attention a window. Opset 26 has new operators only. Opset 27 has new operators and lets
/// Range count in half precision, with the numbers computed in single precision by default.
fn validate_newer_versions(graph: &GraphProto) -> Result<()> {
    for node in &graph.node {
        for attribute in &node.attribute {
            let is_window = matches!(
                attribute.name.as_str(),
                "left_window_size" | "right_window_size"
            );
            if node.op_type == "Attention" && is_window && attribute.i != -1 {
                return Err(TynxError::UnsupportedOp(format!(
                    "Attention with {} (node '{}')",
                    attribute.name, node.name
                )));
            }
            if let Some(body) = attribute.g.as_ref() {
                validate_newer_versions(body)?;
            }
        }
    }
    Ok(())
}

impl PreparedSession {
    /// Return the parsed session shared by this prepared state.
    pub fn session(&self) -> &Session {
        &self.session
    }

    /// Return the parsed graph.
    pub fn graph(&self) -> &OnnxGraph {
        self.session.graph()
    }

    /// Return the model's declared inputs.
    pub fn inputs(&self) -> &[Argument] {
        self.session.inputs()
    }

    /// Return the model's declared outputs.
    pub fn outputs(&self) -> &[Argument] {
        self.session.outputs()
    }

    /// Return the exact device used to prepare this state.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Return the number of unique embedded values materialized during preparation, including
    /// those of control-flow bodies.
    pub fn initializer_count(&self) -> usize {
        self.initializers.len() + self.bodies.graphs.values().map(HashMap::len).sum::<usize>()
    }

    /// Run inference using cached embedded values.
    pub fn run(&self, env: Env) -> Result<Env> {
        self.run_with(env, &RunOptions::default())
    }

    /// Run inference using cached embedded values, under `options`.
    ///
    /// A run that stops for its options returns [`TynxError::Cancelled`] or
    /// [`TynxError::WorkspaceLimit`] and drops the values it had computed. The session is
    /// unchanged and can run again.
    pub fn run_with(&self, env: Env, options: &RunOptions) -> Result<Env> {
        let _cancel = CancelScope::enter(options.cancel.clone());
        host::waiting(self.execute(env, options.workspace_limit))
    }

    /// Run inference like [`PreparedSession::run`], without ever waiting on the calling thread.
    ///
    /// Where a model computes a setting that an operator needs on the host, such as a shape, the
    /// future is pending until the device delivers it. A browser needs this, because a page
    /// cannot wait for the graphics card.
    ///
    /// The future needs no runtime and does not borrow the session: any executor can run it, and
    /// so can a caller that polls it once per frame. One poll queues all the work up to the next
    /// value it has to await. The outputs stay on the device; read them with
    /// [`Value::into_data_async`]. Dropping the future drops the run.
    ///
    /// An operator is called again after each value it awaited, so device work that it queued
    /// before is queued once more.
    pub fn run_async(&self, env: Env) -> impl Future<Output = Result<Env>> + Send + use<> {
        self.run_async_with(env, &RunOptions::default())
    }

    /// Run inference like [`PreparedSession::run_with`], without ever waiting on the calling
    /// thread. See [`PreparedSession::run_async`].
    ///
    /// The token is also checked after every value that the run awaited.
    pub fn run_async_with(
        &self,
        env: Env,
        options: &RunOptions,
    ) -> impl Future<Output = Result<Env>> + Send + use<> {
        let session = self.clone();
        let workspace_limit = options.workspace_limit;
        host::suspending(options.cancel.clone(), options.poll_budget, async move {
            session.execute(env, workspace_limit).await
        })
    }

    /// Read the outputs of a run into host data, without ever waiting on the calling thread.
    ///
    /// The data has the number types that the model declares, also where the device keeps a
    /// value in another one. The first poll queues all the reads.
    pub fn read_outputs(
        &self,
        outputs: Env,
    ) -> impl Future<Output = Result<HashMap<String, TensorData>>> + Send + use<> {
        let declared = self.session.outputs.clone();
        async move {
            let mut reads = outputs
                .into_iter()
                .map(|(name, value)| (name, Box::pin(value.into_data_async())))
                .collect::<Vec<_>>();
            let mut outputs = HashMap::new();
            poll_fn(|context| -> Poll<Result<()>> {
                let mut index = 0;
                while index < reads.len() {
                    let Poll::Ready(data) = reads[index].1.as_mut().poll(context) else {
                        index += 1;
                        continue;
                    };
                    let (name, _) = reads.swap_remove(index);
                    outputs.insert(name, data?);
                }
                if reads.is_empty() {
                    Poll::Ready(Ok(()))
                } else {
                    Poll::Pending
                }
            })
            .await?;
            for output in declared.iter() {
                let dtype = match &output.ty {
                    ArgType::Shape(_) => DType::I64,
                    ty => ty.elem_type(),
                };
                if let Some(data) = outputs.remove(&output.name) {
                    outputs.insert(output.name.clone(), data.convert_dtype(dtype));
                }
            }
            Ok(outputs)
        }
    }

    async fn execute(&self, mut env: Env, workspace_limit: Option<u64>) -> Result<Env> {
        self.validate_input_devices(&env)?;
        self.session.internalize_inputs(&mut env)?;
        let mut workspace = workspace_limit.map(|limit| Workspace::new(limit, &env));
        // A graph can return its inputs directly without ever reaching a node check.
        if self.session.graph.nodes.is_empty()
            && let Some(workspace) = &workspace
        {
            workspace.check_inputs()?;
        }
        for (id, value) in self.initializers.iter() {
            if !matches!(id, InitializerId::Unnamed { .. }) {
                env.insert(env_key(id), value.clone());
            }
        }
        run_graph_prepared(
            &self.session.graph,
            &mut env,
            &self.device,
            &self.initializers,
            &self.bodies,
            &self.plan,
            workspace.as_mut(),
        )
        .await
        .map_err(|error| self.session.with_model_name(error))?;
        self.session.outputs_on(&env, &self.device)
    }

    fn validate_input_devices(&self, env: &Env) -> Result<()> {
        for (name, value) in env {
            let Some(actual) = value.device() else {
                continue;
            };
            let compatible = match value {
                Value::Int(_) | Value::Bool(_) => {
                    actual.clone().inner() == self.device.clone().inner()
                        || value.is_missing_on(&self.device)
                }
                Value::Tensor(_) => {
                    actual == self.device && actual.is_autodiff() == self.device.is_autodiff()
                }
                Value::Scalar(_) | Value::Shape(_) => true,
            };
            if !compatible {
                return Err(TynxError::DeviceMismatch {
                    name: name.clone(),
                    expected: format!("{:?}", self.device),
                    actual: format!("{actual:?}"),
                });
            }
        }
        Ok(())
    }
}

impl ExecutionPlan {
    fn new(graph: &OnnxGraph) -> Self {
        let mut slot_ids = HashMap::<String, SlotId>::new();
        let mut slot_names = Vec::new();
        let mut slot = |name: &str| {
            if name.is_empty() {
                return None;
            }
            Some(*slot_ids.entry(name.to_string()).or_insert_with(|| {
                let id = SlotId(slot_names.len());
                slot_names.push(name.to_string());
                id
            }))
        };

        for input in &graph.inputs {
            slot(&input.name);
        }
        for node in &graph.nodes {
            for input in node.inputs() {
                slot(&input.name);
            }
            for output in node.outputs() {
                slot(&output.name);
            }
        }
        for output in &graph.outputs {
            slot(&output.name);
        }

        let mut nodes = vec![NodePlan::default(); graph.nodes.len()];
        for (node_index, node) in graph.nodes.iter().enumerate() {
            for (input_index, input) in node.inputs().iter().enumerate() {
                if let Some(id @ InitializerId::Unnamed { .. }) =
                    InitializerId::from_argument(input, node_index, input_index)
                {
                    nodes[node_index]
                        .unnamed_initializers
                        .push((input_index, id));
                }
            }
        }

        // Control-flow subgraphs inherit values from their outer environment. Until
        // subgraph captures have explicit slots, retain the conservative whole env.
        let has_control_flow = graph
            .nodes
            .iter()
            .any(|node| matches!(node, Node::If(_) | Node::Loop(_) | Node::Scan(_)));
        if !has_control_flow {
            let graph_outputs = graph
                .outputs
                .iter()
                .map(|output| output.name.as_str())
                .collect::<HashSet<_>>();
            let mut last_use = HashMap::<SlotId, usize>::new();
            for (node_index, node) in graph.nodes.iter().enumerate() {
                for input in node.inputs() {
                    if let Some(id) = slot_ids.get(&input.name) {
                        last_use.insert(*id, node_index);
                    }
                }
            }
            for (id, node_index) in last_use {
                let name = &slot_names[id.0];
                if !graph_outputs.contains(name.as_str())
                    && !graph.nodes[node_index]
                        .outputs()
                        .iter()
                        .any(|output| output.name == *name)
                {
                    nodes[node_index].dead_slots.push(id);
                }
            }
        }

        Self { slot_names, nodes }
    }
}

fn declared_output_names(data: &[u8]) -> Result<Vec<String>> {
    let model =
        ModelProto::parse_from_bytes(data).map_err(|error| TynxError::Parse(error.to_string()))?;
    let graph = model
        .graph
        .as_ref()
        .ok_or_else(|| TynxError::Parse("ONNX model has no graph".to_string()))?;
    Ok(graph
        .output
        .iter()
        .map(|output| output.name.clone())
        .collect())
}

fn declared_input_names(data: &[u8]) -> Result<Vec<String>> {
    let model =
        ModelProto::parse_from_bytes(data).map_err(|error| TynxError::Parse(error.to_string()))?;
    let graph = model
        .graph
        .as_ref()
        .ok_or_else(|| TynxError::Parse("ONNX model has no graph".to_string()))?;
    let initializer_names = graph
        .initializer
        .iter()
        .map(|initializer| initializer.name.as_str())
        .collect::<HashSet<_>>();
    Ok(graph
        .input
        .iter()
        .filter(|input| !initializer_names.contains(input.name.as_str()))
        .map(|input| input.name.clone())
        .collect())
}

fn declared_initializer_names(data: &[u8]) -> Result<HashMap<InitializerId, String>> {
    let model =
        ModelProto::parse_from_bytes(data).map_err(|error| TynxError::Parse(error.to_string()))?;
    let graph = model
        .graph
        .as_ref()
        .ok_or_else(|| TynxError::Parse("ONNX model has no graph".to_string()))?;
    let mut names = HashMap::new();
    for (data_id, initializer) in graph.initializer.iter().enumerate() {
        if initializer.name.is_empty() {
            continue;
        }
        names.insert(InitializerId::Static(data_id), initializer.name.clone());
        names.insert(
            InitializerId::Named(format!("constant{}_out1", data_id + 1)),
            initializer.name.clone(),
        );
    }
    Ok(names)
}

async fn run_graph_prepared(
    graph: &OnnxGraph,
    env: &mut Env,
    device: &Device,
    initializers: &HashMap<InitializerId, Value>,
    bodies: &BodyValues,
    plan: &ExecutionPlan,
    mut workspace: Option<&mut Workspace>,
) -> Result<()> {
    for (node_index, node) in graph.nodes.iter().enumerate() {
        host::pause().await;
        check_cancelled()?;
        let node_plan = &plan.nodes[node_index];
        for (input_index, id) in &node_plan.unnamed_initializers {
            if let Some(value) = initializers.get(id) {
                env.insert(
                    env_key(&InitializerId::Unnamed {
                        node_index,
                        input_index: *input_index,
                    }),
                    value.clone(),
                );
            }
        }

        let dead_slots = &node_plan.dead_slots;
        if let Some(workspace) = workspace.as_deref_mut() {
            workspace.set_dying(dead_slots.iter().map(|id| plan.slot_names[id.0].as_str()));
        }
        execute_and_insert(node, env, device, Some(bodies), workspace.as_deref()).await?;

        for (input_index, _) in &node_plan.unnamed_initializers {
            env.remove(&env_key(&InitializerId::Unnamed {
                node_index,
                input_index: *input_index,
            }));
        }
        if let Some(workspace) = workspace.as_deref_mut() {
            count_outputs(node, env, workspace);
        }
        for slot in dead_slots {
            let name = &plan.slot_names[slot.0];
            env.remove(name);
            if let Some(workspace) = workspace.as_deref_mut() {
                workspace.remove(name);
            }
        }
        if let Some(workspace) = workspace.as_deref() {
            workspace.check(node)?;
        }
    }
    Ok(())
}

fn count_outputs(node: &Node, env: &Env, workspace: &mut Workspace) {
    // A constant is one of the model's prepared values.
    if matches!(node, Node::Constant(_)) {
        return;
    }
    // A node that passes its input on only gives it another name.
    if passes_input_on(node)
        && let Some(input) = node.inputs().first()
    {
        workspace.remove(&input.name);
    }
    for output in node.outputs() {
        if let Some(value) = env.get(&output.name) {
            workspace.insert(&output.name, value);
        }
    }
}

/// Names from the model for the nodes of the parsed graph, as far as they are certain.
///
/// The parser drops them and calls the nth node of an operator `relu3` or `conv2d3`. Counting the
/// model's nodes gives the name back, unless the parser fused nodes. A node without a certain name
/// is described by the weight that it uses.
fn node_names(
    data: &[u8],
    graph: &OnnxGraph,
    weights: &HashMap<InitializerId, String>,
) -> Result<HashMap<String, String>> {
    let model =
        ModelProto::parse_from_bytes(data).map_err(|error| TynxError::Parse(error.to_string()))?;
    let mut declared = HashMap::<String, Vec<&str>>::new();
    for node in model.graph.iter().flat_map(|graph| &graph.node) {
        let operator = node.op_type.to_lowercase();
        declared.entry(operator).or_default().push(&node.name);
        // The parser makes a Linear of both, and takes in an Add behind a MatMul.
        if matches!(node.op_type.as_str(), "MatMul" | "Gemm") {
            declared
                .entry("linear".to_string())
                .or_default()
                .push(&node.name);
        }
    }
    let count = |kind: fn(&Node) -> bool| graph.nodes.iter().filter(|node| kind(node)).count();
    let linear = count(|node| matches!(node, Node::Linear(_)));
    if linear > 0 && declared.contains_key("matmul") {
        declared.remove("add");
    }
    if declared
        .get("linear")
        .is_some_and(|names| names.len() != linear)
    {
        declared.remove("linear");
    }
    // `conv2d3` is the third Conv.
    let parts = |name: &str| {
        let kind = name.trim_end_matches(|character: char| character.is_ascii_digit());
        let index = name[kind.len()..].parse::<usize>().ok()?.checked_sub(1)?;
        let operator = ["1d", "2d", "3d"]
            .iter()
            .find_map(|dims| kind.strip_suffix(dims))
            .unwrap_or(kind);
        Some((kind.to_string(), operator.to_string(), index))
    };
    let mut kinds = HashMap::<String, HashSet<String>>::new();
    for node in &graph.nodes {
        if let Some((kind, operator, _)) = parts(node.name()) {
            kinds.entry(operator).or_default().insert(kind);
        }
    }
    let declared_name = |node: &Node| {
        let (_, operator, index) = parts(node.name())?;
        let name = declared.get(&operator)?.get(index)?;
        // Convolutions of several dimensions are counted apart.
        (kinds[&operator].len() == 1 && !name.is_empty()).then(|| name.to_string())
    };
    let described_by_weight = |node: &Node| {
        node.inputs().iter().enumerate().find_map(|(index, input)| {
            let weight = weights.get(&InitializerId::from_argument(input, 0, index)?)?;
            Some(format!("{} with {weight}", node.name()))
        })
    };
    let names = graph.nodes.iter().filter_map(|node| {
        let name = declared_name(node).or_else(|| described_by_weight(node))?;
        Some((node.name().to_string(), name))
    });
    Ok(names.collect())
}

/// A run of a graph. It is boxed because a control-flow operator runs graphs inside of one.
pub(crate) type GraphRun<'a> = Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>>;

/// Run a graph that is not prepared, or a body with its values from `bodies`.
///
/// The graph keeps its values until it ends, so `workspace` counts all of them.
pub(crate) fn run_graph<'a>(
    graph: &'a OnnxGraph,
    env: &'a mut Env,
    device: &'a Device,
    bodies: Option<&'a BodyValues>,
    mut workspace: Option<Workspace>,
) -> GraphRun<'a> {
    Box::pin(async move {
        let own = bodies.and_then(|bodies| bodies.of(graph));
        for (id, value) in own.into_iter().flatten() {
            if !matches!(id, InitializerId::Unnamed { .. }) {
                env.insert(env_key(id), value.clone());
            }
        }
        for (node_index, node) in graph.nodes.iter().enumerate() {
            host::pause().await;
            check_cancelled()?;
            let mut unnamed = Vec::new();
            for (input_index, input) in node.inputs().iter().enumerate() {
                let id = InitializerId::from_argument(input, node_index, input_index);
                if let Some(id @ InitializerId::Unnamed { .. }) = id
                    && let Some(value) = own.and_then(|own| own.get(&id))
                {
                    unnamed.push(env_key(&id));
                    env.insert(env_key(&id), value.clone());
                }
            }
            execute_and_insert(node, env, device, bodies, workspace.as_ref()).await?;
            for name in unnamed {
                env.remove(&name);
            }
            if let Some(workspace) = &mut workspace {
                count_outputs(node, env, workspace);
                workspace.check(node)?;
            }
        }
        Ok(())
    })
}

/// Separates the name of a control-flow node from that of a node in its body.
const BODY_NODE: &str = " > ";

async fn execute_and_insert(
    node: &Node,
    env: &mut Env,
    device: &Device,
    bodies: Option<&BodyValues>,
    workspace: Option<&Workspace>,
) -> Result<()> {
    let is_missing = takes_missing_integers(node, env, device);
    let runs_on_host = is_missing || runs_on_host(node, env, device);
    let host = runs_on_host.then(host_device).flatten();
    // The device may store the result of such a node in half the bytes, so only that counts.
    let workspace = workspace.filter(|_| !is_missing);
    let values = execute_async(
        node,
        env,
        host.as_ref().unwrap_or(device),
        bodies,
        workspace,
    )
    .await
    .map_err(|mut error| match &mut error {
        TynxError::Cancelled => error,
        // Code that sets a limit matches this error, so no other error goes around it.
        TynxError::WorkspaceLimit { node: inner, .. } => {
            *inner = if inner.is_empty() {
                node.name().to_string()
            } else {
                format!("{}{BODY_NODE}{inner}", node.name())
            };
            error
        }
        _ => TynxError::Node {
            node: node.name().to_string(),
            operator: operator_kind(node),
            source: Box::new(error),
        },
    })?;
    if values.len() != node.outputs().len() {
        return Err(TynxError::Shape(format!(
            "node '{}' returned {} values for {} outputs",
            node.name(),
            values.len(),
            node.outputs().len()
        )));
    }

    for (output, mut value) in node.outputs().iter().zip(values) {
        if is_missing && !matches!(output.ty, ArgType::Shape(_)) {
            // It is data, so upload it once and not for every node that uses it.
            value = value
                .moved_to(device)?
                .ok_or_else(|| TynxError::MissingValue(output.name.clone()))?;
        }
        env.insert(output.name.clone(), value);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use onnx_ir::{
        GraphProto, ModelProto, Node, TypeProto, ValueInfoProto,
        node::identity::{IdentityNode, IdentityNodeBuilder},
    };
    use protobuf::{Message, MessageField};

    use super::*;
    use crate::{Scalar, TynxError, Value};

    fn session_from_graph(graph: OnnxGraph) -> Session {
        Session {
            inputs: Arc::new(graph.inputs.clone()),
            outputs: Arc::new(graph.outputs.clone()),
            graph: Arc::new(graph),
            initializer_names: Arc::new(HashMap::new()),
            node_names: Arc::new(HashMap::new()),
        }
    }

    #[test]
    fn reports_invalid_model_bytes() {
        let error = Session::from_bytes(b"not an ONNX model").unwrap_err();

        assert!(matches!(error, TynxError::Parse(_)));
    }

    #[test]
    fn structural_validation_does_not_require_a_default_domain_opset() {
        let mut model = ModelProto::parse_from_bytes(&identity_model_bytes("x", "y")).unwrap();
        model.opset_import[0].domain = "ai.onnx.ml".to_string();
        model.graph.as_mut().unwrap().node[0].domain = "ai.onnx.ml".to_string();

        validate_model(&model.write_to_bytes().unwrap()).unwrap();
    }

    #[test]
    fn rejects_unknown_future_opset_for_default_domain_nodes() {
        let mut model = ModelProto::parse_from_bytes(&identity_model_bytes("x", "y")).unwrap();
        model.opset_import[0].version = 999;

        let error = validate_model(&model.write_to_bytes().unwrap()).unwrap_err();

        assert!(
            error
                .to_string()
                .contains("unsupported default-domain ONNX opset 999")
        );
    }

    #[test]
    fn rejects_what_attention_can_do_since_opset_25() {
        let model = |window: i64| {
            let mut model = ModelProto::parse_from_bytes(&identity_model_bytes("x", "y")).unwrap();
            model.opset_import[0].version = 25;
            let node = &mut model.graph.as_mut().unwrap().node[0];
            node.op_type = "Attention".to_string();
            node.attribute.push(Default::default());
            node.attribute[0].name = "left_window_size".to_string();
            node.attribute[0].i = window;
            model.write_to_bytes().unwrap()
        };

        validate_model(&model(-1)).unwrap();
        let error = validate_model(&model(4)).unwrap_err().to_string();

        assert!(error.contains("Attention with left_window_size"), "{error}");
    }

    #[test]
    fn rejects_duplicate_node_output_writers() {
        let mut model = ModelProto::parse_from_bytes(&identity_model_bytes("x", "y")).unwrap();
        let duplicate = model.graph.node[0].clone();
        model.graph.as_mut().unwrap().node.push(duplicate);

        let error = Session::from_bytes(&model.write_to_bytes().unwrap()).unwrap_err();

        assert!(error.to_string().contains("'y' has more than one writer"));
    }

    #[test]
    fn rejects_dangling_node_inputs_during_load() {
        let mut model = ModelProto::parse_from_bytes(&identity_model_bytes("x", "y")).unwrap();
        model.graph.as_mut().unwrap().node[0].input[0] = "ghost".to_string();

        let error = Session::from_bytes(&model.write_to_bytes().unwrap()).unwrap_err();

        assert!(error.to_string().contains("unknown value 'ghost'"));
    }

    #[test]
    fn runs_an_identity_graph() {
        let identity = IdentityNodeBuilder::new("identity")
            .input_scalar("x", DType::I64)
            .output_scalar("y", DType::I64)
            .build();
        let mut graph = OnnxGraph::default();
        graph.inputs = identity.inputs.clone();
        graph.outputs = identity.outputs.clone();
        graph.nodes.push(Node::Identity(identity));
        let session = session_from_graph(graph);
        let mut inputs = Env::new();
        inputs.insert("x".to_string(), Value::Scalar(Scalar::I64(42)));

        let outputs = session.run(&Device::default(), inputs).unwrap();

        assert!(matches!(
            outputs.get("y"),
            Some(Value::Scalar(Scalar::I64(42)))
        ));
    }

    #[test]
    fn prepares_and_reuses_an_embedded_value() {
        let mut identity = IdentityNodeBuilder::new("identity")
            .input_scalar("unused", DType::I64)
            .output_scalar("y", DType::I64)
            .build();
        identity.inputs[0] = Argument::from_const_i64("constant", 42);
        let mut graph = OnnxGraph::default();
        graph.outputs = identity.outputs.clone();
        graph.nodes.push(Node::Identity(identity));
        let session = session_from_graph(graph);
        let prepared = session.prepare(&Device::default()).unwrap();

        assert_eq!(prepared.initializer_count(), 1);
        for _ in 0..2 {
            let outputs = prepared.run(Env::new()).unwrap();
            assert!(matches!(
                outputs.get("y"),
                Some(Value::Scalar(Scalar::I64(42)))
            ));
        }
    }

    #[test]
    fn prepared_session_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<PreparedSession>();
    }

    #[test]
    fn prepared_session_can_run_concurrently() {
        let mut identity = IdentityNodeBuilder::new("identity")
            .input_scalar("unused", DType::I64)
            .output_scalar("y", DType::I64)
            .build();
        identity.inputs[0] = Argument::from_const_i64("constant", 42);
        let mut graph = OnnxGraph::default();
        graph.outputs = identity.outputs.clone();
        graph.nodes.push(Node::Identity(identity));
        let session = session_from_graph(graph);
        let prepared = Arc::new(session.prepare(&Device::default()).unwrap());

        let threads = (0..2)
            .map(|_| {
                let prepared = prepared.clone();
                std::thread::spawn(move || prepared.run(Env::new()).unwrap())
            })
            .collect::<Vec<_>>();
        for thread in threads {
            let outputs = thread.join().unwrap();
            assert!(matches!(
                outputs.get("y"),
                Some(Value::Scalar(Scalar::I64(42)))
            ));
        }
    }

    #[test]
    #[cfg(feature = "training")]
    fn prepared_session_rejects_an_input_with_different_capabilities() {
        let identity = IdentityNodeBuilder::new("identity")
            .input_tensor("x", 1, DType::F32)
            .output_tensor("y", 1, DType::F32)
            .build();
        let mut graph = OnnxGraph::default();
        graph.inputs = identity.inputs.clone();
        graph.outputs = identity.outputs.clone();
        graph.nodes.push(Node::Identity(identity));
        let session = session_from_graph(graph);
        let prepared = session.prepare(&Device::default()).unwrap();
        let mut inputs = Env::new();
        inputs.insert(
            "x".to_string(),
            Value::from_tensor_data(
                burn::tensor::TensorData::new(vec![1.0_f32], [1]),
                1,
                &Device::default().autodiff(),
            )
            .unwrap(),
        );

        assert!(matches!(
            prepared.run(inputs),
            Err(TynxError::DeviceMismatch { .. })
        ));
    }

    #[test]
    #[cfg(feature = "training")]
    fn prepared_autodiff_session_accepts_integer_input_on_inner_device() {
        let identity = IdentityNodeBuilder::new("identity")
            .input_tensor("x", 1, DType::I64)
            .output_tensor("y", 1, DType::I64)
            .build();
        let mut graph = OnnxGraph::default();
        graph.inputs = identity.inputs.clone();
        graph.outputs = identity.outputs.clone();
        graph.nodes.push(Node::Identity(identity));
        let session = session_from_graph(graph);
        let device = Device::default();
        let prepared = session.prepare(&device.clone().autodiff()).unwrap();
        let mut inputs = Env::new();
        inputs.insert(
            "x".to_string(),
            Value::from_tensor_data(
                burn::tensor::TensorData::new(vec![1_i64, 5], [2]),
                1,
                &device,
            )
            .unwrap(),
        );

        let outputs = prepared.run(inputs).unwrap();
        let output = outputs.get("y").unwrap().clone().into_int().unwrap();
        assert_eq!(output.into_data().iter::<i64>().collect::<Vec<_>>(), [1, 5]);
    }

    #[test]
    fn execution_plan_records_last_uses_as_slots() {
        let first = IdentityNodeBuilder::new("first")
            .input_scalar("x", DType::I64)
            .output_scalar("middle", DType::I64)
            .build();
        let second = IdentityNodeBuilder::new("second")
            .input_scalar("middle", DType::I64)
            .output_scalar("y", DType::I64)
            .build();
        let mut graph = OnnxGraph::default();
        graph.inputs = first.inputs.clone();
        graph.outputs = second.outputs.clone();
        graph.nodes.push(Node::Identity(first));
        graph.nodes.push(Node::Identity(second));

        let plan = ExecutionPlan::new(&graph);
        let dead_after_first = plan.nodes[0]
            .dead_slots
            .iter()
            .map(|slot| plan.slot_names[slot.0].as_str())
            .collect::<Vec<_>>();
        let dead_after_second = plan.nodes[1]
            .dead_slots
            .iter()
            .map(|slot| plan.slot_names[slot.0].as_str())
            .collect::<Vec<_>>();

        assert_eq!(dead_after_first, ["x"]);
        assert_eq!(dead_after_second, ["middle"]);
    }

    #[test]
    fn preserves_declared_output_names_after_identity_simplification() {
        let data = identity_model_bytes("ids", "out");

        let session = Session::from_bytes(&data).unwrap();
        let mut inputs = Env::new();
        inputs.insert("ids".to_string(), Value::Scalar(Scalar::I64(42)));
        let outputs = session.run(&Device::default(), inputs).unwrap();

        assert_eq!(
            session
                .outputs()
                .iter()
                .map(|output| output.name.as_str())
                .collect::<Vec<_>>(),
            ["out"]
        );
        assert!(outputs.contains_key("out"));
        assert!(!outputs.contains_key("ids"));
        assert_eq!(session.internal_output_name("out"), Some("ids"));
        assert_eq!(
            session.output_name_mapping().collect::<Vec<_>>(),
            [("out", "ids")]
        );
    }

    #[test]
    fn preserves_declared_input_names_and_maps_them_for_execution() {
        let data = identity_model_bytes("ModelInput", "ModelOutput");

        let session = Session::from_bytes(&data).unwrap();
        assert_eq!(session.inputs()[0].name, "ModelInput");
        assert_eq!(session.graph().inputs[0].name, "model_input");
        assert_eq!(
            session.internal_input_name("ModelInput"),
            Some("model_input")
        );
        assert_eq!(
            session.input_name_mapping().collect::<Vec<_>>(),
            [("ModelInput", "model_input")]
        );

        let mut inputs = Env::new();
        inputs.insert("ModelInput".to_string(), Value::Scalar(Scalar::I64(42)));
        let outputs = session.run(&Device::default(), inputs).unwrap();
        assert!(matches!(
            outputs.get("ModelOutput"),
            Some(Value::Scalar(Scalar::I64(42)))
        ));
    }

    #[test]
    fn keeps_input_names_apart_that_the_parser_folds() {
        let mut graph = GraphProto::new();
        graph.input.push(value_info("Input"));
        graph.input.push(value_info("input"));
        graph.output.push(value_info("sum"));
        graph.node.push(Default::default());
        graph.node[0].op_type = "Add".to_string();
        graph.node[0].input = vec!["Input".to_string(), "input".to_string()];
        graph.node[0].output = vec!["sum".to_string()];

        let mut model = ModelProto::new();
        model.ir_version = 8;
        model.graph = MessageField::some(graph);
        model.opset_import.push(Default::default());
        model.opset_import[0].version = 13;

        let session = Session::from_bytes(&model.write_to_bytes().unwrap()).unwrap();
        let names: Vec<_> = session.inputs().iter().map(|input| &input.name).collect();
        assert_eq!(names, ["Input", "input"]);
        assert_ne!(
            session.internal_input_name("Input"),
            session.internal_input_name("input")
        );
    }

    fn identity_model_bytes(input_name: &str, output_name: &str) -> Vec<u8> {
        let mut graph = GraphProto::new();
        graph.input.push(value_info(input_name));
        graph.output.push(value_info(output_name));
        graph.node.push(Default::default());
        graph.node[0].op_type = "Identity".to_string();
        graph.node[0].input = vec![input_name.to_string()];
        graph.node[0].output = vec![output_name.to_string()];

        let mut model = ModelProto::new();
        model.ir_version = 8;
        model.graph = MessageField::some(graph);
        model.opset_import.push(Default::default());
        model.opset_import[0].version = 13;
        model.write_to_bytes().unwrap()
    }

    fn value_info(name: &str) -> ValueInfoProto {
        let mut value = ValueInfoProto::new();
        value.name = name.to_string();
        let mut ty = TypeProto::new();
        ty.mut_tensor_type().elem_type = 7;
        value.type_ = MessageField::some(ty);
        value
    }
    fn identity(name: &str, input: &str, output: &str) -> IdentityNode {
        IdentityNodeBuilder::new(name)
            .input_tensor(input, 1, DType::F32)
            .output_tensor(output, 1, DType::F32)
            .build()
    }

    /// Identity nodes as `(name, input, output)` over the graph input `x`.
    fn identity_graph(links: &[(&str, &str, &str)], outputs: &[&str]) -> OnnxGraph {
        let nodes = links
            .iter()
            .map(|(name, input, output)| identity(name, input, output))
            .collect::<Vec<_>>();
        let mut graph = OnnxGraph::default();
        graph.inputs = nodes[0].inputs.clone();
        graph.outputs = nodes
            .iter()
            .flat_map(|node| node.outputs.iter())
            .filter(|output| outputs.contains(&output.name.as_str()))
            .cloned()
            .collect();
        graph.nodes = nodes.into_iter().map(Node::Identity).collect();
        graph
    }

    fn prepared(links: &[(&str, &str, &str)], outputs: &[&str]) -> PreparedSession {
        session_from_graph(identity_graph(links, outputs))
            .prepare(&Device::default())
            .unwrap()
    }

    /// One float32 tensor of 4096 bytes named `x`.
    fn tensor_input() -> Env {
        let data = TensorData::new(vec![0.0_f32; 1024], [1024]);
        let mut env = Env::new();
        env.insert(
            "x".into(),
            Value::from_tensor_data(data, 1, &Device::default()).unwrap(),
        );
        env
    }

    const CHAIN: [(&str, &str, &str); 3] = [
        ("first", "x", "a"),
        ("second", "a", "b"),
        ("third", "b", "c"),
    ];

    #[test]
    fn cancelled_token_stops_the_run_and_leaves_the_session_usable() {
        let session = prepared(&CHAIN, &["c"]);
        let token = CancelToken::new();
        assert!(!token.is_cancelled());
        let options = RunOptions::new().with_cancel(token.clone());
        token.cancel();

        let error = session.run_with(tensor_input(), &options).unwrap_err();

        assert_eq!(error, TynxError::Cancelled);
        assert!(session.run(tensor_input()).unwrap().contains_key("c"));
    }

    #[test]
    fn cancellation_is_checked_before_every_node() {
        let session = prepared(&CHAIN, &["c"]);
        for (checks, cancelled) in [(0, true), (2, true), (3, false)] {
            let options = RunOptions::new().with_cancel(CancelToken::cancelling_after(checks));
            let result = session.run_with(tensor_input(), &options);
            assert_eq!(
                result.err(),
                cancelled.then_some(TynxError::Cancelled),
                "token cancelling after {checks} checks"
            );
        }
    }

    #[test]
    fn nested_graphs_check_the_token_of_their_run() {
        let graph = identity_graph(&CHAIN, &["c"]);
        let device = Device::default();
        {
            let _scope = CancelScope::enter(Some(CancelToken::cancelling_after(1)));
            let mut env = tensor_input();
            assert_eq!(
                host::waiting(run_graph(&graph, &mut env, &device, None, None)),
                Err(TynxError::Cancelled)
            );
            assert!(env.contains_key("a") && !env.contains_key("b"));
        }
        assert_eq!(check_cancelled(), Ok(()));

        let outer = CancelToken::new();
        let _outer = CancelScope::enter(Some(outer.clone()));
        {
            let _inner = CancelScope::enter(None);
            outer.cancel();
            assert_eq!(check_cancelled(), Ok(()));
        }
        assert_eq!(check_cancelled(), Err(TynxError::Cancelled));
    }

    #[test]
    fn workspace_limit_leaves_out_values_no_later_node_reads() {
        // Each value of the chain dies at its only reader, so one tensor is alive after every node.
        let session = prepared(&CHAIN, &["c"]);

        let within = RunOptions::new().with_workspace_limit(4096);
        assert!(session.run_with(tensor_input(), &within).is_ok());

        let below = RunOptions::new().with_workspace_limit(4095);
        assert_eq!(
            session.run_with(tensor_input(), &below).unwrap_err(),
            TynxError::WorkspaceLimit {
                node: "first".into(),
                live_bytes: 4096,
                needed_bytes: 4096,
                limit: 4095,
            }
        );
        assert!(session.run(tensor_input()).is_ok());
    }

    #[test]
    fn workspace_limit_names_the_node_that_exceeds_it() {
        // Every node reads `x` and every output is a graph output, so the values accumulate:
        // 8192 bytes after `first`, 12288 after `second`, and 12288 after `third` frees `x`.
        let links = [
            ("first", "x", "a"),
            ("second", "x", "b"),
            ("third", "x", "c"),
        ];
        let session = prepared(&links, &["a", "b", "c"]);

        let below = RunOptions::new().with_workspace_limit(10_000);
        assert_eq!(
            session.run_with(tensor_input(), &below).unwrap_err(),
            TynxError::WorkspaceLimit {
                node: "second".into(),
                live_bytes: 12_288,
                needed_bytes: 4096,
                limit: 10_000,
            }
        );

        let within = RunOptions::new().with_workspace_limit(12_288);
        assert_eq!(session.run_with(tensor_input(), &within).unwrap().len(), 3);
    }
}

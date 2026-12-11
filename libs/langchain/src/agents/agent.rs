//! Running an agent.

use std::collections::BTreeMap;
use std::sync::Arc;

use futures::StreamExt;
use futures::stream::BoxStream;
use langchain_core::callbacks::{EventFilter, StreamEvent};
use langchain_core::{ChatModel, Error, Message, Result};
use langgraph::{
    Answers, Graph, GraphRunStream, Input, RunConfig, RunOutput, Status, StreamItem, StreamMode,
    StreamTransformer, StreamTransformerFactory,
};

use serde::Serialize;
use serde_json::Value;

use super::{AgentBuilder, AgentOutcome, AgentState, AgentUpdate, Decision, Finish, StateSchema};

/// Steps one run of an agent may take unless the config sets a
/// [step limit](RunConfig::with_step_limit), Python's `recursion_limit` of
/// 9 999 that `create_agent` binds. Steps count as in Python, since the agent
/// has Python's nodes: one per middleware hook, the model, and the tools. A
/// run that needs more fails with [`Error::LimitExceeded`] and the message of
/// `GraphRecursionError`, for example when middleware keeps sending a run
/// that ended at a limit back to the model.
pub const AGENT_STEP_LIMIT: usize = 9_999;

/// A model that calls tools until it can answer. Cloning it is cheap.
///
/// Tools that require approval are denied unless the agent was told who can
/// approve them.
#[derive(Clone)]
pub struct Agent {
    pub(super) graph: Graph<AgentState>,
    pub(super) max_parallel_tools: usize,
    pub(super) state_schema: Arc<StateSchema>,
    pub(super) name: Option<String>,
    /// The config every run starts from, Python's `.with_config(...)` of
    /// `create_agent`: its metadata.
    pub(super) defaults: Arc<RunConfig>,
    /// Python's `debug=True`: runs print their updates and values.
    pub(super) debug: bool,
    /// Entries of the data a run's input cannot set and its output does not
    /// show; see [`Visibility`].
    pub(super) visibility: Arc<Visibility>,
}

/// Entries of [`AgentState::data`] left out of a run's input or output,
/// Python's input and output schemas of `create_agent`, which leave out the
/// fields annotated `OmitFromInput`, `OmitFromOutput`, or `PrivateStateAttr`.
#[derive(Debug, Clone, Default)]
pub(super) struct Visibility {
    pub input: std::collections::BTreeSet<String>,
    pub output: std::collections::BTreeSet<String>,
}

impl Visibility {
    /// Those of the agent's own state (Python's `AgentState`: `jump_to` is
    /// private, `structured_response` is not taken from the input; the count
    /// of structured-answer retries, which Python keeps outside the state, is
    /// private) and of the declared state.
    pub fn new(schema: &StateSchema) -> Self {
        let mut input: std::collections::BTreeSet<String> =
            schema.omitted_from_input().map(str::to_owned).collect();
        let mut output: std::collections::BTreeSet<String> =
            schema.omitted_from_output().map(str::to_owned).collect();
        let private = [super::nodes::JUMP_KEY];
        input.extend(private.iter().map(|key| (*key).to_owned()));
        input.insert(super::structured::RESPONSE_KEY.to_owned());
        output.extend(private.iter().map(|key| (*key).to_owned()));
        Self { input, output }
    }

    /// The input without what it may not set, its messages with ids, as
    /// Python gives the messages of an input before it is saved.
    fn input(&self, input: Input<AgentUpdate>) -> Input<AgentUpdate> {
        match input {
            Input::New(mut update) => {
                update.data.retain(|key, _| !self.input.contains(key));
                update.replace_data.retain(|key, _| !self.input.contains(key));
                update.overwrite.retain(|key, _| !self.input.contains(key));
                super::state::ensure_ids(
                    update.messages.iter_mut().chain(update.replace_messages.iter_mut().flatten()),
                );
                Input::New(update)
            }
            other => other,
        }
    }

    /// A state as the output shows it: without the keys left out of it, and
    /// without the counters, which are not part of Python's state.
    fn shown(&self, state: &mut serde_json::Map<String, Value>) {
        state.retain(|key, _| !self.output.contains(key) && key != super::PROGRESS_KEY);
    }

    /// The state without what the output does not show.
    fn state(&self, state: &mut AgentState) {
        state.data.retain(|key, _| !self.output.contains(key));
    }

    /// A stream item without what the output does not show: the state of
    /// `values` events and of the final output.
    fn item(&self, item: &mut StreamItem<AgentState>) {
        match item {
            StreamItem::Output(output) => self.state(&mut output.state),
            StreamItem::Event(event) => {
                if let langgraph::EventKind::State(Value::Object(state)) = &mut event.kind
                    && event.namespace.is_empty()
                {
                    self.shown(state);
                }
            }
        }
    }
}

/// Leaves out of the snapshots of a v3 run what the agent's output does not
/// show, as Python's output channels do; it sees events first.
struct OutputFilter {
    visibility: Arc<Visibility>,
    scope: Vec<String>,
}

impl StreamTransformer for OutputFilter {
    fn before_builtins(&self) -> bool {
        true
    }

    fn init(&mut self) -> Vec<(String, langgraph::Projection)> {
        Vec::new()
    }

    fn process(&mut self, event: &mut langgraph::ProtocolEvent) -> Result<bool> {
        if event.method == "values"
            && event.namespace.is_empty()
            && self.scope.is_empty()
            && let Value::Object(state) = &mut event.data
        {
            self.visibility.shown(state);
        }
        Ok(true)
    }
}

/// Starts describing an agent around a chat model, LangChain's `createAgent`
/// (Python `create_agent`). The same as [`Agent::builder`].
///
/// ```
/// use std::sync::Arc;
/// use langchain::agents::create_agent;
/// use langchain::testing::FakeChatModel;
/// use langchain::AiMessage;
///
/// # async fn demo() -> langchain::Result<()> {
/// let model = Arc::new(FakeChatModel::new([Ok(AiMessage::new("Hi!"))]));
/// let agent = create_agent(model).system("Answer briefly.").build()?;
/// let outcome = agent.run("Hello").await?;
/// assert_eq!(outcome.text(), "Hi!");
/// # Ok(())
/// # }
/// ```
pub fn create_agent(model: Arc<dyn ChatModel>) -> AgentBuilder {
    AgentBuilder::new(model)
}

/// Like [`create_agent`], with the model chosen by name through
/// [`init_chat_model`](crate::init_chat_model), such as
/// `"anthropic:claude-sonnet-5-5"` or `"openai:gpt-5"`. Fails when the name is
/// unclear or the provider's feature is not compiled in.
pub fn create_agent_from(model: &str) -> Result<AgentBuilder> {
    crate::chat_models::init_chat_model(model).map(create_agent)
}

impl Agent {
    /// Starts describing an agent; see [`create_agent`].
    pub fn builder(model: Arc<dyn ChatModel>) -> AgentBuilder {
        AgentBuilder::new(model)
    }

    /// Runs on one user message, for agents without a checkpointer.
    pub async fn run(&self, input: impl Into<String>) -> Result<AgentOutcome> {
        self.invoke(vec![Message::human(input)], &RunConfig::default()).await
    }

    /// Adds messages to the conversation and runs.
    pub async fn invoke(&self, messages: Vec<Message>, config: &RunConfig) -> Result<AgentOutcome> {
        self.resume(Self::input(messages), config).await
    }

    /// Like [`invoke`](Self::invoke), also setting fields of the typed extra
    /// state (see [`AgentBuilder::state_schema`]) before the run starts.
    pub async fn invoke_with_state<S: Serialize>(
        &self,
        messages: Vec<Message>,
        state: &S,
        config: &RunConfig,
    ) -> Result<AgentOutcome> {
        self.resume(Self::input_with_state(messages, state)?, config).await
    }

    /// Starts or continues a run, for example after an error or an interrupt.
    pub async fn resume(
        &self,
        input: Input<AgentUpdate>,
        config: &RunConfig,
    ) -> Result<AgentOutcome> {
        let input = self.visibility.input(input);
        let config = self.config(config);
        // Boxed: a run is a large future, kept off the caller's stack.
        let mut output = if self.debug {
            Box::pin(self.run_printing(input, config)).await?
        } else {
            Box::pin(self.graph.run(input, &config)).await?
        };
        self.visibility.state(&mut output.state);
        Ok(AgentOutcome::from(output))
    }

    /// Answers requests to review the calls of a model reply
    /// ([`HitlRequest`](super::HitlRequest)), by interrupt identifier, with
    /// one decision per call, in order, and continues: Python's
    /// `Command(resume={"decisions": [...]})`.
    pub async fn decide(
        &self,
        decisions: impl IntoIterator<Item = (String, Vec<Decision>)>,
        config: &RunConfig,
    ) -> Result<AgentOutcome> {
        let answers = decisions
            .into_iter()
            .map(|(id, decisions)| {
                Ok((id, serde_json::to_value(super::HitlResponse { decisions })?))
            })
            .collect::<serde_json::Result<BTreeMap<_, _>>>()
            .map_err(|e| Error::InvalidInput(e.to_string()))?;
        self.resume(Input::Resume(Answers::ById(answers)), config).await
    }

    /// Answers per-call review requests
    /// ([`ToolApprovalRequest`](super::ToolApprovalRequest)), one decision per
    /// interrupt identifier, and continues: Python's
    /// `Command(resume={interrupt_id: decision, ...})`. Open requests that
    /// are not answered stay open.
    pub async fn decide_each(
        &self,
        decisions: impl IntoIterator<Item = (String, Decision)>,
        config: &RunConfig,
    ) -> Result<AgentOutcome> {
        let answers = decisions
            .into_iter()
            .map(|(id, decision)| Ok((id, serde_json::to_value(decision)?)))
            .collect::<serde_json::Result<BTreeMap<_, _>>>()
            .map_err(|e| Error::InvalidInput(e.to_string()))?;
        self.resume(Input::Resume(Answers::ById(answers)), config).await
    }

    /// Starts or continues a run and reports events, Python's `stream`. Turn
    /// the final output into an [`AgentOutcome`] with `from`.
    ///
    /// As in Python, the stream transformers of the middleware (such as
    /// [`Pii`](super::middleware::Pii), which redacts events) and of
    /// [`AgentBuilder::transformer`] do not apply here; they apply to
    /// [`stream_events_v3`](Self::stream_events_v3).
    pub fn stream(
        &self,
        input: Input<AgentUpdate>,
        config: &RunConfig,
        modes: &[StreamMode],
    ) -> BoxStream<'static, Result<StreamItem<AgentState>>> {
        let visibility = Arc::clone(&self.visibility);
        let input = visibility.input(input);
        if !self.debug {
            return Box::pin(self.graph.stream(input, self.config(config), modes).map(
                move |item| {
                    item.map(|mut item| {
                        visibility.item(&mut item);
                        item
                    })
                },
            ));
        }
        // Python's `debug=True`: updates and values are printed, and reported
        // only if asked for.
        let wanted: Vec<StreamMode> = modes.to_vec();
        let mut all = wanted.clone();
        for mode in [StreamMode::Updates, StreamMode::Values] {
            if !all.contains(&mode) {
                all.push(mode);
            }
        }
        Box::pin(self.graph.stream(input, self.config(config), &all).filter_map(move |item| {
            let item = match item {
                Ok(StreamItem::Event(event)) => {
                    print_debug(&event);
                    if wanted.contains(&event.mode()) {
                        let mut item = StreamItem::Event(event);
                        visibility.item(&mut item);
                        Some(Ok(item))
                    } else {
                        None
                    }
                }
                Ok(mut item) => {
                    visibility.item(&mut item);
                    Some(Ok(item))
                }
                Err(error) => Some(Err(error)),
            };
            futures::future::ready(item)
        }))
    }

    /// Starts or continues a run with its v3 projections, Python's
    /// `stream_events(version="v3")`; see [`Graph::stream_events_v3`]. The
    /// transformers are LangGraph's own, those of the middleware
    /// ([`Middleware::transformers`](super::middleware::Middleware::transformers)),
    /// those of [`AgentBuilder::transformer`], and then `transformers`.
    /// Snapshots of the agent's own graph show only what its output shows,
    /// as in Python; [`GraphRunStream::result`] is the whole final state, for
    /// [`AgentOutcome::from`].
    pub fn stream_events_v3(
        &self,
        input: Input<AgentUpdate>,
        config: &RunConfig,
        transformers: &[StreamTransformerFactory],
    ) -> Result<GraphRunStream<AgentState>> {
        let visibility = Arc::clone(&self.visibility);
        let input = visibility.input(input);
        let mut all: Vec<StreamTransformerFactory> = vec![Arc::new(move |scope: &[String]| {
            Box::new(OutputFilter { visibility: Arc::clone(&visibility), scope: scope.to_vec() })
                as Box<dyn StreamTransformer>
        })];
        all.extend(transformers.iter().cloned());
        self.graph.stream_events_v3(input, self.config(config), &all)
    }

    /// Starts or continues a run and reports LangChain-style events
    /// (`on_chat_model_stream`, `on_tool_start`, …), Python's
    /// `astream_events(version="v2")`, which stream transformers do not
    /// change.
    pub fn stream_events(
        &self,
        input: Input<AgentUpdate>,
        config: &RunConfig,
    ) -> BoxStream<'static, Result<StreamEvent>> {
        self.stream_events_with(input, config, EventFilter::default())
    }

    /// Like [`stream_events`](Self::stream_events), yielding only the events
    /// that pass `filter`. Callback handlers of the config still see all.
    pub fn stream_events_with(
        &self,
        input: Input<AgentUpdate>,
        config: &RunConfig,
        filter: EventFilter,
    ) -> BoxStream<'static, Result<StreamEvent>> {
        let input = self.visibility.input(input);
        self.graph.stream_events_with(input, self.config(config), filter)
    }

    /// Input that adds messages to the conversation.
    pub fn input(messages: Vec<Message>) -> Input<AgentUpdate> {
        Input::New(Self::new_run(messages))
    }

    /// Input that adds messages and sets the fields of a typed extra state.
    pub fn input_with_state<S: Serialize>(
        messages: Vec<Message>,
        state: &S,
    ) -> Result<Input<AgentUpdate>> {
        Ok(Input::New(Self::new_run(messages).set_state(state)?))
    }

    /// Update that starts a run, for using [`graph`](Self::graph) inside a node.
    pub fn new_run(messages: Vec<Message>) -> AgentUpdate {
        AgentUpdate { begin: true, ..AgentUpdate::messages(messages) }
    }

    /// The extra state declared by the agent and its middleware.
    pub fn state_schema(&self) -> &StateSchema {
        &self.state_schema
    }

    /// The name given with [`AgentBuilder::name`].
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// The graph behind the agent, for state, history, and nesting.
    pub fn graph(&self) -> &Graph<AgentState> {
        &self.graph
    }

    /// The run's config with the agent's defaults, Python's
    /// `with_config({"recursion_limit": 9_999, ...})`.
    fn config(&self, config: &RunConfig) -> RunConfig {
        let mut config = self
            .defaults
            .merge(config)
            .with_default_step_limit(AGENT_STEP_LIMIT)
            .with_max_concurrency(self.max_parallel_tools);
        if let Some(name) = &self.name
            && config.run_name().is_none()
        {
            config = config.with_run_name(name.clone());
        }
        config
    }

    /// Runs and prints each update and value of the agent's own graph as it
    /// comes, Python's `debug=True` (`print_mode=["updates", "values"]`).
    async fn run_printing(
        &self,
        input: Input<AgentUpdate>,
        config: RunConfig,
    ) -> Result<RunOutput<AgentState>> {
        let mut stream =
            self.graph.stream(input, config, &[StreamMode::Updates, StreamMode::Values]);
        let mut output = None;
        while let Some(item) = stream.next().await {
            match item? {
                StreamItem::Event(event) => print_debug(&event),
                StreamItem::Output(done) => output = Some(done),
            }
        }
        output.ok_or_else(|| Error::Config("the run ended without an output".into()))
    }
}

/// Prints one event as Python's `print_mode` does: `[mode] data`, the mode in
/// bold, for the agent's own graph only.
fn print_debug(event: &langgraph::Event) {
    if !event.namespace.is_empty()
        || !matches!(event.mode(), StreamMode::Updates | StreamMode::Values)
    {
        return;
    }
    println!("\x1b[1m[{}]\x1b[0m {}", event.mode().as_str(), event.payload());
}

/// The config of [`Agent::defaults`]: Python's `create_agent` metadata
/// (`ls_integration`, and `lc_agent_name` when named), with `metadata` over
/// it.
pub(super) fn default_config(
    name: Option<&str>,
    metadata: serde_json::Map<String, Value>,
) -> RunConfig {
    let mut config = RunConfig::default().with_metadata("ls_integration", "langchain_create_agent");
    if let Some(name) = name {
        config = config.with_metadata("lc_agent_name", name);
    }
    for (key, value) in metadata {
        config = config.with_metadata(key, value);
    }
    config
}

impl From<RunOutput<AgentState>> for AgentOutcome {
    /// Python's ephemeral `jump_to` is not part of the outcome, as it is not
    /// part of Python's output state. A run that went on from a checkpoint
    /// without running its last step again (its bookkeeping is not saved)
    /// ended as its conversation shows (see [`AgentState::finish`]).
    fn from(mut output: RunOutput<AgentState>) -> Self {
        output.state.data.remove(super::nodes::JUMP_KEY);
        let (finish, interrupts) = match output.status {
            Status::Interrupted(open) => (Finish::Interrupted, open),
            Status::Paused => (Finish::Interrupted, Vec::new()),
            Status::Done => (output.state.finished(), Vec::new()),
        };
        Self { state: output.state, finish, interrupts }
    }
}

/// An agent is a [`Runnable`](langchain_core::runnables::Runnable), like the
/// compiled graph Python's `create_agent` returns: `invoke` runs it with the
/// default config (call it as `Runnable::invoke(&agent, input)`, since
/// [`Agent::invoke`] takes messages and a config), and
/// [`RunnableExt::batch`](langchain_core::runnables::RunnableExt::batch)
/// runs many inputs. [`Agent::with_config`] binds a config.
impl langchain_core::runnables::Runnable for Agent {
    type Input = Input<AgentUpdate>;
    type Output = AgentOutcome;

    async fn invoke(&self, input: Self::Input) -> Result<Self::Output> {
        self.resume(input, &RunConfig::default()).await
    }
}

/// Streams the `values` of a run, Python's `stream` with its default
/// `stream_mode="values"`; the last item is the final output.
impl langchain_core::runnables::StreamRunnable for Agent {
    type Chunk = StreamItem<AgentState>;

    async fn stream(&self, input: Self::Input) -> Result<BoxStream<'static, Result<Self::Chunk>>> {
        Ok(Agent::stream(self, input, &RunConfig::default(), &[StreamMode::Values]))
    }
}

impl Agent {
    /// The agent with this config for every run, Python's `with_config`.
    /// The result is a [`Runnable`](langchain_core::runnables::Runnable) too.
    pub fn with_config(&self, config: RunConfig) -> ConfiguredAgent {
        ConfiguredAgent { agent: self.clone(), config }
    }
}

/// An agent with a config bound, made by [`Agent::with_config`].
#[derive(Clone)]
pub struct ConfiguredAgent {
    agent: Agent,
    config: RunConfig,
}

impl ConfiguredAgent {
    /// The agent.
    pub fn agent(&self) -> &Agent {
        &self.agent
    }

    /// The bound config.
    pub fn config(&self) -> &RunConfig {
        &self.config
    }

    /// With another config laid over the bound one, Python's
    /// `RunnableBinding.with_config`: see [`RunConfig::merge`].
    #[must_use]
    pub fn with_config(&self, config: RunConfig) -> Self {
        Self { agent: self.agent.clone(), config: self.config.merge(&config) }
    }
}

impl langchain_core::runnables::Runnable for ConfiguredAgent {
    type Input = Input<AgentUpdate>;
    type Output = AgentOutcome;

    fn invoke(&self, input: Self::Input) -> impl Future<Output = Result<Self::Output>> + Send {
        self.agent.resume(input, &self.config)
    }
}

impl langchain_core::runnables::StreamRunnable for ConfiguredAgent {
    type Chunk = StreamItem<AgentState>;

    async fn stream(&self, input: Self::Input) -> Result<BoxStream<'static, Result<Self::Chunk>>> {
        Ok(self.agent.stream(input, &self.config, &[StreamMode::Values]))
    }
}

//! Running an agent.

use std::collections::BTreeMap;
use std::sync::Arc;

use futures::stream::BoxStream;
use langchain_core::callbacks::{EventFilter, StreamEvent};
use langchain_core::{ChatModel, Error, Message, Result};
use langgraph::{
    Answers, Graph, Input, RunConfig, RunOutput, Status, StreamItem, StreamMode,
    StreamTransformerFactory,
};

use serde::Serialize;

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
        self.graph.run(input, &self.config(config)).await.map(AgentOutcome::from)
    }

    /// Answers approval requests, by interrupt identifier, and continues.
    pub async fn decide(
        &self,
        decisions: impl IntoIterator<Item = (String, Vec<Decision>)>,
        config: &RunConfig,
    ) -> Result<AgentOutcome> {
        let answers = decisions
            .into_iter()
            .map(|(id, decisions)| Ok((id, serde_json::to_value(decisions)?)))
            .collect::<serde_json::Result<BTreeMap<_, _>>>()
            .map_err(|e| Error::InvalidInput(e.to_string()))?;
        self.resume(Input::Resume(Answers::ById(answers)), config).await
    }

    /// Answers per-call approval requests
    /// ([`InterruptMode::PerCall`](super::InterruptMode::PerCall)), one
    /// decision per interrupt identifier, and continues. Open requests that are
    /// not answered stay open.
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
        self.graph.stream(input, self.config(config), modes)
    }

    /// Starts or continues a run and reports its events through the stream
    /// transformers, Python's `stream_events(version="v3")`: those of the
    /// middleware ([`Middleware::transformers`](super::middleware::Middleware::transformers)),
    /// then those of [`AgentBuilder::transformer`], then `transformers`; see
    /// [`Graph::stream_events_v3`]. The events of agents and graphs that run
    /// inside this one go through these transformers too, never their own,
    /// as in Python.
    ///
    /// The last item is the final state as the run left it, Python's
    /// `run.output`, which the transformers do not change, so that
    /// [`AgentOutcome::from`] gives what [`resume`](Self::resume) would; the
    /// `values` events before it are what the transformers made of the
    /// snapshots, Python's `run.values`.
    pub fn stream_events_v3(
        &self,
        input: Input<AgentUpdate>,
        config: &RunConfig,
        transformers: &[StreamTransformerFactory],
    ) -> BoxStream<'static, Result<StreamItem<AgentState>>> {
        self.graph.stream_events_v3(input, self.config(config), transformers)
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
        let mut config = config
            .clone()
            .with_default_step_limit(AGENT_STEP_LIMIT)
            .with_max_concurrency(self.max_parallel_tools);
        if let Some(name) = &self.name {
            if config.run_name().is_none() {
                config = config.with_run_name(name.clone());
            }
            config = config.with_metadata("lc_agent_name", name.clone());
        }
        config
    }
}

impl From<RunOutput<AgentState>> for AgentOutcome {
    /// A tool's request to end the run, Python's ephemeral `jump_to`, is not
    /// part of the outcome, as it is not part of Python's output state.
    fn from(mut output: RunOutput<AgentState>) -> Self {
        output.state.data.remove(super::nodes::JUMP_KEY);
        let (finish, interrupts) = match output.status {
            Status::Interrupted(open) => (Finish::Interrupted, open),
            Status::Paused => (Finish::Interrupted, Vec::new()),
            Status::Done => (output.state.finish.unwrap_or(Finish::Stopped), Vec::new()),
        };
        Self { state: output.state, finish, interrupts }
    }
}

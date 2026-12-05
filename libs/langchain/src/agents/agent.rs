//! Running an agent.

use std::collections::BTreeMap;
use std::sync::Arc;

use futures::stream::BoxStream;
use langchain_core::{ChatModel, Error, Message, Result};
use langgraph::{Answers, Graph, Input, RunConfig, RunOutput, Status, StreamItem, StreamMode};

use super::{AgentBuilder, AgentOutcome, AgentState, AgentUpdate, Decision, Finish};

/// A model that calls tools until it can answer. Cloning it is cheap.
///
/// Tools that require approval are denied unless the agent was told who can
/// approve them.
#[derive(Clone)]
pub struct Agent {
    pub(super) graph: Graph<AgentState>,
    pub(super) max_parallel_tools: usize,
}

impl Agent {
    /// Starts describing an agent.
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

    /// Starts or continues a run and reports events. Turn the final output into
    /// an [`AgentOutcome`] with `from`.
    pub fn stream(
        &self,
        input: Input<AgentUpdate>,
        config: &RunConfig,
        modes: &[StreamMode],
    ) -> BoxStream<'static, Result<StreamItem<AgentState>>> {
        self.graph.stream(input, self.config(config), modes)
    }

    /// Input that adds messages to the conversation.
    pub fn input(messages: Vec<Message>) -> Input<AgentUpdate> {
        Input::New(Self::new_run(messages))
    }

    /// Update that starts a run, for using [`graph`](Self::graph) inside a node.
    pub fn new_run(messages: Vec<Message>) -> AgentUpdate {
        AgentUpdate { begin: true, ..AgentUpdate::messages(messages) }
    }

    /// The graph behind the agent, for state, history, and nesting.
    pub fn graph(&self) -> &Graph<AgentState> {
        &self.graph
    }

    /// Turns are limited by the agent itself, so steps need no limit.
    fn config(&self, config: &RunConfig) -> RunConfig {
        config.clone().with_step_limit(usize::MAX).with_max_concurrency(self.max_parallel_tools)
    }
}

impl From<RunOutput<AgentState>> for AgentOutcome {
    fn from(output: RunOutput<AgentState>) -> Self {
        let (finish, interrupts) = match output.status {
            Status::Interrupted(open) => (Finish::Interrupted, open),
            Status::Paused => (Finish::Interrupted, Vec::new()),
            Status::Done => (output.state.finish.unwrap_or(Finish::Stopped), Vec::new()),
        };
        Self { state: output.state, finish, interrupts }
    }
}

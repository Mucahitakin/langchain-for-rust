//! Tools that can see and change the agent's state.

use std::future::Future;
use std::sync::Arc;

use async_trait::async_trait;
use futures::future::BoxFuture;
use langchain_core::messages::text_of;
use langchain_core::tools::{self, Tool, ToolCommand, ToolDefinition, ToolResponseFormat};
use langchain_core::{ContentBlock, Error, Result};
use langgraph::{Context, END, Store};
use schemars::JsonSchema;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use super::middleware::Jump;
use super::{AgentState, AgentUpdate};

/// What a tool knows about the run it is part of.
#[derive(Clone)]
pub struct ToolRuntime {
    /// State before the tools of this turn started.
    pub state: Arc<AgentState>,
    /// The graph, for interrupts, events, long-term memory, and nested graphs.
    pub context: Context,
    /// Identifier of the call, chosen by the provider or the model.
    pub call_id: String,
}

impl ToolRuntime {
    /// Reports progress of this call to whoever streams the run with
    /// [`StreamMode::Tools`](langgraph::StreamMode::Tools), as
    /// [`EventKind::ToolProgress`](langgraph::EventKind::ToolProgress).
    pub fn progress(&self, data: impl Serialize) -> Result<()> {
        self.context.tool_progress_for(&self.call_id, data)
    }

    /// Reads the typed extra state; see [`AgentState::extra`]. To change it,
    /// return an update made with [`AgentUpdate::set_state`] through
    /// [`ToolOutput::with_update`].
    pub fn extra<S>(&self) -> Result<S>
    where
        S: DeserializeOwned + Serialize + JsonSchema + Default,
    {
        self.state.extra()
    }

    /// The run's context, passed with
    /// [`RunConfig::with_context`](langgraph::RunConfig::with_context),
    /// if it is of type `C`; LangChain's `runtime.context`. See
    /// [`AgentBuilder::context_schema`](super::AgentBuilder::context_schema).
    pub fn run_context<C: 'static>(&self) -> Option<&C> {
        self.context.context::<C>()
    }

    /// Long-term memory, if the agent or the graph around it has a store;
    /// LangChain's `runtime.store`.
    pub fn store(&self) -> Option<&Arc<dyn Store>> {
        self.context.store()
    }

    /// The configuration the tool runs with, LangChain's `runtime.config`:
    /// the run's tags and metadata, and LangGraph's entries.
    pub fn config(&self) -> langgraph::NodeConfig {
        self.context.config()
    }

    /// Facts about this run, LangChain's `runtime.execution_info`: the
    /// thread, run, checkpoint, task, and attempt.
    pub fn execution_info(&self) -> langgraph::ExecutionInfo {
        self.context.execution_info()
    }

    /// Sends a custom event to whoever streams the run with
    /// [`StreamMode::Custom`](langgraph::StreamMode::Custom); LangChain's
    /// `runtime.stream_writer`.
    pub fn write(&self, value: impl Serialize) -> Result<()> {
        self.context.emit(value)
    }

    /// The runtime a plain [`Tool`] gets through
    /// [`Tool::call_with_runtime`]: the state as an object with `messages`
    /// and the entries of [`AgentState::data`], which hold the fields of the
    /// state schema, like the state dictionary of a LangChain agent.
    pub fn to_tool_runtime(&self) -> Result<tools::ToolRuntime> {
        let state = Arc::new(state_json(&self.state)?);
        Ok(self.context.tool_runtime(&self.call_id, state))
    }
}

/// The state of an agent as LangChain shows it to tools.
pub(crate) fn state_json(state: &AgentState) -> Result<Value> {
    let mut object: Map<String, Value> =
        state.data.iter().map(|(key, value)| (key.clone(), value.clone())).collect();
    let messages = serde_json::to_value(&state.messages)
        .map_err(|e| Error::InvalidInput(format!("the conversation is not JSON: {e}")))?;
    object.insert("messages".into(), messages);
    Ok(Value::Object(object))
}

/// Result of a tool.
///
/// Like a LangChain tool, which may return a list of content blocks, it holds
/// plain text in [`content`](Self::content) or, for a multimodal answer such
/// as an image, blocks in [`content_blocks`](Self::content_blocks) (made with
/// [`blocks`](Self::blocks), which also sets `content` to their text).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ToolOutput {
    /// Shown to the model, as text. For a multimodal answer, the text of
    /// [`content_blocks`](Self::content_blocks).
    pub content: String,
    /// The blocks of a multimodal answer, LangChain's list content; empty for
    /// plain text. When not empty, they are the answer.
    pub content_blocks: Vec<ContentBlock>,
    /// The answer is a list even when
    /// [`content_blocks`](Self::content_blocks) is empty (a tool returning
    /// `[]`); [`blocks`](Self::blocks) sets it.
    pub list_content: bool,
    /// Whether the call failed, LangChain's `status="error"`. Such an answer
    /// goes to the model; a tool that cannot do its work returns an error
    /// instead, which ends the run as in Python unless a middleware such as
    /// [`ToolError`](super::middleware::ToolError) or
    /// [`ToolRetry`](super::middleware::ToolRetry) handles it.
    pub is_error: bool,
    /// Data kept in the [`ToolMessage`](langchain_core::ToolMessage) but not
    /// shown to the model, LangChain's `artifact` (a tool with
    /// `response_format="content_and_artifact"` returns `(content, artifact)`).
    pub artifact: Option<Value>,
    /// Change to the agent's state.
    pub update: AgentUpdate,
    /// `goto` of a `Command` from a tool. As in Python, where a node's
    /// `Command(goto=END)` writes nothing and `create_agent`'s edge after
    /// the tools decides what follows, neither [`Jump::End`] nor
    /// [`Jump::Model`] changes where the agent goes: the model is next,
    /// unless every tool run answers directly (see
    /// [`AgentTool::return_direct`]).
    pub goto: Option<Jump>,
    /// Kept in the [`ToolMessage`](langchain_core::ToolMessage)'s
    /// `additional_kwargs`, such as the notification metadata
    /// (`lc_source`, `lc_data`) of results middleware made up.
    pub additional_kwargs: Map<String, Value>,
}

/// How an argument error of a tool starts: arguments that do not match the
/// tool's schema, LangChain's `ToolInvocationError`.
pub(crate) const SCHEMA_MISMATCH: &str = "arguments do not match the schema";

/// The text the model is shown for arguments that do not match a tool's
/// schema, Python's `TOOL_INVOCATION_ERROR_TEMPLATE` with the arguments in
/// Python's notation.
pub(crate) fn invocation_error(name: &str, args: &Value, error: &str) -> String {
    let detail = error
        .strip_prefix(SCHEMA_MISMATCH)
        .map_or(error, |rest| rest.trim_start_matches(':').trim_start());
    format!(
        "Error invoking tool '{name}' with kwargs {} with error:\n {detail}\n Please fix the \
         error and try again.",
        langchain_core::utils::python::repr_value(args)
    )
}

impl ToolOutput {
    /// Answers the model with the text of an [`Error::Tool`] as a failed
    /// result instead of failing, for tools that, like their Python
    /// counterparts, return error text to the model (such as the file tools
    /// of Deep Agents). Other errors stay errors.
    pub fn answer_tool_errors(result: Result<Self>) -> Result<Self> {
        match result {
            Err(Error::Tool(text)) => Ok(Self::error(text)),
            other => other,
        }
    }

    /// A failure the model can react to.
    pub fn error(content: impl Into<String>) -> Self {
        Self { content: content.into(), is_error: true, ..Self::default() }
    }

    /// A multimodal answer made of these blocks; [`content`](Self::content)
    /// becomes their text.
    pub fn blocks(blocks: Vec<ContentBlock>) -> Self {
        Self {
            content: text_of(&blocks),
            content_blocks: blocks,
            list_content: true,
            ..Self::default()
        }
    }

    /// Also keeps an artifact in the answer; see [`artifact`](Self::artifact).
    #[must_use]
    pub fn with_artifact(mut self, artifact: Value) -> Self {
        self.artifact = Some(artifact);
        self
    }

    /// Also changes the state.
    #[must_use]
    pub fn with_update(mut self, update: AgentUpdate) -> Self {
        self.update = update;
        self
    }

    /// Also picks the next step; see [`goto`](Self::goto).
    #[must_use]
    pub fn with_goto(mut self, jump: Jump) -> Self {
        self.goto = Some(jump);
        self
    }

    /// Turns what a plain tool returned into an output: `update["messages"]`
    /// are added after the answer, every other field of the update is set
    /// (see [`AgentUpdate::set`]), and `goto` may name `"end"` (or
    /// [`END`]) and `"model"`.
    pub fn from_command(command: ToolCommand) -> Result<Self> {
        let mut update = AgentUpdate::messages(command.extra_messages()?);
        for (key, value) in command.update {
            if key != "messages" {
                update = update.set(key, value)?;
            }
        }
        let mut goto = None;
        for node in &command.goto {
            let jump = match node.as_str() {
                "end" | END => Jump::End,
                "model" | "before_model" => Jump::Model,
                other => {
                    return Err(Error::InvalidInput(format!(
                        "a tool of an agent can go to `end` or `model`, not `{other}`"
                    )));
                }
            };
            // Ending wins over going on.
            if goto != Some(Jump::End) {
                goto = Some(jump);
            }
        }
        Ok(Self {
            content: command.content,
            content_blocks: command.content_blocks,
            list_content: command.list_content,
            is_error: command.is_error,
            artifact: command.artifact,
            update,
            goto,
            additional_kwargs: Map::new(),
        })
    }
}

impl From<String> for ToolOutput {
    fn from(content: String) -> Self {
        Self { content, ..Self::default() }
    }
}

/// A multimodal answer; see [`ToolOutput::blocks`].
impl From<Vec<ContentBlock>> for ToolOutput {
    fn from(blocks: Vec<ContentBlock>) -> Self {
        Self::blocks(blocks)
    }
}

/// Content and artifact, LangChain's `response_format="content_and_artifact"`.
impl From<(String, Value)> for ToolOutput {
    fn from((content, artifact): (String, Value)) -> Self {
        Self { content, artifact: Some(artifact), ..Self::default() }
    }
}

/// A tool with access to the run. Plain [`Tool`]s work in agents as well.
#[async_trait]
pub trait AgentTool: Send + Sync {
    /// Description sent to the model.
    fn definition(&self) -> &ToolDefinition;

    /// Whether this call must be approved first. The arguments are unchecked.
    fn requires_approval(&self, args: &Value) -> bool {
        let _ = args;
        false
    }

    /// Whether the agent's time limit for tools does not apply, because the tool
    /// has limits of its own.
    fn unbounded(&self) -> bool {
        false
    }

    /// Whether the run ends once this tool answered; see
    /// [`Tool::return_direct`].
    fn return_direct(&self) -> bool {
        false
    }

    /// Tags of the tool's runs; see [`Tool::tags`].
    fn tags(&self) -> &[String] {
        &[]
    }

    /// Metadata of the tool's runs; see [`Tool::metadata`].
    fn metadata(&self) -> Option<&Map<String, Value>> {
        None
    }

    /// Whether the tool answers with an artifact; see [`Tool::response_format`].
    fn response_format(&self) -> ToolResponseFormat {
        ToolResponseFormat::Content
    }

    /// Provider-specific settings of the tool, sent to the model with its
    /// definition; see [`Tool::extras`].
    fn extras(&self) -> Option<&Map<String, Value>> {
        None
    }

    /// Runs the tool. Implementations must validate `args`.
    async fn call(&self, args: Value, runtime: ToolRuntime) -> Result<ToolOutput>;
}

/// A plain tool as an [`AgentTool`].
pub struct PlainTool(Arc<dyn Tool>);

impl PlainTool {
    /// Wraps a tool.
    pub fn new(tool: Arc<dyn Tool>) -> Self {
        Self(tool)
    }
}

#[async_trait]
impl AgentTool for PlainTool {
    fn definition(&self) -> &ToolDefinition {
        self.0.definition()
    }

    fn requires_approval(&self, _: &Value) -> bool {
        self.0.requires_approval()
    }

    fn return_direct(&self) -> bool {
        self.0.return_direct()
    }

    fn tags(&self) -> &[String] {
        self.0.tags()
    }

    fn metadata(&self) -> Option<&Map<String, Value>> {
        self.0.metadata()
    }

    fn response_format(&self) -> ToolResponseFormat {
        self.0.response_format()
    }

    fn extras(&self) -> Option<&Map<String, Value>> {
        self.0.extras()
    }

    async fn call(&self, args: Value, runtime: ToolRuntime) -> Result<ToolOutput> {
        let runtime = runtime.to_tool_runtime()?;
        ToolOutput::from_command(self.0.call_with_runtime(args, runtime).await?)
    }
}

type Handler =
    Box<dyn Fn(Value, ToolRuntime) -> BoxFuture<'static, Result<ToolOutput>> + Send + Sync>;

/// An [`AgentTool`] made from an async closure with typed arguments.
pub struct FnAgentTool {
    definition: ToolDefinition,
    handler: Handler,
    requires_approval: bool,
    return_direct: bool,
    tags: Vec<String>,
    metadata: Option<Map<String, Value>>,
    extras: Option<Map<String, Value>>,
}

impl FnAgentTool {
    /// Creates a tool.
    pub fn new<A, F, Fut, O>(
        name: impl Into<String>,
        description: impl Into<String>,
        function: F,
    ) -> Result<Self>
    where
        A: DeserializeOwned + JsonSchema,
        F: Fn(A, ToolRuntime) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<O>> + Send + 'static,
        O: Into<ToolOutput>,
    {
        let handler: Handler = Box::new(move |args, runtime| {
            let call = langchain_core::utils::python::from_value::<A>(args)
                .map(|args| function(args, runtime));
            Box::pin(async move {
                let call = call.map_err(|e| {
                    Error::InvalidInput(format!("arguments do not match the schema: {e}"))
                })?;
                Ok(call.await?.into())
            })
        });
        let definition = ToolDefinition::of::<A>(name, description)?;
        Ok(Self {
            definition,
            handler,
            requires_approval: false,
            return_direct: false,
            tags: Vec::new(),
            metadata: None,
            extras: None,
        })
    }

    /// Requires approval before every call.
    #[must_use]
    pub fn with_approval(mut self) -> Self {
        self.requires_approval = true;
        self
    }

    /// Ends the run once this tool answered; see [`Tool::return_direct`].
    #[must_use]
    pub fn with_return_direct(mut self) -> Self {
        self.return_direct = true;
        self
    }

    /// Adds tags to the events of each call; see [`Tool::tags`].
    #[must_use]
    pub fn with_tags<S: Into<String>>(mut self, tags: impl IntoIterator<Item = S>) -> Self {
        self.tags.extend(tags.into_iter().map(Into::into));
        self
    }

    /// Adds metadata to the events of each call; see [`Tool::metadata`].
    #[must_use]
    pub fn with_metadata(mut self, metadata: Map<String, Value>) -> Self {
        self.metadata.get_or_insert_default().extend(metadata);
        self
    }

    /// Sets provider-specific settings of the tool; see [`Tool::extras`].
    #[must_use]
    pub fn with_extras(mut self, extras: Map<String, Value>) -> Self {
        self.extras.get_or_insert_default().extend(extras);
        self
    }
}

#[async_trait]
impl AgentTool for FnAgentTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    fn requires_approval(&self, _: &Value) -> bool {
        self.requires_approval
    }

    fn return_direct(&self) -> bool {
        self.return_direct
    }

    fn tags(&self) -> &[String] {
        &self.tags
    }

    fn metadata(&self) -> Option<&Map<String, Value>> {
        self.metadata.as_ref()
    }

    fn extras(&self) -> Option<&Map<String, Value>> {
        self.extras.as_ref()
    }

    async fn call(&self, args: Value, runtime: ToolRuntime) -> Result<ToolOutput> {
        (self.handler)(args, runtime).await
    }
}

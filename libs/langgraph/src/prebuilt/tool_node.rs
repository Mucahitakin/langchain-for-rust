//! Running the tool calls of a model, like `ToolNode` and `tools_condition`
//! of LangGraph.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use futures::future::BoxFuture;
use futures::stream::{self, StreamExt, TryStreamExt};
use langchain_core::messages::ToolMessage;
use langchain_core::tools::{ToolCommand, ToolLimits, ToolRegistry, ToolRuntime};
use langchain_core::{ContentBlock, Error, Message, Result, Tool, ToolCall};
use langgraph_checkpoint::Store;
use serde::Deserialize as _;
use serde_json::{Map, Value};

use super::MessagesState;
use crate::graph::{END, State};
use crate::runtime::{Command, Context, Goto, Route};

/// A state that holds a conversation, so that [`ToolNode`] and
/// [`tools_condition`] can work with it.
pub trait HasMessages: State {
    /// The conversation, oldest first.
    fn messages(&self) -> &[Message];

    /// An update that appends `messages` to the conversation.
    fn append_messages(messages: Vec<Message>) -> Self::Update;

    /// The update for the changes tools of one step returned in
    /// [`ToolCommand::update`], by field, with `messages` holding the answers
    /// to the calls and the messages the tools added, in order.
    ///
    /// By default an update with only `messages` appends them, and any other
    /// is deserialized from the fields into [`State::Update`]; override it
    /// for a state whose update type has another shape.
    fn from_tool_update(update: Map<String, Value>) -> Result<Self::Update> {
        if update.keys().all(|key| key == "messages") {
            let messages = match update.get("messages") {
                Some(messages) => Vec::<Message>::deserialize(messages)
                    .map_err(|e| Error::InvalidInput(format!("malformed messages: {e}")))?,
                None => Vec::new(),
            };
            return Ok(Self::append_messages(messages));
        }
        serde_json::from_value(Value::Object(update)).map_err(|e| {
            Error::InvalidInput(format!("a tool's update does not fit the state: {e}"))
        })
    }
}

/// What tools reach through a [`ToolRuntime`] given by a graph: the node's
/// [`Context`], and through it the store and the thread, like `runtime.store`
/// and `runtime.config` of LangChain's `ToolRuntime`.
pub trait ToolRuntimeExt {
    /// The context of the node that runs the tool, if a graph runs it.
    fn graph_context(&self) -> Option<&Context>;

    /// Long-term memory of the graph, if configured, like `InjectedStore`.
    fn store(&self) -> Option<&Arc<dyn Store>> {
        self.graph_context()?.store()
    }

    /// Identifier of the conversation, if it is saved.
    fn thread_id(&self) -> Option<&str> {
        self.graph_context()?.thread_id()
    }
}

impl ToolRuntimeExt for ToolRuntime {
    fn graph_context(&self) -> Option<&Context> {
        self.host::<Context>()
    }
}

/// The answer to one call by [`ToolNode`], with the changes its tool asked for.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolAnswer {
    /// Answers the call.
    pub message: ToolMessage,
    /// Further changes to the state, by field; see [`ToolCommand::update`].
    pub update: Map<String, Value>,
    /// Nodes to run next; see [`ToolCommand::goto`].
    pub goto: Vec<String>,
}

impl ToolAnswer {
    fn plain(message: ToolMessage) -> Self {
        Self { message, update: Map::new(), goto: Vec::new() }
    }
}

impl HasMessages for MessagesState {
    fn messages(&self) -> &[Message] {
        &self.messages
    }

    fn append_messages(messages: Vec<Message>) -> Vec<Message> {
        messages
    }
}

/// Makes the message for a failed tool call, for [`ToolErrors::With`].
pub type ErrorMessage = Arc<dyn Fn(&ToolCall, &Error) -> String + Send + Sync>;

/// What [`ToolNode`] does when a tool fails, like `handle_tool_errors` in
/// LangGraph. Interrupts and hand-overs always pass through.
#[derive(Clone, Default)]
pub enum ToolErrors {
    /// LangGraph's default (`_default_handle_tool_errors`): arguments that do
    /// not match the tool's schema (`ToolInvocationError`) are answered with
    /// `Error invoking tool '<name>' with kwargs <args> with error:` and the
    /// error, as LangGraph's `TOOL_INVOCATION_ERROR_TEMPLATE`; every other
    /// error fails the node.
    #[default]
    InvocationErrors,
    /// `handle_tool_errors=True`: tells the model what went wrong in an error
    /// [`ToolMessage`], so that it can try again, with LangGraph's
    /// `TOOL_CALL_ERROR_TEMPLATE` and the `repr` of the error:
    /// `Error: ToolException('...')\n Please fix your mistakes.` The class is
    /// the Python exception the error stands for: `ToolException` for
    /// [`Error::Tool`], `ValueError` for [`Error::InvalidInput`],
    /// [`Error::Config`] and [`Error::Template`], `OutputParserException` for
    /// [`Error::Parse`], LangChain's model error classes for model failures
    /// (see [`Error::model_error_kind`]), else `Exception`.
    Message,
    /// Answers every failure with this text, as an error message.
    Text(String),
    /// Makes the error message with a function of the call and the error.
    With(ErrorMessage),
    /// Fails the node with the error.
    Raise,
}

impl fmt::Debug for ToolErrors {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvocationErrors => f.write_str("InvocationErrors"),
            Self::Message => f.write_str("Message"),
            Self::Text(text) => f.debug_tuple("Text").field(text).finish(),
            Self::With(_) => f.write_str("With(..)"),
            Self::Raise => f.write_str("Raise"),
        }
    }
}

/// A graph node that runs the tool calls of the last model reply and answers
/// each with a [`ToolMessage`], in the order of the calls.
///
/// Calls run at the same time, at most
/// [`with_max_concurrency`](Self::with_max_concurrency) of them (by default
/// as many as the run allows nodes, see
/// [`RunConfig::with_max_concurrency`](crate::RunConfig::with_max_concurrency)),
/// each within its [`ToolLimits`]. A call of an unknown tool gets an error
/// message; a failing tool is handled by [`ToolErrors`], by default as in
/// LangGraph: arguments that do not fit the tool get an error message, other
/// errors fail the node. Calls whose arguments could not be parsed
/// ([`ContentBlock::InvalidToolCall`]) are not run or answered, as in
/// LangGraph. Each call is reported for
/// [`StreamMode::Tools`](crate::StreamMode::Tools) and as `on_tool_start` and
/// `on_tool_end` or `on_tool_error` for run events, see
/// [`Context::call_tool`].
///
/// Added with [`input_node`](Self::input_node) and
/// [`StateGraph::add_node_with_input`](crate::StateGraph::add_node_with_input),
/// a task started with [`Goto::send`](crate::Goto::send) and a
/// [`ToolCallWithContext`] runs only that call, for one task per call, as in
/// LangGraph, where the argument of a send is the node's whole input.
///
/// Each tool gets a [`ToolRuntime`] with the state, the run's context, a
/// stream writer, and the node's [`Context`] (see [`ToolRuntimeExt`]). A
/// tool that returns a [`ToolCommand`] with changes, like a `Command` from a
/// tool in LangGraph, has them applied with its answer
/// (see [`HasMessages::from_tool_update`]), and the nodes in its `goto` run
/// next as well. Two tools of one step may not set the same field, other
/// than `messages`.
///
/// The classic agent loop, a model that calls tools until it answers:
///
/// ```
/// # use std::sync::Arc;
/// # use langchain_core::testing::FakeChatModel;
/// # use langchain_core::tools::FnTool;
/// # use langchain_core::{AiMessage, ChatModel, ChatRequest, ContentBlock, Message, Tool, ToolCall};
/// use langgraph::prebuilt::{MessagesState, ToolNode, tools_condition};
/// use langgraph::{Context, END, RunConfig, START, StateGraph};
/// # use serde_json::{Map, Value};
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> langchain_core::Result<()> {
/// let add: Arc<dyn Tool> = Arc::new(FnTool::new("add", "Adds a and b", |x: Map<String, Value>| async move {
///     let sum: i64 = ["a", "b"].iter().filter_map(|key| x.get(*key)?.as_i64()).sum();
///     Ok(sum.to_string())
/// })?);
/// let call = ToolCall::new("1", "add", serde_json::json!({"a": 2, "b": 3}));
/// let model = Arc::new(FakeChatModel::new([
///     Ok(AiMessage { content: vec![ContentBlock::ToolCall(call)], ..AiMessage::default() }),
///     Ok(AiMessage::new("5")),
/// ]));
/// let tools = ToolNode::new([Arc::clone(&add)])?;
/// let definitions = vec![add.definition().clone()];
///
/// let graph = StateGraph::<MessagesState>::new()
///     .add_node("agent", move |state: Arc<MessagesState>, ctx: Context| {
///         let (model, definitions) = (Arc::clone(&model), definitions.clone());
///         async move {
///             let request = ChatRequest::new(state.messages.clone()).with_tools(definitions);
///             Ok(vec![Message::Ai(ctx.generate(&*model, &request).await?)])
///         }
///     })
///     .add_node("tools", tools.node())
///     .add_edge(START, "agent")
///     .add_conditional_edges("agent", tools_condition, ["tools", END])
///     .add_edge("tools", "agent")
///     .compile()?;
///
/// let output = graph.invoke(vec![Message::human("2 + 3?")], &RunConfig::default()).await?;
/// assert_eq!(output.state.messages.len(), 4);
/// assert_eq!(output.state.messages[2].text(), "5");
/// assert_eq!(output.state.messages[3].text(), "5");
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct ToolNode {
    tools: Arc<BTreeMap<String, Arc<dyn Tool>>>,
    limits: ToolLimits,
    errors: ToolErrors,
    max_concurrency: Option<usize>,
}

impl fmt::Debug for ToolNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolNode")
            .field("tools", &self.tools.keys().collect::<Vec<_>>())
            .field("limits", &self.limits)
            .field("errors", &self.errors)
            .field("max_concurrency", &self.max_concurrency)
            .finish()
    }
}

impl ToolNode {
    /// Runs these tools with default [`ToolLimits`]. Fails on an invalid or
    /// repeated name.
    pub fn new(tools: impl IntoIterator<Item = Arc<dyn Tool>>) -> Result<Self> {
        let mut registry = ToolRegistry::new(ToolLimits::default());
        for tool in tools {
            registry.register(tool)?;
        }
        Ok(Self::from_registry(&registry))
    }

    /// Runs the tools of a registry, with its limits.
    pub fn from_registry(registry: &ToolRegistry) -> Self {
        let tools = registry
            .tools()
            .map(|tool| (tool.definition().name.clone(), Arc::clone(tool)))
            .collect();
        Self {
            tools: Arc::new(tools),
            limits: registry.limits(),
            errors: ToolErrors::default(),
            max_concurrency: None,
        }
    }

    /// Sets the bounds of each call.
    #[must_use]
    pub fn with_limits(mut self, limits: ToolLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Sets what happens when a tool fails.
    #[must_use]
    pub fn with_tool_errors(mut self, errors: ToolErrors) -> Self {
        self.errors = errors;
        self
    }

    /// Sets how many calls may run at once (at least 1).
    #[must_use]
    pub fn with_max_concurrency(mut self, calls: usize) -> Self {
        self.max_concurrency = Some(calls.max(1));
        self
    }

    /// Names of the tools, in order.
    pub fn tool_names(&self) -> impl Iterator<Item = &str> {
        self.tools.keys().map(String::as_str)
    }

    /// Answers the tool calls of the last message, which must be a model
    /// reply, or the call given as argument of the task. A reply without
    /// calls gets no answers. Changes the tools asked for are left out; see
    /// [`answer_calls`](Self::answer_calls).
    pub async fn run<S: HasMessages>(&self, state: &S, ctx: &Context) -> Result<Vec<ToolMessage>> {
        let answers = self.answer_calls(state, ctx).await?;
        Ok(answers.into_iter().map(|answer| answer.message).collect())
    }

    /// Like [`run`](Self::run), keeping the changes each tool asked for.
    pub async fn answer_calls<S: HasMessages>(
        &self,
        state: &S,
        ctx: &Context,
    ) -> Result<Vec<ToolAnswer>> {
        let json =
            Arc::new(serde_json::to_value(state).map_err(|e| Error::InvalidInput(e.to_string()))?);
        self.answer_messages(state.messages(), json, ctx).await
    }

    async fn answer_messages(
        &self,
        messages: &[Message],
        json: Arc<Value>,
        ctx: &Context,
    ) -> Result<Vec<ToolAnswer>> {
        let Some(Message::Ai(reply)) = messages.last() else {
            return Err(Error::InvalidInput(
                "the tool node needs a model reply as the last message".into(),
            ));
        };
        self.run_blocks(reply.content.clone(), json, ctx).await
    }

    /// Answers these calls, in their order. The tools see a `null` state.
    pub async fn run_calls(&self, calls: Vec<ToolCall>, ctx: &Context) -> Result<Vec<ToolMessage>> {
        let blocks = calls.into_iter().map(ContentBlock::ToolCall).collect();
        let answers = self.run_blocks(blocks, Arc::new(Value::Null), ctx).await?;
        Ok(answers.into_iter().map(|answer| answer.message).collect())
    }

    /// Combines answers into the command of the node: one update with every
    /// answer and change, and the nodes the tools asked for.
    pub fn command<S: HasMessages>(answers: Vec<ToolAnswer>) -> Result<Command<S::Update>> {
        let mut messages = Vec::new();
        let mut fields = Map::new();
        let mut goto = Vec::new();
        for answer in answers {
            let name = answer.message.name.clone();
            messages.push(to_json(&Message::Tool(answer.message))?);
            for (key, value) in answer.update {
                if key == "messages" {
                    match value {
                        Value::Array(more) => messages.extend(more),
                        Value::Null => {}
                        other => messages.push(other),
                    }
                } else if fields.insert(key.clone(), value).is_some() {
                    return Err(Error::InvalidInput(format!(
                        "two tools of one step set the state field `{key}` (the second was `{name}`)"
                    )));
                }
            }
            for node in answer.goto {
                if !goto.contains(&node) {
                    goto.push(node);
                }
            }
        }
        fields.insert("messages".into(), Value::Array(messages));
        let update = S::from_tool_update(fields)?;
        Ok(Command::update(update).then(Route(goto.into_iter().map(Goto::Node).collect())))
    }

    async fn run_blocks(
        &self,
        blocks: Vec<ContentBlock>,
        state: Arc<Value>,
        ctx: &Context,
    ) -> Result<Vec<ToolAnswer>> {
        let limit = self.max_concurrency.unwrap_or(ctx.scope.max_concurrency).max(1);
        // As in LangGraph, only calls whose arguments could be parsed run;
        // invalid ones are left alone.
        let answers = blocks.into_iter().filter_map(|block| match block {
            ContentBlock::ToolCall(call) => Some(self.answer(call, Arc::clone(&state), ctx)),
            _ => None,
        });
        stream::iter(answers).buffered(limit).try_collect().await
    }

    async fn answer(&self, call: ToolCall, state: Arc<Value>, ctx: &Context) -> Result<ToolAnswer> {
        let Some(tool) = self.tools.get(&call.name) else {
            let known: Vec<&str> = self.tool_names().collect();
            let text = format!(
                "Error: {} is not a valid tool, try one of [{}].",
                call.name,
                known.join(", ")
            );
            return Ok(ToolAnswer::plain(failure(call.id, call.name, text)));
        };
        let runtime = ctx.tool_runtime(&call.id, state);
        match ctx.call_tool_with_runtime(&**tool, &call, &self.limits, runtime).await {
            Ok(ToolCommand {
                content,
                content_blocks,
                list_content,
                is_error,
                artifact,
                update,
                goto,
            }) => Ok(ToolAnswer {
                message: ToolMessage {
                    tool_call_id: call.id,
                    name: call.name,
                    content,
                    content_blocks,
                    list_content,
                    is_error,
                    artifact,
                    ..ToolMessage::default()
                },
                update,
                goto,
            }),
            Err(error @ (Error::Interrupted | Error::Handoff)) => Err(error),
            // Python: the model cannot fix an answer to an interrupt that
            // failed its check, so no setting turns it into a message.
            Err(error) if crate::is_invalid_resume(&error) => Err(error),
            Err(error) => {
                let text = match &self.errors {
                    ToolErrors::Raise => return Err(error),
                    ToolErrors::InvocationErrors => match &error {
                        Error::InvalidInput(text) if text.starts_with(SCHEMA_MISMATCH) => {
                            invocation_error(&call.name, &call.args, text)
                        }
                        _ => return Err(error),
                    },
                    ToolErrors::Message => {
                        format!("Error: {}\n Please fix your mistakes.", python_repr(&error))
                    }
                    ToolErrors::Text(text) => text.clone(),
                    ToolErrors::With(make) => make(&call, &error),
                };
                Ok(ToolAnswer::plain(failure(call.id, call.name, self.limits.truncate(text))))
            }
        }
    }

    /// The node for
    /// [`StateGraph::add_node_with_input`](crate::StateGraph::add_node_with_input)
    /// with input [`Value`], Python's `ToolNode` with its `_parse_input`: a
    /// [`ToolCallWithContext`] (from a send) runs its call with its state, a
    /// list of tool calls runs them, a list of messages or the state answers
    /// the calls of the last message, which must be a model reply. Like
    /// [`node`](Self::node) otherwise.
    #[allow(clippy::type_complexity)]
    pub fn input_node<S: HasMessages>(
        self,
    ) -> impl Fn(Value, Context) -> BoxFuture<'static, Result<Command<S::Update>>> + Send + Sync + 'static
    {
        let node = Arc::new(self);
        move |input: Value, ctx: Context| {
            let node = Arc::clone(&node);
            Box::pin(async move {
                let answers = node.answer_input::<S>(input, &ctx).await?;
                Self::command::<S>(answers)
            })
        }
    }

    async fn answer_input<S: HasMessages>(
        &self,
        input: Value,
        ctx: &Context,
    ) -> Result<Vec<ToolAnswer>> {
        if input.get("__type").and_then(Value::as_str) == Some(TOOL_CALL_WITH_CONTEXT) {
            let input = ToolCallWithContext::deserialize(input)
                .map_err(|e| Error::InvalidInput(e.to_string()))?;
            let blocks = vec![ContentBlock::ToolCall(input.tool_call)];
            return self.run_blocks(blocks, Arc::new(input.state), ctx).await;
        }
        if let Value::Array(items) = &input {
            let json = Arc::new(input.clone());
            if items.last().and_then(|item| item.get("type")).and_then(Value::as_str)
                == Some("tool_call")
            {
                let blocks = Vec::<ContentBlock>::deserialize(&input)
                    .map_err(|e| Error::InvalidInput(e.to_string()))?;
                return self.run_blocks(blocks, json, ctx).await;
            }
            let messages = Vec::<Message>::deserialize(&input)
                .map_err(|e| Error::InvalidInput(e.to_string()))?;
            return self.answer_messages(&messages, json, ctx).await;
        }
        let state = S::deserialize(&input).map_err(|e| Error::InvalidInput(e.to_string()))?;
        self.answer_messages(state.messages(), Arc::new(input), ctx).await
    }

    /// The node for [`StateGraph::add_node`](crate::StateGraph::add_node),
    /// which appends the answers to the conversation, applies the changes the
    /// tools asked for, and runs the nodes they asked for; see
    /// [`command`](Self::command).
    #[allow(clippy::type_complexity)]
    pub fn node<S: HasMessages>(
        self,
    ) -> impl Fn(Arc<S>, Context) -> BoxFuture<'static, Result<Command<S::Update>>> + Send + Sync + 'static
    {
        let node = Arc::new(self);
        move |state: Arc<S>, ctx: Context| {
            let node = Arc::clone(&node);
            Box::pin(async move {
                let answers = node.answer_calls(&*state, &ctx).await?;
                Self::command::<S>(answers)
            })
        }
    }
}

const TOOL_CALL_WITH_CONTEXT: &str = "tool_call_with_context";

/// A tool call sent to a [`ToolNode`] with the state its tool sees, Python's
/// `ToolCallWithContext`; see [`ToolNode::input_node`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ToolCallWithContext {
    #[serde(rename = "__type")]
    kind: String,
    /// The call.
    pub tool_call: ToolCall,
    /// The state, as JSON.
    pub state: Value,
}

impl ToolCallWithContext {
    /// The call with the state.
    pub fn new(tool_call: ToolCall, state: &impl serde::Serialize) -> Result<Self> {
        let state = serde_json::to_value(state).map_err(|e| Error::InvalidInput(e.to_string()))?;
        Ok(Self { kind: TOOL_CALL_WITH_CONTEXT.to_owned(), tool_call, state })
    }
}

fn to_json(message: &Message) -> Result<Value> {
    serde_json::to_value(message).map_err(|e| Error::InvalidInput(e.to_string()))
}

/// Python's `repr(e)` of the exception an error stands for, such as
/// `ValueError('bad input')`.
fn python_repr(error: &Error) -> String {
    let (class, message) = match error {
        Error::Tool(text) => ("ToolException", text.clone()),
        Error::InvalidInput(text) | Error::Config(text) | Error::Template(text) => {
            ("ValueError", text.clone())
        }
        Error::Parse(text) => ("OutputParserException", text.clone()),
        Error::StructuredOutputValidation { message, .. } => {
            ("StructuredOutputValidationError", message.clone())
        }
        other => match other.model_error_kind() {
            Some(kind) => (kind.python_name(), other.to_string()),
            None => ("Exception", other.to_string()),
        },
    };
    format!("{class}({})", langchain_core::utils::python::repr_str(&message))
}

/// How an argument error of a tool starts: arguments that do not match the
/// tool's schema, LangChain's `ToolInvocationError`.
const SCHEMA_MISMATCH: &str = "arguments do not match the schema";

/// LangGraph's `TOOL_INVOCATION_ERROR_TEMPLATE`, with the arguments in
/// Python's notation.
fn invocation_error(name: &str, args: &Value, error: &str) -> String {
    let detail = error
        .strip_prefix(SCHEMA_MISMATCH)
        .map_or(error, |rest| rest.trim_start_matches(':').trim_start());
    format!(
        "Error invoking tool '{name}' with kwargs {} with error:\n {detail}\n Please fix the \
         error and try again.",
        langchain_core::utils::python::repr_value(args)
    )
}

fn failure(id: String, name: String, content: String) -> ToolMessage {
    ToolMessage { is_error: true, ..ToolMessage::new(id, name, content) }
}

/// Whether the last message is a model reply with tool calls.
pub fn has_tool_calls<S: HasMessages>(state: &S) -> bool {
    matches!(state.messages().last(), Some(Message::Ai(reply)) if reply.content.iter().any(|block| {
        matches!(block, ContentBlock::ToolCall(_))
    }))
}

/// Routes to the node named `tools` if the last message is a model reply
/// with tool calls, and otherwise to [`END`], like `tools_condition` in
/// LangGraph:
///
/// ```ignore
/// graph.add_conditional_edges("agent", tools_condition, ["tools", END])
/// ```
pub fn tools_condition<S: HasMessages>(state: &S) -> &'static str {
    if has_tool_calls(state) { "tools" } else { END }
}

/// Like [`tools_condition`], for a tool node with another name, or another
/// node to go to when there are no calls.
pub fn route_tool_calls<S: HasMessages>(
    tools: impl Into<String>,
    otherwise: impl Into<String>,
) -> impl Fn(&S) -> String + Send + Sync + 'static {
    let (tools, otherwise) = (tools.into(), otherwise.into());
    move |state| if has_tool_calls(state) { tools.clone() } else { otherwise.clone() }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    #[test]
    fn errors_are_shown_as_python_reprs() {
        let cases = [
            (Error::Tool("broken".into()), "ToolException('broken')"),
            (Error::InvalidInput("it's bad".into()), "ValueError(\"it's bad\")"),
            (Error::Parse("no".into()), "OutputParserException('no')"),
            (Error::Timeout(Duration::from_secs(1)), "ModelTimeoutError('timed out after 1s')"),
            (Error::LimitExceeded("x".into()), "Exception('limit exceeded: x')"),
        ];
        for (error, repr) in cases {
            assert_eq!(python_repr(&error), repr);
        }
    }
}

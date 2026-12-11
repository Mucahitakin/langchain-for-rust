//! The interface.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::language_models::ToolChoice;
use langchain_core::{AiMessage, ChatModel, ChatRequest, ContentBlock, Message, Result, ToolCall};
use langgraph::{Context, StreamTransformerFactory};
use serde::Serialize;
use serde_json::Value;

use crate::agents::nodes::Parts;
use crate::agents::structured::{ResponseFormat, Structured, StructuredSetup};
use crate::agents::{AgentState, AgentTool, AgentUpdate, StateSchema, ToolOutput};

/// Where a hook sends the agent instead of the usual next step, Python's
/// `jump_to`. A hook's jump only counts if the middleware declares it in
/// [`Middleware::can_jump_to`] for that hook, Python's
/// `@hook_config(can_jump_to=[...])`; undeclared jumps are ignored, as in
/// Python, whose graph only has edges for declared jumps. The one exception,
/// as in Python, is the last `after_model` hook of an agent with tools (or a
/// tool strategy for structured output), whose jumps always count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Jump {
    /// Finish the run, Python's `jump_to="end"`: on to the `after_agent`
    /// hooks, skipping the rest of the hooks of this kind; from an
    /// `after_agent` hook, as in Python, back to the first `after_agent`
    /// hook that runs (Python's `exit_node`).
    End,
    /// Start the next turn, Python's `jump_to="model"`: on to the first
    /// `before_model` hook (or the model, if none has one), from any hook,
    /// also after a run ended at a limit, as in Python; the limits are
    /// checked again before the call, so a run that keeps jumping back is
    /// ended by the step limit (see
    /// [`AGENT_STEP_LIMIT`](crate::agents::AGENT_STEP_LIMIT)).
    Model,
    /// Run the tools, Python's `jump_to="tools"`: as Python's `ToolNode` given
    /// the whole state, every tool call of the last model reply runs, each
    /// as its own task, whether it has a result already or not. With no call
    /// the tools step runs with nothing to do; without a model reply the run
    /// fails, as Python's `ToolNode` does.
    Tools,
}

impl Jump {
    /// Python's name of the jump: `"end"`, `"model"`, or `"tools"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::End => "end",
            Self::Model => "model",
            Self::Tools => "tools",
        }
    }
}

/// One of the four hooks of a middleware, for [`Middleware::can_jump_to`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HookKind {
    /// [`Middleware::before_agent`].
    BeforeAgent,
    /// [`Middleware::before_model`].
    BeforeModel,
    /// [`Middleware::after_model`].
    AfterModel,
    /// [`Middleware::after_agent`].
    AfterAgent,
}

impl HookKind {
    /// Python's name of the hook, the suffix of its node: `"before_agent"`,
    /// `"before_model"`, `"after_model"`, or `"after_agent"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BeforeAgent => "before_agent",
            Self::BeforeModel => "before_model",
            Self::AfterModel => "after_model",
            Self::AfterAgent => "after_agent",
        }
    }
}

/// Which hooks a middleware has, each a node of the agent's graph; see
/// [`Middleware::hooks`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hooks {
    /// [`Middleware::before_agent`].
    pub before_agent: bool,
    /// [`Middleware::before_model`].
    pub before_model: bool,
    /// [`Middleware::after_model`].
    pub after_model: bool,
    /// [`Middleware::after_agent`].
    pub after_agent: bool,
    /// [`Middleware::wrap_tool_call`]: not a node, but, as in Python's
    /// `create_agent`, an agent whose middleware wraps tool calls has a
    /// `tools` node even without tools of its own (the middleware may run
    /// tools it adds at run time).
    pub wrap_tool_call: bool,
}

impl Hooks {
    /// All of them.
    pub const ALL: Self = Self {
        before_agent: true,
        before_model: true,
        after_model: true,
        after_agent: true,
        wrap_tool_call: true,
    };
    /// None, for middleware that only wraps model calls or adds tools.
    pub const NONE: Self = Self {
        before_agent: false,
        before_model: false,
        after_model: false,
        after_agent: false,
        wrap_tool_call: false,
    };

    /// With [`Middleware::before_agent`].
    #[must_use]
    pub const fn with_before_agent(mut self) -> Self {
        self.before_agent = true;
        self
    }

    /// With [`Middleware::before_model`].
    #[must_use]
    pub const fn with_before_model(mut self) -> Self {
        self.before_model = true;
        self
    }

    /// With [`Middleware::after_model`].
    #[must_use]
    pub const fn with_after_model(mut self) -> Self {
        self.after_model = true;
        self
    }

    /// With [`Middleware::after_agent`].
    #[must_use]
    pub const fn with_after_agent(mut self) -> Self {
        self.after_agent = true;
        self
    }

    /// With [`Middleware::wrap_tool_call`].
    #[must_use]
    pub const fn with_wrap_tool_call(mut self) -> Self {
        self.wrap_tool_call = true;
        self
    }
}

/// The name of a type without its path and parameters, Python's
/// `self.__class__.__name__`.
pub(crate) fn type_name_of(full: &str) -> String {
    let plain = full.split('<').next().unwrap_or(full);
    plain.rsplit("::").next().unwrap_or(plain).to_owned()
}

/// What a hook wants to happen.
#[derive(Debug, Clone, Default)]
pub struct Hook {
    /// Change to the state.
    pub update: AgentUpdate,
    /// Next step, Python's `jump_to`; it only counts if the middleware
    /// declares it for this hook in [`Middleware::can_jump_to`].
    pub jump: Option<Jump>,
    /// After a model call: identifiers of tool calls not to run, with the reason
    /// told to the model. They get their results right away, in this hook's
    /// step.
    pub deny: BTreeMap<String, String>,
}

impl Hook {
    /// Replaces one field of the typed state; see [`AgentUpdate::set`].
    pub fn set(mut self, key: impl Into<String>, value: impl Serialize) -> Result<Self> {
        self.update = self.update.set(key, value)?;
        Ok(self)
    }

    /// Replaces every field of a typed state; see [`AgentUpdate::set_state`].
    pub fn set_state<S: Serialize>(mut self, state: &S) -> Result<Self> {
        self.update = self.update.set_state(state)?;
        Ok(self)
    }
}

impl From<AgentUpdate> for Hook {
    fn from(update: AgentUpdate) -> Self {
        Self { update, ..Self::default() }
    }
}

/// Gives a middleware as [`Any`](std::any::Any), so code that holds it as
/// `dyn Middleware` can tell its type, as Python's `isinstance`. Every
/// middleware has it. Call it on the middleware, not on the `Arc` holding
/// it: `(*middleware).as_any()`.
pub trait AsAny: std::any::Any {
    /// The middleware as `Any`, for `downcast_ref`.
    fn as_any(&self) -> &dyn std::any::Any;
}

impl<T: std::any::Any> AsAny for T {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Changes how an agent works. Every method has a default that does nothing.
///
/// `before_*` hooks run in the order the middleware was added, `after_*` hooks in
/// reverse, and the first middleware wraps around the others. Hooks can run again
/// after a failure or an interrupt.
#[async_trait]
pub trait Middleware: AsAny + Send + Sync {
    /// The name of this middleware, Python's `AgentMiddleware.name`: its hooks
    /// run in graph nodes named `"{name}.before_agent"`,
    /// `"{name}.before_model"`, `"{name}.after_model"`, and
    /// `"{name}.after_agent"`, which streamed events, interrupts before and
    /// after nodes, and step counts see. The middleware of this crate are
    /// named as their counterparts in Python. Defaults to the name of the
    /// type, like Python's class name. Two middleware of one agent may not
    /// share a name.
    fn name(&self) -> String {
        type_name_of(std::any::type_name::<Self>())
    }

    /// The hooks this middleware has, which Python finds out from the methods
    /// a middleware class overrides: each gets a node of the agent's graph, a
    /// step of every run that passes it, and the others are never called.
    /// Defaults to [`Hooks::ALL`], so that every hook runs; middleware that
    /// declares only those it implements gets the graph, step counts, and
    /// stream events Python gives it.
    fn hooks(&self) -> Hooks {
        Hooks::ALL
    }

    /// Tools this middleware adds.
    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        Ok(Vec::new())
    }

    /// Changes to the events of every v3 stream of the agent, Python's
    /// `AgentMiddleware.transformers`; see
    /// [`StreamTransformer`](langgraph::StreamTransformer). They apply to
    /// [`Agent::stream_events_v3`](crate::agents::Agent::stream_events_v3),
    /// after those of middleware added before and before those given to
    /// [`AgentBuilder::transformer`](crate::agents::AgentBuilder::transformer).
    fn transformers(&self) -> Vec<StreamTransformerFactory> {
        Vec::new()
    }

    /// Fields this middleware keeps in the state, LangChain's
    /// `createMiddleware({ stateSchema })`. They are checked against the
    /// agent's own and those of other middleware when the agent is built.
    /// Read and write them with [`AgentState::extra`] and [`Hook::set_state`].
    fn state_schema(&self) -> Result<Option<StateSchema>> {
        Ok(None)
    }

    /// Where a hook may send the agent, Python's
    /// `@hook_config(can_jump_to=[...])` on that hook: a [`Hook::jump`] not
    /// listed here is ignored (see [`Jump`]), and one listed for a hook adds
    /// the edge to the agent's graph. Defaults to none, as in Python.
    /// Declaring [`Jump::Tools`] in an agent without tools fails when the
    /// agent is built, as Python's graph fails to compile.
    fn can_jump_to(&self, hook: HookKind) -> Vec<Jump> {
        let _ = hook;
        Vec::new()
    }

    /// Runs once per user input.
    async fn before_agent(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        let _ = (state, context);
        Ok(Hook::default())
    }

    /// Runs before each model call.
    async fn before_model(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        let _ = (state, context);
        Ok(Hook::default())
    }

    /// Runs after each model call, before any tool.
    async fn after_model(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        let _ = (state, context);
        Ok(Hook::default())
    }

    /// Runs at the end.
    async fn after_agent(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        let _ = (state, context);
        Ok(Hook::default())
    }

    /// Runs around a model call. Changes to the request are not saved.
    ///
    /// To also change the state, implement
    /// [`wrap_model_call_extended`](Self::wrap_model_call_extended) instead.
    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        next.run(request).await
    }

    /// Runs around a model call like [`wrap_model_call`](Self::wrap_model_call)
    /// and may also change the state, Python's `wrap_model_call` returning an
    /// `ExtendedModelResponse` with a `Command(update=...)`. The model node
    /// applies the updates together with the reply, those of inner middleware
    /// first; when a middleware calls `next` more than once, only the updates
    /// of the last call count, as in Python. Defaults to
    /// [`wrap_model_call`](Self::wrap_model_call) without an update; implement
    /// one of the two.
    async fn wrap_model_call_extended(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<ExtendedModelResponse> {
        self.wrap_model_call(request, next).await.map(ExtendedModelResponse::from)
    }

    /// Runs around each tool call, after approval. Must not run a call that
    /// differs from the approved one.
    ///
    /// As in Python, an error a tool fails with comes back from `next` as an
    /// error and ends the run unless a middleware handles it (see
    /// [`ToolError`](super::ToolError) and [`ToolRetry`](super::ToolRetry));
    /// only arguments that do not fit the tool's schema and calls of unknown
    /// tools are answered with an error message instead.
    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        next.run(request).await
    }
}

/// A structured answer, Python's `ModelResponse.structured_response`,
/// with the name of the schema it follows.
#[derive(Debug, Clone, PartialEq)]
pub struct StructuredResponse {
    /// Name of the schema, which tells the formats of a union apart.
    pub name: String,
    /// The answer.
    pub value: Value,
}

/// What a model call gives, Python's `ModelResponse`: the reply, the results
/// that follow it when it gives a structured answer through a tool, and the
/// structured answer itself.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelResponse {
    /// The reply first, then results such as `Returning structured
    /// response: ...`, Python's `result`.
    pub result: Vec<Message>,
    /// The structured answer, Python's `structured_response`.
    pub structured_response: Option<StructuredResponse>,
    /// Made from a bare reply, by a middleware that returned the reply it
    /// got from `next`: what came with it is kept.
    bare: bool,
}

impl ModelResponse {
    /// A response of these messages, the reply first.
    pub fn new(result: Vec<Message>, structured_response: Option<StructuredResponse>) -> Self {
        Self { result, structured_response, bare: false }
    }

    /// The reply, the first AI message of [`result`](Self::result).
    pub fn reply(&self) -> Option<&AiMessage> {
        self.result.iter().find_map(|message| match message {
            Message::Ai(reply) => Some(reply),
            _ => None,
        })
    }

    /// The reply, taken out.
    pub fn into_reply(self) -> Option<AiMessage> {
        self.result.into_iter().find_map(|message| match message {
            Message::Ai(reply) => Some(reply),
            _ => None,
        })
    }

    /// A bare reply a middleware returned, joined with what the call below
    /// it produced with that reply: the results and the structured answer,
    /// if the reply makes the same tool calls.
    fn joined(self, below: Option<ModelResponse>) -> ModelResponse {
        let (true, Some(below), Some(reply)) = (self.bare, below, self.reply()) else {
            return ModelResponse { bare: false, ..self };
        };
        let ids = |reply: &AiMessage| -> Vec<String> {
            reply.tool_calls().map(|call| call.id.clone()).collect()
        };
        if below.reply().map(ids) != Some(ids(reply)) {
            return ModelResponse { bare: false, ..self };
        }
        let mut result = vec![Message::Ai(reply.clone())];
        result
            .extend(below.result.into_iter().filter(|message| !matches!(message, Message::Ai(_))));
        ModelResponse::new(result, below.structured_response)
    }
}

impl From<AiMessage> for ModelResponse {
    fn from(reply: AiMessage) -> Self {
        Self { result: vec![Message::Ai(reply)], structured_response: None, bare: true }
    }
}

/// A model response together with a change to the state, Python's
/// `ExtendedModelResponse(model_response, command=Command(update=...))`;
/// see [`Middleware::wrap_model_call_extended`]. As in Python, the change
/// cannot pick the next step: use `jump_to` from a hook for that.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExtendedModelResponse {
    /// The response.
    pub model_response: ModelResponse,
    /// Applied to the state together with the reply.
    pub update: Option<AgentUpdate>,
}

impl ExtendedModelResponse {
    /// A response, or a bare reply, with a change to the state.
    pub fn new(model_response: impl Into<ModelResponse>, update: AgentUpdate) -> Self {
        Self { model_response: model_response.into(), update: Some(update) }
    }
}

impl From<AiMessage> for ExtendedModelResponse {
    fn from(reply: AiMessage) -> Self {
        Self { model_response: reply.into(), update: None }
    }
}

impl From<ModelResponse> for ExtendedModelResponse {
    fn from(model_response: ModelResponse) -> Self {
        Self { model_response, update: None }
    }
}

/// A model call about to happen, Python's `ModelRequest`.
#[derive(Clone)]
pub struct ModelRequest {
    /// Model to call.
    pub model: Arc<dyn ChatModel>,
    /// The system message sent before the conversation, Python's
    /// `system_message`: a [`Message::System`], or `None` for none. Its
    /// content blocks, with their `extras` such as Anthropic's
    /// `cache_control`, reach the provider as they are. Change it with
    /// [`with_system_message`](Self::with_system_message),
    /// [`with_system_prompt`](Self::with_system_prompt), or
    /// [`append_system_prompt`](Self::append_system_prompt).
    pub system_message: Option<Message>,
    /// Everything else.
    pub chat: ChatRequest,
    /// How the answer is structured, Python's `response_format`: the
    /// agent's, unless a middleware changes it with
    /// [`with_response_format`](Self::with_response_format).
    pub response_format: Option<ResponseFormat>,
    /// State before the call.
    pub state: Arc<AgentState>,
    /// The graph.
    pub context: Context,
}

impl ModelRequest {
    /// With another way to structure the answer (`None`: none), Python's
    /// `override(response_format=...)`. A tool strategy may only use
    /// schemas the agent was made with.
    #[must_use]
    pub fn with_response_format(mut self, format: Option<ResponseFormat>) -> Self {
        self.response_format = format;
        self
    }

    /// The text of the system message, Python's `system_prompt` property:
    /// the text of its text blocks.
    pub fn system_prompt(&self) -> Option<String> {
        self.system_message.as_ref().map(Message::text)
    }

    /// With this system message (`None`: none), Python's
    /// `override(system_message=...)`. A message other than a system message
    /// is turned into one with its text.
    #[must_use]
    pub fn with_system_message(mut self, message: Option<Message>) -> Self {
        self.system_message = message.map(into_system_message);
        self
    }

    /// With a system message of this text (`None`: none), Python's
    /// `override(system_prompt=...)`.
    #[must_use]
    pub fn with_system_prompt(self, prompt: Option<String>) -> Self {
        self.with_system_message(prompt.map(Message::system))
    }

    /// Adds text to the end of the system message as a new text block,
    /// after a blank line if there was content, the way Python's middleware
    /// do it (`append_to_system_message`); see
    /// [`append_to_system_message`].
    pub fn append_system_prompt(&mut self, text: &str) {
        self.system_message = Some(append_to_system_message(self.system_message.as_ref(), text));
    }
}

/// The content blocks of a system message, Python's `content_blocks`: its
/// blocks, or one text block with its text if it has plain text content.
pub fn system_content_blocks(message: &Message) -> Vec<ContentBlock> {
    match message {
        Message::System { content, content_blocks, .. } => {
            if !content_blocks.is_empty() {
                content_blocks.clone()
            } else if content.is_empty() {
                Vec::new()
            } else {
                vec![ContentBlock::text(content.clone())]
            }
        }
        other => {
            let text = other.text();
            if text.is_empty() { Vec::new() } else { vec![ContentBlock::text(text)] }
        }
    }
}

/// A system message with `text` added as a last text block, after a blank
/// line when the message has content: Deep Agents'
/// `append_to_system_message` and what Python's `TodoListMiddleware` and
/// Anthropic tool middleware do with their prompts.
pub fn append_to_system_message(message: Option<&Message>, text: &str) -> Message {
    let mut blocks = message.map(system_content_blocks).unwrap_or_default();
    let text = if blocks.is_empty() { text.to_owned() } else { format!("\n\n{text}") };
    blocks.push(ContentBlock::text(text));
    let mut appended = Message::system_blocks(blocks);
    if let (Some(Message::System { name, id, .. }), Message::System { name: new, id: new_id, .. }) =
        (message, &mut appended)
    {
        new.clone_from(name);
        new_id.clone_from(id);
    }
    appended
}

fn into_system_message(message: Message) -> Message {
    match message {
        system @ Message::System { .. } => system,
        other => Message::system(other.text()),
    }
}

/// Updates of inner middleware, collected for the model node.
type Updates = std::sync::Mutex<Vec<AgentUpdate>>;

fn take(updates: &Updates) -> Vec<AgentUpdate> {
    std::mem::take(&mut *updates.lock().unwrap_or_else(std::sync::PoisonError::into_inner))
}

/// Where the response of the call below a middleware goes.
type Below = std::sync::Mutex<Option<ModelResponse>>;

/// The error message and reply of the last structured answer that failed
/// validation, Python's `StructuredOutputValidationError.ai_message`.
pub(crate) type Invalid = std::sync::Mutex<Option<(String, AiMessage)>>;

/// The rest of a model call.
#[derive(Clone, Copy)]
pub struct NextModel<'a> {
    pub(crate) chain: &'a [Arc<dyn Middleware>],
    /// The agent's structured output, applied after all middleware.
    pub(crate) structured: &'a StructuredSetup,
    /// The agent's name, set on the model's reply, Python's
    /// `output.name = name` in `_execute_model_sync`.
    pub(crate) name: Option<&'a str>,
    /// Where the state updates of the rest of the chain go, for the
    /// middleware that called it.
    pub(crate) updates: Option<&'a Updates>,
    /// Where the response of the rest of the chain goes, for the middleware
    /// that called it.
    pub(crate) below: Option<&'a Below>,
    /// The reply of a structured answer that failed validation.
    pub(crate) invalid: &'a Invalid,
}

impl NextModel<'_> {
    /// Calls the next middleware or the model, Python's `handler(request)`.
    /// Copy `self` to call it again.
    pub async fn call(self, request: ModelRequest) -> Result<ModelResponse> {
        // As in Python, every call starts over: only the last one's updates
        // are applied.
        if let Some(updates) = self.updates {
            take(updates);
        }
        let (response, updates) = self.run_with_updates(request).await?;
        if let Some(sink) = self.updates {
            *sink.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = updates;
        }
        if let Some(below) = self.below {
            *below.lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
                Some(response.clone());
        }
        Ok(response)
    }

    /// Calls the next middleware or the model and gives the reply. What
    /// comes with it, such as a structured answer, is kept when the reply is
    /// returned from [`Middleware::wrap_model_call`] with the same tool calls.
    pub async fn run(self, request: ModelRequest) -> Result<AiMessage> {
        self.call(request).await?.into_reply().ok_or_else(|| {
            langchain_core::Error::InvalidInput("the model response has no reply".into())
        })
    }

    /// The reply behind `error` if it is Python's
    /// `StructuredOutputValidationError`, which carries it as `ai_message`.
    pub(crate) fn invalid_structured_reply(
        &self,
        error: &langchain_core::Error,
    ) -> Option<AiMessage> {
        if let langchain_core::Error::StructuredOutputValidation { ai_message, .. } = error {
            return Some(AiMessage::clone(ai_message));
        }
        let invalid = self.invalid.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let message = error.to_string();
        invalid.as_ref().filter(|(m, _)| *m == message).map(|(_, reply)| reply.clone())
    }

    /// Calls the rest of the chain, returning the response and the state
    /// updates of its middleware, inner ones first.
    pub(crate) async fn run_with_updates(
        self,
        mut request: ModelRequest,
    ) -> Result<(ModelResponse, Vec<AgentUpdate>)> {
        if let Some((first, chain)) = self.chain.split_first() {
            let inner = Updates::default();
            let below = Below::default();
            let next = NextModel { chain, updates: Some(&inner), below: Some(&below), ..self };
            let response = first.wrap_model_call_extended(request, next).await?;
            let mut updates = take(&inner);
            updates.extend(response.update);
            let below = below.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
            return Ok((response.model_response.joined(below), updates));
        }
        // Python's `_get_bound_model`.
        let has_tools = !request.chat.tools.is_empty();
        let effective = self.structured.effective(
            request.response_format.as_ref(),
            &*request.model,
            has_tools,
        )?;
        match &effective {
            Structured::Tool(_) => {
                let chat = &mut request.chat;
                for definition in effective.tools() {
                    if !chat.tools.iter().any(|tool| tool.name == definition.name) {
                        chat.tools.push(definition);
                    }
                }
                // Python's `tool_choice = "any" if structured_output_tools else ...`.
                if self.structured.has_tools() {
                    chat.tool_choice = Some(ToolChoice::Any);
                }
            }
            Structured::Provider(strategy) => {
                request.chat.output_schema = Some(strategy.schema.clone());
                // Python's `to_model_kwargs`: `strict` only when true.
                request.chat.output_schema_strict = strategy.strict.filter(|strict| *strict);
                // Python binds the tools without `tool_choice` here.
                request.chat.tool_choice = None;
                // Python's `_is_openai_compatible_model`: `strict=True` for the
                // integrations built on `BaseChatOpenAI` (this port has no
                // Responses API, which Python leaves out).
                if request.model.structured_output_style(&request.chat).openai_response_format {
                    request.chat.strict = Some(true);
                }
            }
            Structured::None => {}
        }
        // Python: `if request.system_message: messages = [system_message, *messages]`.
        if let Some(system) = request.system_message.take() {
            request.chat.messages.insert(0, system);
        }
        let mut reply = request.context.generate(&*request.model, &request.chat).await?;
        if let Some(name) = self.name.filter(|name| !name.is_empty()) {
            reply.name = Some(name.to_owned());
        }
        // Python's `_handle_model_output`.
        // Python keeps no count. The refused answers of this run are its
        // replies since the last user message that called a
        // structured-output tool, as a valid call ends the run.
        let messages = &request.state.messages;
        let since = messages
            .iter()
            .rposition(|m| matches!(m, Message::Human { .. }))
            .map_or(0, |at| at + 1);
        let refused = messages[since..]
            .iter()
            .filter(|m| {
                matches!(m, Message::Ai(reply) if reply.tool_calls().any(|call| self.structured.offers(&call.name)))
            })
            .count();
        let retries = u64::try_from(refused).unwrap_or(u64::MAX);
        let mut invalid = false;
        let handled = match self.structured.handle(&effective, &reply, retries, &mut invalid) {
            Ok(handled) => handled,
            Err(error) => {
                if invalid {
                    *self.invalid.lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
                        Some((error.to_string(), reply));
                }
                return Err(error);
            }
        };
        let updates = Vec::new();
        let mut result = vec![Message::Ai(reply)];
        result.extend(handled.messages.into_iter().map(Message::Tool));
        let structured_response =
            handled.response.map(|(name, value)| StructuredResponse { name, value });
        Ok((ModelResponse::new(result, structured_response), updates))
    }
}

/// A tool call about to happen, Python's `ToolCallRequest`.
#[derive(Clone)]
pub struct ToolRequest {
    /// The call, Python's `tool_call`.
    pub call: ToolCall,
    /// The tool that runs it, Python's `tool`: the agent's tool of the
    /// call's name, or `None` when the agent has none of that name, in which
    /// case the model is told the tool does not exist. Change it with
    /// [`with_tool`](Self::with_tool) together with the call's name, as
    /// Python's `request.override(tool_call=..., tool=...)`.
    pub tool: Option<Arc<dyn AgentTool>>,
    /// State before the tools of this turn started.
    pub state: Arc<AgentState>,
    /// The graph.
    pub context: Context,
}

impl ToolRequest {
    /// With another call, Python's `request.override(tool_call=...)`. The
    /// tool stays: to run another tool, also use [`with_tool`](Self::with_tool).
    #[must_use]
    pub fn with_call(mut self, call: ToolCall) -> Self {
        self.call = call;
        self
    }

    /// With another tool, Python's `request.override(tool=...)`.
    #[must_use]
    pub fn with_tool(mut self, tool: Option<Arc<dyn AgentTool>>) -> Self {
        self.tool = tool;
        self
    }

    /// With another state, Python's `request.override(state=...)`.
    #[must_use]
    pub fn with_state(mut self, state: Arc<AgentState>) -> Self {
        self.state = state;
        self
    }
}

/// Where the name of the tool that ran last goes.
pub(crate) type Executed = std::sync::Mutex<Option<String>>;

/// The rest of a tool call.
#[derive(Clone, Copy)]
pub struct NextTool<'a> {
    pub(crate) chain: &'a [Arc<dyn Middleware>],
    pub(crate) parts: &'a Parts,
    /// Gets the name of the call that ran, which names its result.
    pub(crate) executed: Option<&'a Executed>,
}

impl NextTool<'_> {
    /// Calls the next middleware or the tool. Copy `self` to call it again.
    pub async fn run(self, request: ToolRequest) -> Result<ToolOutput> {
        match self.chain.split_first() {
            Some((first, chain)) => {
                let next = NextTool { chain, ..self };
                first.wrap_tool_call(request, next).await
            }
            None => {
                if let Some(executed) = self.executed {
                    *executed.lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
                        Some(request.call.name.clone());
                }
                self.parts.execute(request).await
            }
        }
    }

    /// The agent's tool of this name, from Python's `request.runtime.tools`.
    pub fn tool(&self, name: &str) -> Option<Arc<dyn AgentTool>> {
        self.parts.tools.get(name).cloned()
    }

    /// The names of the agent's tools, in order, Python's
    /// `request.runtime.tools`.
    pub fn tool_names(&self) -> Vec<&str> {
        self.parts.tool_order.iter().map(String::as_str).collect()
    }
}

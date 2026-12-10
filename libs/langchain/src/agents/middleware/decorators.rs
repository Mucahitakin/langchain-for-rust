//! Middleware made from a function, Python's decorators `@before_model`,
//! `@after_model`, `@before_agent`, `@after_agent`, `@wrap_model_call`,
//! `@wrap_tool_call`, and `@dynamic_prompt`.

use std::fmt;
use std::future::Future;
use std::sync::Arc;

use async_trait::async_trait;
use futures::FutureExt;
use futures::future::BoxFuture;
use langchain_core::tools::Tool;
use langchain_core::{AiMessage, Error, Message, Result};
use langgraph::Context;
use schemars::JsonSchema;

use super::{
    ExtendedModelResponse, Hook, HookKind, Hooks, Jump, Middleware, ModelRequest, NextModel,
    NextTool, ToolRequest,
};
use crate::agents::{AgentState, AgentTool, PlainTool, StateSchema, ToolOutput};

type HookFn = Arc<dyn Fn(AgentState, Context) -> BoxFuture<'static, Result<Hook>> + Send + Sync>;

type WrapModelFn = Arc<
    dyn for<'a> Fn(ModelRequest, NextModel<'a>) -> BoxFuture<'a, Result<ExtendedModelResponse>>
        + Send
        + Sync,
>;

type WrapToolFn = Arc<
    dyn for<'a> Fn(ToolRequest, NextTool<'a>) -> BoxFuture<'a, Result<ToolOutput>> + Send + Sync,
>;

/// What the function does.
#[derive(Clone)]
enum Body {
    Hook(HookKind, HookFn),
    WrapModel(WrapModelFn),
    WrapTool(WrapToolFn),
}

/// A middleware made from one function, what Python's middleware decorators
/// return; see [`before_model`], [`after_model`], [`before_agent`],
/// [`after_agent`], [`wrap_model_call`], [`wrap_tool_call`], and
/// [`dynamic_prompt`]. The decorators' keyword arguments are its methods:
/// [`with_name`](Self::with_name), [`with_state`](Self::with_state),
/// [`with_tool`](Self::with_tool), and [`with_can_jump_to`](Self::with_can_jump_to).
#[derive(Clone)]
pub struct FnMiddleware {
    name: String,
    body: Body,
    tools: Vec<Arc<dyn AgentTool>>,
    /// The declared state, or why it cannot be one.
    state_schema: Option<std::result::Result<StateSchema, String>>,
    can_jump_to: Vec<Jump>,
}

impl fmt::Debug for FnMiddleware {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let body = match &self.body {
            Body::Hook(kind, _) => kind.as_str(),
            Body::WrapModel(_) => "wrap_model_call",
            Body::WrapTool(_) => "wrap_tool_call",
        };
        f.debug_struct("FnMiddleware")
            .field("name", &self.name)
            .field("hook", &body)
            .field("tools", &self.tools.len())
            .field("can_jump_to", &self.can_jump_to)
            .finish_non_exhaustive()
    }
}

impl FnMiddleware {
    fn new(name: &str, body: Body) -> Self {
        Self {
            name: name.to_owned(),
            body,
            tools: Vec::new(),
            state_schema: None,
            can_jump_to: Vec::new(),
        }
    }

    /// Names the middleware, Python's `name=`. Without it the middleware is
    /// named as Python names it when the function has no name, such as
    /// `"BeforeModelMiddleware"`; two middleware of one agent may not share a
    /// name.
    #[must_use]
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Declares fields the function keeps in the state, Python's
    /// `state_schema=`; see [`Middleware::state_schema`].
    #[must_use]
    pub fn with_state<S: JsonSchema>(mut self) -> Self {
        self.state_schema = Some(StateSchema::of::<S>().map_err(|e| e.to_string()));
        self
    }

    /// Declares fields the function keeps in the state, from a schema made
    /// by hand, for example with private fields.
    #[must_use]
    pub fn with_state_schema(mut self, schema: StateSchema) -> Self {
        self.state_schema = Some(Ok(schema));
        self
    }

    /// Adds a tool, Python's `tools=`.
    #[must_use]
    pub fn with_tool(self, tool: impl Tool + 'static) -> Self {
        self.with_agent_tool(Arc::new(PlainTool::new(Arc::new(tool))))
    }

    /// Adds a tool with access to the run, Python's `tools=`.
    #[must_use]
    pub fn with_agent_tool(mut self, tool: Arc<dyn AgentTool>) -> Self {
        self.tools.push(tool);
        self
    }

    /// Where the hook may send the agent, Python's `can_jump_to=`; see
    /// [`Middleware::can_jump_to`]. Applies to the four hooks only.
    #[must_use]
    pub fn with_can_jump_to(mut self, jumps: impl IntoIterator<Item = Jump>) -> Self {
        self.can_jump_to = jumps.into_iter().collect();
        self
    }

    fn hook_fn<F, Fut>(kind: HookKind, name: &str, hook: F) -> Self
    where
        F: Fn(AgentState, Context) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Hook>> + Send + 'static,
    {
        let hook: HookFn = Arc::new(move |state, context| hook(state, context).boxed());
        Self::new(name, Body::Hook(kind, hook))
    }

    async fn run_hook(
        &self,
        kind: HookKind,
        state: &AgentState,
        context: &Context,
    ) -> Result<Hook> {
        match &self.body {
            Body::Hook(own, hook) if *own == kind => hook(state.clone(), context.clone()).await,
            _ => Ok(Hook::default()),
        }
    }
}

/// A middleware whose `before_model` hook is this function, Python's
/// `@before_model`: it gets the state and the graph and returns the
/// [`Hook`], [`Hook::default`] for nothing. Named `"BeforeModelMiddleware"`
/// unless [`FnMiddleware::with_name`] names it.
///
/// ```
/// use langchain::agents::middleware::{Hook, Jump, before_model};
///
/// let stop = before_model(|state, _context| async move {
///     let mut hook = Hook::default();
///     if state.messages.len() > 50 {
///         hook.jump = Some(Jump::End);
///     }
///     Ok(hook)
/// })
/// .with_can_jump_to([Jump::End])
/// .with_name("StopLongRuns");
/// ```
pub fn before_model<F, Fut>(hook: F) -> FnMiddleware
where
    F: Fn(AgentState, Context) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<Hook>> + Send + 'static,
{
    FnMiddleware::hook_fn(HookKind::BeforeModel, "BeforeModelMiddleware", hook)
}

/// A middleware whose `after_model` hook is this function, Python's
/// `@after_model`; see [`before_model`]. Named `"AfterModelMiddleware"`.
pub fn after_model<F, Fut>(hook: F) -> FnMiddleware
where
    F: Fn(AgentState, Context) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<Hook>> + Send + 'static,
{
    FnMiddleware::hook_fn(HookKind::AfterModel, "AfterModelMiddleware", hook)
}

/// A middleware whose `before_agent` hook is this function, Python's
/// `@before_agent`; see [`before_model`]. Named `"BeforeAgentMiddleware"`.
pub fn before_agent<F, Fut>(hook: F) -> FnMiddleware
where
    F: Fn(AgentState, Context) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<Hook>> + Send + 'static,
{
    FnMiddleware::hook_fn(HookKind::BeforeAgent, "BeforeAgentMiddleware", hook)
}

/// A middleware whose `after_agent` hook is this function, Python's
/// `@after_agent`; see [`before_model`]. Named `"AfterAgentMiddleware"`.
pub fn after_agent<F, Fut>(hook: F) -> FnMiddleware
where
    F: Fn(AgentState, Context) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<Hook>> + Send + 'static,
{
    FnMiddleware::hook_fn(HookKind::AfterAgent, "AfterAgentMiddleware", hook)
}

/// A middleware that runs this function around every model call, Python's
/// `@wrap_model_call`: it gets the request and the rest of the call, which
/// it may call any number of times, and returns the reply, an [`AiMessage`],
/// a [`ModelResponse`](super::ModelResponse) (what `next.call` gives, with a
/// structured answer), or an [`ExtendedModelResponse`] that also changes the
/// state. Named
/// `"WrapModelCallMiddleware"`.
///
/// ```
/// use langchain::agents::middleware::wrap_model_call;
///
/// let retry = wrap_model_call(|request, next| {
///     Box::pin(async move {
///         match next.run(request.clone()).await {
///             Ok(reply) => Ok(reply),
///             Err(_) => next.run(request).await,
///         }
///     })
/// });
/// ```
pub fn wrap_model_call<F, R>(wrap: F) -> FnMiddleware
where
    F: for<'a> Fn(ModelRequest, NextModel<'a>) -> BoxFuture<'a, Result<R>> + Send + Sync + 'static,
    R: Into<ExtendedModelResponse> + 'static,
{
    let wrap: WrapModelFn = Arc::new(move |request, next| {
        wrap(request, next).map(|result| result.map(Into::into)).boxed()
    });
    FnMiddleware::new("WrapModelCallMiddleware", Body::WrapModel(wrap))
}

/// A middleware that runs this function around every tool call, Python's
/// `@wrap_tool_call`: it gets the request and the rest of the call, which it
/// may call any number of times or not at all, and returns the result. Named
/// `"WrapToolCallMiddleware"`.
///
/// ```
/// use langchain::agents::ToolOutput;
/// use langchain::agents::middleware::wrap_tool_call;
///
/// let forgiving = wrap_tool_call(|request, next| {
///     Box::pin(async move {
///         match next.run(request).await {
///             Ok(output) => Ok(output),
///             Err(error) => Ok(ToolOutput::error(error.to_string())),
///         }
///     })
/// });
/// ```
pub fn wrap_tool_call<F>(wrap: F) -> FnMiddleware
where
    F: for<'a> Fn(ToolRequest, NextTool<'a>) -> BoxFuture<'a, Result<ToolOutput>>
        + Send
        + Sync
        + 'static,
{
    FnMiddleware::new("WrapToolCallMiddleware", Body::WrapTool(Arc::new(wrap)))
}

/// What a [`dynamic_prompt`] function returns: the text of a system message
/// (a `String` or `&str`) or the message itself.
pub trait IntoSystemMessage {
    /// The system message.
    fn into_system_message(self) -> Message;
}

impl IntoSystemMessage for String {
    fn into_system_message(self) -> Message {
        Message::system(self)
    }
}

impl IntoSystemMessage for &str {
    fn into_system_message(self) -> Message {
        Message::system(self)
    }
}

impl IntoSystemMessage for Message {
    fn into_system_message(self) -> Message {
        self
    }
}

/// A middleware that makes the system message for every model call from the
/// request, Python's `@dynamic_prompt`: the function's text, or system
/// message, replaces the request's system message
/// (`request.override(system_message=...)`). Named
/// `"DynamicPromptMiddleware"`. See also
/// [`DynamicSystemPrompt`](super::DynamicSystemPrompt).
///
/// ```
/// use langchain::agents::middleware::dynamic_prompt;
///
/// let prompt = dynamic_prompt(|request| async move {
///     Ok(format!("You are helpful. {} messages so far.", request.state.messages.len()))
/// });
/// ```
pub fn dynamic_prompt<F, Fut, P>(prompt: F) -> FnMiddleware
where
    F: Fn(ModelRequest) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<P>> + Send + 'static,
    P: IntoSystemMessage + 'static,
{
    let prompt = Arc::new(prompt);
    let wrap: WrapModelFn = Arc::new(move |request: ModelRequest, next: NextModel<'_>| {
        let prompt = Arc::clone(&prompt);
        async move {
            let message = prompt(request.clone()).await?.into_system_message();
            let request = request.with_system_message(Some(message));
            next.call(request).await.map(ExtendedModelResponse::from)
        }
        .boxed()
    });
    FnMiddleware::new("DynamicPromptMiddleware", Body::WrapModel(wrap))
}

#[async_trait]
impl Middleware for FnMiddleware {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn hooks(&self) -> Hooks {
        match &self.body {
            Body::Hook(HookKind::BeforeAgent, _) => Hooks::NONE.with_before_agent(),
            Body::Hook(HookKind::BeforeModel, _) => Hooks::NONE.with_before_model(),
            Body::Hook(HookKind::AfterModel, _) => Hooks::NONE.with_after_model(),
            Body::Hook(HookKind::AfterAgent, _) => Hooks::NONE.with_after_agent(),
            Body::WrapModel(_) => Hooks::NONE,
            Body::WrapTool(_) => Hooks::NONE.with_wrap_tool_call(),
        }
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        Ok(self.tools.clone())
    }

    fn state_schema(&self) -> Result<Option<StateSchema>> {
        match &self.state_schema {
            None => Ok(None),
            Some(Ok(schema)) => Ok(Some(schema.clone())),
            Some(Err(message)) => Err(Error::Config(message.clone())),
        }
    }

    fn can_jump_to(&self, hook: HookKind) -> Vec<Jump> {
        match &self.body {
            Body::Hook(kind, _) if *kind == hook => self.can_jump_to.clone(),
            _ => Vec::new(),
        }
    }

    async fn before_agent(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        self.run_hook(HookKind::BeforeAgent, state, context).await
    }

    async fn before_model(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        self.run_hook(HookKind::BeforeModel, state, context).await
    }

    async fn after_model(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        self.run_hook(HookKind::AfterModel, state, context).await
    }

    async fn after_agent(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        self.run_hook(HookKind::AfterAgent, state, context).await
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        let response = self.wrap_model_call_extended(request, next).await?;
        response.model_response.into_reply().ok_or_else(|| {
            langchain_core::Error::InvalidInput("the model response has no reply".into())
        })
    }

    async fn wrap_model_call_extended(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<ExtendedModelResponse> {
        match &self.body {
            Body::WrapModel(wrap) => wrap(request, next).await,
            _ => next.call(request).await.map(ExtendedModelResponse::from),
        }
    }

    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        match &self.body {
            Body::WrapTool(wrap) => wrap(request, next).await,
            _ => next.run(request).await,
        }
    }
}

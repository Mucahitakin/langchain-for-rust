//! The interface.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::language_models::ToolChoice;
use langchain_core::tools::ToolDefinition;
use langchain_core::{AiMessage, ChatModel, ChatRequest, Message, Result, ToolCall};
use langgraph::{Context, StreamTransformerFactory};
use serde::Serialize;

use crate::agents::nodes::Parts;
use crate::agents::{AgentState, AgentTool, AgentUpdate, StateSchema, ToolOutput};

/// Where a hook sends the agent instead of the usual next step, Python's
/// `jump_to`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Jump {
    /// Finish the run: on to the `after_agent` hooks, skipping the rest of
    /// the hooks of this kind; from an `after_agent` hook, straight to the
    /// end.
    End,
    /// Start the next turn, Python's `jump_to="model"`: on to the first
    /// `before_model` hook (or the model, if none has one), from any hook,
    /// also after a run ended at a limit, as in Python; the limits are
    /// checked again before the call, so a run that keeps jumping back is
    /// ended by the step limit (see
    /// [`AGENT_STEP_LIMIT`](crate::agents::AGENT_STEP_LIMIT)).
    Model,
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
}

impl Hooks {
    /// All four.
    pub const ALL: Self =
        Self { before_agent: true, before_model: true, after_model: true, after_agent: true };
    /// None, for middleware that only wraps calls or adds tools.
    pub const NONE: Self =
        Self { before_agent: false, before_model: false, after_model: false, after_agent: false };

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
    /// Next step.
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

/// Changes how an agent works. Every method has a default that does nothing.
///
/// `before_*` hooks run in the order the middleware was added, `after_*` hooks in
/// reverse, and the first middleware wraps around the others. Hooks can run again
/// after a failure or an interrupt.
#[async_trait]
pub trait Middleware: Send + Sync {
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
    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        next.run(request).await
    }

    /// Runs around each tool call, after approval. Must not run a call that
    /// differs from the approved one.
    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        next.run(request).await
    }
}

/// A model call about to happen.
#[derive(Clone)]
pub struct ModelRequest {
    /// Model to call.
    pub model: Arc<dyn ChatModel>,
    /// Parts of the system prompt, joined by blank lines.
    pub system: Vec<String>,
    /// Everything else.
    pub chat: ChatRequest,
    /// State before the call.
    pub state: Arc<AgentState>,
    /// The graph.
    pub context: Context,
}

/// The rest of a model call.
#[derive(Clone, Copy)]
pub struct NextModel<'a> {
    pub(crate) chain: &'a [Arc<dyn Middleware>],
    /// Structured-answer tools, added after all middleware.
    pub(crate) respond: &'a [ToolDefinition],
    /// The agent's name, set on the model's reply, Python's
    /// `output.name = name` in `_execute_model_sync`.
    pub(crate) name: Option<&'a str>,
}

impl NextModel<'_> {
    /// Calls the next middleware or the model. Copy `self` to call it again.
    pub async fn run(self, mut request: ModelRequest) -> Result<AiMessage> {
        if let Some((first, chain)) = self.chain.split_first() {
            return first.wrap_model_call(request, NextModel { chain, ..self }).await;
        }
        if !self.respond.is_empty() {
            let chat = &mut request.chat;
            for definition in self.respond {
                if !chat.tools.iter().any(|tool| tool.name == definition.name) {
                    chat.tools.push(definition.clone());
                }
            }
            // The answer is a tool call, so some tool has to be called.
            chat.tool_choice.get_or_insert(ToolChoice::Required);
        }
        request.system.retain(|part| !part.trim().is_empty());
        if !request.system.is_empty() {
            request.chat.messages.insert(0, Message::system(request.system.join("\n\n")));
        }
        let mut reply = request.context.generate(&*request.model, &request.chat).await?;
        if let Some(name) = self.name.filter(|name| !name.is_empty()) {
            reply.name = Some(name.to_owned());
        }
        Ok(reply)
    }
}

/// A tool call about to happen.
#[derive(Clone)]
pub struct ToolRequest {
    /// The call.
    pub call: ToolCall,
    /// State before the tools of this turn started.
    pub state: Arc<AgentState>,
    /// The graph.
    pub context: Context,
}

/// The rest of a tool call.
#[derive(Clone, Copy)]
pub struct NextTool<'a> {
    pub(crate) chain: &'a [Arc<dyn Middleware>],
    pub(crate) parts: &'a Parts,
}

impl NextTool<'_> {
    /// Calls the next middleware or the tool. Copy `self` to call it again.
    pub async fn run(self, request: ToolRequest) -> Result<ToolOutput> {
        match self.chain.split_first() {
            Some((first, chain)) => {
                let next = NextTool { chain, parts: self.parts };
                first.wrap_tool_call(request, next).await
            }
            None => Ok(self.parts.execute(request).await),
        }
    }
}

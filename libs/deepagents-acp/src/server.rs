//! The ACP server, Python's `deepagents_acp.server.AgentServerACP`.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard};

use async_trait::async_trait;
use futures::StreamExt;
use langchain::Message;
use langchain::agents::{Agent, AgentState, AgentUpdate};
use langchain::messages::{AiMessageChunk, ContentBlock as LcBlock, ContentDelta, DataContent};
use langgraph::{
    Answers, EventKind, Input, Interrupt, ListOptions, RunConfig, Snapshot, StreamItem,
    StreamMessage, StreamMode,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::jsonrpc::{Connection, MethodHandler};
use crate::schema::{
    AgentCapabilities, AudioContent, ContentBlock, ContentChunk, ImageContent, InitializeResponse,
    LoadSessionResponse, NewSessionResponse, PermissionOption, PermissionOutcome, Plan, PlanEntry,
    PromptCapabilities, PromptResponse, RequestError, RequestPermissionResponse,
    SessionConfigOption, SessionConfigSelectOption, SessionModeState, SessionUpdate,
    SetSessionConfigOptionResponse, StopReason, ToolCallContent, ToolCallLocation, ToolCallUpdate,
};
use crate::utils::{
    convert_audio_block_to_content_blocks, convert_embedded_resource_block_to_content_blocks,
    convert_image_block_to_content_blocks, convert_resource_block_to_content_blocks,
    convert_text_block_to_content_blocks, format_execute_result,
};

const ACP_MODE_METADATA_KEY: &str = "acp_mode";
const ACP_MODEL_METADATA_KEY: &str = "acp_model";
const ACP_SESSION_METADATA_KEY: &str = "acp_session";
/// The `source` every update is sent with.
const SOURCE: &str = "DeepAgent";

/// What the server calls on the client, Python's `acp.interfaces.Client`
/// as the server uses it.
#[async_trait]
pub trait Client: Send + Sync {
    /// Sends `session/update`, with `source` in its `_meta`.
    async fn session_update(
        &self,
        session_id: &str,
        update: SessionUpdate,
        source: &str,
    ) -> Result<(), RequestError>;

    /// Sends `session/request_permission` and waits for the answer.
    async fn request_permission(
        &self,
        session_id: &str,
        tool_call: ToolCallUpdate,
        options: Vec<PermissionOption>,
    ) -> Result<RequestPermissionResponse, RequestError>;
}

/// The client at the other end of a JSON-RPC connection, Python's
/// `AgentSideConnection`.
#[derive(Clone)]
pub struct AgentSideConnection {
    connection: Connection,
}

impl AgentSideConnection {
    /// The client behind `connection`.
    pub fn new(connection: Connection) -> Self {
        Self { connection }
    }
}

#[async_trait]
impl Client for AgentSideConnection {
    async fn session_update(
        &self,
        session_id: &str,
        update: SessionUpdate,
        source: &str,
    ) -> Result<(), RequestError> {
        let update =
            serde_json::to_value(update).map_err(|e| RequestError::from_failure(&e.to_string()))?;
        let params =
            json!({ "sessionId": session_id, "update": update, "_meta": { "source": source } });
        self.connection.send_notification("session/update", params).await
    }

    async fn request_permission(
        &self,
        session_id: &str,
        tool_call: ToolCallUpdate,
        options: Vec<PermissionOption>,
    ) -> Result<RequestPermissionResponse, RequestError> {
        let params = json!({ "options": options, "sessionId": session_id, "toolCall": tool_call });
        let result = self.connection.send_request("session/request_permission", params).await?;
        serde_json::from_value(result).map_err(|e| RequestError::from_failure(&e.to_string()))
    }
}

/// The working directory, mode and model of a session, Python's
/// `AgentSessionContext`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AgentSessionContext {
    /// The working directory.
    pub cwd: String,
    /// The mode.
    pub mode: String,
    /// The model, when the server offers models.
    pub model: Option<String>,
}

/// Builds the agent of a session.
pub type AgentFactory = Arc<dyn Fn(&AgentSessionContext) -> langchain::Result<Agent> + Send + Sync>;

/// The agent a server runs: one agent, or a factory that builds one per
/// session context.
#[derive(Clone)]
pub enum AgentSource {
    /// Python's `CompiledStateGraph`.
    Compiled(Agent),
    /// Python's factory function.
    Factory(AgentFactory),
}

/// A model offered by a server: `value`, `name`, and optionally
/// `description`, Python's `dict[str, str]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelOption {
    /// What the client sends.
    pub value: String,
    /// What to show.
    pub name: String,
    /// What it is.
    pub description: Option<String>,
}

#[derive(Default)]
struct State {
    cwd: String,
    agent: Option<Agent>,
    agent_session_id: Option<String>,
    session_modes: HashMap<String, String>,
    session_mode_states: HashMap<String, SessionModeState>,
    session_models: HashMap<String, String>,
    cancelled_sessions: HashSet<String>,
    session_plans: HashMap<String, Vec<Value>>,
    session_cwds: HashMap<String, String>,
    session_mcp_servers: HashMap<String, Vec<Value>>,
    allowed_command_types: HashMap<String, HashSet<(String, Option<String>)>>,
    allowed_execute_commands: HashMap<String, HashSet<(AgentSessionContext, String)>>,
}

/// An ACP server that runs a deep agent, Python's `AgentServerACP`.
pub struct AgentServerAcp {
    factory: AgentSource,
    modes: Option<SessionModeState>,
    models: Option<Vec<ModelOption>>,
    load_sessions: bool,
    conn: Mutex<Option<Arc<dyn Client>>>,
    state: Mutex<State>,
}

/// One tool call being assembled from chunks.
#[derive(Debug, Clone)]
struct Accumulated {
    id: String,
    name: String,
    args: String,
}

/// A started tool call.
#[derive(Debug, Clone)]
struct Active {
    name: String,
    args: Value,
}

impl AgentServerAcp {
    /// A server for `agent`. `modes` and `models` need a factory, as in
    /// Python; `load_sessions` advertises and implements `session/load`,
    /// for agents with a checkpointer that survives restarts.
    ///
    /// # Errors
    ///
    /// Python's `ValueError` when modes or models come with a compiled agent.
    pub fn new(
        agent: AgentSource,
        modes: Option<SessionModeState>,
        models: Option<Vec<ModelOption>>,
        load_sessions: bool,
    ) -> Result<Self, String> {
        let (modes, models) = match &agent {
            AgentSource::Compiled(_) => {
                if modes.is_some() {
                    return Err("modes can only be provided when agent is a factory".into());
                }
                if models.is_some() {
                    return Err("models can only be provided when agent is a factory".into());
                }
                (None, None)
            }
            AgentSource::Factory(_) => (modes, models),
        };
        Ok(Self {
            factory: agent,
            modes,
            models,
            load_sessions,
            conn: Mutex::new(None),
            state: Mutex::new(State::default()),
        })
    }

    /// A server for one compiled agent.
    pub fn compiled(agent: Agent) -> Self {
        Self {
            factory: AgentSource::Compiled(agent),
            modes: None,
            models: None,
            load_sessions: false,
            conn: Mutex::new(None),
            state: Mutex::new(State::default()),
        }
    }

    /// Stores the client that receives updates, Python's `on_connect`.
    pub fn on_connect(&self, conn: Arc<dyn Client>) {
        if let Ok(mut slot) = self.conn.lock() {
            *slot = Some(conn);
        }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn client(&self) -> Result<Arc<dyn Client>, RequestError> {
        self.conn.lock().ok().and_then(|conn| conn.clone()).ok_or_else(|| {
            RequestError::from_failure("'AgentServerACP' object has no attribute '_conn'")
        })
    }

    async fn send(&self, session_id: &str, update: SessionUpdate) -> Result<(), RequestError> {
        self.client()?.session_update(session_id, update, SOURCE).await
    }

    /// The mode and model selectors of a session, Python's
    /// `_build_config_options`.
    pub fn build_config_options(&self, session_id: &str) -> Vec<SessionConfigOption> {
        let state = self.state();
        self.build_config_options_locked(&state, session_id)
    }

    fn build_config_options_locked(
        &self,
        state: &State,
        session_id: &str,
    ) -> Vec<SessionConfigOption> {
        let mut config_options = Vec::new();
        if let Some(modes) = &self.modes {
            let current = state
                .session_modes
                .get(session_id)
                .cloned()
                .unwrap_or_else(|| modes.current_mode_id.clone());
            let options = modes
                .available_modes
                .iter()
                .map(|mode| SessionConfigSelectOption {
                    value: mode.id.clone(),
                    name: mode.name.clone(),
                    description: mode.description.clone(),
                })
                .collect();
            config_options.push(SessionConfigOption {
                id: "mode".into(),
                name: "Session Mode".into(),
                description: Some("Controls how the agent requests permission".into()),
                category: Some("mode".into()),
                kind: "select".into(),
                current_value: current,
                options,
            });
        }
        if let Some(models) = self.models.as_ref().filter(|models| !models.is_empty()) {
            let current = state
                .session_models
                .get(session_id)
                .cloned()
                .unwrap_or_else(|| models[0].value.clone());
            let options = models
                .iter()
                .map(|model| SessionConfigSelectOption {
                    value: model.value.clone(),
                    name: model.name.clone(),
                    description: Some(model.description.clone().unwrap_or_default()),
                })
                .collect();
            config_options.push(SessionConfigOption {
                id: "model".into(),
                name: "Model".into(),
                description: Some("The LLM model to use for this session".into()),
                category: Some("model".into()),
                kind: "select".into(),
                current_value: current,
                options,
            });
        }
        config_options
    }

    /// `initialize`: images are supported, and `session/load` when enabled.
    pub fn initialize(&self, protocol_version: u64) -> InitializeResponse {
        InitializeResponse {
            protocol_version,
            agent_capabilities: AgentCapabilities {
                load_session: self.load_sessions,
                prompt_capabilities: PromptCapabilities { image: true },
            },
        }
    }

    /// `session/new`.
    ///
    /// # Errors
    ///
    /// When the session cannot be saved.
    pub async fn new_session(
        &self,
        cwd: &str,
        mcp_servers: Vec<Value>,
    ) -> Result<NewSessionResponse, RequestError> {
        let session_id = uuid::Uuid::new_v4().simple().to_string();
        {
            let mut state = self.state();
            state.session_cwds.insert(session_id.clone(), cwd.to_owned());
            state.session_mcp_servers.insert(session_id.clone(), mcp_servers);
            self.initialize_session_options(&mut state, &session_id);
        }
        if self.load_sessions {
            self.persist_session(&session_id).await?;
        }
        let config_options = (self.modes.is_some() || self.models.is_some())
            .then(|| self.build_config_options(&session_id));
        Ok(NewSessionResponse { session_id, modes: self.modes.clone(), config_options })
    }

    /// `session/load`: restores a saved session and replays it.
    ///
    /// # Errors
    ///
    /// `Method not found` without `load_sessions`, `Resource not found` for a
    /// session this server did not create, `Invalid params` for another
    /// working directory.
    pub async fn load_session(
        &self,
        cwd: &str,
        session_id: &str,
        mcp_servers: Vec<Value>,
    ) -> Result<LoadSessionResponse, RequestError> {
        if !self.load_sessions {
            return Err(RequestError::method_not_found("session/load"));
        }
        self.state().session_cwds.insert(session_id.to_owned(), cwd.to_owned());
        let agent = self.checkpointed_agent(session_id)?;
        let config = self.session_config(session_id)?;
        let metadata = agent
            .graph()
            .get_state(&config)
            .await?
            .and_then(|snapshot| snapshot.metadata.map(|m| m.to_value()))
            .unwrap_or_else(|| json!({}));
        if metadata.get(ACP_SESSION_METADATA_KEY) != Some(&Value::Bool(true)) {
            self.forget_session(session_id);
            return Err(RequestError::resource_not_found(Some(session_id)));
        }
        if metadata.get("cwd").and_then(Value::as_str) != Some(cwd) {
            self.forget_session(session_id);
            return Err(RequestError::invalid_params(Some(json!({
                "cwd": "must match the working directory used to create the session"
            }))));
        }
        let changed = {
            let mut state = self.state();
            state.session_mcp_servers.insert(session_id.to_owned(), mcp_servers);
            self.initialize_session_options(&mut state, session_id);
            self.restore_session_options(&mut state, session_id, &metadata)
        };
        if changed {
            self.reset_agent(session_id)?;
        }
        self.replay_session(session_id, &agent).await?;
        let state = self.state();
        let options = self.build_config_options_locked(&state, session_id);
        Ok(LoadSessionResponse {
            modes: state.session_mode_states.get(session_id).cloned(),
            config_options: (!options.is_empty()).then_some(options),
        })
    }

    /// `session/set_mode`.
    ///
    /// # Errors
    ///
    /// When the agent cannot be rebuilt or the session saved.
    pub async fn set_session_mode(
        &self,
        mode_id: &str,
        session_id: &str,
    ) -> Result<(), RequestError> {
        let known = {
            let mut state = self.state();
            match (&self.modes, state.session_mode_states.get(session_id).cloned()) {
                (Some(_), Some(mode_state)) => {
                    state.session_modes.insert(session_id.to_owned(), mode_id.to_owned());
                    state.session_mode_states.insert(
                        session_id.to_owned(),
                        SessionModeState {
                            available_modes: mode_state.available_modes,
                            current_mode_id: mode_id.to_owned(),
                        },
                    );
                    true
                }
                _ => false,
            }
        };
        if known {
            self.reset_agent(session_id)?;
            if self.load_sessions {
                self.persist_session(session_id).await?;
            }
        }
        Ok(())
    }

    /// `session/set_config_option`, for the `mode` and `model` selectors.
    ///
    /// # Errors
    ///
    /// `-32602` for a boolean value, an unknown option, mode or model.
    pub async fn set_config_option(
        &self,
        config_id: &str,
        session_id: &str,
        value: &Value,
    ) -> Result<SetSessionConfigOptionResponse, RequestError> {
        let Some(value) = value.as_str() else {
            let kind = if value.is_boolean() { "bool" } else { "object" };
            let msg = format!(
                "Config option {} expects a string value, got {kind}",
                py_repr_str(config_id)
            );
            return Err(RequestError::new(-32602, msg, None));
        };
        match config_id {
            "mode" => {
                let changed = {
                    let mut state = self.state();
                    match (&self.modes, state.session_mode_states.get(session_id).cloned()) {
                        (Some(modes), Some(mode_state)) => {
                            if !modes.available_modes.iter().any(|mode| mode.id == value) {
                                return Err(RequestError::new(
                                    -32602,
                                    format!("Invalid mode: {value}"),
                                    None,
                                ));
                            }
                            state.session_modes.insert(session_id.to_owned(), value.to_owned());
                            state.session_mode_states.insert(
                                session_id.to_owned(),
                                SessionModeState {
                                    available_modes: mode_state.available_modes,
                                    current_mode_id: value.to_owned(),
                                },
                            );
                            true
                        }
                        _ => false,
                    }
                };
                if changed {
                    self.reset_agent(session_id)?;
                    if self.load_sessions {
                        self.persist_session(session_id).await?;
                    }
                }
            }
            "model" => {
                if let Some(models) = &self.models {
                    if !models.iter().any(|model| model.value == value) {
                        return Err(RequestError::new(
                            -32602,
                            format!("Invalid model: {value}"),
                            None,
                        ));
                    }
                    self.state().session_models.insert(session_id.to_owned(), value.to_owned());
                    self.reset_agent(session_id)?;
                    if self.load_sessions {
                        self.persist_session(session_id).await?;
                    }
                }
            }
            _ => {
                return Err(RequestError::new(
                    -32602,
                    format!("Unknown config option: {config_id}"),
                    None,
                ));
            }
        }
        Ok(SetSessionConfigOptionResponse { config_options: self.build_config_options(session_id) })
    }

    /// `session/cancel`: the running prompt of the session stops at its next
    /// step.
    pub fn cancel(&self, session_id: &str) {
        self.state().cancelled_sessions.insert(session_id.to_owned());
    }

    async fn log_text(&self, session_id: &str, text: &str) -> Result<(), RequestError> {
        let update = SessionUpdate::AgentMessageChunk(ContentChunk::new(ContentBlock::text(text)));
        self.send(session_id, update).await
    }

    fn all_tasks_completed(plan: &[Value]) -> bool {
        plan.iter().all(|todo| todo.get("status").and_then(Value::as_str) == Some("completed"))
    }

    async fn clear_plan(&self, session_id: &str) -> Result<(), RequestError> {
        self.send(session_id, SessionUpdate::Plan(Plan { entries: Vec::new() })).await?;
        self.state().session_plans.insert(session_id.to_owned(), Vec::new());
        Ok(())
    }

    async fn handle_todo_update(
        &self,
        session_id: &str,
        todos: &[Value],
        log_plan: bool,
    ) -> Result<(), RequestError> {
        let entries = todos
            .iter()
            .map(|todo| {
                let content = todo_text(todo, "content", "");
                let status = todo_text(todo, "status", "pending");
                let status = if matches!(status.as_str(), "pending" | "in_progress" | "completed") {
                    status
                } else {
                    "pending".into()
                };
                PlanEntry { content, status, priority: "medium".into() }
            })
            .collect();
        self.send(session_id, SessionUpdate::Plan(Plan { entries })).await?;
        if log_plan {
            self.log_text(session_id, &plan_text(todos)).await?;
        }
        Ok(())
    }

    async fn process_tool_call_chunks(
        &self,
        session_id: &str,
        chunk: &AiMessageChunk,
        active: &mut HashMap<String, Active>,
        accumulator: &mut Vec<(u32, Accumulated)>,
    ) -> Result<(), RequestError> {
        let chunks: Vec<_> = chunk
            .deltas
            .iter()
            .filter_map(|delta| match delta {
                ContentDelta::ToolCall { index, id, name, args } => Some((*index, id, name, args)),
                _ => None,
            })
            .collect();
        if chunks.is_empty() {
            return Ok(());
        }
        for (index, id, name, args) in chunks {
            let slot = accumulator.iter().position(|(i, _)| *i == index);
            let is_new = slot.is_none_or(|slot| Some(&accumulator[slot].1.id) != id.as_ref());
            if let (Some(id), Some(name), true) = (
                id.as_ref().filter(|id| !id.is_empty()),
                name.as_ref().filter(|name| !name.is_empty()),
                is_new,
            ) {
                let entry = Accumulated { id: id.clone(), name: name.clone(), args: String::new() };
                match slot {
                    Some(slot) => accumulator[slot].1 = entry,
                    None => accumulator.push((index, entry)),
                }
            }
            if !args.is_empty()
                && let Some((_, entry)) = accumulator.iter_mut().find(|(i, _)| *i == index)
            {
                entry.args.push_str(args);
            }
        }
        for (_, entry) in accumulator.clone() {
            if entry.id.is_empty() || active.contains_key(&entry.id) || entry.args.is_empty() {
                continue;
            }
            let Ok(tool_args) = serde_json::from_str::<Value>(&entry.args) else { continue };
            active.insert(
                entry.id.clone(),
                Active { name: entry.name.clone(), args: tool_args.clone() },
            );
            let update = create_tool_call_start(&entry.id, &entry.name, &tool_args);
            self.send(session_id, SessionUpdate::ToolCall(update)).await?;
            if entry.name == "write_todos" && tool_args.is_object() {
                let todos = todo_list(&tool_args);
                self.handle_todo_update(session_id, &todos, false).await?;
            }
        }
        Ok(())
    }

    fn initialize_session_options(&self, state: &mut State, session_id: &str) {
        if let Some(modes) = &self.modes {
            state.session_modes.insert(session_id.to_owned(), modes.current_mode_id.clone());
            state.session_mode_states.insert(session_id.to_owned(), modes.clone());
        }
        if let Some(first) = self.models.as_ref().and_then(|models| models.first()) {
            state.session_models.insert(session_id.to_owned(), first.value.clone());
        }
    }

    fn restore_session_options(
        &self,
        state: &mut State,
        session_id: &str,
        metadata: &Value,
    ) -> bool {
        let mut changed = false;
        if let (Some(modes), Some(saved)) =
            (&self.modes, metadata.get(ACP_MODE_METADATA_KEY).and_then(Value::as_str))
            && modes.available_modes.iter().any(|mode| mode.id == saved)
        {
            let available = state
                .session_mode_states
                .get(session_id)
                .map(|mode_state| mode_state.available_modes.clone())
                .unwrap_or_default();
            state.session_modes.insert(session_id.to_owned(), saved.to_owned());
            state.session_mode_states.insert(
                session_id.to_owned(),
                SessionModeState { available_modes: available, current_mode_id: saved.to_owned() },
            );
            changed = saved != modes.current_mode_id;
        }
        if let (Some(models), Some(saved)) = (
            self.models.as_ref().filter(|models| !models.is_empty()),
            metadata.get(ACP_MODEL_METADATA_KEY).and_then(Value::as_str),
        ) && models.iter().any(|model| model.value == saved)
        {
            state.session_models.insert(session_id.to_owned(), saved.to_owned());
            changed = changed || saved != models[0].value;
        }
        changed
    }

    /// The thread and durable metadata of a session, Python's
    /// `_session_config`.
    ///
    /// # Errors
    ///
    /// When the session is unknown (Python's `KeyError`).
    pub fn session_config(&self, session_id: &str) -> Result<RunConfig, RequestError> {
        let state = self.state();
        let cwd = state
            .session_cwds
            .get(session_id)
            .cloned()
            .ok_or_else(|| RequestError::from_failure(&format!("'{session_id}'")))?;
        let mut config = RunConfig::thread(session_id)?
            .with_metadata(ACP_SESSION_METADATA_KEY, true)
            .with_metadata("cwd", cwd);
        if let Some(mode) = state.session_modes.get(session_id) {
            config = config.with_metadata(ACP_MODE_METADATA_KEY, mode.clone());
        }
        if let Some(model) = state.session_models.get(session_id) {
            config = config.with_metadata(ACP_MODEL_METADATA_KEY, model.clone());
        }
        Ok(config)
    }

    fn checkpointed_agent(&self, session_id: &str) -> Result<Agent, RequestError> {
        let current = {
            let state = self.state();
            match (&state.agent, &state.agent_session_id) {
                (Some(agent), Some(id)) if id == session_id => Some(agent.clone()),
                _ => None,
            }
        };
        let agent = match current {
            Some(agent) => agent,
            None => self.reset_agent(session_id)?,
        };
        if !agent.graph().is_persistent() {
            return Err(RequestError::from_failure(
                "session/load requires an agent compiled with a checkpointer",
            ));
        }
        Ok(agent)
    }

    async fn persist_session(&self, session_id: &str) -> Result<(), RequestError> {
        let agent = self.checkpointed_agent(session_id)?;
        let config = self.session_config(session_id)?;
        agent.graph().update_state(&config, AgentUpdate::default(), Some(langgraph::START)).await?;
        Ok(())
    }

    async fn replay_session(&self, session_id: &str, agent: &Agent) -> Result<(), RequestError> {
        let config = self.session_config(session_id)?;
        let snapshots: Vec<Snapshot<AgentState>> =
            agent.graph().get_state_history(&config, &ListOptions::default()).await?;
        let mut order: Vec<Option<String>> = Vec::new();
        let mut messages: HashMap<Option<String>, Message> = HashMap::new();
        for snapshot in snapshots.iter().rev() {
            for message in &snapshot.state.messages {
                let id = message.id().map(str::to_owned);
                if !messages.contains_key(&id) {
                    order.push(id.clone());
                }
                messages.insert(id, message.clone());
            }
        }
        let mut active: HashMap<String, Active> = HashMap::new();
        for id in order {
            let Some(message) = messages.get(&id) else { continue };
            let message_id = id.clone().unwrap_or_default();
            match message {
                Message::Human { additional_kwargs, .. } => {
                    if is_local_context(additional_kwargs) {
                        continue;
                    }
                    for block in content_blocks(message) {
                        let update = SessionUpdate::UserMessageChunk(ContentChunk {
                            content: block,
                            message_id: Some(message_id.clone()),
                        });
                        self.send(session_id, update).await?;
                    }
                }
                Message::Ai(reply) => {
                    let blocks: Vec<Value> = reply
                        .content
                        .iter()
                        .map(|block| serde_json::to_value(block).unwrap_or(Value::Null))
                        .collect();
                    for update in
                        content_updates(&reply.additional_kwargs, &blocks, Some(&message_id))
                    {
                        self.send(session_id, update).await?;
                    }
                    for call in reply.tool_calls() {
                        active.insert(
                            call.id.clone(),
                            Active { name: call.name.clone(), args: call.args.clone() },
                        );
                        let start = create_tool_call_start(&call.id, &call.name, &call.args);
                        self.send(session_id, SessionUpdate::ToolCall(start)).await?;
                        if call.name == "write_todos" {
                            let todos = todo_list(&call.args);
                            self.handle_todo_update(session_id, &todos, false).await?;
                        }
                    }
                }
                Message::Tool(result) => {
                    let Some(info) = active.get(&result.tool_call_id) else { continue };
                    if info.name == "edit_file" {
                        continue;
                    }
                    let mut content: String = result
                        .blocks()
                        .iter()
                        .filter_map(|block| match block {
                            LcBlock::Text { text, .. } => Some(text.as_str()),
                            _ => None,
                        })
                        .collect();
                    if info.name == "execute" {
                        let command = info.args.get("command").map(py_str).unwrap_or_default();
                        content = format_execute_result(&command, &content);
                    }
                    let update = ToolCallUpdate {
                        tool_call_id: result.tool_call_id.clone(),
                        status: Some(if result.is_error { "failed" } else { "completed" }.into()),
                        content: Some(vec![ToolCallContent::Content {
                            content: ContentBlock::text(content),
                        }]),
                        ..ToolCallUpdate::default()
                    };
                    self.send(session_id, SessionUpdate::ToolCallUpdate(update)).await?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn forget_session(&self, session_id: &str) {
        let mut state = self.state();
        state.session_cwds.remove(session_id);
        state.allowed_execute_commands.remove(session_id);
        if state.agent_session_id.as_deref() == Some(session_id) {
            state.agent = None;
            state.agent_session_id = None;
        }
    }

    /// Rebuilds the agent for a session, Python's `_reset_agent`.
    fn reset_agent(&self, session_id: &str) -> Result<Agent, RequestError> {
        let context = {
            let mut state = self.state();
            if let Some(cwd) = state.session_cwds.get(session_id).cloned() {
                state.cwd = cwd;
            }
            match &self.factory {
                AgentSource::Compiled(_) => None,
                AgentSource::Factory(_) => {
                    let default_mode = self
                        .modes
                        .as_ref()
                        .map_or_else(|| "auto".to_owned(), |modes| modes.current_mode_id.clone());
                    let mode = state.session_modes.get(session_id).cloned().unwrap_or(default_mode);
                    let model = if self.models.is_some() {
                        state.session_models.get(session_id).cloned()
                    } else {
                        None
                    };
                    Some(AgentSessionContext { cwd: state.cwd.clone(), mode, model })
                }
            }
        };
        let agent = match (&self.factory, context) {
            (AgentSource::Compiled(agent), _) => agent.clone(),
            (AgentSource::Factory(factory), Some(context)) => factory(&context)?,
            (AgentSource::Factory(_), None) => {
                return Err(RequestError::from_failure("Agent initialization failed"));
            }
        };
        let mut state = self.state();
        state.agent = Some(agent.clone());
        state.agent_session_id = Some(session_id.to_owned());
        Ok(agent)
    }

    fn take_cancel(&self, session_id: &str) -> bool {
        self.state().cancelled_sessions.remove(session_id)
    }

    /// `session/prompt`: runs the agent on the prompt, streaming updates and
    /// asking for permission where the agent pauses.
    ///
    /// # Errors
    ///
    /// Errors of the agent, of the client, and Python's `-32600` for an
    /// interrupt that is not a review request.
    pub async fn prompt(
        &self,
        prompt: &[ContentBlock],
        session_id: &str,
    ) -> Result<PromptResponse, RequestError> {
        let current = {
            let state = self.state();
            match (&state.agent, &state.agent_session_id) {
                (Some(agent), None) => Some(agent.clone()),
                (Some(agent), Some(id)) if id == session_id => Some(agent.clone()),
                _ => None,
            }
        };
        let agent = match current {
            Some(agent) => agent,
            None => self.reset_agent(session_id)?,
        };
        if !agent.graph().is_persistent() {
            // Python attaches a `MemorySaver` here; a compiled Rust agent
            // cannot be given a checkpointer afterwards.
            return Err(RequestError::from_failure(
                "ACP sessions need an agent compiled with a checkpointer",
            ));
        }
        self.state().cancelled_sessions.remove(session_id);

        let root_dir = self.state().cwd.clone();
        let mut content_blocks: Vec<Value> = Vec::new();
        for block in prompt {
            match block {
                ContentBlock::Text(text) => {
                    content_blocks.extend(convert_text_block_to_content_blocks(&text.text))
                }
                ContentBlock::Image(image) => {
                    content_blocks.extend(convert_image_block_to_content_blocks(image))
                }
                ContentBlock::Audio(audio) => content_blocks.extend(
                    convert_audio_block_to_content_blocks(audio)
                        .map_err(|e| RequestError::from_failure(&e))?,
                ),
                ContentBlock::ResourceLink(link) => {
                    content_blocks
                        .extend(convert_resource_block_to_content_blocks(link, &root_dir));
                }
                ContentBlock::Resource(resource) => {
                    content_blocks
                        .extend(convert_embedded_resource_block_to_content_blocks(resource));
                }
            }
        }
        let config = self.session_config(session_id)?;
        let mut active: HashMap<String, Active> = HashMap::new();
        let mut accumulator: Vec<(u32, Accumulated)> = Vec::new();
        let mut current_state: Option<Option<Snapshot<AgentState>>> = None;
        let mut user_decisions: Vec<Value> = Vec::new();

        while current_state.as_ref().is_none_or(|state| has_interrupts(state.as_ref())) {
            if self.take_cancel(session_id) {
                return Ok(PromptResponse { stop_reason: StopReason::Cancelled });
            }
            let mut pending: Vec<Interrupt> = Vec::new();
            let input = if user_decisions.is_empty() {
                Agent::input(vec![Message::human_blocks(to_langchain_blocks(&content_blocks))])
            } else {
                Input::Resume(Answers::One(json!({ "decisions": user_decisions })))
            };
            let mut stream =
                agent.stream(input, &config, &[StreamMode::Messages, StreamMode::Updates]);
            while let Some(item) = stream.next().await {
                let StreamItem::Event(event) = item? else { continue };
                if self.take_cancel(session_id) {
                    return Ok(PromptResponse { stop_reason: StopReason::Cancelled });
                }
                let top_level = event.namespace.is_empty();
                match event.kind {
                    EventKind::Interrupt(interrupts) => {
                        if interrupts.is_empty() {
                            continue;
                        }
                        for interrupt in &interrupts {
                            if !interrupt.value.is_object() {
                                return Err(free_form_interrupt(&interrupt.value));
                            }
                        }
                        pending = interrupts;
                    }
                    EventKind::Update(update) | EventKind::CachedUpdate(update) => {
                        if event.node == "tools" {
                            let todos = update
                                .get("todos")
                                .or_else(|| update.get("data").and_then(|data| data.get("todos")));
                            if let Some(todos) =
                                todos.and_then(Value::as_array).filter(|t| !t.is_empty())
                            {
                                self.handle_todo_update(session_id, todos, false).await?;
                            }
                        }
                    }
                    EventKind::Message { message, .. } => match message {
                        StreamMessage::Message(Message::Tool(result)) => {
                            let Some(info) = active.get(&result.tool_call_id) else { continue };
                            if info.name == "edit_file" {
                                continue;
                            }
                            let text = result.text();
                            let formatted = if info.name == "execute" {
                                let command =
                                    info.args.get("command").map(py_str).unwrap_or_default();
                                format_execute_result(&command, &text)
                            } else {
                                text
                            };
                            let update = ToolCallUpdate {
                                tool_call_id: result.tool_call_id.clone(),
                                status: Some("completed".into()),
                                content: Some(vec![ToolCallContent::Content {
                                    content: ContentBlock::text(formatted),
                                }]),
                                ..ToolCallUpdate::default()
                            };
                            self.send(session_id, SessionUpdate::ToolCallUpdate(update)).await?;
                        }
                        StreamMessage::Chunk(chunk) => {
                            if top_level {
                                let blocks = chunk_blocks(&chunk);
                                for update in
                                    content_updates(&chunk.additional_kwargs, &blocks, None)
                                {
                                    self.send(session_id, update).await?;
                                }
                            }
                            self.process_tool_call_chunks(
                                session_id,
                                &chunk,
                                &mut active,
                                &mut accumulator,
                            )
                            .await?;
                        }
                        StreamMessage::Message(message) => {
                            if top_level {
                                let kwargs =
                                    message.additional_kwargs().cloned().unwrap_or_default();
                                let blocks: Vec<Value> = message
                                    .blocks()
                                    .iter()
                                    .map(|block| serde_json::to_value(block).unwrap_or(Value::Null))
                                    .collect();
                                for update in content_updates(&kwargs, &blocks, None) {
                                    self.send(session_id, update).await?;
                                }
                            }
                        }
                        StreamMessage::Protocol(_) => {}
                    },
                    _ => {}
                }
            }
            drop(stream);
            let snapshot = agent.graph().get_state(&config).await?;
            if pending.is_empty() {
                current_state = Some(snapshot);
            } else {
                user_decisions =
                    self.handle_interrupts(snapshot.as_ref(), session_id, &pending).await?;
                current_state = if user_decisions.is_empty() { Some(snapshot) } else { None };
            }
        }
        Ok(PromptResponse { stop_reason: StopReason::EndTurn })
    }

    fn execute_permission_key(
        &self,
        session_id: &str,
        tool_args: &Value,
    ) -> Option<(AgentSessionContext, String)> {
        let state = self.state();
        let cwd = state.session_cwds.get(session_id)?;
        let command = tool_args.as_object()?.get("command")?.as_str()?;
        if command.trim().is_empty() {
            return None;
        }
        let context = AgentSessionContext {
            cwd: cwd.clone(),
            mode: state.session_modes.get(session_id).cloned().unwrap_or_else(|| "auto".into()),
            model: state.session_models.get(session_id).cloned(),
        };
        Some((context, sorted_json(tool_args)))
    }

    /// Asks the client about each action an interrupt wants to take and
    /// returns the decisions, Python's `_handle_interrupts`. Without
    /// `pending`, the interrupts of `current_state` are answered.
    ///
    /// # Errors
    ///
    /// Errors of the client.
    pub async fn handle_interrupts(
        &self,
        current_state: Option<&Snapshot<AgentState>>,
        session_id: &str,
        pending: &[Interrupt],
    ) -> Result<Vec<Value>, RequestError> {
        let mut user_decisions = Vec::new();
        let interrupts: &[Interrupt] = if pending.is_empty() {
            current_state.map(|state| state.interrupts.as_slice()).unwrap_or_default()
        } else {
            pending
        };
        let has_next = current_state.is_some_and(|state| !state.next.is_empty());
        if !(!pending.is_empty() || has_next) || interrupts.is_empty() {
            return Ok(user_decisions);
        }
        for interrupt in interrupts {
            let tool_call_id = interrupt.id.clone();
            let action_requests: Vec<Value> = interrupt
                .value
                .get("action_requests")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            for action in action_requests {
                let tool_name =
                    action.get("name").and_then(Value::as_str).unwrap_or("tool").to_owned();
                let tool_args = action.get("args").cloned().unwrap_or_else(|| json!({}));

                if tool_name == "write_todos" && tool_args.is_object() {
                    let new_todos = todo_list(&tool_args);
                    let mut state = self.state();
                    if let Some(existing) = state.session_plans.get(session_id)
                        && !Self::all_tasks_completed(existing)
                    {
                        state.session_plans.insert(session_id.to_owned(), new_todos);
                        user_decisions.push(json!({ "type": "approve" }));
                        continue;
                    }
                }

                let execute_key = if tool_name == "execute" {
                    self.execute_permission_key(session_id, &tool_args)
                } else {
                    None
                };
                let allowed = {
                    let state = self.state();
                    if tool_name == "execute" {
                        execute_key.as_ref().is_some_and(|key| {
                            state
                                .allowed_execute_commands
                                .get(session_id)
                                .is_some_and(|set| set.contains(key))
                        })
                    } else {
                        state
                            .allowed_command_types
                            .get(session_id)
                            .is_some_and(|set| set.contains(&(tool_name.clone(), None)))
                    }
                };
                if allowed {
                    user_decisions.push(json!({ "type": "approve" }));
                    continue;
                }

                let title = if tool_name == "write_todos" {
                    let todos = todo_list(&tool_args);
                    self.log_text(session_id, &plan_text(&todos)).await?;
                    "Review Plan".to_owned()
                } else if tool_name == "edit_file" && tool_args.is_object() {
                    format!(
                        "Edit `{}`",
                        tool_args.get("file_path").map_or_else(|| "file".into(), py_str)
                    )
                } else if tool_name == "write_file" && tool_args.is_object() {
                    format!(
                        "Write `{}`",
                        tool_args.get("file_path").map_or_else(|| "file".into(), py_str)
                    )
                } else if tool_name == "execute" && tool_args.is_object() {
                    let command = tool_args.get("command").map(py_str).unwrap_or_default();
                    if py_truthy(tool_args.get("command")) {
                        format!("Execute: `{command}`")
                    } else {
                        "Execute command".to_owned()
                    }
                } else {
                    tool_name.clone()
                };

                let mut options = vec![
                    PermissionOption::new("approve", "Approve", "allow_once"),
                    PermissionOption::new("reject", "Reject", "reject_once"),
                ];
                if tool_name != "execute" || execute_key.is_some() {
                    let name = if tool_name == "execute" {
                        "Always allow this exact command in this session".to_owned()
                    } else {
                        format!("Always allow {tool_name} commands")
                    };
                    options.push(PermissionOption::new("approve_always", name, "allow_always"));
                }
                let tool_call = ToolCallUpdate {
                    tool_call_id: tool_call_id.clone(),
                    title: Some(title),
                    raw_input: Some(tool_args.clone()),
                    ..ToolCallUpdate::default()
                };
                let response = self
                    .client()?
                    .request_permission(session_id, tool_call, options.clone())
                    .await?;
                match response.outcome {
                    PermissionOutcome::Selected { option_id } => {
                        let decision = if options.iter().any(|option| option.option_id == option_id)
                        {
                            option_id
                        } else {
                            "reject".to_owned()
                        };
                        if decision == "approve_always" {
                            let mut state = self.state();
                            if tool_name == "execute" {
                                if let Some(key) = execute_key {
                                    state
                                        .allowed_execute_commands
                                        .entry(session_id.to_owned())
                                        .or_default()
                                        .insert(key);
                                }
                            } else {
                                state
                                    .allowed_command_types
                                    .entry(session_id.to_owned())
                                    .or_default()
                                    .insert((tool_name.clone(), None));
                            }
                            user_decisions.push(json!({ "type": "approve" }));
                        } else if tool_name == "write_todos" && decision == "reject" {
                            self.clear_plan(session_id).await?;
                            user_decisions.push(json!({
                                "type": decision,
                                "feedback": "The user rejected the plan. Please ask them for feedback on how the plan can be improved, then create a new and improved plan using this same write_todos tool.",
                            }));
                        } else if tool_name == "write_todos" && decision == "approve" {
                            self.state()
                                .session_plans
                                .insert(session_id.to_owned(), todo_list(&tool_args));
                            user_decisions.push(json!({ "type": decision }));
                        } else {
                            user_decisions.push(json!({ "type": decision }));
                        }
                    }
                    PermissionOutcome::Cancelled => {
                        user_decisions.push(json!({ "type": "reject" }));
                        if tool_name == "write_todos" {
                            self.clear_plan(session_id).await?;
                        }
                    }
                }
            }
        }
        Ok(user_decisions)
    }

    /// Whether `approve_always` was chosen for an exact `execute` call in a
    /// session.
    pub fn execute_always_allowed(&self, session_id: &str) -> bool {
        self.state().allowed_execute_commands.contains_key(session_id)
    }
}

fn has_interrupts(state: Option<&Snapshot<AgentState>>) -> bool {
    state.is_some_and(|state| !state.interrupts.is_empty())
}

fn free_form_interrupt(value: &Value) -> RequestError {
    RequestError::new(
        -32600,
        "ACP limitation: this agent raised a free-form LangGraph interrupt(), which ACP cannot display.\n\n\
         ACP only supports human-in-the-loop permission prompts with a fixed set of decisions (approve/reject/edit).\n\
         Spec: https://agentclientprotocol.com/protocol/overview\n\n\
         Fix: use LangChain HumanInTheLoopMiddleware-style interrupts (action_requests/review_configs).\n\
         Docs: https://docs.langchain.com/oss/python/langchain/human-in-the-loop\n\n\
         This is a protocol limitation, not a bug in the agent.",
        Some(json!({ "interrupt_value": value })),
    )
}

/// `todo.get(key, default)` as text.
fn todo_text(todo: &Value, key: &str, default: &str) -> String {
    todo.get(key).map_or_else(|| default.to_owned(), py_str)
}

/// `tool_args.get("todos", [])`.
fn todo_list(args: &Value) -> Vec<Value> {
    args.get("todos").and_then(Value::as_array).cloned().unwrap_or_default()
}

/// The `## Plan` text of a list of todos.
fn plan_text(todos: &[Value]) -> String {
    let mut text = "## Plan\n\n".to_owned();
    for (i, todo) in todos.iter().enumerate() {
        text.push_str(&format!("{}. {}\n", i + 1, todo_text(todo, "content", "")));
    }
    text
}

/// Python's `str(value)` for JSON values in f-strings.
pub(crate) fn py_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        other => other.to_string(),
    }
}

fn py_truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) | Some(Value::Bool(false)) => false,
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
        Some(Value::Number(number)) => number.as_f64().is_some_and(|n| n != 0.0),
        Some(Value::Bool(true)) => true,
    }
}

/// Python's `repr` of a string.
pub(crate) fn py_repr_str(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    let mut out = String::new();
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// `json.dumps(value, sort_keys=True)`.
fn sorted_json(value: &Value) -> String {
    fn sort(value: &Value) -> Value {
        match value {
            Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                Value::Object(keys.into_iter().map(|key| (key.clone(), sort(&map[key]))).collect())
            }
            Value::Array(items) => Value::Array(items.iter().map(sort).collect()),
            other => other.clone(),
        }
    }
    sort(value).to_string()
}

fn is_local_context(kwargs: &Map<String, Value>) -> bool {
    kwargs.get("lc_source").and_then(Value::as_str) == Some("local_context")
}

/// The blocks of a streamed chunk, as Python's `AIMessageChunk.content_blocks`.
fn chunk_blocks(chunk: &AiMessageChunk) -> Vec<Value> {
    chunk
        .deltas
        .iter()
        .filter_map(|delta| match delta {
            ContentDelta::Text { text, .. } => Some(json!({ "type": "text", "text": text })),
            ContentDelta::Reasoning { reasoning, .. } => {
                Some(json!({ "type": "reasoning", "reasoning": reasoning }))
            }
            ContentDelta::Block { block, .. } => serde_json::to_value(block).ok(),
            _ => None,
        })
        .collect()
}

/// One LangChain content block as an ACP block, Python's `_content_block`.
fn content_block(block: &Value) -> Option<ContentBlock> {
    let kind = block.get("type").and_then(Value::as_str);
    if kind == Some("text") {
        let text = block.get("text").and_then(Value::as_str).filter(|text| !text.is_empty())?;
        return Some(ContentBlock::text(text));
    }
    let data = block.get("base64").and_then(Value::as_str)?;
    let mime_type = block.get("mime_type").and_then(Value::as_str)?;
    match kind {
        Some("image") => Some(ContentBlock::Image(ImageContent {
            data: data.into(),
            mime_type: mime_type.into(),
            uri: block.get("url").and_then(Value::as_str).map(str::to_owned),
            annotations: None,
            meta: None,
        })),
        Some("audio") => Some(ContentBlock::Audio(AudioContent {
            data: data.into(),
            mime_type: mime_type.into(),
            annotations: None,
            meta: None,
        })),
        _ => None,
    }
}

/// The ACP blocks of a user message, Python's `_content_blocks`.
fn content_blocks(message: &Message) -> Vec<ContentBlock> {
    message
        .blocks()
        .iter()
        .filter_map(|block| serde_json::to_value(block).ok())
        .filter_map(|block| content_block(&block))
        .collect()
}

/// Assistant content as ordered ACP updates, Python's `_content_updates`.
fn content_updates(
    kwargs: &Map<String, Value>,
    blocks: &[Value],
    message_id: Option<&str>,
) -> Vec<SessionUpdate> {
    if is_local_context(kwargs) {
        return Vec::new();
    }
    let mut updates = Vec::new();
    for block in blocks {
        let reasoning = (block.get("type").and_then(Value::as_str) == Some("reasoning"))
            .then(|| block.get("reasoning").and_then(Value::as_str))
            .flatten()
            .filter(|text| !text.is_empty());
        let chunk = |content| ContentChunk { content, message_id: message_id.map(str::to_owned) };
        if let Some(reasoning) = reasoning {
            updates.push(SessionUpdate::AgentThoughtChunk(chunk(ContentBlock::text(reasoning))));
        } else if let Some(content) = content_block(block) {
            updates.push(SessionUpdate::AgentMessageChunk(chunk(content)));
        }
    }
    updates
}

/// The LangChain blocks of a prompt: text, and images from data URIs.
fn to_langchain_blocks(blocks: &[Value]) -> Vec<LcBlock> {
    blocks
        .iter()
        .map(|block| match block.get("type").and_then(Value::as_str) {
            Some("image_url") => {
                let url = block
                    .get("image_url")
                    .and_then(|image| image.get("url"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                match url.strip_prefix("data:").and_then(|rest| rest.split_once(";base64,")) {
                    Some((mime, data)) => LcBlock::Image(DataContent::from_base64(mime, data)),
                    None => LcBlock::image_url(url),
                }
            }
            _ => LcBlock::text(block.get("text").and_then(Value::as_str).unwrap_or_default()),
        })
        .collect()
}

/// The `session/update` that starts a tool call, Python's
/// `_create_tool_call_start`.
pub fn create_tool_call_start(tool_id: &str, tool_name: &str, tool_args: &Value) -> ToolCallUpdate {
    let kind = match tool_name {
        "read_file" => "read",
        "edit_file" | "write_file" => "edit",
        "ls" | "glob" | "grep" => "search",
        "execute" => "execute",
        _ => "other",
    };
    let base = |title: String, raw_input: Value| ToolCallUpdate {
        tool_call_id: tool_id.to_owned(),
        title: Some(title),
        kind: Some(kind.to_owned()),
        status: Some("pending".to_owned()),
        raw_input: Some(raw_input),
        ..ToolCallUpdate::default()
    };
    let is_dict = tool_args.is_object();
    let path_title = |verb: &str| match tool_args.get("file_path") {
        Some(path) if py_truthy(Some(path)) => format!("{verb} `{}`", py_str(path)),
        _ => tool_name.to_owned(),
    };
    match tool_name {
        "read_file" if is_dict => base(path_title("Read"), tool_args.clone()),
        "edit_file" if is_dict => {
            // Falsy values count as missing, as Python's truth tests.
            let get = |key: &str| {
                tool_args
                    .get(key)
                    .filter(|value| py_truthy(Some(value)))
                    .map(py_str)
                    .unwrap_or_default()
            };
            let path = get("file_path");
            let old_string = get("old_string");
            let new_string = get("new_string");
            let title =
                if path.is_empty() { tool_name.to_owned() } else { format!("Edit `{path}`") };
            if !path.is_empty() && !old_string.is_empty() && !new_string.is_empty() {
                let diff = ToolCallContent::Diff {
                    path: path.clone(),
                    new_text: new_string,
                    old_text: Some(old_string),
                };
                let raw = json!({ "path": path, "content": diff });
                return ToolCallUpdate {
                    kind: Some("edit".into()),
                    content: Some(vec![diff]),
                    locations: Some(vec![ToolCallLocation { path, line: None }]),
                    ..base(title, raw)
                };
            }
            base(title, tool_args.clone())
        }
        "write_file" if is_dict => base(path_title("Write"), tool_args.clone()),
        "execute" if is_dict => {
            let command = tool_args.get("command").map(py_str).unwrap_or_default();
            let title = if command.is_empty() { "Execute command".to_owned() } else { command };
            base(title, tool_args.clone())
        }
        _ => base(tool_name.to_owned(), tool_args.clone()),
    }
}

#[derive(Deserialize)]
struct InitializeParams {
    #[serde(rename = "protocolVersion")]
    protocol_version: u64,
}

#[derive(Deserialize)]
struct NewSessionParams {
    cwd: String,
    #[serde(rename = "mcpServers")]
    mcp_servers: Vec<Value>,
}

#[derive(Deserialize)]
struct LoadSessionParams {
    cwd: String,
    #[serde(rename = "sessionId")]
    session_id: String,
    #[serde(rename = "mcpServers")]
    mcp_servers: Vec<Value>,
}

#[derive(Deserialize)]
struct SetModeParams {
    #[serde(rename = "sessionId")]
    session_id: String,
    #[serde(rename = "modeId")]
    mode_id: String,
}

#[derive(Deserialize)]
struct SetConfigParams {
    #[serde(rename = "sessionId")]
    session_id: String,
    #[serde(rename = "configId")]
    config_id: String,
    value: Value,
}

#[derive(Deserialize)]
struct PromptParams {
    #[serde(rename = "sessionId")]
    session_id: String,
    prompt: Vec<ContentBlock>,
}

#[derive(Deserialize)]
struct SessionParams {
    #[serde(rename = "sessionId")]
    session_id: String,
}

fn parse<T: serde::de::DeserializeOwned>(params: Option<Value>) -> Result<T, RequestError> {
    serde_json::from_value(params.unwrap_or(Value::Null)).map_err(|error| {
        RequestError::invalid_params(Some(json!({ "errors": [{ "msg": error.to_string() }] })))
    })
}

fn to_json<T: serde::Serialize>(value: &T) -> Result<Value, RequestError> {
    serde_json::to_value(value).map_err(|e| RequestError::from_failure(&e.to_string()))
}

/// Routes the methods of the protocol to a server, as Python's
/// `MessageRouter` built from the `Agent` protocol.
pub struct Router {
    server: Arc<AgentServerAcp>,
}

impl Router {
    /// Routes to `server`.
    pub fn new(server: Arc<AgentServerAcp>) -> Self {
        Self { server }
    }
}

#[async_trait]
impl MethodHandler for Router {
    async fn handle(
        &self,
        method: &str,
        params: Option<Value>,
        is_notification: bool,
    ) -> Result<Value, RequestError> {
        let server = &self.server;
        if is_notification {
            if method.starts_with('_') {
                return Ok(Value::Null);
            }
            return match method {
                "session/cancel" => {
                    let params: SessionParams = parse(params)?;
                    server.cancel(&params.session_id);
                    Ok(Value::Null)
                }
                _ => Err(RequestError::method_not_found(method)),
            };
        }
        if method.starts_with('_') {
            // The protocol's default `ext_method` answers nothing.
            return Ok(Value::Null);
        }
        match method {
            "initialize" => {
                let params: InitializeParams = parse(params)?;
                to_json(&server.initialize(params.protocol_version))
            }
            "session/new" => {
                let params: NewSessionParams = parse(params)?;
                to_json(&server.new_session(&params.cwd, params.mcp_servers).await?)
            }
            "session/load" => {
                let params: LoadSessionParams = parse(params)?;
                to_json(
                    &server
                        .load_session(&params.cwd, &params.session_id, params.mcp_servers)
                        .await?,
                )
            }
            "session/set_mode" => {
                let params: SetModeParams = parse(params)?;
                server.set_session_mode(&params.mode_id, &params.session_id).await?;
                Ok(json!({}))
            }
            "session/set_config_option" => {
                let params: SetConfigParams = parse(params)?;
                to_json(
                    &server
                        .set_config_option(&params.config_id, &params.session_id, &params.value)
                        .await?,
                )
            }
            "session/prompt" => {
                let params: PromptParams = parse(params)?;
                to_json(&server.prompt(&params.prompt, &params.session_id).await?)
            }
            // Methods of the protocol the server leaves to their defaults.
            "authenticate" | "logout" | "session/delete" | "session/close" => Ok(json!({})),
            "session/list" | "session/resume" => Ok(Value::Null),
            _ => Err(RequestError::method_not_found(method)),
        }
    }
}

/// Serves `server` over `reader` and `writer` until the reader ends,
/// Python's `acp.run_agent`.
pub async fn run_agent(
    server: Arc<AgentServerAcp>,
    reader: impl tokio::io::AsyncRead + Send + Unpin + 'static,
    writer: impl tokio::io::AsyncWrite + Send + Unpin + 'static,
) {
    let connection = Connection::new(writer);
    server.on_connect(Arc::new(AgentSideConnection::new(connection.clone())));
    connection.listen(reader, Arc::new(Router::new(server))).await;
}

/// Serves `server` over standard input and output.
pub async fn run_agent_stdio(server: Arc<AgentServerAcp>) {
    run_agent(server, tokio::io::stdin(), tokio::io::stdout()).await;
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn repr_quotes_like_python() {
        assert_eq!(py_repr_str("mode"), "'mode'");
        assert_eq!(py_repr_str("it's"), "\"it's\"");
    }

    #[test]
    fn edit_file_start_carries_a_diff() {
        let start = create_tool_call_start(
            "c1",
            "edit_file",
            &json!({ "file_path": "/a.txt", "old_string": "a", "new_string": "b" }),
        );
        let wire = serde_json::to_value(SessionUpdate::ToolCall(start)).unwrap();
        assert_eq!(
            wire,
            json!({
                "sessionUpdate": "tool_call",
                "toolCallId": "c1",
                "title": "Edit `/a.txt`",
                "kind": "edit",
                "status": "pending",
                "content": [{ "type": "diff", "path": "/a.txt", "newText": "b", "oldText": "a" }],
                "locations": [{ "path": "/a.txt" }],
                "rawInput": { "path": "/a.txt", "content": { "type": "diff", "path": "/a.txt", "newText": "b", "oldText": "a" } },
            })
        );
    }

    #[test]
    fn execute_start_is_titled_with_the_command() {
        let start = create_tool_call_start("c", "execute", &json!({ "command": "ls" }));
        assert_eq!(start.title.as_deref(), Some("ls"));
        assert_eq!(start.kind.as_deref(), Some("execute"));
        let start = create_tool_call_start("c", "unknown", &json!(5));
        assert_eq!(start.title.as_deref(), Some("unknown"));
        assert_eq!(start.kind.as_deref(), Some("other"));
    }
}

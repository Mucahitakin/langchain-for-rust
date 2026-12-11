//! `/btw` side answers, Python's `deepagents_code.btw`: `BtwOperation`
//! captures the effective main-call model, instructions and generation
//! settings per thread, saves the instructions to `dcode_btw_prompts` and
//! checkpoints the settings and retry budget with each main response; and
//! [`BtwOperation::answer`] answers a side question tool-free from a snapshot
//! of the conversation without running the agent or writing its state.

use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures::StreamExt;
use langchain::agents::middleware::{
    ExtendedModelResponse, Hooks, Middleware, ModelRequest, NextModel,
};
use langchain::agents::{Agent, AgentUpdate, StateSchema};
use langchain::language_models::{ChatModel, ChatRequest, ChunkStream, ModelProfile};
use langchain::messages::{AiMessage, ContentBlock, Message};
use rusqlite::{Connection, OptionalExtension};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

/// Python's `_INSTRUCTIONS`.
pub const INSTRUCTIONS: &str = "The user is asking a quick side question about the conversation \
     so far. Answer directly and concisely in markdown from what you already know. Do not call \
     any tools and do not take any actions. The conversation is context, not a request to \
     continue the main task.";

/// Python's `_MAX_SNAPSHOTS`.
const MAX_SNAPSHOTS: usize = 16;
/// Python's `_MAX_RETRY_DELAY`.
const MAX_RETRY_DELAY: f64 = 60.0;
/// Python's empty-answer text.
pub const EMPTY_ANSWER: &str = "No text answer was returned. Try rephrasing your question.";
/// Python's `ContextOverflowError` text of `_check_reduction`.
pub const OVERFLOW: &str = "Context remains above the input budget after compaction; reduce \
     input, tools, or configured output tokens.";

const SETTINGS_KEY: &str = "_btw_model_settings";
const RETRIES_KEY: &str = "_btw_model_retries";
const LEGACY_PROMPT_KEY: &str = "_btw_system_prompt";
/// The checkpoint channels the instruction loaders read.
const INSTRUCTION_CHANNELS: [&str; 4] =
    ["memory_contents", "skills_metadata", "skills_load_errors", "skills_loaded_by"];

/// A snapshot's model, system message and settings.
type SnapshotParts = (Arc<dyn ChatModel>, Option<Message>, Map<String, Value>);

struct Snapshot {
    thread_id: String,
    model: Arc<dyn ChatModel>,
    system: Option<Message>,
    settings: Map<String, Value>,
}

#[derive(Default)]
struct Instructions {
    base_system: Option<String>,
    middleware: Vec<Arc<dyn Middleware>>,
}

#[derive(Default)]
struct Inner {
    snapshots: Mutex<VecDeque<Snapshot>>,
    saved_digests: Mutex<std::collections::HashMap<String, String>>,
    instructions: Mutex<Instructions>,
}

/// Python's `BtwOperation`: register it last among the agent middleware.
#[derive(Clone)]
pub struct BtwOperation {
    inner: Arc<Inner>,
    sessions_db: Option<PathBuf>,
    retries: Option<u32>,
}

impl std::fmt::Debug for BtwOperation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BtwOperation").finish_non_exhaustive()
    }
}

/// A side question and its context.
#[derive(Debug, Clone, Copy)]
pub struct BtwQuestion<'a> {
    /// Thread whose conversation supplies context.
    pub thread_id: &'a str,
    /// Its checkpoint messages.
    pub messages: &'a [Message],
    /// Its other checkpoint channels.
    pub data: &'a BTreeMap<String, Value>,
    /// The side question.
    pub question: &'a str,
    /// Completed question/answer pairs of the side conversation.
    pub history: &'a [(String, String)],
}

/// Python's `_save_prompt`.
fn save_prompt(
    db: &std::path::Path,
    thread_id: &str,
    prompt: &str,
    digest: &str,
) -> rusqlite::Result<()> {
    let conn = Connection::open(db)?;
    conn.busy_timeout(std::time::Duration::from_secs(5))?;
    conn.execute(
        "CREATE TABLE IF NOT EXISTS dcode_btw_prompts (thread_id TEXT PRIMARY KEY NOT NULL, \
         digest TEXT NOT NULL, prompt TEXT NOT NULL)",
        [],
    )?;
    conn.execute(
        "INSERT INTO dcode_btw_prompts VALUES (?1, ?2, ?3) ON CONFLICT(thread_id) DO UPDATE SET \
         digest = excluded.digest, prompt = excluded.prompt WHERE digest != excluded.digest",
        rusqlite::params![thread_id, digest, prompt],
    )?;
    Ok(())
}

/// Python's `_load_prompt`.
fn load_prompt(db: &std::path::Path, thread_id: &str) -> rusqlite::Result<Option<String>> {
    if !db.exists() {
        return Ok(None);
    }
    let conn = Connection::open_with_flags(db, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    let exists: Option<i64> = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'dcode_btw_prompts'",
            [],
            |r| r.get(0),
        )
        .optional()?;
    if exists.is_none() {
        return Ok(None);
    }
    conn.query_row("SELECT prompt FROM dcode_btw_prompts WHERE thread_id = ?", [thread_id], |r| {
        r.get(0)
    })
    .optional()
}

fn hex_digest(text: &str) -> String {
    Sha256::digest(text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

/// Python's `tool_free_settings` of a request: the generation settings
/// without tools.
pub fn tool_free_settings(chat: &ChatRequest) -> Map<String, Value> {
    let mut settings = Map::new();
    if let Some(tokens) = chat.max_tokens {
        settings.insert("max_tokens".into(), Value::from(tokens));
    }
    if let Some(temperature) = chat.temperature {
        settings.insert("temperature".into(), Value::from(f64::from(temperature)));
    }
    if !chat.stop.is_empty() {
        settings.insert("stop".into(), json!(chat.stop));
    }
    if let Some(effort) = &chat.reasoning_effort {
        settings.insert("reasoning_effort".into(), Value::from(effort.clone()));
    }
    if !chat.provider_options.is_empty() {
        settings.insert("provider_options".into(), Value::Object(chat.provider_options.clone()));
    }
    settings
}

/// Applies saved generation settings to a side request.
fn apply_settings(chat: &mut ChatRequest, settings: &Map<String, Value>) {
    if let Some(tokens) = settings.get("max_tokens").and_then(Value::as_u64) {
        chat.max_tokens = u32::try_from(tokens).ok();
    }
    #[allow(clippy::cast_possible_truncation)]
    if let Some(temperature) = settings.get("temperature").and_then(Value::as_f64) {
        chat.temperature = Some(temperature as f32);
    }
    if let Some(stop) = settings.get("stop").and_then(Value::as_array) {
        chat.stop = stop.iter().filter_map(|s| s.as_str().map(str::to_owned)).collect();
    }
    if let Some(effort) = settings.get("reasoning_effort").and_then(Value::as_str) {
        chat.reasoning_effort = Some(effort.to_owned());
    }
    if let Some(options) = settings.get("provider_options").and_then(Value::as_object) {
        chat.provider_options.clone_from(options);
    }
}

/// Records the request a model receives and answers with nothing, for
/// Python's `_restore_system` (the loaders' `modify_request` output).
struct CaptureModel {
    model: Arc<dyn ChatModel>,
    system: Mutex<Option<String>>,
}

#[async_trait]
impl ChatModel for CaptureModel {
    fn provider(&self) -> &str {
        self.model.provider()
    }

    fn model_name(&self) -> &str {
        self.model.model_name()
    }

    fn profile(&self) -> Option<ModelProfile> {
        self.model.profile()
    }

    async fn generate(&self, request: &ChatRequest) -> langchain::Result<AiMessage> {
        if let Some(Message::System { .. }) = request.messages.first()
            && let Ok(mut system) = self.system.lock()
        {
            *system = request.messages.first().map(Message::text);
        }
        Ok(AiMessage::default())
    }
}

impl BtwOperation {
    /// The operation over the sessions database; `retries` is the session's
    /// `--max-retries`.
    pub fn new(sessions_db: Option<PathBuf>, retries: Option<u32>) -> Self {
        Self { inner: Arc::default(), sessions_db, retries }
    }

    /// The agent's base instructions and its memory and skill loaders, in
    /// order, Python's `system_prompt` and `instruction_middleware`.
    pub fn set_instructions(&self, base_system: String, middleware: Vec<Arc<dyn Middleware>>) {
        if let Ok(mut instructions) = self.inner.instructions.lock() {
            *instructions = Instructions { base_system: Some(base_system), middleware };
        }
    }

    fn base_system(&self) -> Option<String> {
        self.inner.instructions.lock().ok().and_then(|i| i.base_system.clone())
    }

    fn remember(&self, thread_id: &str, request: &ModelRequest) {
        if let Ok(mut snapshots) = self.inner.snapshots.lock() {
            snapshots.retain(|s| s.thread_id != thread_id);
            snapshots.push_back(Snapshot {
                thread_id: thread_id.to_owned(),
                model: Arc::clone(&request.model),
                system: request.system_message.clone(),
                settings: tool_free_settings(&request.chat),
            });
            while snapshots.len() > MAX_SNAPSHOTS {
                snapshots.pop_front();
            }
        }
    }

    fn snapshot(&self, thread_id: &str) -> Option<SnapshotParts> {
        let snapshots = self.inner.snapshots.lock().ok()?;
        snapshots
            .iter()
            .find(|s| s.thread_id == thread_id)
            .map(|s| (Arc::clone(&s.model), s.system.clone(), s.settings.clone()))
    }

    /// Python's `_unsaved_prompt` and `_save`: whether the database holds
    /// the prompt.
    fn save(&self, thread_id: &str, prompt: &str) -> bool {
        let Some(db) = &self.sessions_db else { return false };
        let digest = hex_digest(prompt);
        if let Ok(saved) = self.inner.saved_digests.lock()
            && saved.get(thread_id) == Some(&digest)
        {
            return true;
        }
        match save_prompt(db, thread_id, prompt, &digest) {
            Ok(()) => {
                if let Ok(mut saved) = self.inner.saved_digests.lock() {
                    saved.insert(thread_id.to_owned(), digest);
                }
                true
            }
            Err(error) => {
                tracing::warn!("Could not save side-question instructions: {error}");
                false
            }
        }
    }

    /// Python's `_restore_system`: the base instructions through the main
    /// agent's memory and skill loaders, on a local copy of the channels.
    async fn restore_system(
        &self,
        model: &Arc<dyn ChatModel>,
        data: &BTreeMap<String, Value>,
    ) -> Option<String> {
        let (base, middleware) = {
            let instructions = self.inner.instructions.lock().ok()?;
            (instructions.base_system.clone(), instructions.middleware.clone())
        };
        let base = base?;
        if middleware.is_empty() {
            return Some(base);
        }
        let capture = Arc::new(CaptureModel { model: Arc::clone(model), system: Mutex::new(None) });
        let mut builder = Agent::builder(Arc::clone(&capture) as Arc<dyn ChatModel>).system(&base);
        for item in middleware {
            builder = builder.shared_middleware(item);
        }
        let agent = match builder.build() {
            Ok(agent) => agent,
            Err(error) => {
                tracing::warn!("Could not rebuild side-question instructions: {error}");
                return Some(base);
            }
        };
        let channels: Map<String, Value> = INSTRUCTION_CHANNELS
            .iter()
            .filter_map(|key| data.get(*key).map(|v| ((*key).to_owned(), v.clone())))
            .collect();
        if let Err(error) = agent
            .invoke_with_state(
                Vec::new(),
                &Value::Object(channels),
                &langgraph::RunConfig::default(),
            )
            .await
        {
            tracing::warn!("Could not rebuild side-question instructions: {error}");
        }
        let rebuilt = capture.system.lock().ok().and_then(|s| s.clone());
        Some(rebuilt.unwrap_or(base))
    }

    /// Python's `_saved_prompt`: the saved prompt, else a legacy copy.
    fn saved_prompt(&self, thread_id: &str, data: &BTreeMap<String, Value>) -> Option<String> {
        let prompt = match &self.sessions_db {
            Some(db) => load_prompt(db, thread_id).unwrap_or_else(|error| {
                tracing::warn!("Could not read side-question instructions: {error}");
                None
            }),
            None => None,
        };
        prompt.or_else(|| data.get(LEGACY_PROMPT_KEY).and_then(Value::as_str).map(str::to_owned))
    }

    /// Python's `BtwOperation.answer`: the model, instructions and settings
    /// of the thread's latest main call (else the checkpointed settings,
    /// the saved or rebuilt instructions and `fallback`), the effective
    /// conversation sized to the input budget, the side history and the
    /// question; each text fragment goes to `on_text`.
    ///
    /// # Errors
    ///
    /// The model's error, or Python's `ContextOverflowError` text.
    pub async fn answer(
        &self,
        ask: BtwQuestion<'_>,
        fallback: Option<Arc<dyn ChatModel>>,
        on_text: &(dyn Fn(String) + Send + Sync),
    ) -> Result<String, String> {
        let BtwQuestion { thread_id, messages, data, question, history } = ask;
        let (model, system, settings, retries) = match self.snapshot(thread_id) {
            Some((model, system, settings)) => {
                let system = system.map(|s| s.text()).or_else(|| self.base_system());
                (model, system, settings, self.retries)
            }
            None => {
                let model = fallback
                    .ok_or_else(|| "Side questions require an unbound chat model.".to_owned())?;
                let settings =
                    data.get(SETTINGS_KEY).and_then(Value::as_object).cloned().unwrap_or_default();
                let system = match self.saved_prompt(thread_id, data) {
                    Some(saved) => Some(saved),
                    None => self.restore_system(&model, data).await,
                };
                let retries = data
                    .get(RETRIES_KEY)
                    .and_then(Value::as_u64)
                    .and_then(|r| u32::try_from(r).ok())
                    .or(self.retries);
                (model, system, settings, retries)
            }
        };
        let mut conversation = conversation(messages, data.get("_summarization_event"));
        let mut transcript_input = Vec::new();
        transcript_input.append(&mut conversation);
        for (prompt, answer) in history {
            transcript_input.push(Message::human(prompt.clone()));
            transcript_input.push(Message::ai(answer.clone()));
        }
        transcript_input.push(Message::human(format!("{INSTRUCTIONS}\n\n{question}")));
        let system = Message::system(format!("{}\n\n{INSTRUCTIONS}", system.unwrap_or_default()));
        let mut request = ChatRequest::new(Vec::new());
        apply_settings(&mut request, &settings);
        request.messages = prepare_messages(model.as_ref(), system, transcript_input, &request)?;
        let max_retries =
            retries.unwrap_or_else(|| crate::model_retry::auxiliary_max_retries(model.as_ref()));
        let (mut stream, first) = open_with_retries(model.as_ref(), &request, max_retries).await?;
        let mut parts = first.clone();
        if !first.is_empty() {
            on_text(first);
        }
        while let Some(chunk) = stream.next().await {
            let fragment = chunk.map_err(|e| e.to_string())?.text();
            if !fragment.is_empty() {
                parts.push_str(&fragment);
                on_text(fragment);
            }
        }
        let text = parts.trim();
        Ok(if text.is_empty() { EMPTY_ANSWER.to_owned() } else { text.to_owned() })
    }
}

/// Python's `_open_text_stream` under `aretry_model_call`: retries a
/// transient failure only before the first visible fragment, within
/// [`MAX_RETRY_DELAY`] seconds of waiting.
async fn open_with_retries(
    model: &dyn ChatModel,
    request: &ChatRequest,
    max_retries: u32,
) -> Result<(ChunkStream, String), String> {
    crate::model_retry::aretry_call(
        || async {
            let mut stream = model.stream(request).await?;
            while let Some(chunk) = stream.next().await {
                let text = chunk?.text();
                if !text.is_empty() {
                    return Ok((stream, text));
                }
            }
            Ok((stream, String::new()))
        },
        max_retries,
        Some(MAX_RETRY_DELAY),
    )
    .await
    .map_err(|error| error.to_string())
}

/// Python's `_input_budget`: the window less 5% and the requested output.
fn input_budget(model: &dyn ChatModel, request: &ChatRequest) -> Option<usize> {
    let limit = usize::try_from(model.profile()?.max_input_tokens?).ok()?;
    let settings = request.provider_options.get(model.provider());
    let output = ["max_tokens", "max_completion_tokens", "max_output_tokens"]
        .iter()
        .filter_map(|key| settings?.get(*key)?.as_u64())
        .chain(request.max_tokens.map(u64::from))
        .filter_map(|t| usize::try_from(t).ok())
        .max()
        .unwrap_or(0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
    let headroom = (limit as f64 * 0.95) as usize;
    let reserved = if output < headroom { output } else { output.min(limit / 4) };
    Some(headroom.saturating_sub(reserved))
}

fn count(messages: &[Message]) -> usize {
    langchain_core::messages::count_tokens_approximately(messages)
}

/// Python's `_truncate_args` with the summarization defaults: long
/// `write_file` / `edit_file` arguments before the kept part are shortened.
fn truncate_args(model: &dyn ChatModel, messages: &mut [Message], total: usize) {
    let window = model.profile().and_then(|p| p.max_input_tokens);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
    let cutoff = match window.and_then(|w| usize::try_from(w).ok()) {
        Some(window) => {
            if total < (window as f64 * 0.85) as usize {
                return;
            }
            let target = ((window as f64 * 0.10) as usize).max(1);
            let mut kept = 0;
            let mut cutoff = 0;
            for (index, message) in messages.iter().enumerate().rev() {
                let tokens = count(std::slice::from_ref(message));
                if kept + tokens > target {
                    cutoff = index + 1;
                    break;
                }
                kept += tokens;
            }
            cutoff
        }
        None => {
            if messages.len() < 20 {
                return;
            }
            messages.len().saturating_sub(20)
        }
    };
    for message in &mut messages[..cutoff] {
        let Message::Ai(reply) = message else { continue };
        for block in &mut reply.content {
            let ContentBlock::ToolCall(call) = block else { continue };
            if !matches!(call.name.as_str(), "write_file" | "edit_file") {
                continue;
            }
            let Value::Object(args) = &mut call.args else { continue };
            for value in args.values_mut() {
                if let Value::String(text) = value
                    && text.chars().count() > 2000
                {
                    let head: String = text.chars().take(20).collect();
                    *text = format!("{head}...(argument truncated)");
                }
            }
        }
    }
}

/// Python's `_prepare_messages`: unsupported content replaced, older file
/// arguments truncated, a tool-free transcript, and older context dropped
/// to fit the input budget (never the question).
///
/// # Errors
///
/// Python's `ContextOverflowError` text when the question cannot fit.
pub fn prepare_messages(
    model: &dyn ChatModel,
    system: Message,
    mut messages: Vec<Message>,
    request: &ChatRequest,
) -> Result<Vec<Message>, String> {
    deepagents::middleware::replace_unsupported(model, &mut messages);
    let total = count(&messages) + count(std::slice::from_ref(&system));
    truncate_args(model, &mut messages, total);
    let mut all = vec![system];
    all.extend(tool_free_transcript(&messages));
    let Some(budget) = input_budget(model, request) else { return Ok(all) };
    if count(&all) <= budget {
        return Ok(all);
    }
    let minimal: Vec<Message> = all.first().into_iter().chain(all.last()).cloned().collect();
    if count(&minimal) > budget {
        return Err(OVERFLOW.into());
    }
    Ok(langchain::Trim::last(budget)
        .with_counter(count)
        .keep_system(true)
        .start_on_human(true)
        .apply(&all))
}

#[async_trait]
impl Middleware for BtwOperation {
    fn name(&self) -> String {
        "BtwOperation".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE
    }

    fn state_schema(&self) -> langchain::Result<Option<StateSchema>> {
        let schema = json!({
            "type": "object",
            "properties": {
                LEGACY_PROMPT_KEY: {},
                SETTINGS_KEY: {"type": "object"},
                RETRIES_KEY: {},
            },
        });
        Ok(Some(
            StateSchema::from_json_schema(schema)?
                .private(LEGACY_PROMPT_KEY)
                .private(SETTINGS_KEY)
                .private(RETRIES_KEY),
        ))
    }

    async fn wrap_model_call_extended(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> langchain::Result<ExtendedModelResponse> {
        let thread_id = request.context.thread_id().map(str::to_owned);
        let main = thread_id.filter(|_| !request.context.checkpoint_ns().contains('|'));
        let Some(thread_id) = main else {
            return next.run(request).await.map(ExtendedModelResponse::from);
        };
        self.remember(&thread_id, &request);
        let prompt = request
            .system_message
            .as_ref()
            .map(Message::text)
            .or_else(|| self.base_system())
            .unwrap_or_default();
        let settings = tool_free_settings(&request.chat);
        let legacy = request.state.data.get(LEGACY_PROMPT_KEY).is_some_and(|v| !v.is_null());
        let response = next.run(request).await?;
        let this = self.clone();
        // The event loop must not block on the sessions database.
        let saved = tokio::task::spawn_blocking(move || this.save(&thread_id, &prompt))
            .await
            .unwrap_or(false);
        let mut update = AgentUpdate::default()
            .overwrite(SETTINGS_KEY, Value::Object(settings))?
            .overwrite(RETRIES_KEY, self.retries.map_or(Value::Null, Value::from))?;
        if saved && legacy {
            update = update.overwrite(LEGACY_PROMPT_KEY, Value::Null)?;
        }
        Ok(ExtendedModelResponse::new(response, update))
    }
}

/// Python's `_conversation`: the saved summary followed by the messages
/// after its cutoff, when present.
pub fn conversation(messages: &[Message], event: Option<&Value>) -> Vec<Message> {
    let event = crate::goal::notice::anchor_summarization_event(event, messages);
    if let Some(Value::Object(event)) = &event
        && let Some(cutoff) = event.get("cutoff_index").and_then(Value::as_u64)
        && let Ok(cutoff) = usize::try_from(cutoff)
        && cutoff <= messages.len()
        && let Some(summary) = event.get("summary_message")
        && let Ok(summary) = serde_json::from_value::<Message>(summary.clone())
    {
        let mut out = vec![summary];
        out.extend_from_slice(&messages[cutoff..]);
        return out;
    }
    messages.to_vec()
}

/// Python's `_tool_free_transcript`.
pub fn tool_free_transcript(messages: &[Message]) -> Vec<Message> {
    let mut transcript = Vec::new();
    for message in messages {
        match message {
            Message::Human { content, .. } => {
                if !content.is_empty() {
                    transcript.push(Message::human_blocks(content.clone()));
                }
            }
            Message::Tool(tool) => {
                let name = if tool.name.is_empty() { "tool" } else { tool.name.as_str() };
                let label = format!("[tool result {}: {name}]\n", tool.tool_call_id);
                if tool.content_blocks.is_empty() {
                    transcript.push(Message::human(format!("{label}{}", tool.content)));
                } else {
                    let mut blocks = vec![ContentBlock::text(label)];
                    blocks.extend(tool.content_blocks.iter().cloned());
                    transcript.push(Message::human_blocks(blocks));
                }
            }
            Message::Ai(ai) => {
                let mut parts = vec![message.text()];
                for call in ai.tool_calls() {
                    parts.push(format!(
                        "[tool call {}: {}]\n{}",
                        call.id,
                        call.name,
                        langchain_core::utils::python::json_dumps(&call.args)
                    ));
                }
                let text = parts.into_iter().filter(|p| !p.is_empty()).collect::<Vec<_>>();
                if !text.is_empty() {
                    transcript.push(Message::ai(text.join("\n\n")));
                }
            }
            Message::Remove(_) => {}
            other => {
                let text = other.text();
                if !text.is_empty() {
                    transcript
                        .push(Message::human(format!("[{} context]\n{text}", other.type_name())));
                }
            }
        }
    }
    transcript
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transcript_drops_tool_calls() {
        let messages = vec![Message::system("s"), Message::human("hi"), Message::ai("hello")];
        let transcript = tool_free_transcript(&messages);
        assert_eq!(transcript.len(), 3);
        assert_eq!(transcript[0].text(), "[system context]\ns");
        assert_eq!(transcript[2].text(), "hello");
    }

    #[test]
    fn settings_round_trip() {
        let mut chat = ChatRequest::new(Vec::new());
        chat.max_tokens = Some(100);
        chat.stop = vec!["x".into()];
        let settings = tool_free_settings(&chat);
        let mut other = ChatRequest::new(Vec::new());
        apply_settings(&mut other, &settings);
        assert_eq!(other.max_tokens, Some(100));
        assert_eq!(other.stop, vec!["x".to_owned()]);
    }
}

//! `/offload`, Python's server-owned offload operation: `OffloadOperation`
//! of `offload_middleware.py` with `_execute_offload` of `offload_api.py`,
//! run in-process against the agent's checkpoint.
//!
//! The operation reads the thread's checkpoint, refuses a thread with
//! pending graph work, runs the agent's `PreCompact` and `PreToolUse` hooks
//! for a forced `compact_conversation` call, summarizes what a compaction
//! replaces with the agent's compaction settings, appends the replaced
//! messages to the conversation-history archive, and writes only the
//! summary event, its session id and the summary's cost to the checkpoint
//! (Python's `OffloadStateUpdate`). A handoff summarizes every message for
//! a new thread and writes only the cost and its transcript.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use deepagents::middleware::{
    SUMMARIZATION_EVENT_KEY, SUMMARIZATION_SESSION_ID_KEY, Summarization, SummarizationEvent,
};
use langchain::agents::middleware::Middleware;
use langchain::agents::{Agent, AgentState, AgentUpdate};
use langchain::messages::{AiMessage, ContentBlock, Message, ToolCall};
use langgraph::RunConfig;
use langgraph::func::{EntryContext, Entrypoint};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::hooks::middleware::{HooksMiddleware, PRE_TOOL_STATE_KEY};

/// Python's `OffloadStatus`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OffloadStatus {
    /// The conversation was compacted.
    Compacted,
    /// A handoff summary was made.
    Summarized,
    /// The thread has no messages.
    Empty,
    /// Nothing can be compacted.
    Noop,
    /// A hook denied the compaction.
    Denied,
    /// The compaction failed.
    Failed,
}

/// Python's `OffloadResult`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OffloadResult {
    /// The outcome.
    pub status: OffloadStatus,
    /// Messages moved behind the summary.
    pub messages_offloaded: usize,
    /// Messages after the summary.
    pub messages_kept: usize,
    /// The conversation estimate before.
    pub tokens_before: usize,
    /// The conversation estimate after.
    pub tokens_after: usize,
    /// Where the replaced messages were saved.
    pub archive_path: Option<String>,
    /// Whether that storage may not survive a restart.
    pub archive_ephemeral: bool,
    /// Why a `denied` or `failed` result did not compact.
    pub error: Option<String>,
    /// The summary of a handoff.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

/// Python's `unchanged_offload_result`.
pub fn unchanged_offload_result(
    status: OffloadStatus,
    messages: usize,
    tokens: usize,
    error: Option<String>,
) -> OffloadResult {
    OffloadResult {
        status,
        messages_offloaded: 0,
        messages_kept: messages,
        tokens_before: tokens,
        tokens_after: tokens,
        archive_path: None,
        archive_ephemeral: false,
        error,
        summary: None,
    }
}

/// The operation of the agent built last, Python's
/// `attach_offload_operation` on the agent's backend.
pub type OffloadSlot = Arc<Mutex<Option<Arc<OffloadOperation>>>>;

/// What the operation produced inside its run.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Execution {
    result: OffloadResult,
    /// The summary event and its session id (Python's `execution.update`).
    update: BTreeMap<String, Value>,
}

/// Python's `OffloadOperation`: compaction with the agent's own settings
/// and hooks.
pub struct OffloadOperation {
    compaction: Summarization,
    hooks: Option<HooksMiddleware>,
    ephemeral: Arc<dyn Fn() -> bool + Send + Sync>,
}

impl OffloadOperation {
    /// The operation over `compaction` (bound to the agent's backend), with
    /// the session's hooks; `ephemeral` reports whether the archive storage
    /// is temporary (Python's `offload_storage_is_ephemeral`).
    pub fn new(
        compaction: Summarization,
        hooks: Option<HooksMiddleware>,
        ephemeral: Arc<dyn Fn() -> bool + Send + Sync>,
    ) -> Self {
        Self { compaction, hooks, ephemeral }
    }

    /// Python's `_run_hooks`: `PreCompact` and `PreToolUse` for a forced
    /// `compact_conversation` call. `Some((status, detail))` refuses.
    async fn run_hooks(&self, context: &langgraph::Context) -> Option<(OffloadStatus, String)> {
        let hooks = self.hooks.as_ref()?;
        // Python's `_forced_offload_call_id`.
        let call_id = format!("offload-precompact-{}", uuid::Uuid::new_v4());
        let mut reply = AiMessage::default();
        reply.content.push(ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: call_id.clone(),
            name: "compact_conversation".into(),
            args: json!({"force": true}),
        }));
        let state = AgentState { messages: vec![Message::Ai(reply)], ..AgentState::default() };
        let hook = match hooks.after_model(&state, context).await {
            Ok(hook) => hook,
            Err(error) => {
                tracing::error!("/offload hook dispatch failed: {error}");
                return Some((
                    OffloadStatus::Failed,
                    format!("Offload hooks failed: {}: {error}", python_error_name(&error)),
                ));
            }
        };
        let Some(Value::Object(outcomes)) = hook.update.replace_data.get(PRE_TOOL_STATE_KEY) else {
            tracing::error!(
                "Compaction hooks returned no {PRE_TOOL_STATE_KEY} channel for /offload; \
                 refusing rather than treating a possible denial as an allow"
            );
            return Some((
                OffloadStatus::Failed,
                "Could not read the compaction hook decision; offload refused.".into(),
            ));
        };
        let outcome = outcomes.get(&call_id);
        if outcome.and_then(|o| o.get("behavior")).and_then(Value::as_str) == Some("deny") {
            let reason = outcome
                .and_then(|o| o.get("reason"))
                .and_then(Value::as_str)
                .filter(|r| !r.is_empty())
                .unwrap_or("Blocked by a compaction hook");
            return Some((OffloadStatus::Denied, reason.to_owned()));
        }
        if outcome
            .and_then(|o| o.get("context"))
            .is_some_and(|c| c.as_array().is_some_and(|a| !a.is_empty()))
        {
            tracing::warn!(
                "Discarding PreToolUse additionalContext for the /offload operation; no tool \
                 result or model turn exists to carry it"
            );
        }
        None
    }

    /// Python's `OffloadOperation.execute`, inside a run (for the hooks and
    /// the archive write).
    async fn execute(
        &self,
        state: &AgentState,
        thread_id: &str,
        handoff: bool,
        context: &langgraph::Context,
    ) -> Execution {
        let messages = &state.messages;
        let effective = Summarization::effective_messages(state);
        let tokens_before = langchain_core::messages::count_tokens_approximately(&effective);
        let prior = Summarization::event_cutoff(state);
        let kept = messages.len().saturating_sub(prior);
        let unchanged = |status, error| Execution {
            result: unchanged_offload_result(status, kept, tokens_before, error),
            update: BTreeMap::new(),
        };
        if messages.is_empty() {
            return Execution {
                result: unchanged_offload_result(OffloadStatus::Empty, 0, 0, None),
                update: BTreeMap::new(),
            };
        }
        if let Some((status, error)) = self.run_hooks(context).await {
            return unchanged(status, Some(error));
        }
        let plan = match crate::cost_tracking::with_thread_scope(
            thread_id,
            self.compaction.plan_forced_compaction(state, handoff),
        )
        .await
        {
            Ok(Some(plan)) => plan,
            Ok(None) => return unchanged(OffloadStatus::Noop, None),
            Err(error) => {
                tracing::error!("forced /offload compaction failed: {error}");
                return unchanged(
                    OffloadStatus::Failed,
                    Some(format!("Compaction failed: {}: {error}", python_error_name(&error))),
                );
            }
        };
        let run = deepagents::backends::Run { state, context };
        let ephemeral = (self.ephemeral)();
        if handoff {
            // Python's `_commit_handoff`: the transcript under the source
            // thread's handoff prefix, without compacting the source.
            let session =
                format!("{}{}", crate::offload::handoff_archive_prefix(thread_id), plan.session_id);
            let (path, _) =
                self.compaction.write_history(&plan.archive_messages, &session, true, run).await;
            let mut result =
                unchanged_offload_result(OffloadStatus::Summarized, kept, tokens_before, None);
            result.archive_ephemeral = ephemeral;
            match path {
                Some(path) => {
                    result.archive_path = Some(path);
                    result.summary = Some(plan.summary.clone());
                }
                None => {
                    tracing::error!("Cache handoff could not write its transcript");
                    result.status = OffloadStatus::Failed;
                    result.error = Some("The recovery transcript could not be saved.".into());
                }
            }
            return Execution { result, update: BTreeMap::new() };
        }
        let (path, _) = self
            .compaction
            .write_history(&plan.archive_messages, &plan.session_id, plan.created, run)
            .await;
        if path.is_none() {
            tracing::error!(
                "/offload compacted {} messages but the archive write failed; those messages \
                 are not recoverable from storage",
                plan.archive_messages.len()
            );
        }
        let event: SummarizationEvent = Summarization::forced_compaction_event(&plan, path.clone());
        let mut after = state.clone();
        let event_value = serde_json::to_value(&event).unwrap_or(Value::Null);
        after.data.insert(SUMMARIZATION_EVENT_KEY.into(), event_value.clone());
        let effective_after = Summarization::effective_messages(&after);
        let result = OffloadResult {
            status: OffloadStatus::Compacted,
            messages_offloaded: plan.state_cutoff.saturating_sub(prior),
            messages_kept: messages.len().saturating_sub(plan.state_cutoff),
            tokens_before,
            tokens_after: langchain_core::messages::count_tokens_approximately(&effective_after),
            archive_path: path,
            archive_ephemeral: ephemeral,
            error: None,
            summary: None,
        };
        let mut update = BTreeMap::new();
        update.insert(SUMMARIZATION_EVENT_KEY.to_owned(), event_value);
        update.insert(SUMMARIZATION_SESSION_ID_KEY.to_owned(), Value::String(plan.session_id));
        Execution { result, update }
    }

    /// Python's `_execute_offload` with the operation's commit: offloads
    /// the thread of `config` on `agent`. `handoff` summarizes every message
    /// for a new thread instead (Python's `/handoff` route).
    ///
    /// # Errors
    ///
    /// The detail Python's route answers with when nothing was committed
    /// (or, for a failed write, may have been).
    pub async fn run(
        self: &Arc<Self>,
        agent: &Agent,
        config: &RunConfig,
        thread_id: &str,
        handoff: bool,
    ) -> Result<OffloadResult, String> {
        let graph = agent.graph();
        let before = graph.get_state(config).await.map_err(|e| e.to_string())?;
        let (state, checkpoint) = match before {
            Some(snapshot) => {
                if !snapshot.next.is_empty() || !snapshot.interrupts.is_empty() {
                    return Err("Cannot offload a thread with pending graph work.".into());
                }
                (snapshot.state, Some(snapshot.checkpoint_id))
            }
            None => (AgentState::default(), None),
        };
        if state.messages.is_empty() {
            return Ok(unchanged_offload_result(OffloadStatus::Empty, 0, 0, None));
        }
        let Some(checkpoint) = checkpoint else {
            return Err("The thread has no checkpoint to offload.".into());
        };
        let execution = self.execute_in_run(&state, config, thread_id, handoff).await?;
        // Python's check that the thread did not advance while compacting.
        let current = graph.get_state(config).await.map_err(|e| e.to_string())?;
        if current.as_ref().map(|s| s.checkpoint_id.as_str()) != Some(checkpoint.as_str()) {
            tracing::warn!(
                "Discarding a completed offload for thread {thread_id}: the thread advanced past \
                 checkpoint {checkpoint} while compaction was running"
            );
            return Err(
                "The thread changed while offload was running; no state was committed.".into()
            );
        }
        let mut prepared =
            crate::cost_tracking::prepare_operation_cost(&state, thread_id, ("", ""));
        let mut update = execution.update;
        update.extend(prepared.update());
        if update.is_empty() {
            prepared.rollback();
            return Ok(execution.result);
        }
        let write = AgentUpdate { replace_data: update, ..AgentUpdate::default() };
        match graph.update_state(config, write, Some("model")).await {
            Ok(_) => {
                prepared.commit();
                Ok(execution.result)
            }
            Err(error) => {
                let advanced = graph
                    .get_state(config)
                    .await
                    .ok()
                    .map(|s| s.map(|s| s.checkpoint_id) != Some(checkpoint.clone()));
                match advanced {
                    Some(false) => {
                        tracing::warn!(
                            "Offload state write for thread {thread_id} failed with no thread \
                             advance: {error}"
                        );
                        prepared.rollback();
                        Err(error.to_string())
                    }
                    _ => {
                        prepared.commit();
                        Err("Offload compacted the conversation but could not confirm the state \
                             write. Run /context to check whether the conversation was compacted \
                             before offloading again."
                            .into())
                    }
                }
            }
        }
    }

    /// Runs [`execute`](Self::execute) in a one-step run of its own, which
    /// gives the hooks and the archive backend a run context.
    async fn execute_in_run(
        self: &Arc<Self>,
        state: &AgentState,
        config: &RunConfig,
        thread_id: &str,
        handoff: bool,
    ) -> Result<Execution, String> {
        let operation = Arc::clone(self);
        let state = Arc::new(state.clone());
        let thread = thread_id.to_owned();
        // An in-memory checkpointer of its own: the run is on the thread
        // (for the hooks' context) without writing the thread.
        let entry = Entrypoint::builder("dcode_offload")
            .checkpointer(Arc::new(langgraph::InMemorySaver::new()))
            .build(move |(): (), ctx: EntryContext| {
                let (operation, state, thread) =
                    (Arc::clone(&operation), Arc::clone(&state), thread.clone());
                async move { Ok(operation.execute(&state, &thread, handoff, ctx.context()).await) }
            })
            .map_err(|e| e.to_string())?;
        // A run of its own: the thread's id without its checkpoint.
        let output =
            entry.invoke((), &operation_config(config)).await.map_err(|e| e.to_string())?;
        output.state.ok_or_else(|| "The offload operation returned no result.".to_owned())
    }
}

/// The run settings of the operation's own run: the thread's, with its
/// context; the run has no checkpointer, so nothing of it is saved.
fn operation_config(config: &RunConfig) -> RunConfig {
    config.clone()
}

/// The Python exception class an error stands for, for messages.
fn python_error_name(error: &langchain::Error) -> &'static str {
    if let Some(kind) = error.model_error_kind() {
        return kind.python_name();
    }
    match error {
        langchain::Error::InvalidInput(_)
        | langchain::Error::Config(_)
        | langchain::Error::Value(_) => "ValueError",
        _ => "Exception",
    }
}

/// Whether a slot holds an operation.
pub fn slot_operation(slot: &OffloadSlot) -> Option<Arc<OffloadOperation>> {
    slot.lock().unwrap_or_else(PoisonError::into_inner).clone()
}

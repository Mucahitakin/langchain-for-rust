//! Python's `resume_state.py`: the per-checkpoint state restored when a
//! thread resumes, and the middleware that records context tokens.
//!
//! The channels are [`AgentState`] data keys with Python's exact names. The
//! TUI writes the accepted goal and rubric with the graph's `update_state`;
//! the `update_goal` tool writes `_goal_status`, `_goal_status_note` and
//! `_pending_goal_completion_note` from inside the graph.

use async_trait::async_trait;
use langchain::agents::middleware::{Hook, Hooks, Middleware};
use langchain::agents::{AgentState, StateSchema};
use langchain_core::{Message, Result};
use langgraph::Context;
use serde_json::Value;

/// Python's `GOAL_STATUS_VALUES`.
pub const GOAL_STATUS_VALUES: [&str; 4] = ["active", "paused", "blocked", "complete"];

/// Python's `INHERIT_RUBRIC_MODEL`: the grader follows the active main model.
pub const INHERIT_RUBRIC_MODEL: &str = "__dcode_inherit_rubric__";

/// `_goal_objective`.
pub const GOAL_OBJECTIVE_KEY: &str = "_goal_objective";
/// `_goal_status`.
pub const GOAL_STATUS_KEY: &str = "_goal_status";
/// `_goal_rubric`.
pub const GOAL_RUBRIC_KEY: &str = "_goal_rubric";
/// `_goal_status_note`.
pub const GOAL_STATUS_NOTE_KEY: &str = "_goal_status_note";
/// `_pending_goal_completion_note`.
pub const PENDING_GOAL_COMPLETION_NOTE_KEY: &str = "_pending_goal_completion_note";
/// `_sticky_rubric`.
pub const STICKY_RUBRIC_KEY: &str = "_sticky_rubric";
/// `_rubric_model_spec`.
pub const RUBRIC_MODEL_SPEC_KEY: &str = "_rubric_model_spec";
/// `rubric`, the public per-invocation rubric.
pub const RUBRIC_KEY: &str = "rubric";
/// `_pending_goal_objective`.
pub const PENDING_GOAL_OBJECTIVE_KEY: &str = "_pending_goal_objective";
/// `_pending_goal_rubric`.
pub const PENDING_GOAL_RUBRIC_KEY: &str = "_pending_goal_rubric";
/// `_pending_goal_kind`.
pub const PENDING_GOAL_KIND_KEY: &str = "_pending_goal_kind";
/// `_pending_goal_request_id`.
pub const PENDING_GOAL_REQUEST_ID_KEY: &str = "_pending_goal_request_id";
/// `_context_tokens`.
pub const CONTEXT_TOKENS_KEY: &str = "_context_tokens";

/// The keys of Python's `ResumeState` (with `GoalRubricChannels`), and
/// `_last_cache_params`, which Python's `ConfigurableModelMiddleware`
/// writes beside them.
pub const RESUME_STATE_KEYS: [&str; 20] = [
    GOAL_OBJECTIVE_KEY,
    GOAL_STATUS_KEY,
    GOAL_RUBRIC_KEY,
    GOAL_STATUS_NOTE_KEY,
    PENDING_GOAL_COMPLETION_NOTE_KEY,
    STICKY_RUBRIC_KEY,
    RUBRIC_MODEL_SPEC_KEY,
    CONTEXT_TOKENS_KEY,
    "_model_spec",
    "_model_params",
    "_last_model_request_at",
    "_last_cache_model_spec",
    "_last_cache_endpoint",
    "_last_cache_write",
    "_last_cache_use",
    "_last_cache_params",
    PENDING_GOAL_OBJECTIVE_KEY,
    PENDING_GOAL_RUBRIC_KEY,
    PENDING_GOAL_KIND_KEY,
    PENDING_GOAL_REQUEST_ID_KEY,
];

/// Python's `coerce_model_spec`.
pub fn coerce_model_spec(value: Option<&Value>) -> Option<String> {
    let value = value?.as_str()?.trim();
    (!value.is_empty()).then(|| value.to_owned())
}

/// Python's `coerce_goal_proposal_kind`: `create` or `amend`.
pub fn coerce_goal_proposal_kind(value: Option<&Value>) -> Option<&'static str> {
    match value?.as_str()? {
        "create" => Some("create"),
        "amend" => Some("amend"),
        _ => None,
    }
}

/// Python's `coerce_goal_status`.
pub fn coerce_goal_status(value: Option<&Value>) -> Option<&'static str> {
    let value = value?.as_str()?;
    GOAL_STATUS_VALUES.into_iter().find(|status| *status == value)
}

/// Python's `_extract_context_tokens`.
fn extract_context_tokens(message: &Message) -> Option<u64> {
    let Message::Ai(ai) = message else {
        return None;
    };
    let usage = ai.usage.as_ref()?;
    let (input, output) = (usage.input_tokens, usage.output_tokens);
    if input != 0 || output != 0 {
        return Some(input + output);
    }
    (usage.total_tokens != 0).then_some(usage.total_tokens)
}

/// Python's `ResumeStateMiddleware`: records the latest context tokens.
#[derive(Debug, Default, Clone, Copy)]
pub struct ResumeStateMiddleware;

#[async_trait]
impl Middleware for ResumeStateMiddleware {
    fn name(&self) -> String {
        "ResumeStateMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE.with_after_model()
    }

    /// Python's `ResumeState`: every key is a private channel of its own,
    /// so the TUI's `update_state` and the goal tools can write them.
    fn state_schema(&self) -> Result<Option<StateSchema>> {
        let properties: serde_json::Map<String, Value> = RESUME_STATE_KEYS
            .iter()
            .map(|key| ((*key).to_owned(), serde_json::json!({})))
            .collect();
        let schema = serde_json::json!({"type": "object", "properties": properties});
        let schema = RESUME_STATE_KEYS
            .iter()
            .fold(StateSchema::from_json_schema(schema)?, |schema, key| schema.private(key));
        Ok(Some(schema))
    }

    async fn after_model(&self, state: &AgentState, _context: &Context) -> Result<Hook> {
        let mut hook = Hook::default();
        if let Some(message) = state.messages.iter().rev().find(|m| matches!(m, Message::Ai(_)))
            && let Some(tokens) = extract_context_tokens(message)
        {
            hook.update.replace_data.insert(CONTEXT_TOKENS_KEY.into(), Value::from(tokens));
        }
        Ok(hook)
    }
}

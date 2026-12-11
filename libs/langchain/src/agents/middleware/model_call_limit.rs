//! Limiting how often the model is called.

use async_trait::async_trait;
use langchain_core::{Error, Result};
use langgraph::Context;
use serde_json::{Value, json};

use super::{Hook, Jump, Middleware};
use crate::agents::{AgentState, AgentUpdate, StateSchema};

/// State key of the model calls in the thread, Python's
/// `thread_model_call_count` (private).
pub const THREAD_MODEL_CALL_COUNT_KEY: &str = "thread_model_call_count";
/// State key of the model calls in the run, Python's `run_model_call_count`
/// (private and untracked: a run starts without it).
pub const RUN_MODEL_CALL_COUNT_KEY: &str = "run_model_call_count";

/// Stops a run before a model call over a limit, Python's
/// `ModelCallLimitMiddleware`: it counts the calls in the state fields
/// [`THREAD_MODEL_CALL_COUNT_KEY`] and [`RUN_MODEL_CALL_COUNT_KEY`].
#[derive(Debug, Clone, Default)]
pub struct ModelCallLimit {
    /// Most calls per user input.
    pub per_run: Option<u64>,
    /// Most calls in the whole conversation.
    pub per_thread: Option<u64>,
    /// Fail with [`Error::LimitExceeded`] instead of ending the run quietly
    /// with [`Finish::Stopped`](crate::agents::Finish::Stopped).
    pub error: bool,
}

#[async_trait]
impl Middleware for ModelCallLimit {
    fn name(&self) -> String {
        "ModelCallLimitMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE.with_before_model().with_after_model()
    }

    fn can_jump_to(&self, _: super::HookKind) -> Vec<Jump> {
        // Python's `@hook_config(can_jump_to=["end"])`.
        vec![Jump::End]
    }

    fn state_schema(&self) -> Result<Option<StateSchema>> {
        let schema = json!({
            "type": "object",
            "properties": {
                THREAD_MODEL_CALL_COUNT_KEY: {"type": "integer"},
                RUN_MODEL_CALL_COUNT_KEY: {"type": "integer"},
            },
        });
        Ok(Some(
            StateSchema::from_json_schema(schema)?
                .private(THREAD_MODEL_CALL_COUNT_KEY)
                .private(RUN_MODEL_CALL_COUNT_KEY)
                .untracked(RUN_MODEL_CALL_COUNT_KEY),
        ))
    }

    async fn before_model(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        let over = |limit: Option<u64>, used: u64| limit.is_some_and(|max| used >= max);
        if !over(self.per_run, count(state, RUN_MODEL_CALL_COUNT_KEY))
            && !over(self.per_thread, count(state, THREAD_MODEL_CALL_COUNT_KEY))
        {
            return Ok(Hook::default());
        }
        if self.error {
            return Err(Error::LimitExceeded("the model call limit was reached".into()));
        }
        Ok(Hook { jump: Some(Jump::End), ..Hook::default() })
    }

    /// Python's `after_model`: counts the call.
    async fn after_model(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        let update = AgentUpdate::default()
            .set(THREAD_MODEL_CALL_COUNT_KEY, count(state, THREAD_MODEL_CALL_COUNT_KEY) + 1)?
            .set(RUN_MODEL_CALL_COUNT_KEY, count(state, RUN_MODEL_CALL_COUNT_KEY) + 1)?;
        Ok(Hook::from(update))
    }
}

/// A count kept in the state, 0 if missing.
fn count(state: &AgentState, key: &str) -> u64 {
    state.data.get(key).and_then(Value::as_u64).unwrap_or(0)
}

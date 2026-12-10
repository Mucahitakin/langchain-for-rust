//! Limiting how often the model is called.

use async_trait::async_trait;
use langchain_core::{Error, Result};
use langgraph::Context;

use super::{Hook, Jump, Middleware};
use crate::agents::AgentState;

/// Stops a run before a model call over a limit.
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

    async fn before_model(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        let over = |limit: Option<u64>, used: u64| limit.is_some_and(|max| used >= max);
        if !over(self.per_run, state.run.model_calls)
            && !over(self.per_thread, state.thread.model_calls)
        {
            return Ok(Hook::default());
        }
        if self.error {
            return Err(Error::LimitExceeded("the model call limit was reached".into()));
        }
        Ok(Hook { jump: Some(Jump::End), ..Hook::default() })
    }
}

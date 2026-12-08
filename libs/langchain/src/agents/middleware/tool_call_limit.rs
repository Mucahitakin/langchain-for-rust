//! Limiting how often tools run.

use std::collections::BTreeMap;

use async_trait::async_trait;
use langchain_core::Result;
use langgraph::Context;

use super::{Hook, Middleware};
use crate::agents::{AgentState, Counters};

/// Denies tool calls over a limit. The model is told and can go on without them.
#[derive(Debug, Clone, Default)]
pub struct ToolCallLimit {
    /// Limits only this tool; otherwise all tools together.
    pub tool: Option<String>,
    /// Most calls per user input.
    pub per_run: Option<u64>,
    /// Most calls in the whole conversation.
    pub per_thread: Option<u64>,
}

#[async_trait]
impl Middleware for ToolCallLimit {
    fn name(&self) -> String {
        match &self.tool {
            Some(tool) => format!("ToolCallLimitMiddleware[{tool}]"),
            None => "ToolCallLimitMiddleware".into(),
        }
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE.with_after_model()
    }

    async fn after_model(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        let applies = |name: &str| self.tool.as_deref().is_none_or(|tool| tool == name);
        let left = |limit: Option<u64>, counters: &Counters| {
            let used = counters.tool_calls.iter().filter(|(name, _)| applies(name));
            limit.map_or(u64::MAX, |max| max.saturating_sub(used.map(|(_, n)| n).sum()))
        };
        let left = left(self.per_run, &state.run).min(left(self.per_thread, &state.thread));
        let calls = state.last_reply().into_iter().flat_map(|reply| reply.tool_calls());
        let over = calls
            .filter(|call| applies(&call.name))
            .skip(usize::try_from(left).unwrap_or(usize::MAX));
        let deny: BTreeMap<_, _> = over
            .map(|call| (call.id.clone(), "the limit for this tool was reached".to_owned()))
            .collect();
        Ok(Hook { deny, ..Hook::default() })
    }
}

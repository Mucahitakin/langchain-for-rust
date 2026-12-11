//! Limiting how often tools run, LangChain's `ToolCallLimitMiddleware`.

use async_trait::async_trait;
use langchain_core::{AiMessage, Error, Message, Result, ToolMessage};
use langgraph::Context;

use serde_json::{Value, json};

use super::{Hook, Jump, Middleware};
use crate::agents::{AgentState, AgentUpdate, StateSchema};

/// What happens to calls over the limit, LangChain's `exit_behavior`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ExitBehavior {
    /// `'continue'`, the default: calls over the limit are answered with an
    /// error the model sees, the others run, and the model goes on.
    #[default]
    Continue,
    /// `'error'`: the run fails with [`Error::LimitExceeded`].
    Error,
    /// `'end'`: no call of the reply runs; each gets an error result, and the
    /// run ends with an AI message saying which limit was reached.
    End,
}

/// State key of the calls counted in the whole conversation, Python's
/// `thread_tool_call_count`: by limited tool, `"__all__"` for all tools.
pub const THREAD_COUNT_KEY: &str = "thread_tool_call_count";

/// State key of the calls counted since the last user input, Python's
/// `run_tool_call_count`, which is cleared when a run starts.
pub const RUN_COUNT_KEY: &str = "run_tool_call_count";

/// Denies tool calls over a limit, LangChain's `ToolCallLimitMiddleware`.
///
/// As in Python, calls are counted when the model makes them, in the private
/// state fields [`THREAD_COUNT_KEY`] and [`RUN_COUNT_KEY`]: per thread, the
/// calls let through; per run (since the last user input), every call the
/// model attempted, blocked ones included.
#[derive(Debug, Clone, Default)]
pub struct ToolCallLimit {
    /// Limits only this tool; otherwise all tools together.
    pub tool: Option<String>,
    /// Most calls per user input, `run_limit`.
    pub per_run: Option<u64>,
    /// Most calls in the whole conversation, `thread_limit`.
    pub per_thread: Option<u64>,
    /// What happens to calls over the limit.
    pub exit_behavior: ExitBehavior,
}

impl ToolCallLimit {
    /// Python's checks in `__init__`, with its texts. The builder runs them,
    /// so an agent with impossible limits is not built.
    pub fn validate(&self) -> Result<()> {
        if self.per_run.is_none() && self.per_thread.is_none() {
            return Err(Error::Config(
                "At least one limit must be specified (thread_limit or run_limit)".into(),
            ));
        }
        if let (Some(run), Some(thread)) = (self.per_run, self.per_thread)
            && run > thread
        {
            return Err(Error::Config(format!(
                "run_limit ({run}) cannot exceed thread_limit ({thread}). The run limit should be less than or equal to the thread limit."
            )));
        }
        Ok(())
    }

    /// Python's `_build_final_ai_message_content`.
    fn final_message(&self, thread_count: u64, run_count: u64) -> String {
        let tool = match &self.tool {
            Some(tool) => format!("'{tool}' tool"),
            None => "Tool".to_owned(),
        };
        let mut exceeded = Vec::new();
        if let Some(limit) = self.per_thread.filter(|limit| thread_count > *limit) {
            exceeded.push(format!("thread limit exceeded ({thread_count}/{limit} calls)"));
        }
        if let Some(limit) = self.per_run.filter(|limit| run_count > *limit) {
            exceeded.push(format!("run limit exceeded ({run_count}/{limit} calls)"));
        }
        format!("{tool} call limit reached: {}.", exceeded.join(" and "))
    }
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

    fn can_jump_to(&self, _: super::HookKind) -> Vec<Jump> {
        // Python's `@hook_config(can_jump_to=["end"])`.
        vec![Jump::End]
    }

    fn state_schema(&self) -> Result<Option<StateSchema>> {
        // Asked for when the agent is built: Python checks the limits in the
        // constructor.
        self.validate()?;
        let counts = json!({"type": "object", "additionalProperties": {"type": "integer"}});
        let schema = json!({
            "type": "object",
            "properties": {THREAD_COUNT_KEY: counts, RUN_COUNT_KEY: counts},
        });
        Ok(Some(
            StateSchema::from_json_schema(schema)?
                .private(THREAD_COUNT_KEY)
                .private(RUN_COUNT_KEY)
                .untracked(RUN_COUNT_KEY),
        ))
    }

    async fn after_model(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        self.validate()?;
        let Some(reply) = state.last_reply() else { return Ok(Hook::default()) };
        let calls: Vec<_> = reply.tool_calls().collect();
        if calls.is_empty() {
            return Ok(Hook::default());
        }
        let key = self.tool.clone().unwrap_or_else(|| "__all__".to_owned());
        let count = |field: &str| {
            state.data.get(field).and_then(|counts| counts.get(&key)).and_then(Value::as_u64)
        };
        let current_thread = count(THREAD_COUNT_KEY).unwrap_or(0);
        let current_run = count(RUN_COUNT_KEY).unwrap_or(0);
        // Python's `_separate_tool_calls`.
        let exceeds = |thread: u64, run: u64| {
            self.per_thread.is_some_and(|limit| thread + 1 > limit)
                || self.per_run.is_some_and(|limit| run + 1 > limit)
        };
        let (mut thread, mut run) = (current_thread, current_run);
        let (mut allowed, mut blocked) = (0_u64, Vec::new());
        for call in &calls {
            if self.tool.as_deref().is_some_and(|tool| tool != call.name) {
                continue;
            }
            if exceeds(thread, run) {
                blocked.push(*call);
            } else {
                allowed += 1;
                thread += 1;
                run += 1;
            }
        }
        let blocked_count = u64::try_from(blocked.len()).unwrap_or(u64::MAX);
        // Blocked calls count for the run, which attempted them, not the thread.
        let run = run + blocked_count;
        // Python writes the whole maps: `{**counts, count_key: n}`.
        let with = |field: &str, n: u64| {
            let mut counts =
                state.data.get(field).and_then(Value::as_object).cloned().unwrap_or_default();
            counts.insert(key.clone(), json!(n));
            Value::Object(counts)
        };
        let counts = |thread: u64| -> AgentUpdate {
            AgentUpdate::default()
                .with_data(THREAD_COUNT_KEY, with(THREAD_COUNT_KEY, thread))
                .with_data(RUN_COUNT_KEY, with(RUN_COUNT_KEY, run))
        };
        if blocked.is_empty() {
            if allowed > 0 {
                return Ok(Hook::from(counts(thread)));
            }
            return Ok(Hook::default());
        }
        let hypothetical_thread = thread + blocked_count;
        if self.exit_behavior == ExitBehavior::Error {
            return Err(Error::LimitExceeded(self.final_message(hypothetical_thread, run)));
        }
        let content = match &self.tool {
            Some(tool) => format!("Tool call limit exceeded. Do not call '{tool}' again."),
            None => "Tool call limit exceeded. Do not make additional tool calls.".to_owned(),
        };
        let failed = |id: &str, name: &str, text: &str| {
            Message::Tool(ToolMessage { is_error: true, ..ToolMessage::new(id, name, text) })
        };
        let mut messages: Vec<Message> =
            blocked.iter().map(|call| failed(&call.id, &call.name, &content)).collect();
        if self.exit_behavior == ExitBehavior::End {
            let pending =
                calls.iter().filter(|call| !blocked.iter().any(|blocked| blocked.id == call.id));
            messages.extend(pending.map(|call| {
                failed(
                    &call.id,
                    &call.name,
                    "Execution stopped before this tool call could run because another tool call in the same batch exceeded the limit.",
                )
            }));
            messages
                .push(Message::Ai(AiMessage::new(self.final_message(hypothetical_thread, run))));
            // No call runs after the jump, so this batch does not count for
            // the thread.
            let mut update = counts(current_thread);
            update.messages = messages;
            return Ok(Hook { update, jump: Some(Jump::End), ..Hook::default() });
        }
        let mut update = counts(thread);
        update.messages = messages;
        Ok(Hook::from(update))
    }
}

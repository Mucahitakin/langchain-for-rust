//! Python's `goal_tools.py`: the agent's `update_goal` tool and the
//! middleware that keeps the goal-state notice current at every model call.

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use langchain::agents::middleware::{Hook, Hooks, Middleware, ModelRequest, NextModel};
use langchain::agents::{AgentState, AgentTool, AgentUpdate, ToolOutput, ToolRuntime};
use langchain_core::tools::ToolDefinition;
use langchain_core::{AiMessage, Message, Result};
use langgraph::Context;
use serde_json::{Value, json};

use super::notice::{
    anchor_summarization_event, build_goal_state_notice, goal_notice_size_error,
    goal_state_fingerprint, goal_state_notice_info, has_goal_or_rubric_state,
    is_oversized_goal_state_message, latest_goal_state_message_index, latest_goal_state_notice,
    latest_human_is_unsaved_goal_continuation, log_malformed_summarization_event,
    superseded_goal_state_placeholder, validated_summarization_cutoff,
};
use super::resume::{
    GOAL_OBJECTIVE_KEY, GOAL_STATUS_KEY, GOAL_STATUS_NOTE_KEY, PENDING_GOAL_COMPLETION_NOTE_KEY,
    RUBRIC_KEY, coerce_goal_status,
};
use crate::rubric::limits::{GOAL_STATUS_NOTE_CHAR_LIMIT, validate_goal_status_note};

/// Python's `GOAL_TOOL_NAMES`.
pub const GOAL_TOOL_NAMES: [&str; 1] = ["update_goal"];

/// `_summarization_event`.
const SUMMARIZATION_EVENT_KEY: &str = "_summarization_event";
/// `_fork_notice_rubric`.
const FORK_NOTICE_RUBRIC_KEY: &str = "_fork_notice_rubric";

/// The `update_goal` description, Python's docstring.
pub const UPDATE_GOAL_DESCRIPTION: &str =
    "Update a goal only when the latest state notice says it is actionable.

Read the current objective and any acceptance criteria from the latest
goal/rubric state notice in context, or — right after a goal whose save
failed — from the objective and criteria quoted in the accompanying
goal continuation message. There is no read tool for them. Use
`blocked` when you cannot proceed without user input. Goals complete
automatically after a satisfied goal-backed grading turn, so
`complete` is optional and only stages its evidence for that result.
Do not create, pause, resume, clear, or replace goals — those are
user-controlled.

Returns:
    Command that updates goal status and returns a tool message.";

/// Python's `_goal_state_notice_for`: a new notice when the latest one is
/// missing, stale, or before the summarization cut.
fn goal_state_notice_for(
    state: &BTreeMap<String, Value>,
    messages: &[Message],
    candidate: Option<usize>,
    cutoff: usize,
) -> Option<Message> {
    if latest_human_is_unsaved_goal_continuation(messages) {
        return None;
    }
    let Some(candidate) = candidate else {
        return has_goal_or_rubric_state(state).then(|| build_goal_state_notice(state, None, None));
    };
    let current = messages.get(candidate).and_then(goal_state_notice_info).is_some_and(|info| {
        info.state_fingerprint == goal_state_fingerprint(state) && candidate >= cutoff
    });
    (!current).then(|| build_goal_state_notice(state, None, None))
}

/// Python's `_update_goal_command`.
pub fn update_goal_command(
    status: &str,
    note: &str,
    state: &BTreeMap<String, Value>,
) -> (String, AgentUpdate) {
    let reply = |text: String| (text, AgentUpdate::default());
    let objective = state.get(GOAL_OBJECTIVE_KEY).and_then(Value::as_str).unwrap_or_default();
    if objective.is_empty() {
        return reply("No active goal is set.".into());
    }
    if let Some(error) = goal_notice_size_error(state, None) {
        return reply(format!(
            "Saved goal/rubric state is too large to use, so its status cannot be updated. Ask \
             the user to clear and recreate the goal. Validation detail: {error}"
        ));
    }
    let goal_status = coerce_goal_status(state.get(GOAL_STATUS_KEY)).unwrap_or("active");
    if goal_status == "paused" {
        return reply(
            "The goal is paused. The user must run `/goal resume` before its status can be \
             updated."
                .into(),
        );
    }
    if goal_status == "complete" {
        return reply("The goal is already complete and cannot be updated.".into());
    }
    let clean_note = note.trim();
    if clean_note.is_empty() {
        return reply(format!("Provide a note with evidence before marking the goal {status}."));
    }
    if let Err(error) = validate_goal_status_note(clean_note, false) {
        return reply(error.to_string());
    }
    let mut update = AgentUpdate::default();
    if status == "complete" {
        update
            .replace_data
            .insert(PENDING_GOAL_COMPLETION_NOTE_KEY.into(), Value::from(clean_note));
        return (
            "Goal completion requested. It will be recorded if the accepted rubric is satisfied."
                .into(),
            update,
        );
    }
    update.replace_data.insert(GOAL_STATUS_KEY.into(), Value::from(status));
    update.replace_data.insert(GOAL_STATUS_NOTE_KEY.into(), Value::from(clean_note));
    update.replace_data.insert(PENDING_GOAL_COMPLETION_NOTE_KEY.into(), Value::Null);
    (format!("Goal marked {status}. {clean_note}"), update)
}

/// The `update_goal` tool.
#[derive(Debug)]
pub struct UpdateGoalTool {
    definition: ToolDefinition,
}

impl Default for UpdateGoalTool {
    fn default() -> Self {
        Self {
            definition: ToolDefinition {
                name: "update_goal".into(),
                description: UPDATE_GOAL_DESCRIPTION.into(),
                parameters: json!({
                    "properties": {
                        "status": {
                            "description": "`complete` to attach completion evidence, or `blocked` when you are stuck and need the user.",
                            "enum": ["complete", "blocked"],
                            "type": "string"
                        },
                        "note": {
                            "description": "Evidence the criteria are satisfied, or the specific blocker. Required when calling this tool.",
                            "maxLength": GOAL_STATUS_NOTE_CHAR_LIMIT,
                            "type": "string"
                        }
                    },
                    "required": ["status", "note"],
                    "type": "object"
                }),
            },
        }
    }
}

#[async_trait]
impl AgentTool for UpdateGoalTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value, runtime: ToolRuntime) -> Result<ToolOutput> {
        let status = args.get("status").and_then(Value::as_str).unwrap_or_default();
        let note = args.get("note").and_then(Value::as_str).unwrap_or_default();
        let (content, update) = update_goal_command(status, note, &runtime.state.data);
        Ok(ToolOutput::from(content).with_update(update))
    }
}

/// Python's `GoalToolsMiddleware` (and, with [`fork`](Self::fork),
/// `ForkGoalToolsMiddleware`).
#[derive(Debug, Clone)]
pub struct GoalToolsMiddleware {
    tool: Arc<UpdateGoalTool>,
    fork: bool,
}

impl Default for GoalToolsMiddleware {
    fn default() -> Self {
        Self { tool: Arc::new(UpdateGoalTool::default()), fork: false }
    }
}

impl GoalToolsMiddleware {
    /// The fork variant: notices use the rubric frozen in
    /// `_fork_notice_rubric` instead of the live one.
    pub fn fork() -> Self {
        Self { fork: true, ..Self::default() }
    }

    /// Python's `ForkGoalToolsMiddleware._notice_values`.
    fn notice_values(&self, data: &BTreeMap<String, Value>) -> BTreeMap<String, Value> {
        let mut values = data.clone();
        if self.fork {
            let rubric = data.get(FORK_NOTICE_RUBRIC_KEY).cloned().unwrap_or(Value::Null);
            values.insert(RUBRIC_KEY.into(), rubric);
        }
        values
    }

    /// Python's `_notice_update`.
    fn notice_update(values: &BTreeMap<String, Value>, messages: &[Message]) -> AgentUpdate {
        let event = anchor_summarization_event(values.get(SUMMARIZATION_EVENT_KEY), messages);
        let event = event.filter(|e| !e.is_null());
        let cutoff = validated_summarization_cutoff(event.as_ref(), Some(messages.len()));
        let malformed = event.is_some() && cutoff.is_none();
        let notice = goal_state_notice_for(
            values,
            messages,
            latest_goal_state_message_index(messages),
            if malformed { messages.len() } else { cutoff.unwrap_or(0) },
        );
        let mut update = AgentUpdate::default();
        if malformed {
            log_malformed_summarization_event(event.as_ref(), messages.len());
            update.replace_data.insert(SUMMARIZATION_EVENT_KEY.into(), Value::Null);
        }
        if let Some(notice) = notice {
            update.messages.push(notice);
        }
        if let Some(error) = goal_notice_size_error(values, None)
            && values.get(RUBRIC_KEY).is_some_and(|v| !v.is_null())
        {
            tracing::warn!(
                "Goal/rubric state exceeds the notice budget; clearing the per-invocation rubric \
                 so this turn is not graded: {error}"
            );
            update.replace_data.insert(RUBRIC_KEY.into(), Value::Null);
        }
        update
    }

    /// Python's `_boundary_update`.
    fn boundary_update(&self, state: &AgentState) -> AgentUpdate {
        if self.fork {
            return Self::notice_update(&self.notice_values(&state.data), &state.messages);
        }
        let mut update = Self::notice_update(&state.data, &state.messages);
        let rubric = if goal_notice_size_error(&state.data, None).is_some() {
            Value::Null
        } else {
            state.data.get(RUBRIC_KEY).cloned().unwrap_or(Value::Null)
        };
        if state.data.get(FORK_NOTICE_RUBRIC_KEY).cloned().unwrap_or(Value::Null) != rubric {
            update.replace_data.insert(FORK_NOTICE_RUBRIC_KEY.into(), rubric);
        }
        update
    }

    /// Python's `_request_with_goal_notice`.
    fn request_with_goal_notice(&self, mut request: ModelRequest) -> ModelRequest {
        let raw_event = request.state.data.get(SUMMARIZATION_EVENT_KEY).cloned();
        let raw_event = raw_event.filter(|e| !e.is_null());
        let messages = request.chat.messages.clone();
        let event = anchor_summarization_event(raw_event.as_ref(), &messages);
        if event != raw_event
            && let Some(anchored) = &event
        {
            let mut state = (*request.state).clone();
            state.data.insert(SUMMARIZATION_EVENT_KEY.into(), anchored.clone());
            request.state = Arc::new(state);
        }
        let cutoff = validated_summarization_cutoff(event.as_ref(), Some(messages.len()));
        let malformed = event.is_some() && cutoff.is_none();
        if malformed {
            log_malformed_summarization_event(event.as_ref(), messages.len());
            let mut state = (*request.state).clone();
            state.data.insert(SUMMARIZATION_EVENT_KEY.into(), Value::Null);
            request.state = Arc::new(state);
        }
        let candidate = latest_goal_state_message_index(&messages);
        let values = self.notice_values(&request.state.data);
        let notice = goal_state_notice_for(
            &values,
            &messages,
            candidate,
            if malformed { messages.len() } else { cutoff.unwrap_or(0) },
        );
        if candidate.is_none() {
            if let Some(notice) = notice {
                request.chat.messages.push(notice);
            }
            return request;
        }
        let preserved = if notice.is_none() {
            latest_goal_state_notice(&messages).map(|(index, _)| index)
        } else {
            None
        };
        let mut changed = false;
        let mut projected: Vec<Message> = messages
            .iter()
            .enumerate()
            .map(|(index, message)| {
                if Some(index) != preserved && is_oversized_goal_state_message(message) {
                    changed = true;
                    superseded_goal_state_placeholder(message)
                } else {
                    message.clone()
                }
            })
            .collect();
        if let Some(notice) = notice {
            projected.push(notice);
            changed = true;
        }
        if changed {
            request.chat.messages = projected;
        }
        request
    }
}

#[async_trait]
impl Middleware for GoalToolsMiddleware {
    fn name(&self) -> String {
        "GoalToolsMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE.with_before_model()
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        Ok(vec![Arc::clone(&self.tool) as Arc<dyn AgentTool>])
    }

    async fn before_model(&self, state: &AgentState, _context: &Context) -> Result<Hook> {
        Ok(Hook { update: self.boundary_update(state), ..Hook::default() })
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        next.run(self.request_with_goal_notice(request)).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn update_goal_follows_python() {
        let mut state = BTreeMap::new();
        assert_eq!(update_goal_command("blocked", "x", &state).0, "No active goal is set.");
        state.insert(GOAL_OBJECTIVE_KEY.to_owned(), Value::from("ship"));
        assert_eq!(
            update_goal_command("blocked", "  ", &state).0,
            "Provide a note with evidence before marking the goal blocked."
        );
        let (text, update) = update_goal_command("blocked", " need key ", &state);
        assert_eq!(text, "Goal marked blocked. need key");
        assert_eq!(update.replace_data.get(GOAL_STATUS_KEY), Some(&Value::from("blocked")));
        state.insert(GOAL_STATUS_KEY.to_owned(), Value::from("paused"));
        assert!(
            update_goal_command("complete", "done", &state).0.starts_with("The goal is paused.")
        );
    }

    #[test]
    fn boundary_adds_one_notice() {
        let mut state = AgentState::default();
        state.messages.push(Message::human("hi"));
        state.data.insert(GOAL_OBJECTIVE_KEY.to_owned(), Value::from("ship"));
        let middleware = GoalToolsMiddleware::default();
        let update = middleware.boundary_update(&state);
        assert_eq!(update.messages.len(), 1);
        state.messages.extend(update.messages);
        assert!(middleware.boundary_update(&state).messages.is_empty());
    }
}

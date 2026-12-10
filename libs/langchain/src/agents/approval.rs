//! Approving sensitive tool calls: code that approves them, and the wire
//! format of approval by a person, Python's `HumanInTheLoopMiddleware`
//! (see [`HumanInTheLoop`](super::middleware::HumanInTheLoop)).

use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::{Result, ToolCall};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Decision of a [`ToolApprover`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Approval {
    /// Run it.
    Allow,
    /// Do not run it; the model is told why.
    Deny(String),
}

/// Decides about calls to tools that require approval.
#[async_trait]
pub trait ToolApprover: Send + Sync {
    /// Inspects the name and arguments of a call. An error ends the run.
    async fn review(&self, call: &ToolCall) -> Result<Approval>;
}

/// An action with a name and arguments, Python's `Action`: what a reviewer
/// runs instead with an [`Decision::Edit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Action {
    /// The name of the tool, Python's `name`.
    pub name: String,
    /// Its arguments, Python's `args`.
    pub args: Value,
}

/// A tool call to review, Python's `ActionRequest`. Everything here but the
/// description was written by the model, so display it as plain text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionRequest {
    /// The name of the tool.
    pub name: String,
    /// Its arguments.
    pub args: Value,
    /// Text shown to the reviewer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// What a reviewer may decide about an [`ActionRequest`], Python's
/// `ReviewConfig`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReviewConfig {
    /// The name of the tool.
    pub action_name: String,
    /// Decisions accepted for this call; others fail the run.
    pub allowed_decisions: Vec<DecisionKind>,
    /// Unused, as in Python: the middleware does not set it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args_schema: Option<Value>,
}

/// Value of the interrupt asking about the calls of one model reply in
/// [`InterruptMode::Batched`], Python's `HITLRequest`: the calls that need
/// review and, at the same positions, what may be decided about them.
/// Answer it with [`Agent::decide`](super::Agent::decide), which sends a
/// [`HitlResponse`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HitlRequest {
    /// The calls to review, Python's `action_requests`.
    pub action_requests: Vec<ActionRequest>,
    /// What may be decided about each, Python's `review_configs`.
    pub review_configs: Vec<ReviewConfig>,
}

/// Answer to a [`HitlRequest`], Python's `HITLResponse`: one decision per
/// call, in the order of its `action_requests`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HitlResponse {
    /// The decisions.
    pub decisions: Vec<Decision>,
}

/// Value of the interrupt asking about one tool call in
/// [`InterruptMode::PerCall`], Python's `ToolApprovalRequest`, serialized
/// with `"type": "tool_approval"`. Answer it with one [`Decision`] through
/// [`Agent::decide_each`](super::Agent::decide_each).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename = "tool_approval")]
pub struct ToolApprovalRequest {
    /// Identifier of the model's tool call.
    pub tool_call_id: String,
    /// The name of the tool, as the model requested it.
    pub name: String,
    /// Its arguments, as the model requested them.
    pub args: Value,
    /// Text shown to the reviewer.
    pub description: String,
}

/// Kind of a [`Decision`], Python's `DecisionType`, for limiting what a
/// reviewer may do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecisionKind {
    /// [`Decision::Approve`].
    Approve,
    /// [`Decision::Edit`].
    Edit,
    /// [`Decision::Reject`].
    Reject,
    /// [`Decision::Respond`].
    Respond,
}

impl DecisionKind {
    /// Every kind, in Python's order.
    pub fn all() -> Vec<Self> {
        vec![Self::Approve, Self::Edit, Self::Reject, Self::Respond]
    }

    /// Python's name: `"approve"`, `"edit"`, `"reject"`, or `"respond"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Approve => "approve",
            Self::Edit => "edit",
            Self::Reject => "reject",
            Self::Respond => "respond",
        }
    }

    /// The kind of a decision.
    pub fn of(decision: &Decision) -> Self {
        match decision {
            Decision::Approve => Self::Approve,
            Decision::Edit { .. } => Self::Edit,
            Decision::Reject { .. } => Self::Reject,
            Decision::Respond { .. } => Self::Respond,
        }
    }
}

/// A reviewer's answer about one tool call, Python's `Decision`; in JSON
/// `{"type": "approve"}`, `{"type": "edit", "edited_action": {"name": ...,
/// "args": ...}}`, `{"type": "reject", "message": ...}` (the message is
/// optional), or `{"type": "respond", "message": ...}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Decision {
    /// Run it as requested.
    Approve,
    /// Run this instead. The model's call stays in its message; the result
    /// tells the model what ran (see
    /// [`HumanInTheLoop::edit_notice`](super::middleware::HumanInTheLoop::edit_notice)).
    Edit {
        /// What runs.
        edited_action: Action,
    },
    /// Do not run it.
    Reject {
        /// The reviewer's reason, told to the model as the user's. Without
        /// one the model is told the tool did not run and not to retry it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        message: Option<String>,
    },
    /// Do not run it, and use this as its result, for tools whose real work
    /// is the person's answer.
    Respond {
        /// Shown to the model as the result.
        message: String,
    },
}

/// How approval through interrupts asks, Python's `interrupt_mode`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterruptMode {
    /// `"batched"`: one interrupt per model reply, a [`HitlRequest`] listing
    /// all its calls that need approval, answered with one decision per
    /// call, in order.
    #[default]
    Batched,
    /// `"per_call"`: one interrupt per call that needs approval, a
    /// [`ToolApprovalRequest`] raised when the call is about to run. Each is
    /// answered with one decision under its own interrupt identifier, see
    /// [`Agent::decide_each`]; calls answered earlier run while the others
    /// stay open.
    ///
    /// [`Agent::decide_each`]: super::Agent::decide_each
    PerCall,
}

/// Who approves calls that need it, when the agent itself gates them.
#[derive(Clone, Default)]
pub(crate) enum ApprovalMode {
    /// Nobody can approve.
    #[default]
    Deny,
    /// Code approves.
    Ask(Arc<dyn ToolApprover>),
    /// A person, through the agent's [`HumanInTheLoop`](super::middleware::HumanInTheLoop)
    /// middleware, which gates the calls itself.
    Interrupt(InterruptMode),
}

impl ApprovalMode {
    /// Whether the agent's own gate applies, rather than middleware.
    pub fn gates(&self) -> bool {
        !matches!(self, Self::Interrupt(_))
    }

    /// Whether to run each call, with the reason told to the model if not.
    pub async fn decide(&self, calls: &[&ToolCall]) -> Result<Vec<Approval>> {
        match self {
            Self::Deny | Self::Interrupt(_) => {
                let message = "this tool needs approval and nobody can give it".to_owned();
                Ok(vec![Approval::Deny(message); calls.len()])
            }
            Self::Ask(approver) => {
                let mut decisions = Vec::with_capacity(calls.len());
                for call in calls {
                    decisions.push(approver.review(call).await?);
                }
                Ok(decisions)
            }
        }
    }
}

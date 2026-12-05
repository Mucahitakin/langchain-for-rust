//! Approving sensitive tool calls.

use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::{Error, Result, ToolCall};
use langgraph::Context;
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

/// Question asked when approval happens through an interrupt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApprovalRequest {
    /// Calls waiting for a decision.
    pub approve: Vec<ApprovalCall>,
}

/// A call waiting for a decision. Everything here was written by the model, so
/// display it as plain text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApprovalCall {
    /// Identifier of the tool call.
    #[serde(default)]
    pub tool_call_id: String,
    /// Tool to run.
    pub name: String,
    /// Its arguments.
    pub args: Value,
    /// Decisions accepted for this call; others are refused.
    #[serde(default = "DecisionKind::all")]
    pub allowed_decisions: Vec<DecisionKind>,
}

/// Kind of a [`Decision`], for limiting what a reviewer may do.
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
    /// Every kind.
    pub fn all() -> Vec<Self> {
        vec![Self::Approve, Self::Edit, Self::Reject, Self::Respond]
    }

    fn of(decision: &Decision) -> Self {
        match decision {
            Decision::Approve => Self::Approve,
            Decision::Edit { .. } => Self::Edit,
            Decision::Reject { .. } => Self::Reject,
            Decision::Respond { .. } => Self::Respond,
        }
    }
}

/// Answer to one [`ApprovalCall`]. The answer to a request is a list with one
/// decision per call, in the same order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Decision {
    /// Run it as requested.
    Approve,
    /// Run it with other arguments.
    Edit {
        /// Replaces the arguments.
        args: Value,
    },
    /// Do not run it.
    Reject {
        /// Told to the model.
        #[serde(default)]
        message: String,
    },
    /// Do not run it, and use this as its result.
    Respond {
        /// Shown to the model as the result.
        message: String,
    },
}

/// How approval through interrupts asks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterruptMode {
    /// One interrupt per model reply, listing all its calls that need
    /// approval. It is answered with one decision per call, in order.
    #[default]
    Batched,
    /// One interrupt per call that needs approval, raised when the call is
    /// about to run. Each is answered with one decision (or a list of one)
    /// under its own interrupt identifier, see [`Agent::decide_each`]; calls
    /// answered earlier run while the others stay open.
    ///
    /// [`Agent::decide_each`]: super::Agent::decide_each
    PerCall,
}

#[derive(Clone, Default)]
pub(crate) enum ApprovalMode {
    /// Nobody can approve.
    #[default]
    Deny,
    Ask(Arc<dyn ToolApprover>),
    Interrupt(InterruptMode),
}

/// Answer to a per-call interrupt: one decision, or a list of one.
#[derive(Deserialize)]
#[serde(untagged)]
enum OneDecision {
    One(Decision),
    List(Vec<Decision>),
}

/// Asks about a single call through an interrupt and checks the answer.
pub(crate) fn decide_one(
    call: &ToolCall,
    allowed: &[DecisionKind],
    context: &Context,
) -> Result<Decision> {
    let request = ApprovalRequest { approve: vec![show(call, allowed)] };
    context.interrupt_checked(request, |answer: OneDecision| {
        let decision = match answer {
            OneDecision::One(decision) => decision,
            OneDecision::List(mut list) if list.len() == 1 => list.remove(0),
            OneDecision::List(_) => {
                return Err(Error::InvalidInput("expected 1 decision".into()));
            }
        };
        allow(&decision, call, allowed)?;
        Ok(decision)
    })
}

fn show(call: &ToolCall, allowed: &[DecisionKind]) -> ApprovalCall {
    ApprovalCall {
        tool_call_id: call.id.clone(),
        name: call.name.clone(),
        args: call.args.clone(),
        allowed_decisions: allowed.to_vec(),
    }
}

fn allow(decision: &Decision, call: &ToolCall, allowed: &[DecisionKind]) -> Result<()> {
    let kind = DecisionKind::of(decision);
    if !allowed.contains(&kind) {
        return Err(Error::InvalidInput(format!("`{kind:?}` is not allowed for `{}`", call.name)));
    }
    if let Decision::Respond { message } = decision
        && message.trim().is_empty()
    {
        return Err(Error::InvalidInput(format!("a response for `{}` needs a message", call.name)));
    }
    Ok(())
}

impl ApprovalMode {
    /// Whether calls are asked about one by one when they are about to run.
    pub fn per_call(&self) -> bool {
        matches!(self, Self::Interrupt(InterruptMode::PerCall))
    }

    /// Returns one decision per call.
    pub async fn decide(
        &self,
        calls: &[(&ToolCall, Vec<DecisionKind>)],
        context: &Context,
    ) -> Result<Vec<Decision>> {
        if calls.is_empty() {
            return Ok(Vec::new());
        }
        match self {
            Self::Deny => {
                let message = "this tool needs approval and nobody can give it".to_owned();
                Ok(vec![Decision::Reject { message }; calls.len()])
            }
            Self::Ask(approver) => {
                let mut decisions = Vec::with_capacity(calls.len());
                for (call, _) in calls {
                    decisions.push(match approver.review(call).await? {
                        Approval::Allow => Decision::Approve,
                        Approval::Deny(message) => Decision::Reject { message },
                    });
                }
                Ok(decisions)
            }
            Self::Interrupt(InterruptMode::PerCall) => {
                let mut decisions = Vec::with_capacity(calls.len());
                for (call, allowed) in calls {
                    decisions.push(decide_one(call, allowed, context)?);
                }
                Ok(decisions)
            }
            Self::Interrupt(InterruptMode::Batched) => {
                let approve = calls.iter().map(|(call, allowed)| show(call, allowed)).collect();
                let request = ApprovalRequest { approve };
                context.interrupt_checked(request, |decisions: Vec<Decision>| {
                    if decisions.len() != calls.len() {
                        return Err(Error::InvalidInput(format!(
                            "expected {} decisions",
                            calls.len()
                        )));
                    }
                    for (decision, (call, allowed)) in decisions.iter().zip(calls) {
                        allow(decision, call, allowed)?;
                    }
                    Ok(decisions)
                })
            }
        }
    }
}

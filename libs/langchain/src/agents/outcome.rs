//! Result of a run.

use langchain_core::{Error, Message, Result, Usage};
use langgraph::Interrupt;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{AgentState, HitlRequest, ToolApprovalRequest};

/// Why a run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Finish {
    /// The model gave a final answer.
    Completed,
    /// The last reply hit the output token cap and called no tools. Tool
    /// calls of such a reply run, as in LangChain.
    Truncated,
    /// The model declined in its last reply and called no tools. Tool calls
    /// of such a reply run, as in LangChain.
    Refused,
    /// The model was still calling tools after
    /// [`AgentLimits::max_turns`](super::AgentLimits::max_turns) turns, a
    /// limit only set explicitly.
    TurnLimit,
    /// The token budget was used up.
    TokenLimit,
    /// Middleware ended the run.
    Stopped,
    /// Waiting for answers; see [`AgentOutcome::interrupts`].
    Interrupted,
}

/// Everything that happened in a run.
#[derive(Debug, Clone)]
#[must_use = "check `finish` before trusting the answer"]
pub struct AgentOutcome {
    /// The conversation and everything else that is saved with it.
    pub state: AgentState,
    /// Why the run ended.
    pub finish: Finish,
    /// Open questions, if interrupted.
    pub interrupts: Vec<Interrupt>,
}

impl AgentOutcome {
    /// The whole conversation, including the input.
    pub fn messages(&self) -> &[Message] {
        &self.state.messages
    }

    /// Tokens used since the last user input, including by subagents.
    pub fn usage(&self) -> Usage {
        self.state.run.usage.clone()
    }

    /// Text of the last model reply.
    pub fn text(&self) -> String {
        self.state.last_reply().map(|reply| reply.text()).unwrap_or_default()
    }

    /// Parses the answer of an agent with a response format: the structured
    /// answer if there is one, otherwise the text of the last reply.
    pub fn parse<T: DeserializeOwned>(&self) -> Result<T> {
        if self.finish != Finish::Completed {
            return Err(Error::Parse(format!("the run did not complete: {:?}", self.finish)));
        }
        match self.structured_response() {
            Some(value) => T::deserialize(value).map_err(|e| Error::Parse(e.to_string())),
            None => serde_json::from_str(&self.text()).map_err(|e| Error::Parse(e.to_string())),
        }
    }

    /// The typed extra state at the end of the run; see [`AgentState::extra`].
    pub fn extra<S>(&self) -> Result<S>
    where
        S: DeserializeOwned + Serialize + JsonSchema + Default,
    {
        self.state.extra()
    }

    /// The structured answer of this run, if it gave one.
    pub fn structured_response(&self) -> Option<&Value> {
        self.state.structured_response()
    }

    /// Name of the schema the structured answer follows, which tells the
    /// formats of a [`ToolStrategy::union`](super::ToolStrategy::union) apart.
    pub fn structured_response_name(&self) -> Option<&str> {
        self.state.structured_response_name()
    }

    /// Open requests to review the tool calls of a model reply
    /// ([`InterruptMode::Batched`](super::InterruptMode::Batched)), by
    /// interrupt identifier; answer them with
    /// [`Agent::decide`](super::Agent::decide).
    pub fn approvals(&self) -> Vec<(String, HitlRequest)> {
        let parse =
            |open: &Interrupt| Some((open.id.clone(), HitlRequest::deserialize(&open.value).ok()?));
        self.interrupts.iter().filter_map(parse).collect()
    }

    /// Open requests to review single tool calls
    /// ([`InterruptMode::PerCall`](super::InterruptMode::PerCall)), by
    /// interrupt identifier; answer them with
    /// [`Agent::decide_each`](super::Agent::decide_each).
    pub fn tool_approvals(&self) -> Vec<(String, ToolApprovalRequest)> {
        let parse = |open: &Interrupt| {
            Some((open.id.clone(), ToolApprovalRequest::deserialize(&open.value).ok()?))
        };
        self.interrupts.iter().filter_map(parse).collect()
    }
}

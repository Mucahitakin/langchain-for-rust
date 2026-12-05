//! Agents: a model that calls tools until it can answer.
//!
//! An [`Agent`] is a graph, so with a checkpointer its conversations can be
//! saved, interrupted for approval, and resumed. [`middleware`] changes what
//! happens around model and tool calls.

mod agent;
mod approval;
mod builder;
pub mod middleware;
mod multi_agent;
mod nodes;
mod outcome;
mod state;
mod structured;
mod tool;

pub use agent::Agent;
pub use approval::{
    Approval, ApprovalCall, ApprovalRequest, Decision, DecisionKind, InterruptMode, ToolApprover,
};
pub use builder::{AgentBuilder, AgentLimits};
pub use multi_agent::{
    OutputMode, Supervisor, Swarm, active_agent, agent_as_tool, create_handoff_tool,
};
pub use outcome::{AgentOutcome, Finish};
pub use state::{AgentState, AgentUpdate, Counters};
pub use structured::{ResponseFormat, ResponseSchema, StructuredOutputError, ToolStrategy};
pub use tool::{AgentTool, FnAgentTool, PlainTool, ToolOutput, ToolRuntime};

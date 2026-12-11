//! Agents: a model that calls tools until it can answer.
//!
//! [`create_agent`] starts describing one, like LangChain's `createAgent`.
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
mod router;
mod state;
mod structured;
mod tool;
mod typed_state;

pub use agent::{AGENT_STEP_LIMIT, Agent, ConfiguredAgent, create_agent, create_agent_from};
pub use approval::{
    Action, ActionRequest, Approval, Decision, DecisionKind, HitlRequest, HitlResponse,
    InterruptMode, ReviewConfig, ToolApprovalRequest, ToolApprover,
};
pub use builder::{AgentBuilder, AgentLimits};
pub use multi_agent::{
    OutputMode, Supervisor, Swarm, active_agent, agent_as_tool, create_handoff_tool,
};
pub use outcome::{AgentOutcome, Finish};
pub use router::{Classification, RouteResult, Router, router_classifications, router_results};
pub use state::{
    AgentState, AgentUpdate, Counters, DeltaReducer, PROGRESS_KEY, Reducer, channel_of,
    register_delta_reducer, register_reducer,
};
pub use structured::{
    FALLBACK_MODELS_WITH_STRUCTURED_OUTPUT, ProviderStrategy, ResponseFormat, ResponseSchema,
    StructuredOutputError, ToolStrategy, supports_provider_strategy,
};
pub use tool::{AgentTool, FnAgentTool, PlainTool, ToolOutput, ToolRuntime};
pub use typed_state::{Omit, RESERVED_STATE_KEYS, StateSchema};

//! Agents for long, open-ended work.
//!
//! [`create_deep_agent`] builds a LangChain agent with a file system, subagents,
//! optional planning, skills and memory, and protection against full context
//! windows. The files live in a [`Backend`], by default inside the conversation
//! and not on disk. A [`SandboxBackend`](backends::SandboxBackend) also lets
//! the agent run commands.
//!
//! Text in files, skills, memory, and tool results can contain instructions from
//! strangers, and the model may follow them. Limit what the agent can do with
//! [`Permissions`] and approvals rather than with the prompt.

mod agent;
pub mod backends;
#[cfg(feature = "code-interpreter")]
pub mod code_interpreter;
pub mod execute;
#[cfg(feature = "dynamic-subagents")]
mod js;
pub mod middleware;
mod path;
mod permissions;
pub mod profiles;

pub use agent::{DeepAgentBuilder, create_deep_agent, create_deep_agent_from};
pub use backends::Backend;
pub use middleware::{AsyncSubAgent, AsyncSubAgents, RubricInput, RubricMiddleware, SubAgent};
pub use path::VirtualPath;
pub use permissions::{Access, Operation, Permission, Permissions};
pub use profiles::{GeneralPurposeSubAgent, HarnessProfile, register_harness_profile};

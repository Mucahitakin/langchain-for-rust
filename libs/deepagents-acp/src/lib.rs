//! An [Agent Client Protocol](https://agentclientprotocol.com) server for
//! deep agents, the port of Python's `deepagents-acp`.
//!
//! [`AgentServerAcp`] runs a deep agent for editors such as Zed: prompts
//! stream back as `session/update` notifications, tool calls the agent wants
//! reviewed become `session/request_permission` requests, and `session/cancel`
//! stops a running prompt. [`run_agent`] serves it over a pair of byte
//! streams with newline-delimited JSON-RPC 2.0, [`run_agent_stdio`] over
//! standard input and output.

#![deny(missing_docs)]

pub mod jsonrpc;
pub mod schema;
mod server;
pub mod utils;

pub use server::{
    AgentFactory, AgentServerAcp, AgentSessionContext, AgentSideConnection, AgentSource, Client,
    ModelOption, Router, create_tool_call_start, run_agent, run_agent_stdio,
};

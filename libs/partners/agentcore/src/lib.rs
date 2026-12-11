//! Amazon Bedrock AgentCore Code Interpreter sandboxes for Deep Agents, the
//! Rust side of the Python package `langchain-agentcore-codeinterpreter` and
//! of the AgentCore provider of Deep Agents Code.
//!
//! [`CodeInterpreter`] speaks the `bedrock-agentcore` data plane API as the
//! Python `bedrock-agentcore` SDK does: REST with JSON bodies, signed with
//! AWS Signature Version 4, and tool replies as an AWS event stream.
//! [`AgentCoreRunner`] runs commands and moves files of one session and
//! [`AgentCoreProvider`] starts and stops sessions:
//!
//! ```no_run
//! # async fn run() -> langchain_core::Result<()> {
//! use langchain_agentcore_codeinterpreter::{AgentCoreProvider, SandboxBackend};
//!
//! let provider = AgentCoreProvider::new(None).await?;
//! let backend = provider.get_or_create(None).await?;
//! // ... give `backend` to an agent ...
//! provider.delete(backend.id()).await;
//! # Ok(())
//! # }
//! ```
//!
//! Credentials are resolved like botocore's default chain; see
//! [`CredentialChain`].

mod client;
mod credentials;
pub mod eventstream;
mod provider;
mod sandbox;
mod util;

pub use client::{
    ClientError, CodeInterpreter, StreamEvent, client_error, data_plane_endpoint, user_agent,
};
pub use credentials::{ChainSigner, CredentialChain, ResolvedCredentials};
pub use deepagents::backends::SandboxBackend;
pub use langchain_http::HttpConfig;
pub use langchain_http::aws_sigv4::AwsCredentials;
pub use provider::{AgentCoreProvider, EnvLookup};
pub use sandbox::{AgentCoreRunner, AgentCoreSandbox, CreateOptions};

use std::time::Duration;

/// Version of the Python `bedrock-agentcore` SDK whose API is spoken.
pub const SDK_VERSION: &str = "1.30.0";
/// Interpreter sessions start on by default.
pub const DEFAULT_IDENTIFIER: &str = "aws.codeinterpreter.v1";
/// Lifetime of a session by default.
pub const DEFAULT_SESSION_TIMEOUT: Duration = Duration::from_secs(900);
/// Region used when none is configured.
pub const DEFAULT_REGION: &str = "us-west-2";
/// Integration tag of sessions [`AgentCoreRunner::create`] starts.
pub const INTEGRATION_SOURCE: &str = "langchain-deepagents";
/// Integration tag of sessions [`AgentCoreProvider`] starts.
pub const PROVIDER_INTEGRATION_SOURCE: &str = "deepagents-code";
/// Working directory of the provider in Deep Agents Code.
pub const WORKING_DIR: &str = "/tmp";

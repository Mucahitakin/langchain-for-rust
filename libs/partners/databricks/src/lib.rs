//! Databricks sandboxes, the Rust side of `DatabricksSandbox`,
//! `DatabricksSandboxSession` and `DatabricksSandboxTool` of the Python
//! package `databricks-langchain`.
//!
//! [`WorkspaceClient`] speaks the sandbox REST API of a workspace.
//! [`DatabricksSandboxSession`] creates or reuses a sandbox, waits until it
//! runs and deletes it when it owns it. [`DatabricksRunner`] runs commands
//! through `exec-sync` and moves files as base64 through commands, and
//! [`DatabricksRunner::into_backend`] turns it into a [`DatabricksSandbox`]
//! for [`create_deep_agent`](deepagents::create_deep_agent):
//!
//! ```no_run
//! # async fn run() -> langchain_core::Result<()> {
//! use langchain_databricks::{DatabricksSandboxSession, SessionOptions, WorkspaceClient};
//!
//! let mut session = DatabricksSandboxSession::new(WorkspaceClient::from_env()?, SessionOptions::default());
//! let backend = session.start_backend().await?;
//! // ... give `backend` to an agent ...
//! session.close().await?;
//! # drop(backend);
//! # Ok(())
//! # }
//! ```

mod client;
mod sandbox;
mod session;
mod tool;
mod util;

pub use client::{
    DatabricksAuth, DatabricksConfig, ExecuteCommandStatus, ExecuteCommandSyncResponse, Sandbox,
    SandboxState, SandboxStatus, WorkspaceClient,
};
pub use deepagents::backends::SandboxBackend;
pub use langchain_http::HttpConfig;
pub use sandbox::{DatabricksRunner, DatabricksSandbox};
pub use session::{DatabricksSandboxSession, SessionOptions};
pub use tool::{DatabricksSandboxTool, DatabricksSandboxToolInput, TOOL_NAME};

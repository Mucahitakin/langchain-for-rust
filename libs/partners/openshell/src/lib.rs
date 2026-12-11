//! NVIDIA OpenShell sandboxes for Deep Agents, the Rust side of the Python
//! package `langchain-nvidia-openshell` and of the OpenShell provider of Deep
//! Agents Code.
//!
//! [`OpenShellClient`] speaks the gateway's gRPC API (`openshell.v1.OpenShell`)
//! as the Python `openshell` SDK does, finding the gateway the OpenShell CLI
//! selected. [`OpenShellRunner`] runs commands and moves files of one
//! sandbox, and [`OpenShellProvider`] creates, attaches to and deletes them:
//!
//! ```no_run
//! # async fn run() -> langchain_core::Result<()> {
//! use std::time::Duration;
//!
//! use langchain_nvidia_openshell::{OpenShellProvider, SandboxBackend};
//!
//! let provider = OpenShellProvider::new()?;
//! let backend = provider.get_or_create(None, Duration::from_secs(180)).await?;
//! // ... give `backend` to an agent ...
//! provider.delete(backend.id()).await?;
//! # Ok(())
//! # }
//! ```
//!
//! OIDC gateways use the token the CLI stored, refreshed like the SDK does.

mod auth;
mod client;
pub mod proto;
mod provider;
mod sandbox;

pub use auth::{BearerSource, ClientCredentialsAuth, SecretSupplier, StaticBearer, TokenProvider};
pub use client::{
    ClusterOptions, ExecRequest, ExecResult, OpenShellClient, SandboxRef, TlsConfig, is_not_found,
    python_error_text, status_error,
};
pub use deepagents::backends::SandboxBackend;
pub use provider::{EnvLookup, OpenShellProvider};
pub use sandbox::{
    DEFAULT_MAX_DOWNLOAD_CHUNK_BYTES, DEFAULT_MAX_OUTPUT_BYTES, DEFAULT_MAX_UPLOAD_CHUNK_BYTES,
    DEFAULT_TIMEOUT, OpenShellRunner, OpenShellSandbox,
};

/// Workspace used when `OPENSHELL_WORKSPACE` is not set.
pub const DEFAULT_WORKSPACE: &str = "default";

/// Working directory of the provider in Deep Agents Code.
pub const WORKING_DIR: &str = "/sandbox";

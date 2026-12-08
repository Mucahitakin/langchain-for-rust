//! E2B sandboxes for Deep Agents, the Rust side of the Python package
//! `langchain-e2b`.
//!
//! [`E2B`] creates, connects to and kills sandboxes through the E2B API.
//! [`E2BRunner`] runs commands through the `envd` daemon in a sandbox (its
//! Connect RPC process service, with the JSON codec) and moves files through
//! its file API; [`E2BRunner::into_backend`] turns it into an [`E2BSandbox`]
//! for [`create_deep_agent`](deepagents::create_deep_agent).
//! [`E2BProvider`] does what the provider of the Python package does:
//!
//! ```no_run
//! # async fn run() -> langchain_core::Result<()> {
//! use langchain_e2b::{E2BProvider, GetOrCreate};
//!
//! let provider = E2BProvider::new();
//! let backend = provider.get_or_create(GetOrCreate::default()).await?;
//! // ... give `backend` to an agent ...
//! provider.delete(langchain_e2b::SandboxBackend::id(&backend)).await?;
//! # Ok(())
//! # }
//! ```

mod client;
mod provider;
mod sandbox;

pub use client::{CreateSandbox, E2B, E2BConfig, SandboxInfo};
pub use deepagents::backends::SandboxBackend;
pub use langchain_http::HttpConfig;
pub use provider::{E2BProvider, EnvResolver, GetOrCreate};
pub use sandbox::{E2BRunner, E2BSandbox};

/// Domain used when none is configured.
pub const DEFAULT_DOMAIN: &str = "e2b.app";

/// Template of new sandboxes when none is named.
pub const DEFAULT_TEMPLATE: &str = "base";

/// Directory commands run in by default.
pub const DEFAULT_WORKDIR: &str = "/home/user";

/// Port of the `envd` daemon inside a sandbox.
pub const ENVD_PORT: u16 = 49983;

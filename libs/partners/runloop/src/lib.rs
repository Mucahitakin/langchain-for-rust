//! Runloop devboxes for Deep Agents, the Rust side of the Python package
//! `langchain-runloop`.
//!
//! [`RunloopProvider`] creates devboxes (optionally from named blueprints),
//! attaches to existing ones and shuts them down, like the provider of the
//! Python package. [`RunloopRunner`] runs commands and moves files through
//! the devbox API, and [`RunloopRunner::into_backend`] turns it into a
//! [`RunloopSandbox`] for [`create_deep_agent`](deepagents::create_deep_agent):
//!
//! ```no_run
//! # async fn run() -> langchain_core::Result<()> {
//! use langchain_core::SecretString;
//! use langchain_runloop::{GetOrCreate, RunloopProvider};
//!
//! let provider = RunloopProvider::new(SecretString::from_env("RUNLOOP_API_KEY")?)?;
//! let backend = provider.get_or_create(GetOrCreate::default()).await?;
//! // ... give `backend` to an agent ...
//! provider.delete(langchain_runloop::SandboxBackend::id(&backend)).await?;
//! # Ok(())
//! # }
//! ```

mod client;
mod sandbox;
mod util;

pub use client::{CreateDevbox, Devbox, EnvResolver, GetOrCreate, Runloop, RunloopProvider};
pub use deepagents::backends::SandboxBackend;
pub use langchain_http::HttpConfig;
pub use sandbox::{RunloopRunner, RunloopSandbox};

/// API endpoint used when none is configured.
pub const DEFAULT_BASE_URL: &str = "https://api.runloop.ai";

/// Dockerfile of a blueprint that [`RunloopProvider`] builds when a named one
/// is missing and no other is given.
pub const DEFAULT_BLUEPRINT_DOCKERFILE: &str = "FROM python:3\n";

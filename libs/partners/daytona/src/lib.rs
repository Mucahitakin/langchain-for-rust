//! Daytona sandboxes for Deep Agents, the Rust side of the Python package
//! `langchain-daytona`.
//!
//! [`Daytona`] creates, finds, stops and deletes sandboxes, and finds and
//! builds snapshots, through the Daytona REST API. [`DaytonaRunner`] runs
//! commands and moves files through the toolbox API of one sandbox, and
//! [`DaytonaRunner::into_backend`] turns it into a [`DaytonaSandbox`], a
//! [`SandboxBackend`] for
//! [`create_deep_agent`](deepagents::create_deep_agent):
//!
//! ```no_run
//! # async fn run() -> langchain_core::Result<()> {
//! use langchain_daytona::{CreateSandboxParams, Daytona};
//!
//! let daytona = Daytona::from_env()?;
//! let info = daytona.create(&CreateSandboxParams::default()).await?;
//! let backend = daytona.runner(&info).await?.into_backend()?;
//! // ... give `backend` to an agent ...
//! daytona.stop(&info.id, false, None).await?;
//! # drop(backend);
//! # Ok(())
//! # }
//! ```
//!
//! [`SandboxBackend`]: deepagents::backends::SandboxBackend

mod client;
mod sandbox;
mod util;

pub use client::{CreateSandboxParams, Daytona, DaytonaConfig, SandboxInfo, SnapshotInfo};
pub use langchain_http::HttpConfig;
pub use sandbox::{DaytonaRunner, DaytonaSandbox, PollingStrategy};

/// API endpoint used when none is configured.
pub const DEFAULT_API_URL: &str = "https://app.daytona.io/api";

/// Version of the Daytona API this crate speaks, sent in
/// `X-Daytona-SDK-Version`. The toolbox chooses the format of command logs by
/// it: from 0.27.0 on it answers with separate standard output and error.
pub const SDK_VERSION: &str = "0.190.0";

/// Label that tells Daytona the language of the code toolbox of a sandbox.
pub const LANGUAGE_LABEL: &str = "code-toolbox-language";

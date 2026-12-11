//! Vercel sandboxes for Deep Agents, the Rust side of the Python package
//! `langchain-vercel-sandbox` and of the Vercel provider of Deep Agents Code.
//!
//! [`Vercel`] speaks the Sandbox REST API as the Python `vercel` SDK (0.5.9)
//! does. [`VercelRunner`] runs commands and moves files of one sandbox, and
//! [`VercelRunner::into_backend`] turns it into a [`VercelSandbox`] for
//! [`create_deep_agent`](deepagents::create_deep_agent). [`VercelProvider`]
//! creates, attaches to and stops sandboxes:
//!
//! ```no_run
//! # async fn run() -> langchain_core::Result<()> {
//! use std::time::Duration;
//!
//! use langchain_vercel_sandbox::{SandboxBackend, VercelProvider};
//!
//! let provider = VercelProvider::new()?;
//! let backend = provider.get_or_create(None, Duration::from_secs(180)).await?;
//! // ... give `backend` to an agent ...
//! provider.delete(backend.id()).await?;
//! # Ok(())
//! # }
//! ```

mod client;
mod provider;
mod sandbox;
mod tar;
mod util;

pub use client::{CommandInfo, CreateSandbox, SandboxInfo, Vercel, VercelCredentials};
pub use deepagents::backends::SandboxBackend;
pub use langchain_http::HttpConfig;
pub use provider::{EnvLookup, SANDBOX_TIMEOUT, VercelProvider};
pub use sandbox::{MAX_OUTPUT_BYTES, VercelRunner, VercelSandbox};

/// API endpoint used when none is configured.
pub const DEFAULT_BASE_URL: &str = "https://api.vercel.com";

/// Runtime of sandboxes the provider creates.
pub const DEFAULT_RUNTIME: &str = "python3.13";

/// Working directory of commands in a Vercel sandbox, the provider's
/// `working_dir` in Deep Agents Code.
pub const WORKING_DIR: &str = "/vercel/sandbox";

/// `User-Agent` of requests, naming the SDK version whose API is spoken.
pub const USER_AGENT: &str = "vercel/sandbox/0.5.9 (Rust; langchain-vercel-sandbox)";

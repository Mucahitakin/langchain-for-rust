//! Modal sandboxes for Deep Agents, the Rust side of the Python package
//! `langchain-modal` and of the Modal provider of Deep Agents Code.
//!
//! [`ModalClient`] speaks the gRPC protocol of the Python `modal` client
//! 1.5.5: the control plane (`modal.client.ModalClient`) for apps, the
//! default image, and sandbox lifecycle, and the worker-side command router
//! (`modal.task_command_router.TaskCommandRouter`, authenticated with a
//! JWT) for commands and files. [`ModalRunner`] runs commands and moves
//! files of one sandbox, and [`ModalProvider`] creates, attaches to and
//! terminates sandboxes:
//!
//! ```no_run
//! # async fn run() -> langchain_core::Result<()> {
//! use std::time::Duration;
//!
//! use langchain_modal::{ModalProvider, SandboxBackend};
//!
//! let provider = ModalProvider::new().await?;
//! let backend = provider.get_or_create(None, Duration::from_secs(180)).await?;
//! // ... give `backend` to an agent ...
//! provider.delete(backend.id()).await?;
//! # Ok(())
//! # }
//! ```
//!
//! New sandboxes run `Image.debian_slim()` built for the image builder
//! version of the Modal environment, with Python
//! [`DEFAULT_PYTHON_VERSION`] (the Python client uses its own interpreter's
//! series).

mod client;
mod config;
mod error;
mod image;
pub mod proto;
mod provider;
mod proxy;
mod router;
mod sandbox;
mod transport;

pub use client::{CLIENT_VERSION, ModalClient, PYTHON_VERSION};
pub use config::{DEFAULT_SERVER_URL, EnvLookup, ModalConfig};
pub use deepagents::backends::SandboxBackend;
pub use error::ModalError;
pub use image::{BUILDER_VERSIONS, ContextFiles, DEFAULT_PYTHON_VERSION, debian_slim_dockerfile};
pub use provider::{APP_NAME, ModalProvider, WORKDIR};
pub use sandbox::{
    ContainerProcess, CreateOptions, DEFAULT_TIMEOUT, FS_TOOLS_PATH, ModalBackend, ModalRunner,
    ModalSandbox, is_v1_sandbox_id,
};

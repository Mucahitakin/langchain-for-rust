//! Where files are kept, and where commands run.

mod base;
mod composite;
mod filesystem;
mod local_shell;
mod sandbox;
mod state;
mod store;

pub(crate) use base::artifacts_path;
pub use base::{Backend, Entry, Run};
pub use composite::CompositeBackend;
pub use filesystem::FilesystemBackend;
pub use local_shell::LocalShellBackend;
pub use sandbox::{
    BaseSandbox, CommandRunner, FileDownloadResponse, FileOperationError, FileTransfer,
    FileUploadResponse, SandboxBackend, shell_quote,
};
pub use state::StateBackend;
pub use store::StoreBackend;

pub use crate::execute::ExecuteResponse;

pub(crate) use state::FILES;

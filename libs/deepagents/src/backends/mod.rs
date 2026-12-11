//! Where files are kept, and where commands run.

mod base;
mod composite;
mod filesystem;
mod local_shell;
pub mod protocol;
mod sandbox;
mod state;
mod store;
pub mod utils;

pub(crate) use base::artifacts_path;
pub use base::{Backend, Entry, Run};
pub use composite::CompositeBackend;
pub use filesystem::FilesystemBackend;
pub use local_shell::LocalShellBackend;
pub use protocol::{
    ContextLine, DeleteResult, EditResult, FileData, FileInfo, GlobResult, GlobTruncationReason,
    GrepMatch, GrepOptions, GrepResult, LsResult, ReadResult, WriteResult,
};
pub use sandbox::{
    BaseSandbox, CommandRunner, FileDownloadResponse, FileOperationError, FileTransfer,
    FileUploadResponse, SandboxBackend, shell_quote,
};
pub use state::StateBackend;
pub use store::StoreBackend;

pub use crate::execute::ExecuteResponse;

pub(crate) use state::{FILES, register_files_channel};

//! Errors raised while loading documents.

use std::path::PathBuf;

/// Result alias using [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Everything that can go wrong while loading.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Reading a file or directory failed.
    #[error("could not read {path}: {source}")]
    Io {
        /// The path being read.
        path: PathBuf,
        /// The underlying error.
        #[source]
        source: std::io::Error,
    },
    /// A configured limit was reached.
    #[error("limit exceeded: {0}")]
    LimitExceeded(String),
    /// The input was not valid UTF-8.
    #[error("{source_name} is not valid UTF-8 (byte offset {offset})")]
    InvalidUtf8 {
        /// The `source` of the input.
        source_name: String,
        /// Offset of the first invalid byte.
        offset: usize,
    },
    /// The input could not be parsed.
    #[error("could not parse {source_name} as {format}: {message}")]
    Parse {
        /// The format being parsed, for example `csv`.
        format: &'static str,
        /// The `source` of the input.
        source_name: String,
        /// What went wrong.
        message: String,
    },
    /// The loader is misconfigured, for example a CSV column does not exist.
    #[error("invalid configuration: {0}")]
    Config(String),
    /// A background task failed.
    #[error("loader task failed: {0}")]
    Task(String),
}

impl From<Error> for langchain_core::Error {
    fn from(error: Error) -> Self {
        match error {
            Error::LimitExceeded(message) => Self::LimitExceeded(message),
            Error::Config(message) => Self::Config(message),
            Error::Parse { .. } => Self::Parse(error.to_string()),
            other => Self::InvalidInput(other.to_string()),
        }
    }
}

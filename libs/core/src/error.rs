//! The error type used across the workspace.

use std::time::Duration;

/// Result alias using [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Everything that can go wrong in a chain.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The caller passed something unusable. Never retried.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// Missing or inconsistent configuration, such as an unset API key.
    #[error("configuration error: {0}")]
    Config(String),
    /// A prompt template is malformed or a variable is missing.
    #[error("template error: {0}")]
    Template(String),
    /// Model output could not be parsed into the requested shape.
    #[error("could not parse model output: {0}")]
    Parse(String),
    /// The provider answered with an error.
    #[error("{provider} returned an error (status {status:?}): {message}")]
    Provider {
        /// Provider name, for example `openai`.
        provider: String,
        /// HTTP status, when the error arrived as one.
        status: Option<u16>,
        /// Error text, truncated and with the API key removed.
        message: String,
        /// Whether repeating the request may succeed.
        retryable: bool,
        /// Delay requested by the provider.
        retry_after: Option<Duration>,
    },
    /// The connection failed or ended early.
    #[error("transport error: {message}")]
    Transport {
        /// Description without credentials or query strings.
        message: String,
        /// Whether repeating the request may succeed.
        retryable: bool,
    },
    /// An operation ran out of time.
    #[error("timed out after {0:?}")]
    Timeout(Duration),
    /// A safety limit was reached.
    #[error("limit exceeded: {0}")]
    LimitExceeded(String),
    /// A tool failed. The text is shown to the model, so keep secrets out of it.
    #[error("tool error: {0}")]
    Tool(String),
    /// A graph node paused to wait for outside input. Return it unchanged.
    #[error("paused to wait for input")]
    Interrupted,
    /// A graph node handed control to the graph around it. Return it unchanged.
    #[error("handed over to the parent graph")]
    Handoff,
}

impl Error {
    /// Whether repeating the same operation may succeed.
    pub fn is_retryable(&self) -> bool {
        match self {
            Self::Provider { retryable, .. } | Self::Transport { retryable, .. } => *retryable,
            Self::Timeout(_) => true,
            _ => false,
        }
    }

    /// Delay requested by the provider, if any.
    pub fn retry_after(&self) -> Option<Duration> {
        match self {
            Self::Provider { retry_after, .. } => *retry_after,
            _ => None,
        }
    }
}

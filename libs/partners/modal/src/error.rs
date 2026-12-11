//! Errors named like the exceptions of `modal.exception`.

use std::fmt;

use langchain_core::Error;
use tonic::{Code, Status};

/// Provider name in [`Error::Provider`].
pub(crate) const PROVIDER: &str = "modal";

/// An exception of the Python client: its class name and `str()`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModalError {
    /// Class name, such as `NotFoundError`.
    pub kind: &'static str,
    /// The message.
    pub message: String,
    /// gRPC status the error came from.
    pub(crate) code: Option<Code>,
}

impl ModalError {
    /// An error of class `kind`.
    pub fn new(kind: &'static str, message: impl Into<String>) -> Self {
        Self { kind, message: message.into(), code: None }
    }

    /// Whether the class is `kind` or a subclass of it, as `isinstance`.
    pub fn is(&self, kind: &str) -> bool {
        self.kind == kind
            || match kind {
                "InvalidError" => self.kind == "ConflictError",
                "TimeoutError" => matches!(
                    self.kind,
                    "SandboxTimeoutError" | "ExecTimeoutError" | "InteractiveTimeoutError"
                ),
                "SandboxFilesystemError" => self.kind.starts_with("SandboxFilesystem"),
                "RemoteError" => self.kind == "ImageBuildError",
                _ => false,
            }
    }

    /// Whether this is an error of the Modal library (`modal.exception.Error`)
    /// rather than a plain Python exception such as `ValueError`.
    pub(crate) fn is_modal(&self) -> bool {
        !matches!(self.kind, "ValueError" | "RuntimeError" | "UnicodeDecodeError")
    }

    /// The gRPC status, for errors converted from one.
    pub fn code(&self) -> Option<Code> {
        self.code
    }
}

impl fmt::Display for ModalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind, self.message)
    }
}

impl std::error::Error for ModalError {}

impl From<ModalError> for Error {
    fn from(error: ModalError) -> Self {
        Error::Provider {
            provider: PROVIDER.into(),
            status: error.code.and_then(http_status),
            message: error.to_string(),
            retryable: false,
            retry_after: None,
        }
    }
}

fn http_status(code: Code) -> Option<u16> {
    Some(match code {
        Code::NotFound => 404,
        Code::PermissionDenied => 403,
        Code::Unauthenticated => 401,
        Code::AlreadyExists | Code::FailedPrecondition | Code::Aborted => 409,
        Code::InvalidArgument | Code::OutOfRange => 400,
        Code::ResourceExhausted => 429,
        Code::Unavailable => 503,
        _ => return None,
    })
}

/// The exception class `grpc_error_converter` raises for a status
/// (`_STATUS_TO_EXCEPTION` of `modal._grpc_client`).
pub(crate) fn class_of(code: Code) -> &'static str {
    match code {
        Code::Cancelled | Code::Unknown | Code::DeadlineExceeded | Code::Unavailable => {
            "ServiceError"
        }
        Code::InvalidArgument | Code::OutOfRange => "InvalidError",
        Code::NotFound => "NotFoundError",
        Code::AlreadyExists => "AlreadyExistsError",
        Code::PermissionDenied => "PermissionDeniedError",
        Code::ResourceExhausted => "ResourceExhaustedError",
        Code::FailedPrecondition | Code::Aborted => "ConflictError",
        Code::Unimplemented => "UnimplementedError",
        Code::Internal => "InternalError",
        Code::DataLoss => "DataLossError",
        Code::Unauthenticated => "AuthError",
        // `Status.OK` never raises in Python.
        Code::Ok => "Error",
    }
}

/// The Modal exception for a gRPC error.
pub(crate) fn from_status(status: &Status) -> ModalError {
    ModalError {
        kind: class_of(status.code()),
        message: status.message().to_owned(),
        code: Some(status.code()),
    }
}

/// Status codes retried on (`RETRYABLE_GRPC_STATUS_CODES`).
pub(crate) fn is_retryable(code: Code) -> bool {
    matches!(
        code,
        Code::DeadlineExceeded
            | Code::Unavailable
            | Code::Cancelled
            | Code::Internal
            | Code::Unknown
    )
}

/// A `ValueError`, `RuntimeError` and other plain Python exceptions.
pub(crate) fn plain(kind: &'static str, message: impl Into<String>) -> ModalError {
    ModalError::new(kind, message)
}

/// Result of this crate's internals.
pub(crate) type ModalResult<T> = std::result::Result<T, ModalError>;

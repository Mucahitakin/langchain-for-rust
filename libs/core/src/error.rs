//! The error type used across the workspace, with LangChain's error codes
//! (`langchain_core.exceptions.ErrorCode`) and its model exception taxonomy
//! (`ModelError` and its subclasses) as classifications of [`Error`].

use std::fmt;
use std::time::Duration;

use crate::messages::AiMessage;

/// Result alias using [`Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Default message of [`Error::ModelRefusal`], Python's
/// `ModelRefusalError()`.
pub const MODEL_REFUSAL_MESSAGE: &str = "Model refused to produce the requested output";

/// Default message of [`Error::IncompleteStream`], Python's
/// `IncompleteStreamError()`.
pub const INCOMPLETE_STREAM_MESSAGE: &str = "Stream ended without a finish signal";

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
    /// The structured answer of a reply did not match its schema, Python's
    /// `StructuredOutputValidationError` (a plain `Exception`, so retried
    /// where any error is). Its text is the message alone, as `str()` of the
    /// Python exception. Build it with
    /// [`Error::structured_output_validation`].
    #[error("{message}")]
    StructuredOutputValidation {
        /// The error message, such as `Failed to parse structured output
        /// for tool 'Weather': ...`.
        message: String,
        /// The reply whose structured answer failed, Python's `ai_message`.
        ai_message: Box<AiMessage>,
    },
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
    /// No streamed chunk arrived in time, `langchain_openai`'s
    /// `StreamChunkTimeoutError` (a `TimeoutError`). Retryable.
    #[error("{}", stream_chunk_timeout_message(*timeout, model_name.as_deref(), *chunks_received))]
    StreamChunkTimeout {
        /// `timeout_s`.
        timeout: Duration,
        /// The model, when known.
        model_name: Option<String>,
        /// Chunks received before the stall.
        chunks_received: u64,
    },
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
    /// The model declined to produce the requested output, LangChain's
    /// `ModelRefusalError`. Providers report a refusal as a successful
    /// response, so a plain model call returns the reply as it is; paths
    /// that need the withheld content, such as structured output, raise
    /// this instead. Not retried. Build it with [`Error::model_refusal`] or
    /// [`Error::from_refusal`].
    #[error("{message}")]
    ModelRefusal {
        /// The error message; [`MODEL_REFUSAL_MESSAGE`] by default.
        message: String,
        /// The reply that contained the refusal, Python's `raw_message`.
        raw_message: Option<Box<AiMessage>>,
    },
    /// The input exceeds the model's context window, LangChain's
    /// `ContextOverflowError`, raised by code that knows the request cannot
    /// fit (such as summarization giving up). Its text is the message alone,
    /// as `str()` of the Python exception. Not retried. Providers' own
    /// context-length errors stay [`Provider`](Self::Provider) errors with
    /// their status; [`is_context_overflow`](Self::is_context_overflow) and
    /// [`model_error_kind`](Self::model_error_kind) recognize both.
    #[error("{message}")]
    ContextOverflow {
        /// The error message.
        message: String,
        /// The error that revealed the overflow, if any: Python's
        /// `raise ContextOverflowError(...) from error`. Returned by
        /// [`std::error::Error::source`].
        #[source]
        source: Option<Box<Error>>,
    },
    /// Updates a graph cannot apply, LangGraph's `InvalidUpdateError`: two
    /// values in one step for a key that takes one, or a node result that is
    /// not an update. Its text is the message alone, as `str()` of the
    /// Python exception, with the troubleshooting link when Python adds one.
    #[error("{0}")]
    InvalidUpdate(String),
    /// A value or use a graph refuses, Python's `ValueError` (and the
    /// `TypeError`, `KeyError` and `RuntimeError` LangGraph raises for
    /// misuse). Its text is the message alone, as `str()` of the Python
    /// exception. Never retried.
    #[error("{0}")]
    Value(String),
    /// A node attempt ran out of time, LangGraph's `NodeTimeoutError`, with
    /// its message. Retried by default, as in Python.
    #[error("{}", node_timeout_message(node, *elapsed, *kind, *idle_timeout, *run_timeout))]
    NodeTimeout {
        /// The node.
        node: String,
        /// How long the attempt ran.
        elapsed: Duration,
        /// Which limit fired.
        kind: TimeoutKind,
        /// The configured idle limit, if any.
        idle_timeout: Option<Duration>,
        /// The configured run limit, if any.
        run_timeout: Option<Duration>,
    },
    /// A run stopped early at a step boundary because a drain was requested,
    /// LangGraph's `GraphDrained`: `Graph drained: {reason}`. Its checkpoint
    /// is saved, so the run can be continued later. Never retried.
    #[error("Graph drained: {0}")]
    Drained(String),
    /// A streamed reply ended without a finish signal, LangChain's
    /// `IncompleteStreamError`. Retrying may succeed.
    #[error("{message}")]
    IncompleteStream {
        /// The error message; [`INCOMPLETE_STREAM_MESSAGE`] by default.
        message: String,
        /// The partial reply assembled before the stream ended, if any.
        raw_message: Option<Box<AiMessage>>,
    },
    /// In strict resume mode, a resume that does not match the open
    /// interrupts, LangGraph's `UnknownInterruptError`. Raised before
    /// anything is written, so the interrupts can still be answered.
    #[error("{message}")]
    UnknownInterrupt {
        /// The error message.
        message: String,
        /// `"not_pending"`, `"empty_map"` or `"ambiguous"`.
        reason: String,
        /// The interrupts named that are not open (`"not_pending"`).
        interrupt_ids: Vec<String>,
        /// The interrupts still waiting for an answer.
        pending_ids: Vec<String>,
    },
}

/// Which limit of a node attempt fired, Python's `NodeTimeoutError.kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TimeoutKind {
    /// `"idle"`: no progress for the idle limit.
    Idle,
    /// `"run"`: the attempt ran for its whole limit.
    Run,
}

impl TimeoutKind {
    /// `"idle"` or `"run"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Run => "run",
        }
    }
}

/// Python's message of `NodeTimeoutError`.
fn stream_chunk_timeout_message(
    timeout: Duration,
    model_name: Option<&str>,
    chunks_received: u64,
) -> String {
    let mut context = Vec::new();
    if let Some(model) = model_name.filter(|m| !m.is_empty()) {
        context.push(format!("model={model}"));
    }
    context.push(format!("chunks_received={chunks_received}"));
    format!(
        "No streaming chunk received for {:.1}s ({}). The connection may be alive at the TCP \
         layer but is not producing content. Tune or disable via the `stream_chunk_timeout` \
         constructor kwarg (set to None or 0 to disable) or the \
         `LANGCHAIN_OPENAI_STREAM_CHUNK_TIMEOUT_S` env var. See also `http_socket_options` for \
         the kernel-level TCP timeout that catches dead TCP peers.",
        timeout.as_secs_f64(),
        context.join(", ")
    )
}

fn node_timeout_message(
    node: &str,
    elapsed: Duration,
    kind: TimeoutKind,
    idle_timeout: Option<Duration>,
    run_timeout: Option<Duration>,
) -> String {
    let elapsed = elapsed.as_secs_f64();
    match kind {
        TimeoutKind::Idle => format!(
            "Node '{node}' exceeded its idle timeout of {:.3}s without making progress \
             (elapsed: {elapsed:.3}s).",
            idle_timeout.unwrap_or_default().as_secs_f64()
        ),
        TimeoutKind::Run => format!(
            "Node '{node}' exceeded its run timeout of {:.3}s (elapsed: {elapsed:.3}s).",
            run_timeout.unwrap_or_default().as_secs_f64()
        ),
    }
}

/// LangChain's error codes, `langchain_core.exceptions.ErrorCode`. Each
/// value is its own name, and names a page of LangChain's troubleshooting
/// guide (see [`create_message`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorCode {
    /// `INVALID_PROMPT_INPUT`: a prompt is missing a variable.
    InvalidPromptInput,
    /// `INVALID_TOOL_RESULTS`: used by LangChain.js.
    InvalidToolResults,
    /// `MESSAGE_COERCION_FAILURE`: a value is not a message.
    MessageCoercionFailure,
    /// `MODEL_AUTHENTICATION`: used by LangChain.js.
    ModelAuthentication,
    /// `MODEL_NOT_FOUND`: used by LangChain.js.
    ModelNotFound,
    /// `MODEL_RATE_LIMIT`: used by LangChain.js.
    ModelRateLimit,
    /// `OUTPUT_PARSING_FAILURE`: model output could not be parsed.
    OutputParsingFailure,
}

impl ErrorCode {
    /// Every code, in Python's order.
    pub const ALL: [Self; 7] = [
        Self::InvalidPromptInput,
        Self::InvalidToolResults,
        Self::MessageCoercionFailure,
        Self::ModelAuthentication,
        Self::ModelNotFound,
        Self::ModelRateLimit,
        Self::OutputParsingFailure,
    ];

    /// The code's value, Python's `ErrorCode.X.value`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::InvalidPromptInput => "INVALID_PROMPT_INPUT",
            Self::InvalidToolResults => "INVALID_TOOL_RESULTS",
            Self::MessageCoercionFailure => "MESSAGE_COERCION_FAILURE",
            Self::ModelAuthentication => "MODEL_AUTHENTICATION",
            Self::ModelNotFound => "MODEL_NOT_FOUND",
            Self::ModelRateLimit => "MODEL_RATE_LIMIT",
            Self::OutputParsingFailure => "OUTPUT_PARSING_FAILURE",
        }
    }

    /// The code with this value.
    pub fn parse(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|code| code.as_str() == value)
    }
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `message` followed by a link to LangChain's troubleshooting guide for
/// `code`, exactly as Python's `create_message` writes it (trailing space
/// included).
pub fn create_message(message: &str, code: ErrorCode) -> String {
    format!("{message}\nFor troubleshooting, visit: {TROUBLESHOOTING_URL}{} ", code.as_str())
}

/// The start of the links [`create_message`] writes.
const TROUBLESHOOTING_URL: &str = "https://docs.langchain.com/oss/python/langchain/errors/";

/// The kind of a model failure: LangChain's `ModelError` subclasses, which
/// classify the same condition the same way whatever the provider. See
/// [`Error::model_error_kind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ModelErrorKind {
    /// `ModelAuthenticationError`: HTTP 401.
    Authentication,
    /// `ModelPermissionDeniedError`: HTTP 403.
    PermissionDenied,
    /// `ModelInvalidRequestError`: HTTP 400.
    InvalidRequest,
    /// `ModelNotFoundError`: HTTP 404.
    NotFound,
    /// `ModelRateLimitError`: HTTP 429.
    RateLimit,
    /// `ModelAPIError`: HTTP 5xx.
    Api,
    /// `ModelConnectionError`: the provider could not be reached.
    Connection,
    /// `ModelTimeoutError`: the request timed out.
    Timeout,
    /// `ContextOverflowError`: the input exceeds the context window.
    ContextOverflow,
    /// `ModelRefusalError`: the model declined to answer.
    Refusal,
    /// `IncompleteStreamError`: a stream ended without a finish signal.
    IncompleteStream,
}

impl ModelErrorKind {
    /// The name of LangChain's exception class.
    pub fn python_name(self) -> &'static str {
        match self {
            Self::Authentication => "ModelAuthenticationError",
            Self::PermissionDenied => "ModelPermissionDeniedError",
            Self::InvalidRequest => "ModelInvalidRequestError",
            Self::NotFound => "ModelNotFoundError",
            Self::RateLimit => "ModelRateLimitError",
            Self::Api => "ModelAPIError",
            Self::Connection => "ModelConnectionError",
            Self::Timeout => "ModelTimeoutError",
            Self::ContextOverflow => "ContextOverflowError",
            Self::Refusal => "ModelRefusalError",
            Self::IncompleteStream => "IncompleteStreamError",
        }
    }

    /// The class's `is_retryable`: whether retrying the same request may
    /// succeed.
    pub fn is_retryable(self) -> bool {
        matches!(
            self,
            Self::RateLimit | Self::Api | Self::Connection | Self::Timeout | Self::IncompleteStream
        )
    }
}

impl fmt::Display for ModelErrorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.python_name())
    }
}

/// Texts by which LangChain's integrations recognize a context overflow:
/// Anthropic's `prompt is too long`, and OpenAI's `context_length_exceeded`,
/// `Input tokens exceed the configured limit`, `ContextWindowExceededError`
/// and `exceeds the context window`.
const CONTEXT_OVERFLOW_MARKERS: [&str; 5] = [
    "prompt is too long",
    "context_length_exceeded",
    "Input tokens exceed the configured limit",
    "ContextWindowExceededError",
    "exceeds the context window",
];

impl Error {
    /// A [`StructuredOutputValidation`](Self::StructuredOutputValidation),
    /// Python's `StructuredOutputValidationError(..., ai_message=...)`.
    pub fn structured_output_validation(message: impl Into<String>, ai_message: AiMessage) -> Self {
        Self::StructuredOutputValidation {
            message: message.into(),
            ai_message: Box::new(ai_message),
        }
    }

    /// A [`ModelRefusal`](Self::ModelRefusal) with `message`, Python's
    /// `ModelRefusalError(message, raw_message=...)`.
    pub fn model_refusal(message: impl Into<String>, raw_message: Option<AiMessage>) -> Self {
        Self::ModelRefusal { message: message.into(), raw_message: raw_message.map(Box::new) }
    }

    /// Python's `ModelRefusalError.from_refusal`: the default message, then
    /// ` (category='…')` when the refusal has a category and `: text` when
    /// it has a text.
    pub fn from_refusal(
        text: Option<&str>,
        category: Option<&str>,
        raw_message: AiMessage,
    ) -> Self {
        let mut message = MODEL_REFUSAL_MESSAGE.to_owned();
        if let Some(category) = category.filter(|c| !c.is_empty()) {
            message.push_str(" (category=");
            message.push_str(&crate::utils::python::repr_str(category));
            message.push(')');
        }
        if let Some(text) = text.filter(|t| !t.is_empty()) {
            message.push_str(": ");
            message.push_str(text);
        }
        Self::model_refusal(message, Some(raw_message))
    }

    /// A [`ContextOverflow`](Self::ContextOverflow) with `message`, Python's
    /// `ContextOverflowError(message)`.
    pub fn context_overflow(message: impl Into<String>) -> Self {
        Self::ContextOverflow { message: message.into(), source: None }
    }

    /// A [`ContextOverflow`](Self::ContextOverflow) with `message`, caused
    /// by `source`: Python's `raise ContextOverflowError(message) from
    /// source`. The original error stays available through
    /// [`std::error::Error::source`].
    pub fn context_overflow_from(message: impl Into<String>, source: Error) -> Self {
        Self::ContextOverflow { message: message.into(), source: Some(Box::new(source)) }
    }

    /// Whether repeating the same operation may succeed.
    pub fn is_retryable(&self) -> bool {
        match self {
            Self::Provider { retryable, .. } | Self::Transport { retryable, .. } => *retryable,
            Self::Timeout(_)
            | Self::StreamChunkTimeout { .. }
            | Self::NodeTimeout { .. }
            | Self::IncompleteStream { .. } => true,
            _ => false,
        }
    }

    /// Whether the provider refused the request because the input exceeds
    /// the model's context window, LangChain's `ContextOverflowError`: a
    /// [`ContextOverflow`](Self::ContextOverflow) error, or a provider error
    /// recognized by the texts LangChain's integrations look for: Anthropic's
    /// `prompt is too long`, and OpenAI's `context_length_exceeded`,
    /// `Input tokens exceed the configured limit`,
    /// `ContextWindowExceededError` and `exceeds the context window`.
    pub fn is_context_overflow(&self) -> bool {
        match self {
            Self::ContextOverflow { .. } => true,
            Self::Provider { message, .. } => {
                CONTEXT_OVERFLOW_MARKERS.iter().any(|marker| message.contains(marker))
            }
            _ => false,
        }
    }

    /// The LangChain exception class this error corresponds to, as the
    /// provider integrations classify SDK errors: a context overflow (see
    /// [`is_context_overflow`](Self::is_context_overflow)) first, then by
    /// HTTP status (400 invalid request, 401 authentication, 403 permission
    /// denied, 404 not found, 429 rate limit, 5xx API error); connection
    /// failures, timeouts, refusals and incomplete streams by variant.
    /// `None` for errors that are not model errors, including provider
    /// errors with another status (such as 409 or 422) and errors reported
    /// inside a stream, which LangChain's integrations re-raise unchanged.
    pub fn model_error_kind(&self) -> Option<ModelErrorKind> {
        if self.is_context_overflow() {
            return Some(ModelErrorKind::ContextOverflow);
        }
        match self {
            Self::Provider { status: Some(status), .. } => match status {
                400 => Some(ModelErrorKind::InvalidRequest),
                401 => Some(ModelErrorKind::Authentication),
                403 => Some(ModelErrorKind::PermissionDenied),
                404 => Some(ModelErrorKind::NotFound),
                429 => Some(ModelErrorKind::RateLimit),
                500.. => Some(ModelErrorKind::Api),
                _ => None,
            },
            Self::Transport { .. } => Some(ModelErrorKind::Connection),
            Self::Timeout(_) => Some(ModelErrorKind::Timeout),
            Self::ModelRefusal { .. } => Some(ModelErrorKind::Refusal),
            Self::IncompleteStream { .. } => Some(ModelErrorKind::IncompleteStream),
            _ => None,
        }
    }

    /// The LangChain error code of this error: `OUTPUT_PARSING_FAILURE` for
    /// [`Parse`](Self::Parse) (Python's `OutputParserException`); for
    /// [`Template`](Self::Template), [`InvalidInput`](Self::InvalidInput)
    /// and [`Config`](Self::Config), the code whose troubleshooting link
    /// [`create_message`] put in the message, as Python attaches
    /// `INVALID_PROMPT_INPUT` only to the prompt-input errors it builds
    /// that way (a missing variable, say, but not a malformed template);
    /// and LangChain.js's `MODEL_AUTHENTICATION`, `MODEL_NOT_FOUND` and
    /// `MODEL_RATE_LIMIT` for the matching
    /// [model errors](Self::model_error_kind).
    pub fn code(&self) -> Option<ErrorCode> {
        match self {
            Self::Parse(_) => return Some(ErrorCode::OutputParsingFailure),
            Self::Template(message) | Self::InvalidInput(message) | Self::Config(message) => {
                return ErrorCode::ALL.into_iter().find(|code| {
                    message.contains(&format!("{TROUBLESHOOTING_URL}{} ", code.as_str()))
                });
            }
            _ => {}
        }
        match self.model_error_kind()? {
            ModelErrorKind::Authentication => Some(ErrorCode::ModelAuthentication),
            ModelErrorKind::NotFound => Some(ErrorCode::ModelNotFound),
            ModelErrorKind::RateLimit => Some(ErrorCode::ModelRateLimit),
            _ => None,
        }
    }

    /// The reply attached to a [`ModelRefusal`](Self::ModelRefusal) or an
    /// [`IncompleteStream`](Self::IncompleteStream), Python's `raw_message`.
    pub fn raw_message(&self) -> Option<&AiMessage> {
        match self {
            Self::ModelRefusal { raw_message, .. } | Self::IncompleteStream { raw_message, .. } => {
                raw_message.as_deref()
            }
            _ => None,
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

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn provider(message: &str) -> Error {
        provider_with(Some(400), message)
    }

    fn provider_with(status: Option<u16>, message: &str) -> Error {
        Error::Provider {
            provider: "x".into(),
            status,
            message: message.into(),
            retryable: false,
            retry_after: None,
        }
    }

    #[test]
    fn context_overflow_is_recognized_by_provider_text() {
        assert!(
            provider("prompt is too long: 210000 tokens > 200000 maximum").is_context_overflow()
        );
        assert!(provider("{\"code\": \"context_length_exceeded\"}").is_context_overflow());
        assert!(
            provider("Your input exceeds the context window of this model").is_context_overflow()
        );
        assert!(provider("litellm.ContextWindowExceededError: x").is_context_overflow());
        assert!(!provider("rate limited").is_context_overflow());
        assert!(!Error::Config("prompt is too long".into()).is_context_overflow());
        let overflow = Error::context_overflow("too long");
        assert!(overflow.is_context_overflow());
        assert_eq!(overflow.to_string(), "too long");
        assert_eq!(overflow.model_error_kind(), Some(ModelErrorKind::ContextOverflow));
        assert_eq!(
            overflow.model_error_kind().map(ModelErrorKind::python_name),
            Some("ContextOverflowError")
        );
        assert!(!overflow.is_retryable());
        assert!(!crate::utils::default_retry_on(&overflow));
        assert_eq!(overflow.code(), None);
    }

    #[test]
    fn error_codes_match_python() {
        let values: Vec<&str> = ErrorCode::ALL.iter().map(|c| c.as_str()).collect();
        assert_eq!(
            values,
            [
                "INVALID_PROMPT_INPUT",
                "INVALID_TOOL_RESULTS",
                "MESSAGE_COERCION_FAILURE",
                "MODEL_AUTHENTICATION",
                "MODEL_NOT_FOUND",
                "MODEL_RATE_LIMIT",
                "OUTPUT_PARSING_FAILURE",
            ]
        );
        assert_eq!(ErrorCode::parse("MODEL_NOT_FOUND"), Some(ErrorCode::ModelNotFound));
        assert_eq!(ErrorCode::parse("nope"), None);
        assert_eq!(
            create_message("Failed to parse output", ErrorCode::OutputParsingFailure),
            "Failed to parse output\nFor troubleshooting, visit: \
             https://docs.langchain.com/oss/python/langchain/errors/OUTPUT_PARSING_FAILURE "
        );
    }

    #[test]
    fn provider_errors_are_classified_by_status() {
        for (status, kind) in [
            (400, ModelErrorKind::InvalidRequest),
            (401, ModelErrorKind::Authentication),
            (403, ModelErrorKind::PermissionDenied),
            (404, ModelErrorKind::NotFound),
            (429, ModelErrorKind::RateLimit),
            (500, ModelErrorKind::Api),
            (529, ModelErrorKind::Api),
        ] {
            assert_eq!(provider_with(Some(status), "x").model_error_kind(), Some(kind), "{status}");
        }
        assert_eq!(provider_with(Some(409), "x").model_error_kind(), None);
        assert_eq!(provider_with(Some(422), "x").model_error_kind(), None);
        assert_eq!(provider_with(None, "x").model_error_kind(), None);
        assert_eq!(
            provider_with(Some(400), "prompt is too long").model_error_kind(),
            Some(ModelErrorKind::ContextOverflow)
        );
        assert_eq!(
            provider_with(None, "input exceeds the context window").model_error_kind(),
            Some(ModelErrorKind::ContextOverflow)
        );
        let transport = Error::Transport { message: "reset".into(), retryable: true };
        assert_eq!(transport.model_error_kind(), Some(ModelErrorKind::Connection));
        assert_eq!(
            Error::Timeout(Duration::from_secs(1)).model_error_kind(),
            Some(ModelErrorKind::Timeout)
        );
        assert_eq!(Error::Parse("x".into()).model_error_kind(), None);
    }

    #[test]
    fn retryability_follows_the_python_classes() {
        let retryable: Vec<_> = [
            ModelErrorKind::Authentication,
            ModelErrorKind::PermissionDenied,
            ModelErrorKind::InvalidRequest,
            ModelErrorKind::NotFound,
            ModelErrorKind::RateLimit,
            ModelErrorKind::Api,
            ModelErrorKind::Connection,
            ModelErrorKind::Timeout,
            ModelErrorKind::ContextOverflow,
            ModelErrorKind::Refusal,
            ModelErrorKind::IncompleteStream,
        ]
        .into_iter()
        .filter(|k| k.is_retryable())
        .map(ModelErrorKind::python_name)
        .collect();
        assert_eq!(
            retryable,
            [
                "ModelRateLimitError",
                "ModelAPIError",
                "ModelConnectionError",
                "ModelTimeoutError",
                "IncompleteStreamError"
            ]
        );
    }

    #[test]
    fn context_overflow_keeps_its_cause() {
        use std::error::Error as _;
        let cause = provider("prompt is too long");
        let error = Error::context_overflow_from("still too long", cause);
        assert_eq!(error.to_string(), "still too long");
        assert!(error.is_context_overflow() && !error.is_retryable());
        let source = error.source().map(ToString::to_string);
        assert!(source.unwrap().contains("prompt is too long"));
        assert!(Error::context_overflow("x").source().is_none());
    }

    #[test]
    fn codes_are_attached() {
        assert_eq!(Error::Parse("x".into()).code(), Some(ErrorCode::OutputParsingFailure));
        // Python puts `INVALID_PROMPT_INPUT` only on prompt-input errors it
        // builds with `create_message`, not on every template error.
        assert_eq!(Error::Template("x".into()).code(), None);
        let missing = create_message("missing variable", ErrorCode::InvalidPromptInput);
        assert_eq!(Error::Template(missing.clone()).code(), Some(ErrorCode::InvalidPromptInput));
        assert_eq!(Error::InvalidInput(missing).code(), Some(ErrorCode::InvalidPromptInput));
        assert_eq!(provider_with(Some(401), "x").code(), Some(ErrorCode::ModelAuthentication));
        assert_eq!(provider_with(Some(404), "x").code(), Some(ErrorCode::ModelNotFound));
        assert_eq!(provider_with(Some(429), "x").code(), Some(ErrorCode::ModelRateLimit));
        assert_eq!(provider_with(Some(500), "x").code(), None);
        assert_eq!(Error::Config("x".into()).code(), None);
    }

    #[test]
    fn refusals_carry_the_reply() {
        let reply = AiMessage::default();
        let error = Error::from_refusal(Some("I can't"), Some("cyber"), reply.clone());
        assert_eq!(
            error.to_string(),
            "Model refused to produce the requested output (category='cyber'): I can't"
        );
        assert_eq!(error.raw_message(), Some(&reply));
        assert!(!error.is_retryable());
        assert_eq!(error.model_error_kind(), Some(ModelErrorKind::Refusal));
        let bare = Error::from_refusal(None, None, reply);
        assert_eq!(bare.to_string(), MODEL_REFUSAL_MESSAGE);
        let incomplete = Error::IncompleteStream {
            message: INCOMPLETE_STREAM_MESSAGE.into(),
            raw_message: None,
        };
        assert!(incomplete.is_retryable());
        assert_eq!(incomplete.model_error_kind(), Some(ModelErrorKind::IncompleteStream));
    }
}

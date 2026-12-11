//! LangGraph's error codes and the errors built with them, Python
//! `langgraph.errors`.

use langchain_core::Error;

/// Python `langgraph.errors.ErrorCode`. Each value names a page of
/// LangGraph's troubleshooting guide; see [`create_error_message`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorCode {
    /// `GRAPH_RECURSION_LIMIT`
    GraphRecursionLimit,
    /// `INVALID_CONCURRENT_GRAPH_UPDATE`
    InvalidConcurrentGraphUpdate,
    /// `INVALID_GRAPH_NODE_RETURN_VALUE`
    InvalidGraphNodeReturnValue,
    /// `MULTIPLE_SUBGRAPHS`
    MultipleSubgraphs,
    /// `INVALID_CHAT_HISTORY`
    InvalidChatHistory,
}

impl ErrorCode {
    /// The code as Python spells it, e.g. `INVALID_CONCURRENT_GRAPH_UPDATE`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::GraphRecursionLimit => "GRAPH_RECURSION_LIMIT",
            Self::InvalidConcurrentGraphUpdate => "INVALID_CONCURRENT_GRAPH_UPDATE",
            Self::InvalidGraphNodeReturnValue => "INVALID_GRAPH_NODE_RETURN_VALUE",
            Self::MultipleSubgraphs => "MULTIPLE_SUBGRAPHS",
            Self::InvalidChatHistory => "INVALID_CHAT_HISTORY",
        }
    }
}

/// Python `create_error_message`: the message, then a line with the
/// troubleshooting link of `code`.
pub fn create_error_message(message: &str, code: ErrorCode) -> String {
    format!(
        "{message}\nFor troubleshooting, visit: https://docs.langchain.com/oss/python/langgraph/\
         errors/{}",
        code.as_str()
    )
}

/// Python `InvalidUpdateError(message)`.
pub(crate) fn invalid_update(message: impl Into<String>) -> Error {
    Error::InvalidUpdate(message.into())
}

/// Python `InvalidUpdateError(create_error_message(message, code))`.
pub(crate) fn invalid_update_with(message: &str, code: ErrorCode) -> Error {
    Error::InvalidUpdate(create_error_message(message, code))
}

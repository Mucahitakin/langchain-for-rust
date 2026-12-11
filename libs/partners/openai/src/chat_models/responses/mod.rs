//! The Responses API (`/responses`), as `BaseChatOpenAI` uses it.

pub(crate) mod output;
pub(crate) mod request;
pub(crate) mod stream;

use langchain_core::ChatRequest;
use serde_json::{Map, Value};

/// Key of [`AiMessage::additional_kwargs`](langchain_core::AiMessage::additional_kwargs)
/// mapping each function call's `call_id` to its output item id (`fc_…`),
/// LangChain's `__openai_function_call_ids__`, so the item is sent back
/// with its id.
pub const FUNCTION_CALL_IDS: &str = "__openai_function_call_ids__";

/// Payload fields only the Responses API takes (`_use_responses_api`).
const RESPONSES_ONLY_FIELDS: &[&str] =
    &["context_management", "include", "previous_response_id", "reasoning", "text", "truncation"];

/// Model-level settings that make a model use the Responses API.
const RESPONSES_SETTINGS: &[&str] = &["context_management", "include", "reasoning", "truncation"];

/// Models served only by the Responses API (`_RESPONSES_API_ONLY_PREFIXES`).
const RESPONSES_ONLY_PREFIXES: &[&str] =
    &["gpt-5-pro", "gpt-5.2-pro", "gpt-5.4-pro", "gpt-5.5-pro", "gpt-5.6-sol"];

/// `_model_prefers_responses_api`.
fn model_prefers_responses(model: &str) -> bool {
    RESPONSES_ONLY_PREFIXES.iter().any(|p| model.starts_with(p)) || model.contains("codex")
}

/// What decides whether a request uses the Responses API.
pub(crate) struct Routing<'a> {
    pub use_responses_api: Option<bool>,
    /// Whether the decision may be inferred, as for OpenAI and Azure OpenAI.
    pub infer: bool,
    pub output_version: Option<&'a str>,
    pub use_previous_response_id: bool,
    pub model: &'a str,
    pub body_fields: &'a Map<String, Value>,
    pub request_fields: &'a Map<String, Value>,
    pub server_tools: &'a [Value],
}

impl Routing<'_> {
    /// `BaseChatOpenAI._use_responses_api(payload)`.
    pub fn uses_responses(&self, request: &ChatRequest) -> bool {
        if let Some(explicit) = self.use_responses_api {
            return explicit;
        }
        if !self.infer {
            return false;
        }
        let set = |name: &str| self.body_fields.get(name).is_some_and(|v| !v.is_null());
        let has_tools = !request.tools.is_empty() || !self.server_tools.is_empty();
        if self.output_version == Some("responses/v1")
            || RESPONSES_SETTINGS.iter().any(|f| set(f))
            || self.use_previous_response_id
            || model_prefers_responses(self.model)
            || (self.model.to_lowercase().starts_with("gpt-6") && has_tools)
        {
            return true;
        }
        let builtin = self
            .server_tools
            .iter()
            .any(|t| t.get("type").and_then(Value::as_str).is_some_and(|t| t != "function"));
        builtin
            || RESPONSES_ONLY_FIELDS
                .iter()
                .any(|f| self.body_fields.contains_key(*f) || self.request_fields.contains_key(*f))
    }
}

/// The Responses path that goes with a Chat Completions path: its
/// `/chat/completions` replaced with `/responses`, the query kept.
pub(crate) fn path_for(chat_path: &str) -> String {
    let (path, query) = match chat_path.split_once('?') {
        Some((path, query)) => (path, Some(query)),
        None => (chat_path, None),
    };
    let base = path.strip_suffix("/chat/completions").unwrap_or("");
    let mut out = format!("{base}/responses");
    if let Some(query) = query {
        out.push('?');
        out.push_str(query);
    }
    out
}

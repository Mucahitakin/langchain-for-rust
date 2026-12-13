//! LiteLLM, through a LiteLLM proxy (`ChatLiteLLM` with `api_base`).
//!
//! `langchain-litellm`'s `ChatLiteLLM` calls the `litellm` Python library,
//! which translates each request in-process for the provider the model
//! name prefix picks (`anthropic/...`, `bedrock/...`, ...). That library
//! is Python and is not ported. What is ported is the deployment that
//! works without it: a LiteLLM proxy server, which speaks OpenAI's Chat
//! Completions API and does the same translation on the server. Point
//! [`ChatLiteLLM`] at it (`LITELLM_API_BASE`, default
//! `http://localhost:4000`) with the proxy's key (`LITELLM_API_KEY`) and
//! the model name as configured there.
//!
//! As in Python, the output cap is `max_tokens`, reasoning arrives in
//! `reasoning_content`, and `with_structured_output` is `BaseChatModel`'s
//! (function calling).

use langchain_core::language_models::ToolChoice;
use langchain_core::{ChatRequest, Result, SecretString};
use langchain_openai::llm_string::Binding;
use langchain_openai::{ChatOpenAi, Compatibility, HttpConfig};

use crate::compat::{delegate_chat_model, openai_chat_model};

pub(crate) const API_KEY_VARIABLE: &str = "LITELLM_API_KEY";
pub(crate) const BASE_URL_VARIABLE: &str = "LITELLM_API_BASE";
pub(crate) const BASE_URL: &str = "http://localhost:4000";

pub(crate) const COMPAT: Compatibility = Compatibility {
    provider: "litellm",
    // `_lc_tool_call_to_openai_tool_call` writes `json.dumps(tool_call["args"])`.
    tool_call_arguments: langchain_openai::ToolCallArguments::Dumps,
    legacy_max_tokens: true,
    reasoning_field: Some("reasoning_content"),
    structured_output: langchain_core::language_models::StructuredOutputStyle::LANGCHAIN_CORE,
    ..Compatibility::openai()
};

openai_chat_model! {
    /// A model served by a LiteLLM proxy, for example
    /// `anthropic/claude-sonnet-4-5` or a proxy alias.
    ChatLiteLLM
}

delegate_chat_model!(ChatLiteLLM);

/// `ChatLiteLLM`'s `_identifying_params`.
const FIELDS: &[&str] = &[
    "model",
    "temperature",
    "top_p",
    "top_k",
    "n",
    "num_ctx",
    "use_responses_api",
    "use_previous_response_id",
    "max_tokens",
];

impl ChatLiteLLM {
    /// `ChatLiteLLM`'s `llm_string`. `None` for a Claude model that must call
    /// a tool: `litellm`'s model table may turn that into `auto`.
    fn python_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        let forced = matches!(
            call.tool_choice,
            Some(ToolChoice::Any | ToolChoice::Required | ToolChoice::Tool(_))
        );
        let model = langchain_core::ChatModel::model_name(&self.0);
        if forced && model.to_lowercase().contains("claude") {
            return None;
        }
        let binding = Binding { choice_must_exist: true, choice_always: true, ..Binding::KEYWORDS };
        let arguments = self
            .0
            .constructor_arguments(settings)?
            .rename("model_name", "model")
            .or("use_previous_response_id", false)
            .declare(FIELDS);
        let params =
            FIELDS.iter().map(|name| ((*name).to_owned(), arguments.value(name))).collect();
        binding.params(params, "litellm-chat", call, COMPAT.provider)
    }

    /// Creates a model on the proxy at `LITELLM_API_BASE`, or at
    /// `http://localhost:4000`.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        let base = std::env::var(BASE_URL_VARIABLE)
            .ok()
            .filter(|b| !b.trim().is_empty())
            .unwrap_or_else(|| BASE_URL.to_owned());
        Self::with_config(model, api_key, HttpConfig::new(base.trim_end_matches('/')))
    }

    /// Creates a model with the proxy key from `LITELLM_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates a model on a proxy at `config.base_url`.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        ChatOpenAi::compatible(model, api_key, config, COMPAT).map(Self)
    }
}

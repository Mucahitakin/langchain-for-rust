//! Perplexity Sonar chat models, which answer from a live web search.
//!
//! Perplexity serves its Sonar API in the Chat Completions format at
//! `https://api.perplexity.ai/chat/completions`, with the key from
//! `PERPLEXITY_API_KEY`. Differences from OpenAI:
//!
//! - Replies carry their sources. The top-level `citations`,
//!   `search_results`, `images`, `related_questions` and `videos` fields
//!   become the last block of the reply (see
//!   [`Compatibility`](langchain_openai::Compatibility#response-fields)); read
//!   them with [`citations`], [`search_results`], [`related_questions`] or
//!   [`response_fields`]. They are never sent back.
//! - The search is set per model with [`ChatPerplexity::with_search_domain_filter`],
//!   [`ChatPerplexity::with_search_recency_filter`],
//!   [`ChatPerplexity::with_search_mode`] and the other `with_` methods.
//! - There are no function tools: a request with tools fails with
//!   [`Error::InvalidInput`] before it is sent.
//! - The output cap is `max_tokens`. Usage arrives with the stream chunks
//!   without `stream_options`.
//! - `json_schema` response formats are enforced (on the usage tiers that
//!   have them), so [`ChatModel::supports_native_structured_output`] is `true`.
//! - Reasoning models (`sonar-reasoning-pro`) put their reasoning in `<think>`
//!   tags inside the text.
//! - Images are accepted by URL or inline.

use async_trait::async_trait;
use langchain_core::language_models::{ModelProfile, ModelProfileRegistry};
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Error, Result, SecretString};
use langchain_openai::llm_string::{Binding, Choice, SchemaFormat, Strict, constructor_takes};
use langchain_openai::{ChatOpenAi, Compatibility, HttpConfig};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::compat::openai_chat_model;

const API_KEY_VARIABLE: &str = "PERPLEXITY_API_KEY";
const BASE_URL: &str = "https://api.perplexity.ai";
/// Name of the provider, in errors and in the blocks of its replies.
pub const PROVIDER: &str = "perplexity";

const COMPAT: Compatibility = Compatibility {
    provider: PROVIDER,
    legacy_max_tokens: true,
    stream_usage_option: false,
    response_fields: &["citations", "search_results", "images", "related_questions", "videos"],
    message_names: false,
    // Its LangChain integration sends no tool extras.
    tool_extras: &[],
    // Images only, as before; its LangChain integration sends them as
    // `image_url` parts.
    media_types: langchain_openai::IMAGE_MEDIA_TYPES,
    // `ChatPerplexity.with_structured_output`: JSON schema only (the other
    // methods become it), `strict` dropped.
    structured_output: langchain_core::language_models::StructuredOutputStyle {
        default_method: langchain_core::language_models::StructuredOutputMethod::JsonSchema,
        function_calling: Some(langchain_core::language_models::StructuredOutputMethod::JsonSchema),
        unnamed_schema: true,
        json_mode: Some(langchain_core::language_models::StructuredOutputMethod::JsonSchema),
        strict_tools: false,
        strict_schema: false,
        openai_response_format: false,
        strict_rejected_with_json_mode: false,
        openai_refusals: false,
        ..langchain_core::language_models::StructuredOutputStyle::OPENAI
    },
    schema_strict: None,
    // Its LangChain integration sends no refusal content parts.
    refusal_parts: false,
    cumulative_stream_usage: true,
    ..Compatibility::openai()
};

/// How recent search results must be (`search_recency_filter`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchRecency {
    /// The last hour.
    Hour,
    /// The last day.
    Day,
    /// The last week.
    Week,
    /// The last month.
    Month,
    /// The last year.
    Year,
}

impl SearchRecency {
    fn as_str(self) -> &'static str {
        match self {
            Self::Hour => "hour",
            Self::Day => "day",
            Self::Week => "week",
            Self::Month => "month",
            Self::Year => "year",
        }
    }
}

/// Which sources to search (`search_mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchMode {
    /// The web (the default).
    Web,
    /// Academic papers.
    Academic,
    /// SEC filings.
    Sec,
}

impl SearchMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::Web => "web",
            Self::Academic => "academic",
            Self::Sec => "sec",
        }
    }
}

/// How much search context the model reads
/// (`web_search_options.search_context_size`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchContextSize {
    /// Least context, lowest cost.
    Low,
    /// The default.
    Medium,
    /// Most context.
    High,
}

impl SearchContextSize {
    fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

openai_chat_model! {
    /// A Perplexity Sonar chat model, for example `sonar` or `sonar-pro`.
    ChatPerplexity
}

impl ChatPerplexity {
    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates a model with the key from `PERPLEXITY_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates a model with a custom endpoint or limits.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        ChatOpenAi::compatible(model, api_key, config, COMPAT)
            .map(|model| Self(model.with_profile_lookup(profile_of)))
    }

    /// Searches only these domains (`search_domain_filter`); a domain that
    /// starts with `-` is excluded instead.
    pub fn with_search_domain_filter<I, S>(self, domains: I) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let domains: Vec<Value> = domains.into_iter().map(|d| Value::String(d.into())).collect();
        self.with_body_field("search_domain_filter", Value::Array(domains))
    }

    /// Searches only results from this period (`search_recency_filter`).
    pub fn with_search_recency_filter(self, recency: SearchRecency) -> Result<Self> {
        self.with_body_field("search_recency_filter", recency.as_str().into())
    }

    /// Searches only results published after a date in `MM/DD/YYYY` form
    /// (`search_after_date_filter`).
    pub fn with_search_after_date_filter(self, date: &str) -> Result<Self> {
        self.with_body_field("search_after_date_filter", date.into())
    }

    /// Searches only results published before a date in `MM/DD/YYYY` form
    /// (`search_before_date_filter`).
    pub fn with_search_before_date_filter(self, date: &str) -> Result<Self> {
        self.with_body_field("search_before_date_filter", date.into())
    }

    /// Chooses the sources to search (`search_mode`).
    pub fn with_search_mode(self, mode: SearchMode) -> Result<Self> {
        self.with_body_field("search_mode", mode.as_str().into())
    }

    /// Answers without searching (`disable_search`).
    pub fn with_disable_search(self, disabled: bool) -> Result<Self> {
        self.with_body_field("disable_search", disabled.into())
    }

    /// Returns images found by the search (`return_images`).
    pub fn with_return_images(self, enabled: bool) -> Result<Self> {
        self.with_body_field("return_images", enabled.into())
    }

    /// Returns follow-up questions (`return_related_questions`).
    pub fn with_return_related_questions(self, enabled: bool) -> Result<Self> {
        self.with_body_field("return_related_questions", enabled.into())
    }

    /// Sets the whole `web_search_options` object, for example
    /// `{"search_context_size": "high", "user_location": {"country": "US"}}`.
    /// Replaces an earlier [`with_search_context_size`](Self::with_search_context_size).
    pub fn with_web_search_options(self, options: Value) -> Result<Self> {
        self.with_body_field("web_search_options", options)
    }

    /// Sets `web_search_options` to `{"search_context_size": ...}`. Replaces
    /// earlier [`with_web_search_options`](Self::with_web_search_options).
    pub fn with_search_context_size(self, size: SearchContextSize) -> Result<Self> {
        self.with_web_search_options(json!({"search_context_size": size.as_str()}))
    }

    /// Sets `reasoning_effort`, such as `low` or `high`, for
    /// `sonar-deep-research`.
    pub fn with_reasoning_effort(self, effort: &str) -> Result<Self> {
        self.with_body_field("reasoning_effort", effort.into())
    }
}

/// LangChain's `_PROFILES` table as JSON, unchanged:
/// `libs/partners/perplexity/langchain_perplexity/data/_profiles.py` of
/// langchain-ai/langchain at commit `d614981` (2026-12-09), generated by the
/// `langchain-profiles` CLI from [models.dev](https://github.com/sst/models.dev)
/// (MIT License).
static PROFILES: ModelProfileRegistry =
    ModelProfileRegistry::from_json(include_str!("data/perplexity.json"));

/// The profile of `model`, matched exactly by name as LangChain's
/// `_get_default_model_profile` does.
fn profile_of(model: &str) -> Option<ModelProfile> {
    PROFILES.get(model)
}

fn check(request: &ChatRequest) -> Result<()> {
    if request.tools.is_empty() {
        Ok(())
    } else {
        Err(Error::InvalidInput("Perplexity's Sonar API does not take function tools".into()))
    }
}

#[async_trait]
impl ChatModel for ChatPerplexity {
    fn provider(&self) -> &str {
        PROVIDER
    }

    fn model_name(&self) -> &str {
        self.0.model_name()
    }

    fn profile(&self) -> Option<ModelProfile> {
        self.0.profile()
    }

    fn supports_native_structured_output(&self) -> bool {
        self.0.supports_native_structured_output()
    }

    fn structured_output_style(
        &self,
        request: &ChatRequest,
    ) -> langchain_core::language_models::StructuredOutputStyle {
        self.0.structured_output_style(request)
    }

    fn supports_media(&self, media_type: &str) -> bool {
        self.0.supports_media(media_type)
    }

    /// `ChatPerplexity`'s, which shows nothing of the model; `None` for a
    /// schema without a title or description.
    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        if !constructor_takes(settings) {
            return None;
        }
        let binding = Binding {
            choice: Choice::ToolNames,
            strict: Strict::InTools,
            schema: SchemaFormat::Unnamed,
            ..Binding::KEYWORDS
        };
        binding.params(serde_json::Map::new(), "perplexitychat", call, PROVIDER)
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        check(request)?;
        self.0.generate(request).await
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        check(request)?;
        self.0.stream(request).await
    }
}

/// The response fields Perplexity sent with a reply, by name (`citations`,
/// `search_results`, `images`, `related_questions`, `videos`).
pub fn response_fields(reply: &AiMessage) -> Option<&serde_json::Map<String, Value>> {
    langchain_openai::response_fields(&reply.content, PROVIDER)
}

fn strings<'a>(reply: &'a AiMessage, field: &str) -> Vec<&'a str> {
    response_fields(reply)
        .and_then(|fields| fields.get(field))
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default()
}

/// URLs of the sources of a reply, in the order the `[n]` markers in its
/// text refer to (the first is `[1]`).
pub fn citations(reply: &AiMessage) -> Vec<&str> {
    strings(reply, "citations")
}

/// Follow-up questions, when asked for with
/// [`ChatPerplexity::with_return_related_questions`].
pub fn related_questions(reply: &AiMessage) -> Vec<&str> {
    strings(reply, "related_questions")
}

/// One search result behind a reply.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[non_exhaustive]
pub struct SearchResult {
    /// Page title.
    #[serde(default)]
    pub title: String,
    /// Page address.
    pub url: String,
    /// Publication date, as Perplexity gives it.
    #[serde(default)]
    pub date: Option<String>,
    /// Date of the last update, as Perplexity gives it.
    #[serde(default)]
    pub last_updated: Option<String>,
    /// Excerpt of the page.
    #[serde(default)]
    pub snippet: Option<String>,
}

/// The search results behind a reply. Entries without a URL are skipped.
pub fn search_results(reply: &AiMessage) -> Vec<SearchResult> {
    response_fields(reply)
        .and_then(|fields| fields.get("search_results"))
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(|item| SearchResult::deserialize(item).ok()).collect())
        .unwrap_or_default()
}

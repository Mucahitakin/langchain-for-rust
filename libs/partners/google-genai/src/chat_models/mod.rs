//! `generateContent`.

mod llm_string;
pub(crate) mod request;
pub(crate) mod response;
pub(crate) mod settings;
pub(crate) mod stream;

pub use settings::GeminiSettings;

use async_trait::async_trait;
use langchain_core::language_models::{
    ModelProfile, StructuredOutputMethod, StructuredOutputStyle, StructuredToolChoice,
};
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig, chunk_stream, decode_sse};
use serde::Serialize;
use serde_json::{Map, Value};

use crate::{BASE_URL, PROVIDER, api_key_from_env, client, model_name, profiles};
use request::WireRequest;
use response::WireResponse;
use stream::Decoder;

/// Models that use fixed sampling defaults and reject a final model turn,
/// LangChain's `_FIXED_SAMPLING_AND_NO_PREFILL_MODELS`.
const FIXED_SAMPLING_AND_NO_PREFILL_MODELS: [&str; 7] = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
    "gemini-4-neon",
];

/// Gemini 2.5 models the Gemini API serves with another model, LangChain's
/// `_REROUTED_GEMINI_25_MODELS`.
const REROUTED_GEMINI_25_MODELS: [(&str, &str); 2] =
    [("gemini-2.5-flash", "gemini-3.5-flash-lite"), ("gemini-2.5-pro", "gemini-3.8-flash")];

/// LangChain's `_normalize_gemini_model_name`: lowercase, without a resource
/// path or a regional prefix such as `eu.`.
pub(crate) fn normalize_model_name(model: &str) -> String {
    let lower = model.to_lowercase();
    let last = lower.rsplit('/').next().unwrap_or_default();
    match last.split_once('.') {
        Some((region, rest))
            if region.len() >= 2
                && region.bytes().all(|b| b.is_ascii_lowercase())
                && (rest.starts_with("gemini-") || rest.starts_with("gemma-")) =>
        {
            rest.to_owned()
        }
        _ => last.to_owned(),
    }
}

/// LangChain's `_serving_model` on the Gemini API: the model that serves a
/// rerouted Gemini 2.5 model, or the model itself.
fn serving_model(model: &str) -> &str {
    let normalized = normalize_model_name(model);
    REROUTED_GEMINI_25_MODELS
        .iter()
        .find(|(name, _)| *name == normalized)
        .map_or(model, |(_, served)| *served)
}

/// LangChain's `_is_gemini_3_or_later`: the name has `gemini-` and a major
/// version of 3 or more.
fn is_gemini_3_or_later(model: &str) -> bool {
    normalize_model_name(model).split("gemini-").skip(1).any(|rest| {
        let digits = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
        rest[..digits].trim_start_matches('0').parse::<u64>().map_or(digits > 19, |n| n >= 3)
    })
}

/// LangChain's `_uses_fixed_sampling_and_disallows_prefill`: the normalized
/// name, without a `-NNN` version suffix, is in
/// [`FIXED_SAMPLING_AND_NO_PREFILL_MODELS`].
fn uses_fixed_sampling_and_disallows_prefill(model: &str) -> bool {
    let normalized = normalize_model_name(model);
    let bytes = normalized.as_bytes();
    let base = match bytes.len().checked_sub(4) {
        Some(at) if bytes[at] == b'-' && bytes[at + 1..].iter().all(u8::is_ascii_digit) => {
            &normalized[..at]
        }
        _ => normalized.as_str(),
    };
    !base.is_empty() && FIXED_SAMPLING_AND_NO_PREFILL_MODELS.contains(&base)
}

/// Prefix of tool call ids made up locally because the API sent none. Such
/// ids are never sent back.
const GENERATED_ID_PREFIX: &str = "lc_";

/// How deeply a Gemini model reasons, LangChain's `reasoning_effort` (alias
/// `thinking_level`). Support varies by model; see the profile's
/// `reasoning_effort_levels`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "UPPERCASE")]
#[non_exhaustive]
pub enum ThinkingLevel {
    /// Lowest available reasoning depth.
    Minimal,
    /// Minimizes latency and cost.
    Low,
    /// Balances latency and cost with reasoning depth.
    Medium,
    /// Maximizes reasoning depth.
    High,
    /// Extra-high reasoning depth. Sent as it is only to models whose profile
    /// lists `xhigh` in `reasoning_effort_levels`; others get
    /// [`High`](Self::High), as in LangChain.
    XHigh,
}

/// Thinking settings, LangChain's `reasoning_effort`, `thinking_budget` and
/// `include_thoughts`.
#[derive(Debug, Clone, Copy, Default)]
struct Thinking {
    level: Option<ThinkingLevel>,
    budget: Option<i64>,
    include_thoughts: Option<bool>,
}

/// A Gemini chat model, for example `gemini-3.8-flash`.
///
/// Replies carry a [`ContentBlock::Provider`](langchain_core::ContentBlock::Provider)
/// block with the model's raw parts, including thought signatures. Keep it in
/// the conversation: it is sent back verbatim, which multi-turn tool use needs.
#[derive(Clone)]
pub struct ChatGoogleGenerativeAi {
    http: HttpClient,
    model: String,
    /// The profile set with `with_profile`.
    profile: Option<ModelProfile>,
    thinking: Thinking,
    settings: GeminiSettings,
    /// `generation_config` given to the model, which is never sent.
    generation_config: Option<Map<String, Value>>,
    client: llm_string::ClientFields,
}

impl ChatGoogleGenerativeAi {
    /// Creates a model with default settings. A `models/` prefix is accepted.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates a model with the key from `GOOGLE_API_KEY`, or else `GEMINI_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &api_key_from_env()?)
    }

    /// Creates a model with a custom endpoint or limits.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        let model = model.into();
        Ok(Self {
            client: llm_string::ClientFields::new(&model, &config),
            http: client(api_key, config)?,
            model: model_name(model)?,
            profile: None,
            thinking: Thinking::default(),
            settings: GeminiSettings::default(),
            generation_config: None,
        })
    }

    /// Replaces the model's [profile](ChatModel::profile), LangChain's
    /// `profile=` argument. Without it, the profile is LangChain's data for
    /// the model name.
    #[must_use]
    pub fn with_profile(mut self, profile: ModelProfile) -> Self {
        self.profile = Some(profile);
        self
    }

    /// Sets the thinking level, LangChain's `reasoning_effort` (or
    /// `thinking_level`). It takes precedence over a
    /// [thinking budget](Self::with_thinking_budget).
    #[must_use]
    pub fn with_reasoning_effort(mut self, level: ThinkingLevel) -> Self {
        self.thinking.level = Some(level);
        self
    }

    /// Sets how many tokens the model may think with, LangChain's
    /// `thinking_budget` (`0` turns thinking off, `-1` lets the model decide).
    /// Ignored when a [thinking level](Self::with_reasoning_effort) is set.
    #[must_use]
    pub fn with_thinking_budget(mut self, budget: i64) -> Self {
        self.thinking.budget = Some(budget);
        self
    }

    /// Whether replies include the model's thought summaries, LangChain's
    /// `include_thoughts`.
    #[must_use]
    pub fn with_include_thoughts(mut self, include: bool) -> Self {
        self.thinking.include_thoughts = Some(include);
        self
    }

    /// Sets the generation settings beyond those of a request, such as
    /// `top_k`, safety settings, cached content or built-in tools; see
    /// [`GeminiSettings`]. Per-call values go in the request's provider
    /// options under `"google_genai"`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`](langchain_core::Error::InvalidInput) for a
    /// value out of range, with LangChain's message.
    pub fn with_settings(mut self, mut settings: GeminiSettings) -> Result<Self> {
        settings.validate()?;
        // LangChain's `_build_model_kwargs` moves an unknown constructor
        // argument to `model_kwargs`, which it never sends for this one.
        self.generation_config = settings.generation_config.take();
        if self.generation_config.is_some() {
            tracing::warn!(
                "WARNING! generation_config is not default parameter.\n                \
                 generation_config was transferred to model_kwargs.\n                Please \
                 confirm that generation_config is what you intended."
            );
        }
        self.settings = settings;
        Ok(self)
    }

    /// The number of tokens of `text`, LangChain's `get_num_tokens`: the
    /// `countTokens` API's `totalTokens` for one content with the text as
    /// its only part (0 when the reply has none).
    ///
    /// # Errors
    ///
    /// Transport and API errors.
    pub async fn get_num_tokens(&self, text: &str) -> Result<u64> {
        #[derive(serde::Deserialize)]
        struct Count {
            #[serde(rename = "totalTokens")]
            total_tokens: Option<u64>,
        }
        let path = format!("/models/{}:countTokens", self.model);
        let body = serde_json::json!({"contents": [{"parts": [{"text": text}]}]});
        let count: Count = self.http.post_json(&path, &body).await?;
        Ok(count.total_tokens.unwrap_or_default())
    }

    /// Whether the model takes a tool choice, LangChain's
    /// `_supports_tool_choice`: the profile's `tool_choice`, `true` when the
    /// profile or the field is absent.
    pub fn supports_tool_choice(&self) -> bool {
        self.profile().and_then(|profile| profile.tool_choice).unwrap_or(true)
    }

    /// The `thinkingConfig`, LangChain's `_build_thinking_config`.
    fn thinking_config(&self) -> Option<Value> {
        let Thinking { mut level, mut budget, include_thoughts } = self.thinking;
        if level == Some(ThinkingLevel::XHigh) {
            // Models without `xhigh` reject it, so the closest level is sent.
            let supports_xhigh = self
                .profile()
                .and_then(|profile| profile.reasoning_effort_levels)
                .is_some_and(|levels| levels.iter().any(|l| l == "xhigh"));
            if !supports_xhigh {
                level = Some(ThinkingLevel::High);
            }
        }
        // On the Gemini API, gemini-2.5-flash is served by a model that
        // rejects a zero budget but already thinks minimally.
        if budget == Some(0)
            && level.is_none()
            && normalize_model_name(&self.model) == "gemini-2.5-flash"
        {
            budget = None;
        }
        // The level takes precedence over the budget.
        if level.is_some() {
            budget = None;
        }
        let mut config = Map::new();
        if let Some(level) = level {
            config.insert("thinkingLevel".into(), serde_json::to_value(level).ok()?);
        }
        if let Some(budget) = budget {
            config.insert("thinkingBudget".into(), budget.into());
        }
        if let Some(include) = include_thoughts {
            config.insert("includeThoughts".into(), include.into());
        }
        (!config.is_empty()).then_some(Value::Object(config))
    }

    /// The request body. Models with fixed sampling (see
    /// [`uses_fixed_sampling_and_disallows_prefill`]) get no sampling
    /// settings, and a conversation that ends with a model turn is refused
    /// for them, as LangChain does.
    fn body<'a>(
        &self,
        request: &'a ChatRequest,
        downloads: &'a request::Downloads,
    ) -> Result<WireRequest<'a>> {
        let settings = self.settings.for_request(request, PROVIDER)?;
        if settings.labels.as_ref().is_some_and(|labels| !labels.is_empty()) {
            return Err(langchain_core::Error::InvalidInput(
                "labels parameter is not supported in Gemini API.".into(),
            ));
        }
        let mut body = WireRequest::new_with_downloads(request, PROVIDER, Some(downloads))?
            .with_settings(&settings, &self.model, false)?;
        if uses_fixed_sampling_and_disallows_prefill(serving_model(&self.model)) {
            if body.ends_with_model_turn() {
                return Err(langchain_core::Error::InvalidInput(format!(
                    "Model '{}' does not support model prefilling. The final request turn \
                     must be a user message or a function response.",
                    self.model
                )));
            }
            body = body.without_sampling(&self.model);
        }
        Ok(match self.thinking_config() {
            Some(config) => body.with_thinking_config(config),
            None => body,
        })
    }
}

#[async_trait]
impl ChatModel for ChatGoogleGenerativeAi {
    fn provider(&self) -> &str {
        PROVIDER
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    fn profile(&self) -> Option<ModelProfile> {
        self.profile.clone().or_else(|| profiles::lookup(&self.model))
    }

    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        self.python_llm_string(call, settings)
    }

    fn supports_native_structured_output(&self) -> bool {
        true
    }

    /// `ChatGoogleGenerativeAI.with_structured_output`: JSON schema by default
    /// (`response_json_schema`), JSON mode as its alias, and function calling
    /// naming the schema's tool when the profile allows a tool choice;
    /// `strict` dropped.
    fn structured_output_style(&self, _request: &ChatRequest) -> StructuredOutputStyle {
        let forced = self.profile().and_then(|p| p.tool_choice).unwrap_or(true);
        StructuredOutputStyle {
            default_method: StructuredOutputMethod::JsonSchema,
            tool_choice: if forced {
                StructuredToolChoice::Named
            } else {
                StructuredToolChoice::Auto
            },
            json_mode: Some(StructuredOutputMethod::JsonSchema),
            json_schema: Some(StructuredOutputMethod::JsonSchema),
            dict_schema_as_given: true,
            ..StructuredOutputStyle::LANGCHAIN_CORE
        }
    }

    /// Images, audio, video, PDF and plain text; see
    /// [`gemini::supports_media`](crate::gemini::supports_media).
    fn supports_media(&self, media_type: &str) -> bool {
        crate::gemini::supports_media(media_type)
    }

    /// `BaseLanguageModel.get_num_tokens_from_messages`, which
    /// `ChatGoogleGenerativeAI` keeps: for each message,
    /// [`get_num_tokens`](Self::get_num_tokens) of its buffer string
    /// (`Human: …`, `AI: …`), one `countTokens` call each, summed. Tools are
    /// ignored with LangChain's warning.
    async fn get_num_tokens_from_messages(
        &self,
        messages: &[langchain_core::Message],
        tools: Option<&[langchain_core::tools::ToolDefinition]>,
    ) -> Result<u64> {
        if tools.is_some() {
            tracing::warn!("Counting tokens in tool schemas is not yet supported. Ignoring tools.");
        }
        let mut total = 0;
        for message in messages {
            let text = langchain_core::prompts::get_buffer_string(
                std::slice::from_ref(message),
                "Human",
                "AI",
            );
            total += self.get_num_tokens(&text).await?;
        }
        Ok(total)
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        let path = format!("/models/{}:generateContent", self.model);
        let downloads = request::download_urls(&request.messages, &download_config()).await?;
        let body = self.body(request, &downloads)?;
        let response: WireResponse = self.http.post_json(&path, &body).await?;
        response.into_message(PROVIDER)
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let path = format!("/models/{}:streamGenerateContent?alt=sse", self.model);
        let downloads = request::download_urls(&request.messages, &download_config()).await?;
        let bytes = self.http.post_stream(&path, &self.body(request, &downloads)?).await?;
        let max = self.http.max_response_bytes();
        Ok(chunk_stream(decode_sse(bytes, max), Decoder::new(PROVIDER, max)))
    }
}

/// How data block URLs are downloaded: `requests.get` with its defaults,
/// here this crate's default timeouts and size limit.
fn download_config() -> HttpConfig {
    HttpConfig::new(BASE_URL)
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_names_normalize_like_langchain() {
        assert_eq!(normalize_model_name("EU.Gemini-2.5-Flash"), "gemini-2.5-flash");
        assert_eq!(normalize_model_name("x.gemini-2.5-flash"), "x.gemini-2.5-flash");
        assert_eq!(normalize_model_name("projects/p/models/gemini-3.6-flash"), "gemini-3.6-flash");
        assert!(is_gemini_3_or_later("models/gemini-3.5-flash"));
        assert!(is_gemini_3_or_later(serving_model("gemini-2.5-pro")));
        assert!(!is_gemini_3_or_later("gemini-2.5-flash-lite"));
        assert!(!is_gemini_3_or_later("gemini-flash-latest"));
        assert!(uses_fixed_sampling_and_disallows_prefill("gemini-3.6-flash-001"));
        assert!(uses_fixed_sampling_and_disallows_prefill("us.gemini-4-neon"));
        assert!(!uses_fixed_sampling_and_disallows_prefill("gemini-3.5-flash"));
        assert!(!uses_fixed_sampling_and_disallows_prefill("gemini-3.6-flash-01"));
        assert!(uses_fixed_sampling_and_disallows_prefill(serving_model("gemini-2.5-flash")));
        assert!(uses_fixed_sampling_and_disallows_prefill(serving_model("eu.gemini-2.5-pro")));
    }
}

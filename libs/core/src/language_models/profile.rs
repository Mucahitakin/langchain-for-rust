//! Model profiles: what a chat model can do, as LangChain's `ModelProfile`.
//!
//! A [`ModelProfile`] describes a model's context window, the media it
//! accepts and produces, and features such as tool calling and native
//! structured output. Integrations ship tables of them generated from
//! [models.dev](https://github.com/sst/models.dev) (MIT), held in a
//! [`ModelProfileRegistry`] and returned by [`ChatModel::profile`].
//!
//! Every field is optional, as in Python's `total=False` `TypedDict`: an
//! absent field means unknown. Keys this crate does not know are kept in
//! [`ModelProfile::extra`], like the `extra="allow"` of the Python types.
//!
//! This is a beta feature in LangChain; fields may change.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, OnceLock};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::{ChatModel, ChatRequest, ChunkStream};
use crate::messages::AiMessage;
use crate::{Error, Result};

/// A chat model's capabilities, LangChain's `ModelProfile`.
///
/// Serialized with Python's key names; absent fields are left out.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelProfile {
    // --- Model metadata ---
    /// Human-readable model name, such as `GPT-5`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Lifecycle status, such as `active` or `deprecated`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    /// Release date, ISO 8601 (`2025-06-01`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub release_date: Option<String>,
    /// Date the model was last updated, ISO 8601.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_updated: Option<String>,
    /// Whether the weights are openly available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open_weights: Option<bool>,

    // --- Input constraints ---
    /// Maximum context window, in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_input_tokens: Option<u64>,
    /// Whether text inputs are supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_inputs: Option<bool>,
    /// Whether image inputs are supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_inputs: Option<bool>,
    /// Whether images given by URL are supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_url_inputs: Option<bool>,
    /// Whether PDF inputs are supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pdf_inputs: Option<bool>,
    /// Whether audio inputs are supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_inputs: Option<bool>,
    /// Whether video inputs are supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_inputs: Option<bool>,
    /// Whether images can be part of a tool message's content.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_tool_message: Option<bool>,
    /// Whether PDFs can be part of a tool message's content.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pdf_tool_message: Option<bool>,

    // --- Output constraints ---
    /// Maximum output tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u64>,
    /// Whether the model reasons (chain of thought).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_output: Option<bool>,
    /// Reasoning-effort levels the model accepts, such as `low`, `medium`
    /// and `high`. Absent or empty if the effort is not configurable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort_levels: Option<Vec<String>>,
    /// The provider's documented default reasoning effort, if known. Not
    /// necessarily one of [`reasoning_effort_levels`](Self::reasoning_effort_levels).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort_default: Option<String>,
    /// Whether text outputs are supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_outputs: Option<bool>,
    /// Whether image outputs are supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_outputs: Option<bool>,
    /// Whether audio outputs are supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_outputs: Option<bool>,
    /// Whether video outputs are supported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_outputs: Option<bool>,

    // --- Tool calling ---
    /// Whether the model calls tools.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calling: Option<bool>,
    /// Whether a tool call can be forced (tool choice).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<bool>,
    /// Whether streamed replies carry properly structured tool call chunks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_streaming: Option<bool>,

    // --- Mid-conversation changes ---
    /// Whether a system message after the first turn is sent where it sits;
    /// absent or `false` means it may be moved into the leading system prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mid_conversation_system_messages: Option<bool>,
    /// Whether tools can be added mid-conversation through a message, leaving
    /// the prompt prefix unchanged. Implies
    /// [`mid_conversation_system_messages`](Self::mid_conversation_system_messages).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mid_conversation_tools: Option<bool>,

    // --- Structured output ---
    /// Whether the model supports native structured output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub structured_output: Option<bool>,

    // --- Other capabilities ---
    /// Whether the model accepts file attachments.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attachment: Option<bool>,
    /// Whether the model takes a temperature.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<bool>,
    /// Provider-advertised prompt caching: absent means unknown,
    /// [`ProfileCache::Supported`]`(false)` unsupported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache: Option<ProfileCache>,

    /// Keys not declared above, kept as they are.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl ModelProfile {
    /// An empty profile, to fill in field by field.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether no field is set, as an empty dict in Python. Integrations
    /// return `None` instead of an empty profile, as Python's `... or None`.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Reads a profile from a JSON object with Python's key names, as a
    /// `profile=` dict would be given.
    pub fn from_value(value: Value) -> Result<Self> {
        serde_json::from_value(value)
            .map_err(|e| Error::InvalidInput(format!("not a model profile: {e}")))
    }
}

/// The `cache` field of a profile: `false`, or what caching is offered.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ProfileCache {
    /// `false`: no prompt caching. (`true` is not used by the data.)
    Supported(bool),
    /// The supported caching mechanisms.
    Policy(Box<CachePolicy>),
}

/// Supported prompt-cache mechanisms; omitted details are unknown.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CachePolicy {
    /// Automatic caching: a support flag, or retention and token limits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub implicit: Option<CacheMechanism>,
    /// Opt-in caching: a support flag, or retention and breakpoint limits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explicit: Option<CacheMechanism>,
    /// Keys not declared above.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// One caching mechanism: whether it is supported, or its details.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum CacheMechanism {
    /// Supported (`true`) without further details, or unsupported (`false`).
    Supported(bool),
    /// Supported, with these details.
    Details(Box<CacheDetails>),
}

/// Details of a caching mechanism, Python's `ImplicitCachePolicy` and
/// `ExplicitCachePolicy` (whose extra fields only apply to explicit caching).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CacheDetails {
    /// Supported retention durations, such as `5m` or `1h`; not an active TTL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl: Option<Vec<String>>,
    /// Minimum cacheable prefix length, in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_tokens: Option<u64>,
    /// Maximum number of explicit cache breakpoints per request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_breakpoints: Option<u64>,
    /// Cacheable sections, such as `tools`, `system` or `messages`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub targets: Option<Vec<String>>,
    /// Keys not declared above.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Profiles by model name, Python's `ModelProfileRegistry`: an embedded JSON
/// object parsed on first use.
pub struct ModelProfileRegistry {
    source: &'static str,
    parsed: OnceLock<HashMap<String, ModelProfile>>,
}

impl ModelProfileRegistry {
    /// A registry over a JSON object that maps model names to profiles,
    /// usually from `include_str!`. It is parsed on first use, one entry at
    /// a time: an entry that is not a valid profile is left out, and the
    /// registry is empty only if the source is not a JSON object.
    pub const fn from_json(source: &'static str) -> Self {
        Self { source, parsed: OnceLock::new() }
    }

    fn profiles(&self) -> &HashMap<String, ModelProfile> {
        self.parsed.get_or_init(|| parse_profiles(self.source))
    }

    /// The profile of `model`, matched exactly as Python's `dict.get`. An
    /// empty profile counts as none.
    pub fn get(&self, model: &str) -> Option<ModelProfile> {
        self.profiles().get(model).filter(|p| !p.is_empty()).cloned()
    }

    /// The number of models.
    pub fn len(&self) -> usize {
        self.profiles().len()
    }

    /// Whether there are no models.
    pub fn is_empty(&self) -> bool {
        self.profiles().is_empty()
    }

    /// The model names, in no particular order.
    pub fn model_names(&self) -> impl Iterator<Item = &str> {
        self.profiles().keys().map(String::as_str)
    }
}

/// The entries of `source` that are valid profiles.
fn parse_profiles(source: &str) -> HashMap<String, ModelProfile> {
    let Ok(entries) = serde_json::from_str::<Map<String, Value>>(source) else {
        return HashMap::new();
    };
    entries
        .into_iter()
        .filter_map(|(model, profile)| {
            serde_json::from_value::<ModelProfile>(profile).ok().map(|profile| (model, profile))
        })
        .collect()
}

impl fmt::Debug for ModelProfileRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelProfileRegistry").finish_non_exhaustive()
    }
}

/// A chat model with its profile replaced, as Python's `profile=` argument
/// does for any chat model, including those from `init_chat_model`. All
/// else goes to the inner model.
pub struct WithProfile<M: ?Sized = dyn ChatModel> {
    inner: Arc<M>,
    profile: ModelProfile,
}

impl<M: ?Sized> WithProfile<M> {
    /// Wraps `inner`, whose profile becomes `profile`.
    pub fn new(inner: Arc<M>, profile: ModelProfile) -> Self {
        Self { inner, profile }
    }

    /// The wrapped model.
    pub fn inner(&self) -> &Arc<M> {
        &self.inner
    }
}

impl<M: ?Sized> Clone for WithProfile<M> {
    fn clone(&self) -> Self {
        Self { inner: Arc::clone(&self.inner), profile: self.profile.clone() }
    }
}

#[async_trait]
impl<M: ChatModel + ?Sized> ChatModel for WithProfile<M> {
    fn provider(&self) -> &str {
        self.inner.provider()
    }

    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    fn profile(&self) -> Option<ModelProfile> {
        Some(self.profile.clone())
    }

    fn supports_native_structured_output(&self) -> bool {
        self.inner.supports_native_structured_output()
    }

    fn structured_output_style(
        &self,
        request: &crate::language_models::ChatRequest,
    ) -> crate::language_models::StructuredOutputStyle {
        self.inner.structured_output_style(request)
    }

    fn llm_string(
        &self,
        call: &crate::language_models::ChatRequest,
        settings: &crate::language_models::ChatRequest,
    ) -> Option<String> {
        self.inner.llm_string(call, settings)
    }

    fn supports_media(&self, media_type: &str) -> bool {
        self.inner.supports_media(media_type)
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        self.inner.generate(request).await
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        self.inner.stream(request).await
    }

    async fn get_num_tokens_from_messages(
        &self,
        messages: &[crate::Message],
        tools: Option<&[crate::tools::ToolDefinition]>,
    ) -> Result<u64> {
        self.inner.get_num_tokens_from_messages(messages, tools).await
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    static TABLE: ModelProfileRegistry = ModelProfileRegistry::from_json(
        r#"{"a": {"max_input_tokens": 10, "cache": false, "new_key": 1},
            "b": {"cache": {"implicit": true, "explicit": {"ttl": ["5m"], "max_breakpoints": 4}}},
            "empty": {}}"#,
    );

    #[test]
    fn parses_and_looks_up_exactly() {
        assert_eq!(TABLE.len(), 3);
        let a = TABLE.get("a").unwrap();
        assert_eq!(a.max_input_tokens, Some(10));
        assert_eq!(a.cache, Some(ProfileCache::Supported(false)));
        assert_eq!(a.extra.get("new_key"), Some(&json!(1)));
        assert!(TABLE.get("A").is_none());
        assert!(TABLE.get("empty").is_none());
        let Some(ProfileCache::Policy(policy)) = TABLE.get("b").unwrap().cache else {
            panic!("expected a policy");
        };
        assert_eq!(policy.implicit, Some(CacheMechanism::Supported(true)));
        let Some(CacheMechanism::Details(explicit)) = policy.explicit else {
            panic!("expected details");
        };
        assert_eq!(explicit.max_breakpoints, Some(4));
    }

    #[test]
    fn round_trips_with_python_keys() {
        let value = json!({"max_input_tokens": 5, "tool_calling": true, "x": "y"});
        let profile = ModelProfile::from_value(value.clone()).unwrap();
        assert_eq!(serde_json::to_value(&profile).unwrap(), value);
        assert!(ModelProfile::new().is_empty());
    }

    #[test]
    fn broken_json_is_an_empty_registry() {
        static BROKEN: ModelProfileRegistry = ModelProfileRegistry::from_json("{");
        assert!(BROKEN.is_empty());
        assert!(BROKEN.get("a").is_none());
    }

    #[test]
    fn one_bad_entry_does_not_empty_the_registry() {
        static MIXED: ModelProfileRegistry = ModelProfileRegistry::from_json(
            r#"{"good": {"max_input_tokens": 10}, "bad": {"max_input_tokens": "many"},
                "worse": 3}"#,
        );
        assert_eq!(MIXED.len(), 1);
        assert_eq!(MIXED.get("good").unwrap().max_input_tokens, Some(10));
        assert!(MIXED.get("bad").is_none());
    }
}

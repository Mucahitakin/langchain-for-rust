//! NVIDIA AI endpoints, `langchain-nvidia-ai-endpoints`'s `ChatNVIDIA`.
//!
//! NVIDIA serves OpenAI's Chat Completions API at
//! `https://integrate.api.nvidia.com/v1` (or a self-hosted NIM at
//! `NVIDIA_BASE_URL`), with the key from `NVIDIA_API_KEY`. As `ChatNVIDIA`
//! does:
//!
//! - The output cap is `max_tokens`, 1024 unless the request sets it
//!   (8192 for `nvidia/nemotron-3.5-super-vl-120b-a12b`).
//! - Streams ask for usage with `stream_options`, except for `nv-vlm` and
//!   `qa` models (see [`model_info`]).
//! - `reasoning_content` and `reasoning` fields go to `additional_kwargs`
//!   under their names, with `_reasoning_api_fields` listing them. Without
//!   a `reasoning_content` field, reasoning in `<think>...</think>` tags
//!   (or before a lone `</think>`) of the text is copied to
//!   `additional_kwargs["reasoning_content"]`; the tags stay in the text,
//!   and are removed from it in structured output.
//! - `tool_choice` `"any"` is sent as `"required"`.
//! - Structured output asks first for a strict `json_schema` response
//!   format; if the server rejects it, it retries with a top-level
//!   `guided_json`, then with `nvext: {"guided_json": ...}`, as the
//!   fallback chain of `with_structured_output` does.
//! - Images given as `data:image/<type>;asset_id,<id>` name assets
//!   uploaded to NVCF; their ids go in the `NVCF-INPUT-ASSET-REFERENCES`
//!   header.
//! - [`with_thinking_mode`](ChatNvidia::with_thinking_mode) uses the model
//!   table: its chat template parameters, or its system prompt prefixes.
//!
//! - `nv-vlm` models get `image_url` as the URL string, as
//!   `_nv_vlm_adjust_input` sends it.
//!
//! Python's package uploads no assets: ids come in `data:image/...;asset_id,`
//! URLs the caller made, as here. As `_nv_vlm_adjust_input` does for
//! `vlm` and `nv-vlm` models, an image's `detail` must be `auto`, `low` or
//! `high`.

use std::borrow::Cow;

use langchain_core::{
    AiMessage, ChatModel, ChatRequest, ContentBlock, Message, Result, SecretString,
};
use langchain_openai::{ChatOpenAi, Compatibility, HttpConfig};
use serde_json::{Value, json};

pub(crate) const API_KEY_VARIABLE: &str = "NVIDIA_API_KEY";
pub(crate) const BASE_URL_VARIABLE: &str = "NVIDIA_BASE_URL";
pub(crate) const BASE_URL: &str = "https://integrate.api.nvidia.com/v1";
/// `default_hosted_model_name`.
pub const DEFAULT_MODEL: &str = "nvidia/nemotron-3.5-lightning-30b-a3b";
const PROVIDER: &str = "nvidia";
const REASONING_FIELDS: &[&str] = &["reasoning_content", "reasoning"];

pub(crate) const COMPAT: Compatibility = Compatibility {
    provider: PROVIDER,
    // `convert_message_to_dict` sends `additional_kwargs["tool_calls"]` as
    // the server sent them.
    raw_tool_calls: true,
    legacy_max_tokens: true,
    reasoning_kwargs: REASONING_FIELDS,
    any_choice: "required",
    media_types: langchain_openai::IMAGE_MEDIA_TYPES,
    structured_output: langchain_core::language_models::StructuredOutputStyle::BASE_OPENAI,
    ..Compatibility::openai()
};

/// How a model switches thinking on and off, from `_statics.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Thinking {
    /// `chat_template_kwargs: {"enable_thinking": bool}`.
    EnableThinking,
    /// `chat_template_kwargs: {"thinking": bool}`.
    ThinkingFlag,
    /// `chat_template_kwargs: {"thinking_mode": "enabled" | "disabled"}`.
    ThinkingMode,
    /// `reasoning_effort: "high"` on, unset off.
    ReasoningEffort,
    /// System prompt prefixes (`thinking_prefix`, `no_thinking_prefix`).
    Prefix(&'static str, &'static str),
}

/// A model of `ChatNVIDIA`'s table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelInfo {
    /// `id`.
    pub id: &'static str,
    /// `model_type`: `chat`, `vlm`, `nv-vlm` or `qa`.
    pub model_type: &'static str,
    /// `supports_tools`.
    pub supports_tools: bool,
    /// `supports_structured_output`.
    pub supports_structured_output: bool,
    /// How thinking is switched, for models with `supports_thinking`.
    pub thinking: Option<Thinking>,
}

const fn m(
    id: &'static str,
    model_type: &'static str,
    supports_tools: bool,
    supports_structured_output: bool,
    thinking: Option<Thinking>,
) -> ModelInfo {
    ModelInfo { id, model_type, supports_tools, supports_structured_output, thinking }
}

use Thinking::{EnableThinking as A, Prefix, ThinkingFlag as B, ThinkingMode as C};
const DETAILED: Thinking = Prefix("/detailed thinking on", "/detailed thinking off");
const THINK: Thinking = Prefix("/think", "/no_think");

/// The entries of the chat, VLM and QA tables that differ from a plain
/// `chat` model without tools, structured output or thinking (any other
/// model id behaves as such a model, as in Python).
pub const MODELS: &[ModelInfo] = &[
    m("ibm/granite-3.3-8b-instruct", "chat", true, false, Some(A)),
    m("mistralai/codestral-22b-instruct-v0.1", "chat", false, true, None),
    m("google/gemma-3n-e2b-it", "vlm", false, false, None),
    m("google/gemma-3n-e4b-it", "vlm", false, false, None),
    m("nv-mistralai/mistral-nemo-12b-instruct", "chat", true, true, None),
    m("meta/llama-3.1-8b-instruct", "chat", true, true, None),
    m("meta/llama-3.1-70b-instruct", "chat", true, true, None),
    m("meta/llama-3.1-405b-instruct", "chat", true, true, None),
    m("mistralai/mistral-medium-3-instruct", "vlm", false, false, None),
    m("mistralai/mistral-nemotron", "chat", true, false, None),
    m("mistralai/mistral-small-3.1-24b-instruct-2503", "vlm", true, false, None),
    m("microsoft/phi-4-mini-instruct", "chat", true, false, None),
    m("microsoft/phi-4-multimodal-instruct", "vlm", false, false, None),
    m("meta/llama-3.2-1b-instruct", "chat", true, true, None),
    m("meta/llama-3.2-3b-instruct", "chat", true, true, None),
    m("institute-of-science-tokyo/llama-3.1-swallow-8b-instruct-v0.1", "chat", false, true, None),
    m("institute-of-science-tokyo/llama-3.1-swallow-70b-instruct-v0.1", "chat", false, true, None),
    m("nvidia/nemotron-4-mini-hindi-4b-instruct", "chat", false, true, None),
    m("nvidia/llama-3.1-nemoguard-8b-content-safety", "chat", false, true, None),
    m("meta/llama-3.3-70b-instruct", "chat", true, true, None),
    m("qwen/qwen3-235b-a22b", "chat", true, false, Some(A)),
    m("qwen/qwq-32b", "chat", true, false, None),
    m("deepseek-ai/deepseek-r1-0528", "chat", true, false, None),
    m("nvidia/llama-3.1-nemotron-nano-8b-v1", "chat", false, false, Some(DETAILED)),
    m("nvidia/llama-3.1-nemotron-nano-4b-v1.1", "chat", true, false, Some(DETAILED)),
    m("nvidia/llama-3.1-nemotron-ultra-253b-v1", "chat", true, false, Some(DETAILED)),
    m("nvidia/llama-3.3-nemotron-super-49b-v1", "chat", true, true, Some(DETAILED)),
    m("nvidia/llama-3.3-nemotron-super-49b-v1.5", "chat", true, true, Some(THINK)),
    m("moonshotai/kimi-k2-instruct", "chat", true, true, None),
    m("openai/gpt-oss-20b", "chat", true, true, None),
    m("openai/gpt-oss-120b", "chat", true, true, None),
    m("nvidia/nvidia-nemotron-nano-9b-v2", "chat", true, true, Some(THINK)),
    m("deepseek-ai/deepseek-v3.1", "chat", false, false, Some(A)),
    m("bytedance/seed-oss-36b-instruct", "chat", true, true, None),
    m("moonshotai/kimi-k2-instruct-0905", "chat", true, true, None),
    m("qwen/qwen3-next-80b-a3b-instruct", "chat", true, true, None),
    m("qwen/qwen3-next-80b-a3b-thinking", "chat", true, true, None),
    m("deepseek-ai/deepseek-v3.1-terminus", "chat", true, true, Some(A)),
    m("minimaxai/minimax-m2", "chat", true, true, None),
    m("moonshotai/kimi-k2-thinking", "chat", true, true, None),
    m("nvidia/nemotron-3-nano-30b-a3b", "chat", true, true, Some(A)),
    m("nvidia/nemotron-3.5-lightning-30b-a3b", "chat", true, true, Some(A)),
    m("meta/muse-glimmer-30b", "chat", true, false, None),
    m("deepseek-ai/deepseek-v3.2", "chat", true, true, Some(A)),
    m("stepfun-ai/step-3.5-flash", "chat", true, true, None),
    m("nvidia/nemotron-3-super-120b-a12b", "chat", true, true, Some(A)),
    m("nvidia/nemotron-3.5-super-vl-120b-a12b", "vlm", true, true, Some(A)),
    m("google/gemma-4-31b-it", "chat", true, false, Some(A)),
    m("z-ai/glm4.7", "chat", true, false, Some(A)),
    m("z-ai/glm5", "chat", true, false, Some(A)),
    m("z-ai/glm-5.1", "chat", true, false, Some(A)),
    m("deepseek-ai/deepseek-v4-pro", "chat", true, true, Some(B)),
    m("deepseek-ai/deepseek-v4-flash", "chat", true, true, Some(B)),
    m("nvidia/nemotron-3-ultra-550b-a55b", "chat", true, true, Some(A)),
    m("minimaxai/minimax-m3", "chat", false, false, Some(C)),
    m("google/paligemma", "nv-vlm", false, false, None),
    m("microsoft/phi-3-vision-128k-instruct", "nv-vlm", false, false, None),
    m("microsoft/phi-3.5-vision-instruct", "vlm", false, false, None),
    m("nvidia/nvclip", "vlm", false, false, None),
    m("meta/llama-3.2-11b-vision-instruct", "vlm", false, false, None),
    m("meta/llama-3.2-90b-vision-instruct", "vlm", false, false, None),
    m("meta/llama-4-maverick-17b-128e-instruct", "vlm", false, false, None),
    m("meta/llama-4-scout-17b-16e-instruct", "vlm", false, false, None),
    m("nvidia/llama-3.1-nemotron-nano-vl-8b-v1", "vlm", false, false, None),
    m("mistralai/ministral-14b-instruct-2512", "vlm", false, false, None),
    m("mistralai/ministral-3-14b-instruct-2512", "vlm", true, false, None),
    m("mistralai/mistral-large-3-675b-instruct-2512", "vlm", false, false, None),
    m("moonshotai/kimi-k2.5", "vlm", true, false, Some(A)),
    m("nvidia/nemotron-nano-12b-v2-vl", "vlm", false, false, Some(THINK)),
    m("qwen/qwen3.5-397b-a17b", "vlm", false, false, Some(A)),
    m("qwen/qwen3.5-122b-a10b", "vlm", true, false, Some(A)),
    m("mistralai/mistral-small-4-119b-2603", "vlm", false, false, Some(Thinking::ReasoningEffort)),
    m("nvidia/ising-calibration-1-35b-a3b", "vlm", false, false, Some(A)),
    m("moonshotai/kimi-k2.6", "vlm", true, false, Some(B)),
    m("stepfun-ai/step-3.7-flash", "vlm", true, false, None),
    m("nvidia/ising-calibration-1.5-31b", "vlm", false, false, None),
    m("nvidia/llama3-chatqa-1.5-8b", "qa", false, false, None),
];

/// The table entry of `model`, if it has one.
pub fn model_info(model: &str) -> Option<&'static ModelInfo> {
    MODELS.iter().find(|info| info.id == model)
}

/// An NVIDIA-hosted or NIM chat model, for example
/// `meta/llama-3.3-70b-instruct`.
#[derive(Clone)]
pub struct ChatNvidia(ChatOpenAi, Option<bool>);

crate::compat::delegate_chat_model!(ChatNvidia, hooks);

impl ChatNvidia {
    /// Creates a model at `NVIDIA_BASE_URL` if set, else at NVIDIA's API
    /// catalog.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        let base = std::env::var(BASE_URL_VARIABLE)
            .ok()
            .filter(|b| !b.trim().is_empty())
            .unwrap_or_else(|| BASE_URL.to_owned());
        Self::with_config(model, api_key, HttpConfig::new(base.trim_end_matches('/')))
    }

    /// Creates a model with the key from `NVIDIA_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates a model with a custom endpoint or limits.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        let model = model.into();
        let mut compat = COMPAT;
        let model_type = model_info(&model).map(|i| i.model_type);
        if matches!(model_type, Some("nv-vlm" | "qa")) {
            compat.stream_usage_option = false;
        }
        // `_nv_vlm_adjust_input`: `nv-vlm` models take `image_url` as a string.
        compat.image_url_string = model_type == Some("nv-vlm");
        Ok(Self(ChatOpenAi::compatible(model, api_key, config, compat)?, None))
    }

    /// Sends a body field with every request (`model_kwargs`).
    pub fn with_body_field(self, name: impl Into<String>, value: Value) -> Result<Self> {
        Ok(Self(self.0.with_body_field(name, value)?, self.1))
    }

    /// Sends a header with every request.
    pub fn with_header(self, name: &'static str, value: &str) -> Result<Self> {
        Ok(Self(self.0.with_header(name, value)?, self.1))
    }

    /// Replaces the model's profile.
    #[must_use]
    pub fn with_profile(self, profile: langchain_core::language_models::ModelProfile) -> Self {
        Self(self.0.with_profile(profile), self.1)
    }

    /// `with_thinking_mode(enabled)`: the model's chat template parameters
    /// are sent, or its thinking prefix goes into the system prompt.
    /// Models without thinking in the table are left unchanged.
    pub fn with_thinking_mode(self, enabled: bool) -> Result<Self> {
        let thinking = model_info(self.0.model_name()).and_then(|i| i.thinking);
        let model = match thinking {
            Some(A) => {
                self.with_body_field("chat_template_kwargs", json!({"enable_thinking": enabled}))?
            }
            Some(B) => {
                self.with_body_field("chat_template_kwargs", json!({"thinking": enabled}))?
            }
            Some(C) => self.with_body_field(
                "chat_template_kwargs",
                json!({"thinking_mode": if enabled { "enabled" } else { "disabled" }}),
            )?,
            Some(Thinking::ReasoningEffort) if enabled => {
                self.with_body_field("reasoning_effort", "high".into())?
            }
            _ => self,
        };
        Ok(Self(model.0, Some(enabled)))
    }

    /// `ChatNVIDIA`'s `llm_string`, which shows nothing of the model but the
    /// bound thinking mode.
    fn python_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        use langchain_openai::llm_string::{Binding, constructor_takes, finish_params};

        if !constructor_takes(settings) {
            return None;
        }
        let binding = Binding { choice_must_exist: true, choice_always: true, ..Binding::KEYWORDS };
        let mut kwargs = binding.kwargs(call, PROVIDER)?;
        if let Some(enabled) = self.1 {
            kwargs.insert("thinking_mode".into(), enabled.into());
        }
        let llm_type = "chat-nvidia-ai-playground";
        Some(finish_params(serde_json::Map::new(), llm_type, kwargs, &call.stop))
    }

    /// The table's prefix, default `max_tokens`, and NVCF asset references.
    fn prepare<'a>(&self, request: &'a ChatRequest) -> Result<Cow<'a, ChatRequest>> {
        if model_info(self.0.model_name()).is_some_and(|i| i.model_type.contains("vlm")) {
            check_image_detail(&request.messages)?;
        }
        let mut request = Cow::Borrowed(request);
        if request.messages.iter().any(|m| match m {
            Message::Human { content, .. } => {
                !matches!(content.as_slice(), [ContentBlock::Text { .. }])
            }
            // List content, `[]` included.
            message @ Message::System { .. } => message.is_list_content(),
            Message::Tool(tool) => tool.is_multimodal(),
            _ => false,
        }) {
            normalize_messages(&mut request.to_mut().messages)?;
        }
        if request.max_tokens.is_none() {
            let cap = if self.0.model_name() == "nvidia/nemotron-3.5-super-vl-120b-a12b" {
                8192
            } else {
                1024
            };
            request.to_mut().max_tokens = Some(cap);
        }
        let prefix = match (model_info(self.0.model_name()).and_then(|i| i.thinking), self.1) {
            (Some(Prefix(on, _)), Some(true)) => Some(on),
            (Some(Prefix(_, off)), Some(false)) => Some(off),
            _ => None,
        };
        if let Some(prefix) = prefix {
            let messages = &mut request.to_mut().messages;
            match messages.iter_mut().find(|m| matches!(m, Message::System { .. })) {
                Some(Message::System { content, content_blocks, list_content, .. }) => {
                    *content = format!("{content}\n{prefix}");
                    content_blocks.clear();
                    *list_content = false;
                }
                _ => messages.insert(0, Message::system(prefix)),
            }
        }
        Ok(request)
    }

    /// `_custom_postprocess` of a reply.
    fn finish(&self, mut message: AiMessage) -> Result<AiMessage> {
        let fields: Vec<Value> = REASONING_FIELDS
            .iter()
            .filter(|f| message.additional_kwargs.contains_key(**f))
            .map(|f| Value::from(*f))
            .collect();
        if !fields.is_empty() {
            message.additional_kwargs.insert("_reasoning_api_fields".into(), Value::Array(fields));
        }
        if !message.additional_kwargs.contains_key("reasoning_content")
            && let Some(reasoning) = think_tags(&message.text())
        {
            message.additional_kwargs.insert("reasoning_content".into(), reasoning.into());
        }
        Ok(message)
    }

    /// Asset ids of `data:image/<type>;asset_id,<id>` URLs in the request.
    fn assets(request: &ChatRequest) -> Vec<String> {
        let mut ids = Vec::new();
        let value = serde_json::to_value(&request.messages).unwrap_or(Value::Null);
        collect_assets(&value, &mut ids);
        ids
    }

    /// `generate` with the asset header and the structured output fallbacks.
    async fn hooked_generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        let request = self.prepare(request)?;
        let assets = Self::assets(&request);
        let inner = if assets.is_empty() {
            Cow::Borrowed(&self.0)
        } else {
            Cow::Owned(
                self.0.clone().with_header("nvcf-input-asset-references", &assets.join(","))?,
            )
        };
        let first = inner.generate(&request).await;
        let Some(schema) = request.output_schema.as_ref().filter(|_| first.is_err()) else {
            return self.finish(first?);
        };
        let mut last = first;
        for form in [
            json!({"guided_json": schema.schema}),
            json!({"nvext": {"guided_json": schema.schema}}),
        ] {
            let mut retry = request.as_ref().clone();
            retry.output_schema = None;
            let options = retry.provider_options.entry(PROVIDER).or_insert_with(|| json!({}));
            if let (Value::Object(options), Value::Object(form)) = (options, form) {
                options.extend(form);
            }
            last = inner.generate(&retry).await;
            if last.is_ok() {
                break;
            }
        }
        let mut message = self.finish(last?)?;
        // Structured output removes the tags from the text.
        for block in &mut message.content {
            if let ContentBlock::Text { text, .. } = block {
                *text = strip_think(text);
            }
        }
        Ok(message)
    }
}

/// `_normalize_content` of list content: `None` when it stays a list (it
/// has an image or video block), else its text blocks joined, `None` inside
/// when there is no text.
fn normalized_text(blocks: &[ContentBlock]) -> Option<Option<String>> {
    let mut text = String::new();
    for block in blocks {
        let value = serde_json::to_value(block).unwrap_or(Value::Null);
        match value.get("type").and_then(Value::as_str) {
            Some("image_url" | "image" | "video_url" | "video") => return None,
            Some("text") => {
                if let Some(part) = value.get("text").and_then(Value::as_str) {
                    text.push_str(part);
                }
            }
            _ => {}
        }
    }
    Some(Some(text).filter(|t| !t.is_empty()))
}

/// `convert_message_to_dict`'s `_normalize_content`, and the payload's
/// refusal of a message left without content: list content without media
/// is sent as its joined text. A list that is one text block is a string
/// here; a human message without blocks is the empty list.
fn normalize_messages(messages: &mut [Message]) -> Result<()> {
    let no_content = |role: &str, name: Option<&Value>| {
        let mut message = serde_json::Map::new();
        message.insert("role".into(), json!(role));
        message.insert("content".into(), Value::Null);
        if let Some(name) = name {
            message.insert("name".into(), name.clone());
        }
        langchain_core::Error::Value(format!(
            "Message {} has no content.",
            langchain_core::utils::python::repr_value(&Value::Object(message))
        ))
    };
    for message in messages {
        match message {
            Message::Human { content, additional_kwargs, .. } => {
                if matches!(content.as_slice(), [ContentBlock::Text { .. }]) {
                    continue;
                }
                match normalized_text(content) {
                    None => {}
                    Some(None) => return Err(no_content("user", additional_kwargs.get("name"))),
                    Some(Some(text)) => *content = vec![ContentBlock::text(text)],
                }
            }
            Message::System {
                content, content_blocks, list_content, additional_kwargs, ..
            } => {
                // A string stays as it is; a list (`[]` included) without
                // text is `None`, which the payload refuses.
                if content_blocks.is_empty() && !*list_content {
                    continue;
                }
                match normalized_text(content_blocks) {
                    None => {}
                    Some(None) => return Err(no_content("system", additional_kwargs.get("name"))),
                    Some(Some(text)) => {
                        *content = text;
                        content_blocks.clear();
                        *list_content = false;
                    }
                }
            }
            Message::Tool(tool) if tool.is_multimodal() => {
                // An empty tool result (`[]` included) is the empty string.
                if let Some(text) = normalized_text(&tool.content_blocks) {
                    tool.set_text(text.unwrap_or_default());
                }
            }
            _ => {}
        }
    }
    Ok(())
}
/// `_nv_vlm_adjust_input`'s check of an image URL's `detail`.
fn check_image_detail(messages: &[Message]) -> Result<()> {
    let check = |detail: &Value| -> Result<()> {
        if matches!(detail.as_str(), Some("auto" | "low" | "high")) {
            return Ok(());
        }
        let repr = match detail {
            Value::String(s) if s.contains('\'') && !s.contains('"') => format!("\"{s}\""),
            Value::String(s) => format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'")),
            Value::Null => "None".to_owned(),
            Value::Bool(true) => "True".to_owned(),
            Value::Bool(false) => "False".to_owned(),
            other => other.to_string(),
        };
        Err(langchain_core::Error::InvalidInput(format!(
            "Invalid detail value: {repr}. Must be one of 'auto', 'low', or 'high'. "
        )))
    };
    for message in messages {
        let blocks: &[ContentBlock] = match message {
            Message::Human { content, .. } => content,
            Message::System { content_blocks, .. } => content_blocks,
            Message::Ai(ai) => &ai.content,
            Message::Tool(tool) => &tool.content_blocks,
            Message::Remove(_) => &[],
        };
        for block in blocks {
            match block {
                ContentBlock::Image(data) if data.url.is_some() || data.base64.is_some() => {
                    if let Some(detail) = data.extras.get("detail") {
                        check(detail)?;
                    }
                }
                ContentBlock::NonStandard { value, .. }
                    if value.get("type").and_then(Value::as_str) == Some("image_url") =>
                {
                    if let Some(Value::Object(image)) = value.get("image_url")
                        && image.contains_key("url")
                        && let Some(detail) = image.get("detail")
                    {
                        check(detail)?;
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn collect_assets(value: &Value, ids: &mut Vec<String>) {
    match value {
        Value::String(url) => {
            if let Some(rest) = url.strip_prefix("data:image/")
                && let Some((_, id)) = rest.split_once(";asset_id,")
            {
                ids.push(id.to_owned());
            }
        }
        Value::Array(items) => items.iter().for_each(|v| collect_assets(v, ids)),
        Value::Object(map) => map.values().for_each(|v| collect_assets(v, ids)),
        _ => {}
    }
}

/// Reasoning in `<think>...</think>`, or before a lone `</think>`.
fn think_tags(text: &str) -> Option<String> {
    let end = text.find("</think>")?;
    let start = text[..end].find("<think>").map_or(0, |s| s + "<think>".len());
    let reasoning = text[start..end].trim();
    (!reasoning.is_empty()).then(|| reasoning.to_owned())
}

fn strip_think(text: &str) -> String {
    match text.find("</think>") {
        Some(end) => {
            let start = text[..end].find("<think>").unwrap_or(0);
            format!("{}{}", &text[..start], &text[end + "</think>".len()..]).trim().to_owned()
        }
        None => text.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_content_is_normalized_as_langchain_nvidia_does() {
        let reasoning = ContentBlock::NonStandard {
            value: json!({"type": "thinking", "thinking": "hm"}),
            id: None,
            index: None,
        };
        let mut messages = vec![
            Message::human_blocks(vec![ContentBlock::text("a"), ContentBlock::text("b")]),
            Message::system_blocks(vec![ContentBlock::text("s"), reasoning.clone()]),
        ];
        normalize_messages(&mut messages).unwrap();
        assert!(
            matches!(&messages[0], Message::Human { content, .. } if content == &vec![ContentBlock::text("ab")])
        );
        assert!(
            matches!(&messages[1], Message::System { content, content_blocks, .. } if content == "s" && content_blocks.is_empty())
        );
        // An empty list has no content either; the empty string does.
        assert!(normalize_messages(&mut [Message::human_blocks(Vec::new())]).is_err());
        assert!(normalize_messages(&mut [Message::human("")]).is_ok());
        // So for system messages: `[]` is `None` (refused), `""` is sent.
        assert!(normalize_messages(&mut [Message::system_blocks(Vec::new())]).is_err());
        assert!(normalize_messages(&mut [Message::system("")]).is_ok());
        // A tool result's `[]` is the empty string.
        let mut tools =
            [Message::Tool(langchain_core::ToolMessage::new("c", "t", "").with_blocks(Vec::new()))];
        normalize_messages(&mut tools).unwrap();
        assert!(
            matches!(&tools[0], Message::Tool(t) if !t.is_multimodal() && t.content.is_empty())
        );
        let mut messages = vec![Message::human_blocks(vec![reasoning])];
        let error = normalize_messages(&mut messages).unwrap_err();
        assert!(
            error.to_string().contains("Message {'role': 'user', 'content': None} has no content."),
            "{error}"
        );
    }

    #[test]
    fn parses_think_tags_and_assets() {
        assert_eq!(think_tags("<think> hm </think>Answer").as_deref(), Some("hm"));
        assert_eq!(think_tags("hm</think>Answer").as_deref(), Some("hm"));
        assert_eq!(think_tags("Answer"), None);
        assert_eq!(strip_think("<think>hm</think> {\"a\":1}"), "{\"a\":1}");
        let mut ids = Vec::new();
        collect_assets(&json!([{"url": "data:image/png;asset_id,abc-1"}]), &mut ids);
        assert_eq!(ids, ["abc-1"]);
        assert_eq!(model_info("google/paligemma").map(|i| i.model_type), Some("nv-vlm"));
    }
}

//! Cerebras chat models, `langchain-cerebras`'s `ChatCerebras`.
//!
//! Cerebras serves OpenAI's Chat Completions API at
//! `https://api.cerebras.ai/v1`, with the key from `CEREBRAS_API_KEY` and
//! the base URL from `CEREBRAS_API_BASE` when set. `ChatCerebras` is a
//! `BaseChatOpenAI`, so requests and structured output are `ChatOpenAI`'s.
//! Reasoning is kept as `ChatCerebras` keeps it:
//!
//! - The `reasoning` field of replies and stream deltas goes to
//!   `additional_kwargs["reasoning"]` (concatenated across chunks).
//! - In a non-streamed reply of a model with a reasoning effort set, or
//!   with `disable_reasoning` false, it becomes instead a
//!   `{"type": "reasoning_content", "reasoning_content": {"text": ...}}`
//!   block before the text, and leaves `additional_kwargs`.
//!
//! [`with_disable_reasoning`](ChatCerebras::with_disable_reasoning) sends
//! `disable_reasoning` as Python's `extra_body` does.

use std::borrow::Cow;

use langchain_core::{AiMessage, ChatRequest, ContentBlock, Result, SecretString};
use langchain_openai::llm_string::{Binding, process_env};
use langchain_openai::{ChatOpenAi, Compatibility, HttpConfig};
use serde_json::{Value, json};

use crate::compat::delegate_chat_model;

pub(crate) const API_KEY_VARIABLE: &str = "CEREBRAS_API_KEY";
pub(crate) const BASE_URL_VARIABLE: &str = "CEREBRAS_API_BASE";
pub(crate) const BASE_URL: &str = "https://api.cerebras.ai/v1";
const REASONING: &str = "reasoning";

pub(crate) const COMPAT: Compatibility = Compatibility {
    provider: "cerebras",
    // A `BaseChatOpenAI`: its `stream_chunk_timeout`.
    stream_chunk_timeout: true,
    reasoning_kwargs: &[REASONING],
    structured_output: langchain_core::language_models::StructuredOutputStyle::BASE_OPENAI,
    ..Compatibility::openai()
};

/// A Cerebras chat model, for example `llama-3.3-70b` or `gpt-oss-120b`.
#[derive(Clone)]
pub struct ChatCerebras(ChatOpenAi, Settings);

#[derive(Clone, Copy, Default)]
struct Settings {
    reasoning_effort: bool,
    disable_reasoning: Option<bool>,
}

delegate_chat_model!(ChatCerebras, hooks);

impl ChatCerebras {
    /// Creates a model at `CEREBRAS_API_BASE` if set, else at Cerebras.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        let base = std::env::var(BASE_URL_VARIABLE)
            .ok()
            .filter(|b| !b.trim().is_empty())
            .unwrap_or_else(|| BASE_URL.to_owned());
        Self::with_config(
            model,
            api_key,
            langchain_openai::sdk_http_config(base.trim_end_matches('/')),
        )
    }

    /// Creates a model with the key from `CEREBRAS_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates a model with a custom endpoint or limits.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        Ok(Self(ChatOpenAi::compatible(model, api_key, config, COMPAT)?, Settings::default()))
    }

    /// Sends a body field with every request (`model_kwargs`). Fields the
    /// request sets itself are refused with
    /// [`Error::Config`](langchain_core::Error::Config).
    pub fn with_body_field(mut self, name: impl Into<String>, value: Value) -> Result<Self> {
        let name = name.into();
        match name.as_str() {
            "reasoning_effort" => self.1.reasoning_effort = !value.is_null(),
            "disable_reasoning" => self.1.disable_reasoning = value.as_bool(),
            _ => {}
        }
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

    /// `disable_reasoning`, sent in the body for models that can think.
    pub fn with_disable_reasoning(self, disable: bool) -> Result<Self> {
        self.with_body_field("disable_reasoning", disable.into())
    }

    /// `reasoning_effort`: `low`, `medium` or `high`.
    pub fn with_reasoning_effort(self, effort: &str) -> Result<Self> {
        self.with_body_field("reasoning_effort", effort.into())
    }

    /// `ChatCerebras`' `llm_string`.
    fn python_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        let mut arguments = self
            .0
            .constructor_arguments(settings)?
            .base_chat_openai(&["disable_reasoning"], &process_env)?;
        if let Some(disable) = arguments.take("disable_reasoning") {
            let mut body = match arguments.take("extra_body") {
                Some(Value::Object(body)) => body,
                _ => serde_json::Map::new(),
            };
            body.insert("disable_reasoning".into(), disable);
            arguments = arguments.set("extra_body", body);
        }
        let params = arguments.base_chat_openai_params();
        Binding::BASE_OPENAI.params(params, "cerebras-chat", call, COMPAT.provider)
    }

    fn prepare<'a>(&self, request: &'a ChatRequest) -> Result<Cow<'a, ChatRequest>> {
        Ok(Cow::Borrowed(request))
    }

    async fn hooked_generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        let message = langchain_core::ChatModel::generate(&self.0, request).await?;
        self.finish(message)
    }

    /// `ChatCerebras._generate`'s structuring of the reasoning.
    fn finish(&self, mut message: AiMessage) -> Result<AiMessage> {
        let structure = self.1.reasoning_effort || self.1.disable_reasoning == Some(false);
        if !structure {
            return Ok(message);
        }
        let Some(Value::String(text)) = message.additional_kwargs.remove(REASONING) else {
            return Ok(message);
        };
        let block = json!({"type": "reasoning_content", "reasoning_content": {"text": text}});
        message.content.insert(
            0,
            ContentBlock::try_from(block)
                .map_err(|e| langchain_core::Error::Parse(e.to_string()))?,
        );
        Ok(message)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn structures_reasoning_only_when_python_does() {
        let mut message = AiMessage::default();
        message.content.push(ContentBlock::text("Hi"));
        message.additional_kwargs.insert(REASONING.into(), "Think".into());
        let plain =
            ChatCerebras::with_config("m", &"k".into(), HttpConfig::new("http://localhost:1"))
                .unwrap();
        let kept = plain.finish(message.clone()).unwrap();
        assert_eq!(kept.additional_kwargs[REASONING], "Think");
        let structured = plain.with_disable_reasoning(false).unwrap().finish(message).unwrap();
        assert!(structured.additional_kwargs.get(REASONING).is_none());
        assert_eq!(structured.content.len(), 2);
        let first = serde_json::to_value(&structured.content[0]).unwrap();
        assert_eq!(first["value"]["reasoning_content"]["text"], "Think", "{first}");
    }
}

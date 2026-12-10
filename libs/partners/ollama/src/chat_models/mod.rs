//! Chat API.

mod request;
mod response;

use async_trait::async_trait;
use langchain_core::language_models::{
    StructuredOutputMethod, StructuredOutputStyle, StructuredToolChoice,
};
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Result};
use langchain_http::{HttpClient, HttpConfig, chunk_stream, decode_lines};

use crate::{BASE_URL, PROVIDER};
use request::WireRequest;
use response::{Decoder, WireResponse};

const PATH: &str = "/api/chat";

/// A chat model served by Ollama.
#[derive(Clone)]
pub struct ChatOllama {
    http: HttpClient,
    model: String,
}

impl ChatOllama {
    /// Creates a model served on this machine's default port.
    pub fn new(model: impl Into<String>) -> Result<Self> {
        Self::with_config(model, HttpConfig::new(BASE_URL))
    }

    /// Creates a model with a custom endpoint or limits.
    pub fn with_config(model: impl Into<String>, config: HttpConfig) -> Result<Self> {
        Ok(Self { http: HttpClient::new(PROVIDER, config)?, model: model.into() })
    }
}

#[async_trait]
impl ChatModel for ChatOllama {
    fn provider(&self) -> &str {
        PROVIDER
    }

    /// `ChatOllama.with_structured_output`: JSON schema by default (the
    /// `format` field), function calling with the schema's tool named (which
    /// Ollama does not force), JSON mode as `format="json"`; `strict` dropped.
    fn structured_output_style(&self, _request: &ChatRequest) -> StructuredOutputStyle {
        StructuredOutputStyle {
            default_method: StructuredOutputMethod::JsonSchema,
            tool_choice: StructuredToolChoice::Named,
            json_mode: Some(StructuredOutputMethod::JsonMode),
            json_schema: Some(StructuredOutputMethod::JsonSchema),
            ..StructuredOutputStyle::LANGCHAIN_CORE
        }
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        let body = WireRequest::new(&self.model, request, false)?;
        let response: WireResponse = self.http.post_json(PATH, &body).await?;
        response.into_message()
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let body = WireRequest::new(&self.model, request, true)?;
        let bytes = self.http.post_stream(PATH, &body).await?;
        let lines = decode_lines(bytes, self.http.max_response_bytes());
        Ok(chunk_stream(lines, Decoder::default()))
    }
}

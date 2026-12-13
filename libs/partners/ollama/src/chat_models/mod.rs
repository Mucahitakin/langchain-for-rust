//! Chat API.

mod literal;
mod llm_string;
mod request;
mod response;

use async_trait::async_trait;
use futures::StreamExt;
use langchain_core::language_models::{
    StructuredOutputMethod, StructuredOutputStyle, StructuredToolChoice,
};
use langchain_core::messages::MessageAccumulator;
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Error, Result};
use langchain_http::{HttpClient, HttpConfig, chunk_stream, decode_lines};
use serde_json::{Map, Value};

use crate::{BASE_URL, PROVIDER};
use request::WireRequest;
use response::{Decoder, WireResponse};

const PATH: &str = "/api/chat";

/// Model settings, LangChain's `ChatOllama` fields.
#[derive(Debug, Clone, Default)]
pub(crate) struct Settings {
    /// Model options (`num_ctx`, `top_k`, `seed`, ...), sent when set.
    pub options: Map<String, Value>,
    /// `think`: a boolean or a level such as `"high"`.
    pub reasoning: Option<Value>,
    pub keep_alive: Option<Value>,
    pub format: Option<Value>,
    pub logprobs: Option<bool>,
    pub top_logprobs: Option<u32>,
    /// LangChain's `stop` field.
    pub stop: Option<Vec<String>>,
}

/// Whether thinking is kept: LangChain's truthy `reasoning`.
fn truthy(reasoning: Option<&Value>) -> bool {
    match reasoning {
        Some(Value::Bool(on)) => *on,
        Some(Value::String(level)) => !level.is_empty(),
        _ => false,
    }
}

/// A chat model served by Ollama.
///
/// Settings follow LangChain's `ChatOllama`: model options (`num_ctx`,
/// `top_k`, `top_p`, `seed`, `mirostat`, ...) go in `options`; `reasoning`
/// is sent as `think`, and the model's thinking is returned as a reasoning
/// block only when it is on (`true` or a level); `keep_alive`, `format`,
/// `logprobs` and `top_logprobs` go at the top level. A request's
/// `max_tokens`, `temperature` and `stop` override the model options. Per
/// call, the `"ollama"` provider options may hold `options` (which replace
/// the model's), `reasoning`, `format`, `logprobs`, `top_logprobs`,
/// `keep_alive`, and any other field, which is sent as it is.
#[derive(Clone)]
pub struct ChatOllama {
    http: HttpClient,
    model: String,
    settings: Settings,
}

impl ChatOllama {
    /// Creates a model served on this machine's default port.
    pub fn new(model: impl Into<String>) -> Result<Self> {
        Self::with_config(model, crate::http_config(BASE_URL))
    }

    /// Creates a model with a custom endpoint or limits.
    pub fn with_config(model: impl Into<String>, config: HttpConfig) -> Result<Self> {
        Ok(Self {
            http: HttpClient::new(PROVIDER, config)?,
            model: model.into(),
            settings: Settings::default(),
        })
    }

    /// Sets a model option such as `mirostat`, `mirostat_eta`, `num_gpu`,
    /// `num_thread`, `repeat_last_n`, `repeat_penalty` or `tfs_z`.
    #[must_use]
    pub fn with_option(mut self, name: impl Into<String>, value: impl Into<Value>) -> Self {
        self.settings.options.insert(name.into(), value.into());
        self
    }

    /// Sets the context window size, LangChain's `num_ctx`.
    #[must_use]
    pub fn with_num_ctx(self, num_ctx: i64) -> Self {
        self.with_option("num_ctx", num_ctx)
    }

    /// Sets how many tokens to generate at most, LangChain's `num_predict`.
    #[must_use]
    pub fn with_num_predict(self, num_predict: i64) -> Self {
        self.with_option("num_predict", num_predict)
    }

    /// Sets the sampling temperature, LangChain's `temperature`.
    #[must_use]
    pub fn with_temperature(self, temperature: f64) -> Self {
        self.with_option("temperature", temperature)
    }

    /// Considers only this many of the most likely tokens, LangChain's `top_k`.
    #[must_use]
    pub fn with_top_k(self, top_k: i64) -> Self {
        self.with_option("top_k", top_k)
    }

    /// Considers only tokens within this probability mass, LangChain's `top_p`.
    #[must_use]
    pub fn with_top_p(self, top_p: f64) -> Self {
        self.with_option("top_p", top_p)
    }

    /// Sets the sampling seed, LangChain's `seed`.
    #[must_use]
    pub fn with_seed(self, seed: i64) -> Self {
        self.with_option("seed", seed)
    }

    /// Sets default stop sequences, LangChain's `stop`. As in LangChain, a
    /// request that also has stop sequences fails.
    #[must_use]
    pub fn with_stop<S: Into<String>>(mut self, stop: impl IntoIterator<Item = S>) -> Self {
        self.settings.stop = Some(stop.into_iter().map(Into::into).collect());
        self
    }

    /// Turns thinking on or off, LangChain's `reasoning=True`/`False`.
    #[must_use]
    pub fn with_reasoning(mut self, reasoning: bool) -> Self {
        self.settings.reasoning = Some(reasoning.into());
        self
    }

    /// Turns thinking on at a level such as `"low"`, `"medium"` or
    /// `"high"`, LangChain's string `reasoning`.
    #[must_use]
    pub fn with_reasoning_level(mut self, level: impl Into<String>) -> Self {
        self.settings.reasoning = Some(Value::String(level.into()));
        self
    }

    /// Sets how long the model stays loaded, LangChain's `keep_alive`
    /// (seconds, or a duration such as `"5m"`).
    #[must_use]
    pub fn with_keep_alive(mut self, keep_alive: impl Into<Value>) -> Self {
        self.settings.keep_alive = Some(keep_alive.into());
        self
    }

    /// Sets the output format, LangChain's `format`: `"json"` or a JSON
    /// schema. Structured output wins over it.
    #[must_use]
    pub fn with_format(mut self, format: impl Into<Value>) -> Self {
        self.settings.format = Some(format.into());
        self
    }

    /// Whether to return log probabilities, LangChain's `logprobs`; they come
    /// back in `response_metadata["logprobs"]`.
    #[must_use]
    pub fn with_logprobs(mut self, logprobs: bool) -> Self {
        self.settings.logprobs = Some(logprobs);
        self
    }

    /// How many most likely tokens to return at each position, LangChain's
    /// `top_logprobs`. As in LangChain, it turns `logprobs` on when that was
    /// not set (with a warning) and fails when it was turned off.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] for 0, or with `logprobs` off.
    pub fn with_top_logprobs(mut self, top_logprobs: u32) -> Result<Self> {
        if top_logprobs < 1 {
            return Err(Error::InvalidInput("`top_logprobs` must be a positive integer.".into()));
        }
        match self.settings.logprobs {
            Some(false) => {
                return Err(Error::InvalidInput(
                    "`top_logprobs` is set but `logprobs` is explicitly `False`. Either set \
                     `logprobs=True` to use `top_logprobs`, or remove `top_logprobs`."
                        .into(),
                ));
            }
            None => {
                tracing::warn!(
                    "`top_logprobs` is set but `logprobs` was not explicitly enabled. Setting \
                     `logprobs=True` automatically."
                );
                self.settings.logprobs = Some(true);
            }
            Some(true) => {}
        }
        self.settings.top_logprobs = Some(top_logprobs);
        Ok(self)
    }

    /// Whether the thinking of a reply to `request` is kept.
    fn keeps_reasoning(&self, request: &ChatRequest) -> bool {
        let call = request
            .provider_options
            .get(PROVIDER)
            .and_then(|options| options.get("reasoning"))
            .filter(|v| !v.is_null());
        truthy(call.or(self.settings.reasoning.as_ref()))
    }
}

#[async_trait]
impl ChatModel for ChatOllama {
    fn provider(&self) -> &str {
        PROVIDER
    }

    /// Python's string names no model and no setting of it, so a cache
    /// answers for every `ChatOllama`, as in Python.
    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        llm_string::python_llm_string(call, settings)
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
            dict_schema_as_given: true,
            ..StructuredOutputStyle::LANGCHAIN_CORE
        }
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    /// As `ChatOllama._generate`: the reply is streamed and its chunks
    /// aggregated, unless the call's provider options say `"stream": false`.
    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        let body = WireRequest::new(&self.model, request, &self.settings)?;
        if !body.streamed {
            let response: WireResponse = self.http.post_json(PATH, &body).await?;
            return response.into_message(self.keeps_reasoning(request));
        }
        let mut stream = self.stream_body(request, &body).await?;
        let mut message = MessageAccumulator::default();
        let mut received = false;
        while let Some(chunk) = stream.next().await {
            match chunk {
                Ok(chunk) => {
                    message.push(chunk)?;
                    received = true;
                }
                // `_chat_stream_with_aggregation` with no chunk (a stream of
                // load responses only).
                Err(Error::Transport { .. }) if !received => {
                    return Err(Error::Parse("No data received from Ollama stream.".into()));
                }
                Err(error) => return Err(error),
            }
        }
        if !received {
            return Err(Error::Parse("No data received from Ollama stream.".into()));
        }
        Ok(message.finish())
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let body = WireRequest::new(&self.model, request, &self.settings)?;
        self.stream_body(request, &body).await
    }
}

impl ChatOllama {
    async fn stream_body(
        &self,
        request: &ChatRequest,
        body: &WireRequest<'_>,
    ) -> Result<ChunkStream> {
        let bytes = self.http.post_stream(PATH, body).await?;
        let lines = decode_lines(bytes, self.http.max_response_bytes());
        let mut decoder = Decoder::default();
        decoder.reasoning = self.keeps_reasoning(request);
        Ok(chunk_stream(lines, decoder))
    }
}

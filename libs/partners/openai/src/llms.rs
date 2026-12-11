//! Text completions. Python's `langchain_openai.llms.OpenAI`.

use async_trait::async_trait;
use futures::StreamExt;
use langchain_core::language_models::{BaseLlm, Generation, GenerationStream, LlmResult};
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig, decode_sse};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::{API_KEY_VARIABLE, BASE_URL, client};

const PATH: &str = "/completions";
const PROVIDER: &str = "openai";

/// An OpenAI completion model on `/v1/completions`, such as
/// `gpt-3.5-turbo-instruct`. Python's `OpenAI`.
///
/// Defaults match Python's: temperature 0.7, `max_tokens` 256, `top_p` 1,
/// no penalties, one completion per prompt, and prompts sent 20 at a time.
/// Python's `max_tokens=-1` (fill the context window, which needs a
/// tokenizer) is not supported.
#[derive(Clone)]
pub struct OpenAi {
    http: HttpClient,
    model: String,
    temperature: f64,
    max_tokens: Option<i64>,
    top_p: f64,
    frequency_penalty: f64,
    presence_penalty: f64,
    n: u32,
    best_of: u32,
    logit_bias: Option<Map<String, Value>>,
    seed: Option<i64>,
    logprobs: Option<u32>,
    batch_size: usize,
    streaming: bool,
    model_kwargs: Map<String, Value>,
}

impl std::fmt::Debug for OpenAi {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAi").field("model", &self.model).finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
struct Choice {
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    finish_reason: Option<Value>,
    #[serde(default)]
    logprobs: Option<Value>,
}

#[derive(Deserialize)]
struct Response {
    #[serde(default)]
    choices: Vec<Choice>,
    #[serde(default)]
    usage: Option<Map<String, Value>>,
    #[serde(default)]
    system_fingerprint: Option<String>,
}

impl Choice {
    /// Python's `Generation(text=..., generation_info={...})`.
    fn into_generation(self) -> Generation {
        let mut info = Map::new();
        info.insert("finish_reason".into(), self.finish_reason.unwrap_or(Value::Null));
        info.insert("logprobs".into(), self.logprobs.unwrap_or(Value::Null));
        Generation { text: self.text.unwrap_or_default(), generation_info: Some(info) }
    }
}

macro_rules! setter {
    ($(#[$doc:meta])* $name:ident, $field:ident: $ty:ty) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(mut self, value: $ty) -> Self {
            self.$field = value;
            self
        }
    };
}

impl OpenAi {
    /// Creates a model with Python's default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, crate::sdk_http_config(BASE_URL))
    }

    /// Creates a model with the key from `OPENAI_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates a model with a custom endpoint or limits.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        Ok(Self::from_client(client(PROVIDER, api_key, config)?, model))
    }

    /// Creates a model on a client the caller set up.
    pub fn from_client(http: HttpClient, model: impl Into<String>) -> Self {
        Self {
            http,
            model: model.into(),
            temperature: 0.7,
            max_tokens: Some(256),
            top_p: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            n: 1,
            best_of: 1,
            logit_bias: None,
            seed: None,
            logprobs: None,
            batch_size: 20,
            streaming: false,
            model_kwargs: Map::new(),
        }
    }

    setter!(/// Sampling temperature.
        with_temperature, temperature: f64);
    setter!(/// Token cap per completion; `None` leaves the server default.
        with_max_tokens, max_tokens: Option<i64>);
    setter!(/// Nucleus sampling.
        with_top_p, top_p: f64);
    setter!(/// Penalty for repeated tokens.
        with_frequency_penalty, frequency_penalty: f64);
    setter!(/// Penalty for tokens already present.
        with_presence_penalty, presence_penalty: f64);
    setter!(/// Completions per prompt.
        with_n, n: u32);
    setter!(/// Candidates generated server-side per completion.
        with_best_of, best_of: u32);
    setter!(/// Token biases.
        with_logit_bias, logit_bias: Option<Map<String, Value>>);
    setter!(/// Sampling seed.
        with_seed, seed: Option<i64>);
    setter!(/// Number of log probabilities to return.
        with_logprobs, logprobs: Option<u32>);
    setter!(/// Whether `generate` streams each completion and joins the pieces.
        with_streaming, streaming: bool);
    setter!(/// Extra body fields, sent last. Python's `model_kwargs`.
        with_model_kwargs, model_kwargs: Map<String, Value>);

    /// Prompts per request, at least 1. Python's `batch_size`.
    #[must_use]
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self
    }

    /// The model name.
    pub fn model_name(&self) -> &str {
        &self.model
    }

    /// Python's `_invocation_params` plus `prompt`, `stop`, and `stream`.
    fn body(&self, prompt: Value, stop: Option<&[String]>, stream: bool) -> Value {
        let mut body = Map::new();
        body.insert("model".into(), json!(self.model));
        body.insert("prompt".into(), prompt);
        body.insert("temperature".into(), json!(self.temperature));
        body.insert("top_p".into(), json!(self.top_p));
        body.insert("frequency_penalty".into(), json!(self.frequency_penalty));
        body.insert("presence_penalty".into(), json!(self.presence_penalty));
        body.insert("n".into(), json!(self.n));
        if let Some(seed) = self.seed {
            body.insert("seed".into(), json!(seed));
        }
        if let Some(logprobs) = self.logprobs {
            body.insert("logprobs".into(), json!(logprobs));
        }
        if let Some(bias) = &self.logit_bias {
            body.insert("logit_bias".into(), Value::Object(bias.clone()));
        }
        if self.best_of > 1 {
            body.insert("best_of".into(), json!(self.best_of));
        }
        if let Some(max_tokens) = self.max_tokens {
            body.insert("max_tokens".into(), json!(max_tokens));
        }
        body.extend(self.model_kwargs.clone());
        if let Some(stop) = stop {
            body.insert("stop".into(), json!(stop));
        }
        if stream {
            body.insert("stream".into(), json!(true));
        }
        Value::Object(body)
    }

    fn check_streaming(&self) -> Result<()> {
        if self.n > 1 {
            return Err(Error::InvalidInput("Cannot stream results when n > 1.".into()));
        }
        if self.best_of > 1 {
            return Err(Error::InvalidInput("Cannot stream results when best_of > 1.".into()));
        }
        Ok(())
    }
}

/// Python's `_update_token_usage`.
fn add_usage(total: &mut Map<String, Value>, usage: Option<Map<String, Value>>) {
    for (key, value) in usage.unwrap_or_default() {
        if !matches!(key.as_str(), "completion_tokens" | "prompt_tokens" | "total_tokens") {
            continue;
        }
        let sum =
            total.get(&key).and_then(Value::as_i64).unwrap_or(0) + value.as_i64().unwrap_or(0);
        total.insert(key, json!(sum));
    }
}

#[async_trait]
impl BaseLlm for OpenAi {
    fn llm_type(&self) -> &str {
        "openai"
    }

    async fn generate(&self, prompts: &[String], stop: Option<&[String]>) -> Result<LlmResult> {
        let mut generations = Vec::with_capacity(prompts.len());
        let mut token_usage = Map::new();
        let mut system_fingerprint = None;
        if self.streaming {
            if prompts.len() > 1 {
                return Err(Error::InvalidInput(
                    "Cannot stream results with multiple prompts.".into(),
                ));
            }
            for prompt in prompts {
                let mut pieces = self.stream(prompt, stop).await?;
                let mut total: Option<Generation> = None;
                while let Some(piece) = pieces.next().await {
                    let piece = piece?;
                    total = Some(match total {
                        None => piece,
                        Some(sum) => sum.concat(piece),
                    });
                }
                generations.push(total.into_iter().collect());
            }
        } else {
            let n = self.n.max(1) as usize;
            for batch in prompts.chunks(self.batch_size) {
                let body = self.body(json!(batch), stop, false);
                let response: Response = self.http.post_json(PATH, &body).await?;
                add_usage(&mut token_usage, response.usage);
                if response.system_fingerprint.is_some() {
                    system_fingerprint = response.system_fingerprint;
                }
                let mut choices = response.choices.into_iter();
                for _ in batch {
                    generations
                        .push(choices.by_ref().take(n).map(Choice::into_generation).collect());
                }
            }
        }
        let mut llm_output = Map::new();
        llm_output.insert("token_usage".into(), Value::Object(token_usage));
        llm_output.insert("model_name".into(), json!(self.model));
        if let Some(fingerprint) = system_fingerprint {
            llm_output.insert("system_fingerprint".into(), json!(fingerprint));
        }
        Ok(LlmResult { generations, llm_output: Some(llm_output) })
    }

    async fn stream(&self, prompt: &str, stop: Option<&[String]>) -> Result<GenerationStream> {
        self.check_streaming()?;
        let body = self.body(json!(prompt), stop, true);
        let bytes = self.http.post_stream(PATH, &body).await?;
        let events = decode_sse(bytes, self.http.max_response_bytes());
        let chunks = events
            .take_while(|event| {
                let done = matches!(event, Ok(event) if event.data.trim() == "[DONE]");
                futures::future::ready(!done)
            })
            .map(|event| {
                let event = event?;
                let response: Response = serde_json::from_str(&event.data)
                    .map_err(|e| Error::Parse(format!("invalid stream event: {e}")))?;
                Ok(match response.choices.into_iter().next() {
                    Some(choice) => choice.into_generation(),
                    None => Generation::new(""),
                })
            });
        Ok(chunks.boxed())
    }
}

//! Text completion. Python's `langchain_ollama.OllamaLLM`.

use async_trait::async_trait;
use futures::StreamExt;
use langchain_core::language_models::{BaseLlm, Generation, GenerationStream, LlmResult};
use langchain_core::{Error, Result};
use langchain_http::{HttpClient, HttpConfig, decode_lines};
use serde_json::{Map, Value, json};

use crate::{BASE_URL, PROVIDER};

const PATH: &str = "/api/generate";

/// A model served by Ollama, used through `/api/generate`. Python's
/// `OllamaLLM`.
///
/// Like Python's, it always streams from the server; `generate` joins the
/// pieces. Sampling settings go in `options` (Python's `temperature`,
/// `num_predict`, `top_k`, and the rest); unset ones are left out.
#[derive(Clone)]
pub struct OllamaLlm {
    http: HttpClient,
    model: String,
    options: Map<String, Value>,
    stop: Option<Vec<String>>,
    format: Option<Value>,
    keep_alive: Option<Value>,
    reasoning: Option<bool>,
}

impl std::fmt::Debug for OllamaLlm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OllamaLlm").field("model", &self.model).finish_non_exhaustive()
    }
}

impl OllamaLlm {
    /// Creates a model served on this machine's default port.
    pub fn new(model: impl Into<String>) -> Result<Self> {
        Self::with_config(model, crate::http_config(BASE_URL))
    }

    /// Creates a model with a custom endpoint or limits.
    pub fn with_config(model: impl Into<String>, config: HttpConfig) -> Result<Self> {
        Ok(Self {
            http: HttpClient::new(PROVIDER, config)?,
            model: model.into(),
            options: Map::new(),
            stop: None,
            format: None,
            keep_alive: None,
            reasoning: None,
        })
    }

    /// Sets a model option such as `mirostat`, `num_ctx`, `repeat_penalty`,
    /// or `tfs_z`.
    #[must_use]
    pub fn with_option(mut self, name: impl Into<String>, value: impl Into<Value>) -> Self {
        self.options.insert(name.into(), value.into());
        self
    }

    /// Sampling temperature.
    #[must_use]
    pub fn with_temperature(self, temperature: f64) -> Self {
        self.with_option("temperature", temperature)
    }

    /// Token cap. Python's `num_predict`.
    #[must_use]
    pub fn with_num_predict(self, num_predict: i64) -> Self {
        self.with_option("num_predict", num_predict)
    }

    /// Top-k sampling.
    #[must_use]
    pub fn with_top_k(self, top_k: i64) -> Self {
        self.with_option("top_k", top_k)
    }

    /// Nucleus sampling.
    #[must_use]
    pub fn with_top_p(self, top_p: f64) -> Self {
        self.with_option("top_p", top_p)
    }

    /// Sampling seed.
    #[must_use]
    pub fn with_seed(self, seed: i64) -> Self {
        self.with_option("seed", seed)
    }

    /// Context window size.
    #[must_use]
    pub fn with_num_ctx(self, num_ctx: i64) -> Self {
        self.with_option("num_ctx", num_ctx)
    }

    /// Default stop sequences; a call may not also pass its own.
    #[must_use]
    pub fn with_stop<S: Into<String>>(mut self, stop: impl IntoIterator<Item = S>) -> Self {
        self.stop = Some(stop.into_iter().map(Into::into).collect());
        self
    }

    /// Output format: `"json"` or a JSON Schema.
    #[must_use]
    pub fn with_format(mut self, format: impl Into<Value>) -> Self {
        self.format = Some(format.into());
        self
    }

    /// How long the server keeps the model loaded, such as `"5m"`.
    #[must_use]
    pub fn with_keep_alive(mut self, keep_alive: impl Into<Value>) -> Self {
        self.keep_alive = Some(keep_alive.into());
        self
    }

    /// Asks a thinking model to think (or not). Python's `reasoning`.
    #[must_use]
    pub fn with_reasoning(mut self, reasoning: bool) -> Self {
        self.reasoning = Some(reasoning);
        self
    }

    /// Python's `_generate_params`.
    fn body(&self, prompt: &str, stop: Option<&[String]>) -> Result<Value> {
        if self.stop.is_some() && stop.is_some() {
            return Err(Error::InvalidInput(
                "`stop` found in both the input and default params.".into(),
            ));
        }
        let mut options = self.options.clone();
        if let Some(stop) = stop.map(<[String]>::to_vec).or_else(|| self.stop.clone()) {
            options.insert("stop".into(), json!(stop));
        }
        let mut body = Map::new();
        body.insert("model".into(), json!(self.model));
        body.insert("prompt".into(), json!(prompt));
        body.insert("stream".into(), json!(true));
        body.insert("options".into(), Value::Object(options));
        if let Some(reasoning) = self.reasoning {
            body.insert("think".into(), json!(reasoning));
        }
        if let Some(format) = &self.format {
            body.insert("format".into(), format.clone());
        }
        if let Some(keep_alive) = &self.keep_alive {
            body.insert("keep_alive".into(), keep_alive.clone());
        }
        Ok(Value::Object(body))
    }
}

/// One streamed line as a generation piece; the last carries the whole
/// final object as its details, as in Python.
fn line_to_generation(line: &[u8]) -> Result<Option<Generation>> {
    if line.iter().all(u8::is_ascii_whitespace) {
        return Ok(None);
    }
    let object: Map<String, Value> = serde_json::from_slice(line)
        .map_err(|e| Error::Parse(format!("invalid stream line: {e}")))?;
    if let Some(message) = object.get("error") {
        let message = message.as_str().map_or_else(|| message.to_string(), str::to_owned);
        return Err(Error::Provider {
            provider: PROVIDER.into(),
            status: None,
            message,
            retryable: false,
            retry_after: None,
        });
    }
    let text = object.get("response").and_then(Value::as_str).unwrap_or_default().to_owned();
    let mut info = None;
    if object.get("done") == Some(&Value::Bool(true)) {
        info = Some(object.clone());
    }
    if let Some(thinking) = object.get("thinking").and_then(Value::as_str).filter(|t| !t.is_empty())
    {
        info.get_or_insert_with(Map::new).insert("thinking".into(), json!(thinking));
    }
    Ok(Some(Generation { text, generation_info: info }))
}

#[async_trait]
impl BaseLlm for OllamaLlm {
    fn llm_type(&self) -> &str {
        "ollama-llm"
    }

    async fn generate(&self, prompts: &[String], stop: Option<&[String]>) -> Result<LlmResult> {
        let mut generations = Vec::with_capacity(prompts.len());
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
            let total =
                total.ok_or_else(|| Error::Parse("No data received from Ollama stream.".into()))?;
            generations.push(vec![total]);
        }
        Ok(LlmResult { generations, llm_output: None })
    }

    async fn stream(&self, prompt: &str, stop: Option<&[String]>) -> Result<GenerationStream> {
        let body = self.body(prompt, stop)?;
        let bytes = self.http.post_stream(PATH, &body).await?;
        let lines = decode_lines(bytes, self.http.max_response_bytes());
        let pieces = lines.filter_map(|line| async move {
            match line {
                Ok(line) => line_to_generation(&line).transpose(),
                Err(e) => Some(Err(e)),
            }
        });
        Ok(pieces.boxed())
    }
}

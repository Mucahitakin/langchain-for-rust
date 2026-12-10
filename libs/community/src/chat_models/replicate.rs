//! Replicate text models, through predictions.
//!
//! Replicate runs models that take an input object, with the token from
//! `REPLICATE_API_TOKEN`. [`Replicate`] works like LangChain.js's
//! `Replicate` LLM, as a chat model:
//!
//! - The conversation becomes one prompt under the `prompt` input (see
//!   [`Replicate::with_prompt_key`]): a lone human message as it is, longer
//!   conversations as `Human:` / `AI:` / `System:` turns ending with `AI:`.
//!   With [`Replicate::with_system_prompt_key`], system messages go into
//!   their own input instead. Only text is accepted; tools and output
//!   schemas fail with [`Error::InvalidInput`] before anything is sent.
//! - `max_tokens`, `temperature` and stop sequences (comma-separated
//!   `stop_sequences`) become inputs of those names; other inputs are set
//!   with [`Replicate::with_input`]. Input names differ between models, so
//!   check the model's API schema.
//! - `owner/name` runs the model's latest version
//!   (`POST /v1/models/{owner}/{name}/predictions`); `owner/name:version`
//!   runs that version (`POST /v1/predictions`).
//! - [`ChatModel::generate`] asks the API to wait for the result
//!   (`Prefer: wait`, up to 60 seconds) and then polls
//!   `GET /v1/predictions/{id}` until the prediction ends or
//!   [`Replicate::with_timeout`] passes, when it is canceled.
//! - [`ChatModel::stream`] reads the prediction's server-sent event stream
//!   (`urls.stream`); models without one are polled and arrive as one chunk.
//!   The token is sent to the stream URL only when it is on a Replicate
//!   host (or the configured API host).
//! - Output given as a list of strings is joined. Token counts come from the
//!   prediction's metrics.

use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures::StreamExt;
use langchain_core::messages::{AiMessageChunk, ContentDelta};
use langchain_core::{
    AiMessage, ChatModel, ChatRequest, ChunkStream, ContentBlock, Error, Message, Result,
    SecretString, StopReason, Usage,
};
use langchain_http::{
    ChunkDecoder, HttpClient, HttpConfig, SseEvent, chunk_stream, decode_sse, stream_error,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::native::client;

/// Name of the provider, in errors.
pub const PROVIDER: &str = "replicate";
const API_KEY_VARIABLE: &str = "REPLICATE_API_TOKEN";
const BASE_URL: &str = "https://api.replicate.com/v1";
/// The longest wait the API accepts in `Prefer: wait`.
const MAX_WAIT: Duration = Duration::from_secs(60);
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(600);
const DEFAULT_POLL_INTERVAL: Duration = Duration::from_secs(1);
const MAX_NAME_CHARS: usize = 256;

/// A Replicate language model, for example `meta/meta-llama-3-8b-instruct`.
#[derive(Clone)]
pub struct Replicate {
    http: HttpClient,
    config: HttpConfig,
    token: SecretString,
    model: String,
    /// Where predictions are created.
    create_path: String,
    /// The version id, for `owner/name:version`.
    version: Option<String>,
    input: Map<String, Value>,
    prompt_key: String,
    system_prompt_key: Option<String>,
    wait: Duration,
    poll_interval: Duration,
    timeout: Duration,
}

#[derive(Serialize)]
struct CreateRequest<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    version: Option<&'a str>,
    input: &'a Map<String, Value>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    stream: bool,
}

#[derive(Deserialize)]
struct Prediction {
    id: String,
    #[serde(default)]
    status: String,
    #[serde(default)]
    output: Value,
    #[serde(default)]
    error: Value,
    #[serde(default)]
    urls: Urls,
    metrics: Option<Metrics>,
}

#[derive(Default, Deserialize)]
struct Urls {
    stream: Option<String>,
}

#[derive(Deserialize)]
struct Metrics {
    input_token_count: Option<u64>,
    output_token_count: Option<u64>,
}

impl Prediction {
    fn is_finished(&self) -> bool {
        matches!(self.status.as_str(), "succeeded" | "failed" | "canceled" | "aborted")
    }

    fn into_message(self, model: &str) -> Result<AiMessage> {
        match self.status.as_str() {
            "succeeded" => {}
            "failed" => {
                let message = match self.error {
                    Value::String(text) => text,
                    Value::Null => "the prediction failed".to_owned(),
                    other => other.to_string(),
                };
                return Err(stream_error(PROVIDER, message, false));
            }
            other => {
                return Err(stream_error(PROVIDER, format!("the prediction was {other}"), false));
            }
        }
        let usage = self.metrics.and_then(|m| {
            (m.input_token_count.is_some() || m.output_token_count.is_some()).then(|| Usage {
                input_tokens: m.input_token_count.unwrap_or(0),
                output_tokens: m.output_token_count.unwrap_or(0),
                ..Default::default()
            })
        });
        let mut message = AiMessage {
            content: vec![ContentBlock::text(output_text(self.output))],
            id: Some(self.id),
            model: Some(model.to_owned()),
            stop_reason: Some(StopReason::EndTurn),
            usage,
            ..AiMessage::default()
        };
        // Usage callbacks read the model from `model_name`.
        message.response_metadata.insert("model_name".into(), model.into());
        Ok(message)
    }
}

/// Language models usually return a list of tokens.
fn output_text(output: Value) -> String {
    match output {
        Value::Null => String::new(),
        Value::String(text) => text,
        Value::Array(items) => items
            .into_iter()
            .map(|item| match item {
                Value::String(text) => text,
                other => other.to_string(),
            })
            .collect(),
        other => other.to_string(),
    }
}

/// Splits `owner/name[:version]`; the parts become part of the URL path.
fn model_parts(model: &str) -> Result<(String, Option<String>)> {
    let invalid = || {
        Error::Config(
            "the model must be `owner/name` or `owner/name:version`, of ASCII letters, digits, \
             `.`, `-` and `_`"
                .into(),
        )
    };
    let model = model.trim();
    let (name, version) = match model.split_once(':') {
        Some((name, version)) => (name, Some(version)),
        None => (model, None),
    };
    let part_ok = |part: &str| {
        !part.is_empty()
            && part.len() <= MAX_NAME_CHARS
            && !part.starts_with('.')
            && part.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
    };
    let (owner, repo) = name.split_once('/').ok_or_else(invalid)?;
    if !part_ok(owner) || !part_ok(repo) || version.is_some_and(|v| !part_ok(v)) {
        return Err(invalid());
    }
    Ok((format!("{owner}/{repo}"), version.map(str::to_owned)))
}

fn checked_id(id: &str) -> Result<&str> {
    let valid = !id.is_empty()
        && id.len() <= MAX_NAME_CHARS
        && id.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'));
    if valid {
        Ok(id)
    } else {
        Err(Error::Parse("Replicate returned an invalid prediction id".into()))
    }
}

/// `scheme://authority` and the rest of a URL.
fn split_url(url: &str) -> Option<(&str, &str)> {
    let after_scheme = url.find("://")? + 3;
    let path_start = url[after_scheme..].find(['/', '?']).map_or(url.len(), |i| after_scheme + i);
    Some((&url[..path_start], &url[path_start..]))
}

fn authority(origin: &str) -> &str {
    origin.split_once("://").map_or(origin, |(_, rest)| rest)
}

impl Replicate {
    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, api_token: &SecretString) -> Result<Self> {
        Self::with_config(model, api_token, HttpConfig::new(BASE_URL))
    }

    /// Creates a model with the token from `REPLICATE_API_TOKEN`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates a model with a custom endpoint or limits; `config.base_url`
    /// is the API root (`https://api.replicate.com/v1`).
    pub fn with_config(
        model: impl Into<String>,
        api_token: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        let model = model.into();
        let (name, version) = model_parts(&model)?;
        let create_path = match version {
            Some(_) => "/predictions".to_owned(),
            None => format!("/models/{name}/predictions"),
        };
        Ok(Self {
            http: client(PROVIDER, api_token, config.clone())?,
            config,
            token: api_token.clone(),
            model: model.trim().to_owned(),
            create_path,
            version,
            input: Map::new(),
            prompt_key: "prompt".to_owned(),
            system_prompt_key: None,
            wait: MAX_WAIT,
            poll_interval: DEFAULT_POLL_INTERVAL,
            timeout: DEFAULT_TIMEOUT,
        })
    }

    /// Sends an input with every prediction, such as `top_p`. Inputs set by
    /// the request (the prompt, `max_tokens`, `temperature`,
    /// `stop_sequences`) replace these.
    #[must_use]
    pub fn with_input(mut self, name: impl Into<String>, value: Value) -> Self {
        self.input.insert(name.into(), value);
        self
    }

    /// Puts the prompt under another input name than `prompt`.
    #[must_use]
    pub fn with_prompt_key(mut self, key: impl Into<String>) -> Self {
        self.prompt_key = key.into();
        self
    }

    /// Sends system messages in their own input, such as `system_prompt`,
    /// instead of in the prompt.
    #[must_use]
    pub fn with_system_prompt_key(mut self, key: impl Into<String>) -> Self {
        self.system_prompt_key = Some(key.into());
        self
    }

    /// How long the create request may wait for the result (`Prefer: wait`),
    /// at most 60 seconds; zero turns waiting off. Polling continues after it.
    #[must_use]
    pub fn with_wait(mut self, wait: Duration) -> Self {
        self.wait = wait.min(MAX_WAIT);
        self
    }

    /// Time between polls of an unfinished prediction (default one second).
    #[must_use]
    pub fn with_poll_interval(mut self, interval: Duration) -> Self {
        self.poll_interval = interval;
        self
    }

    /// Longest time a prediction may take before it is canceled and the
    /// call fails with [`Error::Timeout`] (default ten minutes).
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    fn input_for(&self, request: &ChatRequest) -> Result<Map<String, Value>> {
        if !request.tools.is_empty() {
            return Err(Error::InvalidInput("Replicate text models take no tools".into()));
        }
        if request.output_schema.is_some() {
            return Err(Error::InvalidInput(
                "Replicate text models cannot be held to an output schema".into(),
            ));
        }
        let mut input = self.input.clone();
        let (system, prompt) = flatten(&request.messages, self.system_prompt_key.is_some())?;
        input.insert(self.prompt_key.clone(), prompt.into());
        if let (Some(key), Some(system)) = (&self.system_prompt_key, system) {
            input.insert(key.clone(), system.into());
        }
        if let Some(max_tokens) = request.max_tokens {
            input.insert("max_tokens".into(), max_tokens.into());
        }
        if let Some(temperature) = request.temperature {
            input.insert("temperature".into(), f64::from(temperature).into());
        }
        if !request.stop.is_empty() {
            input.insert("stop_sequences".into(), request.stop.join(",").into());
        }
        Ok(input)
    }

    async fn create(&self, input: &Map<String, Value>, stream: bool) -> Result<Prediction> {
        let body = CreateRequest { version: self.version.as_deref(), input, stream };
        if stream || self.wait.is_zero() {
            return self.http.post_json(&self.create_path, &body).await;
        }
        let wait = format!("wait={}", self.wait.as_secs().max(1));
        self.http.clone().with_header("prefer", &wait)?.post_json(&self.create_path, &body).await
    }

    /// Polls until the prediction ends, canceling it at the time limit.
    async fn finish(&self, mut prediction: Prediction, started: Instant) -> Result<Prediction> {
        while !prediction.is_finished() {
            let id = checked_id(&prediction.id)?.to_owned();
            if started.elapsed() >= self.timeout {
                // Best effort: the prediction would otherwise keep running and cost money.
                let _ = self
                    .http
                    .post_json::<Value>(&format!("/predictions/{id}/cancel"), &Map::new())
                    .await;
                return Err(Error::Timeout(self.timeout));
            }
            tokio::time::sleep(self.poll_interval).await;
            prediction = self.http.get_json(&format!("/predictions/{id}")).await?;
        }
        Ok(prediction)
    }

    /// A client for a stream URL. The token goes only to Replicate's hosts.
    fn stream_client(&self, url: &str) -> Result<(HttpClient, String)> {
        let (origin, path) = split_url(url)
            .ok_or_else(|| Error::Parse("Replicate returned an invalid stream URL".into()))?;
        let host = authority(origin);
        let own_host = split_url(&self.config.base_url).map(|(o, _)| authority(o));
        let trusted = own_host == Some(host)
            || host == "replicate.com"
            || host.ends_with(".replicate.com")
            || host.ends_with(".replicate.net");
        let config = HttpConfig { base_url: origin.to_owned(), ..self.config.clone() };
        let mut http = HttpClient::new(PROVIDER, config)?
            .with_header("accept", "text/event-stream")?
            .with_header("cache-control", "no-store")?;
        if trusted {
            http = http.with_secret("authorization", "Bearer ", &self.token)?;
        }
        let path = if path.is_empty() { "/".to_owned() } else { path.to_owned() };
        Ok((http, path))
    }
}

/// The prompt, and the system text when it is kept apart.
fn flatten(messages: &[Message], separate_system: bool) -> Result<(Option<String>, String)> {
    let text_of = |content: &[ContentBlock]| -> Result<String> {
        content
            .iter()
            .map(|block| match block {
                ContentBlock::Text { text, .. } => Ok(text.as_str()),
                _ => Err(Error::InvalidInput("Replicate text models take only text".into())),
            })
            .collect()
    };
    let mut system = Vec::new();
    let mut turns = Vec::new();
    for message in messages {
        match message {
            Message::System { content, .. } if separate_system => system.push(content.clone()),
            Message::System { content, .. } => turns.push(("System", content.clone())),
            Message::Human { content, .. } => turns.push(("Human", text_of(content)?)),
            Message::Ai(reply) => turns.push(("AI", reply.text())),
            Message::Tool(result) => turns.push(("Tool result", result.content.clone())),
            Message::Remove(_) => {
                return Err(Error::InvalidInput(
                    "a RemoveMessage cannot be sent to a chat model".into(),
                ));
            }
        }
    }
    let system = (!system.is_empty()).then(|| system.join("\n\n"));
    let prompt = match turns.as_slice() {
        [("Human", text)] => text.clone(),
        [] => return Err(Error::InvalidInput("the request has no messages".into())),
        _ => {
            let mut prompt: String =
                turns.iter().map(|(role, text)| format!("{role}: {text}\n\n")).collect();
            prompt.push_str("AI:");
            prompt
        }
    };
    Ok((system, prompt))
}

#[async_trait]
impl ChatModel for Replicate {
    fn provider(&self) -> &str {
        PROVIDER
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    fn supports_media(&self, _media_type: &str) -> bool {
        false
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        let input = self.input_for(request)?;
        let started = Instant::now();
        let prediction = self.create(&input, false).await?;
        self.finish(prediction, started).await?.into_message(&self.model)
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let input = self.input_for(request)?;
        let started = Instant::now();
        let prediction = self.create(&input, true).await?;
        let url = prediction.urls.stream.clone().filter(|_| !prediction.is_finished());
        let Some(url) = url else {
            let message = self.finish(prediction, started).await?.into_message(&self.model)?;
            return Ok(futures::stream::iter([Ok(message.into())]).boxed());
        };
        let (http, path) = self.stream_client(&url)?;
        let bytes = http.get_stream(&path).await?;
        let max = http.max_response_bytes();
        let decoder =
            Decoder { id: Some(prediction.id), model: Some(self.model.clone()), done: false };
        Ok(chunk_stream(decode_sse(bytes, max), decoder))
    }
}

/// Reads `output`, `error` and `done` events.
struct Decoder {
    /// Sent with the first chunk.
    id: Option<String>,
    model: Option<String>,
    done: bool,
}

impl ChunkDecoder for Decoder {
    type Event = SseEvent;

    fn decode(&mut self, event: SseEvent) -> Result<Option<AiMessageChunk>> {
        let mut chunk = match event.event.as_str() {
            "output" if !event.data.is_empty() => AiMessageChunk {
                deltas: vec![ContentDelta::Text { index: 0, text: event.data }],
                ..Default::default()
            },
            "error" => {
                let detail = serde_json::from_str::<Value>(&event.data)
                    .ok()
                    .and_then(|v| v.get("detail").and_then(Value::as_str).map(str::to_owned))
                    .unwrap_or(event.data);
                return Err(stream_error(PROVIDER, detail, false));
            }
            "done" => {
                self.done = true;
                let reason = serde_json::from_str::<Value>(&event.data)
                    .ok()
                    .and_then(|v| v.get("reason").and_then(Value::as_str).map(str::to_owned));
                if let Some(reason) = reason.filter(|r| !r.is_empty()) {
                    return Err(stream_error(
                        PROVIDER,
                        format!("the prediction ended: {reason}"),
                        false,
                    ));
                }
                AiMessageChunk { stop_reason: Some(StopReason::EndTurn), ..Default::default() }
            }
            _ => return Ok(None),
        };
        chunk.id = self.id.take();
        chunk.model = self.model.take();
        if let Some(model) = &chunk.model {
            chunk.response_metadata.insert("model_name".into(), model.clone().into());
        }
        Ok(Some(chunk))
    }

    fn is_done(&self) -> bool {
        self.done
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn model_names_cannot_change_the_path() {
        assert_eq!(model_parts("meta/llama-3").unwrap(), ("meta/llama-3".into(), None));
        assert_eq!(model_parts("a/b:5c7d").unwrap().1.as_deref(), Some("5c7d"));
        for bad in ["", "a", "a/b/c", "../b", "a/..", "a/b?x", "a/b:", "a/b:c/d", "a/b#", ".a/b"] {
            assert!(model_parts(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn splits_urls() {
        assert_eq!(
            split_url("https://stream.replicate.com/v1/files/abc?x=1"),
            Some(("https://stream.replicate.com", "/v1/files/abc?x=1"))
        );
        assert_eq!(split_url("http://127.0.0.1:9"), Some(("http://127.0.0.1:9", "")));
        assert_eq!(split_url("nonsense"), None);
    }

    #[test]
    fn flattens_conversations() {
        let one = flatten(&[Message::human("Hi")], false).unwrap();
        assert_eq!(one, (None, "Hi".to_owned()));
        let many = flatten(&[Message::system("Be kind"), Message::human("Hi")], false).unwrap();
        assert_eq!(many.1, "System: Be kind\n\nHuman: Hi\n\nAI:");
        let apart = flatten(&[Message::system("Be kind"), Message::human("Hi")], true).unwrap();
        assert_eq!(apart, (Some("Be kind".to_owned()), "Hi".to_owned()));
    }
}

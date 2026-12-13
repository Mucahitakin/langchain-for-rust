//! `_ChatOpenAICodex`: an experimental chat model authenticated by ChatGPT
//! OAuth against the ChatGPT Codex backend
//! (`https://chatgpt.com/backend-api/codex`).
//!
//! This is not an official OpenAI API integration. Use it only where your
//! OpenAI account, workspace, plan and OpenAI's terms permit
//! ChatGPT-authenticated Codex access.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use async_trait::async_trait;
use langchain_core::language_models::{
    LEAVE_STRICT_UNSET, ModelProfile, StructuredOutputStyle, collect_stream,
};
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Error, Message, Result};
use langchain_http::{HttpClient, HttpConfig, RequestSigner, SignableRequest};
use serde_json::{Value, json};

use crate::chatgpt_oauth::{ChatGptTokenProvider, FileChatGptTokenProvider};
use crate::llm_string::{Binding, finish_params, process_env};
use crate::{ChatOpenAi, Compatibility};

/// The Codex backend.
pub const CHATGPT_CODEX_BASE_URL: &str = "https://chatgpt.com/backend-api/codex";
/// The `originator` header name.
pub const ORIGINATOR_HEADER: &str = "originator";
/// The default `originator`, identifying requests as LangChain's.
pub const ORIGINATOR_VALUE: &str = "langchain";
/// The variable overriding the default `originator`.
pub const ORIGINATOR_ENV_VAR: &str = "LANGCHAIN_CODEX_ORIGINATOR";
/// The account header.
pub const ACCOUNT_ID_HEADER: &str = "ChatGPT-Account-Id";
/// The header the backend keys its prompt cache on.
pub const SESSION_ID_HEADER: &str = "session-id";
/// The generic developer prompt sent without a system message.
pub const DEFAULT_INSTRUCTIONS: &str = "You are ChatGPT, a large language model trained by OpenAI.";
/// The warning given once per process.
pub const EXPERIMENTAL_UNOFFICIAL_WARNING: &str = "`_ChatOpenAICodex` is experimental and \
     unofficial. It uses ChatGPT subscription OAuth against Codex endpoints and must only be used \
     where permitted by your OpenAI account, workspace, plan, and applicable OpenAI terms and \
     policies. You are responsible for implementing and operating it responsibly, including \
     respecting OpenAI's usage policies, rate limits, and safeguards.";

static WARNED: AtomicBool = AtomicBool::new(false);

/// `_default_originator`.
fn default_originator() -> String {
    std::env::var(ORIGINATOR_ENV_VAR)
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| ORIGINATOR_VALUE.into())
}

/// The `Authorization` and `ChatGPT-Account-Id` headers of each request,
/// from a token the provider refreshes as needed.
struct OAuthSigner(Arc<dyn ChatGptTokenProvider>);

#[async_trait]
impl RequestSigner for OAuthSigner {
    async fn sign(&self, _request: &SignableRequest<'_>) -> Result<Vec<(String, String)>> {
        let token = self.0.get_token().await?;
        let mut headers =
            vec![("authorization".to_owned(), format!("Bearer {}", token.access_token()))];
        if let Some(account) = token.account_id.filter(|a| !a.is_empty()) {
            headers.push((ACCOUNT_ID_HEADER.to_owned(), account));
        }
        Ok(headers)
    }
}

/// `_ChatOpenAICodex`: a `ChatOpenAI` on the Codex backend, authenticated
/// by a [`ChatGptTokenProvider`]. As the backend requires, every request
/// goes through the Responses API, streamed, with `store: false`.
///
/// System messages are lifted out of the input and sent, joined with blank
/// lines, as one leading `developer` message (the backend rejects system
/// entries); without any, [`with_instructions`](Self::with_instructions)'
/// prompt (by default [`DEFAULT_INSTRUCTIONS`]) is sent, and an empty one
/// sends none. Each request carries `originator` and `session-id` headers.
#[derive(Clone)]
pub struct ChatOpenAiCodex {
    inner: ChatOpenAi,
    instructions: String,
    model: String,
    provider: Arc<dyn ChatGptTokenProvider>,
    config: HttpConfig,
    originator: Option<String>,
    session_id: Option<String>,
    fields: Vec<(String, Value)>,
}

impl ChatOpenAiCodex {
    /// A model reading the token store at
    /// [`default_store_path`](crate::chatgpt_oauth::default_store_path).
    ///
    /// # Errors
    ///
    /// When the client cannot be built.
    pub fn new(model: impl Into<String>) -> Result<Self> {
        Self::with_token_provider(model, Arc::new(FileChatGptTokenProvider::from_default_store()))
    }

    /// A model authenticated by `provider`.
    ///
    /// # Errors
    ///
    /// When the client cannot be built.
    pub fn with_token_provider(
        model: impl Into<String>,
        provider: Arc<dyn ChatGptTokenProvider>,
    ) -> Result<Self> {
        Self::with_config(model, provider, crate::sdk_http_config(CHATGPT_CODEX_BASE_URL))
    }

    /// A model with custom limits. The base URL is pinned to
    /// [`CHATGPT_CODEX_BASE_URL`] (a loopback URL is accepted, for tests):
    /// another endpoint would receive the OAuth bearer token.
    ///
    /// # Errors
    ///
    /// Any other base URL, as LangChain refuses it.
    pub fn with_config(
        model: impl Into<String>,
        provider: Arc<dyn ChatGptTokenProvider>,
        config: HttpConfig,
    ) -> Result<Self> {
        if !WARNED.swap(true, Ordering::SeqCst) {
            tracing::warn!("{EXPERIMENTAL_UNOFFICIAL_WARNING}");
        }
        let base = config.base_url.trim_end_matches('/');
        let loopback = url::Url::parse(base).is_ok_and(|u| match u.host() {
            Some(url::Host::Domain(d)) => d == "localhost",
            Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
            Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
            None => false,
        });
        if base != CHATGPT_CODEX_BASE_URL && !loopback {
            return Err(Error::InvalidInput(format!(
                "`_ChatOpenAICodex` requires `base_url='{CHATGPT_CODEX_BASE_URL}'`; got \
                 `base_url='{base}'`. Use `ChatOpenAI` if you need to target a different endpoint."
            )));
        }
        let model = model.into();
        let originator = Some(default_originator());
        let session_id = Some(uuid::Uuid::new_v4().to_string());
        let inner =
            build(&model, &provider, &config, originator.as_deref(), session_id.as_deref(), &[])?;
        Ok(Self {
            inner,
            instructions: DEFAULT_INSTRUCTIONS.into(),
            model,
            provider,
            config,
            originator,
            session_id,
            fields: Vec::new(),
        })
    }

    /// A constructor argument, as [`ChatOpenAi::with_body_field`] takes it
    /// (`reasoning`, `temperature`, ...). The values the backend requires
    /// (`use_responses_api=True`, `store=False`, `streaming=True`) cannot be
    /// changed, and `base_url` and `api_key` cannot be given, as in
    /// LangChain.
    ///
    /// # Errors
    ///
    /// Those fields with other values, and what `with_body_field` refuses.
    pub fn with_body_field(mut self, name: &str, value: Value) -> Result<Self> {
        let forced = match name {
            "use_responses_api" | "streaming" => Some(Value::Bool(true)),
            "store" => Some(Value::Bool(false)),
            _ => None,
        };
        if let Some(forced) = forced {
            if !value.is_null() && value != forced {
                let shown = |v: &Value| match v {
                    Value::Bool(true) => "True".to_owned(),
                    Value::Bool(false) => "False".to_owned(),
                    other => langchain_core::utils::python::repr_value(other),
                };
                return Err(Error::InvalidInput(format!(
                    "`_ChatOpenAICodex` requires `{name}={}`; got `{name}={}`. Use `ChatOpenAI` if \
                     you need to customize this.",
                    shown(&forced),
                    shown(&value)
                )));
            }
            return Ok(self);
        }
        if name == "max_retries" {
            // A client setting, as `BaseChatOpenAI.max_retries` is.
            return match &value {
                Value::Null => Ok(self),
                Value::Number(n) => match n.as_u64().and_then(|n| u32::try_from(n).ok()) {
                    Some(n) => self.with_max_retries(n),
                    None => Err(Error::InvalidInput(format!("invalid max_retries: {n}"))),
                },
                other => Err(Error::InvalidInput(format!(
                    "invalid max_retries: {}",
                    langchain_core::utils::python::repr_value(other)
                ))),
            };
        }
        if matches!(name, "base_url" | "openai_api_base") && !value.is_null() {
            return Err(Error::InvalidInput(format!(
                "`_ChatOpenAICodex` requires `{name}='{CHATGPT_CODEX_BASE_URL}'`; got \
                 `{name}={}`. Use `ChatOpenAI` if you need to target a different endpoint.",
                langchain_core::utils::python::repr_value(&value)
            )));
        }
        if matches!(name, "api_key" | "openai_api_key") && !value.is_null() {
            return Err(Error::InvalidInput(format!(
                "`_ChatOpenAICodex` manages authentication via `token_provider`; drop the \
                 explicit `{name}=`. Use `ChatOpenAI` if you want API-key authentication."
            )));
        }
        self.inner = self.inner.with_body_field(name, value.clone())?;
        self.fields.push((name.to_owned(), value));
        Ok(self)
    }

    /// The developer prompt sent when the input has no system message; an
    /// empty string sends none.
    #[must_use]
    pub fn with_instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions = instructions.into();
        self
    }

    /// The `originator` header; `None` leaves it out.
    ///
    /// # Errors
    ///
    /// A value that is not a valid header.
    pub fn with_originator(mut self, originator: Option<&str>) -> Result<Self> {
        self.originator = originator.map(str::to_owned);
        self.rebuild()
    }

    /// The `session-id` header the backend keys its prompt cache on (a
    /// random UUID per instance by default); `None` leaves it out.
    ///
    /// # Errors
    ///
    /// A value that is not a valid header.
    pub fn with_session_id(mut self, session_id: Option<&str>) -> Result<Self> {
        self.session_id = session_id.map(str::to_owned);
        self.rebuild()
    }

    /// `max_retries`, the OpenAI SDK client's retries after the first
    /// attempt (its retry policy, 2 by default).
    ///
    /// # Errors
    ///
    /// When the client cannot be built.
    pub fn with_max_retries(mut self, max_retries: u32) -> Result<Self> {
        self.config.retry.max_retries = max_retries;
        self.rebuild()
    }

    fn rebuild(mut self) -> Result<Self> {
        self.inner = build(
            &self.model,
            &self.provider,
            &self.config,
            self.originator.as_deref(),
            self.session_id.as_deref(),
            &self.fields,
        )?;
        Ok(self)
    }

    /// The developer prompt of `request` and the request without its
    /// system messages, `_get_request_payload`'s lift.
    fn lift_system_messages(&self, request: &ChatRequest) -> (String, ChatRequest) {
        let is_instruction = |m: &Message| matches!(m, Message::System { .. });
        if !request.messages.iter().any(is_instruction) {
            return (self.instructions.clone(), request.clone());
        }
        let prompt = request
            .messages
            .iter()
            .filter_map(|m| match m {
                Message::System { content, .. } => Some(content.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        let mut stripped = request.clone();
        stripped.messages.retain(|m| !is_instruction(m));
        (prompt, stripped)
    }
}

/// The inner model: the Responses API on a client signing each request.
fn build(
    model: &str,
    provider: &Arc<dyn ChatGptTokenProvider>,
    config: &HttpConfig,
    originator: Option<&str>,
    session_id: Option<&str>,
    fields: &[(String, Value)],
) -> Result<ChatOpenAi> {
    let mut http = HttpClient::new("openai", config.clone())?
        .with_signer(Arc::new(OAuthSigner(Arc::clone(provider))));
    if let Some(originator) = originator {
        http = http.with_named_header(ORIGINATOR_HEADER, originator)?;
    }
    if let Some(session_id) = session_id.filter(|s| !s.is_empty()) {
        http = http.with_named_header(SESSION_ID_HEADER, session_id)?;
    }
    let mut model = ChatOpenAi::from_client(http, model, Compatibility::openai())
        .with_responses_api(true)
        .with_connection(config);
    for (name, value) in fields {
        model = model.with_body_field(name.clone(), value.clone())?;
    }
    Ok(model)
}

#[async_trait]
impl ChatModel for ChatOpenAiCodex {
    /// `ls_provider`'s `openai-codex`.
    fn provider(&self) -> &str {
        "openai-codex"
    }

    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    /// OpenAI's profile, with mid-conversation system messages and tools
    /// off: system content is flattened into the leading developer message.
    fn profile(&self) -> Option<ModelProfile> {
        self.inner.profile().map(|mut profile| {
            profile.mid_conversation_system_messages = Some(false);
            profile.mid_conversation_tools = Some(false);
            profile
        })
    }

    fn supports_native_structured_output(&self) -> bool {
        self.inner.supports_native_structured_output()
    }

    fn structured_output_style(&self, request: &ChatRequest) -> StructuredOutputStyle {
        self.inner.structured_output_style(request)
    }

    /// `_ChatOpenAICodex`'s, which is not LangChain-serializable; `None`
    /// where [`ChatOpenAi`] gives it for the call.
    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        let params = self
            .inner
            .constructor_arguments(settings)?
            .set("store", false)
            .set("streaming", true)
            .base_chat_openai(&[], &process_env)?
            .base_chat_openai_params();
        let mut kwargs = Binding::BASE_OPENAI.kwargs(call, self.inner.provider())?;
        // `with_structured_output` leaves its mark under this model's name.
        let options = call.provider_options.get(self.provider());
        if let Some(unset) = options.and_then(|o| o.get(LEAVE_STRICT_UNSET)) {
            kwargs.insert(LEAVE_STRICT_UNSET.into(), unset.clone());
        }
        Some(finish_params(params, "openai-codex-chat", kwargs, &call.stop))
    }

    fn supports_media(&self, media_type: &str) -> bool {
        self.inner.supports_media(media_type)
    }

    async fn get_num_tokens_from_messages(
        &self,
        messages: &[Message],
        tools: Option<&[langchain_core::tools::ToolDefinition]>,
    ) -> Result<u64> {
        self.inner.get_num_tokens_from_messages(messages, tools).await
    }

    /// The streamed reply, collected: the backend only accepts streams.
    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        collect_stream(self.stream(request).await?).await
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let (prompt, stripped) = self.lift_system_messages(request);
        self.inner
            .stream_responses_with(&stripped, |payload| {
                if !prompt.is_empty() {
                    let developer =
                        json!({"type": "message", "role": "developer", "content": prompt});
                    let mut input = match payload.remove("input") {
                        Some(Value::Array(items)) => items,
                        _ => Vec::new(),
                    };
                    input.insert(0, developer);
                    payload.insert("input".into(), Value::Array(input));
                }
                if payload.get("instructions").is_some_and(Value::is_null) {
                    payload.remove("instructions");
                }
                payload.insert("store".into(), Value::Bool(false));
            })
            .await
    }
}

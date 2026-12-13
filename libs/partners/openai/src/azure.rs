//! Azure OpenAI: the same Chat Completions and embeddings APIs, served from a
//! resource endpoint such as `https://my-resource.openai.azure.com`.
//!
//! Two URL styles exist, chosen with [`AzureApi`]:
//!
//! - [`AzureApi::V1`]: `{endpoint}/openai/v1/chat/completions`, with the
//!   deployment name in the body's `model` field and no `api-version`.
//! - [`AzureApi::Versioned`]: the older
//!   `{endpoint}/openai/deployments/{deployment}/chat/completions?api-version=…`.
//!
//! Keys go in the `api-key` header. A Microsoft Entra ID access token
//! (scope `https://cognitiveservices.azure.com/.default`) goes in
//! `Authorization: Bearer`; this crate does not fetch or refresh tokens, so
//! build a new model when the token expires.

use std::borrow::Cow;

use async_trait::async_trait;
use langchain_core::language_models::{LEAVE_STRICT_UNSET, ModelProfile};
use langchain_core::{
    AiMessage, ChatModel, ChatRequest, ChunkStream, Embeddings, Error, Result, SecretString,
};
use langchain_http::{HttpClient, HttpConfig};
use serde_json::{Value, json};

use crate::llm_string::{Binding, Env, one_forced_tool, process_env};
use crate::{ChatOpenAi, Compatibility, OpenAiEmbeddings, chat_models, embeddings, profiles};

/// Provider name of the Azure models.
pub const AZURE_PROVIDER: &str = "azure_openai";

const API_KEY_VARIABLE: &str = "AZURE_OPENAI_API_KEY";
const ENDPOINT_VARIABLE: &str = "AZURE_OPENAI_ENDPOINT";
const INSTANCE_VARIABLE: &str = "AZURE_OPENAI_API_INSTANCE_NAME";
const API_VERSION_VARIABLE: &str = "AZURE_OPENAI_API_VERSION";
/// `AzureChatOpenAI`'s fields beyond `BaseChatOpenAI`'s, without the keys.
const FIELDS: &[&str] = &[
    "azure_endpoint",
    "deployment_name",
    "openai_api_version",
    "model_version",
    "openai_api_type",
    "validate_base_url",
];
/// The model's two ways to authenticate, as fields of `AzureChatOpenAI`.
const API_KEY_FIELD: &str = "openai_api_key";
const TOKEN_VARIABLE: &str = "AZURE_OPENAI_AD_TOKEN";
const TOKEN_FIELD: &str = "azure_ad_token";

const COMPAT: Compatibility = Compatibility {
    provider: AZURE_PROVIDER,
    stream_chunk_timeout: true,
    ..Compatibility::openai()
};

/// How requests authenticate.
#[derive(Debug, Clone)]
pub enum AzureCredential {
    /// A resource key, sent as the `api-key` header.
    ApiKey(SecretString),
    /// A Microsoft Entra ID access token, sent as `Authorization: Bearer`.
    BearerToken(SecretString),
}

/// Which Azure URL style to use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AzureApi {
    /// The v1 API at `{endpoint}/openai/v1`, without dated versions.
    V1,
    /// The deployment API at `{endpoint}/openai/deployments/{deployment}`
    /// with this `api-version`, for example `2024-10-21`.
    Versioned(String),
}

impl AzureApi {
    /// `Versioned` from `AZURE_OPENAI_API_VERSION` when it is set, else `V1`.
    pub fn from_env() -> Self {
        match std::env::var(API_VERSION_VARIABLE) {
            Ok(version) if !version.trim().is_empty() => Self::Versioned(version.trim().to_owned()),
            _ => Self::V1,
        }
    }
}

/// Reads the endpoint from `AZURE_OPENAI_ENDPOINT`, or builds it from
/// `AZURE_OPENAI_API_INSTANCE_NAME`.
/// The endpoint from `AZURE_OPENAI_ENDPOINT`, or else
/// `https://{AZURE_OPENAI_API_INSTANCE_NAME}.openai.azure.com`, LangChain's
/// default `azure_endpoint`.
pub fn azure_endpoint_from_env() -> Result<String> {
    endpoint_from_env()
}

fn endpoint_from_env() -> Result<String> {
    if let Ok(endpoint) = std::env::var(ENDPOINT_VARIABLE)
        && !endpoint.trim().is_empty()
    {
        return Ok(endpoint.trim().to_owned());
    }
    match std::env::var(INSTANCE_VARIABLE) {
        Ok(name) if is_name(name.trim(), false) => {
            Ok(format!("https://{}.openai.azure.com", name.trim()))
        }
        Ok(name) if !name.trim().is_empty() => {
            Err(Error::Config(format!("{INSTANCE_VARIABLE} is not a valid resource name")))
        }
        _ => Err(Error::Config(format!(
            "environment variable {ENDPOINT_VARIABLE} (or {INSTANCE_VARIABLE}) is not set"
        ))),
    }
}

/// The field of `AzureChatOpenAI` that holds `credential`.
fn credential_field(credential: &AzureCredential) -> &'static str {
    match credential {
        AzureCredential::ApiKey(_) => API_KEY_FIELD,
        AzureCredential::BearerToken(_) => TOKEN_FIELD,
    }
}

/// Letters, digits and `-`, plus `_` and `.` when `extended`.
fn is_name(value: &str, extended: bool) -> bool {
    !value.is_empty()
        && value.bytes().all(|b| {
            b.is_ascii_alphanumeric() || b == b'-' || (extended && (b == b'_' || b == b'.'))
        })
}

/// Builds the client and the request path for `resource_path`, such as
/// `/chat/completions`. `config.base_url` is the resource endpoint.
fn azure_client(
    deployment: &str,
    api: &AzureApi,
    credential: &AzureCredential,
    config: HttpConfig,
    resource_path: &str,
) -> Result<(HttpClient, String)> {
    azure_client_at(deployment, api, credential, config, resource_path, true)
}

/// As [`azure_client`]; with `per_deployment` false, the dated API is used
/// at `{endpoint}/openai` instead of the deployment's path, as the OpenAI
/// SDK's `AzureOpenAI` client sends the Responses API.
fn azure_client_at(
    deployment: &str,
    api: &AzureApi,
    credential: &AzureCredential,
    mut config: HttpConfig,
    resource_path: &str,
    per_deployment: bool,
) -> Result<(HttpClient, String)> {
    if !is_name(deployment, true) {
        return Err(Error::Config(
            "the deployment name may only hold letters, digits, `-`, `_` and `.`".into(),
        ));
    }
    // Accept endpoints copied with the API suffix already on them.
    let endpoint = config.base_url.trim().trim_end_matches('/');
    let endpoint = endpoint
        .strip_suffix("/openai/v1")
        .or_else(|| endpoint.strip_suffix("/openai"))
        .unwrap_or(endpoint)
        .to_owned();
    let path = match api {
        AzureApi::V1 => {
            config.base_url = format!("{endpoint}/openai/v1");
            resource_path.to_owned()
        }
        AzureApi::Versioned(version) => {
            if !is_name(version, true) {
                return Err(Error::Config("the api-version has invalid characters".into()));
            }
            config.base_url = if per_deployment {
                format!("{endpoint}/openai/deployments/{deployment}")
            } else {
                format!("{endpoint}/openai")
            };
            format!("{resource_path}?api-version={version}")
        }
    };
    let http = HttpClient::new(AZURE_PROVIDER, config)?;
    let http = match credential {
        AzureCredential::ApiKey(key) => http.with_secret("api-key", "", key)?,
        AzureCredential::BearerToken(token) => {
            http.with_secret("authorization", "Bearer ", token)?
        }
    };
    Ok((http, path))
}

/// The client and path for `resource_path` at a full `base_url`, as the
/// OpenAI SDK's `AzureOpenAI(base_url=...)` sends it: a deployment endpoint
/// (`deployments` true) gets `/deployments/{model}` in front unless the URL
/// already names one; the `api-version` query goes on every path.
#[allow(clippy::too_many_arguments)]
fn base_url_client(
    model: &str,
    base_url: &str,
    api_version: &str,
    credential: &AzureCredential,
    mut config: HttpConfig,
    resource_path: &str,
    deployments: bool,
) -> Result<(HttpClient, String)> {
    if !is_name(api_version, true) {
        return Err(Error::Config("the api-version has invalid characters".into()));
    }
    config.base_url = base_url.trim().trim_end_matches('/').to_owned();
    let named = config
        .base_url
        .split_once("://")
        .map_or(config.base_url.as_str(), |(_, rest)| rest)
        .contains("/deployments");
    let path = if deployments && !named {
        if !is_name(model, true) {
            return Err(Error::Config(
                "the deployment name may only hold letters, digits, `-`, `_` and `.`".into(),
            ));
        }
        format!("/deployments/{model}{resource_path}?api-version={api_version}")
    } else {
        format!("{resource_path}?api-version={api_version}")
    };
    let http = HttpClient::new(AZURE_PROVIDER, config)?;
    let http = match credential {
        AzureCredential::ApiKey(key) => http.with_secret("api-key", "", key)?,
        AzureCredential::BearerToken(token) => {
            http.with_secret("authorization", "Bearer ", token)?
        }
    };
    Ok((http, path))
}

/// An Azure OpenAI chat model, named by its deployment.
#[derive(Clone)]
pub struct AzureChatOpenAi(ChatOpenAi);

impl AzureChatOpenAi {
    /// Creates a model for `deployment` on the resource at `endpoint`, such
    /// as `https://my-resource.openai.azure.com`.
    pub fn new(
        endpoint: &str,
        deployment: impl Into<String>,
        api: AzureApi,
        credential: &AzureCredential,
    ) -> Result<Self> {
        Self::with_config(deployment, api, credential, crate::sdk_http_config(endpoint))
    }

    /// Creates a model from `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`
    /// (or `AZURE_OPENAI_API_INSTANCE_NAME`) and `AZURE_OPENAI_API_VERSION`;
    /// without a version, the v1 API is used.
    pub fn from_env(deployment: impl Into<String>) -> Result<Self> {
        let credential = AzureCredential::ApiKey(SecretString::from_env(API_KEY_VARIABLE)?);
        Self::new(&endpoint_from_env()?, deployment, AzureApi::from_env(), &credential)
    }

    /// Creates a model with custom limits. `config.base_url` is the resource
    /// endpoint; the API path is added to it.
    pub fn with_config(
        deployment: impl Into<String>,
        api: AzureApi,
        credential: &AzureCredential,
        config: HttpConfig,
    ) -> Result<Self> {
        let deployment = deployment.into();
        let responses = match api {
            AzureApi::Versioned(_) => Some(azure_client_at(
                &deployment,
                &api,
                credential,
                config.clone(),
                "/responses",
                false,
            )?),
            AzureApi::V1 => None,
        };
        let (http, path) =
            azure_client(&deployment, &api, credential, config.clone(), chat_models::PATH)?;
        let mut model = ChatOpenAi::from_parts(http, deployment.clone(), COMPAT, path)
            .with_profile_lookup(profiles::azure_profile)
            .with_constructor_argument(credential_field(credential), true.into());
        // `AzureChatOpenAI` has no v1 API, so no string.
        if let AzureApi::Versioned(version) = api {
            model = model
                .with_connection(&config)
                .with_constructor_argument("azure_endpoint", config.base_url.into())
                .with_constructor_argument("deployment_name", deployment.into())
                .with_constructor_argument("openai_api_version", version.into());
        }
        if let Some((http, path)) = responses {
            model = model.with_responses_client(http, path);
        }
        Ok(Self(model))
    }

    /// Creates a model whose requests go to `base_url`, LangChain's
    /// `base_url=` (`openai_api_base`) as the OpenAI SDK's `AzureOpenAI`
    /// client uses it: Chat Completions at `{base_url}/chat/completions`
    /// when the URL names a deployment (`.../openai/deployments/{name}`),
    /// else at `{base_url}/deployments/{model}/chat/completions`, and the
    /// Responses API at `{base_url}/responses`, all with
    /// `?api-version={api_version}`. `model` is the body's `model`.
    /// `config.base_url` is replaced by `base_url`.
    pub fn with_base_url(
        model: impl Into<String>,
        base_url: &str,
        api_version: &str,
        credential: &AzureCredential,
        config: HttpConfig,
    ) -> Result<Self> {
        let model = model.into();
        let (http, path) = base_url_client(
            &model,
            base_url,
            api_version,
            credential,
            config.clone(),
            chat_models::PATH,
            true,
        )?;
        let (responses, responses_path) = base_url_client(
            &model,
            base_url,
            api_version,
            credential,
            config.clone(),
            "/responses",
            false,
        )?;
        let model = ChatOpenAi::from_parts(http, model, COMPAT, path)
            .with_profile_lookup(profiles::azure_profile)
            .with_connection(&config)
            .with_constructor_argument(credential_field(credential), true.into())
            .with_constructor_argument("openai_api_base", base_url.into())
            .with_constructor_argument("openai_api_version", api_version.into())
            .with_responses_client(responses, responses_path);
        Ok(Self(model))
    }

    /// See [`ChatOpenAi::with_constructor_argument`].
    #[must_use]
    pub fn with_constructor_argument(self, name: impl Into<String>, value: Value) -> Self {
        Self(self.0.with_constructor_argument(name, value))
    }

    /// `AzureChatOpenAI`'s `llm_string` in the environment `env`.
    pub(crate) fn string(
        &self,
        call: &ChatRequest,
        settings: &ChatRequest,
        env: Env<'_>,
    ) -> Option<String> {
        let mut arguments = self.0.constructor_arguments(settings)?;
        arguments.take("base_url");
        if arguments.get("deployment_name").is_some() {
            arguments.take("model_name");
        }
        let secret = |given: Option<Value>, variables: &[&str]| {
            given.is_some() || variables.iter().any(|name| env(name).is_some())
        };
        let key = secret(arguments.take(API_KEY_FIELD), &[API_KEY_VARIABLE, "OPENAI_API_KEY"]);
        let token = secret(arguments.take(TOKEN_FIELD), &[TOKEN_VARIABLE]);
        arguments = arguments
            .organization_from_headers()
            .organization_from_env(env)
            .or_env("openai_proxy", "OPENAI_PROXY", env)
            .or_env("azure_endpoint", ENDPOINT_VARIABLE, env)
            .or_env("openai_api_type", "OPENAI_API_TYPE", env)
            .or("openai_api_type", "azure")
            .or("validate_base_url", true)
            .base_chat_openai(FIELDS, env)?;
        // `disabled_params`, which `with_structured_output` applies.
        let disabled = arguments.get("model_name").is_none_or(|name| name != "gpt-4o");
        if arguments.get("disabled_params").is_some() {
            return None;
        }
        if disabled {
            arguments = arguments.set("disabled_params", json!({"parallel_tool_calls": null}));
        }
        if ["stream_usage", "openai_proxy", "openai_api_base"]
            .iter()
            .all(|name| arguments.get(name).is_none())
        {
            arguments = arguments.set("stream_usage", true);
        }
        let mut model =
            arguments.serialized(&["langchain", "chat_models", "azure_openai"], "AzureChatOpenAI");
        if key {
            model = model.secret(API_KEY_FIELD, API_KEY_VARIABLE);
        }
        if token {
            model = model.secret(TOKEN_FIELD, TOKEN_VARIABLE);
        }
        let mut call = Cow::Borrowed(call);
        if disabled && call.parallel_tool_calls == Some(false) && one_forced_tool(&call) {
            // Only `with_structured_output` leaves the argument out; without
            // its mark, the tool may have been bound by hand.
            let structured = call
                .provider_options
                .get(AZURE_PROVIDER)
                .is_some_and(|options| options.get(LEAVE_STRICT_UNSET).is_some());
            if !structured {
                return None;
            }
            call.to_mut().parallel_tool_calls = None;
        }
        Binding::BASE_OPENAI.serialized(model, &call, AZURE_PROVIDER)
    }

    /// See [`ChatOpenAi::with_tiktoken_model_name`]; without it, token
    /// counts use the deployment name.
    #[must_use]
    pub fn with_tiktoken_model_name(self, name: impl Into<String>) -> Self {
        Self(self.0.with_tiktoken_model_name(name))
    }

    /// Replaces the model's [profile](ChatModel::profile), LangChain's
    /// `profile=` argument. Without it, the profile is OpenAI's data for the
    /// deployment name, without `mid_conversation_tools`.
    #[must_use]
    pub fn with_profile(self, profile: ModelProfile) -> Self {
        Self(self.0.with_profile(profile))
    }

    /// See [`ChatOpenAi::with_header`].
    pub fn with_header(self, name: &'static str, value: &str) -> Result<Self> {
        self.0.with_header(name, value).map(Self)
    }

    /// See [`ChatOpenAi::with_body_field`].
    pub fn with_body_field(self, name: impl Into<String>, value: Value) -> Result<Self> {
        self.0.with_body_field(name, value).map(Self)
    }

    /// See [`ChatOpenAi::with_responses_api`]. The dated API sends Responses
    /// requests to `{endpoint}/openai/responses?api-version=…`.
    #[must_use]
    pub fn with_responses_api(self, use_responses_api: bool) -> Self {
        Self(self.0.with_responses_api(use_responses_api))
    }

    /// See [`ChatOpenAi::with_previous_response_id`].
    #[must_use]
    pub fn with_previous_response_id(self, use_previous_response_id: bool) -> Self {
        Self(self.0.with_previous_response_id(use_previous_response_id))
    }

    /// See [`ChatOpenAi::with_output_version`].
    #[must_use]
    pub fn with_output_version(self, version: impl Into<String>) -> Self {
        Self(self.0.with_output_version(version))
    }
}

#[async_trait]
impl ChatModel for AzureChatOpenAi {
    fn provider(&self) -> &str {
        AZURE_PROVIDER
    }

    fn model_name(&self) -> &str {
        self.0.model_name()
    }

    fn profile(&self) -> Option<ModelProfile> {
        self.0.profile()
    }

    fn supports_native_structured_output(&self) -> bool {
        self.0.supports_native_structured_output()
    }

    fn structured_output_style(
        &self,
        request: &ChatRequest,
    ) -> langchain_core::language_models::StructuredOutputStyle {
        self.0.structured_output_style(request)
    }

    fn supports_media(&self, media_type: &str) -> bool {
        self.0.supports_media(media_type)
    }

    /// `AzureChatOpenAI`'s; `None` with [`AzureApi::V1`], which it does not
    /// have, and where [`ChatOpenAi`] gives `None`.
    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        self.string(call, settings, &process_env)
    }

    /// `BaseChatOpenAI`'s tiktoken count, with the deployment name as the model name unless `tiktoken_model_name` is set (LangChain's `model_name` is `None` there, which tiktoken refuses).
    async fn get_num_tokens_from_messages(
        &self,
        messages: &[langchain_core::Message],
        tools: Option<&[langchain_core::tools::ToolDefinition]>,
    ) -> Result<u64> {
        self.0.get_num_tokens_from_messages(messages, tools).await
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        self.0.generate(request).await
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        self.0.stream(request).await
    }
}

/// Azure OpenAI embeddings, named by their deployment. Large inputs are sent
/// in concurrent batches.
#[derive(Clone)]
pub struct AzureOpenAiEmbeddings(OpenAiEmbeddings);

impl AzureOpenAiEmbeddings {
    /// Creates embeddings for `deployment` on the resource at `endpoint`.
    pub fn new(
        endpoint: &str,
        deployment: impl Into<String>,
        api: AzureApi,
        credential: &AzureCredential,
    ) -> Result<Self> {
        Self::with_config(deployment, api, credential, crate::sdk_http_config(endpoint))
    }

    /// Creates embeddings from the same variables as
    /// [`AzureChatOpenAi::from_env`].
    pub fn from_env(deployment: impl Into<String>) -> Result<Self> {
        let credential = AzureCredential::ApiKey(SecretString::from_env(API_KEY_VARIABLE)?);
        Self::new(&endpoint_from_env()?, deployment, AzureApi::from_env(), &credential)
    }

    /// Creates embeddings with custom limits. `config.base_url` is the
    /// resource endpoint.
    pub fn with_config(
        deployment: impl Into<String>,
        api: AzureApi,
        credential: &AzureCredential,
        config: HttpConfig,
    ) -> Result<Self> {
        let deployment = deployment.into();
        let (http, path) = azure_client(&deployment, &api, credential, config, embeddings::PATH)?;
        Ok(Self(OpenAiEmbeddings::from_parts(http, deployment, path)))
    }

    /// Creates embeddings whose requests go to `base_url`, LangChain's
    /// `base_url=` as the OpenAI SDK's `AzureOpenAI` client uses it:
    /// `{base_url}/embeddings` when the URL names a deployment, else
    /// `{base_url}/deployments/{model}/embeddings`, with
    /// `?api-version={api_version}`. `config.base_url` is replaced.
    pub fn with_base_url(
        model: impl Into<String>,
        base_url: &str,
        api_version: &str,
        credential: &AzureCredential,
        config: HttpConfig,
    ) -> Result<Self> {
        let model = model.into();
        let (http, path) = base_url_client(
            &model,
            base_url,
            api_version,
            credential,
            config,
            embeddings::PATH,
            true,
        )?;
        Ok(Self(OpenAiEmbeddings::from_parts(http, model, path)))
    }

    /// Asks for shorter vectors, if the model supports it.
    #[must_use]
    pub fn with_dimensions(self, dimensions: u32) -> Self {
        Self(self.0.with_dimensions(dimensions))
    }

    /// Adds a field to every request body, as
    /// [`OpenAiEmbeddings::with_body_field`].
    pub fn with_body_field(self, name: impl Into<String>, value: Value) -> Result<Self> {
        Ok(Self(self.0.with_body_field(name, value)?))
    }
}

#[async_trait]
impl Embeddings for AzureOpenAiEmbeddings {
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.0.embed_documents(texts).await
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        self.0.embed_query(text).await
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn build(endpoint: &str, deployment: &str, api: AzureApi) -> Result<(HttpClient, String)> {
        let key = AzureCredential::ApiKey("k".into());
        azure_client(deployment, &api, &key, HttpConfig::new(endpoint), "/chat/completions")
    }

    #[test]
    fn validates_names() {
        assert!(build("https://r.openai.azure.com/", "gpt-4o.mini_1", AzureApi::V1).is_ok());
        assert!(build("https://r.openai.azure.com/openai/v1/", "d", AzureApi::V1).is_ok());
        for bad in ["", "a/b", "a?x=1", "a b", "../x"] {
            assert!(build("https://r.openai.azure.com", bad, AzureApi::V1).is_err(), "{bad}");
        }
        let bad_version = AzureApi::Versioned("2024&x=1".into());
        assert!(build("https://r.openai.azure.com", "d", bad_version).is_err());
        let (_, path) = build("https://r", "d", AzureApi::Versioned("2024-10-21".into())).unwrap();
        assert_eq!(path, "/chat/completions?api-version=2024-10-21");
    }
}

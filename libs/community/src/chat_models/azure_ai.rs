//! Microsoft Foundry models through the OpenAI API, `langchain_azure_ai`'s
//! `AzureAIOpenAIApiChatModel` (a `ChatOpenAI` subclass).
//!
//! [`AzureAiOpenAiApiChatModel::from_options`] follows
//! `_configure_openai_credential_values`:
//!
//! - `project_endpoint` (else `AZURE_AI_PROJECT_ENDPOINT`, else
//!   `FOUNDRY_PROJECT_ENDPOINT`, when no `endpoint` is given) sends requests
//!   to `{project_endpoint}/openai/v1`, as `AIProjectClient.get_openai_client`
//!   does, with a Microsoft Entra token (scope `https://ai.azure.com/.default`)
//!   and the Responses API by default. An API key is refused there.
//! - Otherwise `endpoint`, else `AZURE_AI_OPENAI_ENDPOINT` as it is, else
//!   `AZURE_OPENAI_ENDPOINT` with `/openai/v1` appended. An API key is sent
//!   as `Authorization: Bearer`; an `api_version` (else
//!   `AZURE_OPENAI_API_VERSION`) goes in every request's `api-version`
//!   query. The Responses API is the default with a token credential, or with
//!   an API key and an API version; otherwise `ChatOpenAI` decides.
//!
//! Every client built here sends `x-ms-useragent: langchain-azure-ai`. Token
//! credentials are [`TokenSource`]s; [`AzureClientSecretCredential`]
//! fetches Entra tokens for a service principal, and
//! [`DefaultAzureCredential`] (environment, workload identity, managed
//! identity, Azure CLI, Azure PowerShell, Azure Developer CLI) is used when
//! a project endpoint has no credential.
//!
//! `bind_tools` of Python collects the `request_headers` of
//! `BuiltinTool`s (such as `ImageGenerationTool`'s
//! `x-ms-oai-image-generation-deployment`) into `extra_headers`; here
//! [`AzureAiOptions::bind_builtin_tools`] merges them into
//! [`AzureAiOptions::extra_headers`] (the caller's values win), which every
//! request sends, and returns the tool payloads for
//! `provider_options["azure_ai"]["server_tools"]`. The deprecated
//! `AzureAIChatCompletionsModel` (`azure-ai-inference`) is not ported.

use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, TokenSource};
use langchain_openai::{ChatOpenAi, Compatibility, HttpConfig};

pub use super::azure_identity::DefaultAzureCredential;
use crate::compat::{delegate_chat_model, openai_chat_model};
use crate::oauth::{ClientCredentials, StaticHeaders};

pub(crate) const COMPAT: Compatibility =
    // A `ChatOpenAI`: its `stream_chunk_timeout`.
    Compatibility {
        provider: "azure_ai",
        stream_chunk_timeout: true,
        ..Compatibility::openai()
    };

/// `_DEFAULT_FOUNDRY_SCOPE`.
pub const FOUNDRY_SCOPE: &str = "https://ai.azure.com/.default";

openai_chat_model! {
    /// A model deployment of a Microsoft Foundry resource, through its
    /// OpenAI v1 API.
    AzureAiOpenAiApiChatModel
}

delegate_chat_model!(AzureAiOpenAiApiChatModel);

/// `credential`: an API key (`str` or `AzureKeyCredential`) or a token
/// credential.
#[derive(Clone)]
pub enum AzureAiCredential {
    /// An API key.
    ApiKey(SecretString),
    /// A Microsoft Entra token credential; its tokens must be for
    /// [`FOUNDRY_SCOPE`].
    Token(Arc<dyn TokenSource>),
}

impl std::fmt::Debug for AzureAiCredential {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::ApiKey(_) => "ApiKey(..)",
            Self::Token(_) => "Token(..)",
        })
    }
}

/// `azure-identity`'s `ClientSecretCredential`: Entra tokens of a service
/// principal from `{authority}/{tenant}/oauth2/v2.0/token`.
#[derive(Debug)]
pub struct AzureClientSecretCredential {
    grant: ClientCredentials,
}

impl AzureClientSecretCredential {
    /// Tokens for `scope` (such as [`FOUNDRY_SCOPE`]). The authority is
    /// `AZURE_AUTHORITY_HOST`, else `https://login.microsoftonline.com`.
    pub fn new(
        tenant_id: &str,
        client_id: &str,
        client_secret: &SecretString,
        scope: &str,
    ) -> Result<Self> {
        let authority = env("AZURE_AUTHORITY_HOST")
            .unwrap_or_else(|| "https://login.microsoftonline.com".into());
        Self::with_authority(&authority, tenant_id, client_id, client_secret, scope)
    }

    /// As [`new`](Self::new) with the authority host given (`authority`).
    pub fn with_authority(
        authority: &str,
        tenant_id: &str,
        client_id: &str,
        client_secret: &SecretString,
        scope: &str,
    ) -> Result<Self> {
        let url = format!("{}/{tenant_id}/oauth2/v2.0/token", authority.trim_end_matches('/'));
        let grant = ClientCredentials::new(
            "azure_ai",
            &url,
            client_id,
            client_secret,
            false,
            &[("scope", scope)],
        )?;
        Ok(Self { grant })
    }

    /// `EnvironmentCredential`'s service principal: `AZURE_TENANT_ID`,
    /// `AZURE_CLIENT_ID` and `AZURE_CLIENT_SECRET`.
    pub fn from_env(scope: &str) -> Result<Self> {
        let var = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        match (var("AZURE_TENANT_ID"), var("AZURE_CLIENT_ID"), var("AZURE_CLIENT_SECRET")) {
            (Some(tenant), Some(id), Some(secret)) => {
                Self::new(&tenant, &id, &SecretString::new(secret), scope)
            }
            _ => Err(Error::Config(
                "DefaultAzureCredential failed to retrieve a token: set AZURE_TENANT_ID, \
                 AZURE_CLIENT_ID and AZURE_CLIENT_SECRET (other credential types are not \
                 supported)"
                    .into(),
            )),
        }
    }
}

#[async_trait]
impl TokenSource for AzureClientSecretCredential {
    async fn token(&self) -> Result<SecretString> {
        let authorization = self.grant.authorization().await?;
        let token = authorization.expose().split_once(' ').map_or("", |(_, t)| t);
        Ok(SecretString::new(token))
    }
}

/// The arguments of `AzureAIOpenAIApiChatModel(...)`.
#[derive(Debug, Clone, Default)]
pub struct AzureAiOptions {
    /// `model`, the deployment name (else `AZURE_OPENAI_DEPLOYMENT_NAME`).
    pub model: Option<String>,
    /// `endpoint`.
    pub endpoint: Option<String>,
    /// `project_endpoint`.
    pub project_endpoint: Option<String>,
    /// `credential`.
    pub credential: Option<AzureAiCredential>,
    /// `api_version`.
    pub api_version: Option<String>,
    /// `use_responses_api`; `None` leaves the default described above.
    pub use_responses_api: Option<bool>,
    /// The base URL's limits and timeouts; its `base_url` is replaced.
    pub config: Option<HttpConfig>,
    /// `extra_headers` sent with every request, as `bind_tools` passes them.
    pub extra_headers: Vec<(String, String)>,
}

/// `langchain_azure_ai.tools.builtin.BuiltinTool`: a hosted tool's payload
/// and the HTTP headers it needs on every request.
#[derive(Debug, Clone, PartialEq)]
pub struct BuiltinTool {
    /// The tool object sent in `tools`.
    pub payload: serde_json::Map<String, serde_json::Value>,
    /// `request_headers`.
    pub request_headers: Vec<(String, String)>,
}

impl BuiltinTool {
    /// A tool without request headers.
    pub fn new(payload: serde_json::Map<String, serde_json::Value>) -> Self {
        Self { payload, request_headers: Vec::new() }
    }

    /// `ImageGenerationTool(model=..., model_deployment=..., **options)`:
    /// `{"type": "image_generation", "model": ..., options...}` (unset
    /// values left out) with the
    /// `x-ms-oai-image-generation-deployment` header set to
    /// `model_deployment`, else `model`.
    pub fn image_generation(
        model: Option<&str>,
        model_deployment: Option<&str>,
        options: serde_json::Map<String, serde_json::Value>,
    ) -> Self {
        let mut payload = serde_json::Map::new();
        payload.insert("type".into(), "image_generation".into());
        if let Some(model) = model {
            payload.insert("model".into(), model.into());
        }
        for key in [
            "action",
            "background",
            "input_fidelity",
            "input_image_mask",
            "moderation",
            "output_compression",
            "output_format",
            "partial_images",
            "quality",
            "size",
        ] {
            if let Some(value) = options.get(key).filter(|v| !v.is_null()) {
                payload.insert(key.into(), value.clone());
            }
        }
        let mut request_headers = Vec::new();
        if let Some(deployment) = model_deployment.or(model) {
            request_headers
                .push(("x-ms-oai-image-generation-deployment".to_owned(), deployment.to_owned()));
        }
        Self { payload, request_headers }
    }
}

impl AzureAiOptions {
    /// Python's `bind_tools` for built-in tools: their `request_headers`
    /// merged in order, then the existing `extra_headers` over them
    /// (`{**request_headers, **existing}`). Returns the payloads.
    pub fn bind_builtin_tools(&mut self, tools: &[BuiltinTool]) -> Vec<serde_json::Value> {
        let mut merged: Vec<(String, String)> = Vec::new();
        let put =
            |merged: &mut Vec<(String, String)>, (name, value): &(String, String)| match merged
                .iter_mut()
                .find(|(k, _)| k == name)
            {
                Some(slot) => slot.1.clone_from(value),
                None => merged.push((name.clone(), value.clone())),
            };
        for tool in tools {
            for header in &tool.request_headers {
                put(&mut merged, header);
            }
        }
        if !merged.is_empty() {
            for header in &self.extra_headers {
                put(&mut merged, header);
            }
            self.extra_headers = merged;
        }
        tools.iter().map(|t| serde_json::Value::Object(t.payload.clone())).collect()
    }
}

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// `_configure_clients`'s endpoint: `endpoint`, else
/// `AZURE_AI_OPENAI_ENDPOINT`, else `AZURE_OPENAI_ENDPOINT` + `/openai/v1`.
pub fn resolve_endpoint(endpoint: Option<&str>) -> Result<String> {
    if let Some(endpoint) = endpoint.filter(|e| !e.trim().is_empty()) {
        return Ok(endpoint.trim().trim_end_matches('/').to_owned());
    }
    if let Some(endpoint) = env("AZURE_AI_OPENAI_ENDPOINT") {
        return Ok(endpoint.trim().trim_end_matches('/').to_owned());
    }
    if let Some(endpoint) = env("AZURE_OPENAI_ENDPOINT") {
        return Ok(format!("{}/openai/v1", endpoint.trim().trim_end_matches('/')));
    }
    Err(Error::Config(
        "An endpoint is required: pass `endpoint` or set AZURE_AI_OPENAI_ENDPOINT or \
         AZURE_OPENAI_ENDPOINT"
            .into(),
    ))
}

/// The `api-version` query, checked.
fn query(api_version: Option<&str>) -> Result<String> {
    let Some(version) = api_version else { return Ok(String::new()) };
    if !version.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '.' | '_')) {
        return Err(Error::Config("the api-version has invalid characters".into()));
    }
    Ok(format!("?api-version={version}"))
}

impl AzureAiOpenAiApiChatModel {
    /// None: `AzureAIOpenAIApiChatModel` serializes its `credential`, the
    /// key itself or an object without a stable form.
    fn python_string(
        &self,
        _call: &langchain_core::ChatRequest,
        _settings: &langchain_core::ChatRequest,
    ) -> Option<String> {
        None
    }

    /// The deployment `model` (else `AZURE_OPENAI_DEPLOYMENT_NAME`) at
    /// `endpoint` (see [`resolve_endpoint`]) with an API key.
    pub fn new(
        model: Option<&str>,
        endpoint: Option<&str>,
        credential: &SecretString,
    ) -> Result<Self> {
        Self::from_options(AzureAiOptions {
            model: model.map(str::to_owned),
            endpoint: endpoint.map(str::to_owned),
            credential: Some(AzureAiCredential::ApiKey(credential.clone())),
            ..AzureAiOptions::default()
        })
    }

    /// The deployment `model` with `config.base_url` as the OpenAI base URL.
    pub fn with_config(
        model: impl Into<String>,
        credential: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        ChatOpenAi::compatible(model, credential, config, COMPAT).map(Self)
    }

    /// `AzureAIOpenAIApiChatModel(**options)`, configured as
    /// `_configure_openai_credential_values` does (see the module docs).
    pub fn from_options(options: AzureAiOptions) -> Result<Self> {
        let given_endpoint = options.endpoint.clone().filter(|e| !e.trim().is_empty());
        let given_project = options.project_endpoint.clone().filter(|e| !e.trim().is_empty());
        if given_endpoint.is_some() && given_project.is_some() {
            return Err(Error::Config(
                "Both `project_endpoint` and `endpoint` were provided. Use only one: \
                 `project_endpoint` for Azure AI Foundry projects, or `endpoint` for direct \
                 OpenAI-compatible endpoints."
                    .into(),
            ));
        }
        let project = if given_endpoint.is_none() {
            given_project
                .or_else(|| env("AZURE_AI_PROJECT_ENDPOINT"))
                .or_else(|| env("FOUNDRY_PROJECT_ENDPOINT"))
        } else {
            None
        };
        let model = match options.model.filter(|m| !m.is_empty()) {
            Some(model) => model,
            None => env("AZURE_OPENAI_DEPLOYMENT_NAME")
                .ok_or_else(|| Error::Config("a model (deployment name) is required".into()))?,
        };
        let api_version = options.api_version.or_else(|| env("AZURE_OPENAI_API_VERSION"));
        // With a key, `ChatOpenAI` builds the client with `timeout=None`
        // (none); the clients built for a token credential get no timeout
        // argument, so the OpenAI SDK's 600 s (5 s to connect) applies.
        let config_for = |base: String, token: bool| match options.config.clone() {
            Some(mut config) => {
                config.base_url = base;
                config
            }
            None if token => super::openai_sdk_default_timeouts(base),
            None => langchain_openai::sdk_http_config(base),
        };
        let extra = options.extra_headers.clone();
        let with_extra = move |http: HttpClient| -> HttpClient {
            if extra.is_empty() {
                http
            } else {
                http.with_signer(Arc::new(StaticHeaders(
                    extra.iter().map(|(k, v)| (k.to_ascii_lowercase(), v.clone())).collect(),
                )))
            }
        };
        let token_client = |base: String, source: Arc<dyn TokenSource>| -> Result<HttpClient> {
            Ok(with_extra(
                HttpClient::new(COMPAT.provider, config_for(base, true))?
                    .with_header("x-ms-useragent", "langchain-azure-ai")?
                    .with_token_source("authorization", "Bearer ", source),
            ))
        };
        let (model, default_responses) = if let Some(project) = project {
            let source = match options.credential {
                None => {
                    tracing::info!("No credential provided, using DefaultAzureCredential().");
                    Arc::new(DefaultAzureCredential::new(FOUNDRY_SCOPE)?) as Arc<dyn TokenSource>
                }
                Some(AzureAiCredential::Token(source)) => source,
                Some(AzureAiCredential::ApiKey(_)) => {
                    return Err(Error::Config(
                        "When using `project_endpoint` the `credential` must be a \
                         `TokenCredential` or `AsyncTokenCredential` (e.g. \
                         `DefaultAzureCredential()`)."
                            .into(),
                    ));
                }
            };
            let base = format!("{}/openai/v1", project.trim_end_matches('/'));
            let http = token_client(base, source)?;
            (ChatOpenAi::from_client(http, model, COMPAT), true)
        } else {
            let endpoint = resolve_endpoint(given_endpoint.as_deref())?;
            let query = query(api_version.as_deref())?;
            match options.credential {
                Some(AzureAiCredential::ApiKey(key)) => {
                    let http = with_extra(
                        HttpClient::new(COMPAT.provider, config_for(endpoint, false))?
                            .with_secret("authorization", "Bearer ", &key)?,
                    );
                    if query.is_empty() {
                        (ChatOpenAi::from_client(http, model, COMPAT), false)
                    } else {
                        let http = http.with_header("x-ms-useragent", "langchain-azure-ai")?;
                        let model = ChatOpenAi::from_client(http, model, COMPAT)
                            .with_path(format!("/chat/completions{query}"))?
                            .with_responses_path(format!("/responses{query}"))?;
                        (model, true)
                    }
                }
                Some(AzureAiCredential::Token(source)) => {
                    let http = token_client(endpoint, source)?;
                    let model = ChatOpenAi::from_client(http, model, COMPAT)
                        .with_path(format!("/chat/completions{query}"))?
                        .with_responses_path(format!("/responses{query}"))?;
                    (model, true)
                }
                None => {
                    return Err(Error::Config(
                        "a credential is required with `endpoint`: an API key or a token \
                         credential"
                            .into(),
                    ));
                }
            }
        };
        let model = match options.use_responses_api {
            Some(flag) => model.with_responses_api(flag),
            None if default_responses => model.with_responses_api(true),
            None => model,
        };
        Ok(Self(model))
    }
}

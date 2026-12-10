//! IBM watsonx.ai chat models.
//!
//! Requests go to `{service_url}/ml/v1/text/chat?version=…` and
//! `/ml/v1/text/chat_stream?version=…`, where the service URL is the
//! region's, such as `https://us-south.ml.cloud.ibm.com`. The body is a Chat
//! Completions dialect with the project or deployment space it runs in.
//! Differences from OpenAI:
//!
//! - Authentication: an IBM Cloud API key is exchanged for an IAM access
//!   token at `https://iam.cloud.ibm.com/identity/token`; the token is cached
//!   and renewed five minutes before it expires (see [`WatsonxAuth`]). A
//!   bearer token you already have works too.
//! - Every request carries `project_id` or `space_id` ([`WatsonxScope`]) and
//!   the API `version` date ([`DEFAULT_VERSION`] unless
//!   [`ChatWatsonx::with_version`] says otherwise).
//! - Model names are watsonx.ai model ids, such as
//!   `ibm/granite-3-8b-instruct` or `meta-llama/llama-3-3-70b-instruct`.
//! - The `auto`, `none` and required tool choices go in
//!   `tool_choice_option`; a named tool goes in `tool_choice`.
//! - The output cap is `max_completion_tokens`. Streams always report usage.
//! - `json_schema` response formats are accepted, but enforcement depends on
//!   the model, so [`ChatModel::supports_native_structured_output`] is `false`.
//!
//! Watsonx.ai software (Cloud Pak for Data) authentication is not
//! supported; use [`WatsonxAuth::bearer_token`] with a token you fetched.
//!
//! [`ChatModel::supports_native_structured_output`]: langchain_core::ChatModel::supports_native_structured_output

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, StaticToken, TokenCache, TokenSource};
use langchain_openai::{ChatOpenAi, Compatibility, HttpConfig};
use serde::Deserialize;

use crate::compat::{delegate_chat_model, no_profile, openai_chat_model};

/// Name of the provider, in errors and in the blocks of its replies.
pub const PROVIDER: &str = "ibm";
/// The API version date sent when none is chosen.
pub const DEFAULT_VERSION: &str = "2024-05-31";
/// IBM Cloud's IAM endpoint.
pub const IAM_URL: &str = "https://iam.cloud.ibm.com";

const AUTH_TYPE_VARIABLE: &str = "WATSONX_AI_AUTH_TYPE";
const API_KEY_VARIABLE: &str = "WATSONX_AI_APIKEY";
const BEARER_TOKEN_VARIABLE: &str = "WATSONX_AI_BEARER_TOKEN";
const SERVICE_URL_VARIABLES: [&str; 2] = ["WATSONX_AI_SERVICE_URL", "WATSONX_AI_URL"];
const PROJECT_VARIABLE: &str = "WATSONX_AI_PROJECT_ID";
const SPACE_VARIABLE: &str = "WATSONX_AI_SPACE_ID";
const IAM_PATH: &str = "/identity/token";
const IAM_GRANT: &str = "urn:ibm:params:oauth:grant-type:apikey";
const REFRESH_MARGIN: Duration = Duration::from_secs(300);
const TOKEN_TIMEOUT: Duration = Duration::from_secs(30);

const COMPAT: Compatibility = Compatibility {
    provider: PROVIDER,
    stream_usage_option: false,
    native_structured_output: false,
    tool_choice_option: true,
    message_names: false,
    // Its LangChain integration sends no tool extras.
    tool_extras: &[],
    // Images only, as before; its LangChain integration sends them as
    // `image_url` parts.
    media_types: langchain_openai::IMAGE_MEDIA_TYPES,
    // `ChatWatsonx` is a `BaseChatModel` with its own
    // `with_structured_output`: as `BaseChatOpenAI`'s, but without
    // `parallel_tool_calls` and without its refusal checks.
    structured_output: langchain_core::language_models::StructuredOutputStyle {
        parallel_tool_calls: None,
        openai_refusals: false,
        // A Pydantic class goes as its `model_json_schema()`, not strict.
        typed_plain_schema: true,
        ..langchain_core::language_models::StructuredOutputStyle::BASE_OPENAI
    },
    // A Pydantic schema's `response_format` has no `strict`, and its
    // `description` is `schema.__doc__`, `null` without a docstring.
    schema_strict: None,
    null_schema_description: true,
    // Its LangChain integration sends no refusal content parts.
    refusal_parts: false,
    ..Compatibility::openai()
};

/// How watsonx.ai requests authenticate. Clones share the cached token, so
/// one `WatsonxAuth` can serve a chat model and embeddings.
#[derive(Clone)]
pub struct WatsonxAuth {
    source: Arc<dyn TokenSource>,
}

impl std::fmt::Debug for WatsonxAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WatsonxAuth([REDACTED])")
    }
}

/// Exchanges an API key for IAM tokens and caches them.
struct IamToken {
    http: HttpClient,
    api_key: SecretString,
    cache: TokenCache,
}

#[derive(Deserialize)]
struct IamReply {
    access_token: String,
    expires_in: Option<u64>,
}

#[async_trait]
impl TokenSource for IamToken {
    async fn token(&self) -> Result<SecretString> {
        self.cache
            .get_or_fetch(|| async {
                let fields = [("grant_type", IAM_GRANT), ("apikey", self.api_key.expose().trim())];
                let reply: IamReply = self.http.post_form(IAM_PATH, &fields).await?;
                if reply.access_token.trim().is_empty() {
                    return Err(Error::Parse("IAM returned no access token".into()));
                }
                let lifetime = Duration::from_secs(reply.expires_in.unwrap_or(3600));
                Ok((SecretString::new(reply.access_token), lifetime))
            })
            .await
    }
}

impl WatsonxAuth {
    /// Exchanges an IBM Cloud API key for IAM tokens at [`IAM_URL`].
    pub fn iam(api_key: &SecretString) -> Result<Self> {
        Self::iam_with_config(api_key, HttpConfig::new(IAM_URL))
    }

    /// Exchanges an API key at another IAM endpoint; `config.base_url` is
    /// the root before `/identity/token`.
    pub fn iam_with_config(api_key: &SecretString, mut config: HttpConfig) -> Result<Self> {
        config.timeout = config.timeout.min(TOKEN_TIMEOUT);
        let http = HttpClient::new("ibm_iam", config)?
            .with_header("accept", "application/json")?
            .with_redacted(api_key);
        let source =
            IamToken { http, api_key: api_key.clone(), cache: TokenCache::new(REFRESH_MARGIN) };
        Ok(Self { source: Arc::new(source) })
    }

    /// Uses a bearer token you already have. It is never refreshed.
    pub fn bearer_token(token: SecretString) -> Self {
        Self { source: Arc::new(StaticToken::new(token)) }
    }

    /// Reads `WATSONX_AI_AUTH_TYPE` (`iam`, the default, or `bearertoken`)
    /// and then `WATSONX_AI_APIKEY` or `WATSONX_AI_BEARER_TOKEN`.
    pub fn from_env() -> Result<Self> {
        let auth_type = std::env::var(AUTH_TYPE_VARIABLE).unwrap_or_default();
        match auth_type.trim().to_ascii_lowercase().as_str() {
            "" | "iam" => Self::iam(&SecretString::from_env(API_KEY_VARIABLE)?),
            "bearertoken" => Ok(Self::bearer_token(SecretString::from_env(BEARER_TOKEN_VARIABLE)?)),
            other => Err(Error::Config(format!(
                "{AUTH_TYPE_VARIABLE} `{other}` is not supported; use `iam` or `bearertoken`"
            ))),
        }
    }

    pub(crate) fn client(&self, config: HttpConfig) -> Result<HttpClient> {
        Ok(HttpClient::new(PROVIDER, config)?.with_token_source(
            "authorization",
            "Bearer ",
            self.source.clone(),
        ))
    }
}

/// Where requests run: a project or a deployment space.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WatsonxScope {
    /// A project id, sent as `project_id`.
    Project(String),
    /// A deployment space id, sent as `space_id`.
    Space(String),
}

impl WatsonxScope {
    /// `WATSONX_AI_PROJECT_ID`, or else `WATSONX_AI_SPACE_ID`.
    pub fn from_env() -> Result<Self> {
        let read = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        read(PROJECT_VARIABLE)
            .map(|id| Self::Project(id.trim().to_owned()))
            .or_else(|| read(SPACE_VARIABLE).map(|id| Self::Space(id.trim().to_owned())))
            .ok_or_else(|| {
                Error::Config(format!(
                    "environment variable {PROJECT_VARIABLE} or {SPACE_VARIABLE} is not set"
                ))
            })
    }

    /// The body field and its value.
    pub(crate) fn field(&self) -> Result<(&'static str, &str)> {
        let (name, id) = match self {
            Self::Project(id) => ("project_id", id.as_str()),
            Self::Space(id) => ("space_id", id.as_str()),
        };
        if id.trim().is_empty() {
            return Err(Error::Config(format!("the watsonx.ai {name} is empty")));
        }
        Ok((name, id))
    }
}

/// The service URL from `WATSONX_AI_SERVICE_URL` or `WATSONX_AI_URL`.
/// The service URL from `WATSONX_AI_SERVICE_URL` (or `WATSONX_AI_URL`),
/// LangChain's default `url`.
pub fn service_url_from_env() -> Result<String> {
    SERVICE_URL_VARIABLES
        .iter()
        .find_map(|name| std::env::var(name).ok().filter(|v| !v.trim().is_empty()))
        .map(|url| url.trim().to_owned())
        .ok_or_else(|| {
            Error::Config(format!(
                "environment variable {} is not set",
                SERVICE_URL_VARIABLES.join(" or ")
            ))
        })
}

/// A version date in `YYYY-MM-DD` form, which goes into the query string.
pub(crate) fn checked_version(version: &str) -> Result<&str> {
    let version = version.trim();
    let valid = version.len() == 10
        && version.char_indices().all(|(i, c)| match i {
            4 | 7 => c == '-',
            _ => c.is_ascii_digit(),
        });
    if valid {
        Ok(version)
    } else {
        Err(Error::Config("the watsonx.ai version must be a date such as 2024-05-31".into()))
    }
}

openai_chat_model! {
    /// A watsonx.ai chat model, for example `ibm/granite-3-8b-instruct`.
    ChatWatsonx
}

delegate_chat_model!(ChatWatsonx);

impl ChatWatsonx {
    /// Creates a model at the region's `service_url`, such as
    /// `https://us-south.ml.cloud.ibm.com`.
    pub fn new(
        model: impl Into<String>,
        service_url: &str,
        scope: WatsonxScope,
        auth: &WatsonxAuth,
    ) -> Result<Self> {
        Self::with_config(model, scope, auth, HttpConfig::new(service_url))
    }

    /// Creates a model from `WATSONX_AI_SERVICE_URL` (or `WATSONX_AI_URL`),
    /// `WATSONX_AI_PROJECT_ID` (or `WATSONX_AI_SPACE_ID`) and the credentials
    /// of [`WatsonxAuth::from_env`].
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        let url = service_url_from_env()?;
        Self::new(model, &url, WatsonxScope::from_env()?, &WatsonxAuth::from_env()?)
    }

    /// Creates a model with custom limits; `config.base_url` is the service URL.
    pub fn with_config(
        model: impl Into<String>,
        scope: WatsonxScope,
        auth: &WatsonxAuth,
        config: HttpConfig,
    ) -> Result<Self> {
        let (field, id) = scope.field()?;
        let id = id.to_owned();
        let model = ChatOpenAi::from_client(auth.client(config)?, model, COMPAT)
            .with_profile_lookup(no_profile);
        Self(model).with_version(DEFAULT_VERSION)?.with_body_field(field, id.into())
    }

    /// Uses another API version date, in `YYYY-MM-DD` form.
    pub fn with_version(self, version: &str) -> Result<Self> {
        let version = checked_version(version)?;
        let model = self
            .0
            .with_path(format!("/ml/v1/text/chat?version={version}"))?
            .with_stream_path(format!("/ml/v1/text/chat_stream?version={version}"))?;
        Ok(Self(model))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_are_dates() {
        assert!(checked_version("2024-05-31").is_ok());
        for bad in ["", "2024-5-31", "2024-05-31&x=1", "abcd-ef-gh", "2024/05/31"] {
            assert!(checked_version(bad).is_err(), "{bad}");
        }
    }
}

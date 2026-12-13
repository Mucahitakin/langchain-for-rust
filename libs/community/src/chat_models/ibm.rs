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

const API_KEY_VARIABLES: [&str; 2] = ["WATSONX_API_KEY", "WATSONX_APIKEY"];
const DEPRECATED_API_KEY_VARIABLE: &str = "WATSONX_APIKEY";
const TOKEN_VARIABLE: &str = "WATSONX_TOKEN";
const PASSWORD_VARIABLE: &str = "WATSONX_PASSWORD";
const USERNAME_VARIABLE: &str = "WATSONX_USERNAME";
const URL_VARIABLE: &str = "WATSONX_URL";
const PROJECT_VARIABLE: &str = "WATSONX_PROJECT_ID";
const SPACE_VARIABLE: &str = "WATSONX_SPACE_ID";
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

    /// `AWSTokenAuth`: exchanges an API key for tokens at
    /// [`aws_token_url`] of the service URL `url`, for watsonx.ai on AWS and
    /// on AWS GovCloud. `config` gives the limits and TLS settings.
    pub fn aws_iam(url: &str, api_key: &SecretString, mut config: HttpConfig) -> Result<Self> {
        config.base_url = aws_token_url(url);
        config.timeout = config.timeout.min(TOKEN_TIMEOUT);
        let http = HttpClient::new("ibm_aws_iam", config)?
            .with_header("accept", "application/json")?
            .with_redacted(api_key);
        let source = AwsToken {
            http,
            api_key: api_key.clone(),
            refreshing: std::sync::Mutex::new(None),
            cache: TokenCache::new(Duration::ZERO),
        };
        Ok(Self { source: Arc::new(source) })
    }

    /// The credentials LangChain's `ChatWatsonx` reads by default: the
    /// service URL from `WATSONX_URL` and [`WatsonxCredentials::from_env`],
    /// resolved by [`resolve`](Self::resolve).
    pub fn from_env() -> Result<Self> {
        let url = service_url_from_env()?;
        Self::resolve(&url, WatsonxCredentials::from_env(), HttpConfig::new(url.clone()))
    }

    /// `resolve_watsonx_credentials` and the `ibm-watsonx-ai` client's
    /// `get_auth_method` for the service URL `url`: a token is used as it
    /// is (unless it came from `WATSONX_TOKEN` and a password or API key
    /// was given too); on IBM Cloud an API key goes to IAM; elsewhere,
    /// Cloud Pak for Data, `username` with a password or an API key signs
    /// in ([`cpd`](Self::cpd)). `config` (its TLS settings and limits) is
    /// used for the sign-in requests.
    pub fn resolve(
        url: &str,
        credentials: WatsonxCredentials,
        mut config: HttpConfig,
    ) -> Result<Self> {
        let WatsonxCredentials { api_key, token, token_from_env, password, username, version } =
            credentials;
        let missing = |key: &str, env_key: &str| {
            Error::Value(format!(
                "Did not find {key}, please add an environment variable `{env_key}` which \
                 contains it, or pass `{key}` as a named parameter."
            ))
        };
        if url.is_empty() {
            return Err(missing("url", URL_VARIABLE));
        }
        let cloud = is_cloud_url(url);
        if cloud {
            if token.is_none() && api_key.is_none() {
                return Err(Error::Value(
                    "Did not find 'api_key' or 'token', please add an environment variable \
                     `WATSONX_API_KEY` or 'WATSONX_TOKEN' which contains it, or pass 'api_key' \
                     or 'token' as a named parameter."
                        .into(),
                ));
            }
        } else if token.is_none() && password.is_none() && api_key.is_none() {
            return Err(Error::Value(
                "Did not find 'token', 'password' or 'api_key', please add an environment \
                 variable `WATSONX_TOKEN`, 'WATSONX_PASSWORD' or 'WATSONX_API_KEY' which \
                 contains it, or pass 'token', 'password' or 'api_key' as a named parameter."
                    .into(),
            ));
        } else if token.is_none() && username.as_deref().is_none_or(str::is_empty) {
            return Err(missing("username", USERNAME_VARIABLE));
        }
        if !url.starts_with("https://") {
            return Err(Error::Config("`url` must start with `https://`.".into()));
        }
        if let Some(token) = token
            && !(token_from_env && (api_key.is_some() || password.is_some()))
        {
            return Ok(Self::bearer_token(token));
        }
        if cloud {
            let key = api_key.ok_or_else(|| missing("api_key", API_KEY_VARIABLES[0]))?;
            // `get_auth_method`: AWS and GovCloud have their own IAM.
            if url.contains("aws") || url.contains("ibmforusgov") {
                return Self::aws_iam(url, &key, config);
            }
            return Self::iam_with_config(&key, HttpConfig { base_url: IAM_URL.into(), ..config });
        }
        config.base_url = url.to_owned();
        let credentials = CpdCredentials {
            username: username.unwrap_or_default(),
            password,
            api_key,
            version,
            bedrock_url: None,
        };
        Self::cpd(credentials, config)
    }

    /// `ICPAuth`: Cloud Pak for Data tokens for the service URL in
    /// `config.base_url`. On first use the server's version is read from
    /// `/ml/wml_services/v2/version` and checked, as `APIClient` does when
    /// it is built; tokens come from the IAM identity provider (with a
    /// password) or `/icp4d-api/v1/authorize`, and are renewed before they
    /// expire as the SDK renews them.
    pub fn cpd(credentials: CpdCredentials, config: HttpConfig) -> Result<Self> {
        if credentials.username.is_empty() {
            return Err(Error::Config("`username` missing in credentials.".into()));
        }
        if credentials.api_key.is_none() && credentials.password.is_none() {
            return Err(Error::Config(
                "Api key or password needs to be provided in the credentials.".into(),
            ));
        }
        let url = config.base_url.trim_end_matches('/').to_owned();
        let source = CpdToken {
            config,
            url,
            credentials,
            state: std::sync::Mutex::new(CpdState::default()),
            cache: TokenCache::new(Duration::ZERO),
        };
        Ok(Self { source: Arc::new(source) })
    }

    pub(crate) fn client(&self, config: HttpConfig) -> Result<HttpClient> {
        Ok(HttpClient::new(PROVIDER, config)?.with_token_source(
            "authorization",
            "Bearer ",
            self.source.clone(),
        ))
    }
}

/// The Cloud Pak for Data versions the ported `ibm-watsonx-ai` release
/// (1.6.0) supports, its `CPDVersion.supported_version_list`.
pub const CPD_SUPPORTED_VERSIONS: [&str; 5] = ["5.0", "5.1", "5.2", "5.3", "5.4"];
const SDK_RELEASE: &str = "1.6.0";

/// IBM Cloud's watsonx.ai service URLs and their platform URLs:
/// `APIClient.PLATFORM_URLS_MAP`. A URL whose `scheme://host` is one of
/// them is IBM Cloud; any other is Cloud Pak for Data.
const CLOUD_URLS: [(&str, &str); 36] = [
    ("https://us-south.ml.cloud.ibm.com", "https://api.dataplatform.cloud.ibm.com"),
    ("https://private.us-south.ml.cloud.ibm.com", "https://private.api.dataplatform.cloud.ibm.com"),
    ("https://eu-de.ml.cloud.ibm.com", "https://api.eu-de.dataplatform.cloud.ibm.com"),
    (
        "https://private.eu-de.ml.cloud.ibm.com",
        "https://private.api.eu-de.dataplatform.cloud.ibm.com",
    ),
    ("https://eu-gb.ml.cloud.ibm.com", "https://api.eu-gb.dataplatform.cloud.ibm.com"),
    (
        "https://private.eu-gb.ml.cloud.ibm.com",
        "https://private.api.eu-gb.dataplatform.cloud.ibm.com",
    ),
    ("https://jp-tok.ml.cloud.ibm.com", "https://api.jp-tok.dataplatform.cloud.ibm.com"),
    (
        "https://private.jp-tok.ml.cloud.ibm.com",
        "https://private.api.jp-tok.dataplatform.cloud.ibm.com",
    ),
    ("https://au-syd.ml.cloud.ibm.com", "https://api.au-syd.dai.cloud.ibm.com"),
    ("https://private.au-syd.ml.cloud.ibm.com", "https://private.api.au-syd.dai.cloud.ibm.com"),
    ("https://ca-tor.ml.cloud.ibm.com", "https://api.ca-tor.dai.cloud.ibm.com"),
    ("https://private.ca-tor.ml.cloud.ibm.com", "https://private.api.ca-tor.dai.cloud.ibm.com"),
    ("https://ap-south-1.aws.wxai.ibm.com", "https://api.ap-south-1.aws.data.ibm.com"),
    ("https://private.ap-south-1.aws.wxai.ibm.com", "https://api.ap-south-1.aws.data.ibm.com"),
    ("https://us-east-1.aws.wxai.ibm.com", "https://api.us-east-1.aws.data.ibm.com"),
    ("https://private.us-east-1.aws.wxai.ibm.com", "https://api.us-east-1.aws.data.ibm.com"),
    ("https://wxai.ibmforusgov.com", "https://api.dai.ibmforusgov.com"),
    ("https://private.internal.wxai.ibmforusgov.com", "https://internal.api.dai.ibmforusgov.com"),
    ("https://wxai.prep.ibmforusgov.com", "https://api.dai.prep.ibmforusgov.com"),
    (
        "https://private.internal.wxai.prep.ibmforusgov.com",
        "https://internal.api.dai.prep.ibmforusgov.com",
    ),
    ("https://yp-cr.ml.cloud.ibm.com", "https://api.dataplatform.test.cloud.ibm.com"),
    (
        "https://private.yp-cr.ml.cloud.ibm.com",
        "https://private.api.dataplatform.test.cloud.ibm.com",
    ),
    ("https://wxai-qa.ml.cloud.ibm.com", "https://api.dai.test.cloud.ibm.com"),
    ("https://private.wxai-qa.ml.cloud.ibm.com", "https://private.api.dai.test.cloud.ibm.com"),
    ("https://yp-qa.ml.cloud.ibm.com", "https://api.dataplatform.test.cloud.ibm.com"),
    (
        "https://private.yp-qa.ml.cloud.ibm.com",
        "https://private.api.dataplatform.test.cloud.ibm.com",
    ),
    ("https://wml-mcsp-dev.ml.test.cloud.ibm.com", "https://api.dai.dev.cloud.ibm.com"),
    (
        "https://private.wml-mcsp-dev.ml.test.cloud.ibm.com",
        "https://private.api.dai.dev.cloud.ibm.com",
    ),
    ("https://wml-fvt.ml.test.cloud.ibm.com", "https://api.dataplatform.dev.cloud.ibm.com"),
    (
        "https://private.wml-fvt.ml.test.cloud.ibm.com",
        "https://private.api.dataplatform.dev.cloud.ibm.com",
    ),
    ("https://us-south.ml.test.cloud.ibm.com", "https://api.dataplatform.dev.cloud.ibm.com"),
    (
        "https://private.us-south.ml.test.cloud.ibm.com",
        "https://private.api.dataplatform.dev.cloud.ibm.com",
    ),
    ("https://dev.aws.wxai.ibm.com", "https://api.dev.aws.data.ibm.com"),
    ("https://private.dev.aws.wxai.ibm.com", "https://api.dev.aws.data.ibm.com"),
    ("https://test.aws.wxai.ibm.com", "https://api.test.aws.data.ibm.com"),
    ("https://private.test.aws.wxai.ibm.com", "https://api.test.aws.data.ibm.com"),
];

/// Whether `url` is an IBM Cloud service URL, as `APIClient` decides it:
/// its `scheme://host` is a key or a value of the platform URL map.
pub fn is_cloud_url(url: &str) -> bool {
    let (scheme, rest) = url.split_once("://").unwrap_or(("", url));
    let host = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let host = host.rsplit_once('@').map_or(host, |(_, host)| host);
    let host = match host.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or_default(),
        None => host.split(':').next().unwrap_or_default(),
    };
    let base = format!("{scheme}://{}", host.to_ascii_lowercase());
    CLOUD_URLS.iter().any(|(service, platform)| *service == base || *platform == base)
}

/// A Cloud Pak for Data sign-in: the `username`, `password`, `api_key`,
/// `version` and `bedrock_url` of `ibm_watsonx_ai.Credentials`.
#[derive(Clone, Default)]
pub struct CpdCredentials {
    /// The user name.
    pub username: String,
    /// The password; with it, the IAM identity provider is tried first.
    pub password: Option<SecretString>,
    /// An API key; when given, `/icp4d-api/v1/authorize` gets it instead
    /// of the password.
    pub api_key: Option<SecretString>,
    /// The CPD version, such as `5.2`. The server's own version, read from
    /// `/ml/wml_services/v2/version`, replaces it.
    pub version: Option<String>,
    /// The IAM identity provider's URL. Without it, one is derived from the
    /// service URL, and when it does not answer, `/icp4d-api` is used.
    pub bedrock_url: Option<String>,
}

impl std::fmt::Debug for CpdCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpdCredentials")
            .field("username", &self.username)
            .field("version", &self.version)
            .field("bedrock_url", &self.bedrock_url)
            .finish_non_exhaustive()
    }
}

/// What `APIClient.__init__` works out on first use.
#[derive(Default)]
struct CpdState {
    /// Version checked and the bedrock URL chosen.
    ready: bool,
    bedrock_url: Option<String>,
    autogenerated: bool,
    /// The SDK's `refreshing_timedelta`, set from the first token.
    refreshing: Option<Duration>,
}

/// How long to hand out a token that expires at `expiry`: until
/// `refreshing` before then, the SDK's `_is_refresh_needed`. `refreshing`
/// is set from the first token, `_set_refreshing_timedelta_if_needed`.
fn refresh_lifetime(refreshing: &mut Option<Duration>, expiry: std::time::SystemTime) -> Duration {
    let left = expiry.duration_since(std::time::SystemTime::now()).unwrap_or(Duration::ZERO);
    let refreshing = *refreshing.get_or_insert(if left > Duration::from_secs(30 * 60) {
        Duration::from_secs(15 * 60)
    } else if left > Duration::from_secs(3 * 60) {
        left / 3
    } else {
        Duration::from_secs(60)
    });
    left.saturating_sub(refreshing)
}

/// The SDK's `HrefDefinitions.AWS_PROD_URLS`.
const AWS_PROD_URLS: [&str; 4] = [
    "https://us-east-1.aws.wxai.ibm.com",
    "https://private.us-east-1.aws.wxai.ibm.com",
    "https://ap-south-1.aws.wxai.ibm.com",
    "https://private.ap-south-1.aws.wxai.ibm.com",
];
/// `AWS_GOV_CLOUD_PRE_PROD_URLS`.
const AWS_GOV_PRE_PROD_URLS: [&str; 2] =
    ["https://wxai.prep.ibmforusgov.com", "https://private.internal.wxai.prep.ibmforusgov.com"];
/// `AWS_GOV_CLOUD_PROD_URLS`.
const AWS_GOV_PROD_URLS: [&str; 2] =
    ["https://wxai.ibmforusgov.com", "https://private.internal.wxai.ibmforusgov.com"];

/// Where an AWS or GovCloud API key becomes a token, the SDK's
/// `get_aws_token_url` (`WATSONX_USE_PRIVATE_TOKEN_URL=true` keeps
/// GovCloud on its internal IAM endpoint).
pub fn aws_token_url(url: &str) -> String {
    let url = url.trim_end_matches('/');
    let private = std::env::var("WATSONX_USE_PRIVATE_TOKEN_URL")
        .is_ok_and(|value| value.trim().eq_ignore_ascii_case("true"));
    let gov = AWS_GOV_PROD_URLS.contains(&url) || AWS_GOV_PRE_PROD_URLS.contains(&url);
    if gov && !private {
        let platform = CLOUD_URLS
            .iter()
            .find(|(service, _)| *service == url)
            .map_or(url, |(_, platform)| platform);
        let platform = platform.replace("internal.", "").replace("https://api.", "https://");
        return format!("{platform}/api/rest/mcsp/apikeys/token");
    }
    let iam = if AWS_PROD_URLS.contains(&url) {
        "https://account-iam.platform.saas.ibm.com"
    } else if AWS_GOV_PRE_PROD_URLS.contains(&url) {
        "https://account-iam.awsg.usge1.private.platform.prep.ibmforusgov.com"
    } else if AWS_GOV_PROD_URLS.contains(&url) {
        "https://account-iam.awsg.usge1.private.platform.ibmforusgov.com"
    } else {
        "https://account-iam.platform.test.saas.ibm.com"
    };
    format!("{iam}/api/2.0/apikeys/token")
}

/// `AWSTokenAuth`: an API key exchanged for a JWT at the AWS IAM endpoint.
struct AwsToken {
    http: HttpClient,
    api_key: SecretString,
    refreshing: std::sync::Mutex<Option<Duration>>,
    cache: TokenCache,
}

#[async_trait]
impl TokenSource for AwsToken {
    async fn token(&self) -> Result<SecretString> {
        self.cache
            .get_or_fetch(|| async {
                let body = serde_json::json!({"apikey": self.api_key.expose()});
                let reply: CpdAuthorize = self.http.post_json("", &body).await?;
                let token =
                    reply.token.ok_or_else(|| Error::Parse("AWS IAM returned no token".into()))?;
                let expiry = jwt_expiry(&token)?;
                let mut refreshing =
                    self.refreshing.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                Ok((SecretString::new(token), refresh_lifetime(&mut refreshing, expiry)))
            })
            .await
    }
}

/// `ICPAuth`: Cloud Pak for Data tokens, renewed as the SDK renews them.
struct CpdToken {
    config: HttpConfig,
    url: String,
    credentials: CpdCredentials,
    state: std::sync::Mutex<CpdState>,
    cache: TokenCache,
}

#[derive(Deserialize)]
struct WmlVersion {
    #[serde(default)]
    version: Option<String>,
}

#[derive(Deserialize)]
struct CpdAuthorize {
    token: Option<String>,
}

#[derive(Deserialize)]
struct BedrockToken {
    access_token: String,
    expires_in: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ValidatedToken {
    access_token: String,
}

/// `{0}` of a Python list of strings, as `str(list)` writes it.
fn python_list(items: &[&str]) -> String {
    let items: Vec<String> = items.iter().map(|item| format!("'{item}'")).collect();
    format!("[{}]", items.join(", "))
}

/// When a JWT expires, from its `exp` claim.
fn jwt_expiry(token: &str) -> Result<std::time::SystemTime> {
    use base64::Engine as _;
    let payload = token
        .split('.')
        .nth(1)
        .ok_or_else(|| Error::Parse("the Cloud Pak for Data token is not a JWT".into()))?;
    let payload = payload.trim_end_matches('=');
    let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(payload)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(payload))
        .map_err(|_| Error::Parse("the Cloud Pak for Data token is not a JWT".into()))?;
    let claims: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|_| Error::Parse("the Cloud Pak for Data token is not a JWT".into()))?;
    let exp = claims
        .get("exp")
        .and_then(serde_json::Value::as_f64)
        .ok_or_else(|| Error::Parse("the Cloud Pak for Data token has no `exp`".into()))?;
    Ok(std::time::UNIX_EPOCH + Duration::from_secs_f64(exp.max(0.0)))
}

impl CpdToken {
    fn lock(&self) -> std::sync::MutexGuard<'_, CpdState> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn http(&self, base_url: &str) -> Result<HttpClient> {
        let mut config = self.config.clone();
        config.base_url = base_url.to_owned();
        config.timeout = config.timeout.min(TOKEN_TIMEOUT);
        let mut http = HttpClient::new("ibm_cpd", config)?;
        for secret in [&self.credentials.password, &self.credentials.api_key].into_iter().flatten()
        {
            http = http.with_redacted(secret);
        }
        Ok(http)
    }

    /// `APIClient.__init__`'s CPD branch: the server's version, checked,
    /// and the bedrock URL derived from the service URL.
    async fn prepare(&self) -> Result<()> {
        if self.lock().ready {
            return Ok(());
        }
        let mut version = self.credentials.version.clone();
        let probe =
            self.http(&self.url)?.get_json::<WmlVersion>("/ml/wml_services/v2/version").await;
        match probe {
            Ok(reply) => {
                if let Some(full) = reply.version.filter(|v| !v.is_empty()) {
                    let wml_version = full.split('.').take(2).collect::<Vec<_>>().join(".");
                    match &version {
                        None => version = Some(wml_version),
                        Some(given) if *given != wml_version => tracing::warn!(
                            "The provided version: {given} is different from the current CP4D \
                             version: {wml_version}. Correct the credentials with proper CP4D \
                             version number."
                        ),
                        Some(_) => {}
                    }
                    if let Some(version) = &version
                        && !CPD_SUPPORTED_VERSIONS.contains(&version.as_str())
                    {
                        return Err(Error::Config(format!(
                            "The product version {version} is not supported yet in the \
                             ibm-watsonx-ai package release {SDK_RELEASE}. Please check for \
                             package's updates, install the most recent ibm-watsonx-ai package \
                             release, and try again."
                        )));
                    }
                }
            }
            Err(Error::Provider { status: Some(status), .. }) if status < 500 => {}
            Err(_) => {
                return Err(Error::Config(
                    "The provided URL is invalid. Please verify that the entered URL is correct \
                     and try again."
                        .into(),
                ));
            }
        }
        let Some(version) = version else {
            return Err(Error::Config(format!(
                "Missing version in credentials for Cloud Pak for Data. Add key `version` to your \
                 credentials with a supported value, referring to your software version: {}",
                python_list(&CPD_SUPPORTED_VERSIONS)
            )));
        };
        let version = version.to_lowercase();
        if !CPD_SUPPORTED_VERSIONS.contains(&version.as_str()) {
            return Err(Error::Config(format!(
                "Invalid value for 'version' provided in wml_credentials. Update the \
                 wml_credentials and try again. Supported value for version field are: {}",
                CPD_SUPPORTED_VERSIONS.join(", ")
            )));
        }
        let mut state = self.lock();
        if self.credentials.bedrock_url.is_none() {
            let first = self.url.split('.').next().unwrap_or_default();
            let namespace = first.split('-').skip(1).collect::<Vec<_>>().join("-");
            let newer = version.split_once('.').is_some_and(|(major, minor)| {
                (major.parse::<u32>().unwrap_or(0), minor.parse::<u32>().unwrap_or(0)) >= (5, 1)
            });
            let route = if newer { "cpd" } else { "cp-console" };
            let rest: Vec<&str> = self.url.split('.').skip(1).collect();
            let mut parts = vec![format!("https://{route}-{namespace}")];
            parts.extend(rest.iter().map(|part| (*part).to_owned()));
            state.bedrock_url = Some(parts.join("."));
            state.autogenerated = true;
        } else {
            state.bedrock_url = self.credentials.bedrock_url.clone();
        }
        state.ready = true;
        Ok(())
    }

    /// `_get_cpd_token_from_request_old_auth_flow`: `/icp4d-api/v1/authorize`.
    async fn old_flow(&self) -> Result<(SecretString, std::time::SystemTime)> {
        let mut pair = serde_json::Map::new();
        pair.insert("username".into(), self.credentials.username.clone().into());
        match (&self.credentials.api_key, &self.credentials.password) {
            (Some(key), _) => pair.insert("api_key".into(), key.expose().into()),
            (None, Some(password)) => pair.insert("password".into(), password.expose().into()),
            (None, None) => None,
        };
        let body = langchain_core::messages::python_json_dumps_with(&pair.into(), true);
        let url = self.url.replace(":31002", ":31843");
        let reply: CpdAuthorize = self
            .http(&url)?
            .post_bytes("/icp4d-api/v1/authorize", "application/json", body)
            .await?;
        let token = reply
            .token
            .ok_or_else(|| Error::Parse("Cloud Pak for Data returned no token".into()))?;
        let expiry = jwt_expiry(&token)?;
        Ok((SecretString::new(token), expiry))
    }

    /// `_get_cpd_token_from_request_new_auth_flow`: an IAM token from the
    /// identity provider, exchanged at `/v1/preauth/validateAuth`.
    async fn new_flow(
        &self,
        bedrock_url: &str,
        password: &SecretString,
    ) -> Result<(SecretString, std::time::SystemTime)> {
        // Sent as the SDK formats it, without URL encoding.
        let body = format!(
            "grant_type=password&username={}&password={}&scope=openid",
            self.credentials.username,
            password.expose()
        );
        let reply: BedrockToken = self
            .http(bedrock_url)?
            .post_bytes(
                "/idprovider/v1/auth/identitytoken",
                "application/x-www-form-urlencoded;charset=UTF-8",
                body,
            )
            .await?;
        let expiry =
            std::time::SystemTime::now() + Duration::from_secs_f64(reply.expires_in.max(0.0));
        let iam_token = SecretString::new(reply.access_token);
        let http = self
            .http(&self.url)?
            .with_header("username", &self.credentials.username)?
            .with_secret("iam-token", "", &iam_token)?;
        let reply: ValidatedToken = http.get_json("/v1/preauth/validateAuth").await?;
        Ok((SecretString::new(reply.access_token), expiry))
    }

    /// `ICPAuth._generate_token`.
    async fn generate(&self) -> Result<(SecretString, std::time::SystemTime)> {
        let (bedrock_url, autogenerated) = {
            let state = self.lock();
            (state.bedrock_url.clone(), state.autogenerated)
        };
        let (Some(bedrock_url), Some(password)) = (bedrock_url, &self.credentials.password) else {
            return self.old_flow().await;
        };
        let first = match self.new_flow(&bedrock_url, password).await {
            Ok(token) => return Ok(token),
            Err(error) => error,
        };
        if !autogenerated {
            return Err(first);
        }
        match self.old_flow().await {
            Ok(token) => {
                // Later tokens come from `/icp4d-api` directly.
                self.lock().bedrock_url = None;
                Ok(token)
            }
            Err(second) => Err(Error::Config(format!(
                "Attempt of generating `bedrock_url` automatically failed. If \
                 iamintegration=True, please provide `bedrock_url` in credentials. If \
                 iamintegration=False or you are trying to connect to watsonx.ai on IBM Cloud  - \
                 please validate your credentials. Reasons: {first}; {second}"
            ))),
        }
    }
}

#[async_trait]
impl TokenSource for CpdToken {
    async fn token(&self) -> Result<SecretString> {
        self.cache
            .get_or_fetch(|| async {
                self.prepare().await?;
                let (token, expiry) = self.generate().await?;
                let refreshing = &mut self.lock().refreshing;
                Ok((token, refresh_lifetime(refreshing, expiry)))
            })
            .await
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
    /// `WATSONX_PROJECT_ID`, or else `WATSONX_SPACE_ID`.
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

/// The service URL from `WATSONX_URL`, LangChain's default `url`.
pub fn service_url_from_env() -> Result<String> {
    std::env::var(URL_VARIABLE).ok().filter(|v| !v.is_empty()).ok_or_else(|| {
        Error::Value(
            "Did not find url, please add an environment variable `WATSONX_URL` which contains \
             it, or pass `url` as a named parameter."
                .into(),
        )
    })
}

/// A non-empty environment variable.
fn env_value(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.is_empty())
}

/// What `ChatWatsonx` signs in with, besides the URL.
#[derive(Clone, Default)]
pub struct WatsonxCredentials {
    /// An API key: IAM's on IBM Cloud, or a Cloud Pak for Data user's.
    pub api_key: Option<SecretString>,
    /// A bearer token, used as it is.
    pub token: Option<SecretString>,
    /// Whether `token` came from `WATSONX_TOKEN`: such a token gives way
    /// to a password or an API key.
    pub token_from_env: bool,
    /// A Cloud Pak for Data password.
    pub password: Option<SecretString>,
    /// A Cloud Pak for Data user name.
    pub username: Option<String>,
    /// The Cloud Pak for Data version, such as `5.2`.
    pub version: Option<String>,
}

impl std::fmt::Debug for WatsonxCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WatsonxCredentials")
            .field("username", &self.username)
            .field("version", &self.version)
            .finish_non_exhaustive()
    }
}

impl WatsonxCredentials {
    /// LangChain's defaults: `WATSONX_API_KEY` (else the deprecated
    /// `WATSONX_APIKEY`, with its warnings), `WATSONX_TOKEN`,
    /// `WATSONX_PASSWORD` and `WATSONX_USERNAME`.
    pub fn from_env() -> Self {
        let token = env_value(TOKEN_VARIABLE).map(SecretString::new);
        Self {
            api_key: api_key_from_env(),
            token_from_env: token.is_some(),
            token,
            password: env_value(PASSWORD_VARIABLE).map(SecretString::new),
            username: env_value(USERNAME_VARIABLE),
            version: None,
        }
    }
}

/// `secret_from_env_multi(["WATSONX_API_KEY", "WATSONX_APIKEY"],
/// deprecated={"WATSONX_APIKEY"})`.
pub fn api_key_from_env() -> Option<SecretString> {
    let present: Vec<(&str, String)> = API_KEY_VARIABLES
        .iter()
        .filter_map(|name| env_value(name).map(|value| (*name, value)))
        .collect();
    let (chosen, value) = present.first()?.clone();
    if present.len() > 1 {
        let names: Vec<String> = present.iter().map(|(name, _)| format!("'{name}'")).collect();
        tracing::warn!(
            "Multiple API key env vars are set [{}]; using '{chosen}'.",
            names.join(", ")
        );
    }
    if chosen == DEPRECATED_API_KEY_VARIABLE {
        tracing::warn!(
            "Environment variable '{chosen}' is deprecated; use '{}' instead.",
            API_KEY_VARIABLES[0]
        );
    }
    Some(SecretString::new(value))
}

/// TLS checks of the requests, the `verify` of `ChatWatsonx` and the
/// `ibm-watsonx-ai` client.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum WatsonxVerify {
    /// The built-in roots (`None` or `True`).
    #[default]
    Default,
    /// No certificate checks (`False`).
    Off,
    /// Only the roots in this CA bundle file (a path).
    CaBundle(std::path::PathBuf),
}

impl WatsonxVerify {
    /// Applies it to `config`, reading the bundle file.
    pub fn apply(&self, config: &mut HttpConfig) -> Result<()> {
        match self {
            Self::Default => {}
            Self::Off => config.accept_invalid_certs = true,
            Self::CaBundle(path) => {
                let pem = std::fs::read(path).map_err(|error| {
                    Error::Config(format!(
                        "cannot read the CA bundle `{}`: {error}",
                        path.display()
                    ))
                })?;
                config.ca_bundle_pem = Some(pem);
            }
        }
        Ok(())
    }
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
    /// `ChatWatsonx`'s `llm_string`, which shows nothing of the model.
    fn python_string(
        &self,
        call: &langchain_core::ChatRequest,
        settings: &langchain_core::ChatRequest,
    ) -> Option<String> {
        use langchain_openai::llm_string::{Binding, Strict, constructor_takes, finish_params};

        if !constructor_takes(settings) {
            return None;
        }
        let binding = Binding { strict: Strict::InTools, ..Binding::KEYWORDS };
        let mut kwargs = binding.kwargs(call, PROVIDER)?;
        if kwargs.contains_key("tools") {
            // `bind_tools` binds strings as `tool_choice_option`.
            match kwargs.shift_remove("tool_choice") {
                Some(choice) if choice.is_object() => kwargs.insert("tool_choice".into(), choice),
                choice => kwargs
                    .insert("tool_choice_option".into(), choice.unwrap_or_else(|| "auto".into())),
            };
        }
        Some(finish_params(serde_json::Map::new(), "watsonx-chat", kwargs, &call.stop))
    }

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

    /// Creates a model from `WATSONX_URL`, `WATSONX_PROJECT_ID` (or
    /// `WATSONX_SPACE_ID`) and the credentials of [`WatsonxAuth::from_env`].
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

    fn jwt(exp: u64) -> String {
        use base64::Engine as _;
        let payload =
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(format!("{{\"exp\":{exp}}}"));
        format!("e30.{payload}.sig")
    }

    #[test]
    fn credentials_resolve_as_in_langchain_ibm() {
        let config = || HttpConfig::new("https://cpd.example.com");
        let key = || Some(SecretString::new("k"));
        // IBM Cloud needs an API key or a token.
        let error = WatsonxAuth::resolve(
            "https://us-south.ml.cloud.ibm.com",
            WatsonxCredentials { password: key(), ..WatsonxCredentials::default() },
            config(),
        )
        .unwrap_err();
        assert!(error.to_string().contains("Did not find 'api_key' or 'token'"), "{error}");
        // Cloud Pak for Data: a user, then https.
        let cpd = |url: &str, credentials| WatsonxAuth::resolve(url, credentials, config());
        let error = cpd(
            "https://cpd.example.com",
            WatsonxCredentials { api_key: key(), ..WatsonxCredentials::default() },
        )
        .unwrap_err();
        assert!(error.to_string().starts_with("Did not find username"), "{error}");
        let with_user =
            WatsonxCredentials { api_key: key(), username: Some("u".into()), ..Default::default() };
        let error = cpd("http://cpd.example.com", with_user.clone()).unwrap_err();
        assert_eq!(error.to_string(), "configuration error: `url` must start with `https://`.");
        assert!(cpd("https://cpd.example.com", with_user).is_ok());
        // A token alone is enough anywhere.
        let token = WatsonxCredentials { token: key(), ..WatsonxCredentials::default() };
        assert!(cpd("https://cpd.example.com", token).is_ok());

        let mut config = config();
        WatsonxVerify::Off.apply(&mut config).unwrap();
        assert!(config.accept_invalid_certs);
        assert!(WatsonxVerify::CaBundle("/no/such/bundle.pem".into()).apply(&mut config).is_err());
    }

    #[tokio::test]
    async fn aws_keys_become_tokens_as_aws_token_auth_does() {
        use wiremock::matchers::{body_json, method};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        assert_eq!(
            aws_token_url("https://us-east-1.aws.wxai.ibm.com/"),
            "https://account-iam.platform.saas.ibm.com/api/2.0/apikeys/token"
        );
        assert_eq!(
            aws_token_url("https://wxai.ibmforusgov.com"),
            "https://dai.ibmforusgov.com/api/rest/mcsp/apikeys/token"
        );
        assert_eq!(
            aws_token_url("https://dev.aws.wxai.ibm.com"),
            "https://account-iam.platform.test.saas.ibm.com/api/2.0/apikeys/token"
        );

        let server = MockServer::start().await;
        let token = jwt(4_102_444_800);
        Mock::given(method("POST"))
            .and(body_json(serde_json::json!({"apikey": "k"})))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"token": token})),
            )
            .expect(1)
            .mount(&server)
            .await;
        let source = AwsToken {
            http: HttpClient::new("ibm_aws_iam", HttpConfig::new(server.uri())).unwrap(),
            api_key: SecretString::new("k"),
            refreshing: std::sync::Mutex::new(None),
            cache: TokenCache::new(Duration::ZERO),
        };
        assert_eq!(source.token().await.unwrap().expose(), token);
        assert_eq!(source.token().await.unwrap().expose(), token);
        // A token valid for over 30 minutes is renewed 15 minutes early.
        assert_eq!(*source.refreshing.lock().unwrap(), Some(Duration::from_secs(900)));
    }
    #[test]
    fn cloud_urls_are_told_apart_from_cpd() {
        assert!(is_cloud_url("https://us-south.ml.cloud.ibm.com"));
        assert!(is_cloud_url("https://us-south.ml.cloud.ibm.com/ml/v1"));
        assert!(!is_cloud_url("https://cpd-cpd-instance.apps.example.com"));
    }

    #[tokio::test]
    async fn cpd_tokens_follow_icp_auth() {
        use wiremock::matchers::{body_string, header, method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/ml/wml_services/v2/version"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"version": "5.2.1"})),
            )
            .mount(&server)
            .await;
        let token = jwt(4_102_444_800);
        Mock::given(method("POST"))
            .and(path("/icp4d-api/v1/authorize"))
            .and(body_string(r#"{"username": "admin", "api_key": "k\u00e9y"}"#))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"token": token})),
            )
            .expect(1)
            .mount(&server)
            .await;
        // An API key goes to `/icp4d-api`, and the token is reused.
        let credentials = CpdCredentials {
            username: "admin".into(),
            api_key: Some(SecretString::new("kéy")),
            ..CpdCredentials::default()
        };
        let auth = WatsonxAuth::cpd(credentials, HttpConfig::new(server.uri())).unwrap();
        assert_eq!(auth.source.token().await.unwrap().expose(), token);
        assert_eq!(auth.source.token().await.unwrap().expose(), token);

        // A password with a bedrock URL: the identity provider, then
        // `validateAuth` with the IAM token.
        Mock::given(method("POST"))
            .and(path("/idprovider/v1/auth/identitytoken"))
            .and(body_string("grant_type=password&username=admin&password=pw&scope=openid"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"access_token": "iam", "expires_in": 3600})),
            )
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/v1/preauth/validateAuth"))
            .and(header("username", "admin"))
            .and(header("iam-token", "iam"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({"accessToken": "cpd"})),
            )
            .mount(&server)
            .await;
        let credentials = CpdCredentials {
            username: "admin".into(),
            password: Some(SecretString::new("pw")),
            bedrock_url: Some(server.uri()),
            ..CpdCredentials::default()
        };
        let auth = WatsonxAuth::cpd(credentials, HttpConfig::new(server.uri())).unwrap();
        assert_eq!(auth.source.token().await.unwrap().expose(), "cpd");

        // Without a username, or without a secret.
        let error = WatsonxAuth::cpd(CpdCredentials::default(), HttpConfig::new(server.uri()));
        assert!(error.unwrap_err().to_string().contains("`username` missing in credentials."));
    }

    #[tokio::test]
    async fn cpd_needs_a_version_it_supports() {
        use wiremock::MockServer;

        // No version endpoint (404) and no version given.
        let server = MockServer::start().await;
        let credentials = CpdCredentials {
            username: "admin".into(),
            api_key: Some(SecretString::new("k")),
            ..CpdCredentials::default()
        };
        let auth = WatsonxAuth::cpd(credentials.clone(), HttpConfig::new(server.uri())).unwrap();
        let error = auth.source.token().await.unwrap_err().to_string();
        assert!(error.contains("Missing version in credentials for Cloud Pak for Data"), "{error}");
        assert!(error.contains("['5.0', '5.1', '5.2', '5.3', '5.4']"), "{error}");
        let credentials = CpdCredentials { version: Some("4.8".into()), ..credentials };
        let auth = WatsonxAuth::cpd(credentials, HttpConfig::new(server.uri())).unwrap();
        let error = auth.source.token().await.unwrap_err().to_string();
        assert!(error.contains("Supported value for version field are: 5.0, 5.1"), "{error}");
    }
}

//! Constructor arguments LangChain's Bedrock models write in their
//! `_get_llm_string` and that the HTTP client holds here.

use langchain_core::language_models::{ChatRequest, SerializedModel};
use langchain_http::HttpConfig;
use serde_json::{Map, Value};

use crate::auth::BedrockAuth;
use crate::credentials::process_env;

/// The secrets of `lc_secrets`: the field and its environment variable.
const SECRETS: [(&str, &str); 4] = [
    ("aws_access_key_id", "AWS_ACCESS_KEY_ID"),
    ("aws_secret_access_key", "AWS_SECRET_ACCESS_KEY"),
    ("aws_session_token", "AWS_SESSION_TOKEN"),
    ("bedrock_api_key", "AWS_BEARER_TOKEN_BEDROCK"),
];

/// Constructor arguments of a Bedrock model.
#[derive(Debug, Clone, Default)]
pub(crate) struct ClientFields {
    /// `region_name` as given; a region from the environment is not set.
    region_name: Option<String>,
    endpoint_url: Option<String>,
    /// `timeout` in seconds, unless botocore's default.
    timeout: Option<f64>,
    /// `max_retries`, unless botocore's default.
    max_retries: Option<u32>,
    /// Which of [`SECRETS`] have a value.
    secrets: [bool; 4],
    /// Whether the environment has a Bedrock API key.
    env_api_key: bool,
}

impl ClientFields {
    /// `endpoint` is the runtime endpoint of the region.
    pub fn new(
        auth: &BedrockAuth,
        region: Option<&str>,
        config: Option<&HttpConfig>,
        endpoint: &str,
    ) -> Self {
        let env = match auth {
            BedrockAuth::Chain { env, .. } => env.clone(),
            _ => process_env(),
        };
        // `secret_from_env` reads each one that is not given.
        let mut secrets = SECRETS.map(|(_, variable)| env(variable).is_some());
        let env_api_key = secrets[3];
        match auth {
            BedrockAuth::Credentials(credentials) => {
                secrets[0] = true;
                secrets[1] = true;
                secrets[2] |= credentials.session_token().is_some();
            }
            BedrockAuth::ApiKey(_) => secrets[3] = true,
            BedrockAuth::Chain { .. } => {}
        }
        let default = crate::botocore_http_config(endpoint);
        let config = config.unwrap_or(&default);
        let same_endpoint =
            config.base_url.trim_end_matches('/') == default.base_url.trim_end_matches('/');
        Self {
            region_name: region.map(str::to_owned),
            endpoint_url: (!same_endpoint).then(|| config.base_url.clone()),
            timeout: (config.timeout != default.timeout).then_some(config.timeout.as_secs_f64()),
            max_retries: (config.retry.max_retries != default.retry.max_retries)
                .then_some(config.retry.max_retries),
            secrets,
            env_api_key,
        }
    }

    /// The arguments `ChatBedrock._as_converse` passes on.
    pub fn as_converse(&self) -> Self {
        let mut fields = self.clone();
        fields.timeout = None;
        fields.max_retries = None;
        fields.secrets[3] = self.env_api_key;
        fields
    }

    /// Adds the arguments to `model`. `None` when one has no Python value:
    /// `timeout` is a whole number of seconds.
    pub fn add_to(&self, model: SerializedModel) -> Option<SerializedModel> {
        let timeout = match self.timeout {
            None => None,
            Some(seconds) if seconds.fract() == 0.0 => {
                Some(std::time::Duration::from_secs_f64(seconds).as_secs())
            }
            Some(_) => return None,
        };
        let mut model = model
            .field("region_name", self.region_name.as_deref())
            .field("endpoint_url", self.endpoint_url.as_deref())
            .field("timeout", timeout)
            .field("max_retries", self.max_retries);
        for ((name, variable), set) in SECRETS.iter().zip(self.secrets) {
            if set {
                model = model.secret(name, variable);
            }
        }
        Some(model)
    }
}

/// The provider options of `request` under `provider`; `None` when they
/// are not an object.
pub(crate) fn provider_options(
    request: &ChatRequest,
    provider: &str,
) -> Option<Map<String, Value>> {
    match request.provider_options.get(provider) {
        None | Some(Value::Null) => Some(Map::new()),
        Some(Value::Object(options)) => Some(options.clone()),
        Some(_) => None,
    }
}

/// Call settings the Bedrock models do not read.
pub(crate) fn ignored_settings(request: &ChatRequest) -> bool {
    request.parallel_tool_calls.is_some()
        || request.logprobs.is_some()
        || request.top_logprobs.is_some()
        || request.json_mode
}

/// Default settings that are no constructor argument.
pub(crate) fn unsupported_defaults(settings: &ChatRequest) -> bool {
    ignored_settings(settings) || settings.strict.is_some() || !settings.tool_extras.is_empty()
}

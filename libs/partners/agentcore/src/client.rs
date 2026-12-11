//! Sessions of an AgentCore Code Interpreter, like `CodeInterpreter` of the
//! Python `bedrock-agentcore` SDK, over the `bedrock-agentcore` data plane
//! REST API signed with AWS Signature Version 4.

use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use langchain_core::utils::RetryPolicy;
use langchain_core::{Error, Result};
use langchain_http::aws_sigv4::{AwsCredentials, SigV4Signer};
use langchain_http::{HttpClient, HttpConfig, RequestSigner};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::eventstream::{self, INVALID_PAYLOAD_LENGTH};
use crate::util::{encode, hex8, uuid4};
use crate::{DEFAULT_IDENTIFIER, DEFAULT_SESSION_TIMEOUT, SDK_VERSION};

pub(crate) const PROVIDER: &str = "agentcore";

/// An error the service reported, as botocore's `ClientError` carries it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientError {
    /// Error code, such as `ResourceNotFoundException`.
    pub code: String,
    /// Message.
    pub message: String,
}

impl ClientError {
    /// Whether the session expired or was stopped, like `_is_session_ended`.
    pub fn is_session_ended(&self) -> bool {
        self.code == "ResourceNotFoundException"
            || (self.code == "ValidationException" && self.message.contains("is not active"))
            || (self.code == "ConflictException" && self.message.contains("already terminated"))
    }
}

/// The error code AWS sends for a status, when the body names none.
fn code_for_status(status: u16) -> &'static str {
    match status {
        400 => "ValidationException",
        402 => "ServiceQuotaExceededException",
        403 => "AccessDeniedException",
        404 => "ResourceNotFoundException",
        409 => "ConflictException",
        429 => "ThrottlingException",
        _ => "InternalServerException",
    }
}

/// Reads the code and message of a failed request.
pub fn client_error(error: &Error) -> Option<ClientError> {
    let Error::Provider { status: Some(status), message, .. } = error else {
        return None;
    };
    let body: Option<Value> = serde_json::from_str(message).ok();
    let field = |key: &str| {
        body.as_ref().and_then(|b| b.get(key)).and_then(Value::as_str).map(str::to_owned)
    };
    let code = field("__type")
        .or_else(|| field("code"))
        .map(|code| code.rsplit('#').next().unwrap_or(&code).to_owned())
        .unwrap_or_else(|| code_for_status(*status).to_owned());
    let message = field("message").or_else(|| field("Message")).unwrap_or_else(|| message.clone());
    Some(ClientError { code, message })
}

/// Whether a `readFiles` call failed only because its reply was too large:
/// an event over 24 MiB, or the service's own limit.
pub(crate) fn is_response_too_large(error: &Error) -> bool {
    match error {
        Error::Parse(message) => message.starts_with(INVALID_PAYLOAD_LENGTH),
        error => {
            client_error(error).is_some_and(|e| e.message.contains("Response payload too large"))
        }
    }
}

/// The data plane endpoint of a region.
pub fn data_plane_endpoint(region: &str) -> String {
    if let Ok(endpoint) = std::env::var("BEDROCK_AGENTCORE_DP_ENDPOINT")
        && !endpoint.is_empty()
    {
        return endpoint;
    }
    let suffix = if region.starts_with("cn-") { "amazonaws.com.cn" } else { "amazonaws.com" };
    format!("https://bedrock-agentcore.{region}.{suffix}")
}

/// The `User-Agent` suffix of the SDK, `bedrock-agentcore/<version>` with
/// the sanitized integration source.
pub fn user_agent(integration_source: Option<&str>) -> String {
    let base = format!("bedrock-agentcore/{SDK_VERSION}");
    match integration_source {
        Some(source) if !source.is_empty() => {
            let token: String = source
                .to_lowercase()
                .chars()
                .filter(|c| c.is_alphanumeric() || *c == '-' || *c == '_')
                .collect();
            format!("{base} (integration_source={token})")
        }
        _ => base,
    }
}

/// One `result` event of an invocation.
pub type StreamEvent = Value;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct StartResponse {
    code_interpreter_identifier: String,
    session_id: String,
}

#[derive(Default)]
struct SessionState {
    identifier: Option<String>,
    session_id: Option<String>,
}

/// A client of one Code Interpreter session. Cloning shares the session.
#[derive(Clone)]
pub struct CodeInterpreter {
    http: HttpClient,
    region: String,
    state: Arc<Mutex<SessionState>>,
}

impl fmt::Debug for CodeInterpreter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CodeInterpreter")
            .field("region", &self.region)
            .field("session_id", &self.session_id())
            .finish_non_exhaustive()
    }
}

impl CodeInterpreter {
    /// A client in `region` with `credentials`, tagging requests with
    /// `integration_source`. Reads replies for up to 300 seconds, as the SDK
    /// configures its data plane client, and never retries.
    pub fn new(
        region: &str,
        credentials: AwsCredentials,
        integration_source: Option<&str>,
    ) -> Result<Self> {
        let mut config = HttpConfig::new(data_plane_endpoint(region));
        config.timeout = Duration::from_secs(300);
        config.retry = RetryPolicy::none();
        config.max_response_bytes = 256 * 1024 * 1024;
        Self::with_config(region, credentials, integration_source, config)
    }

    /// Like [`new`](Self::new) with another endpoint and limits.
    pub fn with_config(
        region: &str,
        credentials: AwsCredentials,
        integration_source: Option<&str>,
        config: HttpConfig,
    ) -> Result<Self> {
        let signer = SigV4Signer::new(credentials, region, "bedrock-agentcore")?;
        Self::with_signer(region, Arc::new(signer), integration_source, config)
    }

    /// Like [`with_config`](Self::with_config), signing with `signer`, such
    /// as a [`ChainSigner`](crate::ChainSigner) that refreshes credentials.
    pub fn with_signer(
        region: &str,
        signer: Arc<dyn RequestSigner>,
        integration_source: Option<&str>,
        config: HttpConfig,
    ) -> Result<Self> {
        let http = HttpClient::new(PROVIDER, config)?
            .with_header("user-agent", &user_agent(integration_source))?
            .with_signer(signer);
        Ok(Self { http, region: region.to_owned(), state: Arc::default() })
    }

    /// The default HTTP settings of the data plane client: replies are read
    /// for up to 300 seconds and nothing is retried.
    pub fn default_config(region: &str) -> HttpConfig {
        let mut config = HttpConfig::new(data_plane_endpoint(region));
        config.timeout = Duration::from_secs(300);
        config.retry = RetryPolicy::none();
        config.max_response_bytes = 256 * 1024 * 1024;
        config
    }

    /// The region.
    pub fn region(&self) -> &str {
        &self.region
    }

    fn state(&self) -> std::sync::MutexGuard<'_, SessionState> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The id of the running session, if any.
    pub fn session_id(&self) -> Option<String> {
        self.state().session_id.clone()
    }

    /// The interpreter of the running session, if any.
    pub fn identifier(&self) -> Option<String> {
        self.state().identifier.clone()
    }

    /// Uses an existing session instead of starting one.
    pub fn attach(&self, identifier: &str, session_id: &str) {
        let mut state = self.state();
        state.identifier = Some(identifier.to_owned());
        state.session_id = Some(session_id.to_owned());
    }

    async fn send_json(&self, method: &str, path: &str, body: &Value) -> Result<Vec<u8>> {
        let bytes = serde_json::to_vec(body).map_err(|e| Error::InvalidInput(e.to_string()))?;
        let response =
            self.http.send_raw(method, path, Some(("application/json", bytes.into()))).await?;
        Ok(response.body.to_vec())
    }

    /// Starts a session on `identifier` (by default `aws.codeinterpreter.v1`)
    /// named `name` (by default `code-session-` and 8 hex digits) that lives
    /// `session_timeout` (by default 900 seconds). Returns its id.
    pub async fn start(
        &self,
        identifier: Option<&str>,
        name: Option<&str>,
        session_timeout: Option<Duration>,
    ) -> Result<String> {
        let identifier = identifier.unwrap_or(DEFAULT_IDENTIFIER);
        let name = name.map_or_else(|| format!("code-session-{}", hex8()), str::to_owned);
        let timeout = session_timeout.unwrap_or(DEFAULT_SESSION_TIMEOUT).as_secs();
        let body = json!({"name": name, "sessionTimeoutSeconds": timeout, "clientToken": uuid4()});
        let path = format!("/code-interpreters/{}/sessions/start", encode(identifier));
        let bytes = self.send_json("PUT", &path, &body).await?;
        let response: StartResponse = serde_json::from_slice(&bytes)
            .map_err(|e| Error::Parse(format!("unexpected agentcore response: {e}")))?;
        let mut state = self.state();
        state.identifier = Some(response.code_interpreter_identifier);
        state.session_id = Some(response.session_id.clone());
        Ok(response.session_id)
    }

    /// Stops the session, if one is running.
    pub async fn stop(&self) -> Result<()> {
        let (Some(identifier), Some(session_id)) = (self.identifier(), self.session_id()) else {
            return Ok(());
        };
        let path = format!(
            "/code-interpreters/{}/sessions/stop?sessionId={}",
            encode(&identifier),
            encode(&session_id)
        );
        self.send_json("PUT", &path, &json!({"clientToken": uuid4()})).await?;
        let mut state = self.state();
        state.identifier = None;
        state.session_id = None;
        Ok(())
    }

    /// Calls the tool `method` with `params` and reads the whole event
    /// stream. Starts a session first if none runs, as the SDK does. An
    /// exception event becomes an error like botocore's `ClientError`.
    pub async fn invoke(&self, method: &str, params: Value) -> Result<Vec<StreamEvent>> {
        if self.identifier().is_none() || self.session_id().is_none() {
            self.start(None, None, None).await?;
        }
        let (Some(identifier), Some(session_id)) = (self.identifier(), self.session_id()) else {
            return Err(Error::Config("no Code Interpreter session".into()));
        };
        let client =
            self.http.clone().with_header("x-amzn-code-interpreter-session-id", &session_id)?;
        let body = json!({"name": method, "arguments": params});
        let bytes = serde_json::to_vec(&body).map_err(|e| Error::InvalidInput(e.to_string()))?;
        let path = format!("/code-interpreters/{}/tools/invoke", encode(&identifier));
        let response =
            client.send_raw("POST", &path, Some(("application/json", bytes.into()))).await?;
        let mut events = Vec::new();
        for message in eventstream::decode(&response.body)? {
            let kind = message.headers.get(":message-type").map(String::as_str);
            let payload: Value = if message.payload.is_empty() {
                json!({})
            } else {
                serde_json::from_slice(&message.payload)
                    .map_err(|e| Error::Parse(format!("unexpected agentcore event: {e}")))?
            };
            match kind {
                Some("exception") | Some("error") => {
                    let code = message
                        .headers
                        .get(":exception-type")
                        .or_else(|| message.headers.get(":error-code"))
                        .cloned()
                        .unwrap_or_default();
                    let text = payload
                        .get("message")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .or_else(|| message.headers.get(":error-message").cloned())
                        .unwrap_or_default();
                    // As botocore raises it: the code as status-less error.
                    let status = match code.as_str() {
                        "validationException" => 400,
                        "accessDeniedException" => 403,
                        "resourceNotFoundException" => 404,
                        "conflictException" => 409,
                        "throttlingException" => 429,
                        "serviceQuotaExceededException" => 402,
                        _ => 500,
                    };
                    let mut code = code;
                    if let Some(first) = code.get(..1) {
                        code = format!("{}{}", first.to_uppercase(), &code[1..]);
                    }
                    return Err(Error::Provider {
                        provider: PROVIDER.into(),
                        status: Some(status),
                        message: json!({"__type": code, "message": text}).to_string(),
                        retryable: false,
                        retry_after: None,
                    });
                }
                _ => {
                    let event = message.headers.get(":event-type").cloned().unwrap_or_default();
                    events.push(json!({ event: payload }));
                }
            }
        }
        Ok(events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_client_errors() {
        let error = Error::Provider {
            provider: PROVIDER.into(),
            status: Some(400),
            message: r#"{"message":"Session abc is not active"}"#.into(),
            retryable: false,
            retry_after: None,
        };
        let parsed = client_error(&error).unwrap();
        assert_eq!(parsed.code, "ValidationException");
        assert!(parsed.is_session_ended());
        let error = Error::Provider {
            provider: PROVIDER.into(),
            status: Some(500),
            message: r#"{"__type":"x#ResourceNotFoundException","message":"gone"}"#.into(),
            retryable: false,
            retry_after: None,
        };
        assert_eq!(client_error(&error).unwrap().code, "ResourceNotFoundException");
        assert_eq!(
            user_agent(Some("Deep Agents!")),
            format!("bedrock-agentcore/{SDK_VERSION} (integration_source=deepagents)")
        );
        assert_eq!(
            data_plane_endpoint("cn-north-1"),
            "https://bedrock-agentcore.cn-north-1.amazonaws.com.cn"
        );
    }
}

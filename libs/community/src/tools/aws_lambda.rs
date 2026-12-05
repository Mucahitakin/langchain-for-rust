//! Invoking an AWS Lambda function, like `AWSLambda` of LangChain JS, over
//! the Lambda Invoke REST API
//! (`POST /2015-03-31/functions/{name}/invocations`), signed with AWS
//! Signature Version 4.
//!
//! # Auth
//!
//! Credentials come from `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and
//! `AWS_SESSION_TOKEN`, the region from `AWS_REGION` (else
//! `AWS_DEFAULT_REGION`), for [`AwsLambdaInvoke::from_env`]; or pass an
//! [`AwsCredentials`]. Secrets are never logged and are removed from errors.
//! The credentials need `lambda:InvokeFunction` on the function.
//!
//! The function is fixed when the tool is created; the model only supplies
//! the JSON payload. Calls are synchronous (`RequestResponse`), require
//! approval by default, and are not retried, so the function never runs
//! twice for one call.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Error, Result};
use langchain_http::aws_sigv4::region_from_env;
pub use langchain_http::aws_sigv4::{AwsCredentials, SigV4Signer};
use langchain_http::{HttpClient, HttpConfig};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use super::common::{
    DEFAULT_MAX_OUTPUT_CHARS, approval_setter, default_config, definition, limit_chars, parse_args,
    path_segment, shorten, tool_setters, visible,
};

const PROVIDER: &str = "lambda";
/// Largest payload of a synchronous invocation, in bytes.
const MAX_PAYLOAD_BYTES: usize = 6 * 1024 * 1024;

/// Arguments of [`AwsLambdaInvoke`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AwsLambdaInput {
    /// The JSON event passed to the function.
    #[serde(default)]
    pub payload: Value,
}

/// Invokes one Lambda function with a JSON payload and returns its
/// response. A function error (`X-Amz-Function-Error`) is reported to the
/// model with the function's error payload.
///
/// ```no_run
/// # fn demo() -> langchain_core::Result<()> {
/// use langchain_community::tools::AwsLambdaInvoke;
///
/// let tool = AwsLambdaInvoke::from_env("send-report")?
///     .with_description("Sends the weekly report. Payload: {\"week\": <number>}");
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct AwsLambdaInvoke {
    definition: ToolDefinition,
    http: HttpClient,
    function: String,
    approval: bool,
    max_output_chars: usize,
}

tool_setters!(AwsLambdaInvoke);
approval_setter!(AwsLambdaInvoke);

impl fmt::Debug for AwsLambdaInvoke {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AwsLambdaInvoke")
            .field("name", &self.definition.name)
            .field("function", &self.function)
            .field("approval", &self.approval)
            .finish_non_exhaustive()
    }
}

impl AwsLambdaInvoke {
    /// The tool `aws-lambda` for `function` (a name, a partial or full ARN,
    /// optionally with `:alias`), with credentials and region from the
    /// environment.
    pub fn from_env(function: &str) -> Result<Self> {
        Self::new(function, AwsCredentials::from_env()?, &region_from_env()?)
    }

    /// The tool for `function` in `region`, with a 5 minute deadline per
    /// call (the deadline of the agent's tool limits still applies).
    pub fn new(function: &str, credentials: AwsCredentials, region: &str) -> Result<Self> {
        let signer = SigV4Signer::new(credentials, region, "lambda")?;
        let mut config = default_config(format!("https://lambda.{region}.amazonaws.com"));
        // Functions may run for minutes; the tool's own time limit still applies.
        config.timeout = Duration::from_secs(300);
        Self::with_config(function, signer, config)
    }

    /// Uses another endpoint or limits, for example a test server;
    /// `signer` signs for the endpoint's region and the `lambda` service.
    /// Invocations never retry, whatever `config.retry` says.
    pub fn with_config(
        function: &str,
        signer: SigV4Signer,
        mut config: HttpConfig,
    ) -> Result<Self> {
        config.retry = langchain_core::utils::RetryPolicy::none();
        let valid = (1..=170).contains(&function.len())
            && function
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b':' | b'.'));
        if !valid {
            return Err(Error::Config(
                "the Lambda function must be a name or ARN of letters, digits, `-`, `_`, `:` \
                 and `.`"
                    .into(),
            ));
        }
        let credentials = signer.credentials().clone();
        let mut http = HttpClient::new(PROVIDER, config)?
            .with_header("x-amz-invocation-type", "RequestResponse")?
            .with_redacted(credentials.secret_access_key());
        if let Some(token) = credentials.session_token() {
            http = http.with_redacted(token);
        }
        let http = http.with_signer(Arc::new(signer));
        let description = format!(
            "Invokes the AWS Lambda function `{function}` with a JSON payload and returns its \
             response."
        );
        Ok(Self {
            definition: definition::<AwsLambdaInput>("aws-lambda", &description),
            http,
            function: path_segment("function", function)?,
            approval: true,
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        })
    }
}

#[async_trait]
impl Tool for AwsLambdaInvoke {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    fn requires_approval(&self) -> bool {
        self.approval
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: AwsLambdaInput = parse_args(args)?;
        let payload = serde_json::to_vec(&input.payload)
            .map_err(|e| Error::InvalidInput(format!("the payload cannot be encoded: {e}")))?;
        if payload.len() > MAX_PAYLOAD_BYTES {
            return Err(Error::InvalidInput(format!(
                "the payload is larger than {MAX_PAYLOAD_BYTES} bytes"
            )));
        }
        let path = format!("/2015-03-31/functions/{}/invocations", self.function);
        let reply = self
            .http
            .send_raw("POST", &path, Some(("application/json", payload.into())))
            .await
            .map_err(visible)?;
        let body = String::from_utf8_lossy(&reply.body).into_owned();
        if let Some(kind) = reply.header("x-amz-function-error") {
            return Err(Error::Tool(format!(
                "the function failed ({kind}): {}",
                shorten(&body, 2000)
            )));
        }
        Ok(limit_chars(body, self.max_output_chars))
    }
}

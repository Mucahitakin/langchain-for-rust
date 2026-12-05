//! AWS Step Functions tools, like `StartExecutionAWSSfnTool`,
//! `DescribeExecutionAWSSfnTool` and `SendTaskSuccessAWSSfnTool` of
//! LangChain JS, over the Step Functions API (JSON 1.0 protocol: `POST /`
//! with `X-Amz-Target: AWSStepFunctions.<Action>`), signed with AWS
//! Signature Version 4.
//!
//! # Auth
//!
//! Credentials come from `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and
//! `AWS_SESSION_TOKEN`, the region from `AWS_REGION` (else
//! `AWS_DEFAULT_REGION`), for [`StepFunctionsClient::from_env`]; or pass an
//! [`AwsCredentials`]. Secrets are never logged and are removed from errors.
//! The credentials need `states:StartExecution`, `states:DescribeExecution`
//! and `states:SendTaskSuccess` as used.
//!
//! The state machine of [`StepFunctionsStartExecution`] is fixed when the
//! tool is created. Starting executions and sending task results require
//! approval by default and are never retried.

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Error, Result};
use langchain_http::aws_sigv4::region_from_env;
pub use langchain_http::aws_sigv4::{AwsCredentials, SigV4Signer};
use langchain_http::{HttpClient, HttpConfig};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

use super::common::{
    DEFAULT_MAX_OUTPUT_CHARS, approval_setter, default_config, definition, limit_chars, parse_args,
    required, to_json, tool_setters, visible,
};

const PROVIDER: &str = "states";
const CONTENT_TYPE: &str = "application/x-amz-json-1.0";
/// Largest input or output of an execution, in bytes.
const MAX_DATA_BYTES: usize = 256 * 1024;
const MAX_ARN_BYTES: usize = 2048;
const MAX_TASK_TOKEN_BYTES: usize = 2048;

/// The connection to Step Functions in one region, shared by the tools.
/// Cloning is cheap.
#[derive(Clone)]
pub struct StepFunctionsClient {
    read: HttpClient,
    write: HttpClient,
}

impl fmt::Debug for StepFunctionsClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StepFunctionsClient").finish_non_exhaustive()
    }
}

impl StepFunctionsClient {
    /// Credentials and region from the environment.
    pub fn from_env() -> Result<Self> {
        Self::new(AwsCredentials::from_env()?, &region_from_env()?)
    }

    /// A client for `region`.
    pub fn new(credentials: AwsCredentials, region: &str) -> Result<Self> {
        let signer = SigV4Signer::new(credentials, region, "states")?;
        Self::with_config(signer, default_config(format!("https://states.{region}.amazonaws.com")))
    }

    /// Uses another endpoint or limits, for example a test server; `signer`
    /// signs for the endpoint's region and the `states` service. Writes never
    /// retry, whatever `config.retry` says.
    pub fn with_config(signer: SigV4Signer, config: HttpConfig) -> Result<Self> {
        let credentials = signer.credentials().clone();
        let signer = Arc::new(signer);
        let mut once = config.clone();
        once.retry = langchain_core::utils::RetryPolicy::none();
        let build = |config: HttpConfig| -> Result<HttpClient> {
            let mut http =
                HttpClient::new(PROVIDER, config)?.with_redacted(credentials.secret_access_key());
            if let Some(token) = credentials.session_token() {
                http = http.with_redacted(token);
            }
            Ok(http.with_signer(signer.clone()))
        };
        Ok(Self { read: build(config)?, write: build(once)? })
    }

    async fn call(&self, write: bool, action: &str, body: &Value) -> Result<Value> {
        let http = if write { &self.write } else { &self.read };
        let http =
            http.clone().with_header("x-amz-target", &format!("AWSStepFunctions.{action}"))?;
        let bytes = serde_json::to_vec(body)
            .map_err(|e| Error::InvalidInput(format!("request cannot be encoded: {e}")))?;
        http.post_bytes("/", CONTENT_TYPE, bytes).await.map_err(visible)
    }
}

/// Checks an ARN or token from the model: not empty, bounded, printable.
fn checked<'a>(what: &str, value: &'a str, max: usize) -> Result<&'a str> {
    let value = required(what, value)?;
    if value.len() > max || value.chars().any(char::is_control) {
        return Err(Error::InvalidInput(format!("the {what} is not valid")));
    }
    Ok(value)
}

/// JSON text of `value` for an execution's input or a task's output.
fn data_text(what: &str, value: &Value) -> Result<String> {
    let text = match value {
        Value::Null => "{}".to_owned(),
        // A string that holds JSON is passed as it is.
        Value::String(s) if serde_json::from_str::<Value>(s).is_ok() => s.clone(),
        other => serde_json::to_string(other)
            .map_err(|e| Error::InvalidInput(format!("the {what} cannot be encoded: {e}")))?,
    };
    if text.len() > MAX_DATA_BYTES {
        return Err(Error::InvalidInput(format!(
            "the {what} is larger than {MAX_DATA_BYTES} bytes"
        )));
    }
    Ok(text)
}

// -------------------------------------------------------- start execution --

/// Arguments of [`StepFunctionsStartExecution`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StartExecutionInput {
    /// The JSON input of the execution.
    #[serde(default)]
    pub input: Value,
    /// A name for the execution (1 to 80 letters, digits, `-` and `_`),
    /// unique for the state machine; generated when left out.
    #[serde(default)]
    pub name: Option<String>,
}

/// Starts an execution of one state machine and returns `{executionArn,
/// startDate}` as JSON. Requires approval by default.
#[derive(Clone)]
pub struct StepFunctionsStartExecution {
    definition: ToolDefinition,
    client: StepFunctionsClient,
    state_machine_arn: String,
    approval: bool,
    max_output_chars: usize,
}

tool_setters!(StepFunctionsStartExecution);
approval_setter!(StepFunctionsStartExecution);

impl fmt::Debug for StepFunctionsStartExecution {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StepFunctionsStartExecution")
            .field("name", &self.definition.name)
            .field("state_machine_arn", &self.state_machine_arn)
            .field("approval", &self.approval)
            .finish_non_exhaustive()
    }
}

impl StepFunctionsStartExecution {
    /// The tool `start-execution-aws-sfn` for the state machine
    /// `state_machine_arn`.
    pub fn new(client: &StepFunctionsClient, state_machine_arn: &str) -> Result<Self> {
        let arn = checked("state machine ARN", state_machine_arn, MAX_ARN_BYTES)
            .map_err(|e| Error::Config(e.to_string()))?;
        if !arn.starts_with("arn:") {
            return Err(Error::Config("the state machine ARN must start with `arn:`".into()));
        }
        let description = "Start an AWS Step Functions state machine execution. Input should \
             be the JSON input of the execution. Returns the execution ARN.";
        Ok(Self {
            definition: definition::<StartExecutionInput>("start-execution-aws-sfn", description),
            client: client.clone(),
            state_machine_arn: arn.to_owned(),
            approval: true,
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        })
    }
}

#[async_trait]
impl Tool for StepFunctionsStartExecution {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    fn requires_approval(&self) -> bool {
        self.approval
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: StartExecutionInput = parse_args(args)?;
        let mut body = json!({
            "stateMachineArn": self.state_machine_arn,
            "input": data_text("input", &input.input)?,
        });
        if let Some(name) = input.name.as_deref().map(str::trim).filter(|n| !n.is_empty()) {
            let valid = name.len() <= 80
                && name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'));
            if !valid {
                return Err(Error::InvalidInput(
                    "the execution name must be 1 to 80 letters, digits, `-` or `_`".into(),
                ));
            }
            if let Some(object) = body.as_object_mut() {
                object.insert("name".into(), json!(name));
            }
        }
        let reply = self.client.call(true, "StartExecution", &body).await?;
        Ok(limit_chars(to_json(&reply)?, self.max_output_chars))
    }
}

// ----------------------------------------------------- describe execution --

/// Arguments of [`StepFunctionsDescribeExecution`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DescribeExecutionInput {
    /// The ARN of the execution.
    pub execution_arn: String,
}

/// Describes an execution (status, input, output, error, dates) and
/// returns the reply as JSON.
#[derive(Clone)]
pub struct StepFunctionsDescribeExecution {
    definition: ToolDefinition,
    client: StepFunctionsClient,
    max_output_chars: usize,
}

tool_setters!(StepFunctionsDescribeExecution);

impl fmt::Debug for StepFunctionsDescribeExecution {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StepFunctionsDescribeExecution")
            .field("name", &self.definition.name)
            .finish_non_exhaustive()
    }
}

impl StepFunctionsDescribeExecution {
    /// The tool `describe-execution-aws-sfn`.
    pub fn new(client: &StepFunctionsClient) -> Self {
        let description = "This tool should be used for describing an AWS Step Functions \
             execution. Input should be the execution ARN. Returns the status, input, output \
             and error of the execution.";
        Self {
            definition: definition::<DescribeExecutionInput>(
                "describe-execution-aws-sfn",
                description,
            ),
            client: client.clone(),
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        }
    }
}

#[async_trait]
impl Tool for StepFunctionsDescribeExecution {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: DescribeExecutionInput = parse_args(args)?;
        let arn = checked("execution ARN", &input.execution_arn, MAX_ARN_BYTES)?;
        let reply =
            self.client.call(false, "DescribeExecution", &json!({"executionArn": arn})).await?;
        Ok(limit_chars(to_json(&reply)?, self.max_output_chars))
    }
}

// ------------------------------------------------------ send task success --

/// Arguments of [`StepFunctionsSendTaskSuccess`].
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SendTaskSuccessInput {
    /// The task token the waiting state received.
    pub task_token: String,
    /// The JSON output of the task.
    #[serde(default)]
    pub output: Value,
}

/// Reports that a task waiting for a callback succeeded, with its output.
/// Requires approval by default.
#[derive(Clone)]
pub struct StepFunctionsSendTaskSuccess {
    definition: ToolDefinition,
    client: StepFunctionsClient,
    approval: bool,
    max_output_chars: usize,
}

tool_setters!(StepFunctionsSendTaskSuccess);
approval_setter!(StepFunctionsSendTaskSuccess);

impl fmt::Debug for StepFunctionsSendTaskSuccess {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StepFunctionsSendTaskSuccess")
            .field("name", &self.definition.name)
            .field("approval", &self.approval)
            .finish_non_exhaustive()
    }
}

impl StepFunctionsSendTaskSuccess {
    /// The tool `send-task-success-aws-sfn`.
    pub fn new(client: &StepFunctionsClient) -> Self {
        let description = "This tool should be used for sending task success to an AWS Step \
             Functions state machine. Input should be the task token and the JSON output.";
        Self {
            definition: definition::<SendTaskSuccessInput>(
                "send-task-success-aws-sfn",
                description,
            ),
            client: client.clone(),
            approval: true,
            max_output_chars: DEFAULT_MAX_OUTPUT_CHARS,
        }
    }
}

#[async_trait]
impl Tool for StepFunctionsSendTaskSuccess {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    fn requires_approval(&self) -> bool {
        self.approval
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: SendTaskSuccessInput = parse_args(args)?;
        let token = checked("task token", &input.task_token, MAX_TASK_TOKEN_BYTES)?;
        let body = json!({"taskToken": token, "output": data_text("output", &input.output)?});
        self.client.call(true, "SendTaskSuccess", &body).await?;
        Ok(limit_chars("Task success sent.".into(), self.max_output_chars))
    }
}

//! A tool that runs shell commands in a sandbox, like
//! `DatabricksSandboxTool` of Python's `databricks-langchain`.

use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Error, Result};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use crate::client::{ExecuteCommandStatus, WorkspaceClient};
use crate::sandbox::{SHELL, SHELL_ARG};

/// Name of the tool.
pub const TOOL_NAME: &str = "databricks_sandbox";

const DESCRIPTION: &str = "Run a shell command inside an isolated Databricks sandbox and return \
                           its combined stdout and stderr. Use this to execute code, scripts, or \
                           shell commands (for example `python3 script.py`) in a fresh \
                           environment.";

/// Arguments of the tool.
#[derive(Debug, Deserialize, JsonSchema)]
pub struct DatabricksSandboxToolInput {
    /// The shell command to run in the Databricks sandbox.
    pub command: String,
}

/// Runs a shell command in an existing, running sandbox and returns its
/// output, with notes for truncation, a failed status and a nonzero exit
/// code, as in Python.
#[derive(Clone)]
pub struct DatabricksSandboxTool {
    definition: ToolDefinition,
    client: WorkspaceClient,
    sandbox_name: String,
    timeout: Option<Duration>,
}

impl fmt::Debug for DatabricksSandboxTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DatabricksSandboxTool")
            .field("sandbox_name", &self.sandbox_name)
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

impl DatabricksSandboxTool {
    /// A tool for the sandbox `sandbox_name` (`sandboxes/{id}`), with an
    /// optional time limit per command.
    pub fn new(
        client: WorkspaceClient,
        sandbox_name: String,
        timeout: Option<Duration>,
    ) -> Result<Self> {
        let definition = ToolDefinition::of::<DatabricksSandboxToolInput>(TOOL_NAME, DESCRIPTION)?;
        Ok(Self { definition, client, sandbox_name, timeout })
    }

    /// The sandbox.
    pub fn sandbox_name(&self) -> &str {
        &self.sandbox_name
    }
}

#[async_trait]
impl Tool for DatabricksSandboxTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input: DatabricksSandboxToolInput = serde_json::from_value(args)
            .map_err(|e| Error::InvalidInput(format!("arguments do not match the schema: {e}")))?;
        let args = [SHELL_ARG.to_owned(), input.command];
        let timeout = self.timeout.map(|t| Duration::from_secs(t.as_secs()));
        let response = self
            .client
            .execute_command_sync(&self.sandbox_name, SHELL, &args, None, timeout)
            .await?;
        let mut output = format!(
            "{}{}",
            response.stdout.as_deref().unwrap_or_default(),
            response.stderr.as_deref().unwrap_or_default()
        );
        if response.truncated == Some(true) {
            output.push_str("\n[output truncated]");
        }
        if response.status != Some(ExecuteCommandStatus::Completed) {
            let status = response.status.map_or_else(|| "None".to_owned(), |s| s.to_string());
            output.push_str(&format!("\n[status: {status}]"));
        }
        if let Some(code) = response.exit_code.filter(|code| *code != 0) {
            output.push_str(&format!("\n[exit code: {code}]"));
        }
        Ok(output)
    }
}

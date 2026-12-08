//! Tool trait and description.

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::{ToolCommand, ToolRuntime};
use crate::utils::plain_schema;
use crate::{Error, Result};

/// What the model is told about a tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDefinition {
    /// 1 to 64 characters: ASCII letters, digits, `_`, `-`.
    pub name: String,
    /// What it does and when to use it.
    pub description: String,
    /// JSON Schema of the arguments; must describe an object.
    pub parameters: Value,
}

impl ToolDefinition {
    /// Describes a tool whose arguments have the type `A`.
    pub fn of<A: JsonSchema>(
        name: impl Into<String>,
        description: impl Into<String>,
    ) -> Result<Self> {
        let definition = Self {
            name: name.into(),
            description: description.into(),
            parameters: plain_schema::<A>(),
        };
        definition.validate()?;
        Ok(definition)
    }

    /// Checks the name and the top-level schema type.
    pub fn validate(&self) -> Result<()> {
        let valid_name = (1..=64).contains(&self.name.len())
            && self.name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
        if !valid_name {
            return Err(Error::InvalidInput(format!("invalid tool name `{}`", self.name)));
        }
        if self.parameters.get("type").and_then(Value::as_str) != Some("object") {
            return Err(Error::InvalidInput(format!(
                "parameters of tool `{}` must be an object schema",
                self.name
            )));
        }
        Ok(())
    }
}

/// How a tool's function answers, LangChain's `response_format`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ToolResponseFormat {
    /// The answer is the content shown to the model.
    #[default]
    Content,
    /// The answer is the content and an artifact kept in the
    /// [`ToolMessage`](crate::ToolMessage) but not shown to the model.
    ContentAndArtifact,
}

/// An action the model can request.
///
/// Besides running, a tool describes itself like LangChain's `BaseTool`:
/// [`tags`](Self::tags) and [`metadata`](Self::metadata) go into the events of
/// its runs (`on_tool_start` and the rest), [`return_direct`](Self::return_direct)
/// ends an agent's run with its answer, [`response_format`](Self::response_format)
/// says whether it answers with an artifact, and [`extras`](Self::extras)
/// holds provider-specific settings that chat models put into the tool's
/// definition (for example Anthropic's `cache_control` or `defer_loading`).
#[async_trait]
pub trait Tool: Send + Sync {
    /// Description sent to the model.
    fn definition(&self) -> &ToolDefinition;

    /// Whether a person or policy must approve each call first.
    fn requires_approval(&self) -> bool {
        false
    }

    /// Runs the tool. Implementations must validate `args`.
    ///
    /// Only the text of [`Error::Tool`] and [`Error::InvalidInput`] reaches the
    /// model; other errors are replaced by a generic message.
    async fn call(&self, args: Value) -> Result<String>;

    /// Whether the agent ends its run once this tool answered, with the
    /// tool's answer as the last message, LangChain's `return_direct`. The
    /// run ends only when every call of the reply was to such a tool.
    fn return_direct(&self) -> bool {
        false
    }

    /// Tags of the tool's runs, LangChain's `BaseTool.tags`. They are added
    /// to the tags of the events of each call, such as `on_tool_start`.
    fn tags(&self) -> &[String] {
        &[]
    }

    /// Metadata of the tool's runs, LangChain's `BaseTool.metadata`. It is
    /// added to the metadata of the events of each call, such as
    /// `on_tool_start`.
    fn metadata(&self) -> Option<&Map<String, Value>> {
        None
    }

    /// Whether the tool answers with content alone or with content and an
    /// artifact, LangChain's `response_format`. It only describes the tool:
    /// the artifact itself travels in the [`ToolCommand`].
    fn response_format(&self) -> ToolResponseFormat {
        ToolResponseFormat::Content
    }

    /// Provider-specific settings of the tool, LangChain's `BaseTool.extras`.
    /// Agents pass them with the definition in
    /// [`ChatRequest::tool_extras`](crate::ChatRequest::tool_extras), and each
    /// chat model sends the keys its LangChain integration sends, such as
    /// `cache_control`, `defer_loading`, `input_examples`,
    /// `eager_input_streaming`, and `allowed_callers` for Anthropic.
    fn extras(&self) -> Option<&Map<String, Value>> {
        None
    }

    /// Runs the tool with access to the run that calls it, and may change
    /// that run's state; see [`ToolCommand`]. Graph nodes and agents call
    /// this; by default it calls [`call`](Self::call).
    ///
    /// Override it for a tool that reads the state, the run's context, or
    /// the store, or that updates the state; [`call`](Self::call) then
    /// usually runs it with [`ToolRuntime::default`].
    async fn call_with_runtime(&self, args: Value, runtime: ToolRuntime) -> Result<ToolCommand> {
        let _ = runtime;
        self.call(args).await.map(ToolCommand::from)
    }
}

//! Tool trait and description.

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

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

/// An action the model can request.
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
}

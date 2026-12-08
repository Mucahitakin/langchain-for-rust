//! Provider-neutral request.

use std::collections::BTreeMap;

use crate::messages::Message;
use crate::tools::ToolDefinition;
use crate::utils::OutputSchema;

/// Whether and which tool the model must call.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ToolChoice {
    /// The model decides.
    Auto,
    /// No tool may be called.
    None,
    /// Some tool must be called.
    Required,
    /// This tool must be called.
    Tool(String),
}

/// Everything a model needs to answer once.
#[derive(Debug, Clone, Default)]
pub struct ChatRequest {
    /// Conversation so far.
    pub messages: Vec<Message>,
    /// Tools the model may call.
    pub tools: Vec<ToolDefinition>,
    /// Tool choice; `None` leaves the provider default.
    pub tool_choice: Option<ToolChoice>,
    /// Constrains the answer to a schema.
    pub output_schema: Option<OutputSchema>,
    /// Output token cap; `None` leaves the provider default.
    pub max_tokens: Option<u32>,
    /// Sampling temperature. Providers without it return an error.
    pub temperature: Option<f32>,
    /// Sequences that end generation.
    pub stop: Vec<String>,
    /// Provider-specific settings, keyed by the name
    /// [`ChatModel::provider`](super::ChatModel::provider) returns. A provider
    /// reads only its own entry, which should be a JSON object; each provider
    /// crate documents the keys it understands and ignores the rest.
    pub provider_options: serde_json::Map<String, serde_json::Value>,
    /// Provider-specific settings of tools, by tool name: the
    /// [`extras`](crate::Tool::extras) of each tool that has any, LangChain's
    /// `BaseTool.extras`. Each provider sends the keys its LangChain
    /// integration sends and ignores the rest; see the provider crates.
    pub tool_extras: BTreeMap<String, serde_json::Map<String, serde_json::Value>>,
}

impl ChatRequest {
    /// Creates a request from messages.
    pub fn new(messages: Vec<Message>) -> Self {
        Self { messages, ..Self::default() }
    }

    /// Sets the tools.
    #[must_use]
    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = tools;
        self
    }

    /// Sets the provider-specific settings of tools; see
    /// [`tool_extras`](Self::tool_extras).
    #[must_use]
    pub fn with_tool_extras(
        mut self,
        extras: BTreeMap<String, serde_json::Map<String, serde_json::Value>>,
    ) -> Self {
        self.tool_extras = extras;
        self
    }

    /// The provider-specific settings of the tool `name`, if it has any.
    pub fn extras_of(&self, name: &str) -> Option<&serde_json::Map<String, serde_json::Value>> {
        self.tool_extras.get(name)
    }

    /// Sets the tool choice.
    #[must_use]
    pub fn with_tool_choice(mut self, choice: ToolChoice) -> Self {
        self.tool_choice = Some(choice);
        self
    }

    /// Constrains the answer to a schema.
    #[must_use]
    pub fn with_output_schema(mut self, schema: OutputSchema) -> Self {
        self.output_schema = Some(schema);
        self
    }

    /// Sets the output token cap.
    #[must_use]
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }
}

impl From<Vec<Message>> for ChatRequest {
    fn from(messages: Vec<Message>) -> Self {
        Self::new(messages)
    }
}

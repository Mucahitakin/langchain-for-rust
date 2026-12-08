//! Named fields in a JSON code block. Python's
//! `langchain.output_parsers.structured`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::BaseOutputParser;
use super::format_instructions::{
    STRUCTURED_FORMAT_INSTRUCTIONS, STRUCTURED_FORMAT_SIMPLE_INSTRUCTIONS,
};
use super::json::parse_and_check_json_markdown;
use crate::Result;

/// One field the reply must contain. Python's `ResponseSchema`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResponseSchema {
    /// Key in the JSON object.
    pub name: String,
    /// What the value means, shown to the model.
    pub description: String,
    /// Type shown to the model; Python's default is `string`.
    #[serde(rename = "type", default = "default_type")]
    pub kind: String,
}

fn default_type() -> String {
    "string".into()
}

impl ResponseSchema {
    /// A `string` field.
    pub fn new(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self { name: name.into(), description: description.into(), kind: default_type() }
    }

    /// Sets the type shown to the model, such as `int` or `List[string]`.
    #[must_use]
    pub fn with_type(mut self, kind: impl Into<String>) -> Self {
        self.kind = kind.into();
        self
    }
}

/// Parses a JSON object, usually in a ```` ```json ```` block, and checks
/// that every schema's key is present. Python's `StructuredOutputParser`.
#[derive(Debug, Clone)]
pub struct StructuredOutputParser {
    response_schemas: Vec<ResponseSchema>,
}

impl StructuredOutputParser {
    /// Python's `StructuredOutputParser.from_response_schemas`.
    pub fn from_response_schemas(
        response_schemas: impl IntoIterator<Item = ResponseSchema>,
    ) -> Self {
        Self { response_schemas: response_schemas.into_iter().collect() }
    }

    /// The fields.
    pub fn response_schemas(&self) -> &[ResponseSchema] {
        &self.response_schemas
    }

    /// Python's `get_format_instructions(only_json=...)`: with `only_json`
    /// just the code block.
    pub fn format_instructions_with(&self, only_json: bool) -> String {
        let lines: Vec<String> = self
            .response_schemas
            .iter()
            .map(|s| format!("\t\"{}\": {}  // {}", s.name, s.kind, s.description))
            .collect();
        let template = if only_json {
            STRUCTURED_FORMAT_SIMPLE_INSTRUCTIONS
        } else {
            STRUCTURED_FORMAT_INSTRUCTIONS
        };
        template.replace("{format}", &lines.join("\n"))
    }
}

impl BaseOutputParser for StructuredOutputParser {
    type Output = Map<String, Value>;

    fn parse(&self, text: &str) -> Result<Map<String, Value>> {
        let keys: Vec<&str> = self.response_schemas.iter().map(|s| s.name.as_str()).collect();
        parse_and_check_json_markdown(text, &keys)
    }

    fn format_instructions(&self) -> Result<String> {
        Ok(self.format_instructions_with(false))
    }
}

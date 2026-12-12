//! Tool-call parsers. Python's `langchain_core.output_parsers.openai_tools`.

use std::sync::Arc;

use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use super::BaseOutputParser;
use super::base::short_type_name;
use super::refusal::raise_if_refused;
use crate::messages::AiMessage;
use crate::utils::python::str_value;
use crate::{Error, Result};

const CHAT_ONLY: &str = "This output parser can only be used with a chat generation.";

/// Python's tool call dicts after `tc["type"] = tc.pop("name")`.
fn tool_call_dicts(message: &AiMessage, return_id: bool) -> Vec<Map<String, Value>> {
    message
        .tool_calls()
        .map(|call| {
            let mut dict = Map::new();
            dict.insert("args".into(), call.args.clone());
            if return_id {
                dict.insert("id".into(), Value::String(call.id.clone()));
            }
            dict.insert("type".into(), Value::String(call.name.clone()));
            dict
        })
        .collect()
}

/// Returns a reply's tool calls as `{"args": ..., "type": name}` objects
/// (with `"id"` when asked). Python's `JsonOutputToolsParser`.
///
/// The result is a JSON array, or with `first_tool_only` the first call or
/// `null`. A reply without tool calls gives `[]` even with `first_tool_only`,
/// as in Python.
#[derive(Debug, Clone, Copy, Default)]
pub struct JsonOutputToolsParser {
    /// Python's `strict`; tool arguments arrive parsed, so it has no effect.
    pub strict: bool,
    /// Keep each call's identifier under `"id"`.
    pub return_id: bool,
    /// Return only the first call.
    pub first_tool_only: bool,
}

impl JsonOutputToolsParser {
    /// Creates a parser returning every call without identifiers.
    pub fn new() -> Self {
        Self::default()
    }
}

impl BaseOutputParser for JsonOutputToolsParser {
    type Output = Value;

    fn parse(&self, _text: &str) -> Result<Value> {
        Err(Error::Parse(CHAT_ONLY.into()))
    }

    fn parse_message(&self, message: &AiMessage) -> Result<Value> {
        raise_if_refused(message)?;
        let calls = tool_call_dicts(message, self.return_id);
        if calls.is_empty() {
            return Ok(Value::Array(Vec::new()));
        }
        if self.first_tool_only {
            return Ok(calls.into_iter().next().map_or(Value::Null, Value::Object));
        }
        Ok(Value::Array(calls.into_iter().map(Value::Object).collect()))
    }
}

/// Returns the arguments of the calls to one tool. Python's
/// `JsonOutputKeyToolsParser`.
///
/// Without `return_id` the result holds only the arguments; with it, the
/// whole `{"args", "id", "type"}` objects. With `first_tool_only` it is the
/// first matching call or `null`.
#[derive(Debug, Clone, Default)]
pub struct JsonOutputKeyToolsParser {
    /// The tool name to keep.
    pub key_name: String,
    /// Keep each call's identifier.
    pub return_id: bool,
    /// Return only the first matching call.
    pub first_tool_only: bool,
}

impl JsonOutputKeyToolsParser {
    /// Creates a parser for calls to `key_name`.
    pub fn new(key_name: impl Into<String>) -> Self {
        Self { key_name: key_name.into(), ..Self::default() }
    }
}

impl BaseOutputParser for JsonOutputKeyToolsParser {
    type Output = Value;

    fn parse(&self, _text: &str) -> Result<Value> {
        Err(Error::Parse(CHAT_ONLY.into()))
    }

    fn parse_message(&self, message: &AiMessage) -> Result<Value> {
        raise_if_refused(message)?;
        let calls = tool_call_dicts(message, self.return_id);
        if calls.is_empty() {
            return Ok(if self.first_tool_only { Value::Null } else { Value::Array(Vec::new()) });
        }
        let mut matching = calls.into_iter().filter(|call| {
            call.get("type").and_then(Value::as_str) == Some(self.key_name.as_str())
        });
        if self.first_tool_only {
            return Ok(match matching.next() {
                None => Value::Null,
                Some(call) if self.return_id => Value::Object(call),
                Some(mut call) => call.remove("args").unwrap_or(Value::Null),
            });
        }
        Ok(Value::Array(
            matching
                .map(|mut call| {
                    if self.return_id {
                        Value::Object(call)
                    } else {
                        call.remove("args").unwrap_or(Value::Null)
                    }
                })
                .collect(),
        ))
    }
}

type Builder<T> = Arc<dyn Fn(Value) -> Result<T> + Send + Sync>;

/// Deserializes tool calls into Rust values, one type per tool. Python's
/// `PydanticToolsParser`.
///
/// Register each tool with [`tool`](Self::tool) (named after its type, as
/// Python uses the class name) or [`named_tool`](Self::named_tool). The
/// output is a list; with `first_tool_only` it holds at most one value (Python
/// returns the value or `None` instead). A call to an unknown tool, arguments
/// that are not an object, or arguments that do not deserialize fail with
/// [`Error::InvalidInput`], as Python raises `KeyError`, `ValueError`, or
/// `ValidationError`.
pub struct PydanticToolsParser<T> {
    tools: Vec<(String, Builder<T>)>,
    /// Return only the first call.
    pub first_tool_only: bool,
}

impl<T> Clone for PydanticToolsParser<T> {
    fn clone(&self) -> Self {
        Self { tools: self.tools.clone(), first_tool_only: self.first_tool_only }
    }
}

impl<T> std::fmt::Debug for PydanticToolsParser<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let names: Vec<&str> = self.tools.iter().map(|(name, _)| name.as_str()).collect();
        f.debug_struct("PydanticToolsParser")
            .field("tools", &names)
            .field("first_tool_only", &self.first_tool_only)
            .finish()
    }
}

impl<T> Default for PydanticToolsParser<T> {
    fn default() -> Self {
        Self { tools: Vec::new(), first_tool_only: false }
    }
}

impl<T: 'static> PydanticToolsParser<T> {
    /// Creates a parser without tools.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a tool named after the type `U`.
    #[must_use]
    pub fn tool<U: DeserializeOwned + Into<T> + 'static>(self) -> Self {
        self.named_tool::<U>(short_type_name::<U>())
    }

    /// Adds a tool with an explicit name.
    #[must_use]
    pub fn named_tool<U: DeserializeOwned + Into<T> + 'static>(
        mut self,
        name: impl Into<String>,
    ) -> Self {
        let build: Builder<T> = Arc::new(|args| {
            crate::utils::python::from_value::<U>(args)
                .map(Into::into)
                .map_err(|e| Error::InvalidInput(e.to_string()))
        });
        self.tools.push((name.into(), build));
        self
    }

    /// Returns at most the first call.
    #[must_use]
    pub fn with_first_tool_only(mut self, first_tool_only: bool) -> Self {
        self.first_tool_only = first_tool_only;
        self
    }
}

impl<T: Send + 'static> BaseOutputParser for PydanticToolsParser<T> {
    type Output = Vec<T>;

    fn parse(&self, _text: &str) -> Result<Vec<T>> {
        Err(Error::Parse(CHAT_ONLY.into()))
    }

    fn parse_message(&self, message: &AiMessage) -> Result<Vec<T>> {
        raise_if_refused(message)?;
        let mut calls = tool_call_dicts(message, false);
        if self.first_tool_only {
            calls.truncate(1);
        }
        let mut out = Vec::with_capacity(calls.len());
        for mut call in calls {
            let name = call.get("type").and_then(Value::as_str).unwrap_or_default().to_owned();
            let args = call.remove("args").unwrap_or(Value::Null);
            if !args.is_object() {
                return Err(Error::InvalidInput(format!(
                    "Tool arguments must be specified as a dict, received: {}",
                    str_value(&args)
                )));
            }
            let Some((_, build)) = self.tools.iter().find(|(tool, _)| *tool == name) else {
                return Err(Error::InvalidInput(format!("'{name}'")));
            };
            out.push(build(args)?);
        }
        Ok(out)
    }
}

//! JSON and JSON Lines files.

use langchain_core::Document;
use serde_json::Value;

use crate::{DocumentLoader, Error, Input, Limits, Result};

/// Loads JSON or JSON Lines.
///
/// A [JSON pointer](https://www.rfc-editor.org/rfc/rfc6901) (`""` for the root, `/items`,
/// `/data/0/rows`) selects a value. An array yields one document per element; anything else
/// yields one document. The content is the value at [`with_content_pointer`]
/// (relative to each element), or the whole element; strings are used as they are and other
/// values are serialised as compact JSON. A missing pointer target is an error.
///
/// In JSON Lines mode each non-blank line is parsed separately and the pointer applies to
/// each line.
///
/// Metadata: `source`, `seq_num` (1-based, counted across the whole input, as in LangChain)
/// and any fields added with [`with_metadata_field`](Self::with_metadata_field).
///
/// Nesting is limited by `serde_json`'s recursion limit (128 levels), so deeply nested input
/// fails with a parse error instead of overflowing the stack.
///
/// [`with_content_pointer`]: Self::with_content_pointer
#[derive(Debug, Clone)]
pub struct JsonLoader {
    input: Input,
    pointer: String,
    content_pointer: Option<String>,
    metadata_fields: Vec<(String, String)>,
    json_lines: bool,
    limits: Limits,
}

impl JsonLoader {
    /// Reads from a file.
    pub fn new(path: impl Into<std::path::PathBuf>) -> Self {
        Self::from_input(Input::path(path))
    }

    /// Reads from a buffer. A `String` works too.
    pub fn from_bytes(data: impl Into<Vec<u8>>) -> Self {
        Self::from_input(Input::bytes(data))
    }

    /// Reads from any [`Input`].
    pub fn from_input(input: Input) -> Self {
        Self {
            input,
            pointer: String::new(),
            content_pointer: None,
            metadata_fields: Vec::new(),
            json_lines: false,
            limits: Limits::default(),
        }
    }

    /// Sets the `source` reported for a buffer. Ignored for paths.
    #[must_use]
    pub fn with_source_name(mut self, name: impl Into<String>) -> Self {
        self.input.rename(name.into());
        self
    }

    /// Selects the value to load, `""` (the root) by default.
    #[must_use]
    pub fn with_pointer(mut self, pointer: impl Into<String>) -> Self {
        self.pointer = pointer.into();
        self
    }

    /// Takes the content from this pointer inside each selected value, for example `/text`.
    #[must_use]
    pub fn with_content_pointer(mut self, pointer: impl Into<String>) -> Self {
        self.content_pointer = Some(pointer.into());
        self
    }

    /// Copies the value at `pointer` inside each selected value into metadata entry `name`.
    /// Missing values are skipped.
    #[must_use]
    pub fn with_metadata_field(
        mut self,
        name: impl Into<String>,
        pointer: impl Into<String>,
    ) -> Self {
        self.metadata_fields.push((name.into(), pointer.into()));
        self
    }

    /// Treats the input as JSON Lines: one JSON value per line.
    #[must_use]
    pub fn json_lines(mut self) -> Self {
        self.json_lines = true;
        self
    }

    /// Sets the limits.
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    fn parse_error(&self, message: String) -> Error {
        Error::Parse { format: "json", source_name: self.input.source_name(), message }
    }

    fn check_pointer(&self, pointer: &str) -> Result<()> {
        if pointer.is_empty() || pointer.starts_with('/') {
            Ok(())
        } else {
            Err(Error::Config(format!("JSON pointer {pointer:?} must be empty or start with '/'")))
        }
    }

    fn add_value(&self, value: Value, source: &str, documents: &mut Vec<Document>) -> Result<()> {
        let selected = take_pointer(value, &self.pointer)
            .ok_or_else(|| self.parse_error(format!("nothing at pointer {:?}", self.pointer)))?;
        match selected {
            Value::Array(items) => {
                for item in items {
                    self.add_item(&item, source, documents)?;
                }
                Ok(())
            }
            other => self.add_item(&other, source, documents),
        }
    }

    fn add_item(&self, item: &Value, source: &str, documents: &mut Vec<Document>) -> Result<()> {
        self.limits.check_documents(documents.len() + 1)?;
        let content_value = match &self.content_pointer {
            Some(pointer) => item.pointer(pointer).ok_or_else(|| {
                self.parse_error(format!(
                    "item {} has nothing at content pointer {pointer:?}",
                    documents.len() + 1
                ))
            })?,
            None => item,
        };
        let content = match content_value {
            Value::String(text) => text.clone(),
            other => other.to_string(),
        };
        let mut document = Document::new(content)
            .with_metadata("source", source)
            .with_metadata("seq_num", documents.len() + 1);
        for (name, pointer) in &self.metadata_fields {
            if let Some(value) = item.pointer(pointer) {
                document = document.with_metadata(name.clone(), value.clone());
            }
        }
        documents.push(document);
        Ok(())
    }
}

/// Like [`Value::pointer`] but moves the value out instead of borrowing it.
fn take_pointer(mut value: Value, pointer: &str) -> Option<Value> {
    if pointer.is_empty() {
        return Some(value);
    }
    value.pointer_mut(pointer).map(Value::take)
}

impl DocumentLoader for JsonLoader {
    fn load(&self) -> Result<Vec<Document>> {
        self.check_pointer(&self.pointer)?;
        if let Some(pointer) = &self.content_pointer {
            self.check_pointer(pointer)?;
        }
        for (_, pointer) in &self.metadata_fields {
            self.check_pointer(pointer)?;
        }
        let data = self.input.read(self.limits.max_bytes)?;
        let source = self.input.source_name();
        let mut documents = Vec::new();
        if self.json_lines {
            for (index, line) in data.split(|b| *b == b'\n').enumerate() {
                if line.iter().all(u8::is_ascii_whitespace) {
                    continue;
                }
                let value: Value = serde_json::from_slice(line)
                    .map_err(|e| self.parse_error(format!("line {}: {e}", index + 1)))?;
                self.add_value(value, &source, &mut documents)?;
            }
        } else {
            let value: Value =
                serde_json::from_slice(&data).map_err(|e| self.parse_error(e.to_string()))?;
            self.add_value(value, &source, &mut documents)?;
        }
        Ok(documents)
    }
}

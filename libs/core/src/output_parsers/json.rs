//! JSON parser.

use std::marker::PhantomData;

use schemars::JsonSchema;
use serde::de::DeserializeOwned;

use crate::messages::AiMessage;
use crate::runnables::Runnable;
use crate::utils::plain_schema;
use crate::{Error, Result};

/// Finds JSON in a reply and deserializes it into `T`.
///
/// Accepts bare JSON, a fenced code block, or JSON surrounded by prose.
/// Prefer [`StructuredModel`](crate::language_models::StructuredModel) when the
/// provider supports schemas.
#[derive(Debug, Clone)]
pub struct JsonOutputParser<T>(PhantomData<fn() -> T>);

impl<T> Default for JsonOutputParser<T> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<T: DeserializeOwned> JsonOutputParser<T> {
    /// Creates a parser.
    pub fn new() -> Self {
        Self::default()
    }

    /// Text to add to the prompt, including the schema of `T`.
    pub fn format_instructions(&self) -> String
    where
        T: JsonSchema,
    {
        format!("Reply with JSON only, matching this JSON Schema:\n{}", plain_schema::<T>())
    }

    /// Parses text.
    pub fn parse(&self, text: &str) -> Result<T> {
        let text = text.trim();
        let candidate = if text.starts_with(['{', '[']) { text } else { embedded(text) };
        // Reads one value and ignores whatever follows it.
        serde_json::Deserializer::from_str(candidate)
            .into_iter::<T>()
            .next()
            .unwrap_or_else(|| serde_json::from_str(candidate))
            .map_err(|e| Error::Parse(e.to_string()))
    }
}

fn embedded(text: &str) -> &str {
    let inside_fence = text.split_once("```").map(|(_, rest)| {
        let rest = rest.strip_prefix("json").or(rest.strip_prefix("JSON")).unwrap_or(rest);
        rest.trim_start()
    });
    if let Some(body) = inside_fence.filter(|b| b.starts_with(['{', '['])) {
        return body;
    }
    text.find(['{', '[']).map_or(text, |at| &text[at..])
}

impl<T: DeserializeOwned + Send> Runnable for JsonOutputParser<T> {
    type Input = AiMessage;
    type Output = T;

    async fn invoke(&self, input: AiMessage) -> Result<T> {
        self.parse(&input.text())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(serde::Deserialize, PartialEq, Debug)]
    struct Point {
        x: i32,
    }

    #[test]
    fn finds_json_in_common_shapes() {
        for text in [
            "{\"x\": 1}",
            "```json\n{\"x\": 1}\n```",
            "Sure [as asked]:\n```\n{\"x\": 1}\n```\nDone.",
            "The answer is {\"x\": 1}. Enjoy!",
        ] {
            assert_eq!(JsonOutputParser::<Point>::new().parse(text).unwrap(), Point { x: 1 });
        }
        assert_eq!(JsonOutputParser::<i32>::new().parse("42").unwrap(), 42);
    }

    #[test]
    fn rejects_bad_input_including_deep_nesting() {
        for text in ["", "no json", "{\"x\": \"a\"}", "{\"x\": 1", &"[".repeat(1_000_000)] {
            assert!(JsonOutputParser::<Point>::new().parse(text).is_err());
        }
        let deep = "[".repeat(1_000_000);
        assert!(JsonOutputParser::<serde_json::Value>::new().parse(&deep).is_err());
    }
}

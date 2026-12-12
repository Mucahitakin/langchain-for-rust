//! Typed JSON parser.

use std::marker::PhantomData;

use futures::stream::BoxStream;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::Value;

use super::base::short_type_name;
use super::format_instructions::JSON_FORMAT_INSTRUCTIONS;
use super::json::{JsonOutputParser, cumulative_transform, reduced_schema_text};
use super::{BaseOutputParser, BaseTransformOutputParser};
use crate::utils::python::json_dumps;
use crate::{Error, Result};

/// Parses a reply as JSON and deserializes it into `T`, showing the JSON
/// Schema of `T` in the format instructions. Python's `PydanticOutputParser`,
/// with serde and schemars in place of Pydantic.
///
/// The JSON is read as [`JsonOutputParser`] reads it. The schema comes from
/// schemars, so it differs from Pydantic's in details: properties have no
/// generated `title`, and keys are sorted.
#[derive(Debug)]
pub struct PydanticOutputParser<T> {
    output: PhantomData<fn() -> T>,
}

impl<T> Clone for PydanticOutputParser<T> {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl<T> Default for PydanticOutputParser<T> {
    fn default() -> Self {
        Self { output: PhantomData }
    }
}

impl<T: DeserializeOwned + JsonSchema> PydanticOutputParser<T> {
    /// Creates a parser.
    pub fn new() -> Self {
        Self::default()
    }
}

fn validate<T: DeserializeOwned>(value: Value) -> Result<T> {
    crate::utils::python::from_value::<T>(value.clone()).map_err(|e| {
        Error::Parse(format!(
            "Failed to parse {} from completion {}. Got: {e}",
            short_type_name::<T>(),
            json_dumps(&value)
        ))
    })
}

impl<T: DeserializeOwned + JsonSchema + Send> BaseOutputParser for PydanticOutputParser<T> {
    type Output = T;

    fn parse(&self, text: &str) -> Result<T> {
        validate(JsonOutputParser::<Value>::new().parse(text)?)
    }

    /// Fails with [`Error::ModelRefusal`] when the model refused (see
    /// [`raise_if_refused`](super::raise_if_refused)), then parses the text.
    fn parse_message(&self, message: &crate::messages::AiMessage) -> Result<T> {
        super::refusal::raise_if_refused(message)?;
        self.parse(&message.text())
    }

    fn format_instructions(&self) -> Result<String> {
        Ok(JSON_FORMAT_INSTRUCTIONS.replace("{schema}", &reduced_schema_text::<T>()))
    }
}

impl<T: DeserializeOwned + JsonSchema + Send + 'static> BaseTransformOutputParser
    for PydanticOutputParser<T>
{
    /// Each partial document that already deserializes into `T`.
    type Chunk = T;

    fn transform(
        &self,
        input: BoxStream<'static, Result<String>>,
    ) -> BoxStream<'static, Result<T>> {
        cumulative_transform(input, |value| serde_json::from_value(value.clone()).ok())
    }
}

//! Several parsers over one reply. Python's
//! `langchain.output_parsers.combining`.

use std::any::TypeId;

use serde::Serialize;
use serde_json::{Map, Value};

use super::BaseOutputParser;
use crate::{Error, Result};

trait DictParser: Send + Sync {
    fn parse_dict(&self, text: &str) -> Result<Map<String, Value>>;
    fn instructions(&self) -> Result<String>;
}

impl<P> DictParser for P
where
    P: BaseOutputParser,
    P::Output: Serialize,
{
    fn parse_dict(&self, text: &str) -> Result<Map<String, Value>> {
        let value = serde_json::to_value(self.parse(text)?)
            .map_err(|e| Error::InvalidInput(format!("parser output is not a dict: {e}")))?;
        match value {
            Value::Object(map) => Ok(map),
            _ => Err(Error::InvalidInput("parser output is not a dict".into())),
        }
    }

    fn instructions(&self) -> Result<String> {
        self.format_instructions()
    }
}

/// Runs one parser per output, with outputs separated by a blank line, and
/// merges their dictionaries. Python's `CombiningOutputParser`.
///
/// Every parser must return something that serializes to a JSON object.
pub struct CombiningOutputParser {
    parsers: Vec<Box<dyn DictParser>>,
}

impl std::fmt::Debug for CombiningOutputParser {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CombiningOutputParser").field("parsers", &self.parsers.len()).finish()
    }
}

fn boxed<P>(parser: P) -> Result<Box<dyn DictParser>>
where
    P: BaseOutputParser + 'static,
    P::Output: Serialize,
{
    if TypeId::of::<P>() == TypeId::of::<CombiningOutputParser>() {
        return Err(Error::InvalidInput("Cannot nest combining parsers".into()));
    }
    Ok(Box::new(parser))
}

impl CombiningOutputParser {
    /// Combines two parsers; Python requires at least two.
    pub fn new<A, B>(first: A, second: B) -> Result<Self>
    where
        A: BaseOutputParser + 'static,
        A::Output: Serialize,
        B: BaseOutputParser + 'static,
        B::Output: Serialize,
    {
        Ok(Self { parsers: vec![boxed(first)?, boxed(second)?] })
    }

    /// Adds a parser for the next output.
    pub fn with_parser<P>(mut self, parser: P) -> Result<Self>
    where
        P: BaseOutputParser + 'static,
        P::Output: Serialize,
    {
        self.parsers.push(boxed(parser)?);
        Ok(self)
    }
}

impl BaseOutputParser for CombiningOutputParser {
    type Output = Map<String, Value>;

    fn parse(&self, text: &str) -> Result<Map<String, Value>> {
        let mut output = Map::new();
        for (part, parser) in text.split("\n\n").zip(&self.parsers) {
            output.extend(parser.parse_dict(part.trim())?);
        }
        Ok(output)
    }

    fn format_instructions(&self) -> Result<String> {
        let mut parsers = self.parsers.iter();
        let first = match parsers.next() {
            Some(parser) => parser.instructions()?,
            None => String::new(),
        };
        let subsequent = parsers
            .map(|p| {
                p.instructions().map(|text| {
                    format!("Complete that output fully. Then produce another output, separated by two newline characters: {text}")
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(format!("For your first output: {first}\n{}", subsequent.join("\n")))
    }
}

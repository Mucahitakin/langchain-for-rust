//! List parser.

use crate::Result;
use crate::messages::AiMessage;
use crate::runnables::Runnable;

/// Splits a reply on commas and drops empty items.
#[derive(Debug, Clone, Copy, Default)]
pub struct CommaSeparatedListParser;

impl CommaSeparatedListParser {
    /// Text to add to the prompt.
    pub const FORMAT_INSTRUCTIONS: &str =
        "Reply with a list of comma separated values only, for example: foo, bar, baz";

    /// Parses text.
    pub fn parse(&self, text: &str) -> Vec<String> {
        text.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_owned).collect()
    }
}

impl Runnable for CommaSeparatedListParser {
    type Input = AiMessage;
    type Output = Vec<String>;

    async fn invoke(&self, input: AiMessage) -> Result<Vec<String>> {
        Ok(self.parse(&input.text()))
    }
}

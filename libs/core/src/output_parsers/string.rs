//! Text parser.

use futures::stream::BoxStream;

use super::{BaseOutputParser, BaseTransformOutputParser};
use crate::Result;

/// Returns the text of a reply. Python's `StrOutputParser`.
#[derive(Debug, Clone, Copy, Default)]
pub struct StrOutputParser;

impl BaseOutputParser for StrOutputParser {
    type Output = String;

    fn parse(&self, text: &str) -> Result<String> {
        Ok(text.to_owned())
    }
}

impl BaseTransformOutputParser for StrOutputParser {
    type Chunk = String;

    /// Passes text chunks through.
    fn transform(
        &self,
        input: BoxStream<'static, Result<String>>,
    ) -> BoxStream<'static, Result<String>> {
        input
    }
}

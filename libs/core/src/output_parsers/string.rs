//! Text parser.

use crate::Result;
use crate::messages::AiMessage;
use crate::runnables::Runnable;

/// Returns the text of a reply.
#[derive(Debug, Clone, Copy, Default)]
pub struct StrOutputParser;

impl Runnable for StrOutputParser {
    type Input = AiMessage;
    type Output = String;

    async fn invoke(&self, input: AiMessage) -> Result<String> {
        Ok(input.text())
    }
}

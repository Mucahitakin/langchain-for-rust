//! Python's `langchain.output_parsers.fix`.

use std::sync::Arc;

use langchain_core::language_models::{BaseLlm, ChatModel};
use langchain_core::messages::AiMessage;
use langchain_core::output_parsers::BaseOutputParser;
use langchain_core::prompts::{PromptArgs, PromptTemplate};
use langchain_core::runnables::{BoxRunnable, Runnable};
use langchain_core::{Error, Result};

use super::prompts::NAIVE_FIX;
use super::{chat_chain, exception_repr, llm_chain};

/// Parses with an inner parser and, when that fails with a parse error,
/// asks a model to fix the reply and tries again. Python's
/// `OutputFixingParser`.
///
/// The retry chain gets `instructions` (the inner parser's format
/// instructions), `completion` (the reply), and `error` (Python's `repr` of
/// the exception). When the parser has no format instructions, `instructions`
/// is left out, as in Python, so the default prompt fails. Only
/// [`Error::Parse`] (Python's `OutputParserException`) is retried, at most
/// `max_retries` times (1).
pub struct OutputFixingParser<P> {
    parser: P,
    retry_chain: BoxRunnable<PromptArgs, String>,
    max_retries: usize,
}

impl<P: std::fmt::Debug> std::fmt::Debug for OutputFixingParser<P> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OutputFixingParser")
            .field("parser", &self.parser)
            .field("max_retries", &self.max_retries)
            .finish_non_exhaustive()
    }
}

impl<P: BaseOutputParser> OutputFixingParser<P> {
    /// Uses `retry_chain`, which maps the prompt variables to fixed text.
    pub fn new(parser: P, retry_chain: BoxRunnable<PromptArgs, String>) -> Self {
        Self { parser, retry_chain, max_retries: 1 }
    }

    /// Fixes replies with a chat model and Python's `NAIVE_FIX_PROMPT`.
    /// Python's `OutputFixingParser.from_llm`.
    pub fn from_llm(model: Arc<dyn ChatModel>, parser: P) -> Result<Self> {
        Ok(Self::from_llm_with_prompt(model, parser, PromptTemplate::new(NAIVE_FIX)?))
    }

    /// Fixes replies with a chat model and another prompt.
    pub fn from_llm_with_prompt(
        model: Arc<dyn ChatModel>,
        parser: P,
        prompt: PromptTemplate,
    ) -> Self {
        Self::new(parser, chat_chain(model, prompt))
    }

    /// Fixes replies with a text LLM and Python's `NAIVE_FIX_PROMPT`.
    pub fn from_text_llm(llm: Arc<dyn BaseLlm>, parser: P) -> Result<Self> {
        Ok(Self::new(parser, llm_chain(llm, PromptTemplate::new(NAIVE_FIX)?)))
    }

    /// How many times to ask for a fix.
    #[must_use]
    pub fn with_max_retries(mut self, max_retries: usize) -> Self {
        self.max_retries = max_retries;
        self
    }

    /// The inner parser.
    pub fn parser(&self) -> &P {
        &self.parser
    }

    /// The inner parser's format instructions.
    pub fn format_instructions(&self) -> Result<String> {
        self.parser.format_instructions()
    }

    /// Parses `completion`, asking for fixes on parse errors.
    pub async fn parse(&self, completion: &str) -> Result<P::Output> {
        let mut completion = completion.to_owned();
        let mut retries = 0;
        loop {
            let error = match self.parser.parse(&completion) {
                Ok(output) => return Ok(output),
                Err(error @ Error::Parse(_)) => error,
                Err(error) => return Err(error),
            };
            if retries >= self.max_retries {
                return Err(error);
            }
            retries += 1;
            let error = exception_repr(&error);
            let args = match self.parser.format_instructions() {
                Ok(instructions) => PromptArgs::from([
                    ("instructions", instructions),
                    ("completion", completion),
                    ("error", error),
                ]),
                Err(_) => PromptArgs::from([("completion", completion), ("error", error)]),
            };
            completion = self.retry_chain.invoke(args).await?;
        }
    }
}

impl<P: BaseOutputParser> Runnable for OutputFixingParser<P> {
    type Input = AiMessage;
    type Output = P::Output;

    async fn invoke(&self, input: AiMessage) -> Result<P::Output> {
        self.parse(&input.text()).await
    }
}

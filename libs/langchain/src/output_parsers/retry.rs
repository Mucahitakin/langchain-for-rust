//! Python's `langchain.output_parsers.retry`.

use std::sync::Arc;

use langchain_core::language_models::{BaseLlm, ChatModel};
use langchain_core::output_parsers::BaseOutputParser;
use langchain_core::prompts::{PromptArgs, PromptTemplate, PromptValue};
use langchain_core::runnables::{BoxRunnable, Runnable};
use langchain_core::{Error, Result};

use super::prompts::{NAIVE_COMPLETION_RETRY, NAIVE_COMPLETION_RETRY_WITH_ERROR};
use super::{chat_chain, exception_repr, llm_chain};

const PROMPT_ONLY: &str = "This OutputParser can only be called by the `parse_with_prompt` method.";

/// Shared loop of the two retry parsers.
async fn parse_with_retries<P: BaseOutputParser>(
    parser: &P,
    retry_chain: &BoxRunnable<PromptArgs, String>,
    max_retries: usize,
    completion: &str,
    prompt_value: &PromptValue,
    with_error: bool,
) -> Result<P::Output> {
    let mut completion = completion.to_owned();
    let mut retries = 0;
    loop {
        let error = match parser.parse(&completion) {
            Ok(output) => return Ok(output),
            Err(error @ Error::Parse(_)) => error,
            Err(error) => return Err(error),
        };
        if retries >= max_retries {
            return Err(error);
        }
        retries += 1;
        let mut args =
            PromptArgs::from([("prompt", prompt_value.to_string()), ("completion", completion)]);
        if with_error {
            args = args.text("error", exception_repr(&error));
        }
        completion = retry_chain.invoke(args).await?;
    }
}

macro_rules! retry_parser {
    ($name:ident, $prompt:ident, $with_error:expr, $python:literal, $doc:literal) => {
        #[doc = $doc]
        ///
        /// Use [`parse_with_prompt`](Self::parse_with_prompt); like Python's,
        /// [`parse`](Self::parse) always fails because the prompt is needed.
        /// Only [`Error::Parse`] (Python's `OutputParserException`) is
        /// retried, at most `max_retries` times (1).
        pub struct $name<P> {
            parser: P,
            retry_chain: BoxRunnable<PromptArgs, String>,
            max_retries: usize,
        }

        impl<P: std::fmt::Debug> std::fmt::Debug for $name<P> {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct(stringify!($name))
                    .field("parser", &self.parser)
                    .field("max_retries", &self.max_retries)
                    .finish_non_exhaustive()
            }
        }

        impl<P: BaseOutputParser> $name<P> {
            /// Uses `retry_chain`, which maps the prompt variables to new text.
            pub fn new(parser: P, retry_chain: BoxRunnable<PromptArgs, String>) -> Self {
                Self { parser, retry_chain, max_retries: 1 }
            }

            #[doc = concat!("Retries with a chat model and Python's `", $python, "`. Python's `from_llm`.")]
            pub fn from_llm(model: Arc<dyn ChatModel>, parser: P) -> Result<Self> {
                Ok(Self::from_llm_with_prompt(model, parser, PromptTemplate::new($prompt)?))
            }

            /// Retries with a chat model and another prompt.
            pub fn from_llm_with_prompt(
                model: Arc<dyn ChatModel>,
                parser: P,
                prompt: PromptTemplate,
            ) -> Self {
                Self::new(parser, chat_chain(model, prompt))
            }

            #[doc = concat!("Retries with a text LLM and Python's `", $python, "`.")]
            pub fn from_text_llm(llm: Arc<dyn BaseLlm>, parser: P) -> Result<Self> {
                Ok(Self::new(parser, llm_chain(llm, PromptTemplate::new($prompt)?)))
            }

            /// How many times to retry.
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

            /// Always fails, as in Python.
            pub fn parse(&self, _completion: &str) -> Result<P::Output> {
                Err(Error::InvalidInput(PROMPT_ONLY.into()))
            }

            /// Parses `completion`, the reply to `prompt_value`, asking the
            /// model again on parse errors.
            pub async fn parse_with_prompt(
                &self,
                completion: &str,
                prompt_value: &PromptValue,
            ) -> Result<P::Output> {
                parse_with_retries(
                    &self.parser,
                    &self.retry_chain,
                    self.max_retries,
                    completion,
                    prompt_value,
                    $with_error,
                )
                .await
            }
        }
    };
}

retry_parser!(
    RetryOutputParser,
    NAIVE_COMPLETION_RETRY,
    false,
    "NAIVE_RETRY_PROMPT",
    "Parses with an inner parser and, on a parse error, shows the model its prompt and reply and asks again. Python's `RetryOutputParser`."
);

retry_parser!(
    RetryWithErrorOutputParser,
    NAIVE_COMPLETION_RETRY_WITH_ERROR,
    true,
    "NAIVE_RETRY_WITH_ERROR_PROMPT",
    "Like [`RetryOutputParser`], but also shows the model the error. Python's `RetryWithErrorOutputParser`."
);

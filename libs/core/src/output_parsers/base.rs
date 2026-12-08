//! Parser traits and the adapters that put parsers in chains.

use futures::StreamExt;
use futures::stream::BoxStream;

use crate::messages::AiMessage;
use crate::runnables::{Runnable, StreamRunnable};
use crate::{Error, Result};

/// Turns model output into a value. Python's `BaseOutputParser`.
///
/// Every parser is a [`Runnable`] over the [`AiMessage`] a chat model returns.
/// For text, as a [`BaseLlm`](crate::language_models::BaseLlm) returns, use
/// [`BaseOutputParserExt::for_text`].
///
/// Errors follow Python's exception types: where LangChain raises
/// `OutputParserException` the parser returns [`Error::Parse`], and where it
/// raises a plain `ValueError` it returns [`Error::InvalidInput`]. Only the
/// first are retried by `OutputFixingParser` and `RetryOutputParser`.
pub trait BaseOutputParser: Send + Sync {
    /// The parsed value.
    type Output: Send;

    /// Parses text. Python's `parse`.
    fn parse(&self, text: &str) -> Result<Self::Output>;

    /// Parses a chat reply; the default parses its text. Python's
    /// `parse_result` with a `ChatGeneration`.
    fn parse_message(&self, message: &AiMessage) -> Result<Self::Output> {
        self.parse(&message.text())
    }

    /// Text to add to the prompt. Python's `get_format_instructions`; the
    /// default fails as Python's raises `NotImplementedError`.
    fn format_instructions(&self) -> Result<String> {
        Err(Error::Config(format!(
            "{} does not provide format instructions",
            short_type_name::<Self>()
        )))
    }
}

/// A parser that can also parse a stream of text as it arrives. Python's
/// `BaseTransformOutputParser` and `BaseCumulativeTransformOutputParser`.
pub trait BaseTransformOutputParser: BaseOutputParser + Clone + 'static {
    /// One streamed value.
    type Chunk: Send + 'static;

    /// Parses text chunks into output chunks. Python's `transform`.
    fn transform(
        &self,
        input: BoxStream<'static, Result<String>>,
    ) -> BoxStream<'static, Result<Self::Chunk>>;
}

impl<P: BaseOutputParser> Runnable for P {
    type Input = AiMessage;
    type Output = P::Output;

    async fn invoke(&self, input: AiMessage) -> Result<P::Output> {
        self.parse_message(&input)
    }
}

/// Adapters available on every parser.
pub trait BaseOutputParserExt: BaseOutputParser + Sized {
    /// A runnable that parses text instead of a chat reply, for chains whose
    /// previous step returns a `String`, such as a text LLM.
    fn for_text(self) -> ForText<Self> {
        ForText(self)
    }
}

impl<P: BaseOutputParser> BaseOutputParserExt for P {}

/// A parser that takes text. See [`BaseOutputParserExt::for_text`].
#[derive(Debug, Clone)]
pub struct ForText<P>(P);

impl<P> ForText<P> {
    /// The wrapped parser.
    pub fn parser(&self) -> &P {
        &self.0
    }
}

impl<P: BaseOutputParser> Runnable for ForText<P> {
    type Input = String;
    type Output = P::Output;

    async fn invoke(&self, input: String) -> Result<P::Output> {
        self.0.parse(&input)
    }
}

impl<P: BaseTransformOutputParser> StreamRunnable for ForText<P> {
    type Chunk = P::Chunk;

    async fn stream(&self, input: String) -> Result<BoxStream<'static, Result<P::Chunk>>> {
        Ok(self.0.transform(futures::stream::iter([Ok(input)]).boxed()))
    }
}

/// A text-producing step followed by a parser, streaming parsed chunks as the
/// text arrives: Python's `model | parser` under `stream`. See
/// [`StreamParseExt::pipe_parser`].
#[derive(Debug, Clone)]
pub struct ParsedStream<R, P> {
    source: R,
    parser: P,
}

/// Adds [`pipe_parser`](StreamParseExt::pipe_parser) to text-streaming steps.
pub trait StreamParseExt: StreamRunnable<Output = String, Chunk = String> + Sized {
    /// Parses this step's text; [`stream`](StreamRunnable::stream) parses
    /// chunks as they arrive instead of waiting for the whole text.
    fn pipe_parser<P: BaseTransformOutputParser>(self, parser: P) -> ParsedStream<Self, P> {
        ParsedStream { source: self, parser }
    }
}

impl<R: StreamRunnable<Output = String, Chunk = String>> StreamParseExt for R {}

impl<R, P> Runnable for ParsedStream<R, P>
where
    R: StreamRunnable<Output = String, Chunk = String>,
    P: BaseTransformOutputParser,
{
    type Input = R::Input;
    type Output = P::Output;

    async fn invoke(&self, input: R::Input) -> Result<P::Output> {
        let text = self.source.invoke(input).await?;
        self.parser.parse(&text)
    }
}

impl<R, P> StreamRunnable for ParsedStream<R, P>
where
    R: StreamRunnable<Output = String, Chunk = String>,
    P: BaseTransformOutputParser,
{
    type Chunk = P::Chunk;

    async fn stream(&self, input: R::Input) -> Result<BoxStream<'static, Result<P::Chunk>>> {
        let text = self.source.stream(input).await?;
        Ok(self.parser.transform(text))
    }
}

/// The type's name without its module path, like Python's `__name__`.
pub(crate) fn short_type_name<T: ?Sized>() -> &'static str {
    let full = std::any::type_name::<T>();
    let base = full.split('<').next().unwrap_or(full);
    base.rsplit("::").next().unwrap_or(base)
}

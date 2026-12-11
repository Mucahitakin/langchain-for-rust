//! Parsers for model output, matching LangChain's `output_parsers`.
//!
//! Every parser implements [`BaseOutputParser`], which makes it a
//! [`Runnable`](crate::runnables::Runnable) over a chat reply; use
//! [`BaseOutputParserExt::for_text`] after a text LLM. Parsers that can parse
//! a stream as it arrives implement [`BaseTransformOutputParser`]; combine
//! them with a text-streaming step through [`StreamParseExt::pipe_parser`].
//!
//! Format instructions are LangChain's text, word for word.
//! `OutputFixingParser` and `RetryOutputParser`, which call a model, are in
//! the `langchain` crate.

mod base;
mod boolean;
mod combining;
mod datetime;
mod enum_parser;
pub mod format_instructions;
mod json;
mod list;
mod openai_tools;
mod pydantic;
mod refusal;
mod regex_parser;
mod string;
mod structured;
mod xml;

pub use base::{
    BaseOutputParser, BaseOutputParserExt, BaseTransformOutputParser, ForText, ParsedStream,
    StreamParseExt,
};
pub use boolean::BooleanOutputParser;
pub use combining::CombiningOutputParser;
pub use datetime::DatetimeOutputParser;
pub use enum_parser::EnumOutputParser;
pub(crate) use json::parse_partial_value;
pub use json::{
    JsonError, JsonOutputParser, SimpleJsonOutputParser, loads, loads_strict,
    parse_and_check_json_markdown, parse_json_markdown, parse_partial_json,
};
pub use list::{
    CommaSeparatedListOutputParser, CommaSeparatedListParser, MarkdownListOutputParser,
    NumberedListOutputParser,
};
pub use openai_tools::{JsonOutputKeyToolsParser, JsonOutputToolsParser, PydanticToolsParser};
pub use pydantic::PydanticOutputParser;
pub use refusal::raise_if_refused;
pub use regex_parser::{RegexDictParser, RegexParser};
pub use string::StrOutputParser;
pub use structured::{ResponseSchema, StructuredOutputParser};
pub use xml::XmlOutputParser;

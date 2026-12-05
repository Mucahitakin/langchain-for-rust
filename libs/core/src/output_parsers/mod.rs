//! Parsers for model output.

mod json;
mod list;
mod string;

pub use json::JsonOutputParser;
pub use list::CommaSeparatedListParser;
pub use string::StrOutputParser;

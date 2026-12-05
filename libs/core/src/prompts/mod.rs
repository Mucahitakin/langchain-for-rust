//! Prompt templates.
//!
//! The syntax is `{name}`, with `{{` and `}}` for literal braces. There is no
//! attribute access, indexing, format specification, or code, and inserted
//! values are never parsed again, so user input cannot change a template.

mod args;
mod chat;
mod string;

pub use args::PromptArgs;
pub use chat::ChatPromptTemplate;
pub use string::PromptTemplate;

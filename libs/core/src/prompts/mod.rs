//! Prompt templates.
//!
//! The syntax is `{name}`, with `{{` and `}}` for literal braces. There is no
//! attribute access, indexing, format specification, or code, and inserted
//! values are never parsed again, so user input cannot change a template.

mod args;
mod chat;
mod few_shot;
mod string;
mod value;

pub use args::PromptArgs;
pub use chat::ChatPromptTemplate;
pub use few_shot::{
    Examples, FewShotChatMessagePromptTemplate, FewShotPromptTemplate, FewShotPromptWithTemplates,
};
pub use string::PromptTemplate;
pub use value::{PromptValue, get_buffer_string};

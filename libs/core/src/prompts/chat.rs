//! Chat templates.

use super::string::is_identifier;
use super::{PromptArgs, PromptTemplate};
use crate::messages::Message;
use crate::runnables::Runnable;
use crate::{Error, Result};

#[derive(Debug, Clone)]
enum Part {
    System(PromptTemplate),
    Human(PromptTemplate),
    Ai(PromptTemplate),
    Placeholder { name: String, optional: bool },
    Fixed(Message),
}

/// Builds a conversation from templates, fixed messages, and placeholders.
#[derive(Debug, Clone, Default)]
pub struct ChatPromptTemplate {
    parts: Vec<Part>,
}

impl ChatPromptTemplate {
    /// Creates an empty template.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a system template. Avoid putting untrusted text in it.
    pub fn system(self, template: &str) -> Result<Self> {
        Ok(self.with(Part::System(PromptTemplate::new(template)?)))
    }

    /// Adds a user template.
    pub fn human(self, template: &str) -> Result<Self> {
        Ok(self.with(Part::Human(PromptTemplate::new(template)?)))
    }

    /// Adds a model template, for example in a few-shot prompt.
    pub fn ai(self, template: &str) -> Result<Self> {
        Ok(self.with(Part::Ai(PromptTemplate::new(template)?)))
    }

    /// Inserts a required message list, such as the history.
    pub fn placeholder(self, name: &str) -> Result<Self> {
        self.slot(name, false)
    }

    /// Inserts a message list that may be absent.
    pub fn optional_placeholder(self, name: &str) -> Result<Self> {
        self.slot(name, true)
    }

    /// Adds a message used exactly as given.
    #[must_use]
    pub fn message(self, message: Message) -> Self {
        self.with(Part::Fixed(message))
    }

    /// Fills every part.
    pub fn format_messages(&self, args: &PromptArgs) -> Result<Vec<Message>> {
        let mut out = Vec::with_capacity(self.parts.len());
        for part in &self.parts {
            match part {
                Part::System(t) => out.push(Message::system(t.format(args)?)),
                Part::Human(t) => out.push(Message::human(t.format(args)?)),
                Part::Ai(t) => out.push(Message::ai(t.format(args)?)),
                Part::Fixed(message) => out.push(message.clone()),
                Part::Placeholder { name, optional } => match args.messages.get(name) {
                    Some(messages) => out.extend_from_slice(messages),
                    None if *optional => {}
                    None => return Err(Error::Template(format!("missing messages `{name}`"))),
                },
            }
        }
        Ok(out)
    }

    fn slot(self, name: &str, optional: bool) -> Result<Self> {
        if !is_identifier(name) {
            return Err(Error::Template(format!("`{name}` is not a valid placeholder name")));
        }
        Ok(self.with(Part::Placeholder { name: name.to_owned(), optional }))
    }

    fn with(mut self, part: Part) -> Self {
        self.parts.push(part);
        self
    }
}

impl Runnable for ChatPromptTemplate {
    type Input = PromptArgs;
    type Output = Vec<Message>;

    async fn invoke(&self, input: PromptArgs) -> Result<Vec<Message>> {
        self.format_messages(&input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_a_conversation() {
        let prompt = ChatPromptTemplate::new()
            .system("You are {role}.")
            .unwrap()
            .placeholder("history")
            .unwrap()
            .optional_placeholder("extra")
            .unwrap()
            .human("{question}")
            .unwrap();
        let args = PromptArgs::from([("role", "a poet"), ("question", "{role}?")]);
        assert!(prompt.format_messages(&args).is_err());
        let messages =
            prompt.format_messages(&args.messages("history", vec![Message::ai("hi")])).unwrap();
        assert_eq!(
            messages,
            [Message::system("You are a poet."), Message::ai("hi"), Message::human("{role}?")]
        );
    }
}

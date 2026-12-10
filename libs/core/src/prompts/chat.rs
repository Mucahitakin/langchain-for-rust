//! Chat templates.

use super::string::is_identifier;
use super::{FewShotChatMessagePromptTemplate, PromptArgs, PromptTemplate};
use crate::messages::Message;
use crate::runnables::Runnable;
use crate::{Error, Result};

#[derive(Debug, Clone)]
enum Part {
    System(PromptTemplate),
    Human(PromptTemplate),
    Ai(PromptTemplate),
    Placeholder { name: String, optional: bool },
    Fixed(Box<Message>),
    FewShot(Box<FewShotChatMessagePromptTemplate>),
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
        self.with(Part::Fixed(Box::new(message)))
    }

    /// Inserts example conversations. Python puts a
    /// `FewShotChatMessagePromptTemplate` in `from_messages`.
    #[must_use]
    pub fn few_shot(self, examples: FewShotChatMessagePromptTemplate) -> Self {
        self.with(Part::FewShot(Box::new(examples)))
    }

    /// Fills every part. Few-shot parts whose selector needs I/O work only
    /// with [`aformat_messages`](Self::aformat_messages).
    pub fn format_messages(&self, args: &PromptArgs) -> Result<Vec<Message>> {
        let mut out = Vec::with_capacity(self.parts.len());
        for part in &self.parts {
            format_part(part, args, &mut out)?;
        }
        Ok(out)
    }

    /// Fills every part, selecting few-shot examples asynchronously. Python's
    /// `aformat_messages`.
    pub async fn aformat_messages(&self, args: &PromptArgs) -> Result<Vec<Message>> {
        let mut out = Vec::with_capacity(self.parts.len());
        for part in &self.parts {
            match part {
                Part::FewShot(examples) => out.extend(examples.aformat_messages(args).await?),
                part => format_part(part, args, &mut out)?,
            }
        }
        Ok(out)
    }

    /// Distinct text variables of the message templates, sorted.
    pub fn input_variables(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .parts
            .iter()
            .flat_map(|part| match part {
                Part::System(t) | Part::Human(t) | Part::Ai(t) => t.input_variables(),
                _ => Vec::new(),
            })
            .collect();
        names.sort();
        names.dedup();
        names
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

fn format_part(part: &Part, args: &PromptArgs, out: &mut Vec<Message>) -> Result<()> {
    match part {
        Part::System(t) => out.push(Message::system(t.format(args)?)),
        Part::Human(t) => out.push(Message::human(t.format(args)?)),
        Part::Ai(t) => out.push(Message::ai(t.format(args)?)),
        Part::Fixed(message) => out.push((**message).clone()),
        Part::Placeholder { name, optional } => match args.messages.get(name) {
            Some(messages) => out.extend_from_slice(messages),
            None if *optional => {}
            None => {
                // Python's `_validate_input` raises this with
                // `INVALID_PROMPT_INPUT`.
                return Err(Error::Template(crate::error::create_message(
                    &format!("missing messages `{name}`"),
                    crate::ErrorCode::InvalidPromptInput,
                )));
            }
        },
        Part::FewShot(examples) => out.extend(examples.format_messages(args)?),
    }
    Ok(())
}

impl Runnable for ChatPromptTemplate {
    type Input = PromptArgs;
    type Output = Vec<Message>;

    async fn invoke(&self, input: PromptArgs) -> Result<Vec<Message>> {
        self.aformat_messages(&input).await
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

//! Few-shot prompts. Python's `langchain_core.prompts.few_shot` and
//! `few_shot_with_templates`.

use std::sync::Arc;

use super::value::get_buffer_string;
use super::{ChatPromptTemplate, PromptArgs, PromptTemplate};
use crate::Result;
use crate::example_selectors::{BaseExampleSelector, Example};
use crate::messages::Message;
use crate::runnables::Runnable;

/// Where a few-shot prompt gets its examples: a fixed list (Python's
/// `examples`) or a selector (Python's `example_selector`).
#[derive(Clone)]
pub enum Examples {
    /// The same examples every time.
    List(Vec<Example>),
    /// Examples chosen for each input.
    Selector(Arc<dyn BaseExampleSelector>),
}

impl std::fmt::Debug for Examples {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::List(examples) => f.debug_tuple("List").field(examples).finish(),
            Self::Selector(_) => f.write_str("Selector(..)"),
        }
    }
}

impl From<Vec<Example>> for Examples {
    fn from(examples: Vec<Example>) -> Self {
        Self::List(examples)
    }
}

impl From<Arc<dyn BaseExampleSelector>> for Examples {
    fn from(selector: Arc<dyn BaseExampleSelector>) -> Self {
        Self::Selector(selector)
    }
}

fn input_example(args: &PromptArgs) -> Example {
    args.text.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

impl Examples {
    /// Python's `_get_examples`.
    fn get(&self, args: &PromptArgs) -> Result<Vec<Example>> {
        match self {
            Self::List(examples) => Ok(examples.clone()),
            Self::Selector(selector) => selector.select_examples(&input_example(args)),
        }
    }

    /// Python's `_aget_examples`.
    async fn aget(&self, args: &PromptArgs) -> Result<Vec<Example>> {
        match self {
            Self::List(examples) => Ok(examples.clone()),
            Self::Selector(selector) => selector.aselect_examples(&input_example(args)).await,
        }
    }
}

fn example_args(example: &Example) -> PromptArgs {
    example.iter().collect()
}

/// A text prompt with examples between a prefix and a suffix. Python's
/// `FewShotPromptTemplate`.
///
/// The result is the prefix, each formatted example, and the suffix, joined
/// by the separator (`"\n\n"`), leaving out empty parts. Python formats the
/// joined text once more as a template; here prefix and suffix are filled and
/// example text is inserted as is, so braces in examples are never read as
/// variables (where Python would fail or substitute them).
#[derive(Debug, Clone)]
pub struct FewShotPromptTemplate {
    examples: Examples,
    example_prompt: PromptTemplate,
    prefix: PromptTemplate,
    suffix: PromptTemplate,
    example_separator: String,
}

impl FewShotPromptTemplate {
    /// Creates a prompt with an empty prefix.
    pub fn new(
        examples: impl Into<Examples>,
        example_prompt: PromptTemplate,
        suffix: &str,
    ) -> Result<Self> {
        Ok(Self {
            examples: examples.into(),
            example_prompt,
            prefix: PromptTemplate::new("")?,
            suffix: PromptTemplate::new(suffix)?,
            example_separator: "\n\n".into(),
        })
    }

    /// Sets the prefix template.
    pub fn with_prefix(mut self, prefix: &str) -> Result<Self> {
        self.prefix = PromptTemplate::new(prefix)?;
        Ok(self)
    }

    /// Sets the separator between parts.
    #[must_use]
    pub fn with_example_separator(mut self, separator: impl Into<String>) -> Self {
        self.example_separator = separator.into();
        self
    }

    /// The variables of prefix and suffix, sorted. Python's
    /// `input_variables`.
    pub fn input_variables(&self) -> Vec<String> {
        let mut names = self.prefix.input_variables();
        names.extend(self.suffix.input_variables());
        names.sort();
        names.dedup();
        names
    }

    /// Fills the prompt. Selectors that need I/O work only with
    /// [`aformat`](Self::aformat).
    pub fn format(&self, args: &PromptArgs) -> Result<String> {
        self.render(self.examples.get(args)?, args)
    }

    /// Fills the prompt, selecting examples asynchronously.
    pub async fn aformat(&self, args: &PromptArgs) -> Result<String> {
        self.render(self.examples.aget(args).await?, args)
    }

    fn render(&self, examples: Vec<Example>, args: &PromptArgs) -> Result<String> {
        let mut pieces = Vec::with_capacity(examples.len() + 2);
        if !self.prefix.is_empty() {
            pieces.push(self.prefix.format(args)?);
        }
        for example in &examples {
            let text = self.example_prompt.format(&example_args(example))?;
            if !text.is_empty() {
                pieces.push(text);
            }
        }
        if !self.suffix.is_empty() {
            pieces.push(self.suffix.format(args)?);
        }
        Ok(pieces.join(&self.example_separator))
    }
}

impl Runnable for FewShotPromptTemplate {
    type Input = PromptArgs;
    type Output = String;

    async fn invoke(&self, input: PromptArgs) -> Result<String> {
        self.aformat(&input).await
    }
}

/// A text prompt whose prefix and suffix are templates of their own. Python's
/// `FewShotPromptWithTemplates`.
///
/// Empty parts are left out after formatting. As with
/// [`FewShotPromptTemplate`], the joined text is not formatted again.
#[derive(Debug, Clone)]
pub struct FewShotPromptWithTemplates {
    examples: Examples,
    example_prompt: PromptTemplate,
    prefix: Option<PromptTemplate>,
    suffix: PromptTemplate,
    example_separator: String,
}

impl FewShotPromptWithTemplates {
    /// Creates a prompt without a prefix.
    pub fn new(
        examples: impl Into<Examples>,
        example_prompt: PromptTemplate,
        suffix: PromptTemplate,
    ) -> Self {
        Self {
            examples: examples.into(),
            example_prompt,
            prefix: None,
            suffix,
            example_separator: "\n\n".into(),
        }
    }

    /// Sets the prefix template.
    #[must_use]
    pub fn with_prefix(mut self, prefix: PromptTemplate) -> Self {
        self.prefix = Some(prefix);
        self
    }

    /// Sets the separator between parts.
    #[must_use]
    pub fn with_example_separator(mut self, separator: impl Into<String>) -> Self {
        self.example_separator = separator.into();
        self
    }

    /// Fills the prompt. Selectors that need I/O work only with
    /// [`aformat`](Self::aformat).
    pub fn format(&self, args: &PromptArgs) -> Result<String> {
        self.render(self.examples.get(args)?, args)
    }

    /// Fills the prompt, selecting examples asynchronously.
    pub async fn aformat(&self, args: &PromptArgs) -> Result<String> {
        self.render(self.examples.aget(args).await?, args)
    }

    fn render(&self, examples: Vec<Example>, args: &PromptArgs) -> Result<String> {
        let mut pieces = Vec::with_capacity(examples.len() + 2);
        if let Some(prefix) = &self.prefix {
            pieces.push(prefix.format(args)?);
        }
        for example in &examples {
            pieces.push(self.example_prompt.format(&example_args(example))?);
        }
        pieces.push(self.suffix.format(args)?);
        pieces.retain(|piece| !piece.is_empty());
        Ok(pieces.join(&self.example_separator))
    }
}

impl Runnable for FewShotPromptWithTemplates {
    type Input = PromptArgs;
    type Output = String;

    async fn invoke(&self, input: PromptArgs) -> Result<String> {
        self.aformat(&input).await
    }
}

/// Example conversations to put into a chat prompt. Python's
/// `FewShotChatMessagePromptTemplate`.
///
/// Each example fills `example_prompt`, and the messages of all examples are
/// concatenated. Add it to a [`ChatPromptTemplate`] with
/// [`ChatPromptTemplate::few_shot`].
#[derive(Debug, Clone)]
pub struct FewShotChatMessagePromptTemplate {
    examples: Examples,
    example_prompt: ChatPromptTemplate,
}

impl FewShotChatMessagePromptTemplate {
    /// Creates the template.
    pub fn new(examples: impl Into<Examples>, example_prompt: ChatPromptTemplate) -> Self {
        Self { examples: examples.into(), example_prompt }
    }

    /// The example messages. Selectors that need I/O work only with
    /// [`aformat_messages`](Self::aformat_messages).
    pub fn format_messages(&self, args: &PromptArgs) -> Result<Vec<Message>> {
        self.render(self.examples.get(args)?)
    }

    /// The example messages, selecting examples asynchronously.
    pub async fn aformat_messages(&self, args: &PromptArgs) -> Result<Vec<Message>> {
        self.render(self.examples.aget(args).await?)
    }

    /// The example messages as `Role: text` lines. Python's `format`.
    pub fn format(&self, args: &PromptArgs) -> Result<String> {
        Ok(get_buffer_string(&self.format_messages(args)?, "Human", "AI"))
    }

    /// Async [`format`](Self::format).
    pub async fn aformat(&self, args: &PromptArgs) -> Result<String> {
        Ok(get_buffer_string(&self.aformat_messages(args).await?, "Human", "AI"))
    }

    fn render(&self, examples: Vec<Example>) -> Result<Vec<Message>> {
        let mut out = Vec::new();
        for example in &examples {
            out.extend(self.example_prompt.format_messages(&example_args(example))?);
        }
        Ok(out)
    }
}

impl Runnable for FewShotChatMessagePromptTemplate {
    type Input = PromptArgs;
    type Output = Vec<Message>;

    async fn invoke(&self, input: PromptArgs) -> Result<Vec<Message>> {
        self.aformat_messages(&input).await
    }
}

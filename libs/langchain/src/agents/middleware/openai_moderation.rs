//! Checking traffic with OpenAI's moderation endpoint.

use async_trait::async_trait;
use langchain_core::{ContentBlock, Error, Message, Result};
use langchain_openai::{ModerationClient, ModerationResult};
use langgraph::Context;

use super::{Hook, Jump, Middleware};
use crate::agents::{AgentState, AgentUpdate};

const DEFAULT_MESSAGE: &str =
    "I'm sorry, but I can't comply with that request. It was flagged for {categories}.";

/// Start of the message of the error returned with [`ModerationExit::Error`].
const ERROR_PREFIX: &str = "content was flagged by moderation";

/// What happens when content is flagged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModerationExit {
    /// End the run with a model message holding the violation text. Flagged
    /// model output is replaced by that message, so its tool calls are not run.
    #[default]
    End,
    /// Fail the run with [`Error::InvalidInput`];
    /// [`OpenAiModeration::is_moderation_error`] tells it apart.
    Error,
    /// Replace the text of the flagged message with the violation text and go on.
    Replace,
}

/// Where flagged content was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stage {
    Input,
    Output,
    ToolResult,
}

impl Stage {
    fn name(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::Output => "output",
            Self::ToolResult => "tool result",
        }
    }
}

/// Checks user input, model output and optionally tool results with OpenAI's
/// moderation endpoint, and stops, fails or rewrites what is flagged.
///
/// User input is checked once per run, model replies after each model call and
/// tool results before the next model call. The violation text is a template
/// with `{categories}` (flagged categories, comma separated, `_` shown as
/// spaces), `{category_scores}` (scores as JSON) and `{original_content}`.
/// Output is checked after the model has answered, so streamed tokens may
/// already have reached the caller. The checked text is sent to OpenAI.
#[derive(Clone)]
pub struct OpenAiModeration {
    client: ModerationClient,
    input: bool,
    output: bool,
    tool_results: bool,
    exit: ModerationExit,
    message: String,
}

impl std::fmt::Debug for OpenAiModeration {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAiModeration")
            .field("model", &self.client.model())
            .field("input", &self.input)
            .field("output", &self.output)
            .field("tool_results", &self.tool_results)
            .field("exit", &self.exit)
            .finish_non_exhaustive()
    }
}

impl OpenAiModeration {
    /// Creates the middleware; input and output are checked, tool results not.
    pub fn new(client: ModerationClient) -> Self {
        Self {
            client,
            input: true,
            output: true,
            tool_results: false,
            exit: ModerationExit::End,
            message: DEFAULT_MESSAGE.to_owned(),
        }
    }

    /// Whether to check user input. On by default.
    #[must_use]
    pub fn check_input(mut self, check: bool) -> Self {
        self.input = check;
        self
    }

    /// Whether to check model replies. On by default.
    #[must_use]
    pub fn check_output(mut self, check: bool) -> Self {
        self.output = check;
        self
    }

    /// Whether to check tool results. Off by default.
    #[must_use]
    pub fn check_tool_results(mut self, check: bool) -> Self {
        self.tool_results = check;
        self
    }

    /// Sets what happens when content is flagged.
    #[must_use]
    pub fn with_exit(mut self, exit: ModerationExit) -> Self {
        self.exit = exit;
        self
    }

    /// Sets the violation text template.
    #[must_use]
    pub fn with_violation_message(mut self, template: impl Into<String>) -> Self {
        self.message = template.into();
        self
    }

    /// Whether an error came from this middleware.
    pub fn is_moderation_error(error: &Error) -> bool {
        matches!(error, Error::InvalidInput(message) if message.starts_with(ERROR_PREFIX))
    }

    fn violation(&self, result: &ModerationResult, original: &str) -> String {
        let flagged = result.flagged_categories();
        let categories = if flagged.is_empty() {
            "OpenAI's safety policies".to_owned()
        } else {
            flagged.iter().map(|c| c.replace('_', " ")).collect::<Vec<_>>().join(", ")
        };
        let scores = serde_json::to_string_pretty(&result.category_scores).unwrap_or_default();
        self.message
            .replace("{categories}", &categories)
            .replace("{category_scores}", &scores)
            .replace("{original_content}", original)
    }

    /// Checks the messages at these indexes and acts on the first flagged one.
    async fn check(&self, state: &AgentState, indexes: &[usize], stage: Stage) -> Result<Hook> {
        let texts: Vec<(usize, String)> = indexes
            .iter()
            .filter_map(|&i| state.messages.get(i).map(|m| (i, m.text())))
            .filter(|(_, text)| !text.trim().is_empty())
            .collect();
        if texts.is_empty() {
            return Ok(Hook::default());
        }
        let inputs: Vec<String> = texts.iter().map(|(_, text)| text.clone()).collect();
        let results = self.client.moderate(&inputs).await?;
        let mut messages = state.messages.clone();
        let mut flagged_any = false;
        for ((index, original), result) in texts.iter().zip(&results) {
            if !result.flagged {
                continue;
            }
            let violation = self.violation(result, original);
            match self.exit {
                ModerationExit::Error => {
                    let categories = result.flagged_categories().join(", ");
                    return Err(Error::InvalidInput(format!(
                        "{ERROR_PREFIX} ({}): {categories}",
                        stage.name()
                    )));
                }
                ModerationExit::End => {
                    if stage == Stage::Output {
                        messages[*index] = Message::ai(violation);
                    } else {
                        messages.push(Message::ai(violation));
                    }
                    let update =
                        AgentUpdate { replace_messages: Some(messages), ..Default::default() };
                    return Ok(Hook { update, jump: Some(Jump::End), ..Hook::default() });
                }
                ModerationExit::Replace => {
                    replace_text(&mut messages[*index], violation);
                    flagged_any = true;
                }
            }
        }
        if !flagged_any {
            return Ok(Hook::default());
        }
        Ok(AgentUpdate { replace_messages: Some(messages), ..Default::default() }.into())
    }
}

/// Replaces the text of a message, keeping tool calls and other blocks.
fn replace_text(message: &mut Message, text: String) {
    let replace_blocks = |content: &mut Vec<ContentBlock>, text: String| {
        content.retain(|b| !matches!(b, ContentBlock::Text { .. }));
        content.insert(0, ContentBlock::text(text));
    };
    match message {
        Message::System { content, .. } => *content = text,
        Message::Human { content, .. } => replace_blocks(content, text),
        Message::Ai(reply) => replace_blocks(&mut reply.content, text),
        Message::Tool(result) => result.set_text(text),
        Message::Remove(_) => {}
    }
}

/// Index of the latest user message, if it is the latest message.
fn new_input(state: &AgentState) -> Option<usize> {
    let last = state.messages.len().checked_sub(1)?;
    matches!(state.messages[last], Message::Human { .. }).then_some(last)
}

#[async_trait]
impl Middleware for OpenAiModeration {
    fn name(&self) -> String {
        "OpenAIModerationMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE
            .with_before_agent()
            .with_before_model()
            .with_after_model()
    }

    fn can_jump_to(&self, _: super::HookKind) -> Vec<Jump> {
        // Python's `@hook_config(can_jump_to=["end"])`.
        vec![Jump::End]
    }

    async fn before_agent(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        match new_input(state) {
            Some(index) if self.input => self.check(state, &[index], Stage::Input).await,
            _ => Ok(Hook::default()),
        }
    }

    async fn before_model(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        if !self.tool_results {
            return Ok(Hook::default());
        }
        // Results of the latest tool turn.
        let indexes: Vec<usize> = state
            .messages
            .iter()
            .enumerate()
            .rev()
            .take_while(|(_, m)| matches!(m, Message::Tool(_)))
            .map(|(i, _)| i)
            .collect();
        self.check(state, &indexes, Stage::ToolResult).await
    }

    async fn after_model(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        if !self.output {
            return Ok(Hook::default());
        }
        let Some(index) = state.messages.iter().rposition(|m| matches!(m, Message::Ai(_))) else {
            return Ok(Hook::default());
        };
        self.check(state, &[index], Stage::Output).await
    }
}

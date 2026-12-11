//! Blocking input or answers by keywords and patterns.

use async_trait::async_trait;
use langchain_core::{AiMessage, ContentBlock, Error, Message, Result};
use langgraph::Context;
use regex::{Regex, RegexBuilder};
use serde_json::json;

use super::{Hook, Jump, Middleware};
use crate::agents::{AgentState, AgentUpdate};

/// Most memory a compiled rule may use, so that a pattern cannot exhaust it.
const PATTERN_SIZE_LIMIT: usize = 1 << 20;

/// Reply that replaces blocked content unless another one is set.
pub(super) const DEFAULT_REFUSAL: &str = "I can't help with that request.";

/// A named pattern.
#[derive(Debug, Clone)]
struct Rule {
    name: String,
    pattern: Regex,
}

/// A deterministic guardrail: ends the run when the user's latest input or a
/// model reply matches a blocked keyword or pattern.
///
/// * Input is checked once per user input, before the model is called. On a
///   match the model is not called; the refusal is added as the reply and the
///   run ends with [`Finish::Stopped`](crate::agents::Finish::Stopped). The
///   user's message stays in the conversation.
/// * Output is checked after every model call, before any tool runs. On a
///   match the reply is *replaced* by the refusal (its tool calls are dropped
///   and never run) and the run ends with `Finish::Stopped`, so the blocked
///   text is not sent to the model on the next turn.
///
/// The name of the matching rule and the stage (`"input"` or `"output"`) are
/// saved under the `content_filter` key of [`AgentState::data`]; the matched
/// text is not. The entry describes the most recent block and is not cleared
/// by later runs.
///
/// When the agent streams, tokens of a reply are sent as they arrive, so the
/// text of a reply that is blocked afterwards may already have been streamed.
/// The saved conversation and the outcome only hold the refusal.
#[derive(Debug, Clone)]
pub struct ContentFilter {
    rules: Vec<Rule>,
    input: bool,
    output: bool,
    refusal: String,
}

impl Default for ContentFilter {
    fn default() -> Self {
        Self { rules: Vec::new(), input: true, output: true, refusal: DEFAULT_REFUSAL.to_owned() }
    }
}

impl ContentFilter {
    /// Creates a filter without rules that checks input and output.
    pub fn new() -> Self {
        Self::default()
    }

    /// Blocks text containing any of these keywords, ignoring case. A keyword
    /// that starts or ends with a letter or digit only matches whole words there,
    /// so `"ass"` does not match `"class"`. Empty keywords are ignored.
    pub fn with_keywords(
        self,
        name: impl Into<String>,
        keywords: impl IntoIterator<Item = impl AsRef<str>>,
    ) -> Result<Self> {
        let word = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
        let alternatives: Vec<String> = keywords
            .into_iter()
            .map(|k| k.as_ref().trim().to_owned())
            .filter(|k| !k.is_empty())
            .map(|k| {
                let start = if word(k.chars().next()) { r"\b" } else { "" };
                let end = if word(k.chars().next_back()) { r"\b" } else { "" };
                format!("{start}{}{end}", regex::escape(&k))
            })
            .collect();
        let name = name.into();
        if alternatives.is_empty() {
            return Err(Error::Config(format!("no keywords for rule {name:?}")));
        }
        self.with_pattern(name, &format!("(?i)(?:{})", alternatives.join("|")))
    }

    /// Blocks text matching this regular expression (syntax of the `regex`
    /// crate; add `(?i)` to ignore case).
    pub fn with_pattern(mut self, name: impl Into<String>, pattern: &str) -> Result<Self> {
        let name = name.into();
        let valid = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
        if name.is_empty() || name.len() > 64 || !name.chars().all(valid) {
            return Err(Error::Config(format!("bad rule name: {name:?}")));
        }
        let pattern = RegexBuilder::new(pattern)
            .size_limit(PATTERN_SIZE_LIMIT)
            .dfa_size_limit(PATTERN_SIZE_LIMIT)
            .build()
            .map_err(|e| Error::Config(format!("bad pattern for rule {name}: {e}")))?;
        self.rules.push(Rule { name, pattern });
        Ok(self)
    }

    /// Whether to check the user's latest input. On by default.
    #[must_use]
    pub fn check_input(mut self, check: bool) -> Self {
        self.input = check;
        self
    }

    /// Whether to check the text of model replies. On by default.
    #[must_use]
    pub fn check_output(mut self, check: bool) -> Self {
        self.output = check;
        self
    }

    /// Replaces the reply given when something is blocked.
    #[must_use]
    pub fn with_refusal(mut self, refusal: impl Into<String>) -> Self {
        self.refusal = refusal.into();
        self
    }

    /// Name of the first rule the text matches.
    fn matching_rule(&self, text: &str) -> Option<&str> {
        self.rules.iter().find(|rule| rule.pattern.is_match(text)).map(|rule| rule.name.as_str())
    }
}

#[async_trait]
impl Middleware for ContentFilter {
    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE.with_before_agent().with_after_model()
    }

    fn can_jump_to(&self, _: super::HookKind) -> Vec<Jump> {
        // Python's `@hook_config(can_jump_to=["end"])`.
        vec![Jump::End]
    }

    /// `content_filter`, the record of what was blocked.
    fn state_schema(&self) -> Result<Option<crate::agents::StateSchema>> {
        record_schema("content_filter").map(Some)
    }

    async fn before_agent(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        if !self.input {
            return Ok(Hook::default());
        }
        let Some(input) = latest_input(state) else { return Ok(Hook::default()) };
        Ok(match self.matching_rule(&input) {
            Some(rule) => block_input(
                &self.refusal,
                "content_filter",
                json!({ "stage": "input", "rule": rule }),
            ),
            None => Hook::default(),
        })
    }

    async fn after_model(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        if !self.output {
            return Ok(Hook::default());
        }
        let Some(reply) = state.last_reply() else { return Ok(Hook::default()) };
        Ok(match self.matching_rule(&reply.text()) {
            Some(rule) => block_output(
                state,
                &self.refusal,
                "content_filter",
                json!({ "stage": "output", "rule": rule }),
            ),
            None => Hook::default(),
        })
    }
}

/// The state schema of a guard that records what it blocked under `key`.
pub(super) fn record_schema(key: &str) -> Result<crate::agents::StateSchema> {
    crate::agents::StateSchema::from_json_schema(json!({
        "type": "object",
        "properties": {key: {"type": "object"}},
    }))
}

/// Text of the user's latest message.
pub(super) fn latest_input(state: &AgentState) -> Option<String> {
    state.messages.iter().rev().find(|m| matches!(m, Message::Human { .. })).map(Message::text)
}

/// Ends the run with the refusal as the reply, before the model is called.
pub(super) fn block_input(refusal: &str, key: &str, record: serde_json::Value) -> Hook {
    let update =
        AgentUpdate::messages(vec![Message::Ai(AiMessage::new(refusal))]).with_data(key, record);
    Hook { update, jump: Some(Jump::End), ..Hook::default() }
}

/// Ends the run after replacing the latest reply, with its tool calls, by the
/// refusal.
pub(super) fn block_output(
    state: &AgentState,
    refusal: &str,
    key: &str,
    record: serde_json::Value,
) -> Hook {
    let mut messages = state.messages.clone();
    let blocked = messages.iter_mut().rev().find_map(|message| match message {
        Message::Ai(reply) => Some(reply),
        _ => None,
    });
    let update = match blocked {
        Some(reply) => {
            // Keeps what describes the call, drops everything the model wrote.
            reply.content = vec![ContentBlock::text(refusal)];
            reply.stop_reason = None;
            AgentUpdate { replace_messages: Some(messages), ..AgentUpdate::default() }
        }
        None => AgentUpdate::messages(vec![Message::Ai(AiMessage::new(refusal))]),
    };
    Hook { update: update.with_data(key, record), jump: Some(Jump::End), ..Hook::default() }
}

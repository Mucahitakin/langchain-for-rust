//! Keeping personal data away from the model, Python's `PIIMiddleware`.

use std::borrow::Cow;
use std::fmt;

use async_trait::async_trait;
use langchain_core::{ContentBlock, Error, Message, Result};
use langgraph::{Context, StreamTransformerFactory};

use super::redaction::{PiiMatch, RedactionRule, RedactionStrategy, ResolvedRule};
use super::{Hook, Middleware};
use crate::agents::{AgentState, AgentUpdate};

/// The built-in kinds of data, Python's `pii_type` literals. A [`Pii`] takes
/// them or any other type name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PiiKind {
    /// Email addresses (`"email"`).
    Email,
    /// Card numbers with a valid check digit (`"credit_card"`).
    CreditCard,
    /// IPv4 addresses (`"ip"`).
    Ip,
    /// Hardware addresses (`"mac_address"`).
    Mac,
    /// Web addresses, with or without a scheme (`"url"`).
    Url,
}

impl PiiKind {
    /// The type name, as in Python.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Email => "email",
            Self::CreditCard => "credit_card",
            Self::Ip => "ip",
            Self::Mac => "mac_address",
            Self::Url => "url",
        }
    }
}

impl From<PiiKind> for String {
    fn from(kind: PiiKind) -> Self {
        kind.as_str().to_owned()
    }
}

/// What to do with found data; the same as [`RedactionStrategy`], Python's
/// `strategy` of `PIIMiddleware`.
pub type PiiStrategy = RedactionStrategy;

/// Detects personal data and blocks, redacts, masks or hashes it, Python's
/// `PIIMiddleware`.
///
/// Before each model call it checks the last user message (with
/// [`apply_to_input`](Self::apply_to_input), on by default) and the tool
/// results after the last model reply (with
/// [`apply_to_tool_results`](Self::apply_to_tool_results), off by default);
/// after each model call it checks the text of the reply (with
/// [`apply_to_output`](Self::apply_to_output), off by default). Changed
/// messages replace the originals in the state. Only text is checked, not
/// tool call arguments or other blocks. With [`RedactionStrategy::Block`] the
/// run fails with [`Error::InvalidInput`] carrying the text of Python's
/// `PIIDetectionError`, such as `Detected 1 instance(s) of email in text
/// content`.
///
/// Built-in types are `email`, `credit_card`, `ip`, `mac_address` and `url`
/// (see [`RedactionRule`]); other types need a pattern
/// ([`custom`](Self::custom)) or a function ([`with_detector`](Self::with_detector)).
///
/// With [`apply_to_output`](Self::apply_to_output) or
/// [`apply_to_tool_results`](Self::apply_to_tool_results) it also redacts
/// what the agent streams through
/// [`Agent::stream_events_v3`](crate::agents::Agent::stream_events_v3), as a
/// stream transformer (see [`Middleware::transformers`]), Python's
/// `_PIIStreamTransformer`: streamed text and tool call arguments of model
/// replies, with the last 128 characters of each block held back until more
/// arrives or the model call ends so that data split across chunks is found;
/// complete blocks; tool calls, progress and results; state snapshots.
/// Updates, custom events, debug events, and the final output (Python's
/// `run.output`) are not changed, nor what [`Agent::stream`](crate::agents::Agent::stream),
/// [`Agent::stream_events`](crate::agents::Agent::stream_events), or
/// callback handlers see, as in Python. With [`RedactionStrategy::Block`]
/// the stream fails as soon as data shows up.
///
/// This reduces what leaks; it does not guarantee that nothing does. The
/// state of the run keeps what the hooks above did not change, and the
/// input checkpoint of a saved thread still holds the original message.
#[derive(Clone)]
pub struct Pii {
    rule: ResolvedRule,
    input: bool,
    output: bool,
    tool_results: bool,
}

impl fmt::Debug for Pii {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pii")
            .field("pii_type", &self.rule.pii_type)
            .field("strategy", &self.rule.strategy())
            .field("apply_to_input", &self.input)
            .field("apply_to_output", &self.output)
            .field("apply_to_tool_results", &self.tool_results)
            .finish()
    }
}

impl Pii {
    /// Creates the middleware for a built-in type, such as [`PiiKind::Email`]
    /// or `"email"`, Python's `PIIMiddleware(pii_type, strategy=...)`. Other
    /// type names fail, as in Python, unless a detector is given.
    pub fn new(pii_type: impl Into<String>, strategy: RedactionStrategy) -> Result<Self> {
        Self::from_rule(RedactionRule::new(pii_type).strategy(strategy))
    }

    /// Creates the middleware for values matching a regular expression,
    /// Python's `PIIMiddleware(pii_type, detector="<regex>")`. The type name
    /// appears in redacted text and hashes. The pattern's compiled size is
    /// limited.
    pub fn custom(
        pii_type: impl Into<String>,
        pattern: &str,
        strategy: RedactionStrategy,
    ) -> Result<Self> {
        Self::from_rule(RedactionRule::new(pii_type).pattern(pattern).strategy(strategy))
    }

    /// Creates the middleware for values a function finds, Python's
    /// `PIIMiddleware(pii_type, detector=<callable>)`; see
    /// [`RedactionRule::detector`].
    pub fn with_detector(
        pii_type: impl Into<String>,
        detector: impl Fn(&str) -> Vec<PiiMatch> + Send + Sync + 'static,
        strategy: RedactionStrategy,
    ) -> Result<Self> {
        Self::from_rule(RedactionRule::new(pii_type).detector(detector).strategy(strategy))
    }

    /// Creates the middleware from a rule.
    pub fn from_rule(rule: RedactionRule) -> Result<Self> {
        Ok(Self { rule: rule.resolve()?, input: true, output: false, tool_results: false })
    }

    /// Whether to check the last user message before each model call. On by
    /// default.
    #[must_use]
    pub fn apply_to_input(mut self, apply: bool) -> Self {
        self.input = apply;
        self
    }

    /// Whether to check the text of each model reply after the call. Off by
    /// default. Also redacts what the agent streams (see [`Pii`]).
    #[must_use]
    pub fn apply_to_output(mut self, apply: bool) -> Self {
        self.output = apply;
        self
    }

    /// Whether to check the results of the tools called by the last model
    /// reply, before the next model call. Off by default. The tools have
    /// already run by then. Also redacts what the agent streams (see
    /// [`Pii`]).
    #[must_use]
    pub fn apply_to_tool_results(mut self, apply: bool) -> Self {
        self.tool_results = apply;
        self
    }

    /// The type of data, Python's `pii_type`.
    pub fn pii_type(&self) -> &str {
        &self.rule.pii_type
    }

    /// What happens to found data, Python's `strategy`.
    pub fn strategy(&self) -> RedactionStrategy {
        self.rule.strategy()
    }

    /// The name of the middleware, Python's `name`: `PIIMiddleware[<type>]`.
    pub fn name(&self) -> String {
        format!("PIIMiddleware[{}]", self.rule.pii_type)
    }

    /// The data found in a text, Python's `detector`.
    pub fn detect(&self, text: &str) -> Vec<PiiMatch> {
        self.rule.detect(text)
    }

    /// Applies the strategy to a text: the cleaned text, borrowed if nothing
    /// was found, or under [`RedactionStrategy::Block`] an error if something
    /// was.
    pub fn clean<'a>(&self, text: &'a str) -> Result<Cow<'a, str>> {
        let matches = self.rule.detect(text);
        if matches.is_empty() {
            return Ok(Cow::Borrowed(text));
        }
        super::redaction::apply_strategy(text, &matches, self.rule.strategy())
            .map(Cow::Owned)
            .map_err(|blocked| Error::InvalidInput(blocked.to_string()))
    }

    /// Python's `_process_content` for block content: the text of each text
    /// block. Whether anything changed.
    fn clean_blocks(&self, content: &mut [ContentBlock]) -> Result<bool> {
        let mut changed = false;
        for block in content {
            let ContentBlock::Text { text, .. } = block else { continue };
            if let Cow::Owned(clean) = self.clean(text)? {
                *text = clean;
                changed = true;
            }
        }
        Ok(changed)
    }

    /// Cleans one message in place; whether anything changed.
    fn clean_message(&self, message: &mut Message) -> Result<bool> {
        match message {
            Message::Human { content, .. } => self.clean_blocks(content),
            Message::Ai(reply) => self.clean_blocks(&mut reply.content),
            Message::Tool(result) => result.edit_text(|text| {
                Ok(match self.clean(text)? {
                    Cow::Borrowed(_) => None,
                    Cow::Owned(clean) => Some(clean),
                })
            }),
            Message::System { .. } | Message::Remove(_) => Ok(false),
        }
    }

    /// Cleans the messages at these positions; the new conversation if
    /// anything changed.
    fn clean_at(
        &self,
        messages: &[Message],
        positions: impl IntoIterator<Item = usize>,
    ) -> Result<Option<Vec<Message>>> {
        let mut updated: Option<Vec<Message>> = None;
        for i in positions {
            let Some(original) = messages.get(i) else { continue };
            let mut message = original.clone();
            if self.clean_message(&mut message)? {
                updated.get_or_insert_with(|| messages.to_vec())[i] = message;
            }
        }
        Ok(updated)
    }
}

fn last_ai(messages: &[Message]) -> Option<usize> {
    messages.iter().rposition(|m| matches!(m, Message::Ai(_)))
}

fn replace(messages: Option<Vec<Message>>) -> Hook {
    match messages {
        None => Hook::default(),
        Some(messages) => {
            AgentUpdate { replace_messages: Some(messages), ..AgentUpdate::default() }.into()
        }
    }
}

#[async_trait]
impl Middleware for Pii {
    fn name(&self) -> String {
        format!("PIIMiddleware[{}]", self.rule.pii_type)
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE.with_before_model().with_after_model()
    }

    /// Python's `transformers`: installed whenever output or tool results
    /// are checked.
    fn transformers(&self) -> Vec<StreamTransformerFactory> {
        if self.output || self.tool_results {
            vec![super::pii_stream::factory(self.rule.clone())]
        } else {
            Vec::new()
        }
    }

    /// Python's `before_model`: the last user message and the tool results
    /// after the last model reply.
    async fn before_model(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        let messages = &state.messages;
        if (!self.input && !self.tool_results) || messages.is_empty() {
            return Ok(Hook::default());
        }
        let mut positions = Vec::new();
        if self.input
            && let Some(i) = messages.iter().rposition(|m| matches!(m, Message::Human { .. }))
        {
            positions.push(i);
        }
        if self.tool_results
            && let Some(last) = last_ai(messages)
        {
            let tools =
                (last + 1..messages.len()).filter(|&i| matches!(messages[i], Message::Tool(_)));
            positions.extend(tools);
        }
        Ok(replace(self.clean_at(messages, positions)?))
    }

    /// Python's `after_model`: the text of the last model reply.
    async fn after_model(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        if !self.output {
            return Ok(Hook::default());
        }
        let Some(last) = last_ai(&state.messages) else { return Ok(Hook::default()) };
        Ok(replace(self.clean_at(&state.messages, [last])?))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn clean(kind: PiiKind, strategy: RedactionStrategy, text: &str) -> Result<String> {
        Pii::new(kind, strategy).unwrap().clean(text).map(Cow::into_owned)
    }

    #[test]
    fn formats_match_python() {
        use PiiKind::*;
        use RedactionStrategy::*;
        let redacted = [
            (Email, "yaz: ali.veli@ornek.com.tr!", "yaz: [REDACTED_EMAIL]!"),
            (Ip, "from 10.0.0.255, v1.2.3", "from [REDACTED_IP], v1.2.3"),
            (Mac, "00:1A:2b:3c:4d:5e", "[REDACTED_MAC_ADDRESS]"),
            (Url, "see https://a.example/x?y=1 ok", "see [REDACTED_URL] ok"),
            (CreditCard, "4242 4242 4242 4242", "[REDACTED_CREDIT_CARD]"),
            (CreditCard, "order 4242424242424243", "order 4242424242424243"),
        ];
        for (kind, text, expected) in redacted {
            assert_eq!(clean(kind, Redact, text).unwrap(), expected);
        }
        assert_eq!(clean(CreditCard, Mask, "4242-4242-4242-4242").unwrap(), "****-****-****-4242");
        assert_eq!(clean(Email, Mask, "a.b@mail.ex.com").unwrap(), "a.b@****.com");
        // The digest itself is checked in `redaction`.
        let hashed = clean(Email, Hash, "abc@example.com").unwrap();
        assert!(hashed.starts_with("<email_hash:") && hashed.len() == "<email_hash:>".len() + 8);
        assert_eq!(hashed, clean(Email, Hash, "abc@example.com").unwrap());
        let blocked = clean(Email, Block, "a@b.co").unwrap_err();
        assert!(blocked.to_string().contains("Detected 1 instance(s) of email in text content"));
        assert!(clean(Email, Block, "a at b").is_ok());
    }

    #[test]
    fn options_match_python() {
        let pii = Pii::new("email", RedactionStrategy::Redact).unwrap();
        assert_eq!(pii.name(), "PIIMiddleware[email]");
        assert!(pii.input && !pii.output && !pii.tool_results);
        assert!(Pii::new("ssn", RedactionStrategy::Redact).is_err());
        let ssn = Pii::custom("ssn", r"\d{3}-\d{2}-\d{4}", RedactionStrategy::Redact).unwrap();
        assert_eq!(ssn.clean("id 123-45-6789").unwrap(), "id [REDACTED_SSN]");
        let word = Pii::with_detector(
            "secret",
            |text: &str| {
                text.find("hunter2")
                    .map(|at| PiiMatch {
                        pii_type: String::new(),
                        value: "hunter2".into(),
                        start: at,
                        end: at + 7,
                    })
                    .into_iter()
                    .collect()
            },
            RedactionStrategy::Mask,
        )
        .unwrap();
        assert_eq!(word.clean("pw hunter2").unwrap(), "pw ****ter2");
    }
}

//! Keeping personal data away from the model.

use std::borrow::Cow;
use std::hash::{BuildHasher, RandomState};

use async_trait::async_trait;
use langchain_core::{AiMessage, ContentBlock, Error, Message, Result};
use langgraph::Context;
use regex::{Captures, Regex, RegexBuilder};

use super::{Hook, Middleware, ModelRequest, NextModel, NextTool, ToolRequest};
use crate::agents::{AgentState, AgentUpdate, ToolOutput};

/// Data that can be recognized by its form. Names and addresses cannot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PiiKind {
    /// Email addresses.
    Email,
    /// Card numbers with a valid check digit.
    CreditCard,
    /// IPv4 addresses.
    Ip,
    /// Hardware addresses.
    Mac,
    /// Web addresses.
    Url,
}

impl PiiKind {
    fn pattern(self) -> &'static str {
        match self {
            Self::Email => r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}",
            Self::CreditCard => r"\b(?:[0-9][ -]?){12,18}[0-9]\b",
            Self::Ip => {
                r"\b(?:(?:25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])\.){3}(?:25[0-5]|2[0-4][0-9]|1?[0-9]?[0-9])\b"
            }
            Self::Mac => r"\b(?:[0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b",
            Self::Url => r#"(?i)\bhttps?://[^\s<>"']+"#,
        }
    }

    /// Used in redacted text.
    fn label(self) -> &'static str {
        match self {
            Self::Email => "email",
            Self::CreditCard => "credit card",
            Self::Ip => "IP address",
            Self::Mac => "MAC address",
            Self::Url => "URL",
        }
    }

    /// Used in hash tokens.
    fn tag(self) -> &'static str {
        match self {
            Self::Email => "email",
            Self::CreditCard => "credit_card",
            Self::Ip => "ip",
            Self::Mac => "mac",
            Self::Url => "url",
        }
    }
}

/// What is looked for.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Detector {
    Builtin(PiiKind),
    /// A name given by the user, checked to be a short identifier.
    Custom(String),
}

impl Detector {
    fn label(&self) -> &str {
        match self {
            Self::Builtin(kind) => kind.label(),
            Self::Custom(name) => name,
        }
    }

    fn tag(&self) -> &str {
        match self {
            Self::Builtin(kind) => kind.tag(),
            Self::Custom(name) => name,
        }
    }
}

/// Largest compiled size of a custom pattern, so that a pattern cannot use
/// unbounded memory.
const PATTERN_SIZE_LIMIT: usize = 1 << 20;

/// What to do with a match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PiiStrategy {
    /// End the run with an error.
    Block,
    /// Replace it with its kind.
    Redact,
    /// Replace all but the last four letters and digits.
    Mask,
    /// Replace it with a token such as `<email_hash:1a2b3c4d>`, the same for the
    /// same value, so the model can still tell values apart and match them.
    ///
    /// The token comes from SipHash with a random key per middleware value
    /// (clones share it), so it cannot be computed back from short values such
    /// as phone numbers without the key. It is keyed but not a cryptographic
    /// MAC, and a new key is drawn on every [`Pii::new`], so tokens differ
    /// between agents and between runs of the program. Tokens have 32 bits;
    /// different values can rarely share one.
    Hash,
}

/// Finds personal data before the model sees it and before it is saved: by
/// default in user messages and tool results, optionally in model replies.
///
/// This reduces what leaks; it does not guarantee that nothing does. The input
/// checkpoint of a saved thread still holds the original message.
#[derive(Debug, Clone)]
pub struct Pii {
    detector: Detector,
    strategy: PiiStrategy,
    pattern: Regex,
    key: RandomState,
    input: bool,
    output: bool,
    tool_results: bool,
}

impl Pii {
    /// Creates the middleware for one kind of data.
    pub fn new(kind: PiiKind, strategy: PiiStrategy) -> Result<Self> {
        let pattern =
            Regex::new(kind.pattern()).map_err(|e| Error::Config(format!("bad pattern: {e}")))?;
        Ok(Self::with_detector(Detector::Builtin(kind), pattern, strategy))
    }

    /// Creates the middleware for data found by a regular expression. `name`
    /// (1 to 64 ASCII letters, digits, `_` or `-`) appears in redacted text and
    /// tokens. The pattern's compiled size is limited.
    pub fn custom(name: impl Into<String>, pattern: &str, strategy: PiiStrategy) -> Result<Self> {
        let name = name.into();
        let valid = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
        if name.is_empty() || name.len() > 64 || !name.chars().all(valid) {
            return Err(Error::Config(format!("bad detector name: {name:?}")));
        }
        let pattern = RegexBuilder::new(pattern)
            .size_limit(PATTERN_SIZE_LIMIT)
            .dfa_size_limit(PATTERN_SIZE_LIMIT)
            .build()
            .map_err(|e| Error::Config(format!("bad pattern for {name}: {e}")))?;
        Ok(Self::with_detector(Detector::Custom(name), pattern, strategy))
    }

    fn with_detector(detector: Detector, pattern: Regex, strategy: PiiStrategy) -> Self {
        let key = RandomState::new();
        Self { detector, strategy, pattern, key, input: true, output: false, tool_results: true }
    }

    /// Whether to check user messages. On by default.
    #[must_use]
    pub fn apply_to_input(mut self, apply: bool) -> Self {
        self.input = apply;
        self
    }

    /// Whether to check the text of model replies before they are saved. Off by
    /// default. Streamed tokens have already been sent by then, and tool call
    /// arguments are not changed.
    #[must_use]
    pub fn apply_to_output(mut self, apply: bool) -> Self {
        self.output = apply;
        self
    }

    /// Whether to check tool results. On by default.
    #[must_use]
    pub fn apply_to_tool_results(mut self, apply: bool) -> Self {
        self.tool_results = apply;
        self
    }

    /// Returns the cleaned text, borrowed if nothing was found.
    pub fn clean<'a>(&self, text: &'a str) -> Result<Cow<'a, str>> {
        let card = self.detector == Detector::Builtin(PiiKind::CreditCard);
        let matches = |found: &str| !card || valid_card(found);
        if self.strategy == PiiStrategy::Block {
            if self.pattern.find_iter(text).any(|found| matches(found.as_str())) {
                return Err(Error::InvalidInput(format!(
                    "the text contains a {}, which is not allowed",
                    self.detector.label()
                )));
            }
            return Ok(Cow::Borrowed(text));
        }
        Ok(self.pattern.replace_all(text, |found: &Captures<'_>| match &found[0] {
            other if !matches(other) => other.to_owned(),
            value => match self.strategy {
                PiiStrategy::Mask => mask(value),
                PiiStrategy::Hash => self.token(value),
                PiiStrategy::Block | PiiStrategy::Redact => {
                    format!("[{} removed]", self.detector.label())
                }
            },
        }))
    }

    fn token(&self, value: &str) -> String {
        let tag = self.detector.tag();
        let hash = self.key.hash_one((tag, value));
        format!("<{tag}_hash:{:08x}>", hash >> 32)
    }

    /// Cleans the text blocks of a message in place; whether anything changed.
    fn clean_blocks(&self, content: &mut [ContentBlock]) -> Result<bool> {
        let mut changed = false;
        for block in content {
            let ContentBlock::Text { text } = block else { continue };
            if let Cow::Owned(clean) = self.clean(text)? {
                *text = clean;
                changed = true;
            }
        }
        Ok(changed)
    }
}

/// The check digit rule of card numbers.
fn valid_card(number: &str) -> bool {
    let digits = number.bytes().rev().filter(u8::is_ascii_digit).map(|b| u32::from(b - b'0'));
    let sum: u32 = digits
        .enumerate()
        .map(|(i, digit)| match (i % 2, digit) {
            (0, digit) => digit,
            (_, digit @ 5..) => digit * 2 - 9,
            (_, digit) => digit * 2,
        })
        .sum();
    sum.is_multiple_of(10)
}

fn mask(value: &str) -> String {
    let hidden = value.chars().filter(|c| c.is_alphanumeric()).count().saturating_sub(4);
    let mut seen = 0;
    let hide = |c: char| {
        seen += usize::from(c.is_alphanumeric());
        if c.is_alphanumeric() && seen <= hidden { '*' } else { c }
    };
    value.chars().map(hide).collect()
}

#[async_trait]
impl Middleware for Pii {
    async fn before_agent(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        if !self.input {
            return Ok(Hook::default());
        }
        let mut messages = Cow::Borrowed(&state.messages);
        for (i, message) in state.messages.iter().enumerate() {
            let Message::Human { content } = message else { continue };
            for (j, block) in content.iter().enumerate() {
                let ContentBlock::Text { text } = block else { continue };
                if let Cow::Owned(clean) = self.clean(text)?
                    && let Message::Human { content } = &mut messages.to_mut()[i]
                {
                    content[j] = ContentBlock::text(clean);
                }
            }
        }
        Ok(match messages {
            Cow::Borrowed(_) => Hook::default(),
            Cow::Owned(messages) => {
                AgentUpdate { replace_messages: Some(messages), ..Default::default() }.into()
            }
        })
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        let mut reply = next.run(request).await?;
        if self.output {
            self.clean_blocks(&mut reply.content)?;
        }
        Ok(reply)
    }

    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        let mut output = next.run(request).await?;
        if !self.tool_results {
            return Ok(output);
        }
        match self.clean(&output.content) {
            Ok(Cow::Borrowed(_)) => {}
            Ok(Cow::Owned(clean)) => output.content = clean,
            // The tool has already run, so its effects must not be lost.
            Err(error) => {
                output.content = format!("the result was withheld: {error}");
                output.is_error = true;
            }
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_what_it_should_and_nothing_else() {
        let clean = |kind, strategy, text: &str| {
            Pii::new(kind, strategy).unwrap().clean(text).map(Cow::into_owned)
        };
        use PiiKind::*;
        use PiiStrategy::*;
        let redacted = [
            (Email, "yaz: ali.veli@ornek.com.tr!", "yaz: [email removed]!"),
            (Ip, "from 10.0.0.255, v1.2.3", "from [IP address removed], v1.2.3"),
            (Mac, "00:1A:2b:3c:4d:5e", "[MAC address removed]"),
            (Url, "see https://a.example/x?y=1 ok", "see [URL removed] ok"),
            (CreditCard, "4242 4242 4242 4242", "[credit card removed]"),
            (CreditCard, "order 4242424242424243", "order 4242424242424243"),
        ];
        for (kind, text, expected) in redacted {
            assert_eq!(clean(kind, Redact, text).unwrap(), expected);
        }
        let masked = clean(CreditCard, Mask, "4242-4242-4242-4242").unwrap();
        assert_eq!(masked, "****-****-****-4242");
        assert!(clean(Email, Block, "a@b.co").is_err());
        assert!(clean(Email, Block, "a at b").is_ok());
    }
}

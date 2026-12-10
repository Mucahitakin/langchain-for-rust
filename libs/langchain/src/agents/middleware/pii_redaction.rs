//! Hiding personal data from the model and putting it back in its replies.

use std::borrow::Cow;
use std::collections::HashMap;

use async_trait::async_trait;
use langchain_core::{AiMessage, ContentBlock, Error, Message, Result};
use regex::{Regex, RegexBuilder};
use serde_json::Value;

use super::{Middleware, ModelRequest, NextModel, Pii, PiiStrategy};

/// Largest compiled size of a pattern.
const PATTERN_SIZE_LIMIT: usize = 1 << 20;

#[derive(Debug, Clone)]
struct Rule {
    /// Upper case name used in markers.
    label: String,
    pattern: Regex,
}

/// Replaces matches of named regular expressions with markers such as
/// `[REDACTED_EMPLOYEE_ID_1]` in everything sent to the model, and puts the
/// original values back where the model's reply uses the markers, in text and
/// in tool call arguments.
///
/// Python LangChain has no such middleware; this is the counterpart of
/// LangChain.js's `piiRedactionMiddleware`. For Python's `PIIMiddleware` use
/// [`Pii`].
///
/// The saved conversation keeps the original values; only the model never sees
/// them. The same value gets the same marker within one model call. Rules added
/// with [`rule_with`](Self::rule_with) instead apply a [`PiiStrategy`] that is
/// not undone, with the output formats of [`Pii`] (and
/// [`PiiStrategy::Block`] fails the call). This complements
/// [`Pii`], which changes the saved conversation. Values the model writes out
/// in some other form are not found again.
#[derive(Debug, Clone, Default)]
pub struct PiiRedaction {
    rules: Vec<Rule>,
    fixed: Vec<Pii>,
}

/// Markers of one model call.
#[derive(Default)]
struct Markers {
    by_value: HashMap<(usize, String), String>,
    originals: Vec<(String, String)>,
}

fn check_name(name: &str) -> Result<()> {
    let valid = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
    if name.is_empty() || name.len() > 64 || !name.chars().all(valid) {
        return Err(Error::Config(format!("bad rule name: {name:?}")));
    }
    Ok(())
}

impl PiiRedaction {
    /// Creates the middleware with no rules.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a rule whose matches are replaced by markers and restored in
    /// replies. `name` has 1 to 64 ASCII letters, digits, `_` or `-`; the
    /// pattern's compiled size is limited.
    pub fn rule(mut self, name: &str, pattern: &str) -> Result<Self> {
        check_name(name)?;
        let pattern = RegexBuilder::new(pattern)
            .size_limit(PATTERN_SIZE_LIMIT)
            .dfa_size_limit(PATTERN_SIZE_LIMIT)
            .build()
            .map_err(|e| Error::Config(format!("bad pattern for {name}: {e}")))?;
        self.rules.push(Rule { label: name.to_ascii_uppercase(), pattern });
        Ok(self)
    }

    /// Adds a rule whose matches are changed by `strategy` and not restored.
    /// These rules apply before the restorable ones.
    pub fn rule_with(mut self, name: &str, pattern: &str, strategy: PiiStrategy) -> Result<Self> {
        check_name(name)?;
        self.fixed.push(Pii::custom(name, pattern, strategy)?);
        Ok(self)
    }

    /// Redacts one text.
    fn redact<'a>(&self, text: &'a str, markers: &mut Markers) -> Result<Cow<'a, str>> {
        let mut text = Cow::Borrowed(text);
        for pii in &self.fixed {
            if let Cow::Owned(clean) = pii.clean(&text)? {
                text = Cow::Owned(clean);
            }
        }
        // All matches at once, so that markers are never matched again. Earlier
        // starts win, then earlier rules.
        let mut found: Vec<(usize, usize, usize)> = Vec::new();
        for (rule, r) in self.rules.iter().enumerate() {
            found.extend(
                r.pattern
                    .find_iter(&text)
                    .filter(|m| !m.is_empty())
                    .map(|m| (m.start(), rule, m.end())),
            );
        }
        if found.is_empty() {
            return Ok(text);
        }
        found.sort_unstable();
        let mut out = String::with_capacity(text.len());
        let mut at = 0;
        for (start, rule, end) in found {
            if start < at {
                continue;
            }
            let value = &text[start..end];
            out.push_str(&text[at..start]);
            out.push_str(&markers.marker(rule, &self.rules[rule].label, value));
            at = end;
        }
        out.push_str(&text[at..]);
        Ok(Cow::Owned(out))
    }

    fn redact_blocks(&self, content: &mut [ContentBlock], markers: &mut Markers) -> Result<()> {
        for block in content {
            match block {
                ContentBlock::Text { text, .. } => {
                    if let Cow::Owned(clean) = self.redact(text, markers)? {
                        *text = clean;
                    }
                }
                ContentBlock::ToolCall(call) => self.redact_value(&mut call.args, markers)?,
                ContentBlock::InvalidToolCall { args, .. } => {
                    if let Cow::Owned(clean) = self.redact(args, markers)? {
                        *args = clean;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn redact_value(&self, value: &mut Value, markers: &mut Markers) -> Result<()> {
        match value {
            Value::String(text) => {
                if let Cow::Owned(clean) = self.redact(text, markers)? {
                    *text = clean;
                }
            }
            Value::Array(items) => {
                for item in items {
                    self.redact_value(item, markers)?;
                }
            }
            Value::Object(fields) => {
                for item in fields.values_mut() {
                    self.redact_value(item, markers)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn redact_message(&self, message: &mut Message, markers: &mut Markers) -> Result<()> {
        match message {
            Message::System { content, content_blocks, .. } => {
                if let Cow::Owned(clean) = self.redact(content, markers)? {
                    *content = clean;
                }
                self.redact_blocks(content_blocks, markers)?;
            }
            Message::Human { content, .. } => self.redact_blocks(content, markers)?,
            Message::Ai(reply) => self.redact_blocks(&mut reply.content, markers)?,
            Message::Tool(result) => {
                result.edit_text(|text| {
                    Ok::<_, langchain_core::Error>(match self.redact(text, markers)? {
                        Cow::Borrowed(_) => None,
                        Cow::Owned(clean) => Some(clean),
                    })
                })?;
            }
            Message::Remove(_) => {}
        }
        Ok(())
    }
}

impl Markers {
    fn marker(&mut self, rule: usize, label: &str, value: &str) -> String {
        if let Some(marker) = self.by_value.get(&(rule, value.to_owned())) {
            return marker.clone();
        }
        let marker = format!("[REDACTED_{label}_{}]", self.originals.len() + 1);
        self.by_value.insert((rule, value.to_owned()), marker.clone());
        self.originals.push((marker.clone(), value.to_owned()));
        marker
    }

    fn restore(&self, text: &mut String) {
        if !text.contains("[REDACTED_") {
            return;
        }
        // Markers end with `]`, so none is part of another.
        for (marker, value) in &self.originals {
            if text.contains(marker.as_str()) {
                *text = text.replace(marker.as_str(), value);
            }
        }
    }

    fn restore_value(&self, value: &mut Value) {
        match value {
            Value::String(text) => self.restore(text),
            Value::Array(items) => items.iter_mut().for_each(|v| self.restore_value(v)),
            Value::Object(fields) => fields.values_mut().for_each(|v| self.restore_value(v)),
            _ => {}
        }
    }

    fn restore_reply(&self, reply: &mut AiMessage) {
        if self.originals.is_empty() {
            return;
        }
        for block in &mut reply.content {
            match block {
                ContentBlock::Text { text, .. } => self.restore(text),
                ContentBlock::ToolCall(call) => self.restore_value(&mut call.args),
                ContentBlock::InvalidToolCall { args, .. } => self.restore(args),
                _ => {}
            }
        }
    }
}

#[async_trait]
impl Middleware for PiiRedaction {
    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE
    }

    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        if self.rules.is_empty() && self.fixed.is_empty() {
            return next.run(request).await;
        }
        let mut markers = Markers::default();
        if let Some(system) = &mut request.system_message {
            self.redact_message(system, &mut markers)?;
        }
        for message in &mut request.chat.messages {
            self.redact_message(message, &mut markers)?;
        }
        let mut reply = next.run(request).await?;
        markers.restore_reply(&mut reply);
        Ok(reply)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn markers_are_stable_and_never_matched_again() {
        let redaction = PiiRedaction::new()
            .rule("employee_id", r"EMP-\d+")
            .unwrap()
            .rule("digits", r"\d+")
            .unwrap();
        let mut markers = Markers::default();
        let text = redaction.redact("EMP-12 met EMP-12 at 7", &mut markers).unwrap();
        assert_eq!(
            text,
            "[REDACTED_EMPLOYEE_ID_1] met [REDACTED_EMPLOYEE_ID_1] at [REDACTED_DIGITS_2]"
        );
        let mut back = text.into_owned();
        markers.restore(&mut back);
        assert_eq!(back, "EMP-12 met EMP-12 at 7");
        assert!(PiiRedaction::new().rule("bad name", "x").is_err());
    }
}

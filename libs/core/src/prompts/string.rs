//! Text templates.

use super::PromptArgs;
use crate::runnables::Runnable;
use crate::{Error, Result};

#[derive(Debug, Clone, PartialEq)]
enum Segment {
    Literal(String),
    Variable(String),
}

/// A template parsed once and rendered many times.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptTemplate {
    segments: Vec<Segment>,
}

impl PromptTemplate {
    /// Parses a template.
    pub fn new(template: &str) -> Result<Self> {
        let mut segments = Vec::new();
        let mut literal = String::new();
        let mut rest = template;
        while let Some(at) = rest.find(['{', '}']) {
            literal.push_str(&rest[..at]);
            let tail = &rest[at..];
            if tail.starts_with("{{") || tail.starts_with("}}") {
                literal.push_str(&tail[..1]);
                rest = &tail[2..];
                continue;
            }
            let name = tail
                .strip_prefix('{')
                .and_then(|t| t.split_once('}'))
                .map(|(name, _)| name)
                .filter(|name| is_identifier(name))
                .ok_or_else(|| {
                    Error::Template(format!(
                        "unexpected brace at byte {}; write {{{{ or }}}} for a literal brace",
                        template.len() - tail.len()
                    ))
                })?;
            if !literal.is_empty() {
                segments.push(Segment::Literal(std::mem::take(&mut literal)));
            }
            segments.push(Segment::Variable(name.to_owned()));
            rest = &tail[name.len() + 2..];
        }
        literal.push_str(rest);
        if !literal.is_empty() {
            segments.push(Segment::Literal(literal));
        }
        Ok(Self { segments })
    }

    /// Variable names in order of appearance, possibly repeated.
    pub fn variables(&self) -> impl Iterator<Item = &str> {
        self.segments.iter().filter_map(|s| match s {
            Segment::Variable(name) => Some(name.as_str()),
            Segment::Literal(_) => None,
        })
    }

    /// Distinct variable names, sorted, as Python's
    /// `PromptTemplate.from_template(...).input_variables`.
    pub fn input_variables(&self) -> Vec<String> {
        let mut names: Vec<String> = self.variables().map(str::to_owned).collect();
        names.sort();
        names.dedup();
        names
    }

    /// Whether the template is the empty string.
    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    /// Fills the template. A missing variable is an error.
    pub fn format(&self, args: &PromptArgs) -> Result<String> {
        let parts = self
            .segments
            .iter()
            .map(|segment| match segment {
                Segment::Literal(text) => Ok(text.as_str()),
                Segment::Variable(name) => {
                    args.text.get(name).map(String::as_str).ok_or_else(|| {
                        // Python's `_validate_input` raises this with
                        // `INVALID_PROMPT_INPUT`.
                        Error::Template(crate::error::create_message(
                            &format!("missing variable `{name}`"),
                            crate::ErrorCode::InvalidPromptInput,
                        ))
                    })
                }
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(parts.concat())
    }
}

impl Runnable for PromptTemplate {
    type Input = PromptArgs;
    type Output = String;

    async fn invoke(&self, input: PromptArgs) -> Result<String> {
        self.format(&input)
    }
}

pub(super) fn is_identifier(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next().is_some_and(|c| c.is_alphabetic() || c == '_')
        && chars.all(|c| c.is_alphanumeric() || c == '_')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(template: &str, args: PromptArgs) -> Result<String> {
        PromptTemplate::new(template)?.format(&args)
    }

    #[test]
    fn substitutes_and_unescapes() {
        let args = PromptArgs::from([("isim", "Ayşe"), ("x", "1")]);
        assert_eq!(render("Selam {isim}! {{\"a\": {x}}}", args).unwrap(), "Selam Ayşe! {\"a\": 1}");
    }

    #[test]
    fn inserted_values_are_not_templates() {
        let args = PromptArgs::from([("a", "{b} {{"), ("b", "secret")]);
        assert_eq!(render("{a}", args).unwrap(), "{b} {{");
    }

    #[test]
    fn rejects_everything_but_plain_names() {
        for bad in ["{", "}", "{}", "{a.b}", "{a[0]}", "{a!r}", "{a:>9}", "{0}", "{a", "x } y"] {
            assert!(PromptTemplate::new(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn missing_variable_is_an_error() {
        assert!(render("{a}", PromptArgs::new()).is_err());
    }
}

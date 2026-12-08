//! List parsers. Python's `langchain_core.output_parsers.list`.

use std::sync::Arc;

use futures::StreamExt;
use futures::stream::{self, BoxStream};
use regex::Regex;

use super::{BaseOutputParser, BaseTransformOutputParser};
use crate::{Error, Result};

/// Python's `csv.field_size_limit()` default.
const FIELD_SIZE_LIMIT: usize = 131_072;

/// Splits comma separated values the way Python's `csv.reader` does with
/// `skipinitialspace=True`: quotes group text with commas, `""` is a literal
/// quote, spaces after a comma are dropped, and every line adds its values.
/// Returns `None` where `csv.reader` raises `csv.Error`.
fn csv_values(text: &str) -> Option<Vec<String>> {
    #[derive(PartialEq, Clone, Copy)]
    enum State {
        StartRecord,
        StartField,
        InField,
        InQuotedField,
        QuoteInQuotedField,
        EatCrnl,
    }
    #[derive(Clone, Copy)]
    enum Input {
        Char(char),
        EndOfLine,
    }

    let mut values = Vec::new();
    let mut record: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut field_len = 0usize;
    let mut state = State::StartRecord;
    let save = |record: &mut Vec<String>, field: &mut String, field_len: &mut usize| {
        record.push(std::mem::take(field));
        *field_len = 0;
    };
    let add = |field: &mut String, field_len: &mut usize, c: char| -> Option<()> {
        if *field_len >= FIELD_SIZE_LIMIT {
            return None;
        }
        field.push(c);
        *field_len += 1;
        Some(())
    };
    for line in text.split_inclusive('\n') {
        let inputs = line.chars().map(Input::Char).chain([Input::EndOfLine]);
        for input in inputs {
            let is_newline = matches!(input, Input::Char('\n' | '\r'));
            let is_eol = matches!(input, Input::EndOfLine);
            let line_end = if is_eol { State::StartRecord } else { State::EatCrnl };
            if state == State::StartRecord {
                if is_eol {
                    continue;
                }
                if is_newline {
                    state = State::EatCrnl;
                    continue;
                }
                state = State::StartField;
            }
            match state {
                State::StartRecord => {}
                State::StartField => match input {
                    _ if is_newline || is_eol => {
                        save(&mut record, &mut field, &mut field_len);
                        state = line_end;
                    }
                    Input::Char('"') => state = State::InQuotedField,
                    Input::Char(' ') => {}
                    Input::Char(',') => save(&mut record, &mut field, &mut field_len),
                    Input::Char(c) => {
                        add(&mut field, &mut field_len, c)?;
                        state = State::InField;
                    }
                    Input::EndOfLine => {}
                },
                State::InField => match input {
                    _ if is_newline || is_eol => {
                        save(&mut record, &mut field, &mut field_len);
                        state = line_end;
                    }
                    Input::Char(',') => {
                        save(&mut record, &mut field, &mut field_len);
                        state = State::StartField;
                    }
                    Input::Char(c) => add(&mut field, &mut field_len, c)?,
                    Input::EndOfLine => {}
                },
                State::InQuotedField => match input {
                    Input::EndOfLine => {}
                    Input::Char('"') => state = State::QuoteInQuotedField,
                    Input::Char(c) => add(&mut field, &mut field_len, c)?,
                },
                State::QuoteInQuotedField => match input {
                    Input::Char('"') => {
                        add(&mut field, &mut field_len, '"')?;
                        state = State::InQuotedField;
                    }
                    Input::Char(',') => {
                        save(&mut record, &mut field, &mut field_len);
                        state = State::StartField;
                    }
                    _ if is_newline || is_eol => {
                        save(&mut record, &mut field, &mut field_len);
                        state = line_end;
                    }
                    Input::Char(c) => {
                        add(&mut field, &mut field_len, c)?;
                        state = State::InField;
                    }
                    Input::EndOfLine => {}
                },
                State::EatCrnl => match input {
                    _ if is_newline => {}
                    Input::EndOfLine => state = State::StartRecord,
                    Input::Char(_) => return None,
                },
            }
        }
        if state == State::StartRecord {
            values.append(&mut record);
        }
    }
    if field_len != 0 || state == State::InQuotedField {
        save(&mut record, &mut field, &mut field_len);
        values.append(&mut record);
    }
    Some(values)
}

/// Parses a comma separated list. Python's `CommaSeparatedListOutputParser`.
///
/// Values are read with Python's CSV rules (quotes, `""`, leading spaces
/// dropped, empty values kept); text that the CSV reader rejects is split on
/// commas and each part trimmed, as in Python.
#[derive(Debug, Clone, Copy, Default)]
pub struct CommaSeparatedListOutputParser;

/// The former name of [`CommaSeparatedListOutputParser`].
pub type CommaSeparatedListParser = CommaSeparatedListOutputParser;

impl CommaSeparatedListOutputParser {
    /// Python's format instructions.
    pub const FORMAT_INSTRUCTIONS: &str = "Your response should be a list of comma separated values, eg: `foo, bar, baz` or `foo,bar,baz`";
}

impl BaseOutputParser for CommaSeparatedListOutputParser {
    type Output = Vec<String>;

    fn parse(&self, text: &str) -> Result<Vec<String>> {
        Ok(csv_values(text)
            .unwrap_or_else(|| text.split(',').map(|part| part.trim().to_owned()).collect()))
    }

    fn format_instructions(&self) -> Result<String> {
        Ok(Self::FORMAT_INSTRUCTIONS.to_owned())
    }
}

impl BaseTransformOutputParser for CommaSeparatedListOutputParser {
    /// One item per chunk, as Python yields `[item]`.
    type Chunk = Vec<String>;

    fn transform(
        &self,
        input: BoxStream<'static, Result<String>>,
    ) -> BoxStream<'static, Result<Vec<String>>> {
        list_transform(
            input,
            move |buffer: &mut String| {
                let parts = csv_values(buffer)
                    .unwrap_or_else(|| buffer.split(',').map(|p| p.trim().to_owned()).collect());
                if parts.len() > 1 {
                    let mut parts = parts;
                    let last = parts.pop().unwrap_or_default();
                    *buffer = last;
                    parts
                } else {
                    Vec::new()
                }
            },
            |buffer: &str| {
                csv_values(buffer)
                    .unwrap_or_else(|| buffer.split(',').map(|p| p.trim().to_owned()).collect())
            },
        )
    }
}

/// Yields complete items as text arrives, then the rest at the end. Python's
/// `ListOutputParser._transform`.
fn list_transform(
    input: BoxStream<'static, Result<String>>,
    take_complete: impl Fn(&mut String) -> Vec<String> + Send + 'static,
    parse_rest: impl Fn(&str) -> Vec<String> + Send + 'static,
) -> BoxStream<'static, Result<Vec<String>>> {
    let state = (input, String::new(), take_complete, parse_rest);
    stream::unfold(Some(state), |state| async move {
        let (mut input, mut buffer, take_complete, parse_rest) = state?;
        match input.next().await {
            Some(Ok(chunk)) => {
                buffer.push_str(&chunk);
                let items = take_complete(&mut buffer);
                Some((
                    items.into_iter().map(Ok).collect::<Vec<_>>(),
                    Some((input, buffer, take_complete, parse_rest)),
                ))
            }
            Some(Err(e)) => Some((vec![Err(e)], None)),
            None => Some((parse_rest(&buffer).into_iter().map(Ok).collect(), None)),
        }
    })
    .flat_map(stream::iter)
    .map(|item| item.map(|text| vec![text]))
    .boxed()
}

/// A list parser driven by a regex whose first group is one item.
#[derive(Debug, Clone)]
struct PatternList(Option<Arc<Regex>>);

impl PatternList {
    fn new(pattern: &str) -> Result<Self> {
        Regex::new(pattern)
            .map(|regex| Self(Some(Arc::new(regex))))
            .map_err(|e| Error::InvalidInput(format!("invalid pattern: {e}")))
    }

    /// A built-in pattern, which always compiles.
    fn constant(pattern: &str) -> Self {
        Self(Regex::new(pattern).ok().map(Arc::new))
    }

    fn findall(&self, text: &str) -> Vec<String> {
        let Some(regex) = &self.0 else { return Vec::new() };
        regex
            .captures_iter(text)
            .map(|caps| caps.get(1).map_or_else(String::new, |m| m.as_str().to_owned()))
            .collect()
    }

    fn transform(
        &self,
        input: BoxStream<'static, Result<String>>,
    ) -> BoxStream<'static, Result<Vec<String>>> {
        let (complete, rest) = (self.clone(), self.clone());
        list_transform(
            input,
            move |buffer: &mut String| {
                let Some(regex) = &complete.0 else { return Vec::new() };
                let matches: Vec<_> = regex.captures_iter(buffer).collect();
                let Some((_, done)) = matches.split_last() else { return Vec::new() };
                let mut done_at = 0;
                let items = done
                    .iter()
                    .map(|caps| {
                        done_at = caps.get(0).map_or(done_at, |m| m.end());
                        caps.get(1).map_or_else(String::new, |m| m.as_str().to_owned())
                    })
                    .collect();
                buffer.drain(..done_at);
                items
            },
            move |buffer: &str| rest.findall(buffer),
        )
    }
}

/// Parses a numbered list. Python's `NumberedListOutputParser`.
#[derive(Debug, Clone)]
pub struct NumberedListOutputParser {
    pattern: PatternList,
}

impl NumberedListOutputParser {
    /// Python's default pattern.
    pub const PATTERN: &str = r"\d+\.\s([^\n]+)";
    /// Python's format instructions.
    pub const FORMAT_INSTRUCTIONS: &str = "Your response should be a numbered list with each item on a new line. For example: \n\n1. foo\n\n2. bar\n\n3. baz";

    /// Creates a parser with the default pattern.
    pub fn new() -> Self {
        Self { pattern: PatternList::constant(Self::PATTERN) }
    }

    /// Uses another pattern; its first group is one item.
    pub fn with_pattern(pattern: &str) -> Result<Self> {
        Ok(Self { pattern: PatternList::new(pattern)? })
    }
}

impl Default for NumberedListOutputParser {
    fn default() -> Self {
        Self::new()
    }
}

impl BaseOutputParser for NumberedListOutputParser {
    type Output = Vec<String>;

    fn parse(&self, text: &str) -> Result<Vec<String>> {
        Ok(self.pattern.findall(text))
    }

    fn format_instructions(&self) -> Result<String> {
        Ok(Self::FORMAT_INSTRUCTIONS.to_owned())
    }
}

impl BaseTransformOutputParser for NumberedListOutputParser {
    /// One item per chunk, as Python yields `[item]`.
    type Chunk = Vec<String>;

    fn transform(
        &self,
        input: BoxStream<'static, Result<String>>,
    ) -> BoxStream<'static, Result<Vec<String>>> {
        self.pattern.transform(input)
    }
}

/// Parses a Markdown bullet list. Python's `MarkdownListOutputParser`.
#[derive(Debug, Clone)]
pub struct MarkdownListOutputParser {
    pattern: PatternList,
}

impl MarkdownListOutputParser {
    /// Python's default pattern, applied with `re.MULTILINE`.
    pub const PATTERN: &str = r"(?m)^\s*[-*]\s([^\n]+)$";
    /// Python's format instructions.
    pub const FORMAT_INSTRUCTIONS: &str =
        "Your response should be a markdown list, eg: `- foo\n- bar\n- baz`";

    /// Creates a parser with the default pattern.
    pub fn new() -> Self {
        Self { pattern: PatternList::constant(Self::PATTERN) }
    }

    /// Uses another pattern; its first group is one item.
    pub fn with_pattern(pattern: &str) -> Result<Self> {
        Ok(Self { pattern: PatternList::new(pattern)? })
    }
}

impl Default for MarkdownListOutputParser {
    fn default() -> Self {
        Self::new()
    }
}

impl BaseOutputParser for MarkdownListOutputParser {
    type Output = Vec<String>;

    fn parse(&self, text: &str) -> Result<Vec<String>> {
        Ok(self.pattern.findall(text))
    }

    fn format_instructions(&self) -> Result<String> {
        Ok(Self::FORMAT_INSTRUCTIONS.to_owned())
    }
}

impl BaseTransformOutputParser for MarkdownListOutputParser {
    /// One item per chunk, as Python yields `[item]`.
    type Chunk = Vec<String>;

    fn transform(
        &self,
        input: BoxStream<'static, Result<String>>,
    ) -> BoxStream<'static, Result<Vec<String>>> {
        self.pattern.transform(input)
    }
}

#[cfg(test)]
mod tests {
    use futures::TryStreamExt;

    use super::*;

    fn csv(text: &str) -> Vec<String> {
        CommaSeparatedListOutputParser.parse(text).unwrap()
    }

    #[test]
    fn comma_separated_follows_python_csv() {
        assert_eq!(csv("foo, bar, baz"), ["foo", "bar", "baz"]);
        assert_eq!(csv("foo,bar,baz"), ["foo", "bar", "baz"]);
        assert_eq!(csv("a,,b"), ["a", "", "b"]);
        assert_eq!(csv("a ,b"), ["a ", "b"]);
        assert_eq!(csv("\"a, b\", c"), ["a, b", "c"]);
        assert_eq!(csv("\"say \"\"hi\"\"\",x"), ["say \"hi\"", "x"]);
        assert_eq!(csv("a,b\nc\n\nd"), ["a", "b", "c", "d"]);
        assert_eq!(csv("a,\"b"), ["a", "b"]);
        assert_eq!(csv(""), Vec::<String>::new());
        assert_eq!(csv("a,"), ["a", ""]);
        // csv.Error falls back to a plain split.
        assert_eq!(csv("a\rb, c"), ["a\rb", "c"]);
    }

    #[test]
    fn numbered_and_markdown() {
        let numbered = NumberedListOutputParser::new();
        assert_eq!(numbered.parse("1. foo\n\n2. bar\n3. baz").unwrap(), ["foo", "bar", "baz"]);
        let markdown = MarkdownListOutputParser::new();
        assert_eq!(markdown.parse("- foo\n  * bar\n-baz\n- qux").unwrap(), ["foo", "bar", "qux"]);
    }

    async fn streamed<P: BaseTransformOutputParser<Chunk = Vec<String>>>(
        parser: &P,
        chunks: &[&str],
    ) -> Vec<Vec<String>> {
        let input = stream::iter(chunks.iter().map(|c| Ok((*c).to_owned())).collect::<Vec<_>>());
        parser.transform(input.boxed()).try_collect().await.unwrap()
    }

    #[tokio::test]
    async fn streams_items() {
        let items = streamed(&CommaSeparatedListOutputParser, &["fo", "o, b", "ar,", " baz"]).await;
        assert_eq!(items, [vec!["foo"], vec!["bar"], vec!["baz"]]);
        let items = streamed(&NumberedListOutputParser::new(), &["1. a\n2.", " b\n3. c"]).await;
        assert_eq!(items, [vec!["a"], vec!["b"], vec!["c"]]);
    }
}

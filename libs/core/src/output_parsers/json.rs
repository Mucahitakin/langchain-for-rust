//! JSON parsing as LangChain does it: Markdown fences, partial documents, and
//! streaming. Python's `langchain_core.output_parsers.json` and
//! `langchain_core.utils.json`.

use std::marker::PhantomData;
use std::sync::LazyLock;

use futures::StreamExt;
use futures::stream::{self, BoxStream};
use regex::{Captures, Regex};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use super::format_instructions::JSON_FORMAT_INSTRUCTIONS;
use super::{BaseOutputParser, BaseTransformOutputParser};
use crate::utils::plain_schema;
use crate::utils::python::{json_dumps, repr_value};
use crate::{Error, Result};

/// Why JSON text could not be decoded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JsonError {
    /// The text is not JSON. Python's `JSONDecodeError`; callers fall back.
    Decode(String),
    /// The document nests too deeply. Python raises `RecursionError`, which
    /// no LangChain caller catches.
    TooDeep(String),
}

impl std::fmt::Display for JsonError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Decode(message) | Self::TooDeep(message) => f.write_str(message),
        }
    }
}

/// Python's `json.loads(text, strict=False)`: control characters are allowed
/// inside strings, and `NaN`, `Infinity` and `-Infinity` are accepted.
///
/// A [`Value`] cannot hold a non-finite float, so those become the
/// [`PYTHON_FLOAT_KEY`](crate::utils::python::PYTHON_FLOAT_KEY) object,
/// which the writers of Python's JSON turn back into the float.
pub fn loads(text: &str) -> std::result::Result<Value, JsonError> {
    from_str(&escape_control_characters(text))
}

/// Python's `json.loads(text)` with its default `strict=True`: like
/// [`loads`], but a raw control character inside a string is an error.
pub fn loads_strict(text: &str) -> std::result::Result<Value, JsonError> {
    from_str(text)
}

fn from_str(text: &str) -> std::result::Result<Value, JsonError> {
    serde_json::from_str(&replace_non_finite(text)).map_err(|e| {
        let message = e.to_string();
        if message.starts_with("recursion limit exceeded") {
            JsonError::TooDeep(message)
        } else {
            JsonError::Decode(message)
        }
    })
}

/// Escapes raw control characters inside JSON strings, which Python accepts
/// with `strict=False` and serde rejects.
fn escape_control_characters(text: &str) -> std::borrow::Cow<'_, str> {
    if !text.chars().any(|c| c < ' ') {
        return text.into();
    }
    let mut out = String::with_capacity(text.len() + 8);
    let (mut inside, mut escaped) = (false, false);
    for c in text.chars() {
        if inside {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                inside = false;
            } else if c < ' ' {
                out.push_str(&format!("\\u{:04x}", u32::from(c)));
                continue;
            }
        } else if c == '"' {
            inside = true;
        }
        out.push(c);
    }
    out.into()
}

/// `NaN`, `Infinity` and `-Infinity` outside strings as the
/// [`PYTHON_FLOAT_KEY`](crate::utils::python::PYTHON_FLOAT_KEY) object.
/// Outside a string a letter is never valid JSON, so nothing valid changes.
fn replace_non_finite(text: &str) -> std::borrow::Cow<'_, str> {
    if !(text.contains("NaN") || text.contains("Infinity")) {
        return text.into();
    }
    let mut out = String::with_capacity(text.len());
    let (mut inside, mut escaped) = (false, false);
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if inside {
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                inside = false;
            }
        } else if c == '"' {
            inside = true;
        } else if let Some(token) =
            ["NaN", "Infinity", "-Infinity"].into_iter().find(|t| rest.starts_with(t))
        {
            out.push_str(&format!(
                "{{\"{}\": \"{token}\"}}",
                crate::utils::python::PYTHON_FLOAT_KEY
            ));
            rest = &rest[token.len()..];
            continue;
        }
        out.push(c);
        rest = &rest[c.len_utf8()..];
    }
    out.into()
}

/// Parses JSON that may be cut off, closing open strings, arrays, and objects
/// and dropping trailing characters until it parses. Python's
/// `parse_partial_json`.
///
/// Returns `Value::Null` (Python's `None`) when a closing bracket does not
/// match, and the original decode error when nothing parses.
pub fn parse_partial_json(text: &str) -> std::result::Result<Value, JsonError> {
    match loads(text) {
        Ok(value) => return Ok(value),
        Err(error @ JsonError::TooDeep(_)) => return Err(error),
        Err(JsonError::Decode(_)) => {}
    }
    // Python keeps the escape it writes for a newline as one list item, so a
    // later pop removes it whole.
    let mut new_chars: Vec<Piece> = Vec::with_capacity(text.len());
    let mut closers: Vec<char> = Vec::new();
    let (mut inside, mut escaped) = (false, false);
    for c in text.chars() {
        let mut piece = Piece::Char(c);
        if inside {
            if c == '"' && !escaped {
                inside = false;
            } else if c == '\n' && !escaped {
                piece = Piece::Newline;
            } else if c == '\\' {
                escaped = !escaped;
            } else {
                escaped = false;
            }
        } else if c == '"' {
            inside = true;
            escaped = false;
        } else if c == '{' {
            closers.push('}');
        } else if c == '[' {
            closers.push(']');
        } else if c == '}' || c == ']' {
            if closers.last() == Some(&c) {
                closers.pop();
            } else {
                return Ok(Value::Null);
            }
        }
        new_chars.push(piece);
    }
    if inside {
        if escaped {
            new_chars.pop();
        }
        new_chars.push(Piece::Char('"'));
    }
    let suffix: String = closers.iter().rev().collect();
    while !new_chars.is_empty() {
        let mut candidate = String::with_capacity(new_chars.len() + suffix.len());
        for piece in &new_chars {
            match piece {
                Piece::Char(c) => candidate.push(*c),
                Piece::Newline => candidate.push_str("\\n"),
            }
        }
        candidate.push_str(&suffix);
        match loads(&candidate) {
            Ok(value) => return Ok(value),
            Err(error @ JsonError::TooDeep(_)) => return Err(error),
            Err(JsonError::Decode(_)) => {
                new_chars.pop();
            }
        }
    }
    loads(text)
}

enum Piece {
    Char(char),
    Newline,
}

static JSON_MARKDOWN: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?s)```(json)?(.*)").ok());
static ACTION_INPUT: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r#"(?s)("action_input":\s*")(.*?)(")"#).ok());

const JSON_STRIP_CHARS: &[char] = &[' ', '\n', '\r', '\t', '`'];

/// Escapes newlines and tabs in an `"action_input"` string. Python's
/// `_custom_parser`.
fn custom_parser(text: &str) -> std::borrow::Cow<'_, str> {
    let Some(pattern) = ACTION_INPUT.as_ref() else { return text.into() };
    pattern.replace_all(text, |caps: &Captures<'_>| {
        let value = caps[2].replace('\n', "\\n").replace('\r', "\\r").replace('\t', "\\t");
        format!("{}{}{}", &caps[1], value, &caps[3])
    })
}

fn parse_json(text: &str) -> std::result::Result<Value, JsonError> {
    let text = text.trim_matches(JSON_STRIP_CHARS);
    parse_partial_json(&custom_parser(text))
}

/// Parses JSON from a reply that may wrap it in a Markdown code fence.
/// Python's `parse_json_markdown`.
pub fn parse_json_markdown(text: &str) -> std::result::Result<Value, JsonError> {
    match parse_json(text) {
        Ok(value) => Ok(value),
        Err(error @ JsonError::TooDeep(_)) => Err(error),
        Err(JsonError::Decode(_)) => {
            let inner = JSON_MARKDOWN
                .as_ref()
                .and_then(|pattern| pattern.captures(text))
                .and_then(|caps| caps.get(2))
                .map_or(text, |m| m.as_str());
            parse_json(inner)
        }
    }
}

/// Parses a JSON object from Markdown and checks that it has every expected
/// key. Python's `parse_and_check_json_markdown`.
pub fn parse_and_check_json_markdown(
    text: &str,
    expected_keys: &[impl AsRef<str>],
) -> Result<Map<String, Value>> {
    let value = parse_json_markdown(text)
        .map_err(|e| Error::Parse(format!("Got invalid JSON object. Error: {e}")))?;
    let object = match value {
        Value::Object(object) if !object.contains_key(crate::utils::python::PYTHON_FLOAT_KEY) => {
            object
        }
        value => {
            return Err(Error::Parse(format!(
                "Expected JSON object (dict), but got: {}. ",
                python_type_name(&value)
            )));
        }
    };
    for key in expected_keys {
        let key = key.as_ref();
        if !object.contains_key(key) {
            return Err(Error::Parse(format!(
                "Got invalid return object. Expected key `{key}` to be present, but got {}",
                repr_value(&Value::Object(object.clone()))
            )));
        }
    }
    Ok(object)
}

pub(crate) fn python_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) if !crate::utils::python::is_dict(value) => "float",
        Value::Object(_) => "dict",
    }
}

/// The JSON Schema of `T` as LangChain shows it in format instructions: the
/// top-level `title` and `type` removed, rendered like `json.dumps`.
pub(crate) fn reduced_schema_text<T: JsonSchema>() -> String {
    let mut schema = plain_schema::<T>();
    if let Some(object) = schema.as_object_mut() {
        object.remove("title");
        object.remove("type");
    }
    json_dumps(&schema)
}

/// Parses a reply as JSON. Python's `JsonOutputParser` (also exported there
/// as `SimpleJsonOutputParser`).
///
/// The text may be wrapped in a Markdown fence and may be cut off: an
/// unfinished document is completed as far as possible, as LangChain does.
/// The value is then deserialized into `T`; with the default
/// [`Value`] the result is exactly Python's.
///
/// Differences from Python: `NaN`, `Infinity` and `-Infinity` become
/// the `{"$python_float": ...}` object (see [`loads`]), integers beyond 64 bits become floats, and documents nested deeper than 128 levels
/// fail (Python's limit is about 1000).
#[derive(Debug)]
pub struct JsonOutputParser<T = Value> {
    schema: Option<String>,
    output: PhantomData<fn() -> T>,
}

impl<T> Clone for JsonOutputParser<T> {
    fn clone(&self) -> Self {
        Self { schema: self.schema.clone(), output: PhantomData }
    }
}

impl<T> Default for JsonOutputParser<T> {
    fn default() -> Self {
        Self { schema: None, output: PhantomData }
    }
}

/// Python's name for [`JsonOutputParser`].
pub type SimpleJsonOutputParser<T = Value> = JsonOutputParser<T>;

impl<T> JsonOutputParser<T> {
    /// Creates a parser without a schema. Python's `JsonOutputParser()`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Shows the JSON Schema of `S` in the format instructions. Python's
    /// `JsonOutputParser(pydantic_object=S)`.
    #[must_use]
    pub fn with_schema_of<S: JsonSchema>(mut self) -> Self {
        self.schema = Some(reduced_schema_text::<S>());
        self
    }
}

impl<T: DeserializeOwned> JsonOutputParser<T> {
    /// Like [`parse`](BaseOutputParser::parse), but when that fails also
    /// accepts the first JSON value inside surrounding prose, as in
    /// `The answer is {"x": 1}.` Python has no such fallback.
    pub fn parse_lenient(&self, text: &str) -> Result<T> {
        match self.parse_value(text).and_then(deserialize) {
            Ok(value) => Ok(value),
            Err(error) => {
                let text = text.trim();
                let candidate = if text.starts_with(['{', '[']) { text } else { embedded(text) };
                serde_json::Deserializer::from_str(candidate)
                    .into_iter::<T>()
                    .next()
                    .and_then(std::result::Result::ok)
                    .ok_or(error)
            }
        }
    }

    fn parse_value(&self, text: &str) -> Result<Value> {
        let text = text.trim();
        parse_json_markdown(text).map_err(|e| match e {
            JsonError::Decode(_) => Error::Parse(format!("Invalid json output: {text}")),
            JsonError::TooDeep(message) => Error::Parse(message),
        })
    }
}

fn deserialize<T: DeserializeOwned>(value: Value) -> Result<T> {
    crate::utils::python::from_value(value).map_err(|e| Error::Parse(e.to_string()))
}

fn embedded(text: &str) -> &str {
    let inside_fence = text.split_once("```").map(|(_, rest)| {
        let rest = rest.strip_prefix("json").or(rest.strip_prefix("JSON")).unwrap_or(rest);
        rest.trim_start()
    });
    if let Some(body) = inside_fence.filter(|b| b.starts_with(['{', '['])) {
        return body;
    }
    text.find(['{', '[']).map_or(text, |at| &text[at..])
}

impl<T: DeserializeOwned + Send> BaseOutputParser for JsonOutputParser<T> {
    type Output = T;

    fn parse(&self, text: &str) -> Result<T> {
        deserialize(self.parse_value(text)?)
    }

    /// Fails with [`Error::ModelRefusal`] when the model refused (see
    /// [`raise_if_refused`](super::raise_if_refused)), then parses the text.
    fn parse_message(&self, message: &crate::messages::AiMessage) -> Result<T> {
        super::refusal::raise_if_refused(message)?;
        self.parse(&message.text())
    }

    fn format_instructions(&self) -> Result<String> {
        Ok(match &self.schema {
            None => "Return a JSON object.".to_owned(),
            Some(schema) => JSON_FORMAT_INSTRUCTIONS.replace("{schema}", schema),
        })
    }
}

/// Parses accumulated text as partial JSON, `None` when it does not parse
/// yet. Python's `parse_result(..., partial=True)`.
pub(crate) fn parse_partial_value(text: &str) -> Option<Value> {
    parse_json_markdown(text.trim()).ok().filter(|value| !value.is_null())
}

/// Accumulates text chunks and yields each new distinct partial parse that
/// `convert` accepts. Python's `BaseCumulativeTransformOutputParser`.
pub(crate) fn cumulative_transform<O: Send + 'static>(
    input: BoxStream<'static, Result<String>>,
    convert: impl Fn(&Value) -> Option<O> + Send + 'static,
) -> BoxStream<'static, Result<O>> {
    let state = (input, String::new(), None::<Value>, convert);
    stream::unfold(Some(state), |state| async move {
        let (mut input, mut text, mut previous, convert) = state?;
        loop {
            match input.next().await {
                None => return None,
                Some(Err(e)) => return Some((Err(e), None)),
                Some(Ok(chunk)) => {
                    text.push_str(&chunk);
                    let Some(parsed) = parse_partial_value(&text) else { continue };
                    if previous.as_ref() == Some(&parsed) {
                        continue;
                    }
                    let Some(out) = convert(&parsed) else { continue };
                    previous = Some(parsed);
                    return Some((Ok(out), Some((input, text, previous, convert))));
                }
            }
        }
    })
    .boxed()
}

impl<T: DeserializeOwned + Send + 'static> BaseTransformOutputParser for JsonOutputParser<T> {
    /// Partial documents, as Python streams them (not `T`, which a partial
    /// document rarely satisfies).
    type Chunk = Value;

    fn transform(
        &self,
        input: BoxStream<'static, Result<String>>,
    ) -> BoxStream<'static, Result<Value>> {
        cumulative_transform(input, |value| Some(value.clone()))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[derive(serde::Deserialize, PartialEq, Debug)]
    struct Point {
        x: i32,
    }

    #[test]
    fn finds_json_in_common_shapes() {
        for text in [
            "{\"x\": 1}",
            "```json\n{\"x\": 1}\n```",
            "Sure [as asked]:\n```\n{\"x\": 1}\n```\nDone.",
            "{\"x\": 1",
            "{\"x\": 1} trailing words",
        ] {
            assert_eq!(
                JsonOutputParser::<Point>::new().parse(text).unwrap(),
                Point { x: 1 },
                "{text}"
            );
        }
        assert_eq!(JsonOutputParser::<i32>::new().parse("42").unwrap(), 42);
        let prose = "The answer is {\"x\": 1}. Enjoy!";
        assert!(JsonOutputParser::<Point>::new().parse(prose).is_err());
        assert_eq!(JsonOutputParser::<Point>::new().parse_lenient(prose).unwrap(), Point { x: 1 });
    }

    #[test]
    fn partial_json_matches_python() {
        assert_eq!(parse_partial_json("{\"a\": [1, 2").unwrap(), json!({"a": [1, 2]}));
        assert_eq!(parse_partial_json("{\"a\": \"hel").unwrap(), json!({"a": "hel"}));
        assert_eq!(parse_partial_json("{\"a\": \"x\ny\"}").unwrap(), json!({"a": "x\ny"}));
        assert_eq!(parse_partial_json("[1}").unwrap(), Value::Null);
        assert_eq!(parse_partial_json("{\"a\": \"b\\").unwrap(), json!({"a": "b"}));
        assert!(parse_partial_json("nope").is_err());
        let action = "{\"action\": \"x\", \"action_input\": \"line1\nline2\"}";
        assert_eq!(parse_json_markdown(action).unwrap()["action_input"], "line1\nline2");
    }

    #[test]
    fn loads_accepts_non_finite_numbers_as_python_does() {
        let text = r#"{"a": NaN, "b": [Infinity, -Infinity], "c": "NaN -Infinity"}"#;
        let value = loads(text).unwrap();
        assert_eq!(
            value,
            serde_json::json!({"a": {"$python_float": "NaN"},
                "b": [{"$python_float": "Infinity"}, {"$python_float": "-Infinity"}],
                "c": "NaN -Infinity"})
        );
        // Written back as Python's `json.dumps` writes the floats.
        assert_eq!(crate::utils::python::json_dumps(&value), text);
        assert_eq!(crate::messages::python_json_dumps(&value), text);
        assert_eq!(
            crate::utils::python::repr_value(&value),
            "{'a': nan, 'b': [inf, -inf], 'c': 'NaN -Infinity'}"
        );
        assert!(crate::utils::python::non_finite_float(&loads("NaN").unwrap()).unwrap().is_nan());
        assert!(loads("NaNa").is_err());
        assert_eq!(
            loads_strict("[NaN]").unwrap(),
            serde_json::json!([crate::utils::python::float_value(f64::NAN)])
        );
        assert!(loads_strict("\"a\nb\"").is_err());
        assert_eq!(loads("\"a\nb\"").unwrap(), serde_json::json!("a\nb"));
    }

    #[test]
    fn rejects_bad_input_including_deep_nesting() {
        for text in ["", "no json", "{\"x\": \"a\"}"] {
            assert!(JsonOutputParser::<Point>::new().parse(text).is_err(), "{text}");
        }
        let deep = "[".repeat(1_000_000);
        assert!(JsonOutputParser::<Value>::new().parse(&deep).is_err());
    }

    #[test]
    fn checks_expected_keys() {
        let error = parse_and_check_json_markdown("```json\n{\"a\": 1}\n```", &["a", "b"])
            .unwrap_err()
            .to_string();
        assert!(error.contains("Expected key `b` to be present, but got {'a': 1}"), "{error}");
        let error = parse_and_check_json_markdown("[1]", &["a"]).unwrap_err().to_string();
        assert!(error.contains("Expected JSON object (dict), but got: list. "), "{error}");
    }
}

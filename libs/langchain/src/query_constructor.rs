//! Turning a question into a [`StructuredQuery`] with a chat model. Python's
//! `langchain.chains.query_constructor`: the few-shot prompt, the filter
//! language parser (`get_parser`), [`StructuredQueryOutputParser`],
//! [`fix_filter_directive`] and [`load_query_constructor_runnable`].
//!
//! The filter language is the one Python's Lark grammar accepts, for example
//! `and(eq("artist", "Taylor Swift"), lt("length", 180))`. Dates written as
//! `"2023-01-01"` become `{"date": "2023-01-01", "type": "date"}` and
//! datetimes `{"datetime": ..., "type": "datetime"}`.

use std::fmt::Write as _;
use std::sync::Arc;

use langchain_core::output_parsers::{BaseOutputParser, parse_and_check_json_markdown};
use langchain_core::structured_query::{
    Comparator, Comparison, FilterDirective, Operation, Operator, StructuredQuery,
};
use langchain_core::utils::python::{repr_float, repr_str, repr_str_list};
use langchain_core::{ChatModel, ChatRequest, Error, Message, Result};
use serde_json::{Number, Value};

/// Python's `SONG_DATA_SOURCE`.
pub const SONG_DATA_SOURCE: &str = "```json
{{
    \"content\": \"Lyrics of a song\",
    \"attributes\": {{
        \"artist\": {{
            \"type\": \"string\",
            \"description\": \"Name of the song artist\"
        }},
        \"length\": {{
            \"type\": \"integer\",
            \"description\": \"Length of the song in seconds\"
        }},
        \"genre\": {{
            \"type\": \"string\",
            \"description\": \"The song genre, one of \"pop\", \"rock\" or \"rap\"\"
        }}
    }}
}}
```";

/// Python's `FULL_ANSWER`.
pub const FULL_ANSWER: &str = "```json
{{
    \"query\": \"teenager love\",
    \"filter\": \"and(or(eq(\\\"artist\\\", \\\"Taylor Swift\\\"), eq(\\\"artist\\\", \\\"Katy Perry\\\")), lt(\\\"length\\\", 180), eq(\\\"genre\\\", \\\"pop\\\"))\"
}}
```";

/// Python's `NO_FILTER_ANSWER`.
pub const NO_FILTER_ANSWER: &str = "```json
{{
    \"query\": \"\",
    \"filter\": \"NO_FILTER\"
}}
```";

/// Python's `WITH_LIMIT_ANSWER`.
pub const WITH_LIMIT_ANSWER: &str = "```json
{{
    \"query\": \"love\",
    \"filter\": \"NO_FILTER\",
    \"limit\": 2
}}
```";

/// Python's `EXAMPLE_PROMPT_TEMPLATE`; variables `i`, `data_source`,
/// `user_query` and `structured_request`.
pub const EXAMPLE_PROMPT_TEMPLATE: &str = "<< Example {i}. >>
Data Source:
{data_source}

User Query:
{user_query}

Structured Request:
{structured_request}
";

/// Python's `USER_SPECIFIED_EXAMPLE_PROMPT` template.
pub const USER_SPECIFIED_EXAMPLE_PROMPT: &str = "<< Example {i}. >>
User Query:
{user_query}

Structured Request:
```json
{structured_request}
```
";

/// Python's `DEFAULT_SCHEMA`; variables `allowed_comparators` and
/// `allowed_operators`.
pub const DEFAULT_SCHEMA: &str = "<< Structured Request Schema >>
When responding use a markdown code snippet with a JSON object formatted in the following schema:

```json
{{{{
    \"query\": string \\ text string to compare to document contents
    \"filter\": string \\ logical condition statement for filtering documents
}}}}
```

The query string should contain only text that is expected to match the contents of documents. Any conditions in the filter should not be mentioned in the query as well.

A logical condition statement is composed of one or more comparison and logical operation statements.

A comparison statement takes the form: `comp(attr, val)`:
- `comp` ({allowed_comparators}): comparator
- `attr` (string):  name of attribute to apply the comparison to
- `val` (string): is the comparison value

A logical operation statement takes the form `op(statement1, statement2, ...)`:
- `op` ({allowed_operators}): logical operator
- `statement1`, `statement2`, ... (comparison statements or logical operation statements): one or more statements to apply the operation to

Make sure that you only use the comparators and logical operators listed above and no others.
Make sure that filters only refer to attributes that exist in the data source.
Make sure that filters only use the attributed names with its function names if there are functions applied on them.
Make sure that filters only use format `YYYY-MM-DD` when handling date data typed values.
Make sure that filters take into account the descriptions of attributes and only make comparisons that are feasible given the type of data being stored.
Make sure that filters are only used as needed. If there are no filters that should be applied return \"NO_FILTER\" for the filter value.";

/// Python's `SCHEMA_WITH_LIMIT`.
pub const SCHEMA_WITH_LIMIT: &str = "<< Structured Request Schema >>
When responding use a markdown code snippet with a JSON object formatted in the following schema:

```json
{{{{
    \"query\": string \\ text string to compare to document contents
    \"filter\": string \\ logical condition statement for filtering documents
    \"limit\": int \\ the number of documents to retrieve
}}}}
```

The query string should contain only text that is expected to match the contents of documents. Any conditions in the filter should not be mentioned in the query as well.

A logical condition statement is composed of one or more comparison and logical operation statements.

A comparison statement takes the form: `comp(attr, val)`:
- `comp` ({allowed_comparators}): comparator
- `attr` (string):  name of attribute to apply the comparison to
- `val` (string): is the comparison value

A logical operation statement takes the form `op(statement1, statement2, ...)`:
- `op` ({allowed_operators}): logical operator
- `statement1`, `statement2`, ... (comparison statements or logical operation statements): one or more statements to apply the operation to

Make sure that you only use the comparators and logical operators listed above and no others.
Make sure that filters only refer to attributes that exist in the data source.
Make sure that filters only use the attributed names with its function names if there are functions applied on them.
Make sure that filters only use format `YYYY-MM-DD` when handling date data typed values.
Make sure that filters take into account the descriptions of attributes and only make comparisons that are feasible given the type of data being stored.
Make sure that filters are only used as needed. If there are no filters that should be applied return \"NO_FILTER\" for the filter value.
Make sure the `limit` is always an int value. It is an optional parameter so leave it blank if it does not make sense.
";

/// Python's `DEFAULT_PREFIX`.
pub const DEFAULT_PREFIX: &str =
    "Your goal is to structure the user's query to match the request schema provided below.

{schema}";

/// Python's `PREFIX_WITH_DATA_SOURCE`.
pub const PREFIX_WITH_DATA_SOURCE: &str =
    "Your goal is to structure the user's query to match the request schema provided below.

{schema}

<< Data Source >>
```json
{{{{
    \"content\": \"{content}\",
    \"attributes\": {attributes}
}}}}
```
";

/// Python's `DEFAULT_SUFFIX`.
pub const DEFAULT_SUFFIX: &str = "<< Example {i}. >>
Data Source:
```json
{{{{
    \"content\": \"{content}\",
    \"attributes\": {attributes}
}}}}
```

User Query:
{{query}}

Structured Request:
";

/// Python's `SUFFIX_WITHOUT_DATA_SOURCE`.
pub const SUFFIX_WITHOUT_DATA_SOURCE: &str = "<< Example {i}. >>
User Query:
{{query}}

Structured Request:
";

const DEFAULT_USER_QUERY_1: &str = "What are songs by Taylor Swift or Katy Perry about teenage romance under 3 minutes long in the dance pop genre";
const DEFAULT_USER_QUERY_2: &str = "What are songs that were not published on Spotify";
const DEFAULT_USER_QUERY_3: &str = "What are three songs about love";

/// A few-shot example for [`EXAMPLE_PROMPT_TEMPLATE`]: one of Python's
/// example dictionaries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryExample {
    /// The example number, `i`.
    pub i: usize,
    /// The data source description, `data_source`.
    pub data_source: String,
    /// The question, `user_query`.
    pub user_query: String,
    /// The answer, `structured_request`.
    pub structured_request: String,
}

impl QueryExample {
    fn new(i: usize, query: &str, answer: &str) -> Self {
        Self {
            i,
            data_source: SONG_DATA_SOURCE.into(),
            user_query: query.into(),
            structured_request: answer.into(),
        }
    }
}

/// Python's `DEFAULT_EXAMPLES`.
pub fn default_examples() -> Vec<QueryExample> {
    vec![
        QueryExample::new(1, DEFAULT_USER_QUERY_1, FULL_ANSWER),
        QueryExample::new(2, DEFAULT_USER_QUERY_2, NO_FILTER_ANSWER),
    ]
}

/// Python's `EXAMPLES_WITH_LIMIT`.
pub fn examples_with_limit() -> Vec<QueryExample> {
    let mut examples = default_examples();
    examples.push(QueryExample::new(3, DEFAULT_USER_QUERY_3, WITH_LIMIT_ANSWER));
    examples
}

/// The examples of a query constructor prompt.
#[derive(Debug, Clone, PartialEq)]
pub enum QueryExamples {
    /// Full examples with their data source, formatted with
    /// [`EXAMPLE_PROMPT_TEMPLATE`].
    Full(Vec<QueryExample>),
    /// Python's list of `(question, answer)` tuples; the answer is written
    /// as indented JSON and the data source is described once, before the
    /// examples. Keys are written in the map's order, which is sorted.
    Pairs(Vec<(String, Value)>),
}

/// Information about a metadata attribute. Python's `AttributeInfo`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttributeInfo {
    /// The attribute name.
    pub name: String,
    /// What it holds.
    pub description: String,
    /// Its type, such as `string`, `integer` or `date`.
    pub r#type: String,
}

impl AttributeInfo {
    /// Describes an attribute.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        r#type: impl Into<String>,
    ) -> Self {
        Self { name: name.into(), description: description.into(), r#type: r#type.into() }
    }
}

/// Options of the query constructor. Python's keyword arguments of
/// `get_query_constructor_prompt` and `load_query_constructor_runnable`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct QueryConstructorOptions {
    /// Few-shot examples; `None` (or an empty list) uses Python's defaults.
    pub examples: Option<QueryExamples>,
    /// Allowed comparators; `None` allows all, in declaration order.
    pub allowed_comparators: Option<Vec<Comparator>>,
    /// Allowed operators; `None` allows all, in declaration order.
    pub allowed_operators: Option<Vec<Operator>>,
    /// Lets the model set a result limit.
    pub enable_limit: bool,
    /// A schema template with the variables `allowed_comparators` and
    /// `allowed_operators`, replacing [`DEFAULT_SCHEMA`] or
    /// [`SCHEMA_WITH_LIMIT`].
    pub schema_prompt: Option<String>,
    /// Drops disallowed comparators, operators and attributes from the
    /// model's filter instead of failing ([`fix_filter_directive`]).
    pub fix_invalid: bool,
}

/// Python's `str.format` with named fields only: `{{` and `}}` are literal
/// braces, `{name}` is replaced.
pub(crate) fn py_format(template: &str, args: &[(&str, &str)]) -> Result<String> {
    let mut out = String::with_capacity(template.len());
    let mut chars = template.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' if chars.peek() == Some(&'{') => {
                chars.next();
                out.push('{');
            }
            '{' => {
                let mut name = String::new();
                loop {
                    match chars.next() {
                        Some('}') => break,
                        Some(c) => name.push(c),
                        None => {
                            return Err(Error::Template(
                                "expected '}' before end of string".into(),
                            ));
                        }
                    }
                }
                let value = args.iter().find(|(key, _)| *key == name).map(|(_, v)| *v);
                match value {
                    Some(value) => out.push_str(value),
                    None => return Err(Error::Template(format!("KeyError: {}", repr_str(&name)))),
                }
            }
            '}' if chars.peek() == Some(&'}') => {
                chars.next();
                out.push('}');
            }
            '}' => {
                return Err(Error::Template("Single '}' encountered in format string".into()));
            }
            c => out.push(c),
        }
    }
    Ok(out)
}

fn escape_braces(text: &str) -> String {
    text.replace('{', "{{").replace('}', "}}")
}

/// Python's `json.dumps(value, indent=4)` (with `ensure_ascii`).
fn dumps_indented(value: &Value, level: usize, out: &mut String) {
    let pad = |out: &mut String, level: usize| {
        out.push('\n');
        out.push_str(&" ".repeat(4 * level));
    };
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
        Value::Number(number) => match number.as_f64() {
            Some(float) if number.is_f64() => out.push_str(&json_float(float)),
            _ => out.push_str(&number.to_string()),
        },
        Value::String(text) => out.push_str(&ascii_json_string(text)),
        Value::Array(items) if items.is_empty() => out.push_str("[]"),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                pad(out, level + 1);
                dumps_indented(item, level + 1, out);
            }
            pad(out, level);
            out.push(']');
        }
        Value::Object(map) if map.is_empty() => out.push_str("{}"),
        Value::Object(map) => {
            out.push('{');
            for (index, (key, item)) in map.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                pad(out, level + 1);
                out.push_str(&ascii_json_string(key));
                out.push_str(": ");
                dumps_indented(item, level + 1, out);
            }
            pad(out, level);
            out.push('}');
        }
    }
}

fn json_float(value: f64) -> String {
    if value.is_nan() {
        "NaN".into()
    } else if value.is_infinite() {
        if value > 0.0 { "Infinity".into() } else { "-Infinity".into() }
    } else {
        repr_float(value)
    }
}

fn ascii_json_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if c.is_ascii() && (c as u32) >= 0x20 => out.push(c),
            c => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
        }
    }
    out.push('"');
    out
}

/// Python's `_format_attribute_info`: the attributes as indented JSON keyed
/// by name, with braces doubled.
fn format_attribute_info(info: &[AttributeInfo]) -> String {
    let mut map = serde_json::Map::new();
    let mut order = Vec::new();
    for attribute in info {
        let mut entry = serde_json::Map::new();
        entry.insert("description".into(), Value::String(attribute.description.clone()));
        entry.insert("type".into(), Value::String(attribute.r#type.clone()));
        if map.insert(attribute.name.clone(), Value::Object(entry)).is_none() {
            order.push(attribute.name.clone());
        }
    }
    // Written by hand to keep the order of first appearance, as a dict does.
    if order.is_empty() {
        return escape_braces("{}");
    }
    let mut out = String::from("{");
    for (index, name) in order.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str("\n    ");
        out.push_str(&ascii_json_string(name));
        out.push_str(": ");
        if let Some(Value::Object(entry)) = map.get(name) {
            out.push_str("{\n        \"description\": ");
            out.push_str(&ascii_json_string(
                entry.get("description").and_then(Value::as_str).unwrap_or_default(),
            ));
            out.push_str(",\n        \"type\": ");
            out.push_str(&ascii_json_string(
                entry.get("type").and_then(Value::as_str).unwrap_or_default(),
            ));
            out.push_str("\n    }");
        }
    }
    out.push_str("\n}");
    escape_braces(&out)
}

/// Python's `construct_examples`.
fn construct_examples(pairs: &[(String, Value)]) -> Vec<QueryExample> {
    pairs
        .iter()
        .enumerate()
        .map(|(index, (input, output))| {
            let mut text = String::new();
            dumps_indented(output, 0, &mut text);
            QueryExample {
                i: index + 1,
                data_source: String::new(),
                user_query: input.clone(),
                structured_request: escape_braces(&text),
            }
        })
        .collect()
}

fn joined<T: Copy>(items: &[T], name: impl Fn(T) -> &'static str) -> String {
    items.iter().map(|item| name(*item)).collect::<Vec<_>>().join(" | ")
}

/// The few-shot prompt of a query constructor: a template whose only
/// variable is `query`. Python's `get_query_constructor_prompt` result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryConstructorPrompt {
    template: String,
}

impl QueryConstructorPrompt {
    /// The template, prefix, examples and suffix joined by blank lines, with
    /// braces still doubled as Python keeps them until formatting.
    pub fn template(&self) -> &str {
        &self.template
    }

    /// Fills in the question. Python's `prompt.format(query=...)`.
    pub fn format(&self, query: &str) -> Result<String> {
        py_format(&self.template, &[("query", query)])
    }
}

/// Builds the query constructor prompt. Python's
/// `get_query_constructor_prompt`.
pub fn get_query_constructor_prompt(
    document_contents: &str,
    attribute_info: &[AttributeInfo],
    options: &QueryConstructorOptions,
) -> Result<QueryConstructorPrompt> {
    let schema_template = options.schema_prompt.as_deref().unwrap_or(if options.enable_limit {
        SCHEMA_WITH_LIMIT
    } else {
        DEFAULT_SCHEMA
    });
    let comparators = options.allowed_comparators.as_deref().unwrap_or(&Comparator::ALL);
    let operators = options.allowed_operators.as_deref().unwrap_or(&Operator::ALL);
    let comparators = joined(comparators, Comparator::as_str);
    let operators = joined(operators, Operator::as_str);
    let schema = py_format(
        schema_template,
        &[("allowed_comparators", &comparators), ("allowed_operators", &operators)],
    )?;
    let attributes = format_attribute_info(attribute_info);

    let (examples, example_template, prefix, suffix) = match &options.examples {
        Some(QueryExamples::Pairs(pairs)) if !pairs.is_empty() => {
            let examples = construct_examples(pairs);
            let prefix = py_format(
                PREFIX_WITH_DATA_SOURCE,
                &[("schema", &schema), ("content", document_contents), ("attributes", &attributes)],
            )?;
            let i = (examples.len() + 1).to_string();
            let suffix = py_format(SUFFIX_WITHOUT_DATA_SOURCE, &[("i", &i)])?;
            (examples, USER_SPECIFIED_EXAMPLE_PROMPT, prefix, suffix)
        }
        other => {
            let examples = match other {
                Some(QueryExamples::Full(examples)) if !examples.is_empty() => examples.clone(),
                _ if options.enable_limit => examples_with_limit(),
                _ => default_examples(),
            };
            let prefix = py_format(DEFAULT_PREFIX, &[("schema", &schema)])?;
            let i = (examples.len() + 1).to_string();
            let suffix = py_format(
                DEFAULT_SUFFIX,
                &[("i", &i), ("content", document_contents), ("attributes", &attributes)],
            )?;
            (examples, EXAMPLE_PROMPT_TEMPLATE, prefix, suffix)
        }
    };

    let mut pieces = Vec::with_capacity(examples.len() + 2);
    pieces.push(prefix);
    for example in &examples {
        let i = example.i.to_string();
        pieces.push(py_format(
            example_template,
            &[
                ("i", &i),
                ("data_source", &example.data_source),
                ("user_query", &example.user_query),
                ("structured_request", &example.structured_request),
            ],
        )?);
    }
    pieces.push(suffix);
    pieces.retain(|piece| !piece.is_empty());
    let template = pieces.join("\n\n");
    // Python checks the template when the prompt is built.
    py_format(&template, &[("query", "")])?;
    Ok(QueryConstructorPrompt { template })
}

/// Python's `repr()` of the allowed functions: a list, or the tuple of all
/// members when nothing was given.
fn repr_functions<T: Copy>(given: Option<&[T]>, all: &[T], show: impl Fn(T) -> String) -> String {
    let (items, open, close) = match given {
        Some(items) => (items, "[", "]"),
        None => (all, "(", ")"),
    };
    let shown: Vec<String> = items.iter().map(|item| show(*item)).collect();
    if open == "(" && shown.len() == 1 {
        return format!("({},)", shown[0]);
    }
    format!("{open}{}{close}", shown.join(", "))
}

fn comparator_repr(c: Comparator) -> String {
    format!("<Comparator.{}: '{}'>", c.as_str().to_uppercase(), c.as_str())
}

fn operator_repr(o: Operator) -> String {
    format!("<Operator.{}: '{}'>", o.as_str().to_uppercase(), o.as_str())
}

/// A parsed argument: a filter or a plain value.
#[derive(Debug, Clone)]
enum Node {
    Filter(FilterDirective),
    Value(Value),
}

/// The filter language parser. Python's `get_parser()` (a Lark parser with
/// `QueryTransformer`).
#[derive(Debug, Clone, Default)]
pub struct FilterParser {
    allowed_comparators: Option<Vec<Comparator>>,
    allowed_operators: Option<Vec<Operator>>,
    allowed_attributes: Option<Vec<String>>,
    /// Whether the comparators and operators are the defaults, which Python
    /// shows as a tuple in errors.
    default_comparators: bool,
    default_operators: bool,
}

/// Creates the filter parser. Python's `get_parser`.
pub fn get_parser(
    allowed_comparators: Option<&[Comparator]>,
    allowed_operators: Option<&[Operator]>,
    allowed_attributes: Option<&[String]>,
) -> FilterParser {
    FilterParser {
        allowed_comparators: allowed_comparators.map(<[_]>::to_vec),
        allowed_operators: allowed_operators.map(<[_]>::to_vec),
        allowed_attributes: allowed_attributes.map(<[_]>::to_vec),
        default_comparators: false,
        default_operators: false,
    }
}

struct Cursor<'a> {
    text: &'a str,
    at: usize,
}

impl Cursor<'_> {
    fn rest(&self) -> &str {
        &self.text[self.at..]
    }

    fn skip_ws(&mut self) {
        let rest = self.rest();
        let trimmed = rest.trim_start_matches([' ', '\t', '\u{c}', '\r', '\n']);
        self.at += rest.len() - trimmed.len();
    }

    fn eat(&mut self, c: char) -> bool {
        self.skip_ws();
        if self.rest().starts_with(c) {
            self.at += c.len_utf8();
            true
        } else {
            false
        }
    }

    fn unexpected(&self) -> Error {
        let shown: String = self.rest().chars().take(20).collect();
        if shown.is_empty() {
            Error::Parse("Unexpected end-of-input.".into())
        } else {
            Error::Parse(format!(
                "No terminal matches {} at position {}",
                repr_str(&shown),
                self.text[..self.at].chars().count()
            ))
        }
    }
}

fn digits(bytes: &[u8], from: usize) -> usize {
    bytes[from..].iter().take_while(|b| b.is_ascii_digit()).count()
}

fn is_quote(b: u8) -> bool {
    b == b'"' || b == b'\''
}

/// Python's `DATETIME` terminal: an optional quote, `YYYY-MM-DDTHH:MM:SS`,
/// an optional `Z`, an optional quote. Returns the matched length.
fn match_datetime(bytes: &[u8]) -> Option<usize> {
    let mut at = usize::from(bytes.first().copied().is_some_and(is_quote));
    let date = match_date_core(&bytes[at..])?;
    at += date;
    let rest = &bytes[at..];
    let ok = rest.len() >= 9
        && rest[0] == b'T'
        && matches!(rest[1], b'0'..=b'2')
        && rest[2].is_ascii_digit()
        && rest[3] == b':'
        && matches!(rest[4], b'0'..=b'5')
        && rest[5].is_ascii_digit()
        && rest[6] == b':'
        && matches!(rest[7], b'0'..=b'5')
        && rest[8].is_ascii_digit();
    if !ok {
        return None;
    }
    at += 9;
    if matches!(bytes.get(at), Some(b'Z' | b'z')) {
        at += 1;
    }
    if bytes.get(at).copied().is_some_and(is_quote) {
        at += 1;
    }
    Some(at)
}

/// `\d{4}-[01]\d-[0-3]\d`.
fn match_date_core(bytes: &[u8]) -> Option<usize> {
    let ok = bytes.len() >= 10
        && bytes[..4].iter().all(u8::is_ascii_digit)
        && bytes[4] == b'-'
        && matches!(bytes[5], b'0' | b'1')
        && bytes[6].is_ascii_digit()
        && bytes[7] == b'-'
        && matches!(bytes[8], b'0'..=b'3')
        && bytes[9].is_ascii_digit();
    ok.then_some(10)
}

/// Python's `DATE` terminal.
fn match_date(bytes: &[u8]) -> Option<usize> {
    let mut at = usize::from(bytes.first().copied().is_some_and(is_quote));
    at += match_date_core(&bytes[at..])?;
    if bytes.get(at).copied().is_some_and(is_quote) {
        at += 1;
    }
    Some(at)
}

/// Lark's `SIGNED_FLOAT` (the longer match is tried first) and `SIGNED_INT`.
fn match_number(bytes: &[u8]) -> Option<(usize, bool)> {
    let sign = usize::from(matches!(bytes.first(), Some(b'+' | b'-')));
    let int = digits(bytes, sign);
    let exponent = |at: usize| -> usize {
        if matches!(bytes.get(at), Some(b'e' | b'E')) {
            let sign = usize::from(matches!(bytes.get(at + 1), Some(b'+' | b'-')));
            let count = digits(bytes, at + 1 + sign);
            if count > 0 {
                return 1 + sign + count;
            }
        }
        0
    };
    // DECIMAL: INT "." INT? | "." INT
    if bytes.get(sign + int) == Some(&b'.') {
        let fraction = digits(bytes, sign + int + 1);
        if int > 0 || fraction > 0 {
            let end = sign + int + 1 + fraction;
            return Some((end + exponent(end), true));
        }
    }
    if int > 0 {
        let exp = exponent(sign + int);
        if exp > 0 {
            return Some((sign + int + exp, true));
        }
        return Some((sign + int, false));
    }
    None
}

fn days_in_month(year: u32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        _ if (year.is_multiple_of(4) && !year.is_multiple_of(100)) || year.is_multiple_of(400) => {
            29
        }
        _ => 28,
    }
}

/// `datetime.strptime(text, "%Y-%m-%d")` succeeds.
fn valid_date(text: &str) -> bool {
    let parts: Vec<&str> = text.split('-').collect();
    let [year, month, day] = parts.as_slice() else { return false };
    let number = |s: &str| s.parse::<u32>().ok();
    match (number(year), number(month), number(day)) {
        (Some(year), Some(month), Some(day)) => {
            year >= 1 && (1..=12).contains(&month) && day >= 1 && day <= days_in_month(year, month)
        }
        _ => false,
    }
}

/// `strptime` with `%Y-%m-%dT%H:%M:%S%z` or `%Y-%m-%dT%H:%M:%S` succeeds.
fn valid_datetime(text: &str) -> bool {
    let Some((date, time)) = text.split_once('T') else { return false };
    let time = time.strip_suffix(['Z', 'z']).unwrap_or(time);
    let parts: Vec<&str> = time.split(':').collect();
    let [hour, minute, second] = parts.as_slice() else { return false };
    let number = |s: &str| s.parse::<u32>().ok();
    valid_date(date)
        && number(hour).is_some_and(|h| h <= 23)
        && number(minute).is_some_and(|m| m <= 59)
        && number(second).is_some_and(|s| s <= 61)
}

fn strip_quotes(text: &str) -> &str {
    text.trim_matches(['"', '\''])
}

fn visit_error(message: impl std::fmt::Display) -> Error {
    Error::Parse(format!("Error trying to process rule \"func_call\":\n\n{message}"))
}

impl FilterParser {
    /// Parses a filter such as `and(gt("year", 2000), eq("genre", "drama"))`.
    /// Python's `get_parser().parse(text)`.
    pub fn parse(&self, text: &str) -> Result<FilterDirective> {
        let mut cursor = Cursor { text, at: 0 };
        let node = self.func_call(&mut cursor)?;
        cursor.skip_ws();
        if !cursor.rest().is_empty() {
            return Err(cursor.unexpected());
        }
        match node {
            Node::Filter(filter) => Ok(filter),
            Node::Value(value) => Err(Error::Parse(format!(
                "filter must be a comparison or operation, got {}",
                langchain_core::utils::python::repr_value(&value)
            ))),
        }
    }

    fn name<'a>(&self, cursor: &mut Cursor<'a>) -> Result<&'a str> {
        cursor.skip_ws();
        let rest = &cursor.text[cursor.at..];
        let bytes = rest.as_bytes();
        let starts = bytes.first().is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_');
        if !starts {
            return Err(cursor.unexpected());
        }
        let len = bytes.iter().take_while(|b| b.is_ascii_alphanumeric() || **b == b'_').count();
        cursor.at += len;
        Ok(&rest[..len])
    }

    fn func_call(&self, cursor: &mut Cursor<'_>) -> Result<Node> {
        let name = self.name(cursor)?;
        if !cursor.eat('(') {
            return Err(cursor.unexpected());
        }
        let args = if cursor.eat(')') {
            None
        } else {
            let args = self.args(cursor)?;
            if !cursor.eat(')') {
                return Err(cursor.unexpected());
            }
            Some(args)
        };
        self.transform_call(name, args)
    }

    fn args(&self, cursor: &mut Cursor<'_>) -> Result<Vec<Node>> {
        let mut args = vec![self.expr(cursor)?];
        while cursor.eat(',') {
            args.push(self.expr(cursor)?);
        }
        Ok(args)
    }

    fn expr(&self, cursor: &mut Cursor<'_>) -> Result<Node> {
        cursor.skip_ws();
        let text = cursor.text;
        let rest = &text[cursor.at..];
        let bytes = rest.as_bytes();
        if let Some(len) = match_datetime(bytes) {
            let item = strip_quotes(&rest[..len]).to_owned();
            cursor.at += len;
            if !valid_datetime(&item) {
                return Err(Error::Parse(
                    "Error trying to process rule \"datetime\":\n\nDatetime values are expected to be in ISO 8601 format."
                        .into(),
                ));
            }
            return Ok(Node::Value(serde_json::json!({"datetime": item, "type": "datetime"})));
        }
        if let Some(len) = match_date(bytes) {
            let item = strip_quotes(&rest[..len]).to_owned();
            cursor.at += len;
            if !valid_date(&item) {
                tracing::warn!(
                    "Dates are expected to be provided in ISO 8601 date format (YYYY-MM-DD)."
                );
            }
            return Ok(Node::Value(serde_json::json!({"date": item, "type": "date"})));
        }
        match bytes.first() {
            Some(b'"') => {
                let mut end = None;
                let mut escaped = false;
                for (index, c) in rest.char_indices().skip(1) {
                    match c {
                        '\n' => break,
                        _ if escaped => escaped = false,
                        '\\' => escaped = true,
                        '"' => {
                            end = Some(index + 1);
                            break;
                        }
                        _ => {}
                    }
                }
                let Some(end) = end else { return Err(cursor.unexpected()) };
                cursor.at += end;
                Ok(Node::Value(Value::String(strip_quotes(&rest[..end]).to_owned())))
            }
            Some(b'\'') => {
                let Some(close) = rest[1..].find('\'') else { return Err(cursor.unexpected()) };
                let end = close + 2;
                cursor.at += end;
                Ok(Node::Value(Value::String(strip_quotes(&rest[..end]).to_owned())))
            }
            Some(b'[') => {
                cursor.at += 1;
                let items = if cursor.eat(']') {
                    Vec::new()
                } else {
                    let items = self.args(cursor)?;
                    if !cursor.eat(']') {
                        return Err(cursor.unexpected());
                    }
                    items
                };
                let values = items
                    .into_iter()
                    .map(|item| match item {
                        Node::Value(value) => Ok(value),
                        Node::Filter(_) => {
                            Err(Error::Parse("lists of filters are not supported as values".into()))
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Node::Value(Value::Array(values)))
            }
            Some(b) if b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.') => {
                let Some((len, float)) = match_number(bytes) else {
                    return Err(cursor.unexpected());
                };
                let text = &rest[..len];
                cursor.at += len;
                let number = if float {
                    text.parse::<f64>().ok().and_then(Number::from_f64)
                } else {
                    text.trim_start_matches('+')
                        .parse::<i64>()
                        .map(Number::from)
                        .ok()
                        .or_else(|| {
                            text.trim_start_matches('+').parse::<u64>().ok().map(Number::from)
                        })
                        .or_else(|| text.parse::<f64>().ok().and_then(Number::from_f64))
                };
                number.map(|n| Node::Value(Value::Number(n))).ok_or_else(|| cursor.unexpected())
            }
            _ => {
                let start = cursor.at;
                let name = self.name(cursor)?;
                let keyword = match name {
                    "false" | "False" | "FALSE" => Some(false),
                    "true" | "True" | "TRUE" => Some(true),
                    _ => None,
                };
                if let Some(flag) = keyword {
                    return Ok(Node::Value(Value::Bool(flag)));
                }
                cursor.at = start;
                self.func_call(cursor)
            }
        }
    }

    fn match_func_name(&self, name: &str) -> Result<Func> {
        if let Some(comparator) = Comparator::parse(name) {
            if let Some(allowed) = &self.allowed_comparators
                && !allowed.contains(&comparator)
            {
                let given = (!self.default_comparators).then_some(allowed.as_slice());
                let shown = repr_functions(given, &Comparator::ALL, comparator_repr);
                return Err(visit_error(format!(
                    "Received disallowed comparator {name}. Allowed comparators are {shown}"
                )));
            }
            return Ok(Func::Comparator(comparator));
        }
        if let Some(operator) = Operator::parse(name) {
            if let Some(allowed) = &self.allowed_operators
                && !allowed.contains(&operator)
            {
                let shown = if self.default_operators {
                    repr_functions(None, &Operator::ALL, operator_repr)
                } else {
                    repr_functions(Some(allowed), &Operator::ALL, operator_repr)
                };
                return Err(visit_error(format!(
                    "Received disallowed operator {name}. Allowed operators are {shown}"
                )));
            }
            return Ok(Func::Operator(operator));
        }
        let valid: Vec<String> = Operator::ALL
            .into_iter()
            .map(operator_repr)
            .chain(Comparator::ALL.into_iter().map(comparator_repr))
            .collect();
        Err(visit_error(format!(
            "Received unrecognized function {name}. Valid functions are [{}]",
            valid.join(", ")
        )))
    }

    fn transform_call(&self, name: &str, args: Option<Vec<Node>>) -> Result<Node> {
        match self.match_func_name(name)? {
            Func::Comparator(comparator) => {
                let Some(args) = args else {
                    return Err(visit_error("'NoneType' object is not subscriptable"));
                };
                let mut args = args.into_iter();
                let attribute = args.next();
                if let Some(allowed) = &self.allowed_attributes
                    && !allowed.is_empty()
                {
                    let known = matches!(&attribute, Some(Node::Value(Value::String(a))) if allowed.contains(a));
                    if !known {
                        let shown = match &attribute {
                            Some(Node::Value(Value::String(a))) => a.clone(),
                            Some(Node::Value(other)) => other.to_string(),
                            Some(Node::Filter(f)) => format!("{f:?}"),
                            None => String::new(),
                        };
                        return Err(visit_error(format!(
                            "Received invalid attributes {shown}. Allowed attributes are {}",
                            repr_str_list(allowed)
                        )));
                    }
                }
                let Some(attribute) = attribute else {
                    return Err(visit_error("tuple index out of range"));
                };
                let Some(value) = args.next() else {
                    return Err(visit_error("tuple index out of range"));
                };
                let Node::Value(Value::String(attribute)) = attribute else {
                    return Err(visit_error(
                        "1 validation error for Comparison\nattribute\n  Input should be a valid string",
                    ));
                };
                let Node::Value(value) = value else {
                    return Err(visit_error("a filter cannot be a comparison value"));
                };
                Ok(Node::Filter(Comparison::new(comparator, attribute, value).into()))
            }
            Func::Operator(operator) => {
                let Some(args) = args else {
                    return Err(visit_error("object of type 'NoneType' has no len()"));
                };
                if args.len() == 1 && matches!(operator, Operator::And | Operator::Or) {
                    return Ok(args.into_iter().next().unwrap_or(Node::Value(Value::Null)));
                }
                let arguments = args
                    .into_iter()
                    .map(|arg| match arg {
                        Node::Filter(filter) => Ok(filter),
                        Node::Value(_) => Err(visit_error(
                            "1 validation error for Operation\narguments\n  Input should be a valid filter directive",
                        )),
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Node::Filter(Operation::new(operator, arguments).into()))
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Func {
    Comparator(Comparator),
    Operator(Operator),
}

/// Removes disallowed comparators, operators and attributes from a filter.
/// Python's `fix_filter_directive`.
pub fn fix_filter_directive(
    filter: Option<FilterDirective>,
    allowed_comparators: Option<&[Comparator]>,
    allowed_operators: Option<&[Operator]>,
    allowed_attributes: Option<&[String]>,
) -> Option<FilterDirective> {
    let comparators = allowed_comparators.filter(|a| !a.is_empty());
    let operators = allowed_operators.filter(|a| !a.is_empty());
    let attributes = allowed_attributes.filter(|a| !a.is_empty());
    if comparators.is_none() && operators.is_none() && attributes.is_none() {
        return filter;
    }
    match filter? {
        FilterDirective::Comparison(comparison) => {
            if comparators.is_some_and(|a| !a.contains(&comparison.comparator)) {
                return None;
            }
            if attributes.is_some_and(|a| !a.contains(&comparison.attribute)) {
                return None;
            }
            Some(comparison.into())
        }
        FilterDirective::Operation(operation) => {
            if operators.is_some_and(|a| !a.contains(&operation.operator)) {
                return None;
            }
            // Python keeps `None` results in the list here; they cannot be
            // represented, so they are dropped.
            let args: Vec<FilterDirective> = operation
                .arguments
                .into_iter()
                .filter_map(|arg| {
                    fix_filter_directive(
                        Some(arg),
                        allowed_comparators,
                        allowed_operators,
                        allowed_attributes,
                    )
                })
                .collect();
            if args.is_empty() {
                return None;
            }
            if args.len() == 1 && matches!(operation.operator, Operator::And | Operator::Or) {
                return args.into_iter().next();
            }
            Some(Operation::new(operation.operator, args).into())
        }
    }
}

/// Parses the model's JSON answer into a [`StructuredQuery`]. Python's
/// `StructuredQueryOutputParser`.
#[derive(Debug, Clone, Default)]
pub struct StructuredQueryOutputParser {
    parser: FilterParser,
    fix_invalid: bool,
}

impl StructuredQueryOutputParser {
    /// Python's `StructuredQueryOutputParser.from_components`. `None` allows
    /// everything.
    pub fn from_components(
        allowed_comparators: Option<&[Comparator]>,
        allowed_operators: Option<&[Operator]>,
        allowed_attributes: Option<&[String]>,
        fix_invalid: bool,
    ) -> Self {
        Self {
            parser: get_parser(allowed_comparators, allowed_operators, allowed_attributes),
            fix_invalid,
        }
    }

    fn ast_parse(&self, raw: &str) -> Result<Option<FilterDirective>> {
        if self.fix_invalid {
            let filter = get_parser(None, None, None).parse(raw)?;
            Ok(fix_filter_directive(
                Some(filter),
                self.parser.allowed_comparators.as_deref(),
                self.parser.allowed_operators.as_deref(),
                self.parser.allowed_attributes.as_deref(),
            ))
        } else {
            self.parser.parse(raw).map(Some)
        }
    }

    fn parse_inner(&self, text: &str) -> Result<StructuredQuery> {
        let parsed = parse_and_check_json_markdown(text, &["query", "filter"])?;
        let query = match parsed.get("query") {
            None | Some(Value::Null) => " ".to_owned(),
            Some(Value::String(query)) if query.is_empty() => " ".to_owned(),
            Some(Value::String(query)) => query.clone(),
            Some(_) => {
                return Err(Error::Parse(
                    "1 validation error for StructuredQuery\nquery\n  Input should be a valid string"
                        .into(),
                ));
            }
        };
        let filter = match parsed.get("filter") {
            Some(Value::String(raw)) if raw == "NO_FILTER" || raw.is_empty() => None,
            None | Some(Value::Null | Value::Bool(false)) => None,
            Some(Value::Array(items)) if items.is_empty() => None,
            Some(Value::Object(map)) if map.is_empty() => None,
            Some(Value::Number(n)) if n.as_f64() == Some(0.0) => None,
            Some(Value::String(raw)) => self.ast_parse(raw)?,
            Some(other) => {
                return Err(Error::Parse(format!(
                    "expected a filter string, got {}",
                    langchain_core::utils::python::repr_value(other)
                )));
            }
        };
        let limit = match parsed.get("limit") {
            None | Some(Value::Null | Value::Bool(false)) => None,
            Some(Value::String(s)) if s.is_empty() => None,
            Some(Value::Number(n)) if n.as_f64() == Some(0.0) => None,
            Some(Value::Number(n)) => match (n.as_u64(), n.as_f64()) {
                (Some(limit), _) => Some(usize::try_from(limit).unwrap_or(usize::MAX)),
                (None, Some(f)) if f.fract() == 0.0 && f > 0.0 => Some(f as usize),
                _ => return Err(limit_error()),
            },
            Some(Value::String(s)) => Some(s.trim().parse::<usize>().map_err(|_| limit_error())?),
            Some(Value::Bool(true)) => Some(1),
            Some(_) => return Err(limit_error()),
        };
        Ok(StructuredQuery::new(query, filter, limit))
    }
}

fn limit_error() -> Error {
    Error::Parse(
        "1 validation error for StructuredQuery\nlimit\n  Input should be a valid integer".into(),
    )
}

impl BaseOutputParser for StructuredQueryOutputParser {
    type Output = StructuredQuery;

    fn parse(&self, text: &str) -> Result<StructuredQuery> {
        self.parse_inner(text).map_err(|error| {
            let message = match error {
                Error::Parse(message) | Error::InvalidInput(message) => message,
                other => other.to_string(),
            };
            Error::Parse(format!("Parsing text\n{text}\n raised following error:\n{message}"))
        })
    }
}

/// A prompt, a chat model and [`StructuredQueryOutputParser`]: Python's
/// `prompt | llm | output_parser` from `load_query_constructor_runnable`.
#[derive(Clone)]
pub struct QueryConstructor {
    model: Arc<dyn ChatModel>,
    prompt: QueryConstructorPrompt,
    parser: StructuredQueryOutputParser,
}

impl QueryConstructor {
    /// Combines the parts.
    pub fn new(
        model: Arc<dyn ChatModel>,
        prompt: QueryConstructorPrompt,
        parser: StructuredQueryOutputParser,
    ) -> Self {
        Self { model, prompt, parser }
    }

    /// The prompt.
    pub fn prompt(&self) -> &QueryConstructorPrompt {
        &self.prompt
    }

    /// The parser.
    pub fn output_parser(&self) -> &StructuredQueryOutputParser {
        &self.parser
    }

    /// Asks the model to structure `query`. The prompt is sent as one human
    /// message.
    pub async fn invoke(&self, query: &str) -> Result<StructuredQuery> {
        let prompt = self.prompt.format(query)?;
        let reply = self.model.generate(&ChatRequest::new(vec![Message::human(prompt)])).await?;
        self.parser.parse_message(&reply)
    }
}

/// Builds a query constructor. Python's `load_query_constructor_runnable`.
pub fn load_query_constructor_runnable(
    model: Arc<dyn ChatModel>,
    document_contents: &str,
    attribute_info: &[AttributeInfo],
    options: &QueryConstructorOptions,
) -> Result<QueryConstructor> {
    let prompt = get_query_constructor_prompt(document_contents, attribute_info, options)?;
    let attributes: Vec<String> = attribute_info.iter().map(|a| a.name.clone()).collect();
    let mut parser = StructuredQueryOutputParser::from_components(
        Some(options.allowed_comparators.as_deref().unwrap_or(&Comparator::ALL)),
        Some(options.allowed_operators.as_deref().unwrap_or(&Operator::ALL)),
        Some(&attributes),
        options.fix_invalid,
    );
    parser.parser.default_comparators = options.allowed_comparators.is_none();
    parser.parser.default_operators = options.allowed_operators.is_none();
    Ok(QueryConstructor::new(model, prompt, parser))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    fn cmp(c: Comparator, a: &str, v: Value) -> FilterDirective {
        Comparison::new(c, a, v).into()
    }

    #[test]
    fn parses_like_the_lark_grammar() {
        let parser = get_parser(None, None, None);
        assert_eq!(parser.parse("eq(\"foo\", 1)").unwrap(), cmp(Comparator::Eq, "foo", json!(1)));
        assert_eq!(
            parser.parse("and(gt('a', 1.5), or(lt(\"b\", -2), ne(\"c\", true)))").unwrap(),
            Operation::new(
                Operator::And,
                vec![
                    cmp(Comparator::Gt, "a", json!(1.5)),
                    Operation::new(
                        Operator::Or,
                        vec![
                            cmp(Comparator::Lt, "b", json!(-2)),
                            cmp(Comparator::Ne, "c", json!(true))
                        ]
                    )
                    .into()
                ]
            )
            .into()
        );
        assert_eq!(parser.parse("and(eq(\"a\", 1))").unwrap(), cmp(Comparator::Eq, "a", json!(1)));
        assert_eq!(
            parser.parse("in(\"tags\", [\"x\", 'y', 2])").unwrap(),
            cmp(Comparator::In, "tags", json!(["x", "y", 2]))
        );
        assert_eq!(
            parser.parse("in(\"tags\", [])").unwrap(),
            cmp(Comparator::In, "tags", json!([]))
        );
        assert_eq!(
            parser.parse("gte(\"day\", \"2023-09-01\")").unwrap(),
            cmp(Comparator::Gte, "day", json!({"date": "2023-09-01", "type": "date"}))
        );
        assert_eq!(
            parser.parse("lt(\"at\", 2023-09-01T10:00:00Z)").unwrap(),
            cmp(
                Comparator::Lt,
                "at",
                json!({"datetime": "2023-09-01T10:00:00Z", "type": "datetime"})
            )
        );
        assert!(parser.parse("lt(\"at\", \"2023-09-01T25:00:00\")").is_err());
        assert_eq!(
            parser.parse("eq(\"x\", 1e3)").unwrap(),
            cmp(Comparator::Eq, "x", json!(1000.0))
        );
        assert_eq!(
            parser.parse("eq(\"x\", FALSE)").unwrap(),
            cmp(Comparator::Eq, "x", json!(false))
        );
        assert_eq!(
            parser.parse("eq(\"x\", \"a\\\"b\")").unwrap(),
            cmp(Comparator::Eq, "x", json!("a\\\"b"))
        );
        assert!(parser.parse("foo(\"x\", 1)").unwrap_err().to_string().contains(
            "Received unrecognized function foo. Valid functions are [<Operator.AND: 'and'>"
        ));
        assert!(parser.parse("eq(\"x\", 1) junk").is_err());
        assert!(parser.parse("eq()").is_err());
    }

    #[test]
    fn enforces_allowed_functions_and_attributes() {
        let attrs = vec!["a".to_owned()];
        let parser = get_parser(Some(&[Comparator::Eq]), Some(&[Operator::And]), Some(&attrs));
        let err = parser.parse("gt(\"a\", 1)").unwrap_err().to_string();
        assert!(err.contains(
            "Received disallowed comparator gt. Allowed comparators are [<Comparator.EQ: 'eq'>]"
        ));
        let err = parser.parse("or(eq(\"a\", 1), eq(\"a\", 2))").unwrap_err().to_string();
        assert!(err.contains(
            "Received disallowed operator or. Allowed operators are [<Operator.AND: 'and'>]"
        ));
        let err = parser.parse("eq(\"b\", 1)").unwrap_err().to_string();
        assert!(err.contains("Received invalid attributes b. Allowed attributes are ['a']"));
    }

    #[test]
    fn fixes_invalid_directives() {
        let attrs = vec!["foo".to_owned()];
        let filter = Operation::new(
            Operator::And,
            vec![cmp(Comparator::Eq, "foo", json!(1)), cmp(Comparator::Eq, "bar", json!(2))],
        );
        assert_eq!(
            fix_filter_directive(Some(filter.into()), None, None, Some(&attrs)),
            Some(cmp(Comparator::Eq, "foo", json!(1)))
        );
        let lt = cmp(Comparator::Lt, "foo", json!(1));
        assert_eq!(
            fix_filter_directive(Some(lt.clone()), Some(&[Comparator::Eq]), None, None),
            None
        );
        assert_eq!(fix_filter_directive(Some(lt.clone()), None, None, None), Some(lt));
    }

    #[test]
    fn output_parser_follows_python() {
        let parser = StructuredQueryOutputParser::from_components(None, None, None, false);
        let text = "```json\n{\n    \"query\": \"\",\n    \"filter\": \"NO_FILTER\",\n    \"limit\": 2\n}\n```";
        assert_eq!(parser.parse(text).unwrap(), StructuredQuery::new(" ", None, Some(2)));
        let text = "{\"query\": \"love\", \"filter\": \"eq(\\\"a\\\", 1)\", \"limit\": 0}";
        assert_eq!(
            parser.parse(text).unwrap(),
            StructuredQuery::new("love", Some(cmp(Comparator::Eq, "a", json!(1))), None)
        );
        let err = parser.parse("{\"query\": \"x\"}").unwrap_err().to_string();
        assert!(err.contains("Parsing text\n{\"query\": \"x\"}\n raised following error:\n"));
        assert!(err.contains("Expected key `filter` to be present"));
        let fixing =
            StructuredQueryOutputParser::from_components(Some(&[Comparator::Eq]), None, None, true);
        let text = "{\"query\": \"x\", \"filter\": \"and(eq(\\\"a\\\", 1), gt(\\\"b\\\", 2))\"}";
        assert_eq!(
            fixing.parse(text).unwrap(),
            StructuredQuery::new("x", Some(cmp(Comparator::Eq, "a", json!(1))), None)
        );
    }

    #[test]
    fn python_format_handles_braces() {
        assert_eq!(py_format("{{a}} {b}", &[("b", "{x}")]).unwrap(), "{a} {x}");
        assert!(py_format("{c}", &[]).is_err());
        assert!(py_format("}", &[]).is_err());
    }

    #[test]
    fn prompt_matches_python() {
        let info = vec![
            AttributeInfo::new("artist", "Name of the song artist", "string"),
            AttributeInfo::new("length", "Length in seconds", "integer"),
        ];
        let prompt = get_query_constructor_prompt(
            "Lyrics of a song",
            &info,
            &QueryConstructorOptions::default(),
        )
        .unwrap();
        let text = prompt.format("songs {about} love").unwrap();
        let expected_prefix = "Your goal is to structure the user's query to match the request schema provided below.\n\n<< Structured Request Schema >>\nWhen responding use a markdown code snippet with a JSON object formatted in the following schema:\n\n```json\n{\n    \"query\": string \\ text string to compare to document contents\n    \"filter\": string \\ logical condition statement for filtering documents\n}\n```\n";
        assert!(text.starts_with(expected_prefix), "{text}");
        assert!(text.contains(
            "- `comp` (eq | ne | gt | gte | lt | lte | contain | like | in | nin): comparator"
        ));
        assert!(text.contains("- `op` (and | or | not): logical operator"));
        assert!(text.contains("If there are no filters that should be applied return \"NO_FILTER\" for the filter value.\n\n<< Example 1. >>\nData Source:\n```json\n{\n    \"content\": \"Lyrics of a song\",\n    \"attributes\": {\n        \"artist\": {\n"));
        assert!(text.contains("\"filter\": \"and(or(eq(\\\"artist\\\", \\\"Taylor Swift\\\"), eq(\\\"artist\\\", \\\"Katy Perry\\\")), lt(\\\"length\\\", 180), eq(\\\"genre\\\", \\\"pop\\\"))\"\n}\n```\n\n\n<< Example 2. >>"));
        let expected_suffix = "<< Example 3. >>\nData Source:\n```json\n{\n    \"content\": \"Lyrics of a song\",\n    \"attributes\": {\n    \"artist\": {\n        \"description\": \"Name of the song artist\",\n        \"type\": \"string\"\n    },\n    \"length\": {\n        \"description\": \"Length in seconds\",\n        \"type\": \"integer\"\n    }\n}\n}\n```\n\nUser Query:\nsongs {about} love\n\nStructured Request:\n";
        assert!(text.ends_with(expected_suffix), "{text}");

        let limited = get_query_constructor_prompt(
            "c",
            &[],
            &QueryConstructorOptions { enable_limit: true, ..Default::default() },
        )
        .unwrap();
        let text = limited.format("q").unwrap();
        assert!(text.contains("\"limit\": int \\ the number of documents to retrieve"));
        assert!(text.contains("<< Example 4. >>"));

        let pairs = get_query_constructor_prompt(
            "c",
            &[],
            &QueryConstructorOptions {
                examples: Some(QueryExamples::Pairs(vec![(
                    "q1".into(),
                    json!({"filter": "NO_FILTER", "query": "é"}),
                )])),
                ..Default::default()
            },
        )
        .unwrap();
        let text = pairs.format("q").unwrap();
        assert!(text.contains("<< Data Source >>\n```json\n{\n    \"content\": \"c\",\n    \"attributes\": {}\n}\n```\n"));
        assert!(text.contains("<< Example 1. >>\nUser Query:\nq1\n\nStructured Request:\n```json\n{\n    \"filter\": \"NO_FILTER\",\n    \"query\": \"\\u00e9\"\n}\n```\n"));
        assert!(text.ends_with("<< Example 2. >>\nUser Query:\nq\n\nStructured Request:\n"));
    }
}

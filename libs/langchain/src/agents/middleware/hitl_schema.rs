//! The per-call `response_schema` of Python's `HumanInTheLoopMiddleware`
//! (`_decision_schema`), and its check of answers, which in Python is
//! Pydantic's: the same JSON schema and the same error text.

use std::collections::BTreeMap;

use langchain_core::utils::python::{repr_str, repr_value};
use langchain_core::{Error, Result};
use serde_json::{Map, Value, json};

use crate::agents::approval::{Decision, DecisionKind};
use crate::agents::tool::AgentTool;

/// The Pydantic version whose error text is reproduced.
const PYDANTIC_DOCS: &str = "https://errors.pydantic.dev/2.14/v/";

fn object(entries: impl IntoIterator<Item = (&'static str, Value)>) -> Value {
    Value::Object(entries.into_iter().map(|(key, value)| (key.to_owned(), value)).collect())
}

fn literal(value: &str, title: &str) -> Value {
    object([("const", json!(value)), ("title", json!(title)), ("type", json!("string"))])
}

fn text_field(title: &str) -> Value {
    object([("title", json!(title)), ("type", json!("string"))])
}

/// A model's schema, keys in Pydantic's order.
fn model(
    description: Option<&str>,
    properties: Vec<(&str, Value)>,
    required: &[&str],
    title: &str,
) -> Value {
    let mut schema = Map::new();
    if let Some(description) = description {
        schema.insert("description".into(), json!(description));
    }
    let properties: Map<String, Value> =
        properties.into_iter().map(|(key, value)| (key.to_owned(), value)).collect();
    schema.insert("properties".into(), Value::Object(properties));
    schema.insert("required".into(), json!(required));
    schema.insert("title".into(), json!(title));
    schema.insert("type".into(), json!("object"));
    Value::Object(schema)
}

const APPROVE_DOC: &str = "Response when a human approves the action.";
const REJECT_DOC: &str = "Response when a human rejects the action.";
const RESPOND_DOC: &str = "Response when a human answers on behalf of the tool, skipping \
                           execution.\n\nUsed for \"ask user\" style tools whose real \
                           implementation is the human's\nresponse. The tool is not executed; \
                           instead, a synthetic `ToolMessage` with\n`status=\"success\"` and \
                           the provided `message` is returned to the model.";

/// The name a tool's argument model has in `$defs`: its title, or the tool's
/// name, as Python names a tool's `tool_call_schema` after the tool.
fn args_model_name(tool: &dyn AgentTool) -> String {
    let definition = tool.definition();
    match definition.parameters.get("title").and_then(Value::as_str) {
        Some(title) => title.to_owned(),
        None => definition.name.clone(),
    }
}

/// Python's `_decision_schema(...)` as `TypeAdapter(...).json_schema()`
/// gives it: the decisions `allowed`, the edit pinned to the tool `name` with
/// the tool's own argument schema.
pub(super) fn decision_schema(
    allowed: &[DecisionKind],
    name: &str,
    tool: Option<&dyn AgentTool>,
) -> Value {
    let mut defs = BTreeMap::new();
    let mut members = Vec::new();
    for kind in unique(allowed) {
        let (title, schema) = match kind {
            DecisionKind::Approve => (
                "ApproveDecision",
                model(
                    Some(APPROVE_DOC),
                    vec![("type", literal("approve", "Type"))],
                    &["type"],
                    "ApproveDecision",
                ),
            ),
            DecisionKind::Reject => (
                "RejectDecision",
                model(
                    Some(REJECT_DOC),
                    vec![("type", literal("reject", "Type")), ("message", text_field("Message"))],
                    &["type"],
                    "RejectDecision",
                ),
            ),
            DecisionKind::Respond => (
                "RespondDecision",
                model(
                    Some(RESPOND_DOC),
                    vec![("type", literal("respond", "Type")), ("message", text_field("Message"))],
                    &["type", "message"],
                    "RespondDecision",
                ),
            ),
            DecisionKind::Edit => {
                let args = match tool {
                    Some(tool) => {
                        let title = args_model_name(tool);
                        let mut parameters = tool.definition().parameters.clone();
                        if let Some(map) = parameters.as_object_mut() {
                            // Pydantic gathers nested models in the top `$defs`.
                            if let Some(Value::Object(nested)) = map.remove("$defs") {
                                defs.extend(nested);
                            }
                            map.remove("$schema");
                            map.entry("title").or_insert_with(|| json!(title));
                        }
                        defs.insert(title.clone(), sorted(parameters));
                        json!({"$ref": format!("#/$defs/{title}")})
                    }
                    None => object([("title", json!("Args")), ("type", json!("object"))]),
                };
                let action = model(
                    None,
                    vec![("name", literal(name, "Name")), ("args", args)],
                    &["name", "args"],
                    "EditedAction",
                );
                defs.insert("EditedAction".into(), action);
                (
                    "EditDecision",
                    model(
                        None,
                        vec![
                            ("type", literal("edit", "Type")),
                            ("edited_action", json!({"$ref": "#/$defs/EditedAction"})),
                        ],
                        &["type", "edited_action"],
                        "EditDecision",
                    ),
                )
            }
        };
        members.push((kind, title, schema));
    }
    let mut schema = Map::new();
    if let [(_, _, only)] = &members[..] {
        if !defs.is_empty() {
            schema.insert("$defs".into(), Value::Object(defs.into_iter().collect()));
        }
        if let Value::Object(only) = only {
            schema.extend(only.clone());
        }
        return Value::Object(schema);
    }
    let mut mapping = Map::new();
    let mut one_of = Vec::new();
    for (kind, title, member) in members {
        defs.insert(title.to_owned(), member);
        mapping.insert(kind.as_str().to_owned(), json!(format!("#/$defs/{title}")));
        one_of.push(json!({"$ref": format!("#/$defs/{title}")}));
    }
    schema.insert("$defs".into(), Value::Object(defs.into_iter().collect()));
    schema.insert(
        "discriminator".into(),
        object([("mapping", Value::Object(mapping)), ("propertyName", json!("type"))]),
    );
    schema.insert("oneOf".into(), Value::Array(one_of));
    Value::Object(schema)
}

/// A schema's keys in Pydantic's sorted order, the order of `properties`
/// kept.
fn sorted(schema: Value) -> Value {
    match schema {
        Value::Object(map) => {
            let entries: BTreeMap<String, Value> = map.into_iter().collect();
            Value::Object(entries.into_iter().collect())
        }
        other => other,
    }
}

fn unique(allowed: &[DecisionKind]) -> Vec<DecisionKind> {
    let mut seen = Vec::new();
    for kind in allowed {
        if !seen.contains(kind) {
            seen.push(*kind);
        }
    }
    seen
}

/// One Pydantic error line.
struct Problem {
    loc: Vec<String>,
    kind: &'static str,
    message: String,
    input: Value,
}

impl Problem {
    fn new(loc: &[String], kind: &'static str, message: impl Into<String>, input: &Value) -> Self {
        Self { loc: loc.to_vec(), kind, message: message.into(), input: input.clone() }
    }
}

/// Python's type name of a JSON value.
fn python_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(number) if number.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// Python's `str()` of a value: strings as they are.
fn python_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => repr_value(other),
    }
}

/// Pydantic's `ValidationError` text.
fn validation_error(title: &str, problems: &[Problem]) -> Error {
    let count = problems.len();
    let mut text =
        format!("{count} validation error{} for {title}", if count == 1 { "" } else { "s" });
    for problem in problems {
        text.push('\n');
        if !problem.loc.is_empty() {
            text.push_str(&problem.loc.join("."));
            text.push('\n');
        }
        text.push_str(&format!(
            "  {} [type={}, input_value={}, input_type={}]\n    For further information visit \
             {PYDANTIC_DOCS}{}",
            problem.message,
            problem.kind,
            repr_value(&problem.input),
            python_type(&problem.input),
            problem.kind
        ));
    }
    Error::InvalidInput(text)
}

/// The name Pydantic gives a decision type in a tagged union's title.
fn member_title(kind: DecisionKind) -> &'static str {
    match kind {
        DecisionKind::Approve => "ApproveDecision",
        // The edit decision is wrapped in `WrapValidator(_as_sent)`.
        DecisionKind::Edit => "function-wrap[_as_sent()]",
        DecisionKind::Reject => "RejectDecision",
        DecisionKind::Respond => "RespondDecision",
    }
}

/// Checks a per-call answer as Python's `interrupt(..., response_schema=...)`
/// does, with Pydantic's lax rules and error text. The answer is used as
/// sent, as Python's `_as_sent` keeps it: checked, not converted.
pub(super) fn validate_decision(
    answer: &Value,
    allowed: &[DecisionKind],
    name: &str,
    tool: Option<&dyn AgentTool>,
) -> Result<Decision> {
    let members = unique(allowed);
    let mut problems = Vec::new();
    let title = match &members[..] {
        [only] => {
            check_member(*only, answer, &[], name, tool, &mut problems);
            member_title(*only).to_owned()
        }
        _ => {
            let titles: Vec<&str> = members.iter().map(|kind| member_title(*kind)).collect();
            let title = format!("tagged-union[{}]", titles.join(","));
            match answer.as_object().map(|map| map.get("type")) {
                None => problems.push(Problem::new(
                    &[],
                    "model_attributes_type",
                    "Input should be a valid dictionary or object to extract fields from",
                    answer,
                )),
                Some(None) => problems.push(Problem::new(
                    &[],
                    "union_tag_not_found",
                    "Unable to extract tag using discriminator 'type'",
                    answer,
                )),
                Some(Some(tag)) => {
                    let tag = python_str(tag);
                    match members.iter().find(|kind| kind.as_str() == tag) {
                        Some(kind) => {
                            let loc = [tag.clone()];
                            check_member(*kind, answer, &loc, name, tool, &mut problems);
                        }
                        None => {
                            let expected: Vec<String> =
                                members.iter().map(|kind| repr_str(kind.as_str())).collect();
                            problems.push(Problem::new(
                                &[],
                                "union_tag_invalid",
                                format!(
                                    "Input tag {} found using 'type' does not match any of the \
                                     expected tags: {}",
                                    repr_str(&tag),
                                    expected.join(", ")
                                ),
                                answer,
                            ));
                        }
                    }
                }
            }
            title
        }
    };
    if !problems.is_empty() {
        return Err(validation_error(&title, &problems));
    }
    serde_json::from_value(answer.clone()).map_err(|e| Error::InvalidInput(e.to_string()))
}

fn at(loc: &[String], key: &str) -> Vec<String> {
    let mut loc = loc.to_vec();
    loc.push(key.to_owned());
    loc
}

/// A required field, or the `missing` problem.
fn required<'a>(
    map: &'a Map<String, Value>,
    whole: &Value,
    loc: &[String],
    key: &str,
    problems: &mut Vec<Problem>,
) -> Option<&'a Value> {
    let value = map.get(key);
    if value.is_none() {
        problems.push(Problem::new(&at(loc, key), "missing", "Field required", whole));
    }
    value
}

fn check_literal(value: &Value, expected: &str, loc: &[String], problems: &mut Vec<Problem>) {
    if value.as_str() != Some(expected) {
        let message = format!("Input should be {}", repr_str(expected));
        problems.push(Problem::new(loc, "literal_error", message, value));
    }
}

fn check_string(value: &Value, loc: &[String], problems: &mut Vec<Problem>) {
    if !value.is_string() {
        problems.push(Problem::new(loc, "string_type", "Input should be a valid string", value));
    }
}

fn check_member(
    kind: DecisionKind,
    answer: &Value,
    loc: &[String],
    name: &str,
    tool: Option<&dyn AgentTool>,
    problems: &mut Vec<Problem>,
) {
    let Some(map) = answer.as_object() else {
        let problem = match kind {
            // `EditDecision` is a model, the others are `TypedDict`s.
            DecisionKind::Edit => Problem::new(
                loc,
                "model_type",
                "Input should be a valid dictionary or instance of EditDecision",
                answer,
            ),
            _ => Problem::new(loc, "dict_type", "Input should be a valid dictionary", answer),
        };
        problems.push(problem);
        return;
    };
    if let Some(tag) = required(map, answer, loc, "type", problems) {
        check_literal(tag, kind.as_str(), &at(loc, "type"), problems);
    }
    match kind {
        DecisionKind::Approve => {}
        DecisionKind::Reject => {
            if let Some(message) = map.get("message") {
                check_string(message, &at(loc, "message"), problems);
            }
        }
        DecisionKind::Respond => {
            if let Some(message) = required(map, answer, loc, "message", problems) {
                check_string(message, &at(loc, "message"), problems);
            }
        }
        DecisionKind::Edit => {
            let Some(action) = required(map, answer, loc, "edited_action", problems) else {
                return;
            };
            let loc = at(loc, "edited_action");
            let Some(fields) = action.as_object() else {
                problems.push(Problem::new(
                    &loc,
                    "model_type",
                    "Input should be a valid dictionary or instance of EditedAction",
                    action,
                ));
                return;
            };
            if let Some(edited) = required(fields, action, &loc, "name", problems) {
                check_literal(edited, name, &at(&loc, "name"), problems);
            }
            if let Some(args) = required(fields, action, &loc, "args", problems) {
                let loc = at(&loc, "args");
                match tool {
                    Some(tool) => {
                        let parameters = &tool.definition().parameters;
                        let defs = parameters.get("$defs").and_then(Value::as_object);
                        let checker = Checker { defs };
                        let title = args_model_name(tool);
                        checker.check_model(parameters, &title, args, &loc, problems);
                    }
                    None if !args.is_object() => problems.push(Problem::new(
                        &loc,
                        "dict_type",
                        "Input should be a valid dictionary",
                        args,
                    )),
                    None => {}
                }
            }
        }
    }
}

/// Checks values against a tool's JSON schema with Pydantic's lax rules,
/// the rules of the tool's argument model in Python.
struct Checker<'a> {
    defs: Option<&'a Map<String, Value>>,
}

impl Checker<'_> {
    fn resolve<'s>(&'s self, schema: &'s Value) -> (&'s Value, Option<String>) {
        let Some(reference) = schema.get("$ref").and_then(Value::as_str) else {
            return (schema, None);
        };
        let name = reference.rsplit('/').next().unwrap_or_default();
        match self.defs.and_then(|defs| defs.get(name)) {
            Some(target) => {
                let title = target.get("title").and_then(Value::as_str).unwrap_or(name);
                (target, Some(title.to_owned()))
            }
            None => (schema, None),
        }
    }

    /// A model: an object whose declared fields are checked in order.
    /// Fields it does not declare pass, as Pydantic ignores them.
    fn check_model(
        &self,
        schema: &Value,
        title: &str,
        value: &Value,
        loc: &[String],
        problems: &mut Vec<Problem>,
    ) {
        let Some(map) = value.as_object() else {
            let message = format!("Input should be a valid dictionary or instance of {title}");
            problems.push(Problem::new(loc, "model_type", message, value));
            return;
        };
        let required: Vec<&str> = schema
            .get("required")
            .and_then(Value::as_array)
            .map(|list| list.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let empty = Map::new();
        let properties = schema.get("properties").and_then(Value::as_object).unwrap_or(&empty);
        for (key, field) in properties {
            match map.get(key) {
                Some(field_value) => self.check(field, field_value, &at(loc, key), problems),
                None if required.contains(&key.as_str()) => {
                    problems.push(Problem::new(&at(loc, key), "missing", "Field required", value));
                }
                None => {}
            }
        }
        for key in required.iter().filter(|key| !properties.contains_key(**key)) {
            if !map.contains_key(*key) {
                problems.push(Problem::new(&at(loc, key), "missing", "Field required", value));
            }
        }
    }

    fn check(&self, schema: &Value, value: &Value, loc: &[String], problems: &mut Vec<Problem>) {
        let (schema, model_title) = self.resolve(schema);
        if let Some(title) = model_title
            && schema.get("properties").is_some()
        {
            return self.check_model(schema, &title, value, loc, problems);
        }
        if let Some(options) = schema
            .get("const")
            .map(std::slice::from_ref)
            .or_else(|| schema.get("enum").and_then(Value::as_array).map(Vec::as_slice))
        {
            if !options.contains(value) {
                let shown: Vec<String> = options.iter().map(repr_value).collect();
                let expected = match &shown[..] {
                    [] => String::new(),
                    [only] => only.clone(),
                    [rest @ .., last] => format!("{} or {last}", rest.join(", ")),
                };
                let message = format!("Input should be {expected}");
                problems.push(Problem::new(loc, "literal_error", message, value));
            }
            return;
        }
        let branches = schema
            .get("anyOf")
            .or_else(|| schema.get("oneOf"))
            .and_then(Value::as_array)
            .map(Vec::as_slice);
        if let Some(branches) = branches {
            return self.check_union(branches, value, loc, problems);
        }
        match schema.get("type") {
            Some(Value::String(kind)) => self.check_type(kind, schema, value, loc, problems),
            // A list of types, schemars' `["integer", "null"]`.
            Some(Value::Array(kinds)) => {
                let branches: Vec<Value> = kinds
                    .iter()
                    .map(|kind| {
                        let mut branch = schema.clone();
                        if let Some(map) = branch.as_object_mut() {
                            map.insert("type".into(), kind.clone());
                        }
                        branch
                    })
                    .collect();
                self.check_union(&branches, value, loc, problems);
            }
            _ if schema.get("properties").is_some() => {
                let title = schema.get("title").and_then(Value::as_str).unwrap_or("Model");
                self.check_model(schema, title, value, loc, problems);
            }
            _ => {}
        }
    }

    /// `Optional[X]` takes `None`, and otherwise is checked as `X`; other
    /// unions take what any branch takes.
    fn check_union(
        &self,
        branches: &[Value],
        value: &Value,
        loc: &[String],
        problems: &mut Vec<Problem>,
    ) {
        let is_null = |branch: &Value| branch.get("type").and_then(Value::as_str) == Some("null");
        if value.is_null() && branches.iter().any(is_null) {
            return;
        }
        let others: Vec<&Value> = branches.iter().filter(|branch| !is_null(branch)).collect();
        let mut first = None;
        for branch in &others {
            let mut found = Vec::new();
            self.check(branch, value, loc, &mut found);
            if found.is_empty() {
                return;
            }
            first.get_or_insert(found);
        }
        problems.extend(first.unwrap_or_default());
    }

    fn check_type(
        &self,
        kind: &str,
        schema: &Value,
        value: &Value,
        loc: &[String],
        problems: &mut Vec<Problem>,
    ) {
        let problem = |kind: &'static str, message: &str| Problem::new(loc, kind, message, value);
        match kind {
            "integer" => {
                if let Some(problem) = lax_int(value, loc) {
                    problems.push(problem);
                }
            }
            "number" => {
                let fits = match value {
                    Value::Number(_) | Value::Bool(_) => true,
                    Value::String(text) => parse_float(text).is_some(),
                    _ => {
                        problems.push(problem("float_type", "Input should be a valid number"));
                        return;
                    }
                };
                if !fits {
                    problems.push(problem(
                        "float_parsing",
                        "Input should be a valid number, unable to parse string as a number",
                    ));
                }
            }
            "boolean" => match value {
                Value::Bool(_) => {}
                Value::Number(number) if matches!(number.as_f64(), Some(n) if n == 0.0 || n == 1.0) =>
                    {}
                Value::Number(number) if number.is_f64() => {
                    problems.push(problem("bool_type", "Input should be a valid boolean"));
                }
                Value::Number(_) | Value::String(_) => {
                    let fits = value.as_str().is_some_and(|text| {
                        let text = text.to_ascii_lowercase();
                        ["0", "off", "f", "false", "n", "no", "1", "on", "t", "true", "y", "yes"]
                            .contains(&text.as_str())
                    });
                    if !fits {
                        problems.push(problem(
                            "bool_parsing",
                            "Input should be a valid boolean, unable to interpret input",
                        ));
                    }
                }
                _ => problems.push(problem("bool_type", "Input should be a valid boolean")),
            },
            "string" => check_string(value, loc, problems),
            "null" if !value.is_null() => {
                problems.push(problem("none_required", "Input should be None"));
            }
            "array" => {
                let Some(items) = value.as_array() else {
                    problems.push(problem("list_type", "Input should be a valid list"));
                    return;
                };
                if let Some(item_schema) = schema.get("items").filter(|items| items.is_object()) {
                    for (index, item) in items.iter().enumerate() {
                        self.check(item_schema, item, &at(loc, &index.to_string()), problems);
                    }
                }
            }
            "object" => {
                if schema.get("properties").is_some() {
                    let title = schema.get("title").and_then(Value::as_str).unwrap_or("Model");
                    self.check_model(schema, title, value, loc, problems);
                } else if !value.is_object() {
                    problems.push(problem("dict_type", "Input should be a valid dictionary"));
                }
            }
            _ => {}
        }
    }
}

/// Pydantic's lax `int`: integers, booleans, whole floats, and strings of
/// whole numbers.
fn lax_int(value: &Value, loc: &[String]) -> Option<Problem> {
    let problem = |kind: &'static str, message: &str| Some(Problem::new(loc, kind, message, value));
    match value {
        Value::Bool(_) => None,
        Value::Number(number) if !number.is_f64() => None,
        Value::Number(number) => {
            let n = number.as_f64().unwrap_or_default();
            if n.fract() != 0.0 {
                problem(
                    "int_from_float",
                    "Input should be a valid integer, got a number with a fractional part",
                )
            } else if n.abs() > 9.007_199_254_740_992e15 {
                problem(
                    "int_parsing_size",
                    "Unable to parse input string as an integer, exceeded maximum size",
                )
            } else {
                None
            }
        }
        Value::String(text) if parse_int(text) => None,
        Value::String(_) => problem(
            "int_parsing",
            "Input should be a valid integer, unable to parse string as an integer",
        ),
        _ => problem("int_type", "Input should be a valid integer"),
    }
}

/// Digits with underscores between them, Python's `int()` digits.
fn digits(text: &str) -> bool {
    !text.is_empty()
        && !text.starts_with('_')
        && !text.ends_with('_')
        && !text.contains("__")
        && text.chars().all(|c| c.is_ascii_digit() || c == '_')
}

/// A whole number as Pydantic reads it from a string: an optional sign,
/// digits, and a fraction of zeros, with whitespace around.
fn parse_int(text: &str) -> bool {
    let text = text.trim();
    let text = text.strip_prefix(['+', '-']).unwrap_or(text);
    match text.split_once('.') {
        Some((whole, zeros)) => digits(whole) && zeros.chars().all(|c| c == '0'),
        None => digits(text),
    }
}

/// A number as Python's `float()` reads it.
fn parse_float(text: &str) -> Option<f64> {
    let text = text.trim();
    if text.is_empty() || text.starts_with('_') || text.ends_with('_') || text.contains("__") {
        return None;
    }
    text.replace('_', "").parse().ok()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn lax_numbers_follow_pydantic() {
        for text in [" 5 ", "5.0", "+5", "1_000", "-0"] {
            assert!(parse_int(text), "{text}");
        }
        for text in ["5.5", "0x10", "", "1__0", "_1"] {
            assert!(!parse_int(text), "{text}");
        }
        assert_eq!(parse_float("1_0.5"), Some(10.5));
        assert!(parse_float("inf").is_some() && parse_float("").is_none());
    }

    #[test]
    fn a_tag_that_is_not_allowed_names_the_allowed_tags() {
        let allowed = [DecisionKind::Approve, DecisionKind::Reject];
        let error = validate_decision(&json!({"type": "nope"}), &allowed, "wipe", None)
            .unwrap_err()
            .to_string();
        assert!(error.contains(
            "1 validation error for tagged-union[ApproveDecision,RejectDecision]\n  Input tag \
             'nope' found using 'type' does not match any of the expected tags: 'approve', \
             'reject' [type=union_tag_invalid, input_value={'type': 'nope'}, input_type=dict]\n    \
             For further information visit https://errors.pydantic.dev/2.14/v/union_tag_invalid"
        ));
        let one = validate_decision(&json!({}), &[DecisionKind::Approve], "wipe", None);
        assert!(one.unwrap_err().to_string().contains(
            "1 validation error for ApproveDecision\ntype\n  Field required [type=missing, \
             input_value={}, input_type=dict]"
        ));
    }
}

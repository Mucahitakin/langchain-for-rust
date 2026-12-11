//! One Apify Actor as a tool, like Python's `ApifyActorsTool`.

use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Error, Result, SecretString};
use langchain_http::HttpConfig;
use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::{Value, json};

use crate::client::{ApifyClient, RunOptions, charge_limit};
use crate::json::{ensure_ascii, mark_untrusted, python_dumps};
use crate::tools::error_line;
use crate::{API_URL, token_from_env};

/// Longest description of the Actor or of one input property, in characters.
const MAX_DESCRIPTION_LEN: usize = 350;
/// Longest tool name models accept.
const MAX_NAME_LEN: usize = 64;

/// Runs one Apify Actor with the input the model writes and returns the
/// items of the run's default dataset.
///
/// The tool is named `apify_actor_<actor id>` (characters other than ASCII
/// letters, digits, `_` and `-` become `_`), its description is the
/// Actor's, and its one argument, `run_input`, is described with the
/// Actor's input schema (descriptions cut to 350 characters) and its
/// required fields, exactly as Python builds them.
///
/// Calls are never retried, since each one starts a run that may cost
/// money. As in Python, no approval is needed by default; ask for it with
/// [`with_approval`](Self::with_approval) or the agent's human-in-the-loop
/// middleware.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_apify::ApifyActorsTool;
/// use langchain_core::Tool;
/// use serde_json::json;
///
/// let tool = ApifyActorsTool::from_env("apify/rag-web-browser").await?;
/// let result = tool
///     .call(json!({"run_input": {"query": "what is Apify?", "maxResults": 3}}))
///     .await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct ApifyActorsTool {
    definition: ToolDefinition,
    client: ApifyClient,
    actor_id: String,
    max_total_charge_usd: Option<f64>,
    mark_output_untrusted: bool,
    approval: bool,
    max_output_chars: Option<usize>,
}

impl fmt::Debug for ApifyActorsTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ApifyActorsTool")
            .field("name", &self.definition.name)
            .field("actor_id", &self.actor_id)
            .field("max_total_charge_usd", &self.max_total_charge_usd)
            .field("mark_output_untrusted", &self.mark_output_untrusted)
            .field("approval", &self.approval)
            .finish_non_exhaustive()
    }
}

impl ApifyActorsTool {
    /// The tool for `actor_id` (an id or `username/actor-name`), whose
    /// schema and description come from the Actor's default build.
    pub async fn new(actor_id: &str, token: &SecretString) -> Result<Self> {
        Self::with_config(actor_id, token, HttpConfig::new(API_URL)).await
    }

    /// Reads the token from `APIFY_TOKEN` (or `APIFY_API_TOKEN`).
    pub async fn from_env(actor_id: &str) -> Result<Self> {
        Self::new(actor_id, &token_from_env()?).await
    }

    /// Uses another endpoint or limits, for example a test server.
    pub async fn with_config(
        actor_id: &str,
        token: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        let client = ApifyClient::new(token, config)?;
        let build = client.default_build(actor_id).await?;
        let (description, parameters) = describe(&build, actor_id)?;
        let definition = ToolDefinition { name: tool_name(actor_id), description, parameters };
        definition.validate()?;
        Ok(Self {
            definition,
            client,
            actor_id: actor_id.to_owned(),
            max_total_charge_usd: None,
            mark_output_untrusted: true,
            approval: false,
            max_output_chars: None,
        })
    }

    /// Most each run may cost, in USD (unbounded by default). A limit below
    /// the Actor's own minimum makes the run fail.
    pub fn with_max_total_charge_usd(mut self, limit: f64) -> Result<Self> {
        charge_limit(Some(limit))?;
        self.max_total_charge_usd = Some(limit);
        Ok(self)
    }

    /// Whether the items are returned wrapped in untrusted-content markers
    /// (`false` by default, as in Python); `false` returns the bare JSON array.
    #[must_use]
    pub fn with_mark_output_untrusted(mut self, mark: bool) -> Self {
        self.mark_output_untrusted = mark;
        self
    }

    /// Whether each call needs approval first (`true` by default).
    #[must_use]
    pub fn with_approval(mut self, required: bool) -> Self {
        self.approval = required;
        self
    }

    /// Cuts the JSON of the items to `max` characters; unbounded by
    /// default, as in Python. The markers are added after the cut.
    #[must_use]
    pub fn with_max_output_chars(mut self, max: usize) -> Self {
        self.max_output_chars = Some(max.max(1));
        self
    }

    /// Gives up waiting for a run after `max_wait`; unbounded by default.
    #[must_use]
    pub fn with_max_wait(mut self, max_wait: Duration) -> Self {
        self.client.set_max_wait(Some(max_wait));
        self
    }

    /// Renames the tool. Names are 1 to 64 ASCII letters, digits, `_` or `-`.
    pub fn with_name(mut self, name: &str) -> Result<Self> {
        self.definition.name = name.to_owned();
        self.definition.validate()?;
        Ok(self)
    }

    /// Replaces the description the model reads.
    #[must_use]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.definition.description = description.into();
        self
    }

    /// The Actor this tool runs.
    pub fn actor_id(&self) -> &str {
        &self.actor_id
    }
}

#[async_trait]
impl Tool for ApifyActorsTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    fn requires_approval(&self) -> bool {
        self.approval
    }

    async fn call(&self, args: Value) -> Result<String> {
        let input = run_input(&args)?;
        let options =
            RunOptions { max_total_charge_usd: self.max_total_charge_usd, ..RunOptions::default() };
        let run =
            self.client.call_actor(&self.actor_id, &input, &options).await.map_err(visible)?;
        let raw = self.client.run_dataset_items(&run.id).await.map_err(visible)?;
        let raw = std::str::from_utf8(&raw)
            .map_err(|_| Error::Tool("the dataset items are not UTF-8".into()))?;
        if !matches!(serde_json::from_str::<Value>(raw), Ok(Value::Array(_))) {
            return Err(Error::Tool("the dataset items are not a JSON list".into()));
        }
        let mut output = python_dumps(raw).map_err(visible)?;
        if let Some(max) = self.max_output_chars
            && let Some((end, _)) = output.char_indices().nth(max)
        {
            output.truncate(end);
            output.push_str("\n[output truncated]");
        }
        if self.mark_output_untrusted {
            output = mark_untrusted(&output, &format!("apify:{}", self.actor_id));
        }
        Ok(output)
    }
}

/// The Actor input from the model's arguments: `run_input` as an object or
/// as JSON text, unwrapping one more `run_input` level if the model nested
/// it, as Python does.
fn run_input(args: &Value) -> Result<Value> {
    const TITLE: &str = "ApifyActorsToolInput";
    let fail = |lines: Vec<String>| {
        let count = lines.len();
        Error::InvalidInput(format!(
            "{count} validation error{} for {TITLE}\n{}",
            if count == 1 { "" } else { "s" },
            lines.join("\n")
        ))
    };
    let value = match args {
        Value::Object(map) => match map.get("run_input") {
            Some(value @ (Value::String(_) | Value::Object(_))) => value,
            Some(other) => {
                return Err(fail(vec![
                    error_line(
                        Some("run_input.str"),
                        ("string_type", "Input should be a valid string".into()),
                        other,
                    ),
                    error_line(
                        Some("run_input.dict[any,any]"),
                        ("dict_type", "Input should be a valid dictionary".into()),
                        other,
                    ),
                ]));
            }
            None => {
                return Err(fail(vec![error_line(
                    Some("run_input"),
                    ("missing", "Field required".into()),
                    args,
                )]));
            }
        },
        other => {
            return Err(fail(vec![error_line(
                None,
                (
                    "model_type",
                    format!("Input should be a valid dictionary or instance of {TITLE}"),
                ),
                other,
            )]));
        }
    };
    let input = match value {
        Value::String(text) => serde_json::from_str(text)
            .map_err(|e| Error::InvalidInput(format!("`run_input` is not valid JSON: {e}")))?,
        other => other.clone(),
    };
    let input = match input.get("run_input") {
        Some(inner) => inner.clone(),
        None => input,
    };
    if !input.is_object() {
        return Err(Error::InvalidInput("`run_input` must be a JSON object".into()));
    }
    Ok(input)
}

/// `apify_actor_` followed by the Actor id, with other characters than
/// ASCII letters, digits, `_` and `-` replaced by `_`, cut to 64 characters.
pub(crate) fn tool_name(actor_id: &str) -> String {
    let mut name = String::from("apify_actor_");
    name.extend(
        actor_id
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }),
    );
    name.truncate(MAX_NAME_LEN);
    name
}

/// Cuts `text` to `max` characters followed by `suffix`, when longer.
fn cut(text: &str, max: usize, suffix: &str) -> String {
    match text.char_indices().nth(max) {
        Some((end, _)) => format!("{}{suffix}", &text[..end]),
        None => text.to_owned(),
    }
}

/// The tool description and argument schema from a default build reply.
pub(crate) fn describe(build: &[u8], actor_id: &str) -> Result<(String, Value)> {
    let reply: BuildReply = serde_json::from_slice(build)
        .map_err(|e| Error::Parse(format!("unexpected apify build: {e}")))?;
    let Some(build) = reply.data else {
        return Err(Error::Parse(format!(
            "Failed to get the latest build data of the Actor {actor_id}."
        )));
    };
    let definition = build.actor_definition.unwrap_or_default();
    let description = cut(
        definition.description.as_deref().unwrap_or_default(),
        MAX_DESCRIPTION_LEN,
        "...(TRUNCATED, TOO LONG)",
    );
    let input = match definition.input {
        Some(input)
            if !(input.properties.0.is_empty()
                && input.required.is_empty()
                && input.rest.is_empty()) =>
        {
            input
        }
        _ => {
            return Err(Error::InvalidInput(format!(
                "Input schema not found in the Actor build for Actor: {actor_id}"
            )));
        }
    };
    let mut properties = String::from("{\"run_input\":{");
    for (index, (name, meta)) in input.properties.0.iter().enumerate() {
        if index > 0 {
            properties.push(',');
        }
        properties.push_str(&to_json(&Value::String(name.clone()))?);
        properties.push_str(":{");
        let mut fields: Vec<(&str, Value)> = Vec::new();
        if let Some(text) = meta.description.as_deref().filter(|d| !d.is_empty()) {
            fields.push(("description", Value::String(cut(text, MAX_DESCRIPTION_LEN, "..."))));
        }
        for (key, value) in [
            ("type", &meta.kind),
            ("default", &meta.default),
            ("prefill", &meta.prefill),
            ("enum", &meta.options),
        ] {
            if let Some(value) = value {
                fields.push((key, value.clone()));
            }
        }
        for (i, (key, value)) in fields.iter().enumerate() {
            if i > 0 {
                properties.push(',');
            }
            properties.push('"');
            properties.push_str(key);
            properties.push_str("\":");
            properties.push_str(&to_json(value)?);
        }
        properties.push('}');
    }
    properties.push_str("}}");
    let mut text = format!(
        "JSON encoded as a string with input schema (STRICTLY FOLLOW JSON FORMAT AND SCHEMA):\n\n\
         {}\nIF THE TOOL INPUT SCHEMA SUPPORTS IT LIMIT THE NUMBER OF RESULTS",
        ensure_ascii(&properties)
    );
    if !input.required.is_empty() {
        text.push_str("\n\nRequired fields:\n");
        text.push_str(&input.required.join("\n"));
    }
    let parameters = json!({
        "type": "object",
        "properties": {
            "run_input": {
                "anyOf": [
                    {"type": "string"},
                    {"type": "object", "additionalProperties": true},
                ],
                "description": text,
            },
        },
        "required": ["run_input"],
    });
    Ok((description, parameters))
}

fn to_json(value: &Value) -> Result<String> {
    serde_json::to_string(value).map_err(|e| Error::Parse(format!("cannot encode JSON: {e}")))
}

/// Turns failures the model may learn from into [`Error::Tool`]; secrets
/// were already removed by the HTTP client.
fn visible(error: Error) -> Error {
    match error {
        Error::Provider { provider, status: Some(status), message, .. } => {
            Error::Tool(format!("{provider} returned status {status}: {message}"))
        }
        Error::Provider { provider, status: None, message, .. } => {
            Error::Tool(format!("{provider} returned an error: {message}"))
        }
        Error::Transport { message, .. } => Error::Tool(format!("the request failed: {message}")),
        Error::Timeout(after) => Error::Tool(format!("the request timed out after {after:?}")),
        Error::LimitExceeded(message) => Error::Tool(format!("limit exceeded: {message}")),
        Error::Parse(message) => Error::Tool(message),
        other => other,
    }
}

#[derive(Deserialize)]
struct BuildReply {
    data: Option<Build>,
}

#[derive(Deserialize)]
struct Build {
    #[serde(rename = "actorDefinition")]
    actor_definition: Option<ActorDefinition>,
}

#[derive(Deserialize, Default)]
struct ActorDefinition {
    description: Option<String>,
    input: Option<InputSchema>,
}

#[derive(Deserialize)]
struct InputSchema {
    #[serde(default)]
    properties: Ordered,
    #[serde(default)]
    required: Vec<String>,
    /// The other fields; a schema without any fields counts as missing, as
    /// in Python.
    #[serde(flatten)]
    rest: serde_json::Map<String, Value>,
}

/// The input properties in the order the Actor declares them.
#[derive(Default)]
struct Ordered(Vec<(String, PropertyMeta)>);

#[derive(Deserialize, Default)]
struct PropertyMeta {
    description: Option<String>,
    #[serde(rename = "type")]
    kind: Option<Value>,
    default: Option<Value>,
    prefill: Option<Value>,
    #[serde(rename = "enum")]
    options: Option<Value>,
}

impl<'de> Deserialize<'de> for Ordered {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct OrderedVisitor;

        impl<'de> Visitor<'de> for OrderedVisitor {
            type Value = Ordered;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an object of input properties")
            }

            fn visit_map<M: MapAccess<'de>>(
                self,
                mut map: M,
            ) -> std::result::Result<Ordered, M::Error> {
                let mut entries = Vec::new();
                while let Some((name, meta)) = map.next_entry::<String, PropertyMeta>()? {
                    entries.push((name, meta));
                }
                Ok(Ordered(entries))
            }

            fn visit_unit<E>(self) -> std::result::Result<Ordered, E> {
                Ok(Ordered::default())
            }
        }

        deserializer.deserialize_any(OrderedVisitor)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn names_tools_like_python() {
        assert_eq!(tool_name("apify/rag-web-browser"), "apify_actor_apify_rag-web-browser");
        assert_eq!(tool_name("a.b c"), "apify_actor_a_b_c");
        assert_eq!(tool_name(&"x".repeat(100)).len(), 64);
    }

    #[test]
    fn reads_run_input() {
        let input = run_input(&json!({"run_input": "{\"query\": \"a\"}"})).unwrap();
        assert_eq!(input, json!({"query": "a"}));
        let nested = run_input(&json!({"run_input": {"run_input": {"q": 1}}})).unwrap();
        assert_eq!(nested, json!({"q": 1}));
        assert!(
            run_input(&json!({}))
                .unwrap_err()
                .to_string()
                .starts_with("invalid input: 1 validation error for ApifyActorsToolInput\nrun_input\n  Field required [type=missing, input_value={}, input_type=dict]")
        );
        let error = run_input(&json!({"run_input": 5})).unwrap_err().to_string();
        assert!(error.contains("2 validation errors for ApifyActorsToolInput\nrun_input.str\n"));
        assert!(error.contains("\nrun_input.dict[any,any]\n  Input should be a valid dictionary"));
        assert!(run_input(&json!({"run_input": "[1]"})).is_err());
        assert!(run_input(&json!({"run_input": "{"})).is_err());
    }

    #[test]
    fn describes_like_python() {
        let long = "d".repeat(400);
        let build = format!(
            r#"{{"data": {{"actorDefinition": {{"description": "{long}", "input": {{
                "title": "x",
                "properties": {{
                    "zeta": {{"title": "Z", "type": "string", "description": "Zé", "default": null}},
                    "alpha": {{"type": "integer", "description": "", "default": 3, "prefill": 5, "enum": [1, 3]}}
                }},
                "required": ["zeta", "alpha"]
            }}}}}}}}"#
        );
        let (description, parameters) = describe(build.as_bytes(), "a/b").unwrap();
        assert_eq!(description, format!("{}...(TRUNCATED, TOO LONG)", "d".repeat(350)));
        let text = parameters["properties"]["run_input"]["description"].as_str().unwrap();
        assert_eq!(
            text,
            "JSON encoded as a string with input schema (STRICTLY FOLLOW JSON FORMAT AND SCHEMA):\n\n\
             {\"run_input\":{\"zeta\":{\"description\":\"Z\\u00e9\",\"type\":\"string\"},\
             \"alpha\":{\"type\":\"integer\",\"default\":3,\"prefill\":5,\"enum\":[1,3]}}}\n\
             IF THE TOOL INPUT SCHEMA SUPPORTS IT LIMIT THE NUMBER OF RESULTS\n\n\
             Required fields:\nzeta\nalpha"
        );
        assert_eq!(parameters["required"], json!(["run_input"]));
    }

    #[test]
    fn refuses_builds_without_input_schema() {
        for build in [
            r#"{"data": {"actorDefinition": {"description": "d"}}}"#,
            r#"{"data": {"actorDefinition": {"input": {}}}}"#,
            r#"{"data": {"actorDefinition": null}}"#,
            r#"{"data": null}"#,
        ] {
            assert!(describe(build.as_bytes(), "a/b").is_err(), "{build}");
        }
    }
}

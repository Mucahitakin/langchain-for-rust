//! Shared code of the tools: argument parsing, output limits, URL encoding
//! and error mapping.

// Each helper is compiled only for the tools that use it.
#![cfg_attr(not(feature = "all"), allow(dead_code, unused_imports, unused_macros))]

use std::fmt::Write as _;
#[cfg(feature = "tools-http")]
use std::time::Duration;

use langchain_core::tools::ToolDefinition;
use langchain_core::{Error, Result};
#[cfg(feature = "tools-http")]
use langchain_http::HttpConfig;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::Value;

/// Characters of output returned to the model unless set otherwise.
pub(crate) const DEFAULT_MAX_OUTPUT_CHARS: usize = 20_000;
/// Deadline of one request of a tool, unless set otherwise.
#[cfg(feature = "tools-http")]
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30);
/// Largest reply a tool reads, unless set otherwise.
#[cfg(feature = "tools-http")]
const DEFAULT_MAX_RESPONSE_BYTES: usize = 8 * 1024 * 1024;

/// The definition of a tool named `name` (a valid name, fixed in the code)
/// whose arguments have the type `A`.
pub(crate) fn definition<A: JsonSchema>(name: &str, description: &str) -> ToolDefinition {
    let mut parameters = schemars::schema_for!(A).to_value();
    if let Some(object) = parameters.as_object_mut() {
        object.remove("$schema");
    }
    ToolDefinition { name: name.to_owned(), description: description.to_owned(), parameters }
}

/// Reads the model's arguments into the tool's input type.
pub(crate) fn parse_args<A: DeserializeOwned>(args: Value) -> Result<A> {
    serde_json::from_value(args)
        .map_err(|e| Error::InvalidInput(format!("arguments do not match the schema: {e}")))
}

/// Cuts `text` to `max` characters, saying so at the end.
pub(crate) fn limit_chars(mut text: String, max: usize) -> String {
    if let Some((end, _)) = text.char_indices().nth(max) {
        text.truncate(end);
        text.push_str("\n[output truncated]");
    }
    text
}

/// The first `max` characters of `text`, with `…` when cut.
pub(crate) fn shorten(text: &str, max: usize) -> String {
    match text.char_indices().nth(max) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text.to_owned(),
    }
}

/// `text` without surrounding blanks, or an error naming `what` when empty.
pub(crate) fn required<'a>(what: &str, text: &'a str) -> Result<&'a str> {
    let text = text.trim();
    if text.is_empty() {
        return Err(Error::InvalidInput(format!("the {what} is empty")));
    }
    Ok(text)
}

/// Serializes a reply for the model.
pub(crate) fn to_json(value: &impl serde::Serialize) -> Result<String> {
    serde_json::to_string(value)
        .map_err(|e| Error::Parse(format!("the result cannot be encoded: {e}")))
}

/// Percent-encodes everything but ASCII letters, digits and `-._~`.
pub(crate) fn percent_encode(text: &str) -> String {
    let mut encoded = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            encoded.push(char::from(byte));
        } else {
            let _ = write!(encoded, "%{byte:02X}");
        }
    }
    encoded
}

/// A query string, `a=1&b=2`, with names and values percent-encoded.
pub(crate) fn query_string(pairs: &[(&str, &str)]) -> String {
    let mut query = String::new();
    for (name, value) in pairs {
        if !query.is_empty() {
            query.push('&');
        }
        query.push_str(&percent_encode(name));
        query.push('=');
        query.push_str(&percent_encode(value));
    }
    query
}

/// One URL path segment holding `value`, percent-encoded so that it stays
/// one segment. Empty values and `.` / `..` (which URL parsers resolve, even
/// encoded) are refused, so a value cannot reach another endpoint.
pub(crate) fn path_segment(what: &str, value: &str) -> Result<String> {
    if value.is_empty() || value == "." || value == ".." || value.len() > 1024 {
        return Err(Error::InvalidInput(format!("the {what} is not a valid identifier")));
    }
    Ok(percent_encode(value))
}

/// Defaults for a tool's HTTP client: a 30 second deadline and replies of
/// at most 8 MiB.
#[cfg(feature = "tools-http")]
pub(crate) fn default_config(base_url: impl Into<String>) -> HttpConfig {
    let mut config = HttpConfig::new(base_url);
    config.timeout = DEFAULT_TIMEOUT;
    config.max_response_bytes = DEFAULT_MAX_RESPONSE_BYTES;
    config
}

/// Turns failures the model may learn from into [`Error::Tool`], whose text
/// it sees. Secrets were already removed by the HTTP client; configuration
/// errors are left as they are, so they stay hidden from the model.
pub(crate) fn visible(error: Error) -> Error {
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

/// Removes HTML tags and decodes the common entities, without recursion,
/// for snippets that arrive as HTML.
pub(crate) fn strip_html(html: &str) -> String {
    let mut text = String::with_capacity(html.len());
    let mut in_tag = false;
    for c in html.chars() {
        match c {
            '<' => in_tag = true,
            '>' if in_tag => {
                in_tag = false;
                text.push(' ');
            }
            _ if !in_tag => text.push(c),
            _ => {}
        }
    }
    let text = text
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#x27;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&nbsp;", " ")
        .replace("&amp;", "&");
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Adds `with_name`, `with_description` and `with_max_output_chars` to a
/// tool with the fields `definition` and `max_output_chars`.
macro_rules! tool_setters {
    ($ty:ty) => {
        impl $ty {
            /// Renames the tool, for example to tell two search tools apart.
            /// Names are 1 to 64 ASCII letters, digits, `_` or `-`.
            pub fn with_name(mut self, name: &str) -> langchain_core::Result<Self> {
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

            /// Cuts the text returned to the model to `max` characters
            /// (20 000 by default).
            #[must_use]
            pub fn with_max_output_chars(mut self, max: usize) -> Self {
                self.max_output_chars = max.max(1);
                self
            }
        }
    };
}

/// Adds `with_approval` to a tool with the field `approval`.
macro_rules! approval_setter {
    ($ty:ty) => {
        impl $ty {
            /// Whether each call needs approval first (`true` by default,
            /// since the tool acts on the world).
            #[must_use]
            pub fn with_approval(mut self, required: bool) -> Self {
                self.approval = required;
                self
            }
        }
    };
}

/// Arguments of the tools that take one search query, like the
/// `BaseTool`s of LangChain Python whose `_run` takes `query`.
#[derive(Debug, serde::Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct QueryInput {
    /// The search query.
    pub query: String,
}

/// Defines a tool `$tool` with one `query` argument that calls `run` (or
/// `$method`) of the API wrapper `$wrapper`, like the `*QueryRun` tools of LangChain
/// Python.
macro_rules! query_run_tool {
    ($(#[$doc:meta])* $tool:ident, $wrapper:ty, $name:expr, $description:expr) => {
        $crate::tools::common::query_run_tool!(
            $(#[$doc])* $tool, $wrapper, $name, $description, run
        );
    };
    ($(#[$doc:meta])* $tool:ident, $wrapper:ty, $name:expr, $description:expr, $method:ident) => {
        $(#[$doc])*
        #[derive(Debug, Clone)]
        pub struct $tool {
            definition: langchain_core::tools::ToolDefinition,
            api_wrapper: $wrapper,
            max_output_chars: usize,
        }

        $crate::tools::common::tool_setters!($tool);

        impl $tool {
            #[doc = concat!("The tool `", $name, "` over `api_wrapper`.")]
            pub fn new(api_wrapper: $wrapper) -> Self {
                Self {
                    definition: $crate::tools::common::definition::<
                        $crate::tools::common::QueryInput,
                    >($name, $description),
                    api_wrapper,
                    max_output_chars: $crate::tools::common::DEFAULT_MAX_OUTPUT_CHARS,
                }
            }

            /// The API wrapper the tool calls.
            pub fn api_wrapper(&self) -> &$wrapper {
                &self.api_wrapper
            }
        }

        #[async_trait::async_trait]
        impl langchain_core::tools::Tool for $tool {
            fn definition(&self) -> &langchain_core::tools::ToolDefinition {
                &self.definition
            }

            async fn call(&self, args: serde_json::Value) -> langchain_core::Result<String> {
                let $crate::tools::common::QueryInput { query } =
                    $crate::tools::common::parse_args(args)?;
                let query = $crate::tools::common::required("query", &query)?;
                let text = self
                    .api_wrapper
                    .$method(query)
                    .await
                    .map_err($crate::tools::common::visible)?;
                Ok($crate::tools::common::limit_chars(text, self.max_output_chars))
            }
        }
    };
}

pub(crate) use {approval_setter, query_run_tool, tool_setters};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_and_limits() {
        assert_eq!(percent_encode("a b/é?&"), "a%20b%2F%C3%A9%3F%26");
        assert_eq!(query_string(&[("q", "x y"), ("n", "1")]), "q=x%20y&n=1");
        assert!(path_segment("id", "..").is_err());
        assert!(path_segment("id", "").is_err());
        assert_eq!(path_segment("id", "../a").unwrap_or_default(), "..%2Fa");
        assert_eq!(limit_chars("ééé".into(), 2), "éé\n[output truncated]");
        assert_eq!(limit_chars("ab".into(), 2), "ab");
        assert_eq!(shorten("abc", 2), "ab…");
        assert_eq!(strip_html("<p>a &amp; <b>b</b></p>"), "a & b");
    }
}

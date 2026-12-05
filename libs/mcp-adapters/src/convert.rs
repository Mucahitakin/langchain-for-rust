//! Turning what a server sends into tools, text and errors.

use langchain_core::tools::ToolDefinition;
use langchain_core::{Error, Result, SecretString};
use rmcp::ServiceError;
use rmcp::model::{CallToolResult, ContentBlock, ResourceContents};
use serde_json::Value;

use crate::config::McpLimits;

const MAX_ERROR_CHARS: usize = 2000;
const MAX_NOTE_CHARS: usize = 200;

/// Shortens `text` to at most `max` bytes, marking the cut.
pub(crate) fn truncate(mut text: String, max: usize) -> String {
    if text.len() > max {
        text.truncate(text.floor_char_boundary(max));
        text.push_str("\n[output truncated]");
    }
    text
}

/// Shortens text to `max` characters, without a marker line.
fn shorten(text: &str, max: usize) -> String {
    match text.char_indices().nth(max) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text.to_owned(),
    }
}

/// Removes credentials from error text and bounds its length.
pub(crate) fn redact(text: &str, secrets: &[SecretString]) -> String {
    let mut text = without_type_names(text);
    for secret in secrets.iter().map(SecretString::expose).filter(|s| !s.is_empty()) {
        text = text.replace(secret, "[REDACTED]");
    }
    shorten(&text, MAX_ERROR_CHARS)
}

/// Removes the Rust type names `rmcp` puts in transport errors.
fn without_type_names(text: &str) -> String {
    let mut rest = text;
    let mut kept = String::with_capacity(text.len());
    while let Some(start) = rest.find(" [rmcp::") {
        kept.push_str(&rest[..start]);
        match rest[start..].find("]") {
            Some(end) => rest = &rest[start + end + 1..],
            None => {
                rest = &rest[start..];
                break;
            }
        }
    }
    kept.push_str(rest);
    kept
}

/// Replaces characters a model provider would reject in a tool name.
pub(crate) fn sanitize_name(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect()
}

/// The definition the model sees for a tool of a server.
pub(crate) fn definition(
    name: String,
    tool: &rmcp::model::Tool,
    limits: &McpLimits,
) -> Result<ToolDefinition> {
    let description = tool.description.as_deref().or(tool.title.as_deref()).unwrap_or_default();
    let mut description = description.to_owned();
    if description.len() > limits.max_description_bytes {
        description.truncate(description.floor_char_boundary(limits.max_description_bytes));
        description.push('…');
    }
    let mut schema = tool.input_schema.as_ref().clone();
    schema.entry("type").or_insert_with(|| Value::String("object".into()));
    let parameters = Value::Object(schema);
    let size = serde_json::to_vec(&parameters).map(|v| v.len()).unwrap_or(usize::MAX);
    if size > limits.max_schema_bytes {
        return Err(Error::LimitExceeded(format!(
            "the input schema of MCP tool `{name}` is larger than {} bytes",
            limits.max_schema_bytes
        )));
    }
    let definition = ToolDefinition { name, description, parameters };
    definition.validate()?;
    Ok(definition)
}

/// The text of a tool result; an error when the server marked it as one.
pub(crate) fn result_text(result: CallToolResult, max: usize) -> Result<String> {
    let mut parts: Vec<String> = result.content.iter().map(content_text).collect();
    if parts.is_empty()
        && let Some(structured) = &result.structured_content
    {
        parts.push(structured.to_string());
    }
    let text = truncate(parts.join("\n"), max);
    if result.is_error == Some(true) {
        let text = if text.is_empty() { "the MCP tool failed".to_owned() } else { text };
        return Err(Error::Tool(text));
    }
    Ok(text)
}

/// Text for one content block. Binary data is described, not passed on, and
/// links are never followed.
pub(crate) fn content_text(content: &ContentBlock) -> String {
    match content {
        ContentBlock::Text(text) => text.text.clone(),
        ContentBlock::Image(image) => binary_note("image", &image.mime_type, image.data.len()),
        ContentBlock::Audio(audio) => binary_note("audio", &audio.mime_type, audio.data.len()),
        ContentBlock::Resource(embedded) => resource_text(&embedded.resource),
        ContentBlock::ResourceLink(link) => format!(
            "[resource link: {} <{}>]",
            shorten(&link.name, MAX_NOTE_CHARS),
            shorten(&link.uri, MAX_NOTE_CHARS)
        ),
        _ => "[unsupported content]".to_owned(),
    }
}

/// Text of resource contents.
pub(crate) fn resource_text(contents: &ResourceContents) -> String {
    match contents {
        ResourceContents::TextResourceContents { text, .. } => text.clone(),
        ResourceContents::BlobResourceContents { uri, mime_type, blob, .. } => format!(
            "[binary resource <{}>: {}, about {} bytes]",
            shorten(uri, MAX_NOTE_CHARS),
            shorten(mime_type.as_deref().unwrap_or("unknown type"), MAX_NOTE_CHARS),
            blob.len() / 4 * 3
        ),
        #[allow(unreachable_patterns)]
        _ => "[unsupported resource contents]".to_owned(),
    }
}

fn binary_note(kind: &str, mime_type: &str, base64_len: usize) -> String {
    format!(
        "[{kind}: {}, about {} bytes, not shown]",
        shorten(mime_type, MAX_NOTE_CHARS),
        base64_len / 4 * 3
    )
}

/// An error of a request to a server.
pub(crate) fn service_error(error: ServiceError, secrets: &[SecretString]) -> Error {
    match error {
        ServiceError::McpError(data) => Error::Tool(format!(
            "the MCP server returned an error: {}",
            redact(&data.message, secrets)
        )),
        ServiceError::Timeout { timeout } => Error::Timeout(timeout),
        ServiceError::TransportClosed => Error::Transport {
            message: "the connection to the MCP server is closed".into(),
            retryable: false,
        },
        ServiceError::ListPaginationExceeded { max_pages } => {
            Error::LimitExceeded(format!("the MCP server sent more than {max_pages} pages"))
        }
        other => {
            Error::Transport { message: redact(&other.to_string(), secrets), retryable: false }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::sync::Arc;

    use rmcp::model::{ImageContent, TextContent};
    use serde_json::json;

    use super::*;

    fn tool(schema: Value, description: &str) -> rmcp::model::Tool {
        let Value::Object(schema) = schema else { panic!("not an object") };
        let mut tool = rmcp::model::Tool::default();
        tool.name = "t".into();
        tool.description = Some(description.to_owned().into());
        tool.input_schema = Arc::new(schema);
        tool
    }

    #[test]
    fn bounds_definitions() {
        let limits =
            McpLimits { max_description_bytes: 5, max_schema_bytes: 100, ..McpLimits::default() };
        let made =
            definition("t".into(), &tool(json!({"properties": {}}), "ğğğğğ"), &limits).unwrap();
        assert_eq!(made.description, "ğğ…");
        assert_eq!(made.parameters["type"], "object");
        let big = json!({"type": "object", "description": "x".repeat(200)});
        assert!(matches!(
            definition("t".into(), &tool(big, ""), &limits),
            Err(Error::LimitExceeded(_))
        ));
        let not_object = json!({"type": "string"});
        assert!(definition("t".into(), &tool(not_object, ""), &limits).is_err());
        assert!(definition("a.b".into(), &tool(json!({}), ""), &limits).is_err());
        assert_eq!(sanitize_name("a.b/c-d_e"), "a_b_c-d_e");
    }

    #[test]
    fn maps_results() {
        let mut result = CallToolResult::default();
        result.content = vec![
            ContentBlock::Text(TextContent::new("hello")),
            ContentBlock::Image(ImageContent::new("AAAA", "image/png")),
        ];
        assert_eq!(
            result_text(result.clone(), 1000).unwrap(),
            "hello\n[image: image/png, about 3 bytes, not shown]"
        );
        result.is_error = Some(true);
        assert!(matches!(result_text(result, 1000), Err(Error::Tool(t)) if t.starts_with("hello")));

        let mut structured = CallToolResult::default();
        structured.structured_content = Some(json!({"a": 1}));
        assert_eq!(result_text(structured, 1000).unwrap(), r#"{"a":1}"#);

        let mut long = CallToolResult::default();
        long.content = vec![ContentBlock::Text(TextContent::new("x".repeat(50)))];
        assert_eq!(
            result_text(long, 10).unwrap(),
            format!("{}\n[output truncated]", "x".repeat(10))
        );
    }

    #[test]
    fn redacts_secrets() {
        let secrets = [SecretString::new("tok123")];
        assert_eq!(redact("bad token tok123", &secrets), "bad token [REDACTED]");
        assert_eq!(redact(&"y".repeat(3000), &[]).chars().count(), MAX_ERROR_CHARS + 1);
        assert_eq!(redact("Transport [rmcp::A<b::C>] error: x", &[]), "Transport error: x");
    }
}

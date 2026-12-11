//! Turning what a server sends into tools, text and errors.

use langchain_core::ContentBlock;
use langchain_core::messages::DataContent;
use langchain_core::tools::ToolCommand;
use langchain_core::tools::ToolDefinition;
use langchain_core::{Error, Result, SecretString};
use rmcp::ServiceError;
use rmcp::model::{CallToolResult, ContentBlock as McpContent, ResourceContents};
use serde_json::{Value, json};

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

/// Converts the result of an MCP tool call into the answer of the tool, like
/// `_convert_call_tool_result` of Python's `langchain-mcp-adapters`, whose
/// tools use `response_format="content_and_artifact"`.
///
/// - The content blocks become content blocks of the answer
///   ([`ToolCommand::blocks`]), as in Python: text and embedded text
///   resources are text; images and embedded image resources are base64
///   images; other embedded binary resources are base64
///   [`ContentBlock::File`] blocks; a resource link is an image (for an
///   `image/*` type) or a file with its URL and type (fetched, if at all, by
///   the model provider, never here). Audio is not supported and is an
///   error, as in Python. The text is shortened to `max_bytes` in all.
/// - `structuredContent` becomes the artifact `{"structured_content": ...}`
///   (Python's `MCPToolArtifact`); without it there is no artifact.
/// - A result marked `isError` is, with `handle_tool_errors`, an answer
///   marked as an error with these blocks (or a placeholder text when it has
///   none); without it, [`Error::Tool`] with the text of its text blocks.
pub fn convert_call_tool_result(
    result: CallToolResult,
    max_bytes: usize,
    handle_tool_errors: bool,
) -> Result<ToolCommand> {
    let mut blocks = Vec::with_capacity(result.content.len());
    for content in &result.content {
        blocks.push(content_block(content)?);
    }
    let blocks = bound_text(blocks, max_bytes);
    if result.is_error == Some(true) {
        if !handle_tool_errors || blocks.is_empty() {
            let summary = truncate(error_summary(&blocks), max_bytes);
            if !handle_tool_errors {
                return Err(Error::Tool(summary));
            }
            return Ok(ToolCommand::error(summary));
        }
        let mut command = ToolCommand::blocks(blocks);
        command.is_error = true;
        return Ok(command);
    }
    let mut command = ToolCommand::blocks(blocks);
    if let Some(structured) = result.structured_content {
        command.artifact = Some(json!({ "structured_content": structured }));
    }
    Ok(command)
}

/// Shortens the text blocks to `max` bytes in all, marking the cut; text
/// blocks after the cut are dropped.
fn bound_text(blocks: Vec<ContentBlock>, max: usize) -> Vec<ContentBlock> {
    let mut left = max;
    let mut cut = false;
    let mut kept = Vec::with_capacity(blocks.len());
    for block in blocks {
        match block {
            ContentBlock::Text { .. } if cut => {}
            ContentBlock::Text { text, .. } if text.len() > left => {
                kept.push(ContentBlock::text(truncate(text, left)));
                cut = true;
            }
            ContentBlock::Text { text, .. } => {
                left -= text.len();
                kept.push(ContentBlock::text(text));
            }
            other => kept.push(other),
        }
    }
    kept
}

/// The message of an MCP tool error, Python's `_summarize_tool_error`.
fn error_summary(blocks: &[ContentBlock]) -> String {
    let texts: Vec<&str> = blocks
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    if !texts.is_empty() {
        texts.join(
            "
",
        )
    } else if !blocks.is_empty() {
        format!(
            "MCP tool returned an error with no text content ({} non-text content block(s)).",
            blocks.len()
        )
    } else {
        "MCP tool returned an error with empty content.".to_owned()
    }
}

/// Converts one MCP content block into a LangChain content block, Python's
/// `_convert_mcp_content_to_lc_block`: text and embedded text resources are
/// text, images and embedded `image/*` blobs are base64 images, other blobs
/// are base64 files, a resource link is an image or file by URL (never
/// fetched here), and audio is an error.
pub fn convert_content_block(content: &McpContent) -> Result<ContentBlock> {
    content_block(content)
}

fn content_block(content: &McpContent) -> Result<ContentBlock> {
    Ok(match content {
        McpContent::Text(text) => ContentBlock::text(text.text.clone()),
        McpContent::Image(image) => base64_block(&image.mime_type, &image.data),
        McpContent::Audio(audio) => {
            return Err(Error::Parse(format!(
                "AudioContent conversion to LangChain content blocks is not yet supported.                  Received audio with mime type: {}",
                shorten(&audio.mime_type, MAX_NOTE_CHARS)
            )));
        }
        McpContent::Resource(embedded) => match &embedded.resource {
            ResourceContents::TextResourceContents { text, .. } => ContentBlock::text(text.clone()),
            ResourceContents::BlobResourceContents { mime_type, blob, .. } => {
                base64_block(mime_type.as_deref().unwrap_or("application/octet-stream"), blob)
            }
            #[allow(unreachable_patterns)]
            _ => return Err(Error::Parse("Unknown embedded resource type".into())),
        },
        McpContent::ResourceLink(link) => {
            let mut data = DataContent::from_url(link.uri.clone());
            data.mime_type.clone_from(&link.mime_type);
            match link.mime_type.as_deref() {
                Some(mime) if mime.starts_with("image/") => ContentBlock::Image(data),
                _ => ContentBlock::File(data),
            }
        }
        #[allow(unreachable_patterns)]
        _ => return Err(Error::Parse("Unknown MCP content type".into())),
    })
}

/// An image or a file from base64 data, Python's
/// `create_image_block(base64=...)` or `create_file_block(base64=...)`.
fn base64_block(mime_type: &str, data: &str) -> ContentBlock {
    let data: String = data.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let data = DataContent::from_base64(mime_type, data);
    if mime_type.starts_with("image/") {
        ContentBlock::Image(data)
    } else {
        ContentBlock::File(data)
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
        let png = || ContentBlock::image_base64("image/png", "AAAA");
        let mut result = CallToolResult::default();
        result.content = vec![
            McpContent::Text(TextContent::new("hello")),
            McpContent::Image(ImageContent::new(
                "AA
AA",
                "image/png",
            )),
        ];
        let command = convert_call_tool_result(result.clone(), 1000, true).unwrap();
        assert_eq!(command.content_blocks, [ContentBlock::text("hello"), png()]);
        assert_eq!(command.content, "hello");
        assert!(!command.is_error);
        assert_eq!(command.artifact, None);

        result.is_error = Some(true);
        let command = convert_call_tool_result(result.clone(), 1000, true).unwrap();
        assert!(command.is_error);
        assert_eq!(command.content_blocks, [ContentBlock::text("hello"), png()]);
        assert!(matches!(
            convert_call_tool_result(result, 1000, false),
            Err(Error::Tool(t)) if t == "hello"
        ));

        let mut images = CallToolResult::default();
        images.is_error = Some(true);
        images.content = vec![McpContent::Image(ImageContent::new("AAAA", "image/png"))];
        assert!(matches!(
            convert_call_tool_result(images, 1000, false),
            Err(Error::Tool(t)) if t.contains("(1 non-text content block(s))")
        ));
        let mut empty = CallToolResult::default();
        empty.is_error = Some(true);
        let command = convert_call_tool_result(empty, 1000, true).unwrap();
        assert_eq!(
            (command.content.as_str(), command.is_error),
            ("MCP tool returned an error with empty content.", true)
        );

        let mut structured = CallToolResult::default();
        structured.content = vec![McpContent::Text(TextContent::new(r#"{"a":1}"#))];
        structured.structured_content = Some(json!({"a": 1}));
        let command = convert_call_tool_result(structured, 1000, true).unwrap();
        assert_eq!(command.content, r#"{"a":1}"#);
        assert_eq!(command.artifact, Some(json!({"structured_content": {"a": 1}})));

        let mut audio = CallToolResult::default();
        audio.content =
            vec![McpContent::Audio(rmcp::model::AudioContent::new("AAAA", "audio/wav"))];
        assert!(matches!(convert_call_tool_result(audio, 1000, true), Err(Error::Parse(_))));

        let mut long = CallToolResult::default();
        long.content = vec![
            McpContent::Text(TextContent::new("x".repeat(6))),
            McpContent::Text(TextContent::new("y".repeat(50))),
            McpContent::Image(ImageContent::new("AAAA", "image/png")),
            McpContent::Text(TextContent::new("z")),
        ];
        let command = convert_call_tool_result(long, 10, true).unwrap();
        assert_eq!(
            command.content_blocks,
            [
                ContentBlock::text("xxxxxx"),
                ContentBlock::text(
                    "yyyy
[output truncated]"
                ),
                png()
            ]
        );
    }

    #[test]
    fn maps_resources() {
        let embedded = |contents: ResourceContents| {
            McpContent::Resource(rmcp::model::EmbeddedResource::new(contents))
        };
        let mut result = CallToolResult::default();
        result.content = vec![
            embedded(ResourceContents::text("doc text", "mem://doc")),
            embedded(ResourceContents::blob("AAAA", "mem://pic").with_mime_type("image/png")),
            embedded(ResourceContents::blob("JVBE", "mem://pdf").with_mime_type("application/pdf")),
            embedded(ResourceContents::blob("AAAA", "mem://raw")),
            McpContent::ResourceLink(
                rmcp::model::Resource::new("https://x.test/a.png", "a").with_mime_type("image/png"),
            ),
            McpContent::ResourceLink(rmcp::model::Resource::new("https://x.test/b", "b")),
        ];
        let command = convert_call_tool_result(result, 1000, true).unwrap();
        assert_eq!(
            command.content_blocks,
            [
                ContentBlock::text("doc text"),
                ContentBlock::image_base64("image/png", "AAAA"),
                ContentBlock::File(DataContent::from_base64("application/pdf", "JVBE")),
                ContentBlock::File(DataContent::from_base64("application/octet-stream", "AAAA")),
                ContentBlock::Image(
                    DataContent::from_url("https://x.test/a.png").with_mime_type("image/png")
                ),
                ContentBlock::File(DataContent::from_url("https://x.test/b")),
            ]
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

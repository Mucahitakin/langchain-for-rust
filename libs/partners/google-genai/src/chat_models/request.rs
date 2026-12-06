//! Request format. Text is borrowed, so building a request copies no prompt.

use std::borrow::Cow;

use langchain_core::language_models::{ChatRequest, ToolChoice};
use langchain_core::messages::ImageSource;
use langchain_core::{AiMessage, ContentBlock, Message, ToolMessage};
use serde::Serialize;
use serde_json::{Value, json};

use super::GENERATED_ID_PREFIX;

/// The body of a `generateContent` or `streamGenerateContent` request.
///
/// Serialize it as JSON. Text is borrowed from the [`ChatRequest`], so
/// building one copies no prompt.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct WireRequest<'a> {
    contents: Vec<WireContent<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    system_instruction: Option<SystemInstruction<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTools<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_config: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    generation_config: Option<GenerationConfig<'a>>,
}

#[derive(Serialize)]
struct SystemInstruction<'a> {
    parts: Vec<Part<'a>>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct WireTools<'a> {
    function_declarations: Vec<FunctionDeclaration<'a>>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct FunctionDeclaration<'a> {
    name: &'a str,
    description: &'a str,
    parameters_json_schema: &'a Value,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct GenerationConfig<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    stop_sequences: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    response_mime_type: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_json_schema: Option<&'a Value>,
}

#[derive(Serialize)]
struct WireContent<'a> {
    role: &'static str,
    parts: Vec<Part<'a>>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Part<'a> {
    Known(KnownPart<'a>),
    /// A part of an earlier reply, sent back exactly as received.
    Raw(&'a Value),
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase", rename_all_fields = "camelCase")]
enum KnownPart<'a> {
    Text(&'a str),
    InlineData {
        mime_type: &'a str,
        data: &'a str,
    },
    FileData {
        #[serde(skip_serializing_if = "Option::is_none")]
        mime_type: Option<&'static str>,
        file_uri: &'a str,
    },
    FunctionCall {
        name: &'a str,
        args: Cow<'a, Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<&'a str>,
    },
    FunctionResponse {
        name: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<&'a str>,
        response: Outcome<'a>,
    },
}

#[derive(Serialize)]
#[serde(rename_all = "lowercase")]
enum Outcome<'a> {
    Result(&'a str),
    Error(&'a str),
}

impl<'a> WireRequest<'a> {
    /// Builds the body. Raw reply parts are sent back only from provider
    /// blocks named `provider`, the name the replies were read with.
    pub fn new(request: &'a ChatRequest, provider: &str) -> Self {
        let system: Vec<_> = request
            .messages
            .iter()
            .filter_map(|message| match message {
                Message::System { content, .. } if !content.is_empty() => Some(text(content)),
                _ => None,
            })
            .collect();
        let declarations: Vec<_> = request
            .tools
            .iter()
            .map(|tool| FunctionDeclaration {
                name: &tool.name,
                description: &tool.description,
                parameters_json_schema: &tool.parameters,
            })
            .collect();
        let schema = request.output_schema.as_ref().map(|s| &s.schema);
        let config = GenerationConfig {
            max_output_tokens: request.max_tokens,
            temperature: request.temperature,
            stop_sequences: &request.stop,
            response_mime_type: schema.map(|_| "application/json"),
            response_json_schema: schema,
        };
        let has_config = config.max_output_tokens.is_some()
            || config.temperature.is_some()
            || !config.stop_sequences.is_empty()
            || schema.is_some();
        Self {
            contents: contents(&request.messages, provider),
            system_instruction: (!system.is_empty()).then_some(SystemInstruction { parts: system }),
            tools: if declarations.is_empty() {
                Vec::new()
            } else {
                vec![WireTools { function_declarations: declarations }]
            },
            tool_config: request.tool_choice.as_ref().and_then(tool_config),
            generation_config: has_config.then_some(config),
        }
    }
}

fn tool_config(choice: &ToolChoice) -> Option<Value> {
    let config = match choice {
        ToolChoice::Auto => json!({"mode": "AUTO"}),
        ToolChoice::None => json!({"mode": "NONE"}),
        ToolChoice::Required => json!({"mode": "ANY"}),
        ToolChoice::Tool(name) => json!({"mode": "ANY", "allowedFunctionNames": [name]}),
        _ => return None,
    };
    Some(json!({"functionCallingConfig": config}))
}

/// System messages are left out; they go into `systemInstruction`.
fn contents<'a>(messages: &'a [Message], provider: &str) -> Vec<WireContent<'a>> {
    let mut out: Vec<WireContent<'_>> = Vec::with_capacity(messages.len());
    for message in messages {
        let (role, parts) = match message {
            Message::System { .. } => continue,
            Message::Human { content, .. } => {
                ("user", content.iter().filter_map(human_part).collect())
            }
            Message::Ai(reply) => ("model", model_parts(reply, provider)),
            Message::Tool(result) => ("user", vec![function_response(result)]),
        };
        if parts.is_empty() {
            continue;
        }
        // The API expects roles to alternate, and parallel results to share one content.
        match out.last_mut() {
            Some(last) if last.role == role => last.parts.extend(parts),
            _ => out.push(WireContent { role, parts }),
        }
    }
    out
}

fn text(text: &str) -> Part<'_> {
    Part::Known(KnownPart::Text(text))
}

fn human_part(block: &ContentBlock) -> Option<Part<'_>> {
    match block {
        // The API rejects empty text.
        ContentBlock::Text { text: t } => (!t.is_empty()).then(|| text(t)),
        ContentBlock::Image { source: ImageSource::Base64 { media_type, data } } => {
            Some(Part::Known(KnownPart::InlineData { mime_type: media_type, data }))
        }
        ContentBlock::Image { source: ImageSource::Url { url } } => {
            Some(Part::Known(KnownPart::FileData { mime_type: image_type(url), file_uri: url }))
        }
        _ => None,
    }
}

/// Raw parts from an earlier reply carry thought signatures, which the API
/// needs back, so they win over the provider-neutral blocks.
fn model_parts<'a>(reply: &'a AiMessage, provider: &str) -> Vec<Part<'a>> {
    let replay: Vec<_> = reply
        .content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Provider { provider: p, data } if p == provider => {
                data.get("parts")?.as_array()
            }
            _ => None,
        })
        .flatten()
        .map(Part::Raw)
        .collect();
    if !replay.is_empty() {
        return replay;
    }
    reply
        .content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text: t } => (!t.is_empty()).then(|| text(t)),
            ContentBlock::ToolCall(call) => Some(Part::Known(KnownPart::FunctionCall {
                name: &call.name,
                args: Cow::Borrowed(&call.args),
                id: wire_id(&call.id),
            })),
            // The arguments must be an object, so the broken text is wrapped in one.
            ContentBlock::InvalidToolCall { id, name, args, .. } => {
                Some(Part::Known(KnownPart::FunctionCall {
                    name,
                    args: Cow::Owned(json!({"INVALID_JSON": args})),
                    id: wire_id(id),
                }))
            }
            _ => None,
        })
        .collect()
}

fn function_response(result: &ToolMessage) -> Part<'_> {
    let response = if result.is_error {
        Outcome::Error(&result.content)
    } else {
        Outcome::Result(&result.content)
    };
    Part::Known(KnownPart::FunctionResponse {
        name: &result.name,
        id: wire_id(&result.tool_call_id),
        response,
    })
}

fn wire_id(id: &str) -> Option<&str> {
    (!id.is_empty() && !id.starts_with(GENERATED_ID_PREFIX)).then_some(id)
}

/// The API wants a MIME type for remote files; guess it from the extension.
fn image_type(url: &str) -> Option<&'static str> {
    let path = url.split(['?', '#']).next()?;
    let (_, extension) = path.rsplit_once('.')?;
    Some(match extension.to_ascii_lowercase().as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "heic" => "image/heic",
        "heif" => "image/heif",
        _ => return None,
    })
}

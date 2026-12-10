//! Request format. Text is borrowed, so building a request copies no prompt.

use std::borrow::Cow;

use langchain_core::language_models::{ChatRequest, ToolChoice};
use langchain_core::messages::DataContent;
use langchain_core::{AiMessage, ContentBlock, Error, Message, Result, ToolMessage};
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

#[derive(Serialize, Default)]
#[serde(rename_all = "camelCase")]
struct GenerationConfig<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_config: Option<Value>,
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
        #[serde(skip_serializing_if = "Option::is_none")]
        mime_type: Option<&'a str>,
        data: &'a str,
    },
    FileData {
        #[serde(skip_serializing_if = "Option::is_none")]
        mime_type: Option<&'a str>,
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
    /// The blocks of a multimodal result other than media, as LangChain sends them.
    Output(Vec<&'a ContentBlock>),
}

impl<'a> WireRequest<'a> {
    /// Builds the body. Raw reply parts are sent back only from provider
    /// blocks named `provider`, the name the replies were read with.
    ///
    /// Data blocks are sent as LangChain's `ChatGoogleGenerativeAI` sends
    /// them, or, when `provider` is not `google_genai`, as `ChatVertexAI`
    /// does (see the crate documentation).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] for a data block LangChain rejects too, such as
    /// one with no source.
    pub fn new(request: &'a ChatRequest, provider: &str) -> Result<Self> {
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
            thinking_config: None,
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
        Ok(Self {
            contents: contents(&request.messages, provider)?,
            system_instruction: (!system.is_empty()).then_some(SystemInstruction { parts: system }),
            tools: if declarations.is_empty() {
                Vec::new()
            } else {
                vec![WireTools { function_declarations: declarations }]
            },
            tool_config: request.tool_choice.as_ref().and_then(tool_config),
            generation_config: has_config.then_some(config),
        })
    }
}

impl WireRequest<'_> {
    /// Adds a `thinkingConfig` to the generation config, such as
    /// `{"thinkingLevel": "HIGH", "includeThoughts": true}`.
    #[must_use]
    pub fn with_thinking_config(mut self, thinking_config: Value) -> Self {
        self.generation_config.get_or_insert_with(GenerationConfig::default).thinking_config =
            Some(thinking_config);
        self
    }

    /// Leaves out the sampling settings (`temperature`), for models that use
    /// fixed sampling defaults.
    #[must_use]
    pub fn without_sampling(mut self) -> Self {
        if let Some(config) = &mut self.generation_config {
            config.temperature = None;
            if config.thinking_config.is_none()
                && config.max_output_tokens.is_none()
                && config.stop_sequences.is_empty()
                && config.response_json_schema.is_none()
            {
                self.generation_config = None;
            }
        }
        self
    }

    /// Whether the last turn of the conversation is the model's, a prefill.
    pub fn ends_with_model_turn(&self) -> bool {
        self.contents.last().is_some_and(|content| content.role == "model")
    }
}

fn tool_config(choice: &ToolChoice) -> Option<Value> {
    let config = match choice {
        ToolChoice::Auto => json!({"mode": "AUTO"}),
        ToolChoice::None => json!({"mode": "NONE"}),
        ToolChoice::Required | ToolChoice::Any => json!({"mode": "ANY"}),
        ToolChoice::Tool(name) => json!({"mode": "ANY", "allowedFunctionNames": [name]}),
        _ => return None,
    };
    Some(json!({"functionCallingConfig": config}))
}

/// System messages are left out; they go into `systemInstruction`.
fn contents<'a>(messages: &'a [Message], provider: &str) -> Result<Vec<WireContent<'a>>> {
    let mut out: Vec<WireContent<'_>> = Vec::with_capacity(messages.len());
    for message in messages {
        let (role, parts) = match message {
            Message::System { .. } => continue,
            Message::Human { content, .. } => {
                let mut parts = Vec::with_capacity(content.len());
                for block in content {
                    if let Some(part) = human_part(block, provider)? {
                        parts.push(part);
                    }
                }
                ("user", parts)
            }
            Message::Ai(reply) => ("model", model_parts(reply, provider)),
            Message::Tool(result) => ("user", tool_parts(result, provider)?),
            Message::Remove(_) => {
                return Err(Error::InvalidInput(
                    "a RemoveMessage cannot be sent to a chat model".into(),
                ));
            }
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
    Ok(out)
}

fn text(text: &str) -> Part<'_> {
    Part::Known(KnownPart::Text(text))
}

fn human_part<'a>(block: &'a ContentBlock, provider: &str) -> Result<Option<Part<'a>>> {
    Ok(match block {
        // The API rejects empty text.
        ContentBlock::Text { text: t, .. } => (!t.is_empty()).then(|| text(t)),
        _ => match block.data() {
            Some(data) => Some(data_part(block.type_name(), data, provider)?),
            None => None,
        },
    })
}

/// Hosts whose URLs Gemini fetches itself, LangChain's
/// `_PROVIDER_RESOLVED_HOSTS`.
const PROVIDER_RESOLVED_HOSTS: [&str; 3] =
    ["youtube.com", "youtu.be", "generativelanguage.googleapis.com"];

fn host(url: &str) -> Option<&str> {
    let rest = url.split_once("://")?.1;
    let authority = rest.split(['/', '?', '#']).next()?;
    let host = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    Some(host.split(':').next().unwrap_or(host))
}

/// A URL Gemini fetches itself, LangChain's `_provider_resolved_uri`.
fn provider_resolved(url: &str) -> bool {
    url.starts_with("gs://")
        || host(url).is_some_and(|host| {
            let host = host.to_ascii_lowercase();
            PROVIDER_RESOLVED_HOSTS
                .iter()
                .any(|h| host == *h || host.strip_suffix(h).is_some_and(|p| p.ends_with('.')))
        })
}

/// The MIME type and data of a `data:…;base64,…` URL.
fn parse_data_url(url: &str) -> Option<(&str, &str)> {
    let (mime, data) = url.strip_prefix("data:")?.split_once(";base64,")?;
    (!mime.is_empty() && !data.is_empty()).then_some((mime, data))
}

fn invalid<T>(provider: &str, message: &str) -> Result<T> {
    Err(Error::InvalidInput(format!("{provider}: {message}")))
}

/// An image, audio, video, file or plain-text block as a part.
///
/// For `google_genai`, as `ChatGoogleGenerativeAI` sends it: a file id, or a
/// URL Gemini fetches itself (`gs://`, YouTube, the Files API), goes as
/// `fileData`; base64 data as `inlineData`, its MIME type guessed from the
/// data when missing. LangChain downloads other URLs and sends their bytes;
/// this library never fetches anything, so they go as `fileData` with the
/// MIME type guessed from the extension when missing, and `data:` URLs as
/// `inlineData`.
///
/// For Vertex AI, as `ChatVertexAI` sends it: URLs as `fileData` (an image
/// `data:` URL as `inlineData`), base64 data as `inlineData`; a file id is an
/// error.
fn data_part<'a>(kind: &str, data: &'a DataContent, provider: &str) -> Result<Part<'a>> {
    let mime = data.mime_type.as_deref();
    let file = |file_uri: &'a str, mime_type: Option<&'a str>| {
        Ok(Part::Known(KnownPart::FileData { mime_type, file_uri }))
    };
    let inline = |data: &'a str, mime_type: Option<&'a str>| {
        Ok(Part::Known(KnownPart::InlineData { mime_type, data }))
    };
    if provider != crate::PROVIDER {
        // Vertex AI.
        if let Some(url) = &data.url {
            if let Some((mime, base64)) = parse_data_url(url).filter(|_| kind == "image") {
                return inline(base64, Some(mime));
            }
            return file(url, mime.or_else(|| guess_type(url)));
        }
        if let Some(base64) = &data.base64 {
            return inline(base64, mime);
        }
        return invalid(provider, "source_type must be url or base64.");
    }
    if let Some(file_id) = &data.file_id {
        let mime =
            if kind == "file" { Some(mime.unwrap_or("application/octet-stream")) } else { mime };
        return file(file_id, mime);
    }
    if let Some(url) = &data.url {
        if provider_resolved(url) {
            return file(url, mime);
        }
        if let Some((data_mime, base64)) = parse_data_url(url) {
            return inline(base64, Some(mime.unwrap_or(data_mime)));
        }
        return file(url, mime.or_else(|| guess_type(url)));
    }
    if let Some(base64) = &data.base64 {
        return inline(base64, mime.or_else(|| sniff_type(base64)));
    }
    invalid(provider, "Data content block must contain 'url', 'base64', or 'data' field.")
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
            ContentBlock::Text { text: t, .. } => (!t.is_empty()).then(|| text(t)),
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
            // Gemini has no refusal input part, so LangChain drops it.
            ContentBlock::Refusal(_) => None,
            _ => None,
        })
        .collect()
}

/// The parts of a tool result. As in LangChain's `ChatGoogleGenerativeAI`,
/// the media of a multimodal result go into parts of their own before the
/// function response, which holds the other blocks under `output`. Vertex AI's
/// LangChain integration sends the text only.
fn tool_parts<'a>(result: &'a ToolMessage, provider: &str) -> Result<Vec<Part<'a>>> {
    if !result.is_multimodal() || provider != crate::PROVIDER {
        return Ok(vec![function_response(result, None)]);
    }
    let mut parts = Vec::new();
    let mut other = Vec::new();
    for block in &result.content_blocks {
        match block.data() {
            Some(data) => parts.push(data_part(block.type_name(), data, provider)?),
            None => other.push(block),
        }
    }
    parts.push(function_response(result, Some(Outcome::Output(other))));
    Ok(parts)
}

fn function_response<'a>(result: &'a ToolMessage, output: Option<Outcome<'a>>) -> Part<'a> {
    let response = match output {
        Some(output) => output,
        None if result.is_error => Outcome::Error(&result.content),
        None => Outcome::Result(&result.content),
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

/// The MIME type of a file from its extension, as Python's
/// `mimetypes.guess_type` gives it for common media (and HEIC/HEIF images).
fn guess_type(url: &str) -> Option<&'static str> {
    let path = url.split(['?', '#']).next()?;
    let (_, extension) = path.rsplit_once('.')?;
    Some(match extension.to_ascii_lowercase().as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "heic" => "image/heic",
        "heif" => "image/heif",
        "pdf" => "application/pdf",
        "txt" => "text/plain",
        "html" | "htm" => "text/html",
        "csv" => "text/csv",
        "json" => "application/json",
        "mp3" => "audio/mpeg",
        "wav" => "audio/x-wav",
        "aac" => "audio/aac",
        "ogg" => "audio/ogg",
        "flac" => "audio/flac",
        "mp4" => "video/mp4",
        "mpeg" | "mpg" => "video/mpeg",
        "mov" => "video/quicktime",
        "webm" => "video/webm",
        "avi" => "video/x-msvideo",
        _ => return None,
    })
}

/// The MIME type of base64 data from its first bytes, as the `filetype`
/// package LangChain uses guesses it for common media.
fn sniff_type(base64: &str) -> Option<&'static str> {
    let head = decode_prefix(base64);
    let at = |offset: usize, magic: &[u8]| head.get(offset..offset + magic.len()) == Some(magic);
    Some(if at(0, b"\x89PNG") {
        "image/png"
    } else if at(0, b"\xff\xd8\xff") {
        "image/jpeg"
    } else if at(0, b"GIF8") {
        "image/gif"
    } else if at(0, b"RIFF") && at(8, b"WEBP") {
        "image/webp"
    } else if at(0, b"RIFF") && at(8, b"WAVE") {
        "audio/x-wav"
    } else if at(0, b"%PDF") {
        "application/pdf"
    } else if at(0, b"ID3") {
        "audio/mpeg"
    } else if at(0, b"OggS") {
        "audio/ogg"
    } else if at(0, b"fLaC") {
        "audio/x-flac"
    } else if at(4, b"ftyp") {
        "video/mp4"
    } else if at(0, b"\x1a\x45\xdf\xa3") {
        "video/webm"
    } else {
        return None;
    })
}

/// The first 12 bytes of base64 data (fewer if it is shorter or invalid).
fn decode_prefix(base64: &str) -> Vec<u8> {
    let value = |c: u8| match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'a'..=b'z' => Some(c - b'a' + 26),
        b'0'..=b'9' => Some(c - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    };
    let mut out = Vec::with_capacity(12);
    let mut bits: u32 = 0;
    let mut count = 0;
    for c in base64.bytes().take(16) {
        let Some(v) = value(c) else { break };
        bits = (bits << 6) | u32::from(v);
        count += 6;
        if count >= 8 {
            count -= 8;
            out.push(((bits >> count) & 0xff) as u8);
        }
    }
    out
}

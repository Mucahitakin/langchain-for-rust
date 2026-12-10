//! Request format. Text is borrowed, so building a request copies no prompt.

use std::borrow::Cow;

use langchain_core::language_models::{ChatRequest, ToolChoice, set_additional_properties_false};
use langchain_core::messages::DataContent;
use langchain_core::tools::ToolDefinition;
use langchain_core::{ContentBlock, Error, Message, Result};
use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::compat::reasoning_text;
use crate::{Compatibility, DEFER_LOADING, MediaFormat, SERVER_TOOLS};

/// Fields the request sets itself, which extra body fields may not replace.
pub(crate) const RESERVED_FIELDS: &[&str] = &[
    "model",
    "messages",
    "tools",
    "tool_choice",
    "tool_choice_option",
    "response_format",
    "max_completion_tokens",
    "max_tokens",
    "temperature",
    "stop",
    "stream",
    "stream_options",
];

#[derive(Serialize)]
pub(super) struct WireRequest<'a> {
    model: &'a str,
    messages: Vec<WireMessage<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<AnyTool<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice_option: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_completion_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    stop: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parallel_tool_calls: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_logprobs: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<&'a str>,
    /// Model-level fields for this server, none of them [`RESERVED_FIELDS`]
    /// nor a field the request sets itself.
    #[serde(flatten)]
    extra: Cow<'a, Map<String, Value>>,
}

/// Body fields a request may set, which then replace the model-level ones.
const REQUEST_FIELDS: &[&str] =
    &["parallel_tool_calls", "logprobs", "top_logprobs", "reasoning_effort"];

#[derive(Serialize)]
#[serde(untagged)]
enum AnyTool<'a> {
    Function(WireTool<'a>),
    /// A hosted tool from the provider options, sent as given.
    Server(&'a Value),
}

#[derive(Serialize)]
struct WireTool<'a> {
    r#type: &'static str,
    function: WireFunction<'a>,
    /// Leaves the tool out of the prompt until the model finds it with tool search.
    #[serde(skip_serializing_if = "Option::is_none")]
    defer_loading: Option<bool>,
    /// Tool extras the server takes, at the top level of the tool object.
    #[serde(flatten)]
    extras: Map<String, Value>,
}

/// A function as `convert_to_openai_tool(tool, strict=strict)` writes it.
#[derive(Serialize)]
struct WireFunction<'a> {
    name: &'a str,
    description: &'a str,
    parameters: Cow<'a, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    strict: Option<bool>,
}

impl<'a> WireFunction<'a> {
    /// With `strict: true`, every object of the parameters is closed, as
    /// LangChain's `_recursive_set_additional_properties_false` does.
    fn new(tool: &'a ToolDefinition, strict: Option<bool>) -> Self {
        let parameters = if strict == Some(true) {
            let mut parameters = tool.parameters.clone();
            set_additional_properties_false(&mut parameters);
            Cow::Owned(parameters)
        } else {
            Cow::Borrowed(&tool.parameters)
        };
        Self { name: &tool.name, description: &tool.description, parameters, strict }
    }
}

/// Provider options this crate understands; see the crate documentation.
struct ProviderOptions<'a> {
    deferred: Vec<&'a str>,
    server_tools: &'a [Value],
}

impl<'a> ProviderOptions<'a> {
    fn of(request: &'a ChatRequest, provider: &str) -> Result<Self> {
        let options = request.provider_options.get(provider);
        let field = |name: &str| options.and_then(|o| o.get(name));
        let invalid = |name: &str| {
            Error::InvalidInput(format!("provider option `{name}` has the wrong type"))
        };
        let deferred = match field(DEFER_LOADING) {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(names)) => names
                .iter()
                .map(|name| name.as_str().ok_or_else(|| invalid(DEFER_LOADING)))
                .collect::<Result<_>>()?,
            Some(_) => return Err(invalid(DEFER_LOADING)),
        };
        let server_tools = match field(SERVER_TOOLS) {
            None | Some(Value::Null) => &[][..],
            Some(Value::Array(tools)) if tools.iter().all(Value::is_object) => tools.as_slice(),
            Some(_) => return Err(invalid(SERVER_TOOLS)),
        };
        if let Some(unknown) =
            deferred.iter().find(|n| !request.tools.iter().any(|t| t.name == **n))
        {
            return Err(Error::InvalidInput(format!(
                "`{DEFER_LOADING}` names a tool that is not in the request: {unknown}"
            )));
        }
        Ok(Self { deferred, server_tools })
    }
}

#[derive(Serialize)]
struct WireMessage<'a> {
    role: &'static str,
    content: Option<Content<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<WireToolCall<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<Cow<'a, str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<&'a str>,
    /// Reasoning sent back, under the server's field name.
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    reasoning: Option<Map<String, Value>>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Content<'a> {
    Text(Cow<'a, str>),
    Parts(Vec<WirePart<'a>>),
}

/// A content part, with the prompt cache breakpoint LangChain's `ChatOpenAI`
/// copies from a data block's extras.
#[derive(Serialize)]
struct WirePart<'a> {
    #[serde(flatten)]
    part: Part<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_cache_breakpoint: Option<&'a Value>,
}

impl<'a> From<Part<'a>> for WirePart<'a> {
    fn from(part: Part<'a>) -> Self {
        Self { part, prompt_cache_breakpoint: None }
    }
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Part<'a> {
    Text { text: &'a str },
    Refusal { refusal: &'a str },
    ImageUrl { image_url: ImageUrl<'a> },
    InputAudio { input_audio: InputAudio<'a> },
    File { file: WireFile<'a> },
    VideoUrl { video_url: ImageUrl<'a> },
}

#[derive(Serialize)]
struct ImageUrl<'a> {
    url: Cow<'a, str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<&'a Value>,
}

#[derive(Serialize)]
struct InputAudio<'a> {
    data: &'a str,
    format: &'a str,
}

#[derive(Serialize)]
struct WireFile<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    file_data: Option<Cow<'a, str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    file_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    filename: Option<&'a str>,
}

#[derive(Serialize)]
struct WireToolCall<'a> {
    id: Cow<'a, str>,
    r#type: &'static str,
    function: WireCall<'a>,
}

#[derive(Serialize)]
struct WireCall<'a> {
    name: &'a str,
    arguments: Cow<'a, str>,
}

impl<'a> WireRequest<'a> {
    pub fn new(
        model: &'a str,
        request: &'a ChatRequest,
        stream: bool,
        compat: &Compatibility,
        body_fields: &'a Map<String, Value>,
    ) -> Result<Self> {
        let extra = ProviderOptions::of(request, compat.provider)?;
        let mut tools: Vec<AnyTool<'a>> = request
            .tools
            .iter()
            .map(|function| {
                let extras: Map<String, Value> = request
                    .extras_of(&function.name)
                    .into_iter()
                    .flatten()
                    .filter(|(key, _)| compat.tool_extras.contains(&key.as_str()))
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect();
                let deferred = extra.deferred.contains(&function.name.as_str());
                AnyTool::Function(WireTool {
                    r#type: "function",
                    function: WireFunction::new(function, request.strict),
                    defer_loading: (deferred && !extras.contains_key("defer_loading"))
                        .then_some(true),
                    extras,
                })
            })
            .collect();
        tools.extend(extra.server_tools.iter().map(AnyTool::Server));
        let (max_tokens, max_completion_tokens) = if compat.legacy_max_tokens {
            (request.max_tokens, None)
        } else {
            (None, request.max_tokens)
        };
        let mut messages = Vec::with_capacity(request.messages.len() + 1);
        let response_format = match &request.output_schema {
            None if request.json_mode => Some(json!({"type": "json_object"})),
            None => None,
            Some(s) if compat.json_object_schema => {
                Some(json!({"type": "json_object", "schema": s.schema.clone()}))
            }
            Some(s) if compat.json_schema => {
                let mut json_schema = Map::new();
                if !request.output_schema_unnamed {
                    json_schema.insert("name".into(), Value::String(s.name.clone()));
                }
                if let Some(description) = &request.output_schema_description {
                    json_schema.insert("description".into(), Value::String(description.clone()));
                } else if compat.null_schema_description && request.output_schema_strict.is_none() {
                    json_schema.insert("description".into(), Value::Null);
                }
                if let Some(strict) = request.output_schema_strict.or(compat.schema_strict) {
                    json_schema.insert("strict".into(), Value::Bool(strict));
                }
                json_schema.insert("schema".into(), s.schema.clone());
                Some(json!({"type": "json_schema", "json_schema": json_schema}))
            }
            Some(s) => {
                // JSON mode only: the schema goes into the prompt instead.
                let text = format!(
                    "Reply with one JSON object, and nothing else, that matches this JSON \
                     schema:\n{}",
                    s.schema
                );
                messages.push(plain("system", text.into()));
                Some(json!({"type": "json_object"}))
            }
        };
        for message in &request.messages {
            messages.push(wire_message(message, compat)?);
        }
        let mut tool_choice = request.tool_choice.as_ref().and_then(|c| tool_choice(c, compat));
        let tool_choice_option = if compat.tool_choice_option {
            tool_choice.take_if(|choice| choice.is_string())
        } else {
            None
        };
        Ok(Self {
            model,
            messages,
            tools,
            tool_choice,
            tool_choice_option,
            response_format,
            max_completion_tokens,
            max_tokens,
            temperature: request.temperature,
            stop: &request.stop,
            stream: stream.then_some(true),
            stream_options: (stream && compat.stream_usage_option)
                .then(|| json!({"include_usage": true})),
            parallel_tool_calls: request.parallel_tool_calls,
            logprobs: request.logprobs,
            top_logprobs: request.top_logprobs,
            reasoning_effort: request.reasoning_effort.as_deref(),
            extra: body_fields_for(request, body_fields),
        })
    }
}

/// The model-level body fields, without those the request sets itself.
fn body_fields_for<'a>(
    request: &ChatRequest,
    body_fields: &'a Map<String, Value>,
) -> Cow<'a, Map<String, Value>> {
    let set = [
        request.parallel_tool_calls.is_some(),
        request.logprobs.is_some(),
        request.top_logprobs.is_some(),
        request.reasoning_effort.is_some(),
    ];
    let overridden: Vec<&str> = REQUEST_FIELDS
        .iter()
        .zip(set)
        .filter(|&(field, set)| set && body_fields.contains_key(*field))
        .map(|(field, _)| *field)
        .collect();
    if overridden.is_empty() {
        return Cow::Borrowed(body_fields);
    }
    let mut fields = body_fields.clone();
    for field in overridden {
        fields.remove(field);
    }
    Cow::Owned(fields)
}

fn tool_choice(choice: &ToolChoice, compat: &Compatibility) -> Option<Value> {
    match choice {
        ToolChoice::Auto => Some("auto".into()),
        ToolChoice::None => Some("none".into()),
        ToolChoice::Required => Some(compat.required_choice.into()),
        ToolChoice::Any => Some(compat.any_choice.into()),
        ToolChoice::Tool(name) => Some(json!({"type": "function", "function": {"name": name}})),
        _ => None,
    }
}

fn plain<'a>(role: &'static str, text: Cow<'a, str>) -> WireMessage<'a> {
    WireMessage {
        role,
        content: Some(Content::Text(text)),
        tool_calls: Vec::new(),
        tool_call_id: None,
        name: None,
        reasoning: None,
    }
}

fn wire_message<'a>(message: &'a Message, compat: &Compatibility) -> Result<WireMessage<'a>> {
    let mut wire = wire_message_body(message, compat)?;
    if compat.message_names && !matches!(message, Message::Tool(_)) {
        wire.name = message.name();
    }
    Ok(wire)
}

fn wire_message_body<'a>(message: &'a Message, compat: &Compatibility) -> Result<WireMessage<'a>> {
    Ok(match message {
        Message::System { content, .. } => plain("system", content.into()),
        Message::Human { content, .. } => match content.as_slice() {
            [ContentBlock::Text { text, .. }] => plain("user", text.into()),
            blocks => WireMessage {
                content: Some(Content::Parts(parts(blocks, compat)?)),
                ..plain("user", "".into())
            },
        },
        Message::Ai(reply) => {
            let tool_calls: Vec<_> =
                reply.content.iter().filter_map(|b| tool_call(b, compat)).collect();
            let text = reply.text();
            let has_content = !text.is_empty() || tool_calls.is_empty();
            let refused = compat.refusal_parts
                && reply
                    .content
                    .iter()
                    .any(|b| matches!(b, ContentBlock::Refusal(r) if !r.refusal.is_empty()));
            let content = if refused {
                // `_convert_from_v1_to_chat_completions`: text and refusals as
                // parts, in order.
                let parts = reply
                    .content
                    .iter()
                    .filter_map(|block| match block {
                        ContentBlock::Text { text, .. } => Some(Part::Text { text }.into()),
                        ContentBlock::Refusal(r) if !r.refusal.is_empty() => {
                            Some(Part::Refusal { refusal: &r.refusal }.into())
                        }
                        _ => None,
                    })
                    .collect();
                Some(Content::Parts(parts))
            } else {
                has_content.then(|| Content::Text(text.into()))
            };
            WireMessage {
                content,
                tool_calls,
                reasoning: echoed_reasoning(reply, compat),
                ..plain("assistant", "".into())
            }
        }
        Message::Tool(result) => {
            // This API has no error flag, so the failure goes into the text.
            let content = if result.is_multimodal() {
                // List content goes as content parts, as in LangChain.
                let mut parts = Vec::with_capacity(result.content_blocks.len() + 1);
                if result.is_error {
                    parts.push(Part::Text { text: "Error: " }.into());
                }
                parts.extend(self::parts(&result.content_blocks, compat)?);
                if compat.tool_content_as_json {
                    Content::Text(python_json(&parts)?.into())
                } else {
                    Content::Parts(parts)
                }
            } else if result.is_error {
                Content::Text(format!("Error: {}", result.content).into())
            } else {
                Content::Text(Cow::from(&result.content))
            };
            WireMessage {
                content: Some(content),
                tool_call_id: Some(compat.tool_call_id(&result.tool_call_id)),
                name: compat.tool_message_names.then_some(result.name.as_str()),
                ..plain("tool", "".into())
            }
        }
        Message::Remove(_) => {
            return Err(Error::InvalidInput(
                "a RemoveMessage cannot be sent to a chat model".into(),
            ));
        }
    })
}

/// `value` as Python's `json.dumps` writes it: `", "` and `": "` between
/// items, and non-ASCII characters escaped.
fn python_json(value: &impl Serialize) -> Result<String> {
    let mut out = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut out, PythonFormatter);
    value.serialize(&mut serializer).map_err(|e| Error::InvalidInput(e.to_string()))?;
    String::from_utf8(out).map_err(|e| Error::InvalidInput(e.to_string()))
}

struct PythonFormatter;

impl serde_json::ser::Formatter for PythonFormatter {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first { Ok(()) } else { writer.write_all(b", ") }
    }

    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first { Ok(()) } else { writer.write_all(b", ") }
    }

    fn begin_object_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
    ) -> std::io::Result<()> {
        writer.write_all(b": ")
    }

    fn write_string_fragment<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        fragment: &str,
    ) -> std::io::Result<()> {
        for c in fragment.chars() {
            if c.is_ascii() {
                writer.write_all(&[c as u8])?;
            } else {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    write!(writer, "\\u{unit:04x}")?;
                }
            }
        }
        Ok(())
    }
}

/// The reasoning of an earlier reply, if this server wants it back.
/// The reasoning of a reply from this provider (by its
/// `response_metadata["model_provider"]`, when set) to send back.
fn echoed_reasoning(
    reply: &langchain_core::AiMessage,
    compat: &Compatibility,
) -> Option<Map<String, Value>> {
    let field = compat.reasoning_field.filter(|_| compat.echo_reasoning)?;
    let provider = reply.response_metadata.get("model_provider").and_then(Value::as_str);
    if provider.is_some_and(|p| p != compat.provider) {
        return None;
    }
    let blocks = &reply.content;
    let mut text = String::new();
    let mut found = false;
    for reasoning in blocks.iter().filter_map(|b| reasoning_text(b, compat.provider)) {
        text.push_str(reasoning);
        found = true;
    }
    found.then(|| Map::from_iter([(field.to_owned(), Value::String(text))]))
}

/// The content parts of these blocks; blocks other than text and data are
/// left out.
fn parts<'a>(blocks: &'a [ContentBlock], compat: &Compatibility) -> Result<Vec<WirePart<'a>>> {
    let mut out = Vec::with_capacity(blocks.len());
    for block in blocks {
        if let Some(part) = part(block, compat)? {
            let breakpoint = block
                .data()
                .filter(|_| compat.prompt_cache_breakpoints)
                .and_then(|data| data.extras.get("prompt_cache_breakpoint"));
            out.push(WirePart { part, prompt_cache_breakpoint: breakpoint });
        }
    }
    Ok(out)
}

/// A content block as LangChain's `convert_to_openai_data_block` (or, for
/// OpenRouter, `ChatOpenRouter`'s `_format_message_content`) sends it.
fn part<'a>(block: &'a ContentBlock, compat: &Compatibility) -> Result<Option<Part<'a>>> {
    let invalid =
        |message: &str| Err(Error::InvalidInput(format!("{}: {message}", compat.provider)));
    let openrouter = compat.media == MediaFormat::OpenRouter;
    Ok(Some(match block {
        ContentBlock::Text { text, .. } => Part::Text { text },
        ContentBlock::Image(data) => Part::ImageUrl { image_url: image_url(data, compat)? },
        ContentBlock::Video(data) if openrouter => {
            let url = if let Some(url) = &data.url {
                Cow::from(url)
            } else if let Some(base64) = &data.base64 {
                let mime = data.mime_type.as_deref().unwrap_or("video/mp4");
                format!("data:{mime};base64,{base64}").into()
            } else {
                return invalid("Video block must have either 'url' or 'base64' data.");
            };
            Part::VideoUrl { video_url: ImageUrl { url, detail: None } }
        }
        ContentBlock::File(data) if openrouter => {
            let file_data = if let Some(url) = &data.url {
                Cow::from(url)
            } else if let Some(base64) = &data.base64 {
                let mime = data.mime_type.as_deref().unwrap_or("application/octet-stream");
                format!("data:{mime};base64,{base64}").into()
            } else if data.file_id.is_some() {
                return invalid("OpenRouter does not support file IDs.");
            } else {
                return invalid("File block must have either 'url' or 'base64' data.");
            };
            Part::File {
                file: WireFile {
                    file_data: Some(file_data),
                    file_id: None,
                    filename: data.filename(),
                },
            }
        }
        ContentBlock::File(data) => {
            let file = if let Some(base64) = &data.base64 {
                let Some(mime) = &data.mime_type else {
                    return invalid("mime_type is required for base64 file data.");
                };
                WireFile {
                    file_data: Some(format!("data:{mime};base64,{base64}").into()),
                    file_id: None,
                    // OpenAI may require a filename; LangChain sets this placeholder.
                    filename: Some(data.filename().unwrap_or("LC_AUTOGENERATED")),
                }
            } else if let Some(file_id) = &data.file_id {
                WireFile { file_data: None, file_id: Some(file_id), filename: None }
            } else if data.url.is_some() {
                return invalid("OpenAI Chat Completions does not support file URLs.");
            } else {
                return invalid("Keys base64, url, or file_id required for file blocks.");
            };
            Part::File { file }
        }
        ContentBlock::Audio(data) => {
            let (Some(base64), Some(mime)) = (&data.base64, &data.mime_type) else {
                return invalid("Key base64 (with mime_type) is required for audio blocks.");
            };
            let format = mime.rsplit('/').next().unwrap_or(mime);
            Part::InputAudio { input_audio: InputAudio { data: base64, format } }
        }
        other @ (ContentBlock::Video(_) | ContentBlock::PlainText(_)) => {
            return invalid(&format!("Block of type {} is not supported.", other.type_name()));
        }
        // Refusals are model output; only assistant messages send them back.
        ContentBlock::Refusal(_) => return Ok(None),
        _ => return Ok(None),
    }))
}

/// LangChain's `convert_to_openai_image_block`.
fn image_url<'a>(data: &'a DataContent, compat: &Compatibility) -> Result<ImageUrl<'a>> {
    let url = if let Some(url) = &data.url {
        Cow::from(url)
    } else if let Some(base64) = &data.base64 {
        let Some(mime) = &data.mime_type else {
            return Err(Error::InvalidInput(format!(
                "{}: mime_type key is required for base64 data.",
                compat.provider
            )));
        };
        format!("data:{mime};base64,{base64}").into()
    } else {
        return Err(Error::InvalidInput(format!(
            "{}: Unsupported source type. Only 'url' and 'base64' are supported.",
            compat.provider
        )));
    };
    let detail = data.extras.get("detail").filter(|d| is_truthy(d));
    Ok(ImageUrl { url, detail })
}

/// Python truthiness of a JSON value.
fn is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        Value::Number(n) => n.as_f64().is_some_and(|n| n != 0.0),
    }
}

fn tool_call<'a>(block: &'a ContentBlock, compat: &Compatibility) -> Option<WireToolCall<'a>> {
    let (id, name, arguments) = match block {
        ContentBlock::ToolCall(call) => (&call.id, &call.name, call.args.to_string().into()),
        ContentBlock::InvalidToolCall { id, name, args, .. } => (id, name, Cow::from(args)),
        _ => return None,
    };
    Some(WireToolCall {
        id: compat.tool_call_id(id),
        r#type: "function",
        function: WireCall { name, arguments },
    })
}

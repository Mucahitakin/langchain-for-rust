//! Request format. Text is borrowed, so building a request copies no prompt.

use std::borrow::Cow;

use langchain_core::language_models::{ChatRequest, ToolChoice, set_additional_properties_false};
use langchain_core::messages::DataContent;
use langchain_core::tools::ToolDefinition;
use langchain_core::{ContentBlock, Error, Message, Result};
use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::compat::{ToolCallArguments, reasoning_text};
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
pub(crate) struct ProviderOptions<'a> {
    pub deferred: Vec<&'a str>,
    pub server_tools: &'a [Value],
}

impl<'a> ProviderOptions<'a> {
    pub(crate) fn of(request: &'a ChatRequest, provider: &str) -> Result<Self> {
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
    role: Cow<'a, str>,
    content: Option<Content<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<WireToolCall<'a>>,
    /// `additional_kwargs["tool_calls"]` sent as it is.
    #[serde(rename = "tool_calls", skip_serializing_if = "Option::is_none")]
    raw_tool_calls: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<Cow<'a, str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<&'a str>,
    /// Reasoning sent back, under the server's field name.
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    reasoning: Option<Map<String, Value>>,
    /// The audio of an earlier reply, by id.
    #[serde(skip_serializing_if = "Option::is_none")]
    audio: Option<Value>,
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
    Text {
        text: &'a str,
    },
    /// Reasoning sent back as a Mistral `thinking` chunk.
    Thinking {
        thinking: [ThinkingText<'a>; 1],
    },
    Refusal {
        refusal: &'a str,
    },
    ImageUrl {
        image_url: ImageUrl<'a>,
    },
    InputAudio {
        input_audio: InputAudio<'a>,
    },
    File {
        file: WireFile<'a>,
    },
    VideoUrl {
        video_url: ImageUrl<'a>,
    },
}

#[derive(Serialize)]
struct ThinkingText<'a> {
    r#type: &'static str,
    text: &'a str,
}

struct ImageUrl<'a> {
    url: Cow<'a, str>,
    detail: Option<&'a Value>,
    /// Sent as the URL string alone (`Compatibility::image_url_string`).
    flat: bool,
}

impl Serialize for ImageUrl<'_> {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        if self.flat {
            return serializer.serialize_str(&self.url);
        }
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("url", &self.url)?;
        if let Some(detail) = self.detail {
            map.serialize_entry("detail", detail)?;
        }
        map.end()
    }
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
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<Cow<'a, str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    r#type: Option<&'static str>,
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
        // `ChatOpenAI` sends system messages to o-series models as `developer`.
        let o_series = compat.provider == "openai"
            && model.starts_with('o')
            && model.as_bytes().get(1).is_some_and(u8::is_ascii_digit);
        for message in &request.messages {
            let mut wire = wire_message(message, compat)?;
            if o_series && wire.role == "system" {
                wire.role = Cow::Borrowed("developer");
            }
            messages.push(wire);
        }
        let mut tool_choice =
            request.tool_choice.as_ref().and_then(|c| tool_choice(c, compat, request));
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
            stream: if stream { Some(true) } else { compat.explicit_stream_false.then_some(false) },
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

fn tool_choice(
    choice: &ToolChoice,
    compat: &Compatibility,
    request: &ChatRequest,
) -> Option<Value> {
    match choice {
        ToolChoice::Auto => Some("auto".into()),
        ToolChoice::None => Some("none".into()),
        ToolChoice::Required => Some(compat.required_choice.into()),
        ToolChoice::Any => Some(compat.any_choice.into()),
        // `bind_tools`: a hosted tool's name, when no function has it, picks
        // the hosted tool.
        ToolChoice::Tool(name)
            if compat.provider == "openai"
                && !request.tools.iter().any(|t| &t.name == name)
                && super::responses::request::WELL_KNOWN_TOOLS.contains(&name.as_str()) =>
        {
            Some(json!({"type": name}))
        }
        ToolChoice::Tool(name) => Some(json!({"type": "function", "function": {"name": name}})),
        _ => None,
    }
}

fn plain<'a>(role: &'static str, text: Cow<'a, str>) -> WireMessage<'a> {
    WireMessage {
        role: Cow::Borrowed(role),
        content: Some(Content::Text(text)),
        tool_calls: Vec::new(),
        raw_tool_calls: None,
        tool_call_id: None,
        name: None,
        reasoning: None,
        audio: None,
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
        Message::System { content, content_blocks, additional_kwargs, .. } => {
            let mut wire = if message.is_list_content() {
                // List content (`[]` included) goes as a list, as LangChain's
                // `_format_message_content` leaves it.
                WireMessage {
                    content: Some(Content::Parts(parts(content_blocks, compat)?)),
                    ..plain("system", "".into())
                }
            } else {
                plain("system", content.into())
            };
            if let Some(role) = additional_kwargs.get("__openai_role__").and_then(Value::as_str) {
                wire.role = Cow::Borrowed(role);
            }
            wire
        }
        Message::Human { content, .. } => match content.as_slice() {
            [ContentBlock::Text { text, .. }] => plain("user", text.into()),
            blocks => WireMessage {
                content: Some(Content::Parts(parts(blocks, compat)?)),
                ..plain("user", "".into())
            },
        },
        Message::Ai(reply) => {
            let raw_tool_calls =
                compat.raw_tool_calls.then(|| reply.additional_kwargs.get("tool_calls")).flatten();
            let tool_calls: Vec<_> = if compat.raw_tool_calls {
                Vec::new()
            } else {
                reply.content.iter().filter_map(|b| tool_call(b, compat)).collect()
            };
            let text = reply.text();
            let has_content =
                !text.is_empty() || (tool_calls.is_empty() && raw_tool_calls.is_none());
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
            } else if compat.empty_content_with_tool_calls && !tool_calls.is_empty() {
                Some(Content::Text("".into()))
            } else if let Some(parts) = typed_parts(reply, compat) {
                Some(Content::Parts(parts))
            } else {
                has_content.then(|| Content::Text(text.into()))
            };
            let mut reasoning = echoed_reasoning(reply, compat);
            for key in compat.assistant_kwargs {
                if let Some(value) = reply.additional_kwargs.get(*key) {
                    reasoning.get_or_insert_with(Map::new).insert((*key).into(), value.clone());
                }
            }
            WireMessage {
                content,
                tool_calls,
                raw_tool_calls,
                reasoning,
                audio: reply_audio(reply),
                ..plain("assistant", "".into())
            }
        }
        Message::Tool(result) => {
            // LangChain sends the content as it is: `status="error"` (here
            // `is_error`) is not sent, and the tool node already wrote the
            // error into the content.
            let content = if result.is_multimodal() {
                // List content goes as content parts, as in LangChain.
                let parts = self::parts(&result.content_blocks, compat)?;
                if compat.tool_content_as_json {
                    Content::Text(crate::pyjson::dumps(&parts, crate::pyjson::DEFAULT)?.into())
                } else {
                    Content::Parts(parts)
                }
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

/// A reply read from a content list ([`Compatibility::typed_content_lists`]),
/// one with reasoning or cited text, sent back as the list
/// `_convert_message_to_mistral_chat_message` sends: text chunks (without
/// their citations, `_clean_block`) and the reasoning as `thinking` chunks.
fn typed_parts<'a>(
    reply: &'a langchain_core::AiMessage,
    compat: &Compatibility,
) -> Option<Vec<WirePart<'a>>> {
    let from_provider = reply.response_metadata.get("model_provider").and_then(Value::as_str)
        == Some(compat.provider);
    let listed = reply.content.iter().any(|block| match block {
        ContentBlock::Reasoning(_) => from_provider,
        ContentBlock::Text { annotations, .. } => !annotations.is_empty(),
        _ => false,
    });
    if !compat.typed_content_lists || !listed {
        return None;
    }
    Some(
        reply
            .content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::Text { text, .. } => Some(Part::Text { text }.into()),
                ContentBlock::Reasoning(r) if from_provider => Some(
                    Part::Thinking {
                        thinking: [ThinkingText { r#type: "text", text: &r.reasoning }],
                    }
                    .into(),
                ),
                _ => None,
            })
            .collect(),
    )
}

/// The audio of an earlier reply as `_convert_message_to_dict` sends it
/// back: `{"id": …}` of the last audio block with an id, or else of
/// `additional_kwargs["audio"]` (which is sent whole without an id).
fn reply_audio(reply: &langchain_core::AiMessage) -> Option<Value> {
    let from_blocks = reply.content.iter().rev().find_map(|block| match block {
        ContentBlock::Audio(data) => data.id.as_ref().filter(|id| !id.is_empty()),
        _ => None,
    });
    if let Some(id) = from_blocks {
        return Some(json!({"id": id}));
    }
    let raw = reply.additional_kwargs.get("audio").filter(|a| !a.is_null())?;
    Some(match raw.get("id") {
        Some(id) => json!({"id": id}),
        None => raw.clone(),
    })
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
            Part::VideoUrl { video_url: ImageUrl { url, detail: None, flat: false } }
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
    Ok(ImageUrl { url, detail, flat: compat.image_url_string })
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
        ContentBlock::ToolCall(call) => {
            let dumps = |style| {
                // A JSON value always serializes.
                crate::pyjson::dumps(&call.args, style).unwrap_or_else(|_| call.args.to_string())
            };
            let arguments = match compat.tool_call_arguments {
                ToolCallArguments::DumpsUnicode => dumps(crate::pyjson::UNICODE),
                ToolCallArguments::Dumps => dumps(crate::pyjson::DEFAULT),
                ToolCallArguments::Compact => call.args.to_string(),
                ToolCallArguments::PythonStr => {
                    langchain_core::utils::python::repr_value(&call.args)
                }
            };
            (&call.id, &call.name, arguments.into())
        }
        ContentBlock::InvalidToolCall { id, name, args, .. } => (id, name, Cow::from(args)),
        _ => return None,
    };
    Some(WireToolCall {
        id: (!(compat.omit_empty_tool_call_ids && id.is_empty())).then(|| compat.tool_call_id(id)),
        r#type: compat.assistant_tool_call_type.then_some("function"),
        function: WireCall { name, arguments },
    })
}

/// A message as `_convert_message_to_dict` gives it for Chat Completions,
/// which `get_num_tokens_from_messages` counts: the message as sent, with an
/// assistant message's `additional_kwargs["tool_calls"]` (only `id`, `type`
/// and `function`) or else `additional_kwargs["function_call"]` when it has
/// no tool calls of its own.
#[cfg(feature = "tiktoken")]
pub(super) fn message_dict(message: &Message, compat: &Compatibility) -> Result<Value> {
    let mut dict = serde_json::to_value(wire_message(message, compat)?)
        .map_err(|e| Error::InvalidInput(e.to_string()))?;
    if let (Message::Ai(reply), Value::Object(map)) = (message, &mut dict)
        && !map.contains_key("tool_calls")
    {
        if let Some(Value::Array(calls)) = reply.additional_kwargs.get("tool_calls") {
            let calls = calls
                .iter()
                .map(|call| match call {
                    Value::Object(call) => Value::Object(
                        call.iter()
                            .filter(|(k, _)| matches!(k.as_str(), "id" | "type" | "function"))
                            .map(|(k, v)| (k.clone(), v.clone()))
                            .collect(),
                    ),
                    other => other.clone(),
                })
                .collect();
            map.insert("tool_calls".into(), Value::Array(calls));
        } else if let Some(call) = reply.additional_kwargs.get("function_call") {
            map.insert("function_call".into(), call.clone());
        }
    }
    Ok(dict)
}

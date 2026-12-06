//! Request format. Text is borrowed, so building a request copies no prompt.

use std::borrow::Cow;

use langchain_core::language_models::{ChatRequest, ToolChoice};
use langchain_core::messages::ImageSource;
use langchain_core::tools::ToolDefinition;
use langchain_core::{ContentBlock, Error, Message, Result};
use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::compat::reasoning_text;
use crate::{Compatibility, DEFER_LOADING, SERVER_TOOLS};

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
    /// Model-level fields for this server, none of them [`RESERVED_FIELDS`].
    #[serde(flatten)]
    extra: &'a Map<String, Value>,
}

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
    function: &'a ToolDefinition,
    /// Leaves the tool out of the prompt until the model finds it with tool search.
    #[serde(skip_serializing_if = "Option::is_none")]
    defer_loading: Option<bool>,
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
    Parts(Vec<Part<'a>>),
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Part<'a> {
    Text { text: &'a str },
    ImageUrl { image_url: ImageUrl<'a> },
}

#[derive(Serialize)]
struct ImageUrl<'a> {
    url: Cow<'a, str>,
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
                AnyTool::Function(WireTool {
                    r#type: "function",
                    function,
                    defer_loading: extra.deferred.contains(&function.name.as_str()).then_some(true),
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
            None => None,
            Some(s) if compat.json_schema => Some(json!({
                "type": "json_schema",
                "json_schema": {"name": s.name, "strict": true, "schema": s.schema},
            })),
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
        messages.extend(request.messages.iter().map(|m| wire_message(m, compat)));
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
            extra: body_fields,
        })
    }
}

fn tool_choice(choice: &ToolChoice, compat: &Compatibility) -> Option<Value> {
    match choice {
        ToolChoice::Auto => Some("auto".into()),
        ToolChoice::None => Some("none".into()),
        ToolChoice::Required => Some(compat.required_choice.into()),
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

fn wire_message<'a>(message: &'a Message, compat: &Compatibility) -> WireMessage<'a> {
    let mut wire = wire_message_body(message, compat);
    if compat.message_names && !matches!(message, Message::Tool(_)) {
        wire.name = message.name();
    }
    wire
}

fn wire_message_body<'a>(message: &'a Message, compat: &Compatibility) -> WireMessage<'a> {
    match message {
        Message::System { content, .. } => plain("system", content.into()),
        Message::Human { content, .. } => match content.as_slice() {
            [ContentBlock::Text { text }] => plain("user", text.into()),
            blocks => WireMessage {
                content: Some(Content::Parts(blocks.iter().filter_map(part).collect())),
                ..plain("user", "".into())
            },
        },
        Message::Ai(reply) => {
            let tool_calls: Vec<_> =
                reply.content.iter().filter_map(|b| tool_call(b, compat)).collect();
            let text = reply.text();
            let has_content = !text.is_empty() || tool_calls.is_empty();
            WireMessage {
                content: has_content.then(|| Content::Text(text.into())),
                tool_calls,
                reasoning: echoed_reasoning(&reply.content, compat),
                ..plain("assistant", "".into())
            }
        }
        Message::Tool(result) => {
            // This API has no error flag, so the failure goes into the text.
            let text = if result.is_error {
                format!("Error: {}", result.content).into()
            } else {
                Cow::from(&result.content)
            };
            WireMessage {
                tool_call_id: Some(compat.tool_call_id(&result.tool_call_id)),
                name: compat.tool_message_names.then_some(result.name.as_str()),
                ..plain("tool", text)
            }
        }
    }
}

/// The reasoning of an earlier reply, if this server wants it back.
fn echoed_reasoning(blocks: &[ContentBlock], compat: &Compatibility) -> Option<Map<String, Value>> {
    let field = compat.reasoning_field.filter(|_| compat.echo_reasoning)?;
    let mut text = String::new();
    let mut found = false;
    for reasoning in blocks.iter().filter_map(|b| reasoning_text(b, compat.provider)) {
        text.push_str(reasoning);
        found = true;
    }
    found.then(|| Map::from_iter([(field.to_owned(), Value::String(text))]))
}

fn part(block: &ContentBlock) -> Option<Part<'_>> {
    match block {
        ContentBlock::Text { text } => Some(Part::Text { text }),
        ContentBlock::Image { source } => {
            let url = match source {
                ImageSource::Url { url } => Cow::from(url),
                ImageSource::Base64 { media_type, data } => {
                    format!("data:{media_type};base64,{data}").into()
                }
            };
            Some(Part::ImageUrl { image_url: ImageUrl { url } })
        }
        _ => None,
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

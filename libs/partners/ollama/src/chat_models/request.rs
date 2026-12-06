//! Request format.

use std::borrow::Cow;

use langchain_core::language_models::{ChatRequest, ToolChoice};
use langchain_core::messages::ImageSource;
use langchain_core::tools::ToolDefinition;
use langchain_core::{ContentBlock, Error, Message, Result};
use serde::Serialize;
use serde_json::{Value, json};

#[derive(Serialize)]
pub(super) struct WireRequest<'a> {
    model: &'a str,
    messages: Vec<WireMessage<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTool<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    format: Option<&'a Value>,
    options: Options<'a>,
    stream: bool,
}

#[derive(Serialize)]
struct Options<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    num_predict: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    stop: &'a [String],
}

#[derive(Serialize)]
struct WireTool<'a> {
    r#type: &'static str,
    function: &'a ToolDefinition,
}

#[derive(Serialize)]
struct WireMessage<'a> {
    role: &'static str,
    content: Cow<'a, str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    images: Vec<&'a str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<WireToolCall<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_name: Option<&'a str>,
}

#[derive(Serialize)]
struct WireToolCall<'a> {
    function: WireCall<'a>,
}

#[derive(Serialize)]
struct WireCall<'a> {
    name: &'a str,
    arguments: Cow<'a, Value>,
}

impl<'a> WireRequest<'a> {
    pub fn new(model: &'a str, request: &'a ChatRequest, stream: bool) -> Result<Self> {
        let tools: &[ToolDefinition] = match &request.tool_choice {
            None | Some(ToolChoice::Auto) => &request.tools,
            Some(ToolChoice::None) => &[],
            Some(_) => {
                return Err(Error::InvalidInput("Ollama cannot force a tool call".into()));
            }
        };
        Ok(Self {
            model,
            messages: request.messages.iter().map(wire_message).collect::<Result<_>>()?,
            tools: tools.iter().map(|function| WireTool { r#type: "function", function }).collect(),
            format: request.output_schema.as_ref().map(|s| &s.schema),
            options: Options {
                num_predict: request.max_tokens,
                temperature: request.temperature,
                stop: &request.stop,
            },
            stream,
        })
    }
}

fn wire_message(message: &Message) -> Result<WireMessage<'_>> {
    let plain = |role, content| WireMessage {
        role,
        content,
        images: Vec::new(),
        tool_calls: Vec::new(),
        tool_name: None,
    };
    Ok(match message {
        Message::System { content, .. } => plain("system", content.into()),
        Message::Human { content, .. } => WireMessage {
            images: content.iter().filter_map(image).collect::<Result<_>>()?,
            ..plain("user", message.text().into())
        },
        Message::Ai(reply) => WireMessage {
            tool_calls: reply.content.iter().filter_map(tool_call).collect(),
            ..plain("assistant", reply.text().into())
        },
        Message::Tool(result) => {
            // This API has no error flag, so the failure goes into the text.
            let text = if result.is_error {
                format!("Error: {}", result.content).into()
            } else {
                Cow::from(&result.content)
            };
            WireMessage { tool_name: Some(&result.name), ..plain("tool", text) }
        }
    })
}

fn image(block: &ContentBlock) -> Option<Result<&str>> {
    match block {
        ContentBlock::Image { source: ImageSource::Base64 { data, .. } } => Some(Ok(data)),
        ContentBlock::Image { .. } => {
            Some(Err(Error::InvalidInput("Ollama accepts only base64 images".into())))
        }
        _ => None,
    }
}

fn tool_call(block: &ContentBlock) -> Option<WireToolCall<'_>> {
    let (name, arguments) = match block {
        ContentBlock::ToolCall(call) => (&call.name, Cow::Borrowed(&call.args)),
        // Arguments must be an object, so the broken text is wrapped in one.
        ContentBlock::InvalidToolCall { name, args, .. } => {
            (name, Cow::Owned(json!({"INVALID_JSON": args})))
        }
        _ => return None,
    };
    Some(WireToolCall { function: WireCall { name, arguments } })
}

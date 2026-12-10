//! Request format.

use std::borrow::Cow;

use langchain_core::language_models::{ChatRequest, ToolChoice};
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
    format: Option<Cow<'a, Value>>,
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
        // Ollama cannot force a tool call: like `ChatOllama.bind_tools`, a
        // forced choice is ignored and the tools are sent.
        let tools: &[ToolDefinition] = match &request.tool_choice {
            Some(ToolChoice::None) => &[],
            _ => &request.tools,
        };
        Ok(Self {
            model,
            messages: request.messages.iter().map(wire_message).collect::<Result<_>>()?,
            tools: tools.iter().map(|function| WireTool { r#type: "function", function }).collect(),
            // `format="json"` for JSON mode, else the schema.
            format: match &request.output_schema {
                Some(schema) => Some(Cow::Borrowed(&schema.schema)),
                None if request.json_mode => Some(Cow::Owned(Value::String("json".into()))),
                None => None,
            },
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
        // List content: its text blocks joined by line breaks and its images
        // as images, as in LangChain's `ChatOllama`.
        Message::Human { content, .. } => WireMessage {
            images: content.iter().filter_map(image).collect::<Result<_>>()?,
            ..plain("user", joined_text(content))
        },
        Message::Ai(reply) => WireMessage {
            tool_calls: reply.content.iter().filter_map(tool_call).collect(),
            ..plain("assistant", reply.text().into())
        },
        Message::Tool(result) => {
            // List content: its text blocks joined by line breaks and its
            // images as images, as in LangChain's `ChatOllama`.
            let (text, images) = if result.is_multimodal() {
                let images = result.content_blocks.iter().filter_map(image);
                (joined_text(&result.content_blocks), images.collect::<Result<_>>()?)
            } else {
                (Cow::from(&result.content), Vec::new())
            };
            // This API has no error flag, so the failure goes into the text.
            let text = if result.is_error { format!("Error: {text}").into() } else { text };
            WireMessage { tool_name: Some(&result.name), images, ..plain("tool", text) }
        }
        Message::Remove(_) => {
            return Err(Error::InvalidInput(
                "a RemoveMessage cannot be sent to a chat model".into(),
            ));
        }
    })
}

/// The text blocks joined by line breaks.
fn joined_text(blocks: &[ContentBlock]) -> Cow<'_, str> {
    let mut texts = blocks.iter().filter_map(|block| match block {
        ContentBlock::Text { text, .. } => Some(text.as_str()),
        // A refusal is model output with no Ollama input form; it is left out
        // (LangChain v1 content keeps refusals out of `message.content`).
        ContentBlock::Refusal(_) => None,
        _ => None,
    });
    match (texts.next(), texts.next()) {
        (None, _) => Cow::Borrowed(""),
        (Some(only), None) => Cow::Borrowed(only),
        (Some(first), Some(second)) => {
            let mut out = format!("{first}\n{second}");
            for text in texts {
                out.push('\n');
                out.push_str(text);
            }
            Cow::Owned(out)
        }
    }
}

/// The base64 data of an image block, LangChain's
/// `_get_image_from_data_content_block`: other data blocks, and images that
/// are not inline base64, are an error.
fn image(block: &ContentBlock) -> Option<Result<&str>> {
    let invalid = |message: String| Some(Err(Error::InvalidInput(format!("ollama: {message}"))));
    match block {
        ContentBlock::Image(data) => match &data.base64 {
            Some(base64) if !base64.is_empty() => Some(Ok(base64)),
            _ => invalid("Image data only supported through in-line base64 format.".into()),
        },
        other if other.data().is_some() => {
            invalid(format!("Blocks of type {} not supported.", other.type_name()))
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

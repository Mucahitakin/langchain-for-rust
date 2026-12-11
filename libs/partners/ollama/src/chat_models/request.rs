//! Request format.

use std::borrow::Cow;

use langchain_core::language_models::{ChatRequest, ToolChoice};
use langchain_core::tools::ToolDefinition;
use langchain_core::{ContentBlock, Error, Message, Result};
use serde::Serialize;
use serde_json::{Map, Value, json};

use super::Settings;

#[derive(Serialize)]
pub(super) struct WireRequest<'a> {
    /// Whether the reply comes as a stream of lines.
    #[serde(skip)]
    pub streamed: bool,
    model: &'a str,
    messages: Vec<WireMessage<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTool<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    think: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    format: Option<Cow<'a, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    logprobs: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_logprobs: Option<u32>,
    options: Map<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    keep_alive: Option<Value>,
    stream: bool,
    /// Other call-time parameters, passed on as LangChain passes `**kwargs`.
    #[serde(flatten)]
    extra: Map<String, Value>,
}

/// Call-time parameters under the `"ollama"` provider options, LangChain's
/// keyword arguments of `ChatOllama._chat_params`.
const CALL_KEYS: [&str; 7] =
    ["options", "reasoning", "format", "logprobs", "top_logprobs", "keep_alive", "stream"];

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
    /// The reasoning of an earlier reply, LangChain's `reasoning_content`.
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<String>,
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
    pub fn new(model: &'a str, request: &'a ChatRequest, settings: &Settings) -> Result<Self> {
        let call = match request.provider_options.get(crate::PROVIDER) {
            None | Some(Value::Null) => Map::new(),
            Some(Value::Object(call)) => call.clone(),
            Some(_) => {
                return Err(Error::InvalidInput(
                    "the `ollama` provider options must be an object".into(),
                ));
            }
        };
        // LangChain's check in `_chat_params`.
        if settings.stop.is_some() && !request.stop.is_empty() {
            return Err(Error::InvalidInput(
                "`stop` found in both the input and default params.".into(),
            ));
        }
        let take = |key: &str| call.get(key).filter(|v| !v.is_null()).cloned();
        // `options` given at call time replace the model's; otherwise the
        // model's options, then the request's settings.
        let options = match take("options") {
            Some(Value::Object(options)) => options,
            Some(_) => {
                return Err(Error::InvalidInput("`options` must be an object".into()));
            }
            None => {
                let mut options = settings.options.clone();
                if let Some(max_tokens) = request.max_tokens {
                    options.insert("num_predict".into(), max_tokens.into());
                }
                if let Some(temperature) = request.temperature {
                    options.insert("temperature".into(), json!(temperature));
                }
                if let Some(stop) = &settings.stop {
                    options.insert("stop".into(), json!(stop));
                } else if !request.stop.is_empty() {
                    options.insert("stop".into(), json!(request.stop));
                }
                options
            }
        };
        let top_logprobs = match take("top_logprobs") {
            None => settings.top_logprobs,
            Some(value) => Some(
                value.as_u64().and_then(|n| u32::try_from(n).ok()).filter(|n| *n >= 1).ok_or_else(
                    || Error::InvalidInput("`top_logprobs` must be a positive integer.".into()),
                )?,
            ),
        };
        // `kwargs.pop("stream", True)`: `ChatOllama` streams even to
        // `invoke`, and aggregates the chunks.
        let stream = match take("stream") {
            None => true,
            Some(Value::Bool(stream)) => stream,
            Some(_) => return Err(Error::InvalidInput("`stream` must be a boolean".into())),
        };
        let logprobs = match take("logprobs") {
            None => settings.logprobs,
            Some(Value::Bool(b)) => Some(b),
            Some(_) => return Err(Error::InvalidInput("`logprobs` must be a boolean".into())),
        };
        let extra: Map<String, Value> = call
            .iter()
            .filter(|(key, _)| !CALL_KEYS.contains(&key.as_str()) && *key != "strict")
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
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
            think: take("reasoning").or_else(|| settings.reasoning.clone()),
            // `format="json"` for JSON mode, else the schema.
            format: match &request.output_schema {
                Some(schema) => Some(Cow::Borrowed(&schema.schema)),
                None if request.json_mode => Some(Cow::Owned(Value::String("json".into()))),
                None => take("format").or_else(|| settings.format.clone()).map(Cow::Owned),
            },
            logprobs,
            top_logprobs,
            options,
            keep_alive: take("keep_alive").or_else(|| settings.keep_alive.clone()),
            stream,
            streamed: stream,
            extra,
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
        thinking: None,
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
            thinking: reasoning_of(&reply.content),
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
            // LangChain sends the content as it is: `status="error"` (here
            // `is_error`) is not sent, and the tool node already wrote the
            // error into the content.
            WireMessage { tool_name: Some(&result.name), images, ..plain("tool", text) }
        }
        Message::Remove(_) => {
            return Err(Error::InvalidInput(
                "a RemoveMessage cannot be sent to a chat model".into(),
            ));
        }
    })
}

/// The reasoning blocks of a reply, joined, as LangChain's
/// `reasoning_content` holds them.
fn reasoning_of(blocks: &[ContentBlock]) -> Option<String> {
    let mut parts = blocks.iter().filter_map(|block| match block {
        ContentBlock::Reasoning(reasoning) => Some(reasoning.reasoning.as_str()),
        _ => None,
    });
    let first = parts.next()?;
    Some(parts.fold(first.to_owned(), |mut all, part| {
        all.push_str(part);
        all
    }))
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

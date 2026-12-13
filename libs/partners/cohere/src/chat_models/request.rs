//! Request format. Text is borrowed, so building a request copies no prompt.

use std::borrow::Cow;

use langchain_core::language_models::{ChatRequest, ToolChoice};
use langchain_core::tools::ToolDefinition;
use langchain_core::{ContentBlock, Error, Message, Result};
use serde::Serialize;
use serde_json::Value;

use crate::{CITATION_OPTIONS, DOCUMENTS, PROVIDER, SAFETY_MODE, THINKING};

#[derive(Debug, Clone, Default)]
pub(super) struct Options {
    pub seed: Option<u64>,
    pub p: Option<f32>,
    pub k: Option<u32>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
}

impl Options {
    pub fn is_set(&self) -> bool {
        self.seed.is_some()
            || self.p.is_some()
            || self.k.is_some()
            || self.frequency_penalty.is_some()
            || self.presence_penalty.is_some()
    }
}

#[derive(Serialize)]
pub(super) struct WireRequest<'a> {
    model: &'a str,
    messages: Vec<WireMessage<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<WireTool<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<ResponseFormat<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    stop_sequences: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    frequency_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    documents: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    citation_options: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    safety_mode: Option<&'a Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<&'a Value>,
    stream: bool,
}

#[derive(Serialize)]
struct ResponseFormat<'a> {
    r#type: &'static str,
    /// Absent in JSON mode, which only asks for some JSON object.
    #[serde(skip_serializing_if = "Option::is_none")]
    json_schema: Option<&'a Value>,
}

#[derive(Serialize)]
struct WireTool<'a> {
    r#type: &'static str,
    function: FunctionDefinition<'a>,
}

#[derive(Serialize)]
struct FunctionDefinition<'a> {
    name: &'a str,
    description: &'a str,
    parameters: &'a Value,
}

#[derive(Serialize)]
#[serde(tag = "role", rename_all = "lowercase")]
enum WireMessage<'a> {
    System {
        content: &'a str,
    },
    User {
        content: Vec<Part<'a>>,
    },
    Assistant {
        #[serde(skip_serializing_if = "Vec::is_empty")]
        content: Vec<Part<'a>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        tool_plan: Option<&'a str>,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        tool_calls: Vec<WireToolCall<'a>>,
    },
    Tool {
        tool_call_id: &'a str,
        content: &'a str,
    },
}

#[derive(Serialize)]
#[serde(untagged)]
enum Part<'a> {
    Known(KnownPart<'a>),
    /// A Cohere block, such as thinking, sent back exactly as received.
    Raw(&'a Value),
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum KnownPart<'a> {
    Text { text: &'a str },
    ImageUrl { image_url: ImageUrl<'a> },
}

#[derive(Serialize)]
struct ImageUrl<'a> {
    url: Cow<'a, str>,
}

#[derive(Serialize)]
struct WireToolCall<'a> {
    id: &'a str,
    r#type: &'static str,
    function: CalledFunction<'a>,
}

#[derive(Serialize)]
struct CalledFunction<'a> {
    name: &'a str,
    /// JSON text, as the API expects.
    arguments: Cow<'a, str>,
}

/// Provider options this crate understands; see the crate documentation.
struct ProviderOptions<'a> {
    documents: Option<&'a Value>,
    citation_options: Option<&'a Value>,
    safety_mode: Option<&'a Value>,
    thinking: Option<&'a Value>,
}

impl<'a> ProviderOptions<'a> {
    fn of(request: &'a ChatRequest) -> Result<Self> {
        let options = request.provider_options.get(PROVIDER);
        let field = |name: &str, valid: fn(&Value) -> bool| match options.and_then(|o| o.get(name))
        {
            None | Some(Value::Null) => Ok(None),
            Some(value) if valid(value) => Ok(Some(value)),
            Some(_) => {
                Err(Error::InvalidInput(format!("provider option `{name}` has the wrong type")))
            }
        };
        Ok(Self {
            documents: field(DOCUMENTS, Value::is_array)?,
            citation_options: field(CITATION_OPTIONS, Value::is_object)?,
            safety_mode: field(SAFETY_MODE, Value::is_string)?,
            thinking: field(THINKING, Value::is_object)?,
        })
    }
}

impl<'a> WireRequest<'a> {
    pub fn new(
        model: &'a str,
        request: &'a ChatRequest,
        options: &Options,
        stream: bool,
    ) -> Result<Self> {
        let extra = ProviderOptions::of(request)?;
        let (tools, tool_choice) = tools(&request.tools, request.tool_choice.as_ref())?;
        Ok(Self {
            model,
            messages: wire_messages(&request.messages),
            tools,
            tool_choice,
            response_format: match &request.output_schema {
                Some(s) => {
                    Some(ResponseFormat { r#type: "json_object", json_schema: Some(&s.schema) })
                }
                None if request.json_mode => {
                    Some(ResponseFormat { r#type: "json_object", json_schema: None })
                }
                None => None,
            },
            temperature: request.temperature,
            max_tokens: request.max_tokens,
            stop_sequences: &request.stop,
            seed: options.seed,
            p: options.p,
            k: options.k,
            frequency_penalty: options.frequency_penalty,
            presence_penalty: options.presence_penalty,
            documents: extra.documents,
            citation_options: extra.citation_options,
            safety_mode: extra.safety_mode,
            thinking: extra.thinking,
            stream,
        })
    }
}

/// The API can require some tool call but not a particular one, so a named
/// choice sends only that tool and requires a call.
fn tools<'a>(
    definitions: &'a [ToolDefinition],
    choice: Option<&ToolChoice>,
) -> Result<(Vec<WireTool<'a>>, Option<&'static str>)> {
    let wire = |tool: &'a ToolDefinition| WireTool {
        r#type: "function",
        function: FunctionDefinition {
            name: &tool.name,
            description: &tool.description,
            parameters: &tool.parameters,
        },
    };
    Ok(match choice {
        Some(ToolChoice::Tool(name)) => {
            let tool = definitions.iter().find(|t| &t.name == name).ok_or_else(|| {
                Error::InvalidInput(format!("the tool choice names an unknown tool: {name}"))
            })?;
            (vec![wire(tool)], Some("REQUIRED"))
        }
        Some(ToolChoice::Required | ToolChoice::Any) => {
            (definitions.iter().map(wire).collect(), Some("REQUIRED"))
        }
        Some(ToolChoice::None) => (definitions.iter().map(wire).collect(), Some("NONE")),
        _ => (definitions.iter().map(wire).collect(), None),
    })
}

fn wire_messages(messages: &[Message]) -> Vec<WireMessage<'_>> {
    messages
        .iter()
        .filter_map(|message| match message {
            Message::System { content, .. } => Some(WireMessage::System { content }),
            Message::Human { content, .. } => {
                let content = user_parts(content);
                (!content.is_empty()).then_some(WireMessage::User { content })
            }
            Message::Ai(reply) => assistant(&reply.content),
            Message::Tool(result) => Some(WireMessage::Tool {
                tool_call_id: &result.tool_call_id,
                content: &result.content,
            }),
            Message::Remove(_) => None,
        })
        .collect()
}

fn text_part(text: &str) -> Option<Part<'_>> {
    // The API rejects empty text.
    (!text.is_empty()).then_some(Part::Known(KnownPart::Text { text }))
}

fn cohere_block<'a>(provider: &str, data: &'a Value) -> Option<&'a str> {
    (provider == PROVIDER).then(|| data.get("type").and_then(Value::as_str)).flatten()
}

fn user_parts(content: &[ContentBlock]) -> Vec<Part<'_>> {
    content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text, .. } => text_part(text),
            // An image URL, or base64 data as a `data:` URL.
            ContentBlock::Image(image) => {
                let url = match &image.url {
                    Some(url) => Cow::Borrowed(url.as_str()),
                    None => Cow::Owned(image.data_url()?),
                };
                Some(Part::Known(KnownPart::ImageUrl { image_url: ImageUrl { url } }))
            }
            ContentBlock::Provider { provider, data } => {
                cohere_block(provider, data).map(|_| Part::Raw(data))
            }
            _ => None,
        })
        .collect()
}

fn assistant(content: &[ContentBlock]) -> Option<WireMessage<'_>> {
    let mut parts = Vec::new();
    let mut tool_plan = None;
    let mut tool_calls = Vec::new();
    for block in content {
        match block {
            ContentBlock::Text { text, .. } => parts.extend(text_part(text)),
            ContentBlock::ToolCall(call) => tool_calls.push(WireToolCall {
                id: &call.id,
                r#type: "function",
                function: CalledFunction {
                    name: &call.name,
                    arguments: Cow::Owned(call.args.to_string()),
                },
            }),
            ContentBlock::InvalidToolCall { id, name, args, .. } => tool_calls.push(WireToolCall {
                id,
                r#type: "function",
                function: CalledFunction { name, arguments: Cow::Borrowed(args) },
            }),
            ContentBlock::Provider { provider, data } => match cohere_block(provider, data) {
                Some("tool_plan") => tool_plan = data.get("tool_plan").and_then(Value::as_str),
                // Citations describe the reply; the API does not take them back.
                Some("citations") | None => {}
                Some(_) => parts.push(Part::Raw(data)),
            },
            // A refusal is model output with no Cohere input form; it is left out.
            ContentBlock::Refusal(_) => {}
            _ => {}
        }
    }
    if parts.is_empty() && tool_calls.is_empty() {
        return None;
    }
    Some(WireMessage::Assistant { content: parts, tool_plan, tool_calls })
}

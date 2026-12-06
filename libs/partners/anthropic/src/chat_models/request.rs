//! Request format. Text is borrowed, so building a request copies no prompt.

use std::borrow::Cow;

use langchain_core::language_models::{ChatRequest, ToolChoice};
use langchain_core::messages::ImageSource;
use langchain_core::{ContentBlock, Error, Message, Result};
use serde::Serialize;
use serde_json::{Value, json};

use crate::{CACHE_CONTROL, DEFER_LOADING, PROVIDER, SERVER_TOOLS};

const DEFAULT_MAX_TOKENS: u32 = 16_000;
const DEFAULT_MAX_TOKENS_STREAM: u32 = 64_000;

/// How much the model thinks and writes. Not every model has every level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum Effort {
    /// Fastest and cheapest.
    Low,
    /// Balanced.
    Medium,
    /// Thorough.
    High,
    /// For long coding and agent work.
    XHigh,
    /// No restraint on cost.
    Max,
}

#[derive(Debug, Clone, Default)]
pub(super) struct Options {
    pub effort: Option<Effort>,
    pub prompt_caching: bool,
    pub refusal_fallback: bool,
}

#[derive(Serialize)]
pub(super) struct WireRequest<'a> {
    model: &'a str,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<System<'a>>,
    messages: Vec<WireMessage<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<AnyTool<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_config: Option<OutputConfig<'a>>,
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    stop_sequences: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fallbacks: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
}

#[derive(Serialize)]
struct OutputConfig<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    effort: Option<Effort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    format: Option<Format<'a>>,
}

#[derive(Serialize)]
struct Format<'a> {
    r#type: &'static str,
    schema: &'a Value,
}

#[derive(Serialize)]
#[serde(untagged)]
enum System<'a> {
    Text(Cow<'a, str>),
    /// One text block with a cache breakpoint.
    Blocks([SystemBlock<'a>; 1]),
}

#[derive(Serialize)]
struct SystemBlock<'a> {
    r#type: &'static str,
    text: Cow<'a, str>,
    cache_control: &'a Value,
}

#[derive(Serialize)]
#[serde(untagged)]
enum AnyTool<'a> {
    Client(WireTool<'a>),
    /// A server tool from the provider options, sent as given.
    Server(&'a Value),
}

#[derive(Serialize)]
struct WireTool<'a> {
    name: &'a str,
    description: &'a str,
    input_schema: &'a Value,
    /// Streams arguments as they are written. They may then be malformed, which
    /// the accumulator turns into an invalid call instead of running it.
    #[serde(skip_serializing_if = "Option::is_none")]
    eager_input_streaming: Option<bool>,
    /// Leaves the tool out of the prompt until the model finds it with tool search.
    #[serde(skip_serializing_if = "Option::is_none")]
    defer_loading: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<&'a Value>,
}

/// Provider options this crate understands; see the crate documentation.
struct ProviderOptions<'a> {
    cache_control: Option<&'a Value>,
    deferred: Vec<&'a str>,
    server_tools: &'a [Value],
}

impl<'a> ProviderOptions<'a> {
    fn of(request: &'a ChatRequest) -> Result<Self> {
        let options = request.provider_options.get(PROVIDER);
        let field = |name: &str| options.and_then(|o| o.get(name));
        let invalid = |name: &str| {
            Error::InvalidInput(format!("provider option `{name}` has the wrong type"))
        };
        let cache_control = match field(CACHE_CONTROL) {
            None | Some(Value::Null) => None,
            Some(value @ Value::Object(_)) => Some(value),
            Some(_) => return Err(invalid(CACHE_CONTROL)),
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
        Ok(Self { cache_control, deferred, server_tools })
    }
}

#[derive(Serialize)]
struct WireMessage<'a> {
    role: &'static str,
    content: Vec<Block<'a>>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Block<'a> {
    Known(KnownBlock<'a>),
    /// Sent back exactly as received.
    Raw(&'a Value),
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum KnownBlock<'a> {
    Text { text: &'a str },
    Image { source: &'a ImageSource },
    ToolUse { id: &'a str, name: &'a str, input: Cow<'a, Value> },
    ToolResult { tool_use_id: &'a str, content: &'a str, is_error: bool },
}

impl<'a> WireRequest<'a> {
    pub fn new(
        model: &'a str,
        request: &'a ChatRequest,
        options: &Options,
        stream: bool,
    ) -> Result<Self> {
        if request.temperature.is_some() {
            return Err(Error::InvalidInput(
                "the Anthropic API does not accept temperature; use with_effort".into(),
            ));
        }
        let extra = ProviderOptions::of(request)?;
        let (system, rest) = split_system(&request.messages);
        let system = match (system, extra.cache_control) {
            (Some(text), Some(cache_control)) => {
                Some(System::Blocks([SystemBlock { r#type: "text", text, cache_control }]))
            }
            (system, _) => system.map(System::Text),
        };
        // Deferred tools are not in the prompt, so the breakpoint goes on the
        // last tool that is.
        let last_tool =
            request.tools.iter().rposition(|t| !extra.deferred.contains(&t.name.as_str()));
        let mut tools: Vec<AnyTool<'a>> = request
            .tools
            .iter()
            .enumerate()
            .map(|(i, tool)| {
                AnyTool::Client(WireTool {
                    name: &tool.name,
                    description: &tool.description,
                    input_schema: &tool.parameters,
                    eager_input_streaming: stream.then_some(true),
                    defer_loading: extra.deferred.contains(&tool.name.as_str()).then_some(true),
                    cache_control: extra.cache_control.filter(|_| Some(i) == last_tool),
                })
            })
            .collect();
        tools.extend(extra.server_tools.iter().map(AnyTool::Server));
        let cache_control = extra
            .cache_control
            .cloned()
            .or_else(|| options.prompt_caching.then(|| json!({"type": "ephemeral"})));
        let format = request
            .output_schema
            .as_ref()
            .map(|s| Format { r#type: "json_schema", schema: &s.schema });
        let has_output_config = options.effort.is_some() || format.is_some();
        let default_max = if stream { DEFAULT_MAX_TOKENS_STREAM } else { DEFAULT_MAX_TOKENS };
        Ok(Self {
            model,
            max_tokens: request.max_tokens.unwrap_or(default_max),
            system,
            messages: wire_messages(rest),
            tools,
            tool_choice: request.tool_choice.as_ref().and_then(tool_choice),
            output_config: has_output_config
                .then_some(OutputConfig { effort: options.effort, format }),
            stop_sequences: &request.stop,
            cache_control,
            fallbacks: (options.refusal_fallback && !stream).then_some("default"),
            stream: stream.then_some(true),
        })
    }
}

fn tool_choice(choice: &ToolChoice) -> Option<Value> {
    match choice {
        ToolChoice::Auto => Some(json!({"type": "auto"})),
        ToolChoice::None => Some(json!({"type": "none"})),
        ToolChoice::Required => Some(json!({"type": "any"})),
        ToolChoice::Tool(name) => Some(json!({"type": "tool", "name": name})),
        _ => None,
    }
}

/// Leading system messages go into the dedicated field; later ones stay in place.
fn split_system(messages: &[Message]) -> (Option<Cow<'_, str>>, &[Message]) {
    let mut texts = Vec::new();
    while let Some(Message::System { content, .. }) = messages.get(texts.len()) {
        texts.push(content.as_str());
    }
    let system = match texts.as_slice() {
        [] => None,
        [only] => Some(Cow::from(*only)),
        many => Some(many.join("\n\n").into()),
    };
    (system, &messages[texts.len()..])
}

fn wire_messages(messages: &[Message]) -> Vec<WireMessage<'_>> {
    let mut out: Vec<WireMessage<'_>> = Vec::with_capacity(messages.len());
    let mut previous_was_tool = false;
    for message in messages {
        let is_tool = matches!(message, Message::Tool(_));
        let (role, content) = match message {
            Message::System { content, .. } => ("system", vec![text_block(content)]),
            Message::Human { content, .. } => ("user", blocks(content)),
            Message::Ai(reply) => ("assistant", blocks(&reply.content)),
            Message::Tool(result) => (
                "user",
                vec![Block::Known(KnownBlock::ToolResult {
                    tool_use_id: &result.tool_call_id,
                    content: &result.content,
                    is_error: result.is_error,
                })],
            ),
        };
        // Results of parallel calls must share one message.
        match out.last_mut() {
            Some(last) if is_tool && previous_was_tool => last.content.extend(content),
            _ if content.is_empty() => {}
            _ => out.push(WireMessage { role, content }),
        }
        previous_was_tool = is_tool;
    }
    out
}

fn text_block(text: &str) -> Block<'_> {
    Block::Known(KnownBlock::Text { text })
}

fn blocks(content: &[ContentBlock]) -> Vec<Block<'_>> {
    content
        .iter()
        .filter_map(|block| match block {
            // The API rejects empty text.
            ContentBlock::Text { text } => (!text.is_empty()).then(|| text_block(text)),
            ContentBlock::Image { source } => Some(Block::Known(KnownBlock::Image { source })),
            ContentBlock::ToolCall(call) => Some(Block::Known(KnownBlock::ToolUse {
                id: &call.id,
                name: &call.name,
                input: Cow::Borrowed(&call.args),
            })),
            // The input must be an object, so the broken text is wrapped in one.
            ContentBlock::InvalidToolCall { id, name, args, .. } => {
                let input = Cow::Owned(json!({"INVALID_JSON": args}));
                Some(Block::Known(KnownBlock::ToolUse { id, name, input }))
            }
            ContentBlock::Provider { provider, data } => {
                (provider == PROVIDER).then_some(Block::Raw(data))
            }
            _ => None,
        })
        .collect()
}

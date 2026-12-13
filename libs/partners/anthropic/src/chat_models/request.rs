//! Request format. Text is borrowed, so building a request copies no prompt.

use std::borrow::Cow;

use langchain_core::language_models::{
    ChatRequest, ModelProfile, ToolChoice, set_additional_properties_false,
};
use langchain_core::messages::{DataContent, PlainTextContent, ServerToolCall, ServerToolStatus};
use langchain_core::tools::ToolDefinition;
use langchain_core::utils::OutputSchema;
use langchain_core::utils::python::{repr_str, repr_str_list, truthy};
use langchain_core::{ContentBlock, Error, Message, Result};
use serde::Serialize;
use serde_json::{Map, Value, json};

use super::response::citation_from_v1;
use super::transform::transform_schema;
use crate::{
    CACHE_CONTROL, CONTAINER, CONTEXT_MANAGEMENT, DEFER_LOADING, MCP_SERVERS, OUTPUT_CONFIG,
    PROVIDER, SERVER_TOOLS, USER_PROFILE_ID,
};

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

/// How the model thinks before answering, LangChain's `ChatAnthropic`
/// `thinking=` dict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Thinking {
    /// `{"type": "enabled", "budget_tokens": n}`: thinks with at most this
    /// many tokens. Not accepted by Opus 5, Fable 5, Mythos 5.2 and Sonnet 5.5
    /// models, which think adaptively.
    Enabled {
        /// Tokens the model may spend thinking.
        budget_tokens: u32,
    },
    /// `{"type": "adaptive"}`: the model decides how much to think, guided by
    /// the [effort](Effort); with a `display`, how its thinking is shown.
    Adaptive {
        /// How thinking is returned; the API's default is `omitted`.
        display: Option<ThinkingDisplay>,
    },
    /// `{"type": "disabled"}`. Not accepted by Fable 5, Mythos 5.2 and
    /// Sonnet 5.5 models, nor by Opus 5 models at `xhigh` or `max` effort.
    Disabled,
}

/// How adaptive thinking is returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ThinkingDisplay {
    /// A summary of the reasoning.
    Summarized,
    /// No reasoning text.
    Omitted,
    /// Progress updates; needs the `thinking-display-updates-2026-08-18`
    /// beta, which [`ChatAnthropic::with_thinking`](super::ChatAnthropic::with_thinking)
    /// turns on.
    Updates,
}

impl Thinking {
    /// The `thinking` request field.
    pub(super) fn to_value(self) -> Value {
        match self {
            Self::Enabled { budget_tokens } => {
                json!({"type": "enabled", "budget_tokens": budget_tokens})
            }
            Self::Adaptive { display: None } => json!({"type": "adaptive"}),
            Self::Adaptive { display: Some(display) } => {
                json!({"type": "adaptive", "display": display})
            }
            Self::Disabled => json!({"type": "disabled"}),
        }
    }
}

/// What a request needs from the model's profile.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ProfileTraits {
    /// The profile's `mid_conversation_system_messages`.
    pub mid_conversation_system_messages: bool,
    /// Whether the profile lists `xhigh` among the reasoning-effort levels,
    /// which marks the models that take adaptive, summarized thinking.
    pub adaptive_thinking: bool,
}

impl ProfileTraits {
    pub fn of(profile: Option<&ModelProfile>) -> Self {
        Self {
            mid_conversation_system_messages: profile
                .and_then(|p| p.mid_conversation_system_messages)
                .unwrap_or(false),
            adaptive_thinking: profile
                .and_then(|p| p.reasoning_effort_levels.as_ref())
                .is_some_and(|levels| levels.iter().any(|level| level == "xhigh")),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub(super) struct Options {
    pub effort: Option<Effort>,
    pub thinking: Option<Thinking>,
    pub temperature: Option<f32>,
    pub top_k: Option<u32>,
    pub top_p: Option<f32>,
    pub prompt_caching: bool,
    pub refusal_fallback: bool,
    /// LangChain's `context_management`.
    pub context_management: Option<Value>,
    /// LangChain's `mcp_servers`.
    pub mcp_servers: Option<Vec<Value>>,
    /// LangChain's `container`: an id, or an object of container settings.
    pub container: Option<Value>,
    /// LangChain's `reuse_last_container`.
    pub reuse_last_container: bool,
    /// LangChain's `inference_geo`.
    pub inference_geo: Option<String>,
    /// LangChain's `user_profile_id`.
    pub user_profile_id: Option<String>,
    /// LangChain's `output_config`, under the effort and format.
    pub output_config: Option<Map<String, Value>>,
    /// `max_tokens` when the request sets none.
    pub max_tokens: u32,
    /// Builds the request as `langchain-google-vertexai`'s
    /// `ChatAnthropicVertex._format_params`: no model checks, sampling as
    /// set, a forced tool choice kept with thinking, and `cache_control`
    /// left for the last message (see `ChatAnthropic::vertex`).
    pub vertex: bool,
}

impl Options {
    /// Whether thinking was turned on (`enabled` or `adaptive`), LangChain's
    /// `self.thinking.get("type") in ("enabled", "adaptive")`.
    pub fn thinking_on(&self) -> bool {
        matches!(self.thinking, Some(Thinking::Enabled { .. } | Thinking::Adaptive { .. }))
    }
}

#[derive(Serialize)]
pub(super) struct WireRequest<'a> {
    model: &'a str,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<System<'a>>,
    messages: Vec<WireMessage<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: Vec<AnyTool<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_config: Option<Map<String, Value>>,
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    stop_sequences: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fallbacks: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    context_management: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mcp_servers: Option<Vec<Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    container: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    user_profile_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    inference_geo: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
    /// On Vertex AI, `parallel_tool_calls` as `ChatAnthropicVertex` passes
    /// it on: a raw field of the request.
    #[serde(skip_serializing_if = "Option::is_none")]
    parallel_tool_calls: Option<bool>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum System<'a> {
    Text(Cow<'a, str>),
    /// Text blocks, for a cache breakpoint or system messages with list
    /// content.
    Blocks(Vec<Value>),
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
    input_schema: Cow<'a, Value>,
    /// `strict` of `bind_tools(strict=...)`; with `true` the schema is
    /// closed, as `convert_to_openai_tool(tool, strict=True)` closes it.
    #[serde(skip_serializing_if = "Option::is_none")]
    strict: Option<bool>,
    /// Streams arguments as they are written. They may then be malformed, which
    /// the accumulator turns into an invalid call instead of running it.
    #[serde(skip_serializing_if = "Option::is_none")]
    eager_input_streaming: Option<bool>,
    /// Leaves the tool out of the prompt until the model finds it with tool search.
    #[serde(skip_serializing_if = "Option::is_none")]
    defer_loading: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<&'a Value>,
    /// Tool extras Anthropic takes, at the top level of the tool object.
    #[serde(flatten)]
    extras: Map<String, Value>,
}

/// Keys of a tool's extras sent with its definition, as LangChain's
/// `convert_to_anthropic_tool` does.
pub(super) const TOOL_EXTRAS: &[&str] = &[
    "allowed_callers",
    "cache_control",
    "defer_loading",
    "eager_input_streaming",
    "input_examples",
];

/// Key of a tool's extras that holds a complete tool definition, sent instead
/// of the tool's own one, as in LangChain.
pub(super) const PROVIDER_TOOL_DEFINITION: &str = "provider_tool_definition";

/// Provider options this crate understands; see the crate documentation.
struct ProviderOptions<'a> {
    cache_control: Option<&'a Value>,
    deferred: Vec<&'a str>,
    server_tools: &'a [Value],
    context_management: Option<&'a Value>,
    mcp_servers: Option<&'a [Value]>,
    container: Option<&'a Value>,
    user_profile_id: Option<&'a str>,
    output_config: Option<&'a Map<String, Value>>,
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
        let context_management = match field(CONTEXT_MANAGEMENT) {
            None | Some(Value::Null) => None,
            Some(value @ Value::Object(_)) => Some(value),
            Some(_) => return Err(invalid(CONTEXT_MANAGEMENT)),
        };
        let mcp_servers = match field(MCP_SERVERS) {
            None | Some(Value::Null) => None,
            Some(Value::Array(servers)) if servers.iter().all(Value::is_object) => {
                Some(servers.as_slice())
            }
            Some(_) => return Err(invalid(MCP_SERVERS)),
        };
        let container = match field(CONTAINER) {
            None | Some(Value::Null) => None,
            Some(value @ (Value::Object(_) | Value::String(_))) => Some(value),
            Some(_) => return Err(invalid(CONTAINER)),
        };
        let user_profile_id = match field(USER_PROFILE_ID) {
            None | Some(Value::Null) => None,
            Some(Value::String(id)) => Some(id.as_str()),
            Some(_) => return Err(invalid(USER_PROFILE_ID)),
        };
        let output_config = match field(OUTPUT_CONFIG) {
            None | Some(Value::Null) => None,
            Some(Value::Object(config)) => Some(config),
            Some(_) => return Err(invalid(OUTPUT_CONFIG)),
        };
        Ok(Self {
            cache_control,
            deferred,
            server_tools,
            context_management,
            mcp_servers,
            container,
            user_profile_id,
            output_config,
        })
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
    /// Rebuilt from a standard block, such as thinking from reasoning.
    Owned(Value),
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum KnownBlock<'a> {
    Text {
        text: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        citations: Option<Vec<Value>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<&'a Value>,
    },
    Image {
        source: Source<'a>,
        #[serde(flatten)]
        extras: Map<String, Value>,
    },
    Document {
        source: Source<'a>,
        #[serde(flatten)]
        extras: Map<String, Value>,
    },
    ToolUse {
        id: &'a str,
        name: &'a str,
        input: Cow<'a, Value>,
    },
    ToolResult {
        tool_use_id: &'a str,
        content: ToolResultContent<'a>,
        is_error: bool,
    },
}

/// Where the data of an image or document comes from.
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Source<'a> {
    Base64 { media_type: &'a str, data: &'a str },
    Url { url: &'a str },
    File { file_id: &'a str },
    Text { media_type: &'a str, data: &'a str },
}

/// Text, or the content blocks of a multimodal result.
#[derive(Serialize)]
#[serde(untagged)]
enum ToolResultContent<'a> {
    Text(&'a str),
    Blocks(Vec<Block<'a>>),
}

impl<'a> WireRequest<'a> {
    pub fn new(
        model: &'a str,
        request: &'a ChatRequest,
        options: &Options,
        traits: ProfileTraits,
        stream: bool,
    ) -> Result<Self> {
        let extra = ProviderOptions::of(request)?;
        // The request's temperature wins over the model's, as call-time
        // keyword arguments do over fields in LangChain.
        let temperature = request.temperature.or(options.temperature);
        let sampling = if options.vertex {
            (temperature, options.top_k, options.top_p)
        } else {
            check_thinking(model, options, extra.output_config)?;
            sampling(model, temperature, options.top_k, options.top_p)?
        };
        // `ChatAnthropicVertex` puts `cache_control` on the last message
        // only, not on the system prompt or the tools.
        let breakpoint = extra.cache_control.filter(|_| !options.vertex);
        let (system, messages) =
            format_messages(&request.messages, traits.mid_conversation_system_messages, model)?;
        // Empty text cannot carry a breakpoint (the API rejects empty text
        // blocks), so it stays as it is.
        let system = match (system, breakpoint) {
            (Some(System::Text(text)), Some(cache_control)) if !text.is_empty() => {
                Some(System::Blocks(vec![
                    json!({"type": "text", "text": text, "cache_control": cache_control}),
                ]))
            }
            (Some(System::Blocks(mut blocks)), Some(cache_control)) => {
                let last_text = blocks.iter_mut().rev().find(|block| {
                    block.get("type").and_then(Value::as_str) == Some("text")
                        && block.get("text").and_then(Value::as_str).is_some_and(|t| !t.is_empty())
                });
                if let Some(Value::Object(last)) = last_text {
                    last.entry("cache_control").or_insert_with(|| cache_control.clone());
                }
                Some(System::Blocks(blocks))
            }
            (system, _) => system,
        };
        let (client_tools, server_tools) =
            drop_root_composition_tools(request, options, extra.server_tools)?;
        // Deferred tools are not in the prompt, so the breakpoint goes on the
        // last tool that is.
        let last_tool =
            client_tools.iter().rposition(|t| !extra.deferred.contains(&t.name.as_str()));
        let mut tools: Vec<AnyTool<'a>> = client_tools
            .into_iter()
            .enumerate()
            .map(|(i, tool)| {
                let tool_extras = request.extras_of(&tool.name);
                if let Some(definition) = tool_extras.and_then(|e| e.get(PROVIDER_TOOL_DEFINITION))
                {
                    return AnyTool::Server(definition);
                }
                let extras: Map<String, Value> = tool_extras
                    .into_iter()
                    .flatten()
                    .filter(|(key, _)| TOOL_EXTRAS.contains(&key.as_str()))
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect();
                // The tool's own settings win over the request-wide ones.
                let unset = |key: &str| !extras.contains_key(key);
                AnyTool::Client(WireTool {
                    name: &tool.name,
                    description: &tool.description,
                    input_schema: if request.strict == Some(true) {
                        let mut schema = tool.parameters.clone();
                        set_additional_properties_false(&mut schema);
                        Cow::Owned(schema)
                    } else {
                        Cow::Borrowed(&tool.parameters)
                    },
                    strict: request.strict,
                    eager_input_streaming: stream
                        .then_some(true)
                        .filter(|_| unset("eager_input_streaming")),
                    defer_loading: extra
                        .deferred
                        .contains(&tool.name.as_str())
                        .then_some(true)
                        .filter(|_| unset("defer_loading")),
                    cache_control: breakpoint
                        .filter(|_| Some(i) == last_tool && unset("cache_control")),
                    extras,
                })
            })
            .collect();
        tools.extend(server_tools.into_iter().map(AnyTool::Server));
        let cache_control = extra
            .cache_control
            .cloned()
            .or_else(|| options.prompt_caching.then(|| json!({"type": "ephemeral"})));
        let format = request.output_schema.as_ref().map(output_format).transpose()?;
        // LangChain's precedence: the call's `output_config` over the effort
        // over the model's `output_config`; the format last.
        let mut output_config = options.output_config.clone().unwrap_or_default();
        if let Some(effort) = options.effort {
            output_config.insert(
                "effort".into(),
                serde_json::to_value(effort).map_err(|e| Error::Parse(e.to_string()))?,
            );
        }
        if let Some(call) = extra.output_config {
            output_config.extend(call.clone());
        }
        if let Some(format) = format {
            output_config.insert("format".into(), format);
        }
        let container = container(request, options, &extra);
        if container.as_ref().and_then(|c| c.get("skills")).is_some_and(truthy)
            && !tools.iter().any(|tool| match tool {
                AnyTool::Server(definition) => definition
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|t| t.starts_with("code_execution")),
                AnyTool::Client(_) => false,
            })
        {
            tracing::warn!(
                "Skills require a code execution tool to be bound, e.g. \
                 `bind_tools([{{\"type\": \"code_execution_20260521\", \"name\": \"code_execution\"}}])`."
            );
        }
        Ok(Self {
            model,
            max_tokens: request.max_tokens.unwrap_or(options.max_tokens),
            system,
            messages,
            temperature: sampling.0,
            top_k: sampling.1,
            top_p: sampling.2,
            tools,
            tool_choice: wire_tool_choice(request, options),
            thinking: thinking(options, traits),
            output_config: (!output_config.is_empty()).then_some(output_config),
            stop_sequences: &request.stop,
            cache_control,
            fallbacks: (options.refusal_fallback && !stream).then_some("default"),
            context_management: extra
                .context_management
                .cloned()
                .or_else(|| options.context_management.clone()),
            mcp_servers: extra
                .mcp_servers
                .map(<[Value]>::to_vec)
                .or_else(|| options.mcp_servers.clone()),
            container,
            user_profile_id: extra
                .user_profile_id
                .map(str::to_owned)
                .or_else(|| options.user_profile_id.clone()),
            inference_geo: options.inference_geo.clone(),
            stream: stream.then_some(true),
            parallel_tool_calls: request.parallel_tool_calls.filter(|_| options.vertex),
        })
    }
}

/// LangChain's `_convert_to_anthropic_output_config_format`.
pub(super) fn output_format(schema: &OutputSchema) -> Result<Value> {
    Ok(json!({"type": "json_schema", "schema": transform_schema(&schema.schema)?}))
}

/// The server tools of a request's provider options.
pub(super) fn server_tools(request: &ChatRequest) -> Result<&[Value]> {
    Ok(ProviderOptions::of(request)?.server_tools)
}

/// Beta features tools of these types need, LangChain's `_TOOL_TYPE_TO_BETA`.
const TOOL_TYPE_TO_BETA: [(&str, &str); 9] = [
    ("web_fetch_20250910", "web-fetch-2025-09-10"),
    ("code_execution_20250522", "code-execution-2025-05-22"),
    ("mcp_toolset", "mcp-client-2025-11-20"),
    ("memory_20250818", "context-management-2025-06-27"),
    ("computer_20250124", "computer-use-2025-01-24"),
    ("computer_20251124", "computer-use-2025-11-24"),
    ("tool_search_tool_regex_20251119", "advanced-tool-use-2025-11-20"),
    ("tool_search_tool_bm25_20251119", "advanced-tool-use-2025-11-20"),
    ("advisor_20260301", "advisor-tool-2026-03-01"),
];
const ADVANCED_TOOL_USE_BETA: &str = "advanced-tool-use-2025-11-20";
const MCP_CLIENT_BETA: &str = "mcp-client-2025-11-20";
const TASK_BUDGETS_BETA: &str = "task-budgets-2026-03-13";
const USER_PROFILES_BETA: &str = "user-profiles-2026-03-24";
/// Beta to send `tool_addition` / `tool_removal` blocks.
const MID_CONVERSATION_TOOL_CHANGES_BETA: &str = "mid-conversation-tool-changes-2026-07-01";
/// Beta to define a tool in a `tool_addition` block.
const INLINE_TOOLS_BETA: &str = "inline-tools-2026-09-15";

impl WireRequest<'_> {
    /// The beta features this request needs on top of the model's, in
    /// LangChain's order: those of server tool types, `input_examples`,
    /// `mcp_servers`, `output_config.task_budget` and `user_profile_id`.
    pub fn required_betas(&self, model_betas: &[String]) -> Vec<&'static str> {
        fn push(betas: &mut Vec<&'static str>, beta: &'static str) {
            if !betas.contains(&beta) {
                betas.push(beta);
            }
        }
        let mut betas: Vec<&'static str> = Vec::new();
        let mut input_examples = false;
        for tool in &self.tools {
            let (kind, examples) = match tool {
                AnyTool::Server(definition) => (
                    definition.get("type").and_then(Value::as_str),
                    definition.get("input_examples").is_some_and(truthy),
                ),
                AnyTool::Client(tool) => {
                    (None, tool.extras.get("input_examples").is_some_and(truthy))
                }
            };
            if let Some((_, beta)) =
                kind.and_then(|k| TOOL_TYPE_TO_BETA.iter().find(|(t, _)| *t == k))
            {
                push(&mut betas, beta);
            }
            input_examples |= examples;
        }
        if input_examples {
            push(&mut betas, ADVANCED_TOOL_USE_BETA);
        }
        if self.mcp_servers.as_ref().is_some_and(|servers| !servers.is_empty()) {
            push(&mut betas, MCP_CLIENT_BETA);
        }
        if self.output_config.as_ref().and_then(|c| c.get("task_budget")).is_some_and(truthy) {
            push(&mut betas, TASK_BUDGETS_BETA);
        }
        // Tool changes in system turns sent in place, LangChain's
        // `_has_tool_change_block` / `_has_inline_tool_definition`.
        let system_blocks = self
            .messages
            .iter()
            .filter(|message| message.role == "system")
            .flat_map(|message| &message.content)
            .filter_map(|block| match block {
                Block::Owned(value) => Some(value),
                Block::Raw(value) => Some(*value),
                Block::Known(_) => None,
            });
        let (mut tool_change, mut inline) = (false, false);
        for block in system_blocks {
            let kind = block.get("type").and_then(Value::as_str);
            if kind.is_some_and(|k| TOOL_CHANGE_BLOCK_TYPES.contains(&k)) {
                tool_change = true;
            }
            if kind == Some("tool_addition")
                && block.get("tool").and_then(|t| t.get("type")).and_then(Value::as_str)
                    == Some("tool_definition")
            {
                inline = true;
            }
        }
        let explicit = |beta: &str, betas: &[&str]| {
            model_betas.iter().any(|b| b == beta) || betas.contains(&beta)
        };
        let tool_change_beta = if inline {
            Some(INLINE_TOOLS_BETA)
        } else if tool_change && !explicit(INLINE_TOOLS_BETA, &betas) {
            Some(MID_CONVERSATION_TOOL_CHANGES_BETA)
        } else {
            None
        };
        if let Some(beta) = tool_change_beta {
            push(&mut betas, beta);
        }
        if self.user_profile_id.as_ref().is_some_and(|id| !id.is_empty()) {
            push(&mut betas, USER_PROFILES_BETA);
        }
        betas
    }
}

/// The container: the call's, else the model's; with
/// `reuse_last_container` and no id, the id from the most recent reply's
/// `response_metadata["container"]`, as LangChain does.
fn container(
    request: &ChatRequest,
    options: &Options,
    extra: &ProviderOptions<'_>,
) -> Option<Value> {
    let container = extra.container.cloned().or_else(|| options.container.clone());
    let has_id = match &container {
        Some(Value::String(id)) => !id.is_empty(),
        Some(Value::Object(fields)) => fields.get("id").is_some_and(truthy),
        _ => false,
    };
    if !options.reuse_last_container || has_id {
        return container;
    }
    let last = request.messages.iter().rev().find_map(|message| match message {
        Message::Ai(reply) => reply
            .response_metadata
            .get("container")
            .filter(|c| c.is_object())
            .and_then(|c| c.get("id"))
            .filter(|id| truthy(id))
            .cloned(),
        _ => None,
    });
    match (container, last) {
        (Some(Value::Object(mut fields)), Some(id)) => {
            fields.insert("id".into(), id);
            Some(Value::Object(fields))
        }
        (_, Some(id)) => Some(id),
        (container, None) => container,
    }
}

/// LangChain's `_TOP_LEVEL_SCHEMA_COMPOSITION_KEYS`.
const ROOT_COMPOSITION_KEYS: [&str; 2] = ["oneOf", "anyOf"];

/// Whether a tool's `input_schema` has a root combinator the API rejects.
fn has_root_composition(input_schema: Option<&Value>) -> bool {
    input_schema
        .and_then(Value::as_object)
        .is_some_and(|schema| ROOT_COMPOSITION_KEYS.iter().any(|key| schema.contains_key(*key)))
}

/// The client tools and server tools of the request without those whose root
/// `input_schema` is a `oneOf`/`anyOf`, LangChain's
/// `_drop_unsupported_root_composition_tools` with the checks
/// `ChatAnthropic.bind_tools` makes after it: dropping every tool, or a tool
/// that `tool_choice` forces (or any tool with `tool_choice="any"`), is an
/// error, unless thinking discards the forced choice anyway.
pub(super) fn drop_root_composition_tools<'a>(
    request: &'a ChatRequest,
    options: &Options,
    server_tools: &'a [Value],
) -> Result<(Vec<&'a ToolDefinition>, Vec<&'a Value>)> {
    let mut dropped: Vec<String> = Vec::new();
    let client: Vec<&ToolDefinition> = request
        .tools
        .iter()
        .filter(|tool| {
            let definition =
                request.extras_of(&tool.name).and_then(|e| e.get(PROVIDER_TOOL_DEFINITION));
            let (schema, name) = match definition {
                Some(definition) => {
                    (definition.get("input_schema"), definition.get("name").and_then(Value::as_str))
                }
                None => (Some(&tool.parameters), Some(tool.name.as_str())),
            };
            let drop = has_root_composition(schema);
            if drop && let Some(name) = name {
                dropped.push(name.to_owned());
            }
            !drop
        })
        .collect();
    let server: Vec<&Value> = server_tools
        .iter()
        .filter(|tool| {
            let drop = has_root_composition(tool.get("input_schema"));
            if drop && let Some(name) = tool.get("name").and_then(Value::as_str) {
                dropped.push(name.to_owned());
            }
            !drop
        })
        .collect();
    let total = request.tools.len() + server_tools.len();
    if total == client.len() + server.len() {
        return Ok((client, server));
    }
    dropped.sort();
    dropped.dedup();
    let keys = ROOT_COMPOSITION_KEYS.join("/");
    let names = repr_str_list(&dropped);
    if client.is_empty() && server.is_empty() {
        return Err(Error::InvalidInput(format!(
            concat!(
                "All {} bound tool(s) use a top-level {} in their input_schema, which the ",
                "Anthropic API rejects: {}. No tool is left for the model to call. If you ",
                "control the schema, move the combinator under `properties`; for structured ",
                "output, `with_structured_output(..., method='json_schema')` accepts these ",
                "schemas directly. Otherwise these tools cannot be used with Anthropic -- bind ",
                "a subset that excludes them, or raise it with the tool's author."
            ),
            total, keys, names
        )));
    }
    if dropped.is_empty() || options.thinking_on() {
        // Thinking discards forced choices before the request is sent.
        return Ok((client, server));
    }
    match &request.tool_choice {
        Some(ToolChoice::Tool(name)) if dropped.contains(name) => {
            Err(Error::InvalidInput(format!(
                concat!(
                    "tool_choice forces {}, but that tool was dropped because its input_schema ",
                    "uses a top-level {}, which the Anthropic API rejects. Stop forcing it, or ",
                    "-- if you control the schema -- move the combinator under `properties`. ",
                    "For structured output, `with_structured_output(..., ",
                    "method='json_schema')` accepts these schemas directly."
                ),
                repr_str(name),
                keys
            )))
        }
        Some(ToolChoice::Required | ToolChoice::Any) => Err(Error::InvalidInput(format!(
            concat!(
                "tool_choice='any' forces the model to call a tool, but {} were dropped ",
                "because their input_schema uses a top-level {}, which the Anthropic API ",
                "rejects, so the model can no longer call them. Use tool_choice='auto' to ",
                "proceed with the remaining tools, or -- if you control the schema -- move ",
                "the combinator under `properties`."
            ),
            names, keys
        ))),
        _ => Ok((client, server)),
    }
}

/// The `thinking` field: the configured one, else LangChain's default
/// `{"type": "adaptive", "display": "summarized"}` when an effort is set and
/// the profile lists `xhigh` (older models reject adaptive thinking).
fn thinking(options: &Options, traits: ProfileTraits) -> Option<Value> {
    match options.thinking {
        Some(thinking) => Some(thinking.to_value()),
        None if options.effort.is_some() && traits.adaptive_thinking => {
            Some(json!({"type": "adaptive", "display": "summarized"}))
        }
        None => None,
    }
}

/// The `thinking` checks of LangChain's `_assert_valid_model_configuration`.
/// The effort checked is the resolved `output_config.effort`: the model's
/// `output_config`, then its effort, then the call's `output_config`.
fn check_thinking(
    model: &str,
    options: &Options,
    call_output_config: Option<&Map<String, Value>>,
) -> Result<()> {
    let mut effort = options.output_config.as_ref().and_then(|c| c.get("effort")).cloned();
    if let Some(level) = options.effort {
        effort = serde_json::to_value(level).ok();
    }
    if let Some(level) = call_output_config.and_then(|c| c.get("effort")) {
        effort = Some(level.clone());
    }
    let strong_effort =
        effort.as_ref().and_then(Value::as_str).filter(|e| matches!(*e, "xhigh" | "max"));
    let fable = model.starts_with("claude-fable-5") || model.starts_with("claude-mythos-5-2");
    let sonnet_55 = model.starts_with("claude-sonnet-5-5");
    let opus_5 = model.starts_with("claude-opus-5");
    match options.thinking {
        Some(Thinking::Disabled) if fable || sonnet_55 => Err(Error::InvalidInput(format!(
            "`thinking={{\"type\": \"disabled\"}}` is not supported for {model}; omit \
             `thinking` to use adaptive thinking."
        ))),
        Some(Thinking::Enabled { .. }) if opus_5 || fable || sonnet_55 => {
            Err(Error::InvalidInput(format!(
                "`thinking={{\"type\": \"enabled\", \"budget_tokens\": ...}}` is not supported \
                 for {model}; use adaptive thinking and `output_config.effort` instead."
            )))
        }
        Some(Thinking::Disabled) if opus_5 && strong_effort.is_some() => {
            let effort = strong_effort.unwrap_or_default();
            Err(Error::InvalidInput(format!(
                "`thinking={{\"type\": \"disabled\"}}` is not supported for {model} with \
                 `output_config.effort='{effort}'`; use adaptive thinking, omit `thinking`, or \
                 set effort to `high` or below."
            )))
        }
        _ => Ok(()),
    }
}

/// Sampling settings as LangChain's `_get_request_payload` sends them: models
/// that only take the defaults reject other values, and Fable and Mythos 5.2
/// models get none at all.
fn sampling(
    model: &str,
    temperature: Option<f32>,
    top_k: Option<u32>,
    top_p: Option<f32>,
) -> Result<(Option<f32>, Option<u32>, Option<f32>)> {
    let fable = model.starts_with("claude-fable-5") || model.starts_with("claude-mythos-5-2");
    if fable || model.starts_with("claude-sonnet-5-5") {
        if top_k.is_some() {
            return Err(Error::InvalidInput(format!("`top_k` is not supported for {model}.")));
        }
        if top_p.is_some_and(|p| p != 1.0) {
            return Err(Error::InvalidInput(format!(
                "`top_p` is not supported for {model} at non-default values."
            )));
        }
        if temperature.is_some_and(|t| t != 1.0) {
            return Err(Error::InvalidInput(format!(
                "`temperature` is not supported for {model} at non-default values."
            )));
        }
    }
    if fable {
        return Ok((None, None, None));
    }
    Ok((temperature, top_k, top_p))
}

/// `tool_choice` as `ChatAnthropic.bind_tools` sets it: a forced choice is
/// dropped when thinking is on (the API rejects it), and
/// `parallel_tool_calls` becomes `disable_parallel_tool_use`, on an `auto`
/// choice when there is none.
pub(super) fn wire_tool_choice(request: &ChatRequest, options: &Options) -> Option<Value> {
    let mut choice = request.tool_choice.as_ref().and_then(tool_choice);
    let forced = choice
        .as_ref()
        .and_then(|c| c.get("type"))
        .and_then(Value::as_str)
        .is_some_and(|t| t == "any" || t == "tool");
    if forced && options.thinking_on() && !options.vertex {
        choice = None;
    }
    // `ChatAnthropicVertex.bind_tools` passes `parallel_tool_calls` on as
    // it is (see `WireRequest::parallel_tool_calls`).
    if let Some(parallel) = request.parallel_tool_calls.filter(|_| !options.vertex) {
        let mut value = choice.unwrap_or_else(|| json!({"type": "auto"}));
        if let Some(object) = value.as_object_mut() {
            object.insert("disable_parallel_tool_use".into(), Value::Bool(!parallel));
        }
        choice = Some(value);
    }
    choice
}

fn tool_choice(choice: &ToolChoice) -> Option<Value> {
    match choice {
        ToolChoice::Auto => Some(json!({"type": "auto"})),
        ToolChoice::None => Some(json!({"type": "none"})),
        // `"any"` is `{"type": "any"}` in `ChatAnthropic.bind_tools`;
        // `Required` keeps meaning the same.
        ToolChoice::Required | ToolChoice::Any => Some(json!({"type": "any"})),
        ToolChoice::Tool(name) => Some(json!({"type": "tool", "name": name})),
        _ => None,
    }
}

/// Blocks a mid-conversation system message may carry besides text.
const TOOL_CHANGE_BLOCK_TYPES: [&str; 2] = ["tool_addition", "tool_removal"];

/// A run of consecutive system messages, which LangChain's `_merge_messages`
/// turns into one.
type SystemRun<'a> = Vec<&'a Message>;

/// The content of a run of system messages, LangChain's `_merge_messages`
/// followed by `_format_system_content`: one message with plain text stays
/// text; otherwise the messages become a block list (plain text as a text
/// block), narrowed to what Anthropic accepts. Tool-change blocks are kept
/// only when `preserve_tool_changes`.
fn system_content<'a>(run: &[&'a Message], preserve_tool_changes: bool, model: &str) -> System<'a> {
    if let [Message::System { content, content_blocks, list_content: false, .. }] = run
        && content_blocks.is_empty()
    {
        return System::Text(Cow::Borrowed(content));
    }
    let mut blocks = Vec::new();
    for message in run {
        if let Message::System { content, content_blocks, list_content, .. } = message {
            // An empty list adds nothing.
            if content_blocks.is_empty() && !list_content {
                blocks.push(json!({"type": "text", "text": content}));
            } else {
                blocks.extend(
                    content_blocks
                        .iter()
                        .filter_map(|b| system_block(b, preserve_tool_changes, model)),
                );
            }
        }
    }
    System::Blocks(blocks)
}

/// A block of a system message's list content, LangChain's
/// `_format_system_content`: text with its `cache_control` and citations, and
/// `tool_addition` / `tool_removal` blocks when `preserve_tool_changes`.
/// Anything else is left out, as Anthropic rejects it.
fn system_block(block: &ContentBlock, preserve_tool_changes: bool, model: &str) -> Option<Value> {
    // LangChain's warnings for the blocks it drops.
    let unrecognized = |kind: &str| {
        tracing::warn!(
            "Unrecognized system content block '{kind}' was dropped. Anthropic accepts `text` \
             in any system message, plus `tool_addition` and `tool_removal` on a \
             mid-conversation one."
        );
        None
    };
    match block {
        ContentBlock::Text { text, annotations, extras, .. } => {
            let mut out = Map::new();
            out.insert("type".into(), "text".into());
            out.insert("text".into(), text.clone().into());
            if let Some(cache_control) = extras.get(CACHE_CONTROL) {
                out.insert(CACHE_CONTROL.into(), cache_control.clone());
            }
            if !annotations.is_empty() {
                let citations: Vec<Value> =
                    annotations.iter().filter_map(citation_from_v1).collect();
                out.insert("citations".into(), citations.into());
            }
            Some(Value::Object(out))
        }
        ContentBlock::NonStandard { value, .. } => {
            let kind = value.get("type").and_then(Value::as_str)?;
            if kind == "text" {
                let narrowed: Map<String, Value> = value
                    .as_object()?
                    .iter()
                    .filter(|(k, _)| {
                        ["type", "text", "cache_control", "citations"].contains(&k.as_str())
                    })
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                Some(Value::Object(narrowed))
            } else if TOOL_CHANGE_BLOCK_TYPES.contains(&kind) {
                if preserve_tool_changes {
                    return Some(value.clone());
                }
                tracing::warn!(
                    "Tool-change block '{kind}' was dropped: it is only valid on a \
                     `SystemMessage` sent in place, and this one was hoisted into the top-level \
                     `system` field. Use a model whose profile sets \
                     `mid_conversation_system_messages` and place the message after a human or \
                     tool message, either last or before an AI message (model: '{model}')."
                );
                None
            } else {
                unrecognized(kind)
            }
        }
        other => unrecognized(other.type_name()),
    }
}

/// System turns sent where they are, LangChain's
/// `_format_in_place_system_messages`; one whose content is narrowed away
/// entirely (or is empty) is left out, as Anthropic rejects it.
fn in_place_system_turns<'a>(pending: &[SystemRun<'a>], model: &str) -> Vec<WireMessage<'a>> {
    pending
        .iter()
        .filter_map(|run| {
            let content: Vec<Block<'a>> = match system_content(run, true, model) {
                System::Text(text) if text.is_empty() => return None,
                System::Text(Cow::Borrowed(text)) => vec![text_block(text)],
                System::Text(Cow::Owned(text)) => {
                    vec![Block::Owned(json!({"type": "text", "text": text}))]
                }
                System::Blocks(blocks) => blocks.into_iter().map(Block::Owned).collect(),
            };
            (!content.is_empty()).then_some(WireMessage { role: "system", content })
        })
        .collect()
}

/// Whether a system message may follow this turn in place, LangChain's
/// `_previous_turn_allows_system`: after a user turn, or an assistant turn
/// ending with a server tool result.
fn previous_turn_allows_system(previous: Option<&WireMessage<'_>>) -> bool {
    let Some(previous) = previous else { return false };
    let block_type = |block: &Block<'_>| {
        let value: &Value = match block {
            Block::Raw(value) => value,
            Block::Owned(value) => value,
            Block::Known(_) => return None,
        };
        value.get("type").and_then(Value::as_str).map(str::to_owned)
    };
    previous.role == "user"
        || (previous.role == "assistant"
            && previous
                .content
                .last()
                .and_then(block_type)
                .is_some_and(|kind| kind.ends_with("_tool_result")))
}

/// Puts a system message that is not sent in place into the top-level
/// `system` field, which LangChain allows only once.
fn hoist<'a>(
    system: &mut Option<System<'a>>,
    claimed: &mut bool,
    run: &[&'a Message],
    model: &str,
) -> Result<()> {
    if *claimed {
        return Err(Error::InvalidInput(
            "Received multiple non-consecutive system messages.".into(),
        ));
    }
    *claimed = true;
    *system = Some(system_content(run, false, model));
    // LangChain's `_warn_system_message_hoisted`.
    tracing::warn!(
        "A non-leading `SystemMessage` was moved to the top-level `system` field and now \
         applies to the entire conversation. To send it in place, use a model whose profile \
         sets `mid_conversation_system_messages` and place it after a human or tool message, \
         either last or before an AI message (model: '{model}')."
    );
    Ok(())
}

/// The top-level `system` field and the messages, LangChain's
/// `_format_messages`. Consecutive system messages are merged. A leading one
/// becomes the `system` field. A later one stays in place only when
/// `mid_conversation_system_messages` (from the model's profile) and it
/// follows a user turn (or an assistant turn ending with a server tool
/// result), or another such system message; it is then sent before the next
/// assistant turn or at the end. Otherwise it is moved into the `system`
/// field, which fails if that is already taken.
fn format_messages<'a>(
    messages: &'a [Message],
    mid_conversation_system_messages: bool,
    model: &str,
) -> Result<(Option<System<'a>>, Vec<WireMessage<'a>>)> {
    let mut system: Option<System<'_>> = None;
    let mut claimed = false;
    let mut pending: Vec<SystemRun<'_>> = Vec::new();
    let mut out: Vec<WireMessage<'_>> = Vec::with_capacity(messages.len());
    let mut previous_was_tool = false;
    let mut index = 0;
    let mut position = 0;
    while index < messages.len() {
        let message = &messages[index];
        if matches!(message, Message::System { .. }) {
            let run: SystemRun<'_> = messages[index..]
                .iter()
                .take_while(|m| matches!(m, Message::System { .. }))
                .collect();
            index += run.len();
            let first = position == 0;
            position += 1;
            previous_was_tool = false;
            if first {
                system = Some(system_content(&run, true, model));
                claimed = true;
            } else if mid_conversation_system_messages
                && (!pending.is_empty() || previous_turn_allows_system(out.last()))
            {
                pending.push(run);
            } else {
                hoist(&mut system, &mut claimed, &run, model)?;
            }
            continue;
        }
        index += 1;
        position += 1;
        let is_tool = matches!(message, Message::Tool(_));
        let (role, content) = match message {
            Message::System { .. } => continue,
            Message::Human { content, .. } => ("user", blocks(content, true, true)?),
            Message::Ai(reply) => {
                // Provider data goes back only to the provider that made it.
                let provider =
                    reply.response_metadata.get("model_provider").and_then(Value::as_str);
                let ours = provider.is_none_or(|p| p == PROVIDER);
                ("assistant", blocks(&reply.content, ours, provider == Some(PROVIDER))?)
            }
            Message::Tool(result) => {
                // List content becomes the result's content blocks, as in LangChain.
                let content = if result.is_multimodal() {
                    ToolResultContent::Blocks(blocks(&result.content_blocks, true, true)?)
                } else {
                    ToolResultContent::Text(&result.content)
                };
                (
                    "user",
                    vec![Block::Known(KnownBlock::ToolResult {
                        tool_use_id: &result.tool_call_id,
                        content,
                        is_error: result.is_error,
                    })],
                )
            }
            Message::Remove(_) => {
                return Err(Error::InvalidInput(
                    "a RemoveMessage cannot be sent to a chat model".into(),
                ));
            }
        };
        let merges = is_tool && previous_was_tool && !out.is_empty();
        if (merges || !content.is_empty()) && !pending.is_empty() {
            if role == "assistant" {
                out.extend(in_place_system_turns(&pending, model));
            } else {
                for run in &pending {
                    hoist(&mut system, &mut claimed, run, model)?;
                }
            }
            pending.clear();
        }
        // Results of parallel calls must share one message.
        match out.last_mut() {
            Some(last) if merges => last.content.extend(content),
            _ if content.is_empty() => {}
            _ => out.push(WireMessage { role, content }),
        }
        previous_was_tool = is_tool;
    }
    out.extend(in_place_system_turns(&pending, model));
    // An empty block list carries no instructions, so the field is dropped.
    if matches!(&system, Some(System::Blocks(blocks)) if blocks.is_empty()) {
        system = None;
    }
    Ok((system, out))
}

fn text_block(text: &str) -> Block<'_> {
    Block::Known(KnownBlock::Text { text, citations: None, cache_control: None })
}

fn invalid<T>(message: &str) -> Result<T> {
    Err(Error::InvalidInput(format!("anthropic: {message}")))
}

/// Keys LangChain copies from a data block (or its extras) to the Anthropic
/// block.
const DATA_BLOCK_KEYS: [&str; 4] = ["cache_control", "citations", "title", "context"];

fn data_extras(data: &DataContent, top_level: &[(&str, Option<&str>)]) -> Map<String, Value> {
    DATA_BLOCK_KEYS
        .iter()
        .filter_map(|&key| {
            let own = top_level
                .iter()
                .find(|(k, _)| *k == key)
                .and_then(|(_, v)| *v)
                .map(|v| Value::String(v.to_owned()));
            own.or_else(|| data.extras.get(key).cloned()).map(|v| (key.to_owned(), v))
        })
        .collect()
}

/// An image source from a `data:` URL or an `http(s)` URL, LangChain's
/// `_format_image`.
fn image_url_source(url: &str) -> Result<Source<'_>> {
    if let Some(rest) = url.strip_prefix("data:")
        && let Some((media_type, data)) = rest.split_once(";base64,")
        && media_type.starts_with("image/")
        && media_type.len() > "image/".len()
        && !data.is_empty()
    {
        return Ok(Source::Base64 { media_type, data });
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        return Ok(Source::Url { url });
    }
    invalid(
        "Malformed url parameter. Must be either an image URL \
         (https://example.com/image.jpg) or base64 encoded string \
         (data:image/png;base64,'/9j/4AAQSk'...)",
    )
}

/// An image, file or plain-text block as LangChain's
/// `_format_data_content_block` sends it.
fn data_block<'a>(block: &'a ContentBlock) -> Result<Block<'a>> {
    let known = match block {
        ContentBlock::Image(data) => {
            let source = if let Some(url) = &data.url {
                if url.starts_with("data:") { image_url_source(url)? } else { Source::Url { url } }
            } else if let Some(base64) = &data.base64 {
                let Some(media_type) = &data.mime_type else {
                    return invalid("mime_type is required for base64 image data.");
                };
                Source::Base64 { media_type, data: base64 }
            } else if let Some(file_id) = &data.file_id {
                Source::File { file_id }
            } else {
                return invalid(
                    "Anthropic only supports 'url', 'base64', or 'id' keys for image content \
                     blocks.",
                );
            };
            KnownBlock::Image { source, extras: data_extras(data, &[]) }
        }
        ContentBlock::File(data) => {
            let source = if let Some(url) = &data.url {
                Source::Url { url }
            } else if let Some(base64) = &data.base64 {
                let media_type = data.mime_type.as_deref().unwrap_or("application/pdf");
                Source::Base64 { media_type, data: base64 }
            } else if let Some(file_id) = &data.file_id {
                Source::File { file_id }
            } else {
                return invalid(
                    "Anthropic only supports 'url', 'base64', or 'id' keys for file content \
                     blocks.",
                );
            };
            KnownBlock::Document { source, extras: data_extras(data, &[]) }
        }
        ContentBlock::PlainText(PlainTextContent { data, text, title, context }) => {
            let Some(text) = text else {
                return invalid("a text-plain block needs its text.");
            };
            let media_type = data.mime_type.as_deref().unwrap_or("text/plain");
            KnownBlock::Document {
                source: Source::Text { media_type, data: text },
                extras: data_extras(
                    data,
                    &[("title", title.as_deref()), ("context", context.as_deref())],
                ),
            }
        }
        other => return invalid(&format!("Block of type {} is not supported.", other.type_name())),
    };
    Ok(Block::Known(known))
}

/// The Anthropic blocks of `content`, LangChain's `_format_messages` with
/// `_convert_from_v1_to_anthropic`. Reasoning with a signature goes back as
/// thinking, server tool blocks as `server_tool_use` and their results, and
/// non-standard and provider blocks verbatim, when `ours` (the content came
/// from this provider); otherwise they are left out.
///
/// An invalid tool call with an id and a name goes back as a `tool_use`:
/// in place with input `{}` when `anthropic` (the reply's `model_provider`
/// is `anthropic`, `_convert_from_v1_to_anthropic`), otherwise after the
/// other blocks with its arguments when they are a JSON object, and `{}`
/// when not (`_format_messages`), unless a tool call has its id.
fn blocks(content: &[ContentBlock], ours: bool, anthropic: bool) -> Result<Vec<Block<'_>>> {
    let mut out = Vec::with_capacity(content.len());
    let mut later: Vec<Block<'_>> = Vec::new();
    for block in content {
        let wire = match block {
            // The API rejects empty text.
            ContentBlock::Text { text, .. } if text.is_empty() => continue,
            ContentBlock::Text { text, annotations, extras, .. } => {
                let citations = (!annotations.is_empty())
                    .then(|| annotations.iter().filter_map(citation_from_v1).collect());
                Block::Known(KnownBlock::Text {
                    text,
                    citations,
                    cache_control: extras.get(CACHE_CONTROL),
                })
            }
            ContentBlock::Reasoning(reasoning) if ours => {
                let Some(signature) = reasoning.extras.get("signature") else { continue };
                Block::Owned(json!({
                    "type": "thinking",
                    "thinking": reasoning.reasoning,
                    "signature": signature,
                }))
            }
            ContentBlock::ServerToolCall(call) if ours => {
                Block::Owned(Value::Object(server_tool_use(call)))
            }
            ContentBlock::ServerToolResult(result) if ours => {
                let Some(kind) = result.extras.get("block_type").and_then(Value::as_str) else {
                    continue;
                };
                let mut wire = Map::new();
                if let Some(output) = &result.output {
                    wire.insert("content".into(), output.clone());
                }
                if kind == "mcp_tool_result" {
                    let failed = result.status == ServerToolStatus::Error;
                    wire.insert("is_error".into(), Value::Bool(failed));
                }
                wire.insert("tool_use_id".into(), result.tool_call_id.clone().into());
                wire.insert("type".into(), kind.into());
                if let Some(caller) = result.extras.get("caller") {
                    wire.insert("caller".into(), caller.clone());
                }
                Block::Owned(Value::Object(wire))
            }
            ContentBlock::NonStandard { value, .. } if ours && value.is_object() => {
                Block::Raw(value)
            }
            // Images as images, files and plain text as documents, as in
            // LangChain; audio and video are an error there too.
            ContentBlock::Image(_)
            | ContentBlock::File(_)
            | ContentBlock::PlainText(_)
            | ContentBlock::Audio(_)
            | ContentBlock::Video(_) => data_block(block)?,
            ContentBlock::ToolCall(call) => Block::Known(KnownBlock::ToolUse {
                id: &call.id,
                name: &call.name,
                input: Cow::Borrowed(&call.args),
            }),
            ContentBlock::InvalidToolCall { id, name, .. } if id.is_empty() || name.is_empty() => {
                continue;
            }
            ContentBlock::InvalidToolCall { id, name, .. } if anthropic => {
                Block::Known(KnownBlock::ToolUse { id, name, input: Cow::Owned(json!({})) })
            }
            ContentBlock::InvalidToolCall { id, name, args, .. } => {
                let called = |block: &ContentBlock| matches!(block, ContentBlock::ToolCall(call) if call.id == *id);
                if !content.iter().any(called) {
                    let args = if args.is_empty() { "{}" } else { args.as_str() };
                    let input = match langchain_core::output_parsers::loads_strict(args) {
                        Ok(input) if langchain_core::utils::python::is_dict(&input) => input,
                        _ => json!({}),
                    };
                    later.push(Block::Known(KnownBlock::ToolUse {
                        id,
                        name,
                        input: Cow::Owned(input),
                    }));
                }
                continue;
            }
            ContentBlock::Provider { provider, data } if ours && provider == PROVIDER => {
                Block::Raw(data)
            }
            // The Messages API has no refusal input block.
            ContentBlock::Refusal(_) => continue,
            _ => continue,
        };
        out.push(wire);
    }
    out.extend(later);
    Ok(out)
}

/// A server tool call as `_convert_from_v1_to_anthropic` sends it back:
/// `code_interpreter` as `code_execution`, `remote_mcp` as an
/// `mcp_tool_use` named after `extras["tool_name"]` (with its
/// `server_name`), a `partial_json` in the extras instead of the input, and
/// the `caller`.
fn server_tool_use(call: &ServerToolCall) -> Map<String, Value> {
    let mut wire = Map::new();
    wire.insert("id".into(), call.id.clone().into());
    let partial_json = call.extras.get("partial_json").filter(|p| truthy(p));
    match partial_json {
        Some(partial_json) => {
            wire.insert("input".into(), json!({}));
            wire.insert("partial_json".into(), partial_json.clone());
        }
        None => {
            wire.insert("input".into(), call.args.clone());
        }
    }
    let remote_mcp = call.name == "remote_mcp";
    if call.name == "code_interpreter" {
        wire.insert("name".into(), "code_execution".into());
    } else if remote_mcp {
        for (key, wire_key) in [("tool_name", "name"), ("server_name", "server_name")] {
            if let Some(value) = call.extras.get(key) {
                wire.insert(wire_key.into(), value.clone());
            }
        }
    } else {
        wire.insert("name".into(), call.name.clone().into());
    }
    if let Some(caller) = call.extras.get("caller") {
        wire.insert("caller".into(), caller.clone());
    }
    let kind = if remote_mcp { "mcp_tool_use" } else { "server_tool_use" };
    wire.insert("type".into(), kind.into());
    wire
}

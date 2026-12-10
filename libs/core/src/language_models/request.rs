//! Provider-neutral request.

use std::collections::BTreeMap;

use crate::messages::Message;
use crate::tools::ToolDefinition;
use crate::utils::OutputSchema;

/// Whether and which tool the model must call.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ToolChoice {
    /// The model decides.
    Auto,
    /// No tool may be called.
    None,
    /// Some tool must be called, Python's `tool_choice="required"`.
    Required,
    /// Some tool must be called, Python's `tool_choice="any"`. Each
    /// integration sends it as its LangChain class does: as `"required"`
    /// for `ChatOpenAI`, `{"type": "any"}` for `ChatAnthropic`, or as it is
    /// where the string is passed on (`ChatDeepInfra`, `ChatMistralAI`).
    Any,
    /// This tool must be called.
    Tool(String),
}

/// Everything a model needs to answer once.
#[derive(Debug, Clone, Default)]
pub struct ChatRequest {
    /// Conversation so far.
    pub messages: Vec<Message>,
    /// Tools the model may call.
    pub tools: Vec<ToolDefinition>,
    /// Tool choice; `None` leaves the provider default.
    pub tool_choice: Option<ToolChoice>,
    /// Constrains the answer to a schema.
    pub output_schema: Option<OutputSchema>,
    /// Output token cap; `None` leaves the provider default.
    pub max_tokens: Option<u32>,
    /// Sampling temperature. Providers without it return an error.
    pub temperature: Option<f32>,
    /// Sequences that end generation.
    pub stop: Vec<String>,
    /// Provider-specific settings, keyed by the name
    /// [`ChatModel::provider`](super::ChatModel::provider) returns. A provider
    /// reads only its own entry, which should be a JSON object; each provider
    /// crate documents the keys it understands and ignores the rest.
    pub provider_options: serde_json::Map<String, serde_json::Value>,
    /// Provider-specific settings of tools, by tool name: the
    /// [`extras`](crate::Tool::extras) of each tool that has any, LangChain's
    /// `BaseTool.extras`. Each provider sends the keys its LangChain
    /// integration sends and ignores the rest; see the provider crates.
    pub tool_extras: BTreeMap<String, serde_json::Map<String, serde_json::Value>>,
    /// Python's `strict` argument of `bind_tools`: `Some(true)` asks the
    /// provider to make tool arguments match their schemas exactly (OpenAI
    /// sends `"strict": true` on every function and closes its parameter
    /// objects), `Some(false)` sends `"strict": false`, and `None` leaves
    /// `strict` out. Providers without the option ignore it.
    pub strict: Option<bool>,
    /// Python's `parallel_tool_calls`: `Some(false)` asks for at most one
    /// tool call per reply. Sent by the providers whose LangChain
    /// integration sends it (OpenAI and the servers that speak its API,
    /// Anthropic as `disable_parallel_tool_use`); `None` leaves the
    /// provider default.
    pub parallel_tool_calls: Option<bool>,
    /// Python's `logprobs`: asks for the log probabilities of the output
    /// tokens, which arrive in the reply's `response_metadata["logprobs"]`.
    /// Sent by OpenAI and the servers that speak its API.
    pub logprobs: Option<bool>,
    /// Python's `top_logprobs`: how many most likely tokens to return at
    /// each position, with [`logprobs`](Self::logprobs).
    pub top_logprobs: Option<u32>,
    /// Python's `reasoning_effort`, such as `"low"`, `"medium"` or
    /// `"high"`: how much a reasoning model thinks before it answers. Sent
    /// as `reasoning_effort` by OpenAI and the servers that speak its API.
    pub reasoning_effort: Option<String>,
    /// JSON mode without a schema, Python's
    /// `response_format={"type": "json_object"}` (Ollama's `format="json"`):
    /// the reply is one JSON object. Used by
    /// [`with_structured_output`](super::with_structured_output) with
    /// [`StructuredOutputMethod::JsonMode`](super::StructuredOutputMethod::JsonMode).
    /// Providers without a JSON mode ignore it.
    pub json_mode: bool,
    /// Description of [`output_schema`](Self::output_schema), sent where the
    /// provider takes one (OpenAI's `json_schema.description`).
    pub output_schema_description: Option<String>,
    /// Whether the provider must enforce
    /// [`output_schema`](Self::output_schema) exactly (OpenAI's
    /// `json_schema.strict`). `None` is the provider's default, which for
    /// OpenAI is `true`, as for a schema derived from a type in Python.
    pub output_schema_strict: Option<bool>,
    /// Sends [`output_schema`](Self::output_schema) without its name, as
    /// `ChatPerplexity.with_structured_output` does
    /// (`{"json_schema": {"schema": ...}}`).
    pub output_schema_unnamed: bool,
    /// Runtime configuration, Python's `config["configurable"]`, read by
    /// models chosen at run time such as `init_chat_model`'s configurable
    /// models. Other models ignore it.
    pub configurable: serde_json::Map<String, serde_json::Value>,
}

impl ChatRequest {
    /// Creates a request from messages.
    pub fn new(messages: Vec<Message>) -> Self {
        Self { messages, ..Self::default() }
    }

    /// Sets the tools.
    #[must_use]
    pub fn with_tools(mut self, tools: Vec<ToolDefinition>) -> Self {
        self.tools = tools;
        self
    }

    /// Sets the provider-specific settings of tools; see
    /// [`tool_extras`](Self::tool_extras).
    #[must_use]
    pub fn with_tool_extras(
        mut self,
        extras: BTreeMap<String, serde_json::Map<String, serde_json::Value>>,
    ) -> Self {
        self.tool_extras = extras;
        self
    }

    /// The provider-specific settings of the tool `name`, if it has any.
    pub fn extras_of(&self, name: &str) -> Option<&serde_json::Map<String, serde_json::Value>> {
        self.tool_extras.get(name)
    }

    /// Sets the tool choice.
    #[must_use]
    pub fn with_tool_choice(mut self, choice: ToolChoice) -> Self {
        self.tool_choice = Some(choice);
        self
    }

    /// Constrains the answer to a schema.
    #[must_use]
    pub fn with_output_schema(mut self, schema: OutputSchema) -> Self {
        self.output_schema = Some(schema);
        self
    }

    /// Sets the output token cap.
    #[must_use]
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Sets the sampling temperature.
    #[must_use]
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Sets the stop sequences.
    #[must_use]
    pub fn with_stop<S: Into<String>>(mut self, stop: impl IntoIterator<Item = S>) -> Self {
        self.stop = stop.into_iter().map(Into::into).collect();
        self
    }

    /// Sets [`strict`](Self::strict).
    #[must_use]
    pub fn with_strict(mut self, strict: bool) -> Self {
        self.strict = Some(strict);
        self
    }

    /// Sets [`parallel_tool_calls`](Self::parallel_tool_calls).
    #[must_use]
    pub fn with_parallel_tool_calls(mut self, parallel: bool) -> Self {
        self.parallel_tool_calls = Some(parallel);
        self
    }

    /// Sets [`logprobs`](Self::logprobs).
    #[must_use]
    pub fn with_logprobs(mut self, logprobs: bool) -> Self {
        self.logprobs = Some(logprobs);
        self
    }

    /// Sets [`top_logprobs`](Self::top_logprobs).
    #[must_use]
    pub fn with_top_logprobs(mut self, top_logprobs: u32) -> Self {
        self.top_logprobs = Some(top_logprobs);
        self
    }

    /// Sets [`reasoning_effort`](Self::reasoning_effort).
    #[must_use]
    pub fn with_reasoning_effort(mut self, effort: impl Into<String>) -> Self {
        self.reasoning_effort = Some(effort.into());
        self
    }

    /// Sets [`configurable`](Self::configurable), Python's
    /// `config={"configurable": {...}}`.
    #[must_use]
    pub fn with_configurable(
        mut self,
        configurable: serde_json::Map<String, serde_json::Value>,
    ) -> Self {
        self.configurable = configurable;
        self
    }

    /// Fills every setting this request leaves unset from `defaults`, as a
    /// model's constructor fields apply to calls that do not override them:
    /// options that are `None` (and stop sequences that are empty) take the
    /// default, provider options and tool extras are merged with this
    /// request's entries winning, and configurable values likewise. Messages,
    /// tools, tool choice, output schema and JSON mode stay this request's.
    #[must_use]
    pub fn with_defaults(mut self, defaults: &ChatRequest) -> Self {
        fn fill<T: Clone>(slot: &mut Option<T>, default: &Option<T>) {
            if slot.is_none() {
                slot.clone_from(default);
            }
        }
        fill(&mut self.max_tokens, &defaults.max_tokens);
        fill(&mut self.temperature, &defaults.temperature);
        fill(&mut self.strict, &defaults.strict);
        fill(&mut self.parallel_tool_calls, &defaults.parallel_tool_calls);
        fill(&mut self.logprobs, &defaults.logprobs);
        fill(&mut self.top_logprobs, &defaults.top_logprobs);
        fill(&mut self.reasoning_effort, &defaults.reasoning_effort);
        if self.stop.is_empty() {
            self.stop.clone_from(&defaults.stop);
        }
        for (key, value) in &defaults.provider_options {
            match (self.provider_options.get_mut(key), value) {
                (None, _) => {
                    self.provider_options.insert(key.clone(), value.clone());
                }
                (Some(serde_json::Value::Object(mine)), serde_json::Value::Object(theirs)) => {
                    for (field, value) in theirs {
                        mine.entry(field.clone()).or_insert_with(|| value.clone());
                    }
                }
                (Some(_), _) => {}
            }
        }
        for (name, extras) in &defaults.tool_extras {
            let mine = self.tool_extras.entry(name.clone()).or_default();
            for (key, value) in extras {
                mine.entry(key.clone()).or_insert_with(|| value.clone());
            }
        }
        for (key, value) in &defaults.configurable {
            self.configurable.entry(key.clone()).or_insert_with(|| value.clone());
        }
        self
    }
}

impl From<Vec<Message>> for ChatRequest {
    fn from(messages: Vec<Message>) -> Self {
        Self::new(messages)
    }
}

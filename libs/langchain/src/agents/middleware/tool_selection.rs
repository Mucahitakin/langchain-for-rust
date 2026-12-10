//! Sending the model only the tools it needs.

use langchain_core::language_models::invoke_chat_model;
use std::fmt::{self, Write};
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::output_parsers::JsonOutputParser;
use langchain_core::utils::OutputSchema;
use langchain_core::{AiMessage, ChatModel, ChatRequest, Error, Message, Result};
use serde_json::{Value, json};

use super::{Middleware, ModelRequest, NextModel};

/// LangChain's `DEFAULT_SYSTEM_PROMPT` of the tool selector.
pub const DEFAULT_TOOL_SELECTION_PROMPT: &str =
    "Your goal is to select the most relevant tools for answering the user's query.";

/// Picks the names of tools from the text of a malformed selection.
pub type PickTools = Arc<dyn Fn(&str) -> Vec<String> + Send + Sync>;

/// What [`LlmToolSelector`] does when the selection model keeps answering
/// with something that is not a `{"tools": [...]}` object, LangChain's
/// `on_parsing_failure`.
#[derive(Clone, Default)]
pub enum OnParsingFailure {
    /// `'error'`, the default: the model call fails.
    #[default]
    Error,
    /// `'none'`: no tool is selected.
    None,
    /// `'all'`: every tool is selected.
    All,
    /// A list of tool names to use instead.
    Tools(Vec<String>),
    /// A callable that gets the text of the last malformed answer and returns
    /// the names of the tools to use.
    Custom(PickTools),
}

impl fmt::Debug for OnParsingFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Error => f.write_str("Error"),
            Self::None => f.write_str("None"),
            Self::All => f.write_str("All"),
            Self::Tools(names) => f.debug_tuple("Tools").field(names).finish(),
            Self::Custom(_) => f.write_str("Custom(..)"),
        }
    }
}

/// Before each model call, asks a (usually cheaper) model which tools matter
/// for the latest user message and sends the main model only those,
/// LangChain's `LLMToolSelectorMiddleware`.
///
/// As in Python, the selection model gets the system prompt and the latest
/// user message; the tools to choose from, with their descriptions, are in
/// the output schema. Selection only removes tools from the request; the
/// agent still runs any tool it has if the model calls it anyway. Tools in
/// [`with_always_include`](Self::with_always_include) (which have to exist)
/// are never removed; as in Python, a tool the request forces with
/// `tool_choice` gets no special treatment.
///
/// An answer naming a tool that cannot be selected fails the model call, as
/// do errors of the selection call. An answer that is not a
/// `{"tools": [...]}` object is asked again up to
/// [`with_max_retries`](Self::with_max_retries) times (once by default), then
/// handled by [`OnParsingFailure`] (an error by default). Tokens of the
/// selection call are not added to the agent's counters.
#[derive(Clone)]
pub struct LlmToolSelector {
    model: Option<Arc<dyn ChatModel>>,
    max_tools: Option<usize>,
    always_include: Vec<String>,
    system_prompt: String,
    max_retries: u32,
    on_parsing_failure: OnParsingFailure,
}

impl Default for LlmToolSelector {
    fn default() -> Self {
        Self {
            model: None,
            max_tools: None,
            always_include: Vec::new(),
            system_prompt: DEFAULT_TOOL_SELECTION_PROMPT.to_owned(),
            max_retries: 1,
            on_parsing_failure: OnParsingFailure::Error,
        }
    }
}

impl LlmToolSelector {
    /// Creates the middleware; selection uses the agent's model.
    pub fn new() -> Self {
        Self::default()
    }

    /// Selects with this model instead of the agent's.
    #[must_use]
    pub fn with_model(mut self, model: Arc<dyn ChatModel>) -> Self {
        self.model = Some(model);
        self
    }

    /// Keeps at most this many selected tools, the first ones the model
    /// names, not counting those always included.
    #[must_use]
    pub fn with_max_tools(mut self, max_tools: usize) -> Self {
        self.max_tools = Some(max_tools);
        self
    }

    /// Never removes these tools, and does not ask about them. A model call
    /// fails if one of them is not offered.
    #[must_use]
    pub fn with_always_include(
        mut self,
        names: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        for name in names {
            let name = name.into();
            if !self.always_include.contains(&name) {
                self.always_include.push(name);
            }
        }
        self
    }

    /// Replaces the instructions for the selection model.
    #[must_use]
    pub fn with_system_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt = prompt.into();
        self
    }

    /// How often a malformed answer is asked again, `max_retries` (1).
    #[must_use]
    pub fn with_max_retries(mut self, retries: u32) -> Self {
        self.max_retries = retries;
        self
    }

    /// What happens when answers stay malformed, `on_parsing_failure`.
    #[must_use]
    pub fn with_on_parsing_failure(mut self, on_failure: OnParsingFailure) -> Self {
        self.on_parsing_failure = on_failure;
        self
    }

    /// `true` selects every tool when answers stay malformed
    /// ([`OnParsingFailure::All`]), `false` fails ([`OnParsingFailure::Error`],
    /// the default).
    #[must_use]
    pub fn with_fail_open(self, fail_open: bool) -> Self {
        self.with_on_parsing_failure(if fail_open {
            OnParsingFailure::All
        } else {
            OnParsingFailure::Error
        })
    }

    /// The schema of an answer: a list of the candidates' names, each with
    /// its description, as Python's `ToolSelectionResponse`.
    fn schema(request: &ModelRequest, candidates: &[&str]) -> OutputSchema {
        let names: Vec<Value> = request
            .chat
            .tools
            .iter()
            .filter(|d| candidates.contains(&d.name.as_str()))
            .map(|d| json!({ "const": d.name, "description": d.description, "type": "string" }))
            .collect();
        let schema = json!({
            "additionalProperties": false,
            "description": "Use to select relevant tools.",
            "properties": {
                "tools": {
                    "description": "Tools to use. Place the most relevant tools first.",
                    "items": { "anyOf": names },
                    "title": "Tools",
                    "type": "array",
                }
            },
            "required": ["tools"],
            "title": "ToolSelectionResponse",
            "type": "object",
        });
        OutputSchema { name: "ToolSelectionResponse".into(), schema }
    }

    /// Names of the chosen candidates, in the order the model gave them.
    async fn select(&self, request: &ModelRequest, candidates: &[&str]) -> Result<Vec<String>> {
        let model = self.model.as_ref().unwrap_or(&request.model);
        let Some(query) =
            request.chat.messages.iter().rev().find(|m| matches!(m, Message::Human { .. }))
        else {
            return Err(Error::InvalidInput("No user message found in request messages".into()));
        };
        let mut system = self.system_prompt.clone();
        if let Some(max) = self.max_tools {
            let _ = write!(
                system,
                "\nIMPORTANT: List the tool names in order of relevance, with the most relevant \
                 first. If you exceed the maximum number of tools, only the first {max} will be \
                 used."
            );
        }
        let chat = ChatRequest::new(vec![Message::system(system), query.clone()])
            .with_output_schema(Self::schema(request, candidates));
        let mut attempts = 0;
        let (selection, text) = loop {
            // Called directly so that the selection is not streamed as the answer.
            let text = invoke_chat_model(&**model, &chat).await?.text();
            let parsed: Option<Value> = JsonOutputParser::new().parse_lenient(&text).ok();
            let tools = parsed.as_ref().and_then(|value| value.get("tools")?.as_array().cloned());
            if tools.is_some() || attempts >= self.max_retries {
                break (tools, text);
            }
            attempts += 1;
        };
        let (names, capped) = match selection {
            Some(tools) => (tools, true),
            None => {
                let names = match &self.on_parsing_failure {
                    OnParsingFailure::Error => {
                        return Err(Error::Parse(format!(
                            "LLMToolSelectorMiddleware: selection model returned a malformed \
                             response after {} retries (expected a dict with a 'tools' list): \
                             {text}",
                            self.max_retries
                        )));
                    }
                    OnParsingFailure::None => Vec::new(),
                    OnParsingFailure::All => candidates.iter().map(|n| (*n).to_owned()).collect(),
                    OnParsingFailure::Tools(names) => names.clone(),
                    OnParsingFailure::Custom(pick) => pick(&text),
                };
                (names.into_iter().map(Value::String).collect(), false)
            }
        };
        let max = if capped { self.max_tools.unwrap_or(usize::MAX) } else { usize::MAX };
        let mut chosen: Vec<String> = Vec::new();
        let mut invalid: Vec<String> = Vec::new();
        for name in names {
            let name = match name {
                Value::String(name) => name,
                other => other.to_string(),
            };
            if !candidates.contains(&name.as_str()) {
                invalid.push(name);
            } else if !chosen.contains(&name) && chosen.len() < max {
                chosen.push(name);
            }
        }
        if !invalid.is_empty() {
            return Err(Error::InvalidInput(format!("Model selected invalid tools: {invalid:?}")));
        }
        Ok(chosen)
    }
}

#[async_trait]
impl Middleware for LlmToolSelector {
    fn name(&self) -> String {
        "LLMToolSelectorMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE
    }

    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        if request.chat.tools.is_empty() {
            return next.run(request).await;
        }
        let missing: Vec<&str> = self
            .always_include
            .iter()
            .map(String::as_str)
            .filter(|name| !request.chat.tools.iter().any(|d| d.name == *name))
            .collect();
        if !missing.is_empty() {
            let mut available: Vec<&str> =
                request.chat.tools.iter().map(|d| d.name.as_str()).collect();
            available.sort_unstable();
            return Err(Error::InvalidInput(format!(
                "Tools in always_include not found in request: {missing:?}. Available tools: \
                 {available:?}"
            )));
        }
        let always = |name: &str| self.always_include.iter().any(|kept| kept == name);
        let candidates: Vec<&str> =
            request.chat.tools.iter().map(|d| d.name.as_str()).filter(|n| !always(n)).collect();
        if candidates.is_empty() {
            return next.run(request).await;
        }
        let chosen = self.select(&request, &candidates).await?;
        // Python's order: the selected tools as they were offered, then those
        // always included.
        let (mut selected, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut request.chat.tools)
            .into_iter()
            .partition(|d| chosen.contains(&d.name));
        selected.extend(rest.into_iter().filter(|d| always(&d.name)));
        request.chat.tools = selected;
        next.run(request).await
    }
}

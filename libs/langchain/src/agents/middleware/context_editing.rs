//! Leaving out old tool results, LangChain's `ContextEditingMiddleware`.

use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::{AiMessage, ContentBlock, Message, Result};
use serde_json::{Map, Value, json};

use super::{Middleware, ModelRequest, NextModel, TokenCounter, estimate_tokens};

/// LangChain's `DEFAULT_TOOL_PLACEHOLDER`.
pub const DEFAULT_TOOL_PLACEHOLDER: &str = "[cleared]";

/// Clears old tool results once the conversation is long, LangChain's
/// `ClearToolUsesEdit` (after Anthropic's `clear_tool_uses_20250919`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClearToolUsesEdit {
    /// Tokens above which results are cleared.
    pub trigger: usize,
    /// Stop clearing once this many tokens were reclaimed; `0` clears every
    /// result it may.
    pub clear_at_least: usize,
    /// Newest results that always stay.
    pub keep: usize,
    /// Also clear the arguments of the calls whose results are cleared.
    pub clear_tool_inputs: bool,
    /// Results of these tools are never cleared.
    pub exclude_tools: Vec<String>,
    /// Text that replaces a cleared result.
    pub placeholder: String,
}

impl Default for ClearToolUsesEdit {
    fn default() -> Self {
        Self {
            trigger: 100_000,
            clear_at_least: 0,
            keep: 3,
            clear_tool_inputs: false,
            exclude_tools: Vec::new(),
            placeholder: DEFAULT_TOOL_PLACEHOLDER.to_owned(),
        }
    }
}

impl ClearToolUsesEdit {
    /// Applies the edit to the messages, Python's `apply`. Results cleared
    /// already, by this or an earlier edit, carry
    /// `response_metadata["context_editing"]["cleared"]` and are skipped.
    async fn apply(&self, messages: &mut [Message], count: &Counter<'_>) -> Result<()> {
        let tokens = count.count(messages).await?;
        if tokens <= self.trigger {
            return Ok(());
        }
        let mut candidates: Vec<usize> = messages
            .iter()
            .enumerate()
            .filter_map(|(index, m)| matches!(m, Message::Tool(_)).then_some(index))
            .collect();
        candidates.truncate(candidates.len().saturating_sub(self.keep));
        for index in candidates {
            let Message::Tool(result) = &messages[index] else { continue };
            let done = result
                .response_metadata
                .get("context_editing")
                .and_then(|entry| entry.get("cleared"))
                .is_some_and(truthy);
            if done {
                continue;
            }
            let (call_id, result_name) = (result.tool_call_id.clone(), result.name.clone());
            // The reply that made the call: the latest reply before the result.
            let Some(at) = messages[..index].iter().rposition(|m| matches!(m, Message::Ai(_)))
            else {
                continue;
            };
            let Message::Ai(reply) = &messages[at] else { continue };
            let Some(call) = reply.tool_calls().find(|call| call.id == call_id) else { continue };
            let name = if result_name.is_empty() { call.name.clone() } else { result_name };
            if self.exclude_tools.contains(&name) {
                continue;
            }
            if let Message::Tool(result) = &mut messages[index] {
                result.artifact = None;
                result.set_text(&self.placeholder);
                result.response_metadata.insert(
                    "context_editing".into(),
                    json!({"cleared": true, "strategy": "clear_tool_uses"}),
                );
            }
            if self.clear_tool_inputs
                && let Message::Ai(reply) = &mut messages[at]
            {
                // Python's `_build_cleared_tool_input_message`.
                let mut cleared_any = false;
                for block in &mut reply.content {
                    if let ContentBlock::ToolCall(call) = block
                        && call.id == call_id
                    {
                        call.args = json!({});
                        cleared_any = true;
                    }
                }
                if cleared_any {
                    let mut entry = match reply.response_metadata.get("context_editing") {
                        Some(Value::Object(entry)) => entry.clone(),
                        _ => Map::new(),
                    };
                    let mut ids: BTreeSet<String> = entry
                        .get("cleared_tool_inputs")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                        .filter_map(|id| id.as_str().map(str::to_owned))
                        .collect();
                    ids.insert(call_id.clone());
                    entry.insert("cleared_tool_inputs".into(), json!(ids));
                    reply.response_metadata.insert("context_editing".into(), Value::Object(entry));
                }
            }
            if self.clear_at_least > 0
                && tokens.saturating_sub(count.count(messages).await?) >= self.clear_at_least
            {
                break;
            }
        }
        Ok(())
    }
}

/// How an edit counts tokens, Python's `_resolve_token_counter`.
enum Counter<'a> {
    /// A given counter, or the estimate.
    Local(&'a (dyn Fn(&[Message]) -> usize + Sync)),
    /// `request.model.get_num_tokens_from_messages(system_msg + messages,
    /// request.tools)`.
    Model {
        model: &'a dyn langchain_core::ChatModel,
        system: Option<&'a Message>,
        tools: &'a [langchain_core::tools::ToolDefinition],
    },
}

impl Counter<'_> {
    async fn count(&self, messages: &[Message]) -> Result<usize> {
        match self {
            Self::Local(count) => Ok(count(messages)),
            Self::Model { model, system, tools } => {
                let all: Vec<Message> = system.iter().copied().chain(messages).cloned().collect();
                let count = model.get_num_tokens_from_messages(&all, Some(tools)).await?;
                Ok(usize::try_from(count).unwrap_or(usize::MAX))
            }
        }
    }
}

/// Python's truth value of a JSON value.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(number) => number.as_f64().is_some_and(|n| n != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}

/// How tokens are counted, Python's `token_count_method`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum TokenCountMethod {
    /// `"approximate"`: `count_tokens_approximately`.
    #[default]
    Approximate,
    /// `"model"`: the chat model's own `get_num_tokens_from_messages`, with
    /// the system message and the tools
    /// ([`ChatModel::get_num_tokens_from_messages`](langchain_core::ChatModel::get_num_tokens_from_messages):
    /// the base model's GPT-2 count unless the provider has its own). A
    /// [`token_counter`](ContextEditing::token_counter), as in Python, takes
    /// precedence.
    Model,
}

/// Hides old tool results from the model once the conversation is long,
/// LangChain's `ContextEditingMiddleware`. The saved conversation keeps them.
///
/// Tokens are estimated from the size of the messages unless a
/// [`token_counter`](Self::token_counter) is given.
#[derive(Clone)]
pub struct ContextEditing {
    /// The edits, applied in order; LangChain's `edits`.
    pub edits: Vec<ClearToolUsesEdit>,
    token_counter: Option<TokenCounter>,
    token_count_method: TokenCountMethod,
}

impl fmt::Debug for ContextEditing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ContextEditing")
            .field("edits", &self.edits)
            .field("token_count_method", &self.token_count_method)
            .finish_non_exhaustive()
    }
}

impl Default for ContextEditing {
    /// One [`ClearToolUsesEdit`] with Anthropic's defaults.
    fn default() -> Self {
        Self::new([ClearToolUsesEdit::default()])
    }
}

impl ContextEditing {
    /// The middleware with these edits.
    pub fn new(edits: impl IntoIterator<Item = ClearToolUsesEdit>) -> Self {
        Self {
            edits: edits.into_iter().collect(),
            token_counter: None,
            token_count_method: TokenCountMethod::Approximate,
        }
    }

    /// Clears results above `trigger` tokens, keeping the `keep` newest.
    pub fn clear_tool_uses(trigger: usize, keep: usize) -> Self {
        Self::new([ClearToolUsesEdit { trigger, keep, ..ClearToolUsesEdit::default() }])
    }

    /// How tokens are counted without a
    /// [`token_counter`](Self::token_counter), Python's `token_count_method`.
    #[must_use]
    pub fn token_count_method(mut self, method: TokenCountMethod) -> Self {
        self.token_count_method = method;
        self
    }

    /// Counts tokens with this function, LangChain's `token_counter`.
    #[must_use]
    pub fn token_counter(
        mut self,
        counter: impl Fn(&[Message]) -> usize + Send + Sync + 'static,
    ) -> Self {
        self.token_counter = Some(Arc::new(counter));
        self
    }
}

#[async_trait]
impl Middleware for ContextEditing {
    fn name(&self) -> String {
        "ContextEditingMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE
    }

    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        if request.chat.messages.is_empty() {
            return next.run(request).await;
        }
        let local = |messages: &[Message]| match &self.token_counter {
            Some(counter) => counter(messages),
            None => estimate_tokens(messages),
        };
        // Python's `_resolve_token_counter`: a given counter first, then the
        // method.
        let count =
            if self.token_counter.is_none() && self.token_count_method == TokenCountMethod::Model {
                Counter::Model {
                    model: &*request.model,
                    system: request.system_message.as_ref(),
                    tools: &request.chat.tools,
                }
            } else {
                Counter::Local(&local)
            };
        for edit in &self.edits {
            edit.apply(&mut request.chat.messages, &count).await?;
        }
        next.run(request).await
    }
}

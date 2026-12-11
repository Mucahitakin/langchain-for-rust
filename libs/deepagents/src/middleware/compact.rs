//! The `compact_conversation` tool, Python Deep Agents'
//! `SummarizationToolMiddleware`.

use std::sync::Arc;

use async_trait::async_trait;
use langchain::agents::middleware::{
    Middleware, ModelRequest, NextModel, append_to_system_message,
};
use langchain::agents::{AgentTool, AgentUpdate, StateSchema, ToolOutput, ToolRuntime};
use langchain::tools::ToolDefinition;
use langchain::{AiMessage, ChatModel, Error, Message, Result};
use serde_json::{Value, json};

use super::summarization::{
    SUMMARIZATION_EVENT_KEY, SUMMARIZATION_SESSION_ID_KEY, Summarization, SummarizationEvent,
    apply_event, resolve_session_id, state_cutoff, summary_message,
};
use crate::backends::{Backend, Run};

/// The description of `compact_conversation`, as in Python.
const COMPACT_DESCRIPTION: &str = "Compact the conversation by summarizing older messages into a \
    concise summary. Use this proactively when the conversation is getting long to free up \
    context window space. Use it when moving on to a completely new, unrelated task, or after \
    finishing synthesis or extraction when the previous working context is no longer needed. \
    This tool takes no arguments.";

/// Offers the model a `compact_conversation` tool that summarizes older
/// messages on demand, Python Deep Agents' `SummarizationToolMiddleware`.
///
/// It reuses a [`Summarization`]'s settings: its model (or summarizer),
/// backend, prompt, and what it keeps. It never compacts by itself. A call
/// does nothing, answering `Nothing to compact yet — conversation is within
/// the token budget.`, until the conversation reaches about half of a
/// trigger of the [`Summarization`]: half of a message count, or half of a
/// token or fraction threshold in the usage the last reply reports. Then the
/// older messages are summarized, appended to the history file, and replaced
/// for the model by the summary, through the same state as automatic
/// summarization (see [`SUMMARIZATION_EVENT_KEY`]). A failing summary call
/// becomes an error answer and changes nothing.
///
/// [`create_deep_agent`](crate::create_deep_agent) does not add it; add it as
/// middleware. It works alongside the default summarization, whose state it
/// shares.
#[derive(Clone)]
pub struct SummarizationTool {
    summarization: Arc<Summarization>,
    system_prompt: Option<String>,
    tool: Arc<dyn AgentTool>,
}

impl SummarizationTool {
    /// The tool layer over `summarization`, without a system-prompt nudge.
    pub fn new(summarization: Summarization) -> Self {
        let summarization = Arc::new(summarization);
        let tool: Arc<dyn AgentTool> = Arc::new(CompactTool {
            summarization: Arc::clone(&summarization),
            definition: ToolDefinition {
                name: "compact_conversation".into(),
                description: COMPACT_DESCRIPTION.into(),
                parameters: json!({"properties": {}, "type": "object"}),
            },
        });
        Self { summarization, system_prompt: None, tool }
    }

    /// Adds `text` to the system prompt to nudge the model to call
    /// `compact_conversation`, after a blank line; `None` adds nothing.
    #[must_use]
    pub fn with_system_prompt(mut self, text: Option<String>) -> Self {
        self.system_prompt = text;
        self
    }

    /// The [`Summarization`] whose settings the tool uses.
    pub fn summarization(&self) -> &Summarization {
        &self.summarization
    }
}

/// Python's `create_summarization_tool_middleware(model, backend,
/// system_prompt=...)`: a [`SummarizationTool`] over
/// [`Summarization::new`]`(model, backend, None)`.
pub fn create_summarization_tool_middleware(
    model: Arc<dyn ChatModel>,
    backend: Arc<dyn Backend>,
    system_prompt: Option<String>,
) -> SummarizationTool {
    SummarizationTool::new(Summarization::new(model, backend, None))
        .with_system_prompt(system_prompt)
}

#[async_trait]
impl Middleware for SummarizationTool {
    fn name(&self) -> String {
        "SummarizationToolMiddleware".into()
    }

    fn hooks(&self) -> langchain::agents::middleware::Hooks {
        langchain::agents::middleware::Hooks::NONE
    }

    /// The same private fields as [`Summarization`]'s.
    fn state_schema(&self) -> Result<Option<StateSchema>> {
        self.summarization.state_schema()
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        Ok(vec![Arc::clone(&self.tool)])
    }

    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        if let Some(text) = &self.system_prompt {
            request.system_message =
                Some(append_to_system_message(request.system_message.as_ref(), text));
        }
        next.run(request).await
    }
}

struct CompactTool {
    summarization: Arc<Summarization>,
    definition: ToolDefinition,
}

impl CompactTool {
    /// Python's `_is_eligible_for_compaction`: any trigger clause whose
    /// thresholds are all at least half reached.
    fn eligible(&self, messages: &[Message]) -> bool {
        let summarization = &*self.summarization;
        // Python's `_compact_threshold`.
        let half = |value: f64| {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let half = (value * 0.5) as usize;
            half.max(1)
        };
        #[allow(clippy::cast_precision_loss)]
        let float = |value: usize| value as f64;
        summarization.trigger_clauses().iter().any(|clause| {
            if clause.messages.is_some_and(|count| messages.len() < half(float(count))) {
                return false;
            }
            if clause.tokens.is_some_and(|tokens| {
                !summarization.reported_tokens_reach(messages, half(float(tokens)))
            }) {
                return false;
            }
            if let Some(share) = clause.fraction {
                let Some(window) = summarization.window() else { return false };
                if !summarization.reported_tokens_reach(messages, half(float(window) * share)) {
                    return false;
                }
            }
            true
        })
    }
}

/// Python's `_nothing_to_compact`.
fn nothing_to_compact() -> ToolOutput {
    ToolOutput::from(
        "Nothing to compact yet \u{2014} conversation is within the token budget.".to_owned(),
    )
}

/// The name of the Python exception class an error stands for, for the
/// error answer.
fn python_type_name(error: &Error) -> &'static str {
    if let Some(kind) = error.model_error_kind() {
        return kind.python_name();
    }
    match error {
        Error::InvalidInput(_) | Error::Config(_) | Error::Template(_) => "ValueError",
        Error::Parse(_) => "OutputParserException",
        Error::StructuredOutputValidation { .. } => "StructuredOutputValidationError",
        Error::Tool(_) => "ToolException",
        Error::InvalidUpdate(_) => "InvalidUpdateError",
        _ => "Exception",
    }
}

/// Python's `_compact_error`.
fn compact_error(error: &Error) -> ToolOutput {
    ToolOutput::error(format!(
        "Compaction failed: an error occurred while generating the summary ({}: {error}). The \
         conversation has not been compacted \u{2014} no messages were summarized or removed.",
        python_type_name(error)
    ))
}

#[async_trait]
impl AgentTool for CompactTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    /// Python's `_run_compact`.
    async fn call(&self, _args: Value, runtime: ToolRuntime) -> Result<ToolOutput> {
        let summarization = &*self.summarization;
        let state = &runtime.state;
        let messages = &state.messages;
        let event = Summarization::event(state);
        let effective = apply_event(messages, event.as_ref());
        if !self.eligible(&effective) {
            return Ok(nothing_to_compact());
        }
        let cutoff = summarization.cutoff(&effective);
        if cutoff == 0 {
            return Ok(nothing_to_compact());
        }
        let (session, created) = resolve_session_id(state);
        let to_summarize = &effective[..cutoff];
        let (summary, mut update) = match summarization.summarize(to_summarize).await {
            Ok(done) => done,
            // The tool answers rather than fails, as in Python.
            Err(error) => return Ok(compact_error(&error)),
        };
        let run = Run { state, context: &runtime.context };
        let (file_path, written) =
            summarization.offload(to_summarize, &session, created, run).await;
        update.merge(written);
        // Python's `_build_compact_result`.
        let cutoff_index = state_cutoff(event.as_ref(), cutoff, messages);
        let new_event = SummarizationEvent {
            cutoff_index,
            cutoff_message_id: messages.get(cutoff_index).and_then(Message::id).map(str::to_owned),
            summary_message: summary_message(&summary, file_path.as_deref()),
            file_path,
            created_at_index: Some(messages.len()),
        };
        let update: AgentUpdate = update
            .set(SUMMARIZATION_EVENT_KEY, new_event)?
            .set(SUMMARIZATION_SESSION_ID_KEY, session)?;
        let text = format!(
            "Conversation compacted. Summarized {} messages into a concise summary.",
            to_summarize.len()
        );
        Ok(ToolOutput::from(text).with_update(update))
    }
}

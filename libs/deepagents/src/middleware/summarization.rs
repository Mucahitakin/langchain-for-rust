//! Keeping long conversations short without changing them, Python Deep
//! Agents' `SummarizationMiddleware`.

use std::fmt::Write;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use base64::Engine;
use langchain::agents::middleware::{ExtendedModelResponse, Middleware, ModelRequest, NextModel};
use langchain::agents::{AgentState, AgentUpdate, StateSchema};
use langchain::language_models::invoke_chat_model;
use langchain::messages::{ApproximateTokenOptions, count_tokens_approximately_with};
use langchain::tools::ToolDefinition;
use langchain::utils::{Jitter, RetryPolicy, default_retry_on};
use langchain::{AiMessage, ChatModel, ChatRequest, ContentBlock, Error, Message, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::memory::python_format;
use super::overflow_clip::clip_overflow_tail;
use super::{add_notification_metadata, notification_source};
use crate::VirtualPath;
use crate::backends::{Backend, Run, artifacts_path};

/// Where the last summary is kept in the state, Python's
/// `_summarization_event`.
pub const SUMMARIZATION_EVENT_KEY: &str = "_summarization_event";

/// Where the id naming the history file is kept, Python's
/// `_summarization_session_id`.
pub const SUMMARIZATION_SESSION_ID_KEY: &str = "_summarization_session_id";

/// LangChain's `DEFAULT_SUMMARY_PROMPT` with Deep Agents' note on media
/// references, Python's `DEEPAGENTS_DEFAULT_SUMMARY_PROMPT`. `{messages}` is
/// replaced by the messages, as with Python's `str.format`.
pub const DEFAULT_SUMMARY_PROMPT: &str = r#"<role>
Context Extraction Assistant
</role>

<primary_objective>
Your sole objective in this task is to extract the highest quality/most relevant context from the conversation history below.
</primary_objective>

<objective_information>
You're nearing the total number of input tokens you can accept, so you must extract the highest quality/most relevant pieces of information from your conversation history.
This context will then overwrite the conversation history presented below. Because of this, ensure the context you extract is only the most important information to continue working toward your overall goal.
</objective_information>

<instructions>
The conversation history below will be replaced with the context you extract in this step.
You want to ensure that you don't repeat any actions you've already completed, so the context you extract from the conversation history should be focused on the most important information to your overall goal.

You should structure your summary using the following sections. Each section acts as a checklist - you must populate it with relevant information or explicitly state "None" if there is nothing to report for that section:

## SESSION INTENT

What is the user's primary goal or request? What overall task are you trying to accomplish? This should be concise but complete enough to understand the purpose of the entire session.

## SUMMARY

Extract and record all of the most important context from the conversation history. Include important choices, conclusions, or strategies determined during this conversation. Include the reasoning behind key decisions. Document any rejected options and why they were not pursued.

## ARTIFACTS

What artifacts, files, or resources were created, modified, or accessed during this conversation? For file modifications, list specific file paths and briefly describe the changes made to each. This section prevents silent loss of artifact information.

## NEXT STEPS

What specific tasks remain to be completed to achieve the session intent? What should you do next?

</instructions>

The user will message you with the full message history from which you'll extract context to create a replacement. Carefully read through it all and think deeply about what information is most important to your overall goal and should be saved:

With all of this in mind, please carefully read over the entire conversation history, and extract the most important and relevant context to replace it so that you can free up space in the conversation history.
Respond ONLY with the extracted context. Do not include any additional information, or text before or after the extracted context.

<media_reference_information>
Conversation history may include XML media reference tags, for example:
<image url="/conversation_history/media/{{hash}}.png" />
These tags mean the original message included media that was preserved at the referenced backend path.
Treat the tag and path as part of the conversation context. Do not infer visual details that are not available from surrounding text.
When the media could be important for future context, preserve the media reference in your summary.
The model consuming the summary can call `read_file` on the referenced path if it needs to inspect the media.
</media_reference_information>

<messages>
Messages to summarize:
{messages}
</messages>"#;

pub use langchain::agents::middleware::{ContextSize, TriggerClause};

/// Counts the tokens of messages and of the tool definitions offered with
/// them, Python's `token_counter` given to Deep Agents' summarization. A
/// counter that does not count tools ignores the second argument; for the
/// counts Python makes without tools, it is empty.
pub type SummaryTokenCounter = Arc<dyn Fn(&[Message], &[ToolDefinition]) -> usize + Send + Sync>;

/// Writes the summary of messages instead of the model, Python's
/// `summarizer` given as a function or runnable: it gets the messages to
/// summarize and the summary prompt is not used. The text is trimmed.
pub type SummarizeFn =
    Arc<dyn Fn(Vec<Message>) -> Pin<Box<dyn Future<Output = Result<String>> + Send>> + Send + Sync>;

/// What writes summaries instead of the middleware's model.
#[derive(Clone)]
enum Summarizer {
    /// A chat model, prompted with the summary prompt.
    Model(Arc<dyn ChatModel>),
    /// A function of the messages.
    Function(SummarizeFn),
}

/// Python's `SummarizationDefaults`, what
/// [`summarization_defaults`] picks for a model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SummarizationDefaults {
    /// When to summarize.
    pub trigger: ContextSize,
    /// How much of the newest conversation stays as it is.
    pub keep: ContextSize,
    /// When old `write_file` and `edit_file` arguments are shortened.
    pub truncate_trigger: ContextSize,
    /// How much of the newest conversation keeps them.
    pub truncate_keep: ContextSize,
}

/// Python's `compute_summarization_defaults`: for a model whose
/// [profile](ChatModel::profile) has `max_input_tokens`, summarize at 85% of
/// it keeping 10%, and shorten arguments from the same; otherwise summarize
/// at 170,000 tokens keeping 6 messages, and shorten arguments from 20
/// messages keeping 20.
pub fn summarization_defaults(model: &dyn ChatModel) -> SummarizationDefaults {
    defaults(profile_window(model).is_some())
}

fn defaults(has_window: bool) -> SummarizationDefaults {
    if has_window {
        let (trigger, keep) = (ContextSize::Fraction(0.85), ContextSize::Fraction(0.10));
        SummarizationDefaults { trigger, keep, truncate_trigger: trigger, truncate_keep: keep }
    } else {
        SummarizationDefaults {
            trigger: ContextSize::Tokens(170_000),
            keep: ContextSize::Messages(6),
            truncate_trigger: ContextSize::Messages(20),
            truncate_keep: ContextSize::Messages(20),
        }
    }
}

/// The last summary, Python's `SummarizationEvent`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SummarizationEvent {
    /// Messages of the state before this index are replaced by the summary.
    pub cutoff_index: usize,
    /// Id of the message at `cutoff_index`, which finds the cut again when
    /// earlier messages were removed; `None` if it has no id, or for events
    /// made before it existed.
    #[serde(default)]
    pub cutoff_message_id: Option<String>,
    /// The user message with the summary.
    pub summary_message: Message,
    /// Where the replaced messages were saved, if they could be.
    pub file_path: Option<String>,
    /// Number of messages in the state when the summary was made.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at_index: Option<usize>,
}

/// A forced compaction planned by [`Summarization::plan_forced_compaction`],
/// Python's `_ForcedCompactionPlan` with its pending archive.
#[derive(Debug, Clone, PartialEq)]
pub struct ForcedCompaction {
    /// The summary.
    pub summary: String,
    /// The absolute index in the state where the summary's cut is.
    pub state_cutoff: usize,
    /// Id of the message at `state_cutoff`.
    pub cutoff_message_id: Option<String>,
    /// The messages to append to the history file.
    pub archive_messages: Vec<Message>,
    /// The id naming the history file.
    pub session_id: String,
    /// Whether `session_id` is new.
    pub created: bool,
}

/// Summarizes old messages once the conversation is long, like Python Deep
/// Agents' `SummarizationMiddleware` made by `create_summarization_middleware`.
///
/// The saved conversation is not changed: the summary and where it starts are
/// kept in the state under [`SUMMARIZATION_EVENT_KEY`], and each model call
/// gets the summary, a user message marked with
/// `additional_kwargs["lc_source"] = "summarization"`, followed by the newer
/// messages. The replaced messages are appended to
/// `/conversation_history/<session>.md` first, so the agent can read them
/// again; media inline in them is written to
/// `/conversation_history/media/<hash>.<ext>` and referred to by path. These
/// paths are below the backend's [artifacts root](Backend::artifacts_root).
/// Before that, long `write_file` and `edit_file` arguments of older messages
/// are shortened in what the model gets.
///
/// Tokens are estimated as LangChain's `count_tokens_approximately` does, at
/// 3.3 characters a token for Anthropic's models and 4 for others, scaled by
/// the usage the last reply reported; a token trigger is also met when that
/// reported usage reaches it. A summary prompt too long for the model is sent
/// once more with the middle of the conversation left out.
///
/// The decision is made around each model call, as in Python: tokens are
/// estimated for the system message, the tool definitions, and the messages,
/// and the new summary is saved together with the model's reply. A request
/// the provider refuses as too long for the context window is summarized and
/// sent once more, also when the thresholds were not reached; if it still
/// does not fit, the run fails with [`Error::ContextOverflow`] (Python's
/// `ContextOverflowError`), which is not retried. Before the retry, the tool results the request
/// ends with are shortened, the content of each but `read_file` results
/// moved to `/large_tool_results/<tool call id>` below the artifacts root.
#[derive(Clone)]
pub struct Summarization {
    model: Arc<dyn ChatModel>,
    backend: Arc<dyn Backend>,
    max_input_tokens: Option<usize>,
    /// Python's `_trigger_clauses`: all thresholds of a clause, any clause.
    triggers: Vec<TriggerClause>,
    keep: ContextSize,
    truncate_trigger: Option<ContextSize>,
    truncate_keep: ContextSize,
    max_arg_length: usize,
    truncation_text: String,
    summary_prompt: String,
    trim_tokens_to_summarize: Option<usize>,
    summarizer: Option<Summarizer>,
    summary_model: Option<Arc<dyn ChatModel>>,
    counter: Counter,
}

impl Summarization {
    /// Python's `create_summarization_middleware(model, backend)`: the
    /// settings of [`summarization_defaults`], no trimming of the history
    /// to summarize, and [`DEFAULT_SUMMARY_PROMPT`].
    ///
    /// `max_input_tokens` stands for the window of `model`; without it, the
    /// one of [`ChatModel::profile`] is used, as Python's
    /// `compute_summarization_defaults` does.
    pub fn new(
        model: Arc<dyn ChatModel>,
        backend: Arc<dyn Backend>,
        max_input_tokens: Option<usize>,
    ) -> Self {
        let max_input_tokens = max_input_tokens.or_else(|| profile_window(&*model));
        let counter = Counter::Approximate(TokenCounter::for_model(&*model));
        let defaults = defaults(max_input_tokens.is_some());
        Self {
            model,
            backend,
            max_input_tokens,
            triggers: vec![defaults.trigger.into()],
            keep: defaults.keep,
            truncate_trigger: Some(defaults.truncate_trigger),
            truncate_keep: defaults.truncate_keep,
            max_arg_length: 2000,
            truncation_text: "...(argument truncated)".into(),
            summary_prompt: DEFAULT_SUMMARY_PROMPT.into(),
            trim_tokens_to_summarize: None,
            summarizer: None,
            summary_model: None,
            counter,
        }
    }

    /// Sets when to summarize; `None` never does.
    #[must_use]
    pub fn with_trigger(mut self, trigger: Option<ContextSize>) -> Self {
        self.triggers = trigger.into_iter().map(TriggerClause::from).collect();
        self
    }

    /// Sets when to summarize, Python's `trigger` given as a list: when all
    /// thresholds of any clause are reached. No clauses never summarize.
    #[must_use]
    pub fn with_triggers(
        mut self,
        clauses: impl IntoIterator<Item = impl Into<TriggerClause>>,
    ) -> Self {
        self.triggers = clauses.into_iter().map(Into::into).collect();
        self
    }

    /// Sets how long old `write_file` and `edit_file` arguments may be before
    /// they are shortened (2,000 characters), and the text put after their
    /// first 20 characters (`...(argument truncated)`), Python's
    /// `max_length` and `truncation_text` of `truncate_args_settings`.
    #[must_use]
    pub fn with_truncation(mut self, max_length: usize, text: impl Into<String>) -> Self {
        self.max_arg_length = max_length;
        self.truncation_text = text.into();
        self
    }

    /// Sets the budget, in tokens, of the older history sent to be
    /// summarized, Python's `trim_tokens_to_summarize`: only its most recent
    /// messages within the budget are summarized. `None`, the default of
    /// Python's factory, summarizes all of it; Python's
    /// `SummarizationMiddleware` constructor defaults to 4,000.
    #[must_use]
    pub fn with_trim_tokens_to_summarize(mut self, tokens: Option<usize>) -> Self {
        self.trim_tokens_to_summarize = tokens;
        self
    }

    /// Writes summaries with another chat model, Python's `summarizer` given
    /// a model. It is prompted with the summary prompt; this middleware's
    /// model still gives the window and counts tokens.
    #[must_use]
    pub fn with_summarizer(mut self, model: Arc<dyn ChatModel>) -> Self {
        self.summarizer = Some(Summarizer::Model(model));
        self
    }

    /// Replaces the runnable summaries are asked of, Python's
    /// `_lc_helper._summary_model` slot (by default the summary model under
    /// `with_retry`): `model` is called once per request, owning its retries.
    #[must_use]
    pub fn with_summary_model(mut self, model: Arc<dyn ChatModel>) -> Self {
        self.summary_model = Some(model);
        self
    }

    /// Writes summaries with a function of the messages, Python's
    /// `summarizer` given a function or runnable; the summary prompt is not
    /// used.
    #[must_use]
    pub fn with_summarizer_fn<F, Fut>(mut self, summarize: F) -> Self
    where
        F: Fn(Vec<Message>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<String>> + Send + 'static,
    {
        let summarize: SummarizeFn = Arc::new(move |messages| Box::pin(summarize(messages)));
        self.summarizer = Some(Summarizer::Function(summarize));
        self
    }

    /// Counts tokens with `counter` instead of LangChain's approximation,
    /// Python's `token_counter`. It gets the system message and the messages
    /// of a request with its tool definitions, and is used without scaling
    /// by reported usage.
    #[must_use]
    pub fn with_token_counter(
        mut self,
        counter: impl Fn(&[Message], &[ToolDefinition]) -> usize + Send + Sync + 'static,
    ) -> Self {
        self.counter = Counter::Custom(Arc::new(counter));
        self
    }

    /// Sets how much of the newest conversation stays as it is.
    #[must_use]
    pub fn with_keep(mut self, keep: ContextSize) -> Self {
        self.keep = keep;
        self
    }

    /// Sets when long arguments are shortened, `None` for never, and how much
    /// of the newest conversation keeps them.
    #[must_use]
    pub fn with_truncate_args(mut self, trigger: Option<ContextSize>, keep: ContextSize) -> Self {
        self.truncate_trigger = trigger;
        self.truncate_keep = keep;
        self
    }

    /// Sets the prompt that asks for a summary. As with Python's
    /// `str.format`, `{messages}` is replaced and `{{` and `}}` stand for
    /// braces.
    #[must_use]
    pub fn with_summary_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.summary_prompt = prompt.into();
        self
    }

    /// Estimated tokens of a request, Python's `_count_tokens`: the system
    /// message, the messages, and the tool definitions, scaled by the usage
    /// the model reported.
    fn count(
        &self,
        messages: &[Message],
        system: Option<&Message>,
        tools: &[ToolDefinition],
    ) -> usize {
        let counted: Vec<Message> = system.into_iter().chain(messages).cloned().collect();
        self.counter.full(&counted, tools)
    }

    /// The window of the model called, Python's `request.model.profile`. A
    /// window given for this middleware's model stands for its profile.
    fn window_of(&self, model: &Arc<dyn ChatModel>) -> Option<usize> {
        if Arc::ptr_eq(model, &self.model) {
            self.max_input_tokens
        } else {
            profile_window(&**model)
        }
    }

    /// Python's `_input_budget`: the window less 5% and the requested output
    /// tokens; when those are the whole budget, a quarter of the window is
    /// kept for them instead.
    fn input_budget(&self, request: &ModelRequest) -> Option<usize> {
        let limit = self.window_of(&request.model)?;
        // Python reads `max_tokens`, `max_completion_tokens`, and
        // `max_output_tokens` from the request's model settings, here the
        // request's cap and its options for the model's provider. Python
        // falls back to the model's own settings, which Rust chat models do
        // not expose.
        let to_usize = |tokens: u64| usize::try_from(tokens).unwrap_or(usize::MAX);
        let settings = request.chat.provider_options.get(request.model.provider());
        let output = ["max_tokens", "max_completion_tokens", "max_output_tokens"]
            .iter()
            .filter_map(|key| settings?.get(*key)?.as_u64())
            .map(to_usize)
            .chain(request.chat.max_tokens.map(|tokens| to_usize(u64::from(tokens))))
            .max()
            .unwrap_or(0);
        // Truncated like Python's `int(...)`.
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let headroom = (limit as f64 * 0.95) as usize;
        let reserved = if output < headroom { output } else { output.min(limit / 4) };
        Some(headroom.saturating_sub(reserved))
    }

    /// Python's `_over_budget`.
    fn over_budget(&self, request: &ModelRequest, total: Option<usize>) -> bool {
        let Some(budget) = self.input_budget(request) else { return false };
        let total = total.unwrap_or_else(|| {
            self.count(&request.chat.messages, request.system_message.as_ref(), &request.chat.tools)
        });
        total > budget
    }

    /// Python's `_call_with_budget`: checks the whole request against the
    /// input budget and allows one smaller retry after the provider refused
    /// it as too long. When the request is over the budget or was refused,
    /// the tool results it ends with are shrunk first (Python's
    /// `_clip_overflow_tail`). `rejected` is the token count of a request
    /// the provider already refused, if this one was made smaller from it.
    /// Returns the reply, the shrunk tool results to save in the state, and
    /// the state change of writing their content to files.
    async fn call_with_budget(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
        mut error: Option<Error>,
        mut rejected: Option<usize>,
    ) -> Result<(AiMessage, Vec<Message>, AgentUpdate)> {
        let state = Arc::clone(&request.state);
        let context = request.context.clone();
        let mut files = AgentUpdate::default();
        loop {
            let original = rejected.unwrap_or_else(|| {
                self.count(
                    &request.chat.messages,
                    request.system_message.as_ref(),
                    &request.chat.tools,
                )
            });
            let mut replacements = Vec::new();
            if error.is_some() || self.over_budget(&request, None) {
                let run = Run { state: &state, context: &context };
                let (messages, replaced, written) =
                    clip_overflow_tail(&request.chat.messages, &*self.backend, run).await;
                request.chat.messages = messages;
                replacements = replaced;
                files.merge(written);
                // Python's `_check_reduction`: never send again a request
                // that is not smaller, nor one known to be too large.
                let count = self.count(
                    &request.chat.messages,
                    request.system_message.as_ref(),
                    &request.chat.tools,
                );
                if count >= original
                    && let Some(error) = error.take()
                {
                    return Err(recovery_exhausted(error));
                }
                if self.input_budget(&request).is_some_and(|budget| count > budget) {
                    return Err(context_overflow(
                        "Context remains above the input budget after compaction; reduce input, \
                         tools, or configured output tokens.",
                    ));
                }
            }
            match next.run(request.clone()).await {
                Ok(reply) => return Ok((reply, replacements, files)),
                Err(failure) if !is_context_overflow(&failure) => return Err(failure),
                Err(failure) if error.is_some() || !replacements.is_empty() => {
                    return Err(recovery_exhausted(failure));
                }
                Err(failure) => {
                    rejected = None;
                    error = Some(failure);
                }
            }
        }
    }

    /// The last summary of a conversation, if there is one.
    pub fn event(state: &AgentState) -> Option<SummarizationEvent> {
        let value = state.data.get(SUMMARIZATION_EVENT_KEY)?;
        serde_json::from_value(value.clone()).ok()
    }

    fn threshold(&self, size: ContextSize) -> Option<usize> {
        match size {
            ContextSize::Fraction(share) => {
                // Truncated like Python's `int(...)`.
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let tokens = (self.max_input_tokens? as f64 * share) as usize;
                Some(tokens.max(1))
            }
            ContextSize::Tokens(tokens) => Some(tokens),
            ContextSize::Messages(_) => None,
        }
    }

    /// Python's `_should_summarize`: whether all thresholds of any trigger
    /// clause are reached; a token or fraction threshold is also reached when
    /// the last reply reports at least as many tokens.
    fn should_summarize(&self, messages: &[Message], total: usize) -> bool {
        self.triggers.iter().any(|clause| {
            if clause.messages.is_some_and(|count| messages.len() < count) {
                return false;
            }
            if let Some(tokens) = clause.tokens
                && total < tokens
                && !self.reported_tokens_reach(messages, tokens)
            {
                return false;
            }
            if let Some(share) = clause.fraction {
                let Some(threshold) = self.threshold(ContextSize::Fraction(share)) else {
                    return false;
                };
                if total < threshold && !self.reported_tokens_reach(messages, threshold) {
                    return false;
                }
            }
            true
        })
    }

    /// The trigger clauses, Python's `_trigger_clauses`.
    pub(crate) fn trigger_clauses(&self) -> &[TriggerClause] {
        &self.triggers
    }

    /// The window of this middleware's model, Python's `_get_profile_limits`.
    pub(crate) fn window(&self) -> Option<usize> {
        self.max_input_tokens
    }

    /// Python's `_should_summarize_based_on_reported_tokens`: the total tokens
    /// the last reply reports reach `threshold`, and the reply came from the
    /// provider of this middleware's model.
    pub(crate) fn reported_tokens_reach(&self, messages: &[Message], threshold: usize) -> bool {
        let Some(reply) = messages.iter().rev().find_map(|message| match message {
            Message::Ai(reply) => Some(reply),
            _ => None,
        }) else {
            return false;
        };
        let Some(usage) = &reply.usage else { return false };
        let reported = usage.total();
        let provider = reply.response_metadata.get("model_provider").and_then(Value::as_str);
        reported != 0
            && u64::try_from(threshold).is_ok_and(|threshold| reported >= threshold)
            && provider.is_some_and(|provider| {
                !provider.is_empty() && provider_matches(provider, self.model.provider())
            })
    }

    /// Python's `_determine_cutoff_index`.
    pub(crate) fn cutoff(&self, messages: &[Message]) -> usize {
        match self.keep {
            ContextSize::Messages(count) => safe_cutoff(messages, count),
            size => match self.threshold(size) {
                Some(target) => token_cutoff(messages, target.max(1), &self.counter),
                None => safe_cutoff(messages, 20),
            },
        }
    }

    /// Python's `_truncate_args`: shortens long `write_file` and `edit_file`
    /// arguments before the kept part. Returns whether anything changed.
    fn truncate_args(&self, messages: &mut [Message], total: usize) -> bool {
        let triggered = match self.truncate_trigger {
            None => false,
            Some(ContextSize::Messages(count)) => messages.len() >= count,
            Some(size) => self.threshold(size).is_some_and(|threshold| total >= threshold),
        };
        if !triggered {
            return false;
        }
        let cutoff = match self.truncate_keep {
            ContextSize::Messages(count) => messages.len().saturating_sub(count),
            size => match self.threshold(size) {
                None => messages.len().saturating_sub(20),
                Some(target) => {
                    let target = target.max(1);
                    let mut kept = 0;
                    let mut cutoff = 0;
                    for (index, message) in messages.iter().enumerate().rev() {
                        let tokens = self.counter.partial(std::slice::from_ref(message));
                        if kept + tokens > target {
                            cutoff = index + 1;
                            break;
                        }
                        kept += tokens;
                    }
                    cutoff
                }
            },
        };
        let mut changed = false;
        for message in &mut messages[..cutoff] {
            let Message::Ai(reply) = message else { continue };
            for block in &mut reply.content {
                let ContentBlock::ToolCall(call) = block else { continue };
                if !matches!(call.name.as_str(), "write_file" | "edit_file") {
                    continue;
                }
                let Value::Object(args) = &mut call.args else { continue };
                for value in args.values_mut() {
                    if let Value::String(text) = value
                        && text.chars().count() > self.max_arg_length
                    {
                        let head: String = text.chars().take(20).collect();
                        *text = format!("{head}{}", self.truncation_text);
                        changed = true;
                    }
                }
            }
        }
        changed
    }

    /// Appends the replaced messages to the history file below the backend's
    /// artifacts root, Python's `_offload_to_backend`. Returns the path, or
    /// `None` if it failed.
    pub(crate) async fn offload(
        &self,
        messages: &[Message],
        session: &str,
        created: bool,
        run: Run<'_>,
    ) -> (Option<String>, AgentUpdate) {
        let path = artifacts_path(&*self.backend, &format!("conversation_history/{session}.md"));
        let Ok(file) = VirtualPath::parse(&path) else { return (None, AgentUpdate::default()) };
        // Python's `_filter_summary_messages`: earlier summaries are not
        // saved again.
        let kept: Vec<Message> =
            messages.iter().filter(|message| !is_summary_message(message)).cloned().collect();
        let section = format!("## Summarized at {}\n\n{}\n\n", utc_now(), buffer_xml(&kept));
        let existing = if created {
            String::new()
        } else {
            self.backend.read(&file, run).await.ok().flatten().unwrap_or_default()
        };
        match self.backend.write(&file, existing + &section, true, run).await {
            Ok(update) => (Some(path), update),
            Err(_) => (None, AgentUpdate::default()),
        }
    }

    /// Python's `_create_summary`: the history, trimmed to
    /// [`trim_tokens_to_summarize`](Self::with_trim_tokens_to_summarize),
    /// summarized by the summarizer or the model with the summary prompt.
    /// When the summary prompt is too long for the model, it is sent once
    /// more with the middle of the conversation cut out (Python's
    /// `_overflow_retry_prompt`).
    pub(crate) async fn summarize(&self, messages: &[Message]) -> Result<(String, AgentUpdate)> {
        if messages.is_empty() {
            return Ok(("No previous conversation history.".into(), AgentUpdate::default()));
        }
        let trimmed = match self.trim_tokens_to_summarize {
            Some(max) => trim_last(messages, max, &|m: &[Message]| self.counter.scaled(m)),
            None => messages.to_vec(),
        };
        if trimmed.is_empty() {
            return Ok((
                "Previous conversation was too long to summarize.".into(),
                AgentUpdate::default(),
            ));
        }
        let model = match &self.summarizer {
            Some(Summarizer::Function(summarize)) => {
                // Python's `_check_summary`.
                let summary = summarize(trimmed).await?;
                return Ok((summary.trim().to_owned(), AgentUpdate::default()));
            }
            Some(Summarizer::Model(model)) => model,
            None => &self.model,
        };
        let formatted = buffer_xml(&trimmed);
        let prompt = python_format(&self.summary_prompt, "{messages}", &formatted)?;
        let mut update = AgentUpdate::default();
        let slot = self.summary_model.as_deref();
        let reply = match ask(&**model, slot, prompt.trim_end(), &mut update).await {
            Ok(reply) => reply,
            Err(error) if error.is_context_overflow() => {
                let Some(retry) = self.overflow_retry_prompt(&formatted)? else {
                    return Err(error);
                };
                ask(&**model, slot, &retry, &mut update).await?
            }
            Err(error) => return Err(error),
        };
        Ok((reply.text().trim().to_owned(), update))
    }

    /// The messages the model gets for `state`: the last summary followed
    /// by the newer messages, Python's `_apply_event_to_messages` over the
    /// anchored event.
    pub fn effective_messages(state: &AgentState) -> Vec<Message> {
        apply_event(&state.messages, Self::event(state).as_ref())
    }

    /// Where the last summary of `state` cut its messages (`0` without
    /// one), Python's `_event_cutoff` of the anchored event.
    pub fn event_cutoff(state: &AgentState) -> usize {
        Self::event(state).map_or(0, |event| resolve_cutoff(&state.messages, &event))
    }

    /// Python's `CLICompactionMiddleware._aplan_forced_compaction_update`:
    /// summarizes what a forced compaction of `state` replaces, without
    /// writing its archive; with `handoff`, every message. `None` when
    /// nothing can be compacted, including when only the previous summary
    /// would be summarized again.
    ///
    /// # Errors
    ///
    /// When `state` has no messages, or the summary fails.
    pub async fn plan_forced_compaction(
        &self,
        state: &AgentState,
        handoff: bool,
    ) -> Result<Option<ForcedCompaction>> {
        let messages = &state.messages;
        if messages.is_empty() {
            return Err(Error::InvalidInput(
                "Offload compaction requires checkpointed conversation messages.".into(),
            ));
        }
        let event = Self::event(state);
        let effective = apply_event(messages, event.as_ref());
        let cutoff = if handoff { effective.len() } else { self.cutoff(&effective) };
        if cutoff == 0 {
            return Ok(None);
        }
        let state_cutoff = state_cutoff(event.as_ref(), cutoff, messages);
        if state_cutoff <= Self::event_cutoff(state) {
            return Ok(None);
        }
        let to_summarize = effective[..cutoff].to_vec();
        let (summary, _) = self.summarize(&to_summarize).await?;
        let (session_id, created) = if handoff {
            (langchain::utils::uuid4().replace('-', ""), true)
        } else {
            resolve_session_id(state)
        };
        Ok(Some(ForcedCompaction {
            summary,
            state_cutoff,
            cutoff_message_id: messages.get(state_cutoff).and_then(Message::id).map(str::to_owned),
            archive_messages: if handoff { messages.clone() } else { to_summarize },
            session_id,
            created,
        }))
    }

    /// Appends `messages` to the history file of `session` below the
    /// backend's artifacts root (`created`: the file is new), Python's
    /// `_aoffload_to_backend`. Returns the path, or `None` if it failed.
    pub async fn write_history(
        &self,
        messages: &[Message],
        session: &str,
        created: bool,
        run: Run<'_>,
    ) -> (Option<String>, AgentUpdate) {
        self.offload(messages, session, created, run).await
    }

    /// The summary event of a forced compaction whose archive is at
    /// `file_path`, Python's `_forced_compaction_update`.
    pub fn forced_compaction_event(
        plan: &ForcedCompaction,
        file_path: Option<String>,
    ) -> SummarizationEvent {
        SummarizationEvent {
            cutoff_index: plan.state_cutoff,
            cutoff_message_id: plan.cutoff_message_id.clone(),
            summary_message: summary_message(&plan.summary, file_path.as_deref()),
            file_path,
            created_at_index: None,
        }
    }

    /// LangChain's `_overflow_retry_prompt`: the summary prompt with only the
    /// start (a quarter) and the end of the formatted conversation, within
    /// half of its tokens and 40% of the summary model's window when that is
    /// known. `None` if nothing fits.
    fn overflow_retry_prompt(&self, formatted: &str) -> Result<Option<String>> {
        let tokens = self.counter.partial(&[Message::human(formatted)]);
        let mut budget = tokens / 2;
        let window = match &self.summarizer {
            Some(Summarizer::Model(model)) => profile_window(&**model),
            _ => self.max_input_tokens,
        };
        if let Some(window) = window {
            // 40% rather than half absorbs up to 1.25x usage-metadata scaling.
            budget = budget.min(window.saturating_mul(2) / 5);
        }
        let chars: Vec<char> = formatted.chars().collect();
        let keep = chars.len().saturating_mul(budget) / tokens.max(1);
        if keep == 0 {
            return Ok(None);
        }
        let head = keep / 4;
        let tail = keep - head;
        let start: String = chars[..head.min(chars.len())].iter().collect();
        let end: String = chars[chars.len().saturating_sub(tail)..].iter().collect();
        let truncated = format!("{start}\n\n[... middle of conversation omitted ...]\n\n{end}");
        let prompt = python_format(&self.summary_prompt, "{messages}", &truncated)?;
        Ok(Some(prompt.trim_end().to_owned()))
    }

    /// Python's `_offload_inline_media`: media inline in `messages`, as
    /// base64 or a `data:` URL, is written once per content to
    /// `<artifacts root>/conversation_history/media/<sha256[:16]>.<ext>` and
    /// replaced by a reference to that file, so neither the history file nor
    /// the summary prompt loses it. Media that could not be decoded or
    /// written becomes a `<image error="failed_to_offload" />` placeholder.
    /// Returns the messages and the state change of the writes.
    async fn offload_inline_media(
        &self,
        messages: &[Message],
        run: Run<'_>,
    ) -> (Vec<Message>, AgentUpdate) {
        let mut update = AgentUpdate::default();
        let mut paths: std::collections::HashMap<String, String> = std::collections::HashMap::new();
        let mut failed: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut inline = false;
        for message in messages {
            for block in message_blocks(message) {
                let Some(url) = data_url(block) else { continue };
                inline = true;
                let Some(decoded) = decode_data_url(&url) else { continue };
                if paths.contains_key(&decoded.key) || failed.contains(&decoded.key) {
                    continue;
                }
                let name = format!("conversation_history/media/{}.{}", decoded.key, decoded.ext);
                let path = artifacts_path(&*self.backend, &name);
                let written = match VirtualPath::parse(&path) {
                    Ok(file) => self.backend.write_bytes(&file, decoded.raw, true, run).await,
                    Err(error) => Err(error),
                };
                match written {
                    Ok(change) => {
                        update.merge(change);
                        paths.insert(decoded.key, path);
                    }
                    Err(_) => {
                        failed.insert(decoded.key);
                    }
                }
            }
        }
        if !inline {
            return (messages.to_vec(), update);
        }
        (messages.iter().map(|message| rewrite_data_urls(message, &paths)).collect(), update)
    }
}

/// One call of the summary model with the summary prompt, counted in
/// `update`: Python's `model.with_retry(retry_if_exception_type=default_retry_on)`,
/// three attempts in all, waiting as tenacity's
/// `wait_exponential_jitter(initial=1, exp_base=2, jitter=1)` does.
/// With `slot` (Python's replaced `_summary_model`), one call of it instead.
async fn ask(
    model: &dyn ChatModel,
    slot: Option<&dyn ChatModel>,
    prompt: &str,
    update: &mut AgentUpdate,
) -> Result<AiMessage> {
    let request = ChatRequest::new(vec![Message::human(prompt)]);
    if let Some(slot) = slot {
        let reply = invoke_chat_model(slot, &request).await?;
        update.work.model_calls += 1;
        if let Some(usage) = &reply.usage {
            update.work.usage.accumulate(usage);
        }
        return Ok(reply);
    }
    let policy = RetryPolicy::agent_middleware()
        .with_max_retries(2)
        .with_base_delay(std::time::Duration::from_secs(1))
        .with_backoff_factor(2.0)
        .with_max_delay(std::time::Duration::MAX)
        .with_jitter(Jitter::Additive(std::time::Duration::from_secs(1)));
    let reply = policy.run_if(default_retry_on, || invoke_chat_model(model, &request)).await?;
    update.work.model_calls += 1;
    if let Some(usage) = &reply.usage {
        update.work.usage.accumulate(usage);
    }
    Ok(reply)
}

/// LangChain's `trim_messages(messages, max_tokens=..., token_counter=...,
/// start_on="human", strategy="last", allow_partial=True,
/// include_system=True)`, as its summarization middleware trims the history
/// to summarize.
fn trim_last(
    messages: &[Message],
    max_tokens: usize,
    count: &dyn Fn(&[Message]) -> usize,
) -> Vec<Message> {
    let (system, rest) = match messages.split_first() {
        Some((first @ Message::System { .. }, rest)) => (Some(first.clone()), rest),
        _ => (None, messages),
    };
    let remaining = match &system {
        Some(system) => max_tokens.saturating_sub(count(std::slice::from_ref(system))),
        None => max_tokens,
    };
    let mut reversed: Vec<Message> = rest.iter().rev().cloned().collect();
    let is_human = |message: &Message| matches!(message, Message::Human { .. });
    let mut result = if count(&reversed) <= remaining {
        while reversed.last().is_some_and(|m| !is_human(m)) {
            reversed.pop();
        }
        reversed
    } else {
        let (mut left, mut right) = (0, reversed.len());
        for _ in 0..usize::BITS - reversed.len().leading_zeros() {
            if left >= right {
                break;
            }
            let mid = (left + right).div_ceil(2);
            if count(&reversed[..mid]) <= remaining {
                left = mid;
            } else {
                right = mid - 1;
            }
        }
        let mut index = left;
        if index < reversed.len()
            && let Some(partial) =
                last_lines(&reversed[..index], &reversed[index], remaining, count)
        {
            reversed.truncate(index);
            reversed.push(partial);
            index += 1;
        }
        while index > 0 && !is_human(&reversed[index - 1]) {
            index -= 1;
        }
        reversed.truncate(index);
        reversed
    };
    result.reverse();
    if let Some(system) = system {
        result.insert(0, system);
    }
    result
}

/// The message cut to as many of its last lines as fit after `before`, if
/// any do: LangChain's partial message with `partial_strategy="last"`.
fn last_lines(
    before: &[Message],
    message: &Message,
    max_tokens: usize,
    count: &dyn Fn(&[Message]) -> usize,
) -> Option<Message> {
    let first_text = |blocks: &[ContentBlock]| {
        blocks.iter().find_map(|block| match block {
            ContentBlock::Text { text, .. } => Some(text.clone()),
            _ => None,
        })
    };
    let text = match message {
        Message::System { content, .. } => content.clone(),
        Message::Human { content, .. } => first_text(content)?,
        Message::Ai(reply) => first_text(&reply.content)?,
        Message::Tool(result) => first_text(&result.blocks())?,
        Message::Remove(_) => return None,
    };
    if text.is_empty() {
        return None;
    }
    // Python's default text splitter: lines, each with its line break.
    let mut splits: Vec<String> = Vec::new();
    let mut lines = text.split('\n').peekable();
    while let Some(line) = lines.next() {
        splits.push(if lines.peek().is_some() { format!("{line}\n") } else { line.to_owned() });
    }
    splits.reverse();
    let base = count(before);
    let with = |taken: usize| {
        let mut kept: Vec<&str> = splits[..taken].iter().map(String::as_str).collect();
        kept.reverse();
        replace_text(message, kept.concat())
    };
    let (mut left, mut right) = (0, splits.len());
    for _ in 0..usize::BITS - splits.len().leading_zeros() {
        if left >= right {
            break;
        }
        let mid = (left + right).div_ceil(2);
        if base + count(std::slice::from_ref(&with(mid))) <= max_tokens {
            left = mid;
        } else {
            right = mid - 1;
        }
    }
    (left > 0).then(|| with(left))
}

/// The message with `text` as its text, keeping the tool calls of a reply.
fn replace_text(message: &Message, text: String) -> Message {
    let mut message = message.clone();
    match &mut message {
        Message::System { content, .. } => *content = text,
        Message::Human { content, .. } => *content = vec![ContentBlock::text(text)],
        Message::Ai(reply) => {
            let calls = reply.content.iter().filter(|b| matches!(b, ContentBlock::ToolCall(_)));
            let mut content = vec![ContentBlock::text(text)];
            content.extend(calls.cloned());
            reply.content = content;
        }
        Message::Tool(result) => {
            result.content_blocks.clear();
            result.content = text;
        }
        Message::Remove(_) => {}
    }
    message
}

/// Python's `_OFFLOAD_FAILED_PLACEHOLDER`.
const OFFLOAD_FAILED_PLACEHOLDER: &str = "<image error=\"failed_to_offload\" />";

/// The content blocks of a message, LangChain's `content_blocks`.
fn message_blocks(message: &Message) -> &[ContentBlock] {
    match message {
        Message::System { content_blocks, .. } => content_blocks,
        Message::Human { content, .. } => content,
        Message::Ai(reply) => &reply.content,
        Message::Tool(result) => &result.content_blocks,
        Message::Remove(_) => &[],
    }
}

/// The inline data of a media block as a `data:` URL, Python's
/// `_extract_data_url`: its base64, or a `data:` URL it points at.
fn data_url(block: &ContentBlock) -> Option<String> {
    let data = match block {
        ContentBlock::Image(data)
        | ContentBlock::Audio(data)
        | ContentBlock::Video(data)
        | ContentBlock::File(data) => data,
        ContentBlock::PlainText(plain) => &plain.data,
        _ => return None,
    };
    if let Some(base64) = data.base64.as_deref().filter(|base64| !base64.is_empty()) {
        let mime = data.mime_type.as_deref().filter(|mime| !mime.is_empty());
        let mime = mime.unwrap_or("application/octet-stream");
        return Some(format!("data:{mime};base64,{base64}"));
    }
    data.url.as_deref().filter(|url| url.starts_with("data:")).map(str::to_owned)
}

/// Decoded inline media.
struct Decoded {
    raw: Vec<u8>,
    ext: String,
    mime: String,
    /// The first 16 hex digits of the SHA-256 of `raw`.
    key: String,
}

/// Python's `_decode_data_url`: base64 or percent-encoded content, the
/// extension `mimetypes.guess_extension` gives its MIME type (`bin`
/// without one), and its MIME type.
fn decode_data_url(url: &str) -> Option<Decoded> {
    let (header, payload) = url.split_once(',')?;
    let mime = match header.split_once(':') {
        Some((_, rest)) => rest.split(';').next().unwrap_or_default().to_owned(),
        None => "application/octet-stream".to_owned(),
    };
    let base64 = header.to_lowercase().split(';').any(|part| part == "base64");
    let raw = if base64 {
        // Python's `b64decode` skips characters outside the alphabet and
        // ignores leftover bits, but needs the padding.
        let clean: String = payload
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '='))
            .collect();
        let config =
            base64::engine::GeneralPurposeConfig::new().with_decode_allow_trailing_bits(true);
        base64::engine::GeneralPurpose::new(&base64::alphabet::STANDARD, config)
            .decode(clean)
            .ok()?
    } else {
        percent_decode(payload)
    };
    let ext = guess_extension(&mime).unwrap_or("bin").to_owned();
    let digest = Sha256::digest(&raw);
    let key: String = digest.iter().take(8).map(|byte| format!("{byte:02x}")).collect();
    Some(Decoded { raw, ext, mime, key })
}

/// Python's `urllib.parse.unquote_to_bytes`.
fn percent_decode(text: &str) -> Vec<u8> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while let Some(&byte) = bytes.get(index) {
        let hex = bytes.get(index + 1..index + 3).and_then(|pair| {
            let pair = std::str::from_utf8(pair).ok()?;
            u8::from_str_radix(pair, 16).ok()
        });
        match (byte, hex) {
            (b'%', Some(value)) => {
                out.push(value);
                index += 3;
            }
            _ => {
                out.push(byte);
                index += 1;
            }
        }
    }
    out
}

/// Python's `mimetypes.guess_extension`, without the dot, for common media.
fn guess_extension(mime: &str) -> Option<&'static str> {
    Some(match mime.to_ascii_lowercase().as_str() {
        "image/png" => "png",
        "image/jpeg" => "jpg",
        "image/gif" => "gif",
        "image/webp" => "webp",
        "image/svg+xml" => "svg",
        "image/bmp" => "bmp",
        "image/tiff" => "tiff",
        "image/x-icon" | "image/vnd.microsoft.icon" => "ico",
        "image/avif" => "avif",
        "image/heic" => "heic",
        "audio/mpeg" => "mp3",
        "audio/wav" | "audio/x-wav" => "wav",
        "audio/ogg" => "ogg",
        "audio/aac" => "aac",
        "audio/flac" => "flac",
        "audio/webm" => "weba",
        "video/mp4" => "mp4",
        "video/mpeg" => "mpeg",
        "video/quicktime" => "mov",
        "video/webm" => "webm",
        "application/pdf" => "pdf",
        "application/json" => "json",
        "application/zip" => "zip",
        "text/plain" => "txt",
        "text/html" => "html",
        "text/csv" => "csv",
        "text/markdown" => "md",
        _ => return None,
    })
}

/// Python's `_media_reference_block`: an image, audio, or video block with
/// the path as its URL; a text tag for other files.
fn media_reference(path: &str, mime: &str) -> ContentBlock {
    let data = langchain::messages::DataContent::from_url(path);
    match mime.split('/').next().unwrap_or_default() {
        "image" => ContentBlock::Image(data),
        "audio" => ContentBlock::Audio(data),
        "video" => ContentBlock::Video(data),
        _ => ContentBlock::text(format!("<file url=\"{path}\" />")),
    }
}

/// Python's `_rewrite_data_url_blocks` for one message.
fn rewrite_data_urls(
    message: &Message,
    paths: &std::collections::HashMap<String, String>,
) -> Message {
    if !message_blocks(message).iter().any(|block| data_url(block).is_some()) {
        return message.clone();
    }
    let rewrite = |blocks: &mut Vec<ContentBlock>| {
        for block in blocks.iter_mut() {
            let Some(url) = data_url(block) else { continue };
            let decoded = decode_data_url(&url);
            *block = match decoded.and_then(|d| Some((paths.get(&d.key)?, d.mime))) {
                Some((path, mime)) => media_reference(path, &mime),
                None => ContentBlock::text(OFFLOAD_FAILED_PLACEHOLDER),
            };
        }
    };
    let mut message = message.clone();
    match &mut message {
        Message::System { content_blocks, .. } => rewrite(content_blocks),
        Message::Human { content, .. } => rewrite(content),
        Message::Ai(reply) => rewrite(&mut reply.content),
        Message::Tool(result) => rewrite(&mut result.content_blocks),
        Message::Remove(_) => {}
    }
    message
}

/// Python's `_is_summary_message`: a user message a summary made.
fn is_summary_message(message: &Message) -> bool {
    matches!(message, Message::Human { .. })
        && notification_source(message) == Some("summarization")
}

/// Python's `_build_new_messages_with_path`, marked as the summary with
/// `add_notification_metadata(..., source="summarization")`.
pub(crate) fn summary_message(summary: &str, file_path: Option<&str>) -> Message {
    let message = Message::human(match file_path {
        Some(path) => format!(
            "You are in the middle of a conversation that has been summarized.\n\nThe full \
             conversation history has been saved to {path} should you need to refer back to it \
             for details.\n\nA condensed summary follows:\n\n<summary>\n{summary}\n</summary>"
        ),
        None => format!("Here is a summary of the conversation to date:\n\n{summary}"),
    });
    add_notification_metadata(message, "summarization", None)
}

/// Python's `_resolve_session_id`: the id naming the history file kept in
/// the state, or a new one (`session_<uuid4 hex>`), and whether it is new.
pub(crate) fn resolve_session_id(state: &AgentState) -> (String, bool) {
    let existing = state.data.get(SUMMARIZATION_SESSION_ID_KEY).and_then(Value::as_str);
    match existing.filter(|id| !id.is_empty()) {
        Some(id) => (id.to_owned(), false),
        None => (format!("session_{}", langchain::utils::uuid4().replace('-', "")), true),
    }
}

/// Python's `_compute_state_cutoff`: the index in the state of a cut made
/// in the messages the model got, which begin with the previous summary.
pub(crate) fn state_cutoff(
    previous: Option<&SummarizationEvent>,
    cutoff: usize,
    messages: &[Message],
) -> usize {
    match previous {
        None => cutoff,
        Some(event) => (resolve_cutoff(messages, event) + cutoff).saturating_sub(1),
    }
}

/// Python's `_resolve_cutoff_index`: the index of the event's cut, found by
/// the id of its message while that is still there.
fn resolve_cutoff(messages: &[Message], event: &SummarizationEvent) -> usize {
    if let Some(id) = event.cutoff_message_id.as_deref().filter(|id| !id.is_empty())
        && let Some(index) = messages.iter().position(|message| message.id() == Some(id))
    {
        return index;
    }
    event.cutoff_index
}

/// The messages the model gets, Python's `_apply_event_to_messages`.
pub(crate) fn apply_event(
    messages: &[Message],
    event: Option<&SummarizationEvent>,
) -> Vec<Message> {
    let Some(event) = event else { return messages.to_vec() };
    let cutoff = resolve_cutoff(messages, event);
    if cutoff > messages.len() {
        return vec![event.summary_message.clone()];
    }
    // Moved with the cut when earlier messages were removed.
    let kept_from = match event.created_at_index {
        Some(index) => (index + cutoff).saturating_sub(event.cutoff_index),
        None => cutoff,
    };
    let mut result = Vec::with_capacity(messages.len() - cutoff + 1);
    result.push(event.summary_message.clone());
    for (index, message) in messages.iter().enumerate().skip(cutoff) {
        result.push(if index < kept_from {
            drop_bound_reasoning(message)
        } else {
            message.clone()
        });
    }
    result
}

/// Leaves out Claude's reasoning, which is bound to the conversation before
/// it; Python's `_drop_bound_reasoning` with `_bound_reasoning_types`.
///
/// Only Claude binds reasoning: replies from `anthropic`, and from Bedrock
/// (`bedrock`, `bedrock_converse`) when the model name names Claude or
/// Anthropic, lose all reasoning; replies of other providers keep theirs.
/// Replies without a `model_provider` lose the native reasoning blocks
/// (`thinking`, `redacted_thinking`, `reasoning_content`), which in Rust are
/// [`ContentBlock::Reasoning`] blocks and raw blocks of those types, but not
/// raw standard `reasoning` blocks.
fn drop_bound_reasoning(message: &Message) -> Message {
    const NATIVE: [&str; 3] = ["thinking", "redacted_thinking", "reasoning_content"];
    let Message::Ai(reply) = message else { return message.clone() };
    let provider = reply.response_metadata.get("model_provider").and_then(Value::as_str);
    let all = match provider {
        None => false,
        Some("anthropic") => true,
        Some("bedrock" | "bedrock_converse") => {
            let model = reply.response_metadata.get("model_name");
            let model = match model {
                Some(Value::String(name)) => name.to_lowercase(),
                Some(other) => other.to_string().to_lowercase(),
                None => String::new(),
            };
            model.contains("claude") || model.contains("anthropic")
        }
        Some(_) => return message.clone(),
    };
    if provider.is_some() && !all {
        return message.clone();
    }
    let bound = |data: &Value| {
        data.get("type")
            .and_then(Value::as_str)
            .is_some_and(|kind| NATIVE.contains(&kind) || (all && kind == "reasoning"))
    };
    let mut message = message.clone();
    if let Message::Ai(reply) = &mut message {
        reply.content.retain(|block| match block {
            ContentBlock::Reasoning(_) => false,
            ContentBlock::NonStandard { value, .. } => !bound(value),
            ContentBlock::Provider { data, .. } => !bound(data),
            _ => true,
        });
    }
    message
}

/// Python's `_find_safe_cutoff`.
fn safe_cutoff(messages: &[Message], keep: usize) -> usize {
    if messages.len() <= keep {
        return 0;
    }
    safe_cutoff_point(messages, messages.len() - keep)
}

/// Python's `_find_safe_cutoff_point`: a cut never separates tool results
/// from the call.
fn safe_cutoff_point(messages: &[Message], cutoff: usize) -> usize {
    if !matches!(messages.get(cutoff), Some(Message::Tool(_))) {
        return cutoff;
    }
    let mut ids = Vec::new();
    let mut index = cutoff;
    while let Some(Message::Tool(result)) = messages.get(index) {
        if !result.tool_call_id.is_empty() {
            ids.push(result.tool_call_id.as_str());
        }
        index += 1;
    }
    for i in (0..cutoff).rev() {
        if let Message::Ai(reply) = &messages[i]
            && reply.tool_calls().any(|call| ids.contains(&call.id.as_str()))
        {
            return i;
        }
    }
    index
}

/// Python's `_find_token_based_cutoff`: the whole conversation is counted
/// with its `token_counter`, the parts searched for the cut without scaling,
/// as its `_partial_token_counter` does.
fn token_cutoff(messages: &[Message], target: usize, counter: &Counter) -> usize {
    let estimate = |messages: &[Message]| counter.partial(messages);
    if messages.is_empty() || counter.scaled(messages) <= target {
        return 0;
    }
    let (mut left, mut right) = (0, messages.len());
    let mut candidate = messages.len();
    let iterations = usize::BITS - messages.len().leading_zeros() + 1;
    for _ in 0..iterations {
        if left >= right {
            break;
        }
        let middle = usize::midpoint(left, right);
        if estimate(&messages[middle..]) <= target {
            candidate = middle;
            right = middle;
        } else {
            left = middle + 1;
        }
    }
    if candidate == messages.len() {
        candidate = left;
    }
    if candidate >= messages.len() {
        if messages.len() == 1 {
            return 0;
        }
        candidate = messages.len() - 1;
    }
    safe_cutoff_point(messages, candidate)
}

/// The time as Python's `datetime.now(UTC).isoformat()` writes it.
fn utc_now() -> String {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = now.as_secs();
    let (days, rest) = (secs / 86_400, secs % 86_400);
    // Howard Hinnant's `civil_from_days`.
    let z = days.cast_signed() + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let (hour, minute, second) = (rest / 3600, rest % 3600 / 60, rest % 60);
    let micros = now.subsec_micros();
    let mut text = format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}");
    if micros != 0 {
        let _ = write!(text, ".{micros:06}");
    }
    text.push_str("+00:00");
    text
}

/// Python's `xml.sax.saxutils.escape`.
fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// Python's `xml.sax.saxutils.quoteattr`.
fn quoteattr(text: &str) -> String {
    let text = escape(text).replace('\n', "&#10;").replace('\r', "&#13;").replace('\t', "&#9;");
    if !text.contains('"') {
        format!("\"{text}\"")
    } else if !text.contains('\'') {
        format!("'{text}'")
    } else {
        format!("\"{}\"", text.replace('"', "&quot;"))
    }
}

/// Python's `json.dumps(value, ensure_ascii=False)`, with its `", "` and
/// `": "` separators.
pub(crate) fn python_json(value: &Value) -> String {
    match value {
        Value::Array(items) => {
            let items: Vec<String> = items.iter().map(python_json).collect();
            format!("[{}]", items.join(", "))
        }
        Value::Object(map) => {
            let items: Vec<String> = map
                .iter()
                .map(|(key, value)| {
                    format!("{}: {}", Value::from(key.as_str()), python_json(value))
                })
                .collect();
            format!("{{{}}}", items.join(", "))
        }
        other => other.to_string(),
    }
}

/// Python's `_truncate` for XML content blocks.
fn truncate_block(text: &str) -> String {
    if text.chars().count() <= 500 {
        return text.to_owned();
    }
    format!("{}...", text.chars().take(500).collect::<String>())
}

/// One content block as `get_buffer_string(format="xml")` writes it.
fn block_xml(block: &ContentBlock) -> Option<String> {
    let media = |tag: &str, data: &langchain::messages::DataContent| {
        if data.base64.is_some() {
            return None;
        }
        match (&data.url, &data.file_id) {
            (Some(url), _) if url.starts_with("data:") => None,
            (Some(url), _) => Some(format!("<{tag} url={} />", quoteattr(url))),
            (None, Some(id)) => Some(format!("<{tag} file_id={} />", quoteattr(id))),
            (None, None) => None,
        }
    };
    match block {
        ContentBlock::Text { text, .. } if !text.is_empty() => Some(escape(text)),
        ContentBlock::Image(data) => media("image", data),
        ContentBlock::Audio(data) => media("audio", data),
        ContentBlock::Video(data) => media("video", data),
        ContentBlock::PlainText(plain) if plain.data.base64.is_none() => {
            plain.text.as_deref().filter(|t| !t.is_empty()).map(|t| escape(&truncate_block(t)))
        }
        _ => None,
    }
}

/// LangChain's `get_buffer_string(messages, format="xml")`.
fn buffer_xml(messages: &[Message]) -> String {
    let mut lines = Vec::with_capacity(messages.len());
    for message in messages {
        let (kind, blocks): (&str, Vec<String>) = match message {
            Message::System { content, .. } => {
                ("system", [content].iter().filter(|t| !t.is_empty()).map(|t| escape(t)).collect())
            }
            Message::Human { content, .. } => {
                ("human", content.iter().filter_map(block_xml).collect())
            }
            Message::Ai(reply) => ("ai", reply.content.iter().filter_map(block_xml).collect()),
            Message::Tool(result) if result.content_blocks.is_empty() => (
                "tool",
                [&result.content].iter().filter(|t| !t.is_empty()).map(|t| escape(t)).collect(),
            ),
            Message::Tool(result) => {
                ("tool", result.content_blocks.iter().filter_map(block_xml).collect())
            }
            Message::Remove(_) => continue,
        };
        let calls: Vec<_> = match message {
            Message::Ai(reply) => reply.tool_calls().collect(),
            _ => Vec::new(),
        };
        if calls.is_empty() {
            lines.push(format!("<message type={}>{}</message>", quoteattr(kind), blocks.join(" ")));
            continue;
        }
        let mut parts = vec![format!("<message type={}>", quoteattr(kind))];
        if !blocks.is_empty() {
            parts.push(format!("  <content>{}</content>", blocks.join(" ")));
        }
        for call in calls {
            let id = if call.id.chars().count() > 64 {
                format!("{}...", call.id.chars().take(64).collect::<String>())
            } else {
                call.id.clone()
            };
            parts.push(format!(
                "  <tool_call id={} name={}>{}</tool_call>",
                quoteattr(&id),
                quoteattr(&call.name),
                escape(&python_json(&call.args))
            ));
        }
        parts.push("</message>".into());
        lines.push(parts.join("\n"));
    }
    lines.join("\n")
}

/// The window in a model's profile.
fn profile_window(model: &dyn ChatModel) -> Option<usize> {
    let tokens = model.profile()?.max_input_tokens?;
    usize::try_from(tokens).ok()
}

/// Tool definitions as LangChain's `count_tokens_approximately(tools=...)`
/// gets them: name, description, and parameters without their own title and
/// description.
fn tool_dicts(tools: &[ToolDefinition]) -> Vec<Value> {
    tools
        .iter()
        .map(|tool| {
            let mut parameters = tool.parameters.clone();
            if let Value::Object(map) = &mut parameters {
                map.remove("title");
                map.remove("description");
            }
            let mut dict = serde_json::Map::new();
            dict.insert("name".into(), Value::String(tool.name.clone()));
            dict.insert("description".into(), Value::String(tool.description.clone()));
            dict.insert("parameters".into(), parameters);
            Value::Object(dict)
        })
        .collect()
}

/// LangChain's `count_tokens_approximately` as its summarization middleware
/// sets it up, `_get_approximate_token_counter`: 3.3 characters a token for
/// Anthropic's models and 4 for others.
#[derive(Debug, Clone, Copy, PartialEq)]
struct TokenCounter {
    chars_per_token: f64,
}

impl TokenCounter {
    /// Python's `_get_approximate_token_counter`, which checks for
    /// `ChatAnthropic` by its `_llm_type`.
    fn for_model(model: &dyn ChatModel) -> Self {
        let chars_per_token = if model.provider() == "anthropic" { 3.3 } else { 4.0 };
        Self { chars_per_token }
    }

    /// Python's `count_tokens_approximately(messages, tools=tools,
    /// use_usage_metadata_scaling=scaling)` with this counter's
    /// `chars_per_token`.
    fn count<'a>(
        &self,
        messages: impl IntoIterator<Item = &'a Message>,
        tools: &[ToolDefinition],
        scaling: bool,
    ) -> usize {
        let messages: Vec<Message> = messages.into_iter().cloned().collect();
        let options = ApproximateTokenOptions {
            chars_per_token: self.chars_per_token,
            use_usage_metadata_scaling: scaling,
            tools: tool_dicts(tools),
            ..ApproximateTokenOptions::default()
        };
        count_tokens_approximately_with(&messages, &options)
    }
}

/// How [`Summarization`] counts tokens: LangChain's approximation, or a
/// counter given with [`Summarization::with_token_counter`].
#[derive(Clone)]
enum Counter {
    Approximate(TokenCounter),
    Custom(SummaryTokenCounter),
}

impl Counter {
    /// Python's `_count_tokens`: messages and tools, scaled by reported
    /// usage.
    fn full(&self, messages: &[Message], tools: &[ToolDefinition]) -> usize {
        match self {
            Self::Approximate(counter) => counter.count(messages, tools, true),
            Self::Custom(counter) => counter(messages, tools),
        }
    }

    /// Python's `token_counter(messages)`: scaled, without tools.
    fn scaled(&self, messages: &[Message]) -> usize {
        match self {
            Self::Approximate(counter) => counter.count(messages, &[], true),
            Self::Custom(counter) => counter(messages, &[]),
        }
    }

    /// Python's `_partial_token_counter`: without scaling or tools.
    fn partial(&self, messages: &[Message]) -> usize {
        match self {
            Self::Approximate(counter) => counter.count(messages, &[], false),
            Self::Custom(counter) => counter(messages, &[]),
        }
    }
}

/// LangChain's `_LS_PROVIDER_ALIASES`.
const PROVIDER_ALIASES: [(&str, &[&str]); 3] = [
    ("amazon_bedrock", &["bedrock", "bedrock_converse"]),
    ("openai-mantle", &["openai"]),
    ("anthropic-mantle", &["anthropic"]),
];

/// LangChain's `_provider_matches`: the provider a reply names is the
/// model's, or one of its aliases.
fn provider_matches(message_provider: &str, model_provider: &str) -> bool {
    message_provider == model_provider
        || PROVIDER_ALIASES.iter().any(|(provider, aliases)| {
            *provider == model_provider && aliases.contains(&message_provider)
        })
}

/// Whether the provider refused a request as too long for the context
/// window, Python's `_is_context_overflow`: LangChain's
/// `ContextOverflowError`, or a 400, 413, or 422 whose text names the window.
fn is_context_overflow(error: &Error) -> bool {
    const MARKERS: [&str; 9] = [
        "context_length_exceeded",
        "contextwindowexceedederror",
        "maximum context length",
        "exceeds the context window",
        "exceeds the available context size",
        "context window exceeded",
        "context limit exceeded",
        "input tokens exceed the configured limit",
        "prompt is too long",
    ];
    if error.is_context_overflow() {
        return true;
    }
    match error {
        Error::Provider { status: Some(400 | 413 | 422), message, .. } => {
            let text = message.to_lowercase();
            MARKERS.iter().any(|marker| text.contains(marker))
        }
        _ => false,
    }
}

/// Python's `_raise_recovery_exhausted`, a `ContextOverflowError` raised
/// from the error that caused it.
fn recovery_exhausted(source: Error) -> Error {
    Error::context_overflow_from(
        "Model input still does not fit after recovery; reduce input, tools, or configured \
         output tokens.",
        source,
    )
}

/// Python's `ContextOverflowError(message)`.
fn context_overflow(message: &str) -> Error {
    Error::context_overflow(message)
}

/// What [`Summarization`] keeps in the state, Python's `SummarizationState`.
#[derive(Debug, Default, Serialize, Deserialize, JsonSchema)]
struct SummarizationState {
    /// The last [`SummarizationEvent`].
    #[serde(default, rename = "_summarization_event")]
    event: Option<Value>,
    /// The id naming the history file.
    #[serde(default, rename = "_summarization_session_id")]
    session_id: Option<String>,
}

#[async_trait]
impl Middleware for Summarization {
    fn name(&self) -> String {
        "SummarizationMiddleware".into()
    }

    fn hooks(&self) -> langchain::agents::middleware::Hooks {
        langchain::agents::middleware::Hooks::NONE
    }

    /// Both fields are private, as in Python.
    fn state_schema(&self) -> Result<Option<StateSchema>> {
        let schema = StateSchema::of::<SummarizationState>()?
            .private(SUMMARIZATION_EVENT_KEY)
            .private(SUMMARIZATION_SESSION_ID_KEY);
        Ok(Some(schema))
    }

    /// Python's `wrap_model_call`: sends the summary and the newer messages
    /// instead of the whole conversation, summarizes when the request is too
    /// large, and saves a new summary with the reply. The saved conversation
    /// is left as it is.
    async fn wrap_model_call_extended(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<ExtendedModelResponse> {
        let previous = Self::event(&request.state);
        let mut messages = apply_event(&request.chat.messages, previous.as_ref());
        let system = request.system_message.as_ref();
        let tools = &request.chat.tools;
        let mut total = self.count(&messages, system, tools);
        if self.truncate_args(&mut messages, total) {
            total = self.count(&messages, system, tools);
        }
        let summarize =
            self.should_summarize(&messages, total) || self.over_budget(&request, Some(total));
        let mut overflow = None;
        if !summarize {
            let mut attempt = request.clone();
            attempt.chat.messages.clone_from(&messages);
            match next.run(attempt).await {
                Ok(reply) => return Ok(reply.into()),
                // Python falls back to summarizing.
                Err(error) if is_context_overflow(&error) => overflow = Some(error),
                Err(error) => return Err(error),
            }
        }
        let cutoff = self.cutoff(&messages);
        if cutoff == 0 {
            let mut attempt = request;
            attempt.chat.messages = messages;
            let (reply, replacements, mut update) =
                self.call_with_budget(attempt, next, overflow, None).await?;
            // Python's `_with_replacements`.
            if replacements.is_empty() && update == AgentUpdate::default() {
                return Ok(reply.into());
            }
            update.messages.extend(replacements);
            return Ok(ExtendedModelResponse::new(reply, update));
        }
        let (old, preserved) = messages.split_at(cutoff);
        let (session, created) = resolve_session_id(&request.state);
        let state = Arc::clone(&request.state);
        let run = Run { state: &state, context: &request.context };
        // Media is written once, so that the history file and the summary
        // both refer to it.
        let (old, mut update) = self.offload_inline_media(old, run).await;
        let (file_path, written) = self.offload(&old, &session, created, run).await;
        update.merge(written);
        let (summary, work) = self.summarize(&old).await?;
        update.merge(work);
        let state_messages = &request.state.messages;
        let cutoff_index = state_cutoff(previous.as_ref(), cutoff, state_messages);
        let summary_message = summary_message(&summary, file_path.as_deref());
        let mut modified = Vec::with_capacity(preserved.len() + 1);
        modified.push(summary_message.clone());
        modified.extend(preserved.iter().map(drop_bound_reasoning));
        let event = SummarizationEvent {
            cutoff_index,
            cutoff_message_id: state_messages
                .get(cutoff_index)
                .and_then(Message::id)
                .map(str::to_owned),
            summary_message,
            file_path,
            created_at_index: Some(request.chat.messages.len()),
        };
        let rejected = self.count(&messages, system, tools);
        let mut attempt = request;
        attempt.chat.messages = modified;
        let (reply, replacements, written) =
            self.call_with_budget(attempt, next, overflow, Some(rejected)).await?;
        update.merge(written);
        update.messages.extend(replacements);
        let update = update
            .set(SUMMARIZATION_EVENT_KEY, event)?
            .set(SUMMARIZATION_SESSION_ID_KEY, session)?;
        Ok(ExtendedModelResponse::new(reply, update))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use langchain::ToolCall;
    use serde_json::json;

    fn call(id: &str) -> Message {
        let call = ToolCall {
            extras: Default::default(),
            id: id.into(),
            name: "ls".into(),
            args: json!({"a": 1, "b": [1, 2]}),
        };
        Message::Ai(AiMessage { content: vec![ContentBlock::ToolCall(call)], ..Default::default() })
    }

    fn result(id: &str) -> Message {
        Message::Tool(langchain::ToolMessage {
            tool_call_id: id.into(),
            name: "ls".into(),
            content: "x".into(),
            content_blocks: Vec::new(),
            is_error: false,
            artifact: None,
            ..langchain::ToolMessage::default()
        })
    }

    #[test]
    fn cuts_keep_tool_results_with_their_calls() {
        let messages = vec![Message::human("a"), call("1"), result("1"), Message::human("b")];
        assert_eq!(safe_cutoff(&messages, 2), 1);
        assert_eq!(safe_cutoff(&messages, 1), 3);
        assert_eq!(safe_cutoff(&messages, 9), 0);
    }

    #[test]
    fn xml_like_python() {
        let messages = vec![Message::human("a < b"), call("1"), result("1")];
        assert_eq!(
            buffer_xml(&messages),
            "<message type=\"human\">a &lt; b</message>\n<message type=\"ai\">\n  \
             <tool_call id=\"1\" name=\"ls\">{\"a\": 1, \"b\": [1, 2]}</tool_call>\n</message>\n\
             <message type=\"tool\">x</message>"
        );
        assert_eq!(quoteattr("say \"hi\""), "'say \"hi\"'");
    }

    #[test]
    fn times_look_like_isoformat() {
        let now = utc_now();
        assert!(now.ends_with("+00:00") && now.as_bytes()[10] == b'T', "{now}");
    }

    #[test]
    fn the_window_comes_from_the_profile_like_python() {
        use langchain::language_models::WithProfile;
        use langchain::testing::FakeChatModel;
        let fake = Arc::new(FakeChatModel::new(Vec::new()));
        let profile = langchain::ModelProfile {
            max_input_tokens: Some(100_000),
            ..langchain::ModelProfile::default()
        };
        let model: Arc<dyn ChatModel> = Arc::new(WithProfile::new(fake.clone(), profile));
        let backend: Arc<dyn Backend> = Arc::new(crate::backends::StateBackend);
        let profiled = Summarization::new(Arc::clone(&model), Arc::clone(&backend), None);
        assert_eq!(profiled.max_input_tokens, Some(100_000));
        assert_eq!(profiled.triggers, vec![TriggerClause::from(ContextSize::Fraction(0.85))]);
        assert_eq!(profiled.keep, ContextSize::Fraction(0.10));
        assert_eq!(profiled.threshold(ContextSize::Fraction(0.85)), Some(85_000));
        // A given window overrides the profile.
        let given = Summarization::new(model, Arc::clone(&backend), Some(10));
        assert_eq!(given.max_input_tokens, Some(10));
        let plain = Summarization::new(fake, backend, None);
        assert_eq!(plain.triggers, vec![TriggerClause::from(ContextSize::Tokens(170_000))]);
        assert_eq!(plain.keep, ContextSize::Messages(6));
    }

    #[test]
    fn tokens_count_like_langchain() {
        let tool = ToolDefinition {
            name: "ls".into(),
            description: "Lists.".into(),
            parameters: json!({"title": "Ls", "type": "object", "properties": {}}),
        };
        // `{"name": "ls", "description": "Lists.", "parameters": {"type": "object",
        // "properties": {}}}` has 91 characters.
        assert_eq!(
            tool_dicts(std::slice::from_ref(&tool))[0]["parameters"],
            json!({"type": "object", "properties": {}})
        );
        let four = TokenCounter { chars_per_token: 4.0 };
        let claude = TokenCounter { chars_per_token: 3.3 };
        let system = Message::system("abcd");
        let tools = std::slice::from_ref(&tool);
        // ceil(91 / 4) for the tool; ceil(("abcd" + "system") / 4) + 3.
        assert_eq!(four.count([&system], tools, true), 23 + 3 + 3);
        assert_eq!(claude.count([&system], tools, true), 28 + 4 + 3);
        // `repr` of the tool calls has 61 characters, "assistant" 9.
        let mut reply = AiMessage::new("hi");
        reply.content.push(ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: "c1".into(),
            name: "ls".into(),
            args: json!({}),
        }));
        assert_eq!(four.count([&Message::Ai(reply.clone())], &[], false), 18 + 3);
        // An image counts 85 tokens.
        let image = Message::Human {
            content: vec![ContentBlock::from_base64("image/png", "AAAA")],
            name: None,
            id: None,
            additional_kwargs: serde_json::Map::new(),
            response_metadata: serde_json::Map::new(),
        };
        assert_eq!(four.count([&image], &[], false), 85 + 1 + 3);
    }

    #[test]
    fn reported_usage_scales_the_count_like_langchain() {
        let four = TokenCounter { chars_per_token: 4.0 };
        let mut reply = AiMessage::new("hi");
        reply.usage = Some(langchain::Usage::new(90, 10));
        let human = Message::human("hello");
        // 6 and 6 tokens; 100 reported over 12 counted is capped at 1.25.
        assert_eq!(four.count([&human, &Message::Ai(reply.clone())], &[], true), 12);
        reply.response_metadata.insert("model_provider".into(), json!("fake"));
        let messages = [human, Message::Ai(reply.clone())];
        assert_eq!(four.count(&messages, &[], true), 15);
        assert_eq!(four.count(&messages, &[], false), 12);

        // The reported total also triggers a summary when the provider matches.
        let model: Arc<dyn ChatModel> =
            Arc::new(langchain::testing::FakeChatModel::new(Vec::new()));
        let backend: Arc<dyn Backend> = Arc::new(crate::backends::StateBackend);
        let summarization =
            Summarization::new(model, backend, None).with_trigger(Some(ContextSize::Tokens(100)));
        assert!(summarization.should_summarize(&messages, 12));
        assert!(!summarization.should_summarize(&messages[..1], 12));
        let mut other = reply;
        other.response_metadata.insert("model_provider".into(), json!("openai"));
        assert!(!summarization.should_summarize(&[Message::Ai(other)], 12));
        assert!(provider_matches("bedrock", "amazon_bedrock"));
        assert!(!provider_matches("bedrock", "anthropic"));
    }

    #[test]
    fn inline_media_is_decoded_like_python() {
        let decoded = decode_data_url("data:image/png;base64,aGk=").unwrap();
        assert_eq!((decoded.raw.as_slice(), decoded.ext.as_str()), (&b"hi"[..], "png"));
        assert_eq!(decoded.mime, "image/png");
        // `hashlib.sha256(b"hi").hexdigest()[:16]`.
        assert_eq!(decoded.key, "8f434346648f6b96");
        let svg = decode_data_url("data:image/svg+xml,%3Csvg%2F%3E").unwrap();
        assert_eq!((svg.raw.as_slice(), svg.ext.as_str()), (&b"<svg/>"[..], "svg"));
        assert_eq!(decode_data_url("data:,x").unwrap().ext, "bin");
        assert!(decode_data_url("data:image/png;base64").is_none());
        // Python's `b64decode` skips what is not base64 but needs the padding.
        assert!(decode_data_url("data:image/png;base64,***").unwrap().raw.is_empty());
        assert!(decode_data_url("data:image/png;base64,aGk").is_none());
    }

    #[test]
    fn inline_media_is_replaced_by_references_like_python() {
        let human = |block: ContentBlock| Message::Human {
            content: vec![ContentBlock::text("look"), block],
            name: None,
            id: None,
            additional_kwargs: serde_json::Map::new(),
            response_metadata: serde_json::Map::new(),
        };
        let messages = [
            human(ContentBlock::from_base64("image/png", "aGk=")),
            human(ContentBlock::Image(langchain::messages::DataContent::from_url(
                "data:image/png;base64,aGk=",
            ))),
            human(ContentBlock::from_base64("application/pdf", "aGk=")),
            human(ContentBlock::from_base64("image/png", "aGk")),
            Message::human("plain"),
        ];
        let path = "/m/8f434346648f6b96.png";
        let paths = std::collections::HashMap::from([("8f434346648f6b96".to_owned(), path.into())]);
        let rewritten: Vec<Message> =
            messages.iter().map(|message| rewrite_data_urls(message, &paths)).collect();
        let xml = buffer_xml(&rewritten);
        assert_eq!(xml.matches(&format!("<image url=\"{path}\" />")).count(), 2, "{xml}");
        assert!(xml.contains(&format!("&lt;file url=\"{path}\" /&gt;")), "{xml}");
        assert!(xml.contains("&lt;image error=\"failed_to_offload\" /&gt;"), "{xml}");
        assert_eq!(rewritten[4], messages[4]);
    }

    #[test]
    fn summaries_are_marked_and_left_out_of_the_history() {
        let summary = summary_message("S", None);
        assert_eq!(notification_source(&summary), Some("summarization"));
        assert!(is_summary_message(&summary));
        assert!(!is_summary_message(&Message::human("S")));
    }

    #[test]
    fn overflowing_summary_prompts_keep_the_start_and_the_end() {
        let model: Arc<dyn ChatModel> =
            Arc::new(langchain::testing::FakeChatModel::new(Vec::new()));
        let backend: Arc<dyn Backend> = Arc::new(crate::backends::StateBackend);
        let summarization =
            Summarization::new(model, backend, None).with_summary_prompt("<{messages}>  ");
        let formatted = "a".repeat(400) + &"b".repeat(400);
        // 800 characters and "user" are 201 tokens, 3 more for the message;
        // half of that keeps 800 * 102 / 204 = 400 characters, 100 at the start.
        let prompt = summarization.overflow_retry_prompt(&formatted).unwrap().unwrap();
        let expected = format!(
            "<{}\n\n[... middle of conversation omitted ...]\n\n{}>",
            "a".repeat(100),
            "b".repeat(300)
        );
        assert_eq!(prompt, expected);
        assert_eq!(summarization.overflow_retry_prompt("").unwrap(), None);
    }

    #[test]
    fn context_overflow_is_recognized_like_python() {
        let provider = |status, message: &str| Error::Provider {
            provider: "fake".into(),
            status,
            message: message.into(),
            retryable: false,
            retry_after: None,
        };
        assert!(is_context_overflow(&provider(None, "prompt is too long: 9 > 5")));
        assert!(is_context_overflow(&provider(
            Some(400),
            "This model's Maximum Context Length is"
        )));
        assert!(!is_context_overflow(&provider(Some(500), "maximum context length")));
        assert!(!is_context_overflow(&provider(Some(400), "bad request")));
        assert!(!is_context_overflow(&Error::Timeout(std::time::Duration::from_secs(1))));
    }

    #[test]
    fn events_follow_their_cut_message_like_python() {
        let messages: Vec<Message> = (0..5)
            .map(|i| {
                let mut message = Message::human(i.to_string());
                if let Message::Human { id, .. } = &mut message {
                    *id = Some(format!("m{i}"));
                }
                message
            })
            .collect();
        let event = SummarizationEvent {
            cutoff_index: 4,
            cutoff_message_id: Some("m3".into()),
            summary_message: Message::human("S"),
            file_path: None,
            created_at_index: Some(5),
        };
        let texts: Vec<String> =
            apply_event(&messages, Some(&event)).iter().map(Message::text).collect();
        assert_eq!(texts, ["S", "3", "4"]);
    }

    #[test]
    fn events_replace_old_messages_for_the_model() {
        let messages: Vec<Message> = (0..5).map(|i| Message::human(i.to_string())).collect();
        let event = SummarizationEvent {
            cutoff_index: 3,
            cutoff_message_id: None,
            summary_message: Message::human("S"),
            file_path: None,
            created_at_index: Some(5),
        };
        let texts: Vec<String> =
            apply_event(&messages, Some(&event)).iter().map(Message::text).collect();
        assert_eq!(texts, ["S", "3", "4"]);
    }
}

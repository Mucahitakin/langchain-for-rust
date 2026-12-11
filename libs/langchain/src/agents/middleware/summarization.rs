//! Keeping long conversations short, LangChain's `SummarizationMiddleware`.

use langchain_core::language_models::invoke_chat_model;
use std::fmt::{self, Write};
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::messages::{ApproximateTokenOptions, count_tokens_approximately_with};
use langchain_core::utils::python::{json_dumps, repr_float};
use langchain_core::utils::{Jitter, RetryPolicy, default_retry_on};
use langchain_core::{AiMessage, ChatModel, ChatRequest, ContentBlock, Error, Message, Result};
use langgraph::Context;

use super::{Hook, Middleware};
use crate::agents::{AgentState, AgentUpdate, Counters};

/// LangChain's `DEFAULT_SUMMARY_PROMPT`. `{messages}` is replaced with the
/// messages to summarize, as XML.
pub const DEFAULT_SUMMARY_PROMPT: &str = "<role>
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

You should structure your summary using the following sections. Each section acts as a checklist - you must populate it with relevant information or explicitly state \"None\" if there is nothing to report for that section:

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

<messages>
Messages to summarize:
{messages}
</messages>";

/// Messages kept by default, LangChain's `keep=("messages", 20)`.
const DEFAULT_MESSAGES_TO_KEEP: usize = 20;
/// LangChain's default `trim_tokens_to_summarize`.
const DEFAULT_TRIM_TOKEN_LIMIT: usize = 4000;
/// Tool call identifiers longer than this are shortened in the prompt.
const TOOL_CALL_ID_DISPLAY_LIMIT: usize = 64;

/// An amount of context, LangChain's `ContextSize`: when used as a trigger,
/// summarization starts once it is reached; as `keep`, how much of the newest
/// history stays as it is.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ContextSize {
    /// `("fraction", f)`: this fraction (over 0, at most 1) of the model's
    /// maximum input tokens, read from its [profile](ChatModel::profile) or
    /// given with [`Summarization::max_input_tokens`].
    Fraction(f64),
    /// `("tokens", n)`: this many tokens, as the token counter counts them.
    Tokens(usize),
    /// `("messages", n)`: this many messages.
    Messages(usize),
}

/// Thresholds that all have to be reached, LangChain's `TriggerClause`
/// (`{"tokens": 4000, "messages": 10}`). Several clauses trigger when any
/// of them is met.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TriggerClause {
    /// Reached at this many tokens.
    pub tokens: Option<usize>,
    /// Reached at this many messages.
    pub messages: Option<usize>,
    /// Reached at this fraction of the model's maximum input tokens.
    pub fraction: Option<f64>,
}

impl From<ContextSize> for TriggerClause {
    fn from(size: ContextSize) -> Self {
        match size {
            ContextSize::Fraction(fraction) => Self { fraction: Some(fraction), ..Self::default() },
            ContextSize::Tokens(tokens) => Self { tokens: Some(tokens), ..Self::default() },
            ContextSize::Messages(messages) => Self { messages: Some(messages), ..Self::default() },
        }
    }
}

/// Counts the tokens of messages, LangChain's `token_counter`.
pub type TokenCounter = Arc<dyn Fn(&[Message]) -> usize + Send + Sync>;

/// Keeps messages that a summary replaces.
#[async_trait]
pub trait Archive: Send + Sync {
    /// Saves messages. The text is added to the summary to say where they are.
    async fn save(
        &self,
        messages: &[Message],
        state: &AgentState,
        context: &Context,
    ) -> Result<(AgentUpdate, String)>;
}

/// Replaces old messages with a summary once the conversation is long,
/// LangChain's `SummarizationMiddleware`.
///
/// Before each model call, if a [trigger](Self::trigger) is reached, the
/// messages before the [kept](Self::keep) part (never separating a tool
/// call from its result) are summarized by the model with the
/// [summary prompt](Self::summary_prompt), after trimming them to
/// [`trim_tokens_to_summarize`](Self::trim_tokens_to_summarize) tokens.
/// As in LangChain, the saved conversation is then replaced by a user message
/// `Here is a summary of the conversation to date:\n\n<summary>` followed by
/// the kept messages; use [`with_archive`](Self::with_archive) or the
/// checkpoint history to keep the original. Without a trigger nothing is
/// summarized. The summary call is tried up to three times for errors worth
/// retrying; if it overflows the summary model's context window, it is
/// retried once with the middle of the history cut out.
#[derive(Clone)]
pub struct Summarization {
    model: Arc<dyn ChatModel>,
    triggers: Vec<TriggerClause>,
    keep: ContextSize,
    token_counter: Option<TokenCounter>,
    summary_prompt: String,
    trim_tokens_to_summarize: Option<usize>,
    max_input_tokens: Option<usize>,
    summarizer: Option<Arc<dyn ChatModel>>,
    archive: Option<Arc<dyn Archive>>,
}

impl fmt::Debug for Summarization {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Summarization")
            .field("triggers", &self.triggers)
            .field("keep", &self.keep)
            .field("trim_tokens_to_summarize", &self.trim_tokens_to_summarize)
            .field("max_input_tokens", &self.max_input_tokens)
            .finish_non_exhaustive()
    }
}

impl Summarization {
    /// Summarizes with `model` once there are `trigger_tokens` tokens,
    /// LangChain's `SummarizationMiddleware(model, trigger=("tokens", n))`.
    pub fn new(model: Arc<dyn ChatModel>, trigger_tokens: usize) -> Self {
        Self::with_model(model).trigger(ContextSize::Tokens(trigger_tokens))
    }

    /// Summarizes with `model`, with LangChain's defaults: no trigger (so
    /// nothing is summarized until one is set), keeping 20 messages.
    pub fn with_model(model: Arc<dyn ChatModel>) -> Self {
        Self {
            model,
            triggers: Vec::new(),
            keep: ContextSize::Messages(DEFAULT_MESSAGES_TO_KEEP),
            token_counter: None,
            summary_prompt: DEFAULT_SUMMARY_PROMPT.to_owned(),
            trim_tokens_to_summarize: Some(DEFAULT_TRIM_TOKEN_LIMIT),
            max_input_tokens: None,
            summarizer: None,
            archive: None,
        }
    }

    /// Summarizes when this size is reached, replacing other triggers;
    /// LangChain's `trigger=(kind, value)`.
    #[must_use]
    pub fn trigger(mut self, size: ContextSize) -> Self {
        self.triggers = vec![size.into()];
        self
    }

    /// Summarizes when any of these clauses is met, replacing other
    /// triggers; LangChain's `trigger=[...]`.
    #[must_use]
    pub fn triggers(mut self, clauses: impl IntoIterator<Item = impl Into<TriggerClause>>) -> Self {
        self.triggers = clauses.into_iter().map(Into::into).collect();
        self
    }

    /// How much of the newest history stays as it is, LangChain's `keep`.
    #[must_use]
    pub fn keep(mut self, size: ContextSize) -> Self {
        self.keep = size;
        self
    }

    /// Keeps this many of the newest messages; the same as
    /// [`keep`](Self::keep) with [`ContextSize::Messages`]. Slightly more are
    /// kept when a tool result would otherwise lose its call.
    #[must_use]
    pub fn with_keep_messages(self, messages: usize) -> Self {
        self.keep(ContextSize::Messages(messages))
    }

    /// Counts tokens with this function, LangChain's `token_counter`. By
    /// default tokens are estimated from the size of the messages (at 3.3
    /// bytes per token for Anthropic models, 4 otherwise).
    #[must_use]
    pub fn token_counter(
        mut self,
        counter: impl Fn(&[Message]) -> usize + Send + Sync + 'static,
    ) -> Self {
        self.token_counter = Some(Arc::new(counter));
        self
    }

    /// Replaces the prompt of the summary call, LangChain's `summary_prompt`;
    /// `{messages}` in it is replaced with the messages to summarize.
    #[must_use]
    pub fn summary_prompt(mut self, prompt: impl Into<String>) -> Self {
        self.summary_prompt = prompt.into();
        self
    }

    /// Keeps at most this many of the newest tokens of the messages to
    /// summarize (4000 by default); `None` sends them all. LangChain's
    /// `trim_tokens_to_summarize`.
    #[must_use]
    pub fn trim_tokens_to_summarize(mut self, tokens: Option<usize>) -> Self {
        self.trim_tokens_to_summarize = tokens;
        self
    }

    /// The model's maximum input tokens, which fractional sizes are measured
    /// against. By default it is read from the model's
    /// [profile](ChatModel::profile), as LangChain's `_get_profile_limits`;
    /// this overrides it, as `profile={"max_input_tokens": ...}` would.
    #[must_use]
    pub fn max_input_tokens(mut self, tokens: usize) -> Self {
        self.max_input_tokens = Some(tokens);
        self
    }

    /// Writes summaries with this model instead of the agent's, LangChain's
    /// `summarizer=` given a chat model. Fractional sizes stay measured
    /// against the agent's model.
    #[must_use]
    pub fn summarizer(mut self, model: Arc<dyn ChatModel>) -> Self {
        self.summarizer = Some(model);
        self
    }

    /// The model's maximum input tokens: the override, else the profile's
    /// `max_input_tokens`. Python's `_get_profile_limits()`.
    fn max_input(&self) -> Option<usize> {
        self.max_input_tokens.or_else(|| profile_limit(self.model.as_ref()))
    }

    /// The summary model's maximum input tokens, Python's
    /// `_get_profile_limits(self._summary_chat_model)`.
    fn summary_max_input(&self) -> Option<usize> {
        match &self.summarizer {
            Some(model) => profile_limit(model.as_ref()),
            None => self.max_input(),
        }
    }

    /// The model that writes summaries.
    fn summary_model(&self) -> &Arc<dyn ChatModel> {
        self.summarizer.as_ref().unwrap_or(&self.model)
    }

    /// Saves the replaced messages.
    #[must_use]
    pub fn with_archive(mut self, archive: Arc<dyn Archive>) -> Self {
        self.archive = Some(archive);
        self
    }

    /// Fails, as LangChain's constructor does, for sizes out of range and for
    /// fractions without the model's maximum input tokens.
    fn validate(&self) -> Result<()> {
        let check = |size: ContextSize, parameter: &str| match size {
            ContextSize::Fraction(value) if !(value > 0.0 && value <= 1.0) => {
                Err(Error::Config(format!(
                    "Fractional {parameter} values must be between 0 and 1, got {}.",
                    repr_float(value)
                )))
            }
            ContextSize::Tokens(0) | ContextSize::Messages(0) => {
                Err(Error::Config(format!("{parameter} thresholds must be greater than 0, got 0.")))
            }
            _ => Ok(()),
        };
        // Python normalizes (and checks) the trigger before `keep`.
        let mut fraction = false;
        for clause in &self.triggers {
            if clause.tokens.is_none() && clause.messages.is_none() && clause.fraction.is_none() {
                return Err(Error::Config(
                    "trigger clause must specify at least one of 'tokens', 'messages', 'fraction'"
                        .into(),
                ));
            }
            if let Some(tokens) = clause.tokens {
                check(ContextSize::Tokens(tokens), "trigger")?;
            }
            if let Some(messages) = clause.messages {
                check(ContextSize::Messages(messages), "trigger")?;
            }
            if let Some(value) = clause.fraction {
                check(ContextSize::Fraction(value), "trigger")?;
                fraction = true;
            }
        }
        check(self.keep, "keep")?;
        fraction |= matches!(self.keep, ContextSize::Fraction(_));
        if fraction && self.max_input().is_none() {
            return Err(Error::Config(
                "Model profile information is required to use fractional token limits, and is \
                 unavailable for the specified model. Please use absolute token counts instead, \
                 or pass `\n\nChatModel(..., profile={\"max_input_tokens\": ...})`.\n\n\
                 with a desired integer value of the model's maximum input tokens."
                    .into(),
            ));
        }
        Ok(())
    }

    /// Python's `self.token_counter`: the given counter, or by default
    /// `count_tokens_approximately` with `use_usage_metadata_scaling=True`
    /// (and 3.3 characters per token for Anthropic models).
    fn count(&self, messages: &[Message]) -> usize {
        self.count_with(messages, true)
    }

    /// Python's `self._partial_token_counter`: the same counter without the
    /// usage-metadata scaling, used to search for the cutoff.
    fn count_unscaled(&self, messages: &[Message]) -> usize {
        self.count_with(messages, false)
    }

    fn count_with(&self, messages: &[Message], scaled: bool) -> usize {
        if let Some(counter) = &self.token_counter {
            return counter(messages);
        }
        let mut options = ApproximateTokenOptions {
            use_usage_metadata_scaling: scaled,
            ..ApproximateTokenOptions::default()
        };
        // Python's `_get_approximate_token_counter`: `_llm_type` of
        // `anthropic-chat...`.
        if self.model.provider().starts_with("anthropic") {
            options.chars_per_token = 3.3;
        }
        count_tokens_approximately_with(messages, &options)
    }

    /// A fraction of the model's maximum input tokens, at least 1.
    fn fraction_of_input(&self, fraction: f64) -> Option<usize> {
        let max = self.max_input()?;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let tokens = (max as f64 * fraction) as usize;
        Some(tokens.max(1))
    }

    /// Python's `_should_summarize`: a clause is met when each of its
    /// thresholds is; a token threshold is reached by the counted tokens or
    /// by the tokens the provider reported for the last reply.
    fn should_summarize(&self, messages: &[Message], total: usize) -> bool {
        self.triggers.iter().any(|clause| {
            clause.messages.is_none_or(|min| messages.len() >= min)
                && clause
                    .tokens
                    .is_none_or(|min| total >= min || self.reported_tokens_reach(messages, min))
                && clause.fraction.is_none_or(|fraction| {
                    self.fraction_of_input(fraction).is_some_and(|min| {
                        total >= min || self.reported_tokens_reach(messages, min)
                    })
                })
        })
    }

    /// Python's `_should_summarize_based_on_reported_tokens`: the last
    /// reply's reported `total_tokens` reach `threshold`, and the reply came
    /// from this middleware's model's provider.
    fn reported_tokens_reach(&self, messages: &[Message], threshold: usize) -> bool {
        let Some(reply) = messages.iter().rev().find_map(|message| match message {
            Message::Ai(reply) => Some(reply),
            _ => None,
        }) else {
            return false;
        };
        let Some(reported) = reply.usage.as_ref().map(langchain_core::Usage::total) else {
            return false;
        };
        let reached = reported != 0 && u64::try_from(threshold).is_ok_and(|min| reported >= min);
        let provider = reply
            .response_metadata
            .get("model_provider")
            .and_then(serde_json::Value::as_str)
            .filter(|provider| !provider.is_empty());
        reached
            && provider.is_some_and(|provider| provider_matches(provider, self.model.provider()))
    }

    /// Messages before this index are summarized, Python's
    /// `_determine_cutoff_index`.
    fn cutoff(&self, messages: &[Message]) -> usize {
        let target = match self.keep {
            ContextSize::Messages(keep) => return safe_cutoff(messages, keep),
            ContextSize::Tokens(tokens) => tokens,
            ContextSize::Fraction(fraction) => match self.fraction_of_input(fraction) {
                Some(tokens) => tokens,
                None => return safe_cutoff(messages, DEFAULT_MESSAGES_TO_KEEP),
            },
        }
        .max(1);
        if messages.is_empty() || self.count(messages) <= target {
            return 0;
        }
        // The earliest index whose suffix fits the budget, counted without
        // the usage scaling, as Python's `_partial_token_counter`.
        let (mut left, mut right) = (0, messages.len());
        let mut candidate = messages.len();
        for _ in 0..=usize::BITS - messages.len().leading_zeros() {
            if left >= right {
                break;
            }
            let mid = usize::midpoint(left, right);
            if self.count_unscaled(&messages[mid..]) <= target {
                candidate = mid;
                right = mid;
            } else {
                left = mid + 1;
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

    /// The summary of these messages, Python's `_create_summary`.
    async fn summarize(&self, messages: &[Message]) -> Result<(String, Counters)> {
        if messages.is_empty() {
            return Ok(("No previous conversation history.".into(), Counters::default()));
        }
        let trimmed = match self.trim_tokens_to_summarize {
            Some(max) => trim_last(messages, max, &|m: &[Message]| self.count(m)),
            None => messages.to_vec(),
        };
        if trimmed.is_empty() {
            return Ok((
                "Previous conversation was too long to summarize.".into(),
                Counters::default(),
            ));
        }
        let formatted = xml_buffer(&trimmed);
        let prompt = self.format_prompt(&formatted)?;
        let reply = match self.call_summary_model(prompt).await {
            Err(error) if error.is_context_overflow() => {
                match self.overflow_retry_prompt(&formatted)? {
                    Some(prompt) => self.call_summary_model(prompt).await?,
                    None => return Err(error),
                }
            }
            other => other?,
        };
        let usage = reply.usage.clone().unwrap_or_default();
        Ok((reply.text().trim().to_owned(), Counters { usage, ..Counters::default() }))
    }

    /// The summary prompt around these formatted messages, Python's
    /// `summary_prompt.format(messages=...).rstrip()`.
    fn format_prompt(&self, formatted: &str) -> Result<String> {
        Ok(format_messages(&self.summary_prompt, formatted)?.trim_end().to_owned())
    }

    /// One summary call. Python's
    /// `model.with_retry(retry_if_exception_type=default_retry_on)`: three
    /// attempts in all, waiting as tenacity's
    /// `wait_exponential_jitter(initial=1, exp_base=2, jitter=1)` does (one
    /// second, doubling, plus up to one second, with no practical cap).
    async fn call_summary_model(&self, prompt: String) -> Result<AiMessage> {
        let request = ChatRequest::new(vec![Message::human(prompt)]);
        let model = self.summary_model();
        summary_retry_policy()
            .run_if(default_retry_on, || invoke_chat_model(&**model, &request))
            .await
    }

    /// A smaller summary prompt after the summary call overflowed, Python's
    /// `_overflow_retry_prompt`: the start and the most recent part of the
    /// formatted history, within half of its tokens and 40% of the summary
    /// model's maximum input tokens when known. `None` if nothing fits.
    fn overflow_retry_prompt(&self, formatted: &str) -> Result<Option<String>> {
        let tokens = self.count_unscaled(&[Message::human(formatted)]);
        let mut budget = tokens / 2;
        if let Some(max_input) = self.summary_max_input() {
            // 40% rather than half absorbs up to 1.25x usage-metadata scaling.
            budget = budget.min(max_input.saturating_mul(2) / 5);
        }
        let length = formatted.chars().count();
        let keep_chars = length.saturating_mul(budget) / tokens.max(1);
        if keep_chars == 0 {
            return Ok(None);
        }
        let head_chars = keep_chars / 4;
        let tail_chars = keep_chars - head_chars;
        let head: String = formatted.chars().take(head_chars).collect();
        let tail: String = formatted.chars().skip(length.saturating_sub(tail_chars)).collect();
        let truncated = format!("{head}\n\n[... middle of conversation omitted ...]\n\n{tail}");
        self.format_prompt(&truncated).map(Some)
    }
}

/// Python's `Runnable.with_retry(stop_after_attempt=3)` with tenacity's
/// `wait_exponential_jitter()` defaults.
fn summary_retry_policy() -> RetryPolicy {
    RetryPolicy::agent_middleware()
        .with_max_retries(2)
        .with_base_delay(std::time::Duration::from_secs(1))
        .with_backoff_factor(2.0)
        .with_max_delay(std::time::Duration::MAX)
        .with_jitter(Jitter::Additive(std::time::Duration::from_secs(1)))
}

/// Python's `_LS_PROVIDER_ALIASES`: providers whose messages carry another
/// `model_provider` than the model's own.
const PROVIDER_ALIASES: &[(&str, &[&str])] = &[
    ("amazon_bedrock", &["bedrock", "bedrock_converse"]),
    ("openai-mantle", &["openai"]),
    ("anthropic-mantle", &["anthropic"]),
];

/// Python's `_provider_matches`.
fn provider_matches(message_provider: &str, model_provider: &str) -> bool {
    if model_provider.is_empty() {
        return false;
    }
    message_provider == model_provider
        || PROVIDER_ALIASES.iter().any(|(provider, aliases)| {
            *provider == model_provider && aliases.contains(&message_provider)
        })
}

/// Python's `template.format(messages=value)`: `{messages}` is replaced,
/// `{{` and `}}` become single braces, and anything else in braces is an
/// error, as `str.format` raises it.
fn format_messages(template: &str, value: &str) -> Result<String> {
    let mut out = String::with_capacity(template.len() + value.len());
    let mut chars = template.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '{' if chars.peek() == Some(&'{') => {
                chars.next();
                out.push('{');
            }
            '}' if chars.peek() == Some(&'}') => {
                chars.next();
                out.push('}');
            }
            '}' => {
                return Err(Error::InvalidInput("Single '}' encountered in format string".into()));
            }
            '{' => {
                let mut field = String::new();
                let mut depth = 1;
                loop {
                    match chars.next() {
                        None if field.is_empty() => {
                            return Err(Error::InvalidInput(
                                "Single '{' encountered in format string".into(),
                            ));
                        }
                        None => {
                            return Err(Error::InvalidInput(
                                "expected '}' before end of string".into(),
                            ));
                        }
                        Some('{') => {
                            depth += 1;
                            field.push('{');
                        }
                        Some('}') => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                            field.push('}');
                        }
                        Some(other) => field.push(other),
                    }
                }
                // The field name ends at a conversion or a format spec.
                let name = field.split(['!', ':']).next().unwrap_or_default();
                let name = name.split(['.', '[']).next().unwrap_or_default();
                match name {
                    "messages" => out.push_str(value),
                    "" => {
                        return Err(Error::InvalidInput(
                            "Replacement index 0 out of range for positional args tuple".into(),
                        ));
                    }
                    other if other.chars().all(|c| c.is_ascii_digit()) => {
                        return Err(Error::InvalidInput(format!(
                            "Replacement index {other} out of range for positional args tuple"
                        )));
                    }
                    other => {
                        // Python's `KeyError(name)`, shown as its repr.
                        return Err(Error::InvalidInput(langchain_core::utils::python::repr_str(
                            other,
                        )));
                    }
                }
            }
            other => out.push(other),
        }
    }
    Ok(out)
}

/// `max_input_tokens` from the profile of `model`, Python's
/// `_get_profile_limits(model)`.
fn profile_limit(model: &dyn ChatModel) -> Option<usize> {
    model.profile()?.max_input_tokens.and_then(|tokens| usize::try_from(tokens).ok())
}

#[async_trait]
impl Middleware for Summarization {
    fn name(&self) -> String {
        "SummarizationMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE.with_before_model()
    }

    async fn before_model(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        self.validate()?;
        let messages = &state.messages;
        if self.triggers.is_empty() || !self.should_summarize(messages, self.count(messages)) {
            return Ok(Hook::default());
        }
        let cut = self.cutoff(messages);
        if cut == 0 {
            return Ok(Hook::default());
        }
        let (old, kept) = messages.split_at(cut);
        let (summary, work) = self.summarize(old).await?;
        let (mut update, note) = match &self.archive {
            Some(archive) => archive.save(old, state, context).await?,
            None => Default::default(),
        };
        let mut text = format!("Here is a summary of the conversation to date:\n\n{summary}");
        if !note.is_empty() {
            let _ = write!(text, "\n\n{note}");
        }
        // Python's `RemoveMessage(REMOVE_ALL_MESSAGES)`, the summary (marked
        // with `additional_kwargs={"lc_source": "summarization"}`), and the
        // kept messages: the saved conversation changes.
        let mut marker = Message::human(text);
        if let Message::Human { additional_kwargs, .. } = &mut marker {
            additional_kwargs.insert("lc_source".into(), "summarization".into());
        }
        let mut replaced = Vec::with_capacity(kept.len() + 1);
        replaced.push(marker);
        replaced.extend_from_slice(kept);
        update.replace_messages = Some(replaced);
        update.work.add(&work);
        Ok(update.into())
    }
}

/// Python's `_find_safe_cutoff`.
fn safe_cutoff(messages: &[Message], keep: usize) -> usize {
    if messages.len() <= keep {
        return 0;
    }
    safe_cutoff_point(messages, messages.len() - keep)
}

/// Python's `_find_safe_cutoff_point`: a cut at tool results moves back to
/// the reply that made the calls, or past the results if there is none.
fn safe_cutoff_point(messages: &[Message], cut: usize) -> usize {
    if !matches!(messages.get(cut), Some(Message::Tool(_))) {
        return cut;
    }
    let mut ids = Vec::new();
    let mut end = cut;
    while let Some(Message::Tool(result)) = messages.get(end) {
        if !result.tool_call_id.is_empty() {
            ids.push(result.tool_call_id.as_str());
        }
        end += 1;
    }
    for index in (0..cut).rev() {
        if let Message::Ai(reply) = &messages[index]
            && reply.tool_calls().any(|call| !call.id.is_empty() && ids.contains(&call.id.as_str()))
        {
            return index;
        }
    }
    end
}

/// Python's `trim_messages(strategy="last", start_on="human",
/// include_system=True, allow_partial=True)`: the newest messages that fit
/// in `max_tokens`, the oldest of them possibly cut to its last lines,
/// starting with a user message.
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
/// any do: Python's partial message with `partial_strategy="last"`.
fn last_lines(
    before: &[Message],
    message: &Message,
    max_tokens: usize,
    count: &dyn Fn(&[Message]) -> usize,
) -> Option<Message> {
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

fn first_text(blocks: &[ContentBlock]) -> Option<String> {
    blocks.iter().find_map(|block| match block {
        ContentBlock::Text { text, .. } => Some(text.clone()),
        _ => None,
    })
}

/// The message with this text as its whole text; calls of a reply stay.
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

/// Python's `get_buffer_string(messages, format="xml")`.
fn xml_buffer(messages: &[Message]) -> String {
    let mut out = Vec::with_capacity(messages.len());
    for message in messages {
        let (kind, parts) = match message {
            Message::System { content, .. } => ("system", text_parts([content.as_str()])),
            Message::Human { content, .. } => ("human", block_parts(content)),
            Message::Ai(reply) => ("ai", block_parts(&reply.content)),
            Message::Tool(result) => ("tool", block_parts(&result.blocks())),
            Message::Remove(_) => ("remove", Vec::new()),
        };
        let calls: Vec<_> = match message {
            Message::Ai(reply) => reply.tool_calls().collect(),
            _ => Vec::new(),
        };
        if calls.is_empty() {
            out.push(format!("<message type={}>{}</message>", quote_attr(kind), parts.join(" ")));
            continue;
        }
        let mut lines = vec![format!("<message type={}>", quote_attr(kind))];
        if !parts.is_empty() {
            lines.push(format!("  <content>{}</content>", parts.join(" ")));
        }
        for call in calls {
            let id = if call.id.chars().count() > TOOL_CALL_ID_DISPLAY_LIMIT {
                let short: String = call.id.chars().take(TOOL_CALL_ID_DISPLAY_LIMIT).collect();
                format!("{short}...")
            } else {
                call.id.clone()
            };
            lines.push(format!(
                "  <tool_call id={} name={}>{}</tool_call>",
                quote_attr(&id),
                quote_attr(&call.name),
                escape(&json_dumps(&call.args)),
            ));
        }
        lines.push("</message>".into());
        out.push(lines.join("\n"));
    }
    out.join("\n")
}

fn text_parts<'a>(texts: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    texts.into_iter().filter(|text| !text.is_empty()).map(escape).collect()
}

fn block_parts(blocks: &[ContentBlock]) -> Vec<String> {
    text_parts(blocks.iter().filter_map(|block| match block {
        ContentBlock::Text { text, .. } => Some(text.as_str()),
        _ => None,
    }))
}

/// Python's `xml.sax.saxutils.escape`.
fn escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('>', "&gt;").replace('<', "&lt;")
}

/// Python's `xml.sax.saxutils.quoteattr`.
fn quote_attr(text: &str) -> String {
    let text = escape(text).replace('\n', "&#10;").replace('\r', "&#13;").replace('\t', "&#9;");
    if !text.contains('"') {
        format!("\"{text}\"")
    } else if !text.contains('\'') {
        format!("'{text}'")
    } else {
        format!("\"{}\"", text.replace('"', "&quot;"))
    }
}

/// Writes a conversation as plain text.
pub fn transcript(messages: &[Message]) -> String {
    let mut text = String::new();
    for message in messages {
        let (role, body) = match message {
            Message::System { .. } => ("system", message.text()),
            Message::Human { .. } => ("user", message.text()),
            Message::Ai(reply) => {
                let mut body = reply.text();
                for call in reply.tool_calls() {
                    let _ = write!(body, "\n[calls {} with {}]", call.name, call.args);
                }
                ("assistant", body)
            }
            Message::Tool(_) => ("tool result", message.text()),
            Message::Remove(_) => continue,
        };
        let _ = writeln!(text, "{role}: {body}");
    }
    text
}

#[cfg(test)]
mod tests {
    use langchain_core::{ToolCall, ToolMessage};
    use serde_json::json;

    use super::*;

    fn reply_with_call(id: &str) -> Message {
        let call = ToolCall {
            extras: Default::default(),
            id: id.into(),
            name: "t".into(),
            args: json!({"a": 1}),
        };
        Message::Ai(AiMessage {
            content: vec![ContentBlock::ToolCall(call)],
            ..AiMessage::default()
        })
    }

    #[test]
    fn cuts_before_the_call_of_a_kept_result() {
        let messages = vec![
            Message::human("a"),
            reply_with_call("1"),
            Message::Tool(ToolMessage::new("1", "t", "r")),
            Message::Ai(AiMessage::new("b")),
        ];
        // Keeping two would start at the result: its call is kept too.
        assert_eq!(safe_cutoff(&messages, 2), 1);
        assert_eq!(safe_cutoff(&messages, 1), 3);
        assert_eq!(safe_cutoff(&messages, 4), 0);
    }

    #[test]
    fn formats_messages_as_python_xml() {
        let messages = vec![
            Message::human("a < b & c"),
            reply_with_call("1"),
            Message::Ai(AiMessage::new("")),
        ];
        assert_eq!(
            xml_buffer(&messages),
            "<message type=\"human\">a &lt; b &amp; c</message>\n<message type=\"ai\">\n  \
             <tool_call id=\"1\" name=\"t\">{\"a\": 1}</tool_call>\n</message>\n<message \
             type=\"ai\"></message>"
        );
        assert_eq!(quote_attr("say \"hi\""), "'say \"hi\"'");
    }

    #[test]
    fn formats_the_prompt_like_str_format() {
        assert_eq!(format_messages("{{x}} {messages}!", "M").unwrap(), "{x} M!");
        assert_eq!(format_messages("{messages!r:>3}", "M").unwrap(), "M");
        let error = |template: &str| format_messages(template, "M").unwrap_err().to_string();
        assert_eq!(error("{other}"), "invalid input: 'other'");
        assert_eq!(error("a}b"), "invalid input: Single '}' encountered in format string");
        assert_eq!(error("a{"), "invalid input: Single '{' encountered in format string");
        assert_eq!(error("{mess"), "invalid input: expected '}' before end of string");
        assert!(error("{}").contains("Replacement index 0 out of range"));
    }

    #[test]
    fn providers_match_with_python_aliases() {
        assert!(provider_matches("openai", "openai"));
        assert!(provider_matches("bedrock_converse", "amazon_bedrock"));
        assert!(provider_matches("anthropic", "anthropic-mantle"));
        assert!(!provider_matches("openai", "anthropic"));
        assert!(!provider_matches("openai", ""));
    }

    #[test]
    fn the_trigger_counter_is_scaled_and_the_cutoff_counter_is_not() {
        let model: Arc<dyn ChatModel> =
            Arc::new(langchain_core::testing::FakeChatModel::new(Vec::new()));
        let summarization = Summarization::with_model(model);
        let mut reply = AiMessage::new("x".repeat(40));
        reply.usage = Some(langchain_core::Usage { total_tokens: 1000, ..Default::default() });
        reply.response_metadata.insert("model_provider".into(), "fake".into());
        let messages = vec![Message::human("y".repeat(40)), Message::Ai(reply)];
        let unscaled = summarization.count_unscaled(&messages);
        assert_eq!(unscaled, 30);
        // Scaled by the reported usage, clamped to 1.25.
        assert_eq!(summarization.count(&messages), 38);
    }

    #[test]
    fn trims_to_the_newest_messages_starting_with_a_user_message() {
        let count = |messages: &[Message]| messages.iter().map(|m| m.text().len()).sum::<usize>();
        let messages = vec![
            Message::human("one"),
            Message::Ai(AiMessage::new("two")),
            Message::human("three"),
            Message::Ai(AiMessage::new("four")),
        ];
        let trimmed = trim_last(&messages, 9, &count);
        assert_eq!(trimmed.iter().map(Message::text).collect::<Vec<_>>(), ["three", "four"]);
        // The oldest message that does not fit is cut to its last lines.
        let messages = vec![Message::human("old\nnew"), Message::Ai(AiMessage::new("ok"))];
        let trimmed = trim_last(&messages, 5, &count);
        assert_eq!(trimmed.iter().map(Message::text).collect::<Vec<_>>(), ["new", "ok"]);
    }
}

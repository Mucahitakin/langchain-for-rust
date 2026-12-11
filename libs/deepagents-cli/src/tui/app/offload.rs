//! `/offload` (`/compact`) and `/offload model`: Python's
//! `_run_offload_task`, `_handle_offload`, `_offload_impl`,
//! `_handle_server_offload`, `_handle_summarization_model_command`,
//! `_show_summarization_model_selector` and `_set_summarization_model`.

use crate::offload_operation::{OffloadResult, OffloadStatus};
use crate::tui::pickers::{ModelPicker, PickerOutcome};
use crate::tui::text::format_token_count;

use super::{App, Effect, Entry, Modal, Severity};

/// Python's `_CLEAR_TOKENS`.
const CLEAR_TOKENS: [&str; 3] = ["clear", "--clear", "reset"];

/// The running offload, Python's `_offload_worker`.
#[derive(Debug, Clone, Default)]
pub struct OffloadState {
    /// The generation of the running offload; results of others are stale.
    pub generation: u64,
    /// An offload runs.
    pub running: bool,
    /// Python's `_summarization_model_override`: `None` keeps the launch
    /// setting, the inherit sentinel follows the main model.
    pub summary_model: Option<String>,
    /// `/offload model` waiting for the current work (`Some(None)`: clear).
    pub deferred_summary: Option<Option<String>>,
}

impl App {
    /// `/offload` and `/compact`: mounts the command and starts the
    /// operation (Python reserves the turn before its worker runs).
    pub(super) fn offload_command(&mut self, command: &str) -> Vec<Effect> {
        let trimmed = command.trim();
        let words: Vec<String> =
            trimmed.split_whitespace().take(2).map(str::to_lowercase).collect();
        if words.first().map(String::as_str) == Some("/offload")
            && words.get(1).map(String::as_str) == Some("model")
        {
            return self.summarization_model_command(trimmed);
        }
        let cmd = trimmed.to_lowercase();
        self.mount(Entry::User { text: trimmed.to_owned(), cancelled: false });
        if cmd != "/offload" && cmd != "/compact" {
            self.mount(Entry::App(format!("Unknown command: {cmd}")));
            return Vec::new();
        }
        self.start_offload(false)
    }

    /// Python's `_handle_offload(reserved=True)`: the busy state, the
    /// `Offloading` spinner and the operation.
    pub(super) fn start_offload(&mut self, automatic: bool) -> Vec<Effect> {
        self.agent_running = true;
        self.run_started = Some(self.now);
        self.spinner_status = Some("Offloading".into());
        self.offload.generation += 1;
        self.offload.running = true;
        vec![Effect::Offload {
            generation: self.offload.generation,
            thread_id: self.thread_id.clone(),
            automatic,
        }]
    }

    /// Esc during an offload: Python cancels `_offload_worker`; its
    /// `finally` releases the busy state without a message.
    pub(super) fn cancel_offload(&mut self) -> Vec<Effect> {
        self.offload.generation += 1;
        let mut effects = vec![Effect::CancelOffload];
        effects.extend(self.finish_offload());
        effects
    }

    /// Python's `_handle_offload` `finally` and `_run_offload_task`
    /// `finally`: the busy state ends, deferred work runs and the queue
    /// moves on.
    fn finish_offload(&mut self) -> Vec<Effect> {
        self.offload.running = false;
        self.agent_running = false;
        self.run_started = None;
        self.spinner_status = None;
        let mut effects = self.apply_deferred_effort();
        effects.extend(self.apply_deferred_mcp());
        effects.extend(self.apply_deferred_summary());
        effects.extend(self.drain_queue());
        effects
    }

    /// The operation's answer, Python's `_handle_server_offload`.
    pub(super) fn on_offloaded(
        &mut self,
        generation: u64,
        automatic: bool,
        result: Result<Option<OffloadResult>, String>,
    ) -> Vec<Effect> {
        if generation != self.offload.generation || !self.offload.running {
            return Vec::new();
        }
        let mut effects = Vec::new();
        match result {
            // Python's `_remote_agent() is None`.
            Ok(None) => {
                self.mount(Entry::App("Offload is not supported for local agents.".into()));
            }
            Err(detail) => {
                self.mount(Entry::Error(format!("Offload failed: {detail}")));
            }
            Ok(Some(result)) => {
                effects.push(Effect::SyncSessionCost { thread_id: self.thread_id.clone() });
                effects.extend(self.report_offload(&result, automatic));
            }
        }
        effects.extend(self.finish_offload());
        effects
    }

    /// The outcome lines of Python's `_handle_server_offload`.
    fn report_offload(&mut self, result: &OffloadResult, automatic: bool) -> Vec<Effect> {
        let status = result.status;
        if automatic && matches!(status, OffloadStatus::Empty | OffloadStatus::Noop) {
            return Vec::new();
        }
        match status {
            OffloadStatus::Empty => {
                self.mount(Entry::App(
                    "Nothing to offload \u{2014} start a conversation first".into(),
                ));
                return Vec::new();
            }
            OffloadStatus::Noop => {
                self.mount(Entry::App(
                    "Nothing to offload \u{2014} the conversation is already compact.".into(),
                ));
                return Vec::new();
            }
            OffloadStatus::Denied | OffloadStatus::Failed => {
                let error = result
                    .error
                    .clone()
                    .filter(|e| !e.is_empty())
                    .unwrap_or_else(|| "The server rejected the operation.".into());
                self.mount(Entry::Error(format!("Offload failed: {error}")));
                return Vec::new();
            }
            OffloadStatus::Summarized => {
                self.mount(Entry::Error(
                    "Offload failed: the server returned an invalid result.".into(),
                ));
                return Vec::new();
            }
            OffloadStatus::Compacted => {}
        }
        let (conversation_before, conversation_after) =
            (result.tokens_before as u64, result.tokens_after as u64);
        // A provider total promotes the report to context scale; an
        // estimate does not.
        let reported_before = if self.tokens_approximate { 0 } else { self.tokens };
        let (tokens_before, tokens_after, label, before, after) = if reported_before > 0 {
            let after = reported_before
                .saturating_sub(conversation_before.saturating_sub(conversation_after))
                .saturating_add(conversation_after.saturating_sub(conversation_before));
            (
                reported_before,
                after,
                "Context",
                format_token_count(reported_before),
                format!("~{}", format_token_count(after)),
            )
        } else {
            (
                conversation_before,
                conversation_after,
                "Conversation",
                format!("~{}", format_token_count(conversation_before)),
                format!("~{}", format_token_count(conversation_after)),
            )
        };
        let pct = if tokens_before > 0 {
            #[allow(clippy::cast_precision_loss)]
            let share = (tokens_before as f64 - tokens_after as f64) / tokens_before as f64 * 100.0;
            // Python's `round`: half to even.
            share.round_ties_even().max(0.0)
        } else {
            0.0
        };
        let kept_label = if result.messages_kept == 1 { "message" } else { "messages" };
        let arrow = self.glyphs.arrow_right;
        let stats_line = if tokens_after <= tokens_before {
            format!(
                "{label}: {before} {arrow} {after} tokens ({pct}% decrease), {} {kept_label} kept.",
                result.messages_kept
            )
        } else {
            format!(
                "{label}: {before} {arrow} {after} tokens (increase), {} {kept_label} kept.",
                result.messages_kept
            )
        };
        let offloaded_label = if result.messages_offloaded == 1 { "message" } else { "messages" };
        let counts = format!("{} older {offloaded_label}", result.messages_offloaded);
        let outcome = if tokens_after <= tokens_before {
            format!("Offloaded {counts}, freeing up context window space.")
        } else {
            format!(
                "Offloaded {counts}, but the summary was larger than the messages it replaced, \
                 so context increased."
            )
        };
        if result.archive_path.is_some() {
            let caveat = if result.archive_ephemeral {
                "\nNote: history was saved to temporary storage and may not survive a restart."
            } else {
                ""
            };
            self.mount(Entry::App(format!("{outcome}\n{stats_line}{caveat}")));
        } else {
            self.mount(Entry::Error(format!(
                "Offloaded {counts} and freed context, but the conversation history could not be \
                 saved to storage, so those messages are not recoverable. Check logs for \
                 details.\n{stats_line}"
            )));
        }
        // Python's `_on_tokens_update(tokens_after, approximate=True)`.
        self.tokens = tokens_after;
        self.tokens_approximate = true;
        vec![Effect::HookSessionStart(crate::hooks::models::SessionStartCause::Compact)]
    }

    /// Python's `_handle_summarization_model_command`.
    fn summarization_model_command(&mut self, command: &str) -> Vec<Effect> {
        self.mount(Entry::User { text: command.to_owned(), cancelled: false });
        let argument =
            command.split_whitespace().skip(2).collect::<Vec<_>>().join(" ").trim().to_owned();
        if argument.is_empty() {
            self.open_summarization_picker();
            return Vec::new();
        }
        if CLEAR_TOKENS.contains(&argument.to_lowercase().as_str()) {
            return self.set_summarization_model(None);
        }
        if argument.contains(' ') {
            self.mount(Entry::Error("Usage: /offload model [<spec>|clear]".into()));
            return Vec::new();
        }
        self.set_summarization_model(Some(argument))
    }

    /// Python's `_show_summarization_model_selector`.
    fn open_summarization_picker(&mut self) {
        let current = match &self.offload.summary_model {
            Some(spec)
                if spec != crate::summarization::INHERIT_SUMMARIZATION_MODEL
                    && !spec.is_empty() =>
            {
                spec.clone()
            }
            _ if self.provider.is_empty() => self.model.clone(),
            _ => format!("{}:{}", self.provider, self.model),
        };
        let (provider, model) = match current.split_once(':') {
            Some((p, m)) => (p.to_owned(), m.to_owned()),
            None => (String::new(), current),
        };
        let mut picker = ModelPicker::new(
            &provider,
            &model,
            self.config.summarization_default.clone(),
            self.glyphs,
        );
        // Python's `SUMMARIZATION_DEFAULT_SCOPE`.
        picker.default_hint = "set summarization default";
        picker.title = Some("Choose the summarization model".into());
        picker.description = Some(
            "Pick the model used for context-compaction summaries. Clear it with `/offload \
             model clear` to follow the main agent model."
                .into(),
        );
        self.modal = Some(Modal::SummaryModels(picker));
    }

    /// The summarization picker's keys.
    pub(super) fn summary_picker_outcome(&mut self, outcome: PickerOutcome) -> Vec<Effect> {
        match outcome {
            PickerOutcome::Model(spec) => {
                self.modal = None;
                self.set_summarization_model(Some(spec))
            }
            PickerOutcome::Close => {
                self.modal = None;
                Vec::new()
            }
            PickerOutcome::Copy(text) => vec![Effect::Copy(text)],
            PickerOutcome::DefaultModel(spec) => vec![Effect::SetDefaultSummarization(spec)],
            _ => Vec::new(),
        }
    }

    /// Python's `_set_summarization_model` (`None`: the inherit sentinel),
    /// deferred while work runs (`_defer_model_selection`).
    pub(super) fn set_summarization_model(&mut self, spec: Option<String>) -> Vec<Effect> {
        if self.busy() {
            self.offload.deferred_summary = Some(spec);
            self.notify(
                "Model selection will apply after current work finishes.",
                Severity::Information,
                3,
            );
            return Vec::new();
        }
        vec![Effect::SetSummaryModel(spec)]
    }

    /// A deferred `/offload model`, once the work finished.
    pub(super) fn apply_deferred_summary(&mut self) -> Vec<Effect> {
        match self.offload.deferred_summary.take() {
            Some(spec) => self.set_summarization_model(spec),
            None => Vec::new(),
        }
    }

    /// The summary model was set (`Ok(None)`: cleared).
    pub(super) fn on_summary_model_set(&mut self, result: Result<Option<String>, String>) {
        match result {
            Ok(None) => {
                self.offload.summary_model =
                    Some(crate::summarization::INHERIT_SUMMARIZATION_MODEL.to_owned());
                self.mount(Entry::App(
                    "Summarization model cleared; using the main agent model.".into(),
                ));
            }
            Ok(Some(display)) => {
                self.mount(Entry::App(format!("Summarization model set to {display}.")));
                self.offload.summary_model = Some(display);
            }
            Err(error) => {
                self.mount(Entry::Error(error));
            }
        }
    }

    /// `[models].summarization_default` was saved (`Some`) or cleared,
    /// Python's `_set_default` with `SUMMARIZATION_DEFAULT_SCOPE`.
    pub(super) fn on_default_summarization_saved(
        &mut self,
        spec: Option<String>,
        result: Result<(), String>,
    ) {
        match (spec, result) {
            (Some(spec), Ok(())) => {
                self.config.summarization_default = Some(spec.clone());
                if let Some(Modal::SummaryModels(picker)) = &mut self.modal {
                    picker.default_spec = Some(spec.clone());
                }
                self.notify(
                    format!("Default summarization model set to {spec}"),
                    Severity::Information,
                    3,
                );
            }
            (None, Ok(())) => {
                self.config.summarization_default = None;
                if let Some(Modal::SummaryModels(picker)) = &mut self.modal {
                    picker.default_spec = None;
                }
                self.notify("Default summarization model cleared", Severity::Information, 3);
            }
            (_, Err(error)) => self.notify(error, Severity::Error, 10),
        }
    }
}

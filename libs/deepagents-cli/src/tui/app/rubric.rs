//! `/rubric` (and `/criteria`) and the grader settings `/goal` shares with
//! it: Python's `_handle_rubric_command`, `_dispatch_grader_model`,
//! `_dispatch_grader_max_iterations`, `_set_rubric_model`,
//! `_set_rubric_max_iterations`, `_show_rubric_state` and
//! `_grader_display_values`.

use super::goal_state::{GoalPersistAfter, goal_state_change_notice};
use super::{App, Effect, Entry, Modal, Severity};
use crate::rubric::limits::{RUBRIC_CHAR_LIMIT, validate_rubric};
use crate::tui::pickers::ModelPicker;

/// Python's `SDK_DEFAULT_RUBRIC_MAX_ITERATIONS`.
pub const SDK_DEFAULT_RUBRIC_MAX_ITERATIONS: u32 = 3;

/// Why the grader is rebuilt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraderChange {
    /// `/rubric model` or `/goal model`.
    Model {
        /// `Goal grader` or `Rubric grader`.
        label: &'static str,
        /// `goal` or `rubric`.
        source: &'static str,
    },
    /// `/rubric max-iterations`; the value before.
    Iterations(Option<u32>),
    /// The thread's recorded selection, silently.
    Restore,
}

/// Python's `_parse_rubric_max_iterations`.
pub fn parse_rubric_max_iterations(raw: &str) -> Result<Option<u32>, &'static str> {
    let value = raw.trim().to_lowercase();
    if matches!(value.as_str(), "clear" | "default") {
        return Ok(None);
    }
    let parsed: i64 =
        value.parse().map_err(|_| "Max iterations must be a whole number, or 'clear' to reset.")?;
    if parsed < 1 {
        return Err("Max iterations must be a positive whole number.");
    }
    u32::try_from(parsed)
        .map(Some)
        .map_err(|_| "Max iterations must be a whole number, or 'clear' to reset.")
}

/// Python's `f"{n:,}"`.
fn thousands(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Python's `_rubric_usage_text`.
pub fn rubric_usage_text() -> String {
    format!(
        "Usage:\n  /rubric set <criteria>\n  /rubric next <criteria>\n  /rubric file <path>\n  \
         /rubric show\n  /rubric clear\n  /rubric model [provider:model|clear]\n  /rubric \
         max-iterations <N|clear>\n\nUse /rubric next for a one-turn quality gate. Use /rubric \
         set when you want explicit acceptance criteria to persist across turns.\nCriteria are \
         limited to {} characters.\nExample: /rubric set tests pass; keep the diff minimal",
        thousands(RUBRIC_CHAR_LIMIT)
    )
}

const RUBRIC_SET_USAGE: &str = "Usage: /rubric set <criteria>\n\nKeep these acceptance criteria \
                                across turns.\nGraded after each agent response until you clear \
                                or replace them.\nExample: /rubric set tests pass; keep the diff \
                                minimal";
const RUBRIC_NEXT_USAGE: &str = "Usage: /rubric next <criteria>\n\nUse these acceptance criteria \
                                 for the next agent turn only.\nExample: /rubric next tests pass; \
                                 no unrelated changes";
const RUBRIC_EMPTY_STATE: &str = "No rubric set.\n\nSet one with `/rubric set <criteria>`, or load \
                                  a file:\n  /rubric set tests pass; keep the diff minimal\n  \
                                  /rubric file ./rubric.md";

fn rubric_file_usage() -> String {
    format!(
        "Usage: /rubric file <path>\n\nLoad acceptance criteria from a file (same as /rubric \
         set).\nThe file must hold at most {} characters.\nExample: /rubric file ./rubric.md",
        thousands(RUBRIC_CHAR_LIMIT)
    )
}

/// Python's `repr` of a string.
fn py_repr(text: &str) -> String {
    langchain_core::utils::python::repr_value(&serde_json::Value::from(text))
}

impl App {
    /// Python's `_grader_display_values`.
    pub fn grader_display_values(&self) -> (String, String) {
        let model = self.rubric_model.clone().unwrap_or_else(|| {
            if self.provider.is_empty() {
                self.model.clone()
            } else {
                format!("{}:{}", self.provider, self.model)
            }
        });
        let iterations = self.rubric_max_iterations.map_or_else(
            || format!("{SDK_DEFAULT_RUBRIC_MAX_ITERATIONS} (SDK default)"),
            |n| n.to_string(),
        );
        (model, iterations)
    }

    /// Rebuilds the grader with this model and the session's iterations.
    pub(super) fn grader_effect(&self, model: Option<String>, change: GraderChange) -> Effect {
        Effect::SetGrader { model, max_iterations: self.rubric_max_iterations, change }
    }

    /// Python's `_dispatch_grader_model`.
    pub(super) fn dispatch_grader_model(
        &mut self,
        command: &str,
        arg: &str,
        source: &'static str,
    ) -> Vec<Effect> {
        self.mount(Entry::User { text: command.to_owned(), cancelled: false });
        let label = if source == "goal" { "Goal grader" } else { "Rubric grader" };
        if arg.is_empty() {
            self.open_grader_picker(source);
            return Vec::new();
        }
        if arg.eq_ignore_ascii_case("clear") {
            if self.rubric_model.is_none() && self.rubric_model_recorded {
                self.mount(Entry::App(format!("{label} model already follows the active model.")));
                return Vec::new();
            }
            return vec![self.grader_effect(None, GraderChange::Model { label, source })];
        }
        let spec = arg.strip_prefix(':').unwrap_or(arg).to_owned();
        vec![self.grader_effect(Some(spec), GraderChange::Model { label, source })]
    }

    /// Python's `_show_rubric_model_selector`.
    fn open_grader_picker(&mut self, source: &'static str) {
        let current = self.rubric_model.clone().unwrap_or_else(|| {
            if self.provider.is_empty() {
                self.model.clone()
            } else {
                format!("{}:{}", self.provider, self.model)
            }
        });
        let (provider, model) = match current.split_once(':') {
            Some((p, m)) => (p.to_owned(), m.to_owned()),
            None => (String::new(), current),
        };
        let mut picker = ModelPicker::new(&provider, &model, None, self.glyphs);
        picker.default_hint = "";
        let (title, description) = if source == "goal" {
            (
                "Choose grader model for goal",
                "Pick the model used to grade goal acceptance criteria. Clear it with `/goal \
                 model clear` to follow the active model.",
            )
        } else {
            (
                "Choose grader model for rubric",
                "Pick the model used to grade rubric criteria. Clear it with `/rubric model \
                 clear` to follow the active model.",
            )
        };
        picker.title = Some(title.into());
        picker.description = Some(description.into());
        self.modal = Some(Modal::GraderModels(picker, source));
    }

    /// The picker's choice.
    pub(super) fn grader_picked(
        &mut self,
        spec: Option<String>,
        source: &'static str,
    ) -> Vec<Effect> {
        let Some(spec) = spec else {
            self.mount(Entry::App("Model not changed.".into()));
            return Vec::new();
        };
        let label = if source == "goal" { "Goal grader" } else { "Rubric grader" };
        vec![self.grader_effect(Some(spec), GraderChange::Model { label, source })]
    }

    /// Python's `_dispatch_grader_max_iterations`.
    pub(super) fn dispatch_grader_max_iterations(
        &mut self,
        command: &str,
        arg: &str,
        prefix: &str,
    ) -> Vec<Effect> {
        self.mount(Entry::User { text: command.to_owned(), cancelled: false });
        if arg.is_empty() {
            let target =
                if prefix == "/goal" { "goal acceptance criteria" } else { "rubric criteria" };
            self.mount(Entry::App(format!(
                "Usage: {prefix} max-iterations <N|clear>\n\nSets how many grader iterations are \
                 allowed when checking {target}. Use `{prefix} max-iterations clear` to restore \
                 the SDK default ({SDK_DEFAULT_RUBRIC_MAX_ITERATIONS})."
            )));
            return Vec::new();
        }
        match parse_rubric_max_iterations(arg) {
            Err(error) => {
                self.mount(Entry::Error(error.into()));
                Vec::new()
            }
            Ok(value) => self.set_rubric_max_iterations(value),
        }
    }

    /// Python's `_set_rubric_max_iterations`.
    pub(super) fn set_rubric_max_iterations(&mut self, value: Option<u32>) -> Vec<Effect> {
        if self.busy() {
            self.deferred_max_iterations = Some(value);
            self.notify(
                "Max iterations will change after current work finishes.",
                Severity::Information,
                3,
            );
            return Vec::new();
        }
        if self.rubric_max_iterations.is_none()
            && value.is_none_or(|n| n == SDK_DEFAULT_RUBRIC_MAX_ITERATIONS)
        {
            self.mount(Entry::App(format!(
                "Max iterations already use the SDK default ({SDK_DEFAULT_RUBRIC_MAX_ITERATIONS})."
            )));
            return Vec::new();
        }
        if self.rubric_max_iterations == value {
            if let Some(n) = value {
                self.mount(Entry::App(format!("Max iterations already set to {n}.")));
            }
            return Vec::new();
        }
        let previous = self.rubric_max_iterations;
        self.rubric_max_iterations = value;
        vec![self.grader_effect(self.rubric_model.clone(), GraderChange::Iterations(previous))]
    }

    /// A deferred `/rubric max-iterations`, once the work finished.
    pub(super) fn apply_deferred_grader(&mut self) -> Vec<Effect> {
        match self.deferred_max_iterations.take() {
            Some(value) => self.set_rubric_max_iterations(value),
            None => Vec::new(),
        }
    }

    /// The grader was rebuilt (`Ok`: the model's `provider:model`).
    pub(super) fn on_grader_set(
        &mut self,
        change: GraderChange,
        result: Result<Option<String>, String>,
    ) -> Vec<Effect> {
        match change {
            GraderChange::Restore => {
                if let Err(error) = result {
                    tracing::warn!("Failed to restore the thread's grader model: {error}");
                }
                Vec::new()
            }
            GraderChange::Iterations(previous) => {
                match result {
                    Err(error) => {
                        self.rubric_max_iterations = previous;
                        self.mount(Entry::Error(error));
                    }
                    Ok(_) => {
                        let text = match self.rubric_max_iterations {
                            None => "Max iterations cleared; using the SDK default.".to_owned(),
                            Some(n) => format!("Max iterations set to {n}."),
                        };
                        self.mount(Entry::App(text));
                    }
                }
                Vec::new()
            }
            GraderChange::Model { label, source } => match result {
                Err(error) => {
                    self.mount(Entry::Error(error));
                    Vec::new()
                }
                Ok(display) => {
                    if display.is_some()
                        && display == self.rubric_model
                        && self.rubric_model_recorded
                    {
                        let shown = display.unwrap_or_default();
                        self.mount(Entry::App(format!("{label} model already set to {shown}.")));
                        return Vec::new();
                    }
                    let previous = (self.rubric_model.clone(), self.rubric_model_recorded);
                    self.rubric_model = display.clone();
                    self.rubric_model_recorded = true;
                    vec![self.persist_goal(
                        None,
                        GoalPersistAfter::GraderModel { label, display, source, previous },
                    )]
                }
            },
        }
    }

    /// `/rubric ...` and `/criteria ...`.
    pub(super) fn rubric_command(&mut self, command: &str) -> Vec<Effect> {
        let trimmed = command.trim();
        let lowered = trimmed.to_lowercase();
        let remainder = if lowered == "/criteria" || lowered.starts_with("/criteria ") {
            trimmed.get("/criteria".len()..).unwrap_or_default().trim()
        } else {
            trimmed.get("/rubric".len()..).unwrap_or_default().trim()
        };
        let (sub, arg) = match remainder.split_once(' ') {
            Some((sub, arg)) => (sub.to_lowercase(), arg.trim().to_owned()),
            None => (remainder.to_lowercase(), String::new()),
        };
        if matches!(sub.as_str(), "max-iterations" | "max_iterations") {
            return self.dispatch_grader_max_iterations(trimmed, &arg, "/rubric");
        }
        if sub == "model" {
            return self.dispatch_grader_model(trimmed, &arg, "rubric");
        }
        self.mount(Entry::User { text: trimmed.to_owned(), cancelled: false });
        if remainder.is_empty() {
            self.show_rubric_usage();
            return Vec::new();
        }
        match sub.as_str() {
            "show" | "status" => {
                self.show_rubric_state();
                Vec::new()
            }
            "set" => {
                if arg.is_empty() {
                    self.mount(Entry::App(RUBRIC_SET_USAGE.into()));
                    return Vec::new();
                }
                self.set_sticky_rubric(arg, "Rubric set.".into())
            }
            "next" => {
                if arg.is_empty() {
                    self.mount(Entry::App(RUBRIC_NEXT_USAGE.into()));
                    return Vec::new();
                }
                if let Err(error) = validate_rubric(&arg) {
                    self.mount(Entry::Error(error.to_string()));
                    return Vec::new();
                }
                if let Some(error) = crate::goal::notice::goal_notice_size_error(
                    &self.goal_state_update(),
                    Some(&arg),
                ) {
                    self.mount(Entry::Error(format!(
                        "This rubric cannot be applied to the next turn alongside the active \
                         goal. Shorten it, or clear the goal first. {error}"
                    )));
                    return Vec::new();
                }
                self.next_rubric = Some(arg);
                self.mount(Entry::App("Rubric set for next turn.".into()));
                Vec::new()
            }
            "file" => {
                if arg.is_empty() {
                    self.mount(Entry::App(rubric_file_usage()));
                    return Vec::new();
                }
                self.rubric_from_file(&arg)
            }
            "clear" => {
                let clearable = self.active_rubric().is_some()
                    || self.next_rubric.is_some()
                    || self.active_goal.is_some()
                    || self.goal_status_note.is_some()
                    || self.pending_goal_completion_note.is_some()
                    || self.goal_review.is_some()
                    || self.last_consumed_next_rubric.is_some();
                if !clearable {
                    self.mount(Entry::App("No rubric set. Nothing to clear.".into()));
                    return Vec::new();
                }
                let previous = self.goal_state_update();
                self.clear_goal_state();
                let current = self.goal_state_update();
                let notice = goal_state_change_notice(&previous, &current);
                vec![self.persist_goal(notice, GoalPersistAfter::Result("Rubric cleared.".into()))]
            }
            _ => {
                self.mount(Entry::App(rubric_usage_text()));
                Vec::new()
            }
        }
    }

    /// `/rubric set` and `/rubric file`: a sticky rubric without a goal.
    fn set_sticky_rubric(&mut self, rubric: String, message: String) -> Vec<Effect> {
        if let Err(error) = validate_rubric(&rubric) {
            self.mount(Entry::Error(error.to_string()));
            return Vec::new();
        }
        let previous = self.goal_state_update();
        self.reset_goal_tracking();
        self.sticky_rubric = Some(rubric);
        self.next_rubric = None;
        let current = self.goal_state_update();
        let notice = goal_state_change_notice(&previous, &current);
        vec![self.persist_goal(notice, GoalPersistAfter::Result(message))]
    }

    /// Python's `_set_rubric_from_file`.
    fn rubric_from_file(&mut self, arg: &str) -> Vec<Effect> {
        let parts = match deepagents_acp::utils::shlex_split(arg) {
            Ok(parts) => parts,
            Err(error) => {
                self.mount(Entry::Error(format!("Could not parse path: {error}")));
                return Vec::new();
            }
        };
        let [raw] = parts.as_slice() else {
            self.mount(Entry::App(rubric_file_usage()));
            return Vec::new();
        };
        let path = match (raw.strip_prefix("~"), self.config.home.as_ref()) {
            (Some(rest), Some(home)) if rest.is_empty() || rest.starts_with(['/', '\\']) => {
                home.join(rest.trim_start_matches(['/', '\\']))
            }
            _ => std::path::PathBuf::from(raw),
        };
        let path = if path.is_absolute() { path } else { self.config.cwd.join(path) };
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) => {
                self.mount(Entry::Error(format!("Could not read rubric file: {error}")));
                return Vec::new();
            }
        };
        let rubric = text.trim().to_owned();
        let shown = path.display().to_string();
        if rubric.is_empty() {
            self.mount(Entry::Error(format!("Rubric file {} is empty.", py_repr(&shown))));
            return Vec::new();
        }
        self.set_sticky_rubric(rubric, format!("Rubric set from {shown}."))
    }

    /// Python's `_show_rubric_usage`.
    fn show_rubric_usage(&mut self) {
        let mut parts = vec![rubric_usage_text()];
        let mut state = Vec::new();
        if self.active_rubric().is_some() {
            state.push("Rubric is set.".to_owned());
        }
        if self.next_rubric.is_some() {
            state.push("Next-turn rubric is set.".to_owned());
        }
        if let Some(model) = &self.rubric_model {
            state.push(format!("Rubric grader model: {model}"));
        }
        if let Some(n) = self.rubric_max_iterations {
            state.push(format!("Rubric max iterations: {n}"));
        }
        if self.active_rubric().is_some() || self.next_rubric.is_some() {
            state.push("Use /rubric show to view.".to_owned());
        }
        if !state.is_empty() {
            let lines: Vec<String> = state.iter().map(|line| format!("  - {line}")).collect();
            parts.push(format!("Current state:\n{}", lines.join("\n")));
        }
        self.mount(Entry::App(parts.join("\n\n")));
    }

    /// Python's `_show_rubric_state`.
    fn show_rubric_state(&mut self) {
        let mut lines = Vec::new();
        if let Some(rubric) = self.active_rubric() {
            lines.push(format!("Rubric:\n{rubric}"));
        }
        if let Some(next) = &self.next_rubric {
            lines.push(format!("Next-turn rubric:\n{next}"));
        }
        let (model, iterations) = self.grader_display_values();
        let grader = [
            format!("Rubric grader model: {model}"),
            format!("Rubric max iterations: {iterations}"),
        ];
        if lines.is_empty() {
            if self.rubric_model_recorded
                || self.rubric_model.is_some()
                || self.rubric_max_iterations.is_some()
            {
                let mut parts = vec![RUBRIC_EMPTY_STATE.to_owned()];
                parts.extend(grader);
                self.mount(Entry::App(parts.join("\n\n")));
            } else {
                self.mount(Entry::App(RUBRIC_EMPTY_STATE.into()));
            }
            return;
        }
        lines.extend(grader);
        self.mount(Entry::App(lines.join("\n\n")));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_iterations_like_python() {
        assert_eq!(parse_rubric_max_iterations(" Clear "), Ok(None));
        assert_eq!(parse_rubric_max_iterations("5"), Ok(Some(5)));
        assert!(parse_rubric_max_iterations("0").is_err());
        assert!(parse_rubric_max_iterations("x").is_err());
        assert!(rubric_usage_text().contains("limited to 12,000 characters"));
    }
}

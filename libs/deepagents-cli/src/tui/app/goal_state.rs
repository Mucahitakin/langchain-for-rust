//! Goal state kept in the thread, Python's `_goal_state_update`,
//! `_persist_goal_rubric_state`, `_pause_goal`, `_resume_goal`, `/goal
//! clear`, `_apply_goal_application`, `_continue_goal_work`,
//! `_reset_blocked_goal_for_user_turn`, `_sync_goal_rubric_state_from_thread`,
//! `_resolve_pending_goal_completion` and `_sync_status_rubric`.

use std::collections::BTreeMap;

use langchain::Message;
use serde_json::Value;

use super::{App, Effect, Entry, Severity, TurnInput};
use crate::goal::notice::{
    GoalTransition, build_goal_continuation, build_goal_state_notice, goal_state_fingerprint,
};
use crate::goal::resume::{
    GOAL_OBJECTIVE_KEY, GOAL_RUBRIC_KEY, GOAL_STATUS_KEY, GOAL_STATUS_NOTE_KEY,
    INHERIT_RUBRIC_MODEL, PENDING_GOAL_COMPLETION_NOTE_KEY, PENDING_GOAL_KIND_KEY,
    PENDING_GOAL_OBJECTIVE_KEY, PENDING_GOAL_REQUEST_ID_KEY, PENDING_GOAL_RUBRIC_KEY, RUBRIC_KEY,
    RUBRIC_MODEL_SPEC_KEY, STICKY_RUBRIC_KEY, coerce_goal_proposal_kind, coerce_goal_status,
};
use crate::rubric::goal::PendingGoalProposal;
use crate::rubric::limits::validate_goal_notice_text;

/// Python's `_DEFAULT_GOAL_COMPLETION_NOTE`.
pub const DEFAULT_GOAL_COMPLETION_NOTE: &str = "Acceptance criteria satisfied.";

/// Python's `RubricResult` values a grade may carry.
const RUBRIC_RESULT_VALUES: [&str; 5] =
    ["satisfied", "needs_revision", "failed", "grader_error", "max_iterations_reached"];

/// What follows a goal-state write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GoalPersistAfter {
    /// Nothing.
    Nothing,
    /// `_apply_goal_application` of a new goal.
    Accept {
        /// The objective.
        objective: String,
        /// The criteria.
        criteria: String,
    },
    /// `_pause_goal`; the status to restore on failure.
    Pause(Option<String>),
    /// `_resume_goal`.
    Resume,
    /// `/goal clear`.
    Clear,
    /// `_commit_pending_goal_completion`.
    Complete {
        /// The completion note.
        note: String,
        /// The status before the sync.
        previous_status: Option<String>,
        /// Status, note and completion note to restore on failure.
        saved: (Option<String>, Option<String>, Option<String>),
    },
    /// `_clear_pending_goal_completion`: the message.
    ClearCompletion(String),
    /// `_mount_goal_rubric_result` of this message.
    Result(String),
    /// `_apply_goal_application` of an amendment.
    Amend,
    /// `_set_rubric_model`: the label, the new model (`None`: follows the
    /// active model), the source command, and the selection to restore.
    GraderModel {
        /// `Goal grader` or `Rubric grader`.
        label: &'static str,
        /// The model set.
        display: Option<String>,
        /// `goal` or `rubric`.
        source: &'static str,
        /// The model and whether it was recorded, before.
        previous: (Option<String>, bool),
    },
}

/// The rubric of a new turn and a one-shot write to make first.
#[derive(Debug, Default)]
pub struct GoalTurn {
    /// The rubric to grade the turn against.
    pub rubric: Option<String>,
    /// Goal channels and notice to write before the turn.
    pub write: Option<(BTreeMap<String, Value>, Option<Message>)>,
}

/// Python's `_goal_state_change_notice`.
pub fn goal_state_change_notice(
    previous: &BTreeMap<String, Value>,
    current: &BTreeMap<String, Value>,
) -> Option<Message> {
    (goal_state_fingerprint(previous) != goal_state_fingerprint(current))
        .then(|| build_goal_state_notice(current, None, None))
}

fn opt(value: Option<&str>) -> Value {
    value.map_or(Value::Null, Value::from)
}

/// Python's `_as_str` of a checkpoint value.
fn as_str(values: &BTreeMap<String, Value>, key: &str) -> Option<String> {
    values.get(key).and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_owned)
}

impl App {
    /// The accepted criteria, Python's `_active_rubric`: the goal's, or a
    /// rubric set with `/rubric set`.
    pub fn active_rubric(&self) -> Option<&str> {
        match &self.active_goal {
            Some((_, criteria)) => Some(criteria.as_str()),
            None => self.sticky_rubric.as_deref(),
        }
    }

    /// Python's `_goal_state_update`: the TUI-owned goal channels.
    pub fn goal_state_update(&self) -> BTreeMap<String, Value> {
        let objective = self.active_goal.as_ref().map(|(objective, _)| objective.as_str());
        let rubric = self.active_rubric();
        let inactive = matches!(self.goal_status.as_deref(), Some("paused" | "complete"));
        let goal = objective.is_some();
        let mut update = BTreeMap::new();
        update.insert(RUBRIC_KEY.into(), if goal && inactive { Value::Null } else { opt(rubric) });
        update.insert(STICKY_RUBRIC_KEY.into(), opt(rubric));
        if self.rubric_model_recorded {
            update.insert(
                RUBRIC_MODEL_SPEC_KEY.into(),
                Value::from(self.rubric_model.as_deref().unwrap_or(INHERIT_RUBRIC_MODEL)),
            );
        }
        update.insert(GOAL_OBJECTIVE_KEY.into(), opt(objective));
        update.insert(
            GOAL_STATUS_KEY.into(),
            if goal { opt(self.goal_status.as_deref()) } else { Value::Null },
        );
        update.insert(GOAL_RUBRIC_KEY.into(), if goal { opt(rubric) } else { Value::Null });
        update.insert(
            GOAL_STATUS_NOTE_KEY.into(),
            if goal { opt(self.goal_status_note.as_deref()) } else { Value::Null },
        );
        update.insert(
            PENDING_GOAL_COMPLETION_NOTE_KEY.into(),
            if goal { opt(self.pending_goal_completion_note.as_deref()) } else { Value::Null },
        );
        let pending = self.goal_review.as_ref().map(|review| &review.proposal);
        update
            .insert(PENDING_GOAL_OBJECTIVE_KEY.into(), opt(pending.map(|p| p.objective.as_str())));
        update.insert(PENDING_GOAL_RUBRIC_KEY.into(), opt(pending.map(|p| p.criteria.as_str())));
        update.insert(PENDING_GOAL_KIND_KEY.into(), opt(pending.map(|p| p.kind)));
        update.insert(
            PENDING_GOAL_REQUEST_ID_KEY.into(),
            opt(pending.map(|p| p.request_id.as_str())),
        );
        update
    }

    /// Python's `_persist_goal_rubric_state` as an effect.
    pub(super) fn persist_goal(&self, notice: Option<Message>, after: GoalPersistAfter) -> Effect {
        Effect::PersistGoalState {
            thread_id: self.thread_id.clone(),
            update: self.goal_state_update(),
            notice: notice.map(Box::new),
            after: Box::new(after),
        }
    }

    /// Persists with a fresh notice of the current state.
    fn persist_with_notice(&self, after: GoalPersistAfter) -> Effect {
        let update = self.goal_state_update();
        self.persist_goal(Some(build_goal_state_notice(&update, None, None)), after)
    }

    /// Python's `_reset_goal_tracking`: the goal and its pending proposal;
    /// a `/rubric set` keeps its own rubric.
    pub(super) fn reset_goal_tracking(&mut self) {
        self.active_goal = None;
        self.goal_status = None;
        self.goal_status_note = None;
        self.pending_goal_completion_note = None;
        self.goal_review = None;
    }

    /// Python's `_clear_all_goal_rubric_state`.
    pub(super) fn clear_goal_state(&mut self) {
        self.reset_goal_tracking();
        self.sticky_rubric = None;
        self.next_rubric = None;
        self.last_consumed_next_rubric = None;
    }

    /// Python's `_sync_status_rubric`: the status-bar label.
    pub fn goal_status_label(&self) -> String {
        let g = &self.glyphs;
        match (self.active_goal.is_some(), self.goal_status.as_deref()) {
            (true, Some("complete")) => format!("{} Goal complete", g.checkmark),
            (true, Some("blocked")) => format!("{} Goal blocked", g.warning),
            (true, Some("paused")) => format!("{} Goal paused", g.pause),
            _ if self.next_rubric.is_some() => format!("{} Rubric: next turn", g.checkmark),
            _ if self.active_rubric().is_some() => format!("{} Rubric set", g.checkmark),
            _ => String::new(),
        }
    }

    /// Python's `_write_goal_application` and `_apply_goal_application`
    /// for a new goal: the state is written, then the work continues.
    pub(super) fn apply_goal_application(
        &mut self,
        objective: String,
        criteria: String,
        amend: bool,
    ) -> Vec<Effect> {
        if amend && (self.active_goal.is_none() || self.goal_status.as_deref() == Some("complete"))
        {
            self.mount(Entry::App("The goal ended before the amendment could be applied.".into()));
            return self.persist_pending_cleared();
        }
        let previous = self.goal_state_update();
        self.active_goal = Some((objective.clone(), criteria.clone()));
        self.sticky_rubric = None;
        self.next_rubric = None;
        self.pending_goal_completion_note = None;
        if !amend {
            self.goal_status = Some("active".into());
            self.goal_status_note = None;
        }
        let current = self.goal_state_update();
        let notice = goal_state_change_notice(&previous, &current);
        let after = if amend {
            GoalPersistAfter::Amend
        } else {
            GoalPersistAfter::Accept { objective, criteria }
        };
        vec![self.persist_goal(notice, after)]
    }

    /// Writes the goal state without a pending proposal.
    pub(super) fn persist_pending_cleared(&self) -> Vec<Effect> {
        vec![self.persist_goal(None, GoalPersistAfter::Nothing)]
    }

    /// `/goal pause`, Python's `_pause_goal`.
    pub(super) fn pause_goal(&mut self) -> Vec<Effect> {
        if self.active_goal.is_none() || self.goal_status.as_deref() == Some("complete") {
            self.mount(Entry::App(
                "No active goal to pause. Use `/goal <objective>` to create one.".into(),
            ));
            return Vec::new();
        }
        match self.goal_status.as_deref() {
            Some("paused") => {
                self.mount(Entry::App("Goal is already paused.".into()));
                return Vec::new();
            }
            Some("blocked") => {
                self.mount(Entry::App(
                    "Goal is blocked and already waiting for user input. Reply to continue, or \
                     clear it with `/goal clear`."
                        .into(),
                ));
                return Vec::new();
            }
            _ => {}
        }
        let previous = self.goal_status.replace("paused".into());
        vec![self.persist_with_notice(GoalPersistAfter::Pause(previous))]
    }

    /// `/goal resume`, Python's `_resume_goal`.
    pub(super) fn resume_goal(&mut self) -> Vec<Effect> {
        if self.active_goal.is_none() || self.goal_status.as_deref() == Some("complete") {
            self.mount(Entry::App(
                "No paused goal to resume. Use `/goal <objective>` to create one.".into(),
            ));
            return Vec::new();
        }
        if self.goal_status.as_deref() != Some("paused") {
            self.mount(Entry::App(
                "Goal is not paused. Use `/goal show` to inspect its current state.".into(),
            ));
            return Vec::new();
        }
        let (objective, criteria) = self.active_goal.clone().unwrap_or_default();
        if let Err(error) = validate_goal_notice_text(
            Some(&objective),
            Some(&criteria),
            self.goal_status_note.as_deref(),
            None,
        ) {
            self.mount(Entry::Error(format!(
                "This saved goal is too large to resume safely. Clear and recreate it with a \
                 shorter objective and criteria. {error}"
            )));
            return Vec::new();
        }
        self.goal_status = Some("active".into());
        vec![self.persist_with_notice(GoalPersistAfter::Resume)]
    }

    /// `/goal clear`.
    pub(super) fn clear_goal(&mut self) -> Vec<Effect> {
        if self.active_goal.is_none() && self.goal_review.is_none() {
            self.mount(Entry::App("No goal set. Use `/goal <objective>` to set one.".into()));
            return Vec::new();
        }
        let mut effects = Vec::new();
        if self.drafting_goal {
            self.drafting_goal = false;
            effects.push(Effect::CancelGoal);
        }
        self.goal_review = None;
        let previous = self.goal_state_update();
        self.clear_goal_state();
        let current = self.goal_state_update();
        let notice = goal_state_change_notice(&previous, &current);
        effects.push(self.persist_goal(notice, GoalPersistAfter::Clear));
        effects
    }

    /// Python's `_mount_goal_rubric_result`.
    fn mount_goal_rubric_result(&mut self, message: &str, persisted: bool) {
        if persisted {
            self.mount(Entry::App(message.to_owned()));
        } else {
            self.mount(Entry::Error(format!(
                "{message}\n\nWarning: this change could not be saved to the thread and will not \
                 survive resuming it."
            )));
        }
    }

    /// Python's `_continue_goal_work`: one hidden message that resumes work.
    fn continue_goal_work(
        &mut self,
        transition: GoalTransition,
        unsaved: Option<(&str, &str)>,
    ) -> Vec<Effect> {
        let message = match build_goal_continuation(
            transition,
            unsaved.map(|(objective, _)| objective),
            unsaved.map(|(_, criteria)| criteria),
            None,
        ) {
            Ok(message) => message,
            Err(error) => {
                self.mount(Entry::Error(error));
                return Vec::new();
            }
        };
        self.visible_output_started = false;
        self.agent_running = true;
        self.run_started = Some(self.now);
        self.paused_at = None;
        self.reset_stream();
        self.any_rejected = false;
        self.turn_tokens = 0;
        vec![Effect::Turn {
            thread_id: self.thread_id.clone(),
            input: TurnInput::Goal(Box::new(message)),
        }]
    }

    /// The result of a goal-state write.
    pub(super) fn on_goal_persisted(&mut self, after: GoalPersistAfter, ok: bool) -> Vec<Effect> {
        if !ok {
            self.notify(
                "Could not persist goal/rubric state for this thread.",
                Severity::Warning,
                5,
            );
        }
        match after {
            GoalPersistAfter::Nothing => Vec::new(),
            GoalPersistAfter::Accept { objective, criteria } => {
                self.mount(Entry::App(
                    "Goal accepted. It will stay active for this thread until paused, completed, \
                     blocked, or cleared.\nUse /goal show to inspect it or /goal clear to remove \
                     it."
                    .into(),
                ));
                if !ok {
                    self.mount(Entry::Error(
                        "Goal accepted for this session, but it could not be saved to the thread."
                            .into(),
                    ));
                }
                if self.goal_status.as_deref() == Some("paused") || self.busy() {
                    return Vec::new();
                }
                let unsaved = (!ok).then_some((objective.as_str(), criteria.as_str()));
                self.continue_goal_work(GoalTransition::Created, unsaved)
            }
            GoalPersistAfter::Pause(previous) => {
                if !ok {
                    self.goal_status = previous;
                    self.mount(Entry::Error(
                        "Goal pause could not be saved to the thread and was reverted; the goal \
                         is still active."
                            .into(),
                    ));
                    return Vec::new();
                }
                self.mount(Entry::App("Goal paused. Use `/goal resume` to continue it.".into()));
                self.drain_queue()
            }
            GoalPersistAfter::Resume => {
                if !ok {
                    self.goal_status = Some("paused".into());
                    self.mount(Entry::Error(
                        "Goal resume could not be saved to the thread and was reverted; the goal \
                         is still paused."
                            .into(),
                    ));
                    return Vec::new();
                }
                self.mount(Entry::App("Goal resumed.".into()));
                if !self.queued.is_empty() {
                    return self.drain_queue();
                }
                if self.busy() {
                    return Vec::new();
                }
                self.continue_goal_work(GoalTransition::Resumed, None)
            }
            GoalPersistAfter::Clear => {
                self.mount_goal_rubric_result("Goal cleared.", ok);
                self.drain_queue()
            }
            GoalPersistAfter::Complete { note, previous_status, saved } => {
                if ok {
                    if previous_status.as_deref() != Some("complete") {
                        self.mount(Entry::App(format!("Goal marked complete.\n\n{note}")));
                    }
                } else {
                    (self.goal_status, self.goal_status_note, self.pending_goal_completion_note) =
                        saved;
                    self.mount(Entry::Error(
                        "Goal completion could not be saved, so the goal remains active and can \
                         be retried after another satisfied grading turn."
                            .into(),
                    ));
                }
                Vec::new()
            }
            GoalPersistAfter::ClearCompletion(message) | GoalPersistAfter::Result(message) => {
                self.mount_goal_rubric_result(&message, ok);
                Vec::new()
            }
            GoalPersistAfter::Amend => {
                if !ok {
                    self.mount_goal_rubric_result("Goal amended.", false);
                    return Vec::new();
                }
                if self.goal_status.as_deref() == Some("paused") {
                    return Vec::new();
                }
                if !self.queued.is_empty() {
                    return self.drain_queue();
                }
                if self.busy() {
                    return Vec::new();
                }
                self.continue_goal_work(GoalTransition::Amended, None)
            }
            GoalPersistAfter::GraderModel { label, display, source, previous } => {
                if !ok {
                    let (model, recorded) = previous;
                    let used = model.clone().unwrap_or_else(|| "the active model".into());
                    self.rubric_model = model.clone();
                    self.rubric_model_recorded = recorded;
                    self.mount(Entry::Error(format!(
                        "{label} model could not be saved to the thread and was reverted; grading \
                         still uses {used}. Retry, or run `/{source} show` to confirm."
                    )));
                    return vec![self.grader_effect(model, super::rubric::GraderChange::Restore)];
                }
                let text = match display {
                    Some(display) => format!("{label} model set to {display}."),
                    None => format!("{label} model cleared; following the active model."),
                };
                self.mount(Entry::App(text));
                Vec::new()
            }
        }
    }

    /// The rubric of a new turn, Python's selection in `_run_agent_task`:
    /// a paused or completed goal withholds it. Records whether the turn
    /// grades the goal.
    pub fn begin_goal_turn(&mut self) -> GoalTurn {
        self.latest_goal_grade = None;
        self.goal_backed_turn = false;
        if let Some(next) = self.next_rubric.clone()
            && let Some(error) =
                crate::goal::notice::goal_notice_size_error(&self.goal_state_update(), Some(&next))
        {
            self.next_rubric = None;
            self.mount(Entry::Error(format!(
                "The next-turn rubric no longer fits alongside the current goal state, so it was \
                 dropped instead of grading this turn. {error}"
            )));
        }
        if let Some(next) = self.next_rubric.take() {
            // Python's one-shot `_next_rubric`: written with a notice for
            // this turn, restored after it.
            let previous = self.goal_state_update();
            let mut update = previous.clone();
            update.insert(RUBRIC_KEY.into(), Value::from(next.as_str()));
            let notice = goal_state_change_notice(&previous, &update);
            self.last_consumed_next_rubric = Some(next.clone());
            return GoalTurn { rubric: Some(next), write: Some((update, notice)) };
        }
        let inactive = self.active_goal.is_some()
            && matches!(self.goal_status.as_deref(), Some("paused" | "complete"));
        let rubric = if inactive { None } else { self.active_rubric().map(str::to_owned) };
        self.goal_backed_turn = rubric.is_some()
            && self.active_goal.is_some()
            && self.goal_status.as_deref() == Some("active");
        GoalTurn { rubric, write: None }
    }

    /// Python's `_record_goal_grading_run` for a `rubric_evaluation_end`.
    pub(super) fn record_goal_grade(&mut self, data: &Value) {
        if !self.goal_backed_turn {
            return;
        }
        let result = data.get("result").and_then(Value::as_str).unwrap_or_default();
        if RUBRIC_RESULT_VALUES.contains(&result) {
            self.latest_goal_grade =
                data.get("grading_run_id").and_then(Value::as_str).map(str::to_owned);
        } else {
            tracing::warn!(
                "Unrecognized rubric result {result:?}; goal auto-completion skipped for this grade"
            );
        }
    }

    /// Python's `_reset_blocked_goal_for_user_turn`: a user turn reactivates
    /// a blocked goal, with the blocker as context.
    pub(super) fn reset_blocked_goal(&mut self) -> Vec<Effect> {
        if self.active_goal.is_none() || self.goal_status.as_deref() != Some("blocked") {
            return Vec::new();
        }
        let note = self.goal_status_note.take().unwrap_or_default();
        self.goal_status = Some("active".into());
        let update = self.goal_state_update();
        let notice = build_goal_state_notice(&update, None, Some(&note));
        vec![self.persist_goal(Some(notice), GoalPersistAfter::Nothing)]
    }

    /// Whether any goal field is set, Python's guard of the non-forced sync.
    pub fn has_goal_state(&self) -> bool {
        self.active_goal.is_some()
            || self.active_rubric().is_some()
            || self.next_rubric.is_some()
            || self.last_consumed_next_rubric.is_some()
            || self.goal_status_note.is_some()
            || self.pending_goal_completion_note.is_some()
            || self.goal_review.is_some()
    }

    /// The end of a turn: refresh the goal from the thread first, then the
    /// queue.
    pub(super) fn goal_sync_or_drain(&mut self, completed: bool) -> Vec<Effect> {
        let goal_grade = if completed { self.latest_goal_grade.take() } else { None };
        self.goal_backed_turn = false;
        let deferred = self.apply_deferred_grader();
        if !deferred.is_empty() {
            let mut effects = deferred;
            if self.has_goal_state() {
                effects.push(Effect::SyncGoalState {
                    thread_id: self.thread_id.clone(),
                    goal_grade,
                    drain: true,
                });
            } else {
                effects.extend(self.drain_queue());
            }
            return effects;
        }
        if self.has_goal_state() {
            return vec![Effect::SyncGoalState {
                thread_id: self.thread_id.clone(),
                goal_grade,
                drain: true,
            }];
        }
        self.drain_queue()
    }

    /// Python's `_sync_goal_rubric_state_from_thread` with the checkpoint's
    /// values.
    pub(super) fn on_goal_synced(
        &mut self,
        values: Result<BTreeMap<String, Value>, String>,
        goal_grade: Option<String>,
        drain: bool,
    ) -> Vec<Effect> {
        let mut effects = Vec::new();
        match values {
            Err(error) => {
                tracing::warn!("Failed to refresh goal/rubric state: {error}");
                if !self.goal_sync_warned {
                    self.goal_sync_warned = true;
                    self.notify(
                        "Could not refresh goal status from the thread; the displayed goal state \
                         may be stale.",
                        Severity::Warning,
                        5,
                    );
                }
            }
            Ok(values) => {
                self.goal_sync_warned = false;
                let previous_status = self.goal_status.clone();
                let consumed = self.last_consumed_next_rubric.take();
                self.restore_goal_state(&values, &mut effects);
                if consumed.is_some() {
                    // Python's one-shot restore: the sticky rubric again.
                    let current = self.goal_state_update();
                    let notice = goal_state_change_notice(&values, &current);
                    effects.push(self.persist_goal(notice, GoalPersistAfter::Nothing));
                }
                let committed = self.resolve_pending_goal_completion(
                    as_str(&values, "_rubric_status").as_deref(),
                    as_str(&values, "_current_grading_run_id").as_deref(),
                    goal_grade.as_deref(),
                    previous_status.clone(),
                    &mut effects,
                );
                if !committed {
                    self.announce_goal_status_transition(previous_status.as_deref());
                }
            }
        }
        if drain {
            effects.extend(self.drain_queue());
        }
        effects
    }

    /// Python's `_restore_goal_rubric_state`.
    fn restore_goal_state(&mut self, values: &BTreeMap<String, Value>, effects: &mut Vec<Effect>) {
        let objective = as_str(values, GOAL_OBJECTIVE_KEY);
        let sticky = as_str(values, STICKY_RUBRIC_KEY);
        let rubric = as_str(values, GOAL_RUBRIC_KEY).or_else(|| sticky.clone());
        let review = self.goal_review.take();
        let next = self.next_rubric.take();
        self.clear_goal_state();
        self.next_rubric = next;
        match objective {
            Some(objective) => {
                self.active_goal = Some((objective, rubric.unwrap_or_default()));
                self.goal_status = coerce_goal_status(values.get(GOAL_STATUS_KEY))
                    .map(str::to_owned)
                    .or_else(|| Some("active".into()));
                self.goal_status_note = as_str(values, GOAL_STATUS_NOTE_KEY);
                self.pending_goal_completion_note =
                    as_str(values, PENDING_GOAL_COMPLETION_NOTE_KEY);
            }
            None => self.sticky_rubric = sticky,
        }
        // Python's `_remount_pending_goal_rubric_review`.
        self.goal_review = review;
        if self.goal_review.is_none()
            && !self.drafting_goal
            && let (Some(objective), Some(criteria)) = (
                as_str(values, PENDING_GOAL_OBJECTIVE_KEY),
                as_str(values, PENDING_GOAL_RUBRIC_KEY),
            )
        {
            let kind =
                coerce_goal_proposal_kind(values.get(PENDING_GOAL_KIND_KEY)).unwrap_or("create");
            let request_id = as_str(values, PENDING_GOAL_REQUEST_ID_KEY).unwrap_or_default();
            self.open_goal_review(PendingGoalProposal { objective, criteria, kind, request_id });
        }
        // The thread's grader selection, Python's `_rubric_model_spec`.
        let (model, recorded) = match values.get(RUBRIC_MODEL_SPEC_KEY).and_then(Value::as_str) {
            Some(INHERIT_RUBRIC_MODEL) => (None, true),
            Some(spec) if !spec.trim().is_empty() => (Some(spec.trim().to_owned()), true),
            _ => (None, false),
        };
        self.rubric_model_recorded = recorded;
        if model != self.rubric_model {
            self.rubric_model = model.clone();
            effects.push(self.grader_effect(model, super::rubric::GraderChange::Restore));
        }
    }

    /// Python's `_announce_goal_status_transition`.
    fn announce_goal_status_transition(&mut self, previous: Option<&str>) {
        if self.active_goal.is_none() {
            return;
        }
        let status = self.goal_status.as_deref();
        if !matches!(status, Some("complete" | "blocked")) || status == previous {
            return;
        }
        let mut text = if status == Some("complete") {
            "Goal marked complete by the agent.".to_owned()
        } else {
            "Goal marked blocked by the agent.".to_owned()
        };
        if let Some(note) = self.goal_status_note.as_deref().filter(|n| !n.is_empty()) {
            text = format!("{text}\n\n{note}");
        }
        self.mount(Entry::App(text));
    }

    /// Python's `_resolve_pending_goal_completion`.
    fn resolve_pending_goal_completion(
        &mut self,
        rubric_status: Option<&str>,
        grading_run_id: Option<&str>,
        goal_grade: Option<&str>,
        previous_status: Option<String>,
        effects: &mut Vec<Effect>,
    ) -> bool {
        let Some(grade) = goal_grade else { return false };
        if grading_run_id != Some(grade)
            || self.active_goal.is_none()
            || self.goal_status.as_deref() != Some("active")
        {
            return false;
        }
        let note = self.pending_goal_completion_note.clone();
        let clear = |app: &mut Self, effects: &mut Vec<Effect>, message: &str| {
            app.pending_goal_completion_note = None;
            effects.push(app.persist_goal(None, GoalPersistAfter::ClearCompletion(message.into())));
        };
        match rubric_status {
            Some("grader_error") => {
                if note.is_some() {
                    self.mount(Entry::Error(
                        "Acceptance-criteria grading failed because of a grader or infrastructure \
                         error. The goal remains active, and its completion request is still \
                         pending; it will be re-graded on your next turn."
                            .into(),
                    ));
                }
                false
            }
            Some("max_iterations_reached") => {
                if note.is_some() {
                    clear(
                        self,
                        effects,
                        "Goal completion was not recorded: the iteration limit was reached with \
                         unmet criteria. The goal remains active for resume, amendment, retry, \
                         or clearing.",
                    );
                }
                false
            }
            Some("failed") => {
                if note.is_some() {
                    clear(
                        self,
                        effects,
                        "Goal completion was not recorded because the grader could not evaluate \
                         the rubric. The goal remains active.",
                    );
                }
                false
            }
            Some("satisfied") => {
                let note = note.unwrap_or_else(|| DEFAULT_GOAL_COMPLETION_NOTE.into());
                let saved = (
                    self.goal_status.clone(),
                    self.goal_status_note.clone(),
                    self.pending_goal_completion_note.clone(),
                );
                self.goal_status = Some("complete".into());
                self.goal_status_note = Some(note.clone());
                self.pending_goal_completion_note = None;
                effects.push(self.persist_with_notice(GoalPersistAfter::Complete {
                    note,
                    previous_status,
                    saved,
                }));
                true
            }
            _ => {
                if note.is_some() {
                    clear(
                        self,
                        effects,
                        "Goal completion was not recorded because the rubric was not satisfied.",
                    );
                }
                false
            }
        }
    }
}

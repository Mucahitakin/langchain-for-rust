//! `/goal` and `--goal`, Python's `_handle_goal_command`,
//! `_propose_goal_rubric`, the `GoalReviewMenu` (`goal_review.py`) and the
//! accepted-goal continuation, on the building blocks of
//! [`crate::rubric::goal`]. The goal is kept in the thread (see
//! `goal_state`).

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::{App, Effect, Entry};
use crate::rubric::goal::{
    GoalCriteriaRequest, GoalReview, PendingGoalProposal, check_goal_objective, regenerate_request,
    review_edit, review_reject,
};
use crate::rubric::limits::{GOAL_APPLICATION_CHAR_LIMIT, GOAL_OBJECTIVE_CHAR_LIMIT};
use crate::tui::commands::editor_display_name;
use crate::tui::input::Editor;

/// Python's `_OPTIONS` of `GoalReviewMenu`.
pub const GOAL_REVIEW_LABELS: [&str; 4] =
    ["Accept proposed criteria (y)", "Edit criteria (e)", "Reject with message (r)", "Cancel (n)"];

/// What the review prompt is asking.
#[derive(Debug, Clone)]
pub enum GoalReviewInput {
    /// The options.
    Options,
    /// Editing the criteria.
    Edit(Editor),
    /// Typing the rejection feedback.
    Reject(Editor),
}

/// An open `GoalReviewMenu`.
#[derive(Debug, Clone)]
pub struct GoalReviewState {
    /// The proposal.
    pub proposal: PendingGoalProposal,
    /// Selected option.
    pub selected: usize,
    /// Options, edit or feedback input.
    pub input: GoalReviewInput,
    /// A validation hint replacing the help line.
    pub hint: Option<String>,
}

/// Python's `_goal_usage_text`.
pub fn goal_usage_text() -> String {
    format!(
        "Usage:\n  /goal <objective>\n  /goal amend <feedback>\n  /goal pause\n  /goal resume\n  \
         /goal show\n  /goal clear\n  /goal model [provider:model|clear]\n  /goal max-iterations \
         <N|clear>\n\nUse /goal when you have a plain-language objective; dcode will draft a \
         checklist for it. Once applied, the goal stays active for this thread until paused, \
         completed, blocked, or cleared. Follow-up prompts continue working toward that goal.\n\
         Objectives are limited to {} characters, and an objective plus its criteria to {}.",
        thousands(GOAL_OBJECTIVE_CHAR_LIMIT),
        thousands(GOAL_APPLICATION_CHAR_LIMIT)
    )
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

impl App {
    /// The help line of the review prompt, Python's `_update_options`.
    pub fn goal_review_help(&self) -> String {
        let g = &self.glyphs;
        let b = g.bullet;
        let editor = match editor_display_name(self.config.editor.as_deref()) {
            Some(name) => format!("Ctrl+G edit in {name}"),
            None => "Ctrl+G external editor".to_owned(),
        };
        let newline = format!("{} newline", self.config.newline_shortcut);
        let Some(review) = &self.goal_review else { return String::new() };
        if let Some(hint) = &review.hint {
            return hint.clone();
        }
        match review.input {
            GoalReviewInput::Edit(_) => {
                format!("Enter save edits {b} {newline} {b} {editor} {b} Esc back")
            }
            GoalReviewInput::Reject(_) => {
                format!("Enter regenerate {b} {newline} {b} {editor} {b} Esc back")
            }
            GoalReviewInput::Options => format!(
                "{}/{} navigate {b} Enter select {b} y/e/r/n quick keys {b} Esc cancel",
                g.arrow_up, g.arrow_down
            ),
        }
    }

    /// `/goal ...`.
    pub(super) fn goal_command(&mut self, command: &str) -> Vec<Effect> {
        let trimmed = command.trim();
        let remainder = trimmed.get("/goal".len()..).unwrap_or_default().trim().to_owned();
        let subcommand = remainder.to_lowercase();
        let (grader_sub, grader_arg) = match remainder.split_once(' ') {
            Some((sub, arg)) => (sub.to_lowercase(), arg.trim().to_owned()),
            None => (remainder.to_lowercase(), String::new()),
        };
        // Grader settings shared with `/rubric`, only for a single-token
        // argument (Python's `_is_grader_alias_arg`).
        let alias = grader_arg.split_whitespace().count() <= 1;
        if grader_sub == "model" && alias {
            return self.dispatch_grader_model(trimmed, &grader_arg, "goal");
        }
        if matches!(grader_sub.as_str(), "max-iterations" | "max_iterations") && alias {
            return self.dispatch_grader_max_iterations(trimmed, &grader_arg, "/goal");
        }
        self.mount(Entry::User { text: trimmed.to_owned(), cancelled: false });
        if remainder.is_empty() {
            self.show_goal(Some(format!("No goal set.\n\n{}", goal_usage_text())));
            return Vec::new();
        }
        if matches!(subcommand.as_str(), "show" | "status") {
            self.show_goal(None);
            return Vec::new();
        }
        if grader_sub == "amend" {
            if self.active_goal.is_none() || self.goal_status.as_deref() == Some("complete") {
                self.mount(Entry::App(
                    "No active goal to amend. Use `/goal <objective>` to create one.".into(),
                ));
                return Vec::new();
            }
            if grader_arg.is_empty() {
                self.mount(Entry::App("Usage: /goal amend <feedback>".into()));
                return Vec::new();
            }
            return self.amend_goal(&grader_arg);
        }
        match subcommand.as_str() {
            "pause" => self.pause_goal(),
            "resume" => self.resume_goal(),
            "clear" => self.clear_goal(),
            _ => self.propose_goal(GoalCriteriaRequest::create(remainder, None, None)),
        }
    }

    /// Python's `_show_goal_state`.
    fn show_goal(&mut self, empty_message: Option<String>) {
        let mut lines = Vec::new();
        if let Some((objective, _)) = &self.active_goal {
            let status = self.goal_status.as_deref().unwrap_or("active");
            lines.push(format!("Goal:\n{objective}"));
            lines.push(format!("Status:\n{status}"));
        }
        if let Some(note) = self.goal_status_note.as_deref().filter(|n| !n.is_empty()) {
            lines.push(format!("Status note:\n{note}"));
        }
        if let Some(criteria) = self.active_rubric().filter(|c| !c.is_empty()) {
            lines.push(format!("Criteria:\n{criteria}"));
        }
        if let Some(review) = &self.goal_review {
            lines.push(format!("Goal:\n{}", review.proposal.objective));
            lines.push(if review.proposal.kind == "amend" {
                "Status:\npending amendment review".to_owned()
            } else {
                "Status:\npending review".to_owned()
            });
            lines.push(format!("Criteria:\n{}", review.proposal.criteria));
            lines.push(
                "Review the proposal in the review prompt, or run `/goal clear` to cancel it."
                    .to_owned(),
            );
        }
        if lines.is_empty() {
            let message = empty_message
                .unwrap_or_else(|| "No goal set. Use `/goal <objective>` to set one.".to_owned());
            self.mount(Entry::App(message));
            return;
        }
        let (model, iterations) = self.grader_display_values();
        lines.push(format!(
            "Grader: {model} {} max iterations: {iterations}",
            self.glyphs.separator
        ));
        match (self.active_goal.is_some(), self.goal_status.as_deref()) {
            (true, Some("active")) => lines.push(
                "Goal is active for this thread until paused, completed, blocked, or cleared.\n\
                 Follow-up prompts will continue working toward this goal."
                    .to_owned(),
            ),
            (true, Some("paused")) => lines.push(
                "Goal is paused. It remains saved, but it will not drive work or grading until \
                 resumed."
                    .to_owned(),
            ),
            _ => {}
        }
        self.mount(Entry::App(lines.join("\n\n")));
    }

    /// Python's `_propose_goal_rubric` and `_run_goal_criteria_request`.
    fn propose_goal(&mut self, request: GoalCriteriaRequest) -> Vec<Effect> {
        if let Err(text) = check_goal_objective(request.objective()) {
            if text.starts_with("Usage:") {
                self.mount(Entry::App(text));
            } else {
                self.mount(Entry::Error(text));
            }
            return Vec::new();
        }
        self.agent_running = true;
        self.drafting_goal = true;
        self.visible_output_started = false;
        self.run_started = Some(self.now);
        self.paused_at = None;
        vec![Effect::DraftGoal(request)]
    }

    /// The criteria arrived (or failed).
    pub(super) fn on_goal_drafted(
        &mut self,
        result: Result<PendingGoalProposal, String>,
    ) -> Vec<Effect> {
        if !self.drafting_goal {
            return Vec::new();
        }
        self.drafting_goal = false;
        self.agent_running = false;
        self.run_started = None;
        match result {
            Err(text) => {
                self.mount(Entry::Error(text));
                self.drain_queue()
            }
            Ok(proposal) => {
                if self.goal_auto_accept_enabled() {
                    // Python's `_auto_accept_pending_goal_rubric_locked`.
                    return self.accept_proposal(proposal);
                }
                // Python's `GoalCriteriaMiddleware` writes the pending
                // proposal to the thread; drafting runs outside the graph
                // here, so the app writes it.
                self.open_goal_review(proposal);
                self.persist_pending_cleared()
            }
        }
    }

    /// Esc or Ctrl+C while drafting, Python's `_mount_goal_proposal_cancelled`.
    pub(super) fn cancel_goal_drafting(&mut self) -> Vec<Effect> {
        self.drafting_goal = false;
        self.agent_running = false;
        self.run_started = None;
        self.mount(Entry::App("Goal proposal cancelled.".into()));
        let mut effects = vec![Effect::CancelGoal];
        effects.extend(self.drain_queue());
        effects
    }

    /// Esc in the review: back from an input, else cancel.
    pub(super) fn goal_review_escape(&mut self) -> Vec<Effect> {
        if let Some(review) = &mut self.goal_review
            && !matches!(review.input, GoalReviewInput::Options)
        {
            review.input = GoalReviewInput::Options;
            review.hint = None;
            return Vec::new();
        }
        self.decide_goal(GoalReview::Cancelled)
    }

    /// Keys of the review prompt.
    pub(super) fn goal_review_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let newline = key
            .modifiers
            .intersects(KeyModifiers::SHIFT | KeyModifiers::ALT | KeyModifiers::CONTROL);
        let Some(review) = &mut self.goal_review else { return Vec::new() };
        let objective = review.proposal.objective.clone();
        match &mut review.input {
            GoalReviewInput::Edit(_) | GoalReviewInput::Reject(_) => {
                let editing = matches!(review.input, GoalReviewInput::Edit(_));
                let (GoalReviewInput::Edit(editor) | GoalReviewInput::Reject(editor)) =
                    &mut review.input
                else {
                    return Vec::new();
                };
                match key.code {
                    KeyCode::Enter if newline => editor.insert("\n"),
                    KeyCode::Char('j') if ctrl => editor.insert("\n"),
                    KeyCode::Enter => {
                        let text = editor.text();
                        return self.submit_goal_input(editing, &objective, &text);
                    }
                    KeyCode::Char(c) if !ctrl => editor.insert(&c.to_string()),
                    KeyCode::Backspace => editor.backspace(),
                    KeyCode::Delete => editor.delete(),
                    KeyCode::Left => editor.left(),
                    KeyCode::Right => editor.right(),
                    KeyCode::Up => editor.up(),
                    KeyCode::Down => editor.down(),
                    KeyCode::Home => editor.home(),
                    KeyCode::End => editor.end(),
                    _ => {}
                }
                Vec::new()
            }
            GoalReviewInput::Options => {
                let choice = match key.code {
                    KeyCode::Up | KeyCode::Char('k') => {
                        review.selected = (review.selected + 3) % 4;
                        None
                    }
                    KeyCode::Down | KeyCode::Char('j') => {
                        review.selected = (review.selected + 1) % 4;
                        None
                    }
                    KeyCode::Enter => Some(review.selected),
                    KeyCode::Char('1' | 'y') => Some(0),
                    KeyCode::Char('2' | 'e') => Some(1),
                    KeyCode::Char('3' | 'r') => Some(2),
                    KeyCode::Char('4' | 'n') => Some(3),
                    _ => None,
                };
                match choice {
                    Some(0) => self.decide_goal(GoalReview::Accepted),
                    Some(1) => {
                        let mut editor = Editor::default();
                        editor.insert(&review.proposal.criteria);
                        review.selected = 1;
                        review.input = GoalReviewInput::Edit(editor);
                        Vec::new()
                    }
                    Some(2) => {
                        review.selected = 2;
                        review.input = GoalReviewInput::Reject(Editor::default());
                        Vec::new()
                    }
                    Some(_) => self.decide_goal(GoalReview::Cancelled),
                    None => Vec::new(),
                }
            }
        }
    }

    /// Python's `_submit_edit` and `_submit_rejection`.
    fn submit_goal_input(&mut self, editing: bool, objective: &str, text: &str) -> Vec<Effect> {
        let result = if editing { review_edit(objective, text) } else { review_reject(text) };
        match result {
            Ok(decision) => self.decide_goal(decision),
            Err(error) => {
                let b = self.glyphs.bullet;
                let hint = if error.starts_with("Enter some") {
                    let editor = match editor_display_name(self.config.editor.as_deref()) {
                        Some(name) => format!("Ctrl+G edit in {name}"),
                        None => "Ctrl+G external editor".to_owned(),
                    };
                    format!("{error} {b} {} newline {b} {editor}", self.config.newline_shortcut)
                } else {
                    format!("{error} {b} Ctrl+G external editor {b} Esc back")
                };
                if let Some(review) = &mut self.goal_review {
                    review.hint = Some(hint);
                }
                Vec::new()
            }
        }
    }

    /// Python's `_handle_goal_review_result`.
    fn decide_goal(&mut self, decision: GoalReview) -> Vec<Effect> {
        let Some(review) = self.goal_review.take() else { return Vec::new() };
        let proposal = review.proposal;
        match decision {
            GoalReview::Accepted => self.accept_proposal(proposal),
            GoalReview::Edited(criteria) => {
                self.accept_proposal(PendingGoalProposal { criteria, ..proposal })
            }
            GoalReview::Rejected(feedback) => {
                // Python's `_clear_rejected_goal_proposal`, then the
                // regeneration (an amendment is revised as an amendment).
                let mut effects = self.persist_pending_cleared();
                let feedback = feedback.trim().to_owned();
                if proposal.kind == "amend" {
                    effects.extend(self.propose_amendment(
                        proposal.objective,
                        proposal.criteria,
                        feedback,
                    ));
                } else {
                    let request = regenerate_request(&proposal, &feedback);
                    effects.extend(self.propose_goal(request));
                }
                effects
            }
            GoalReview::Cancelled => {
                let message = if proposal.kind == "amend" {
                    "Goal amendment cancelled."
                } else {
                    "Goal proposal cancelled."
                };
                self.mount(Entry::App(message.into()));
                let mut effects = self.persist_pending_cleared();
                effects.extend(self.drain_queue());
                effects
            }
        }
    }

    /// Python's `_accept_goal_rubric` for a reviewed proposal.
    pub(super) fn accept_proposal(&mut self, proposal: PendingGoalProposal) -> Vec<Effect> {
        let amend = proposal.kind == "amend";
        self.apply_goal_application(proposal.objective, proposal.criteria, amend)
    }

    /// Opens the review of a proposal.
    pub(super) fn open_goal_review(&mut self, proposal: PendingGoalProposal) {
        self.goal_review = Some(GoalReviewState {
            proposal,
            selected: 0,
            input: GoalReviewInput::Options,
            hint: None,
        });
        self.scroll = 0;
    }

    /// `/goal amend <feedback>`, Python's `_propose_goal_amendment`.
    fn amend_goal(&mut self, feedback: &str) -> Vec<Effect> {
        let Some((objective, criteria)) = self.active_goal.clone() else {
            self.mount(Entry::App(
                "No active goal to amend. Use `/goal <objective>` to create one.".into(),
            ));
            return Vec::new();
        };
        self.propose_amendment(objective, criteria, feedback.to_owned())
    }

    fn propose_amendment(
        &mut self,
        objective: String,
        criteria: String,
        feedback: String,
    ) -> Vec<Effect> {
        if objective.is_empty() || criteria.is_empty() {
            self.mount(Entry::App(
                "No active goal to amend. Use `/goal <objective>` to create one.".into(),
            ));
            return Vec::new();
        }
        if let Err(error) = crate::rubric::limits::validate_goal_application(&objective, &criteria)
        {
            self.mount(Entry::Error(error.to_string()));
            return Vec::new();
        }
        self.propose_goal(GoalCriteriaRequest::Amend {
            request_id: crate::goal::notice::uuid4_hex(),
            objective,
            criteria,
            feedback,
        })
    }
}

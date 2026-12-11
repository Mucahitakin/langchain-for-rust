//! Approval mode switching of the app: Python's `action_toggle_auto_approve`,
//! `_handle_approval_mode_command`, `_handle_auto_command`,
//! `_set_approval_mode`, `_on_auto_approve_enabled`, the YOLO and Auto
//! first-enable notices, and `_set_auto_classifier_model`.

use crossterm::event::{KeyCode, KeyEvent};
use serde_json::{Value, json};

use super::{App, ApprovalMode, Effect, Entry, GoalReviewInput, Modal, Severity};
use crate::tui::approval_state::{
    has_auto_mode_notice, has_yolo_acknowledgement, next_approval_mode, save_auto_mode_notice,
    save_yolo_acknowledgement,
};
use crate::tui::pickers::ModelPicker;

/// What the host reports after setting the Auto classifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassifierChange {
    /// `provider:model` of the classifier; `None` for the main agent model.
    pub display: Option<String>,
    /// The model profile says it has no structured output.
    pub no_structured_output: bool,
}

impl App {
    fn has_yolo_acknowledgement(&self) -> bool {
        self.config.approval_state.as_deref().is_some_and(has_yolo_acknowledgement)
    }

    fn has_auto_mode_notice(&self) -> bool {
        self.config.approval_state.as_deref().is_some_and(has_auto_mode_notice)
    }

    /// Python's `_warn_live_approval_mode_unavailable`.
    fn warn_mode(&mut self, text: &str) {
        self.notify(text, Severity::Warning, 8);
    }

    /// Python's `_effective_model_spec`.
    fn main_model_spec(&self) -> String {
        format!("{}:{}", self.provider, self.model)
    }

    /// Python's `_auto_classifier_model_label`.
    pub fn auto_classifier_label(&self) -> String {
        self.auto_classifier.clone().unwrap_or_else(|| self.main_model_spec())
    }

    /// Python's `_auto_classifier_is_distinct`.
    fn auto_classifier_is_distinct(&self) -> bool {
        self.auto_classifier.as_deref().is_some_and(|c| c != self.main_model_spec())
    }

    /// Python's `_notify_auto_classifier_active`: names a distinct
    /// reviewer.
    pub(super) fn notify_auto_classifier_active(&mut self) {
        if !self.auto_classifier_is_distinct() {
            return;
        }
        let label = self.auto_classifier_label();
        self.notify(format!("Auto reviews actions with {label}."), Severity::Information, 5);
    }

    /// The Auto notice body for the active classifier.
    pub fn auto_notice_body(&self) -> String {
        crate::tui::approval_state::auto_notice_body(
            Some(&self.auto_classifier_label()),
            self.auto_classifier_is_distinct(),
        )
    }

    /// Shift+Tab: Python's `action_toggle_auto_approve`.
    pub(super) fn toggle_approval_mode(&mut self) -> Vec<Effect> {
        if self.modal.is_some() {
            return Vec::new();
        }
        let Some(target) = next_approval_mode(
            self.approval_mode,
            self.config.auto_eligible,
            self.config.yolo_switcher,
        ) else {
            self.warn_mode(
                "Auto is unavailable with a sandbox, and YOLO is disabled in the approval switcher.",
            );
            return Vec::new();
        };
        if target == ApprovalMode::Auto && !self.has_auto_mode_notice() {
            self.modal = Some(Modal::AutoNotice { approve: false });
            return Vec::new();
        }
        if target == ApprovalMode::Yolo && !self.has_yolo_acknowledgement() {
            self.modal = Some(Modal::YoloNotice);
            return Vec::new();
        }
        vec![Effect::ApplyApprovalMode { mode: target, approve: false }]
    }

    /// `/manual`, `/auto`, `/yolo`: Python's `_handle_approval_mode_command`.
    pub(super) fn approval_mode_command(&mut self, target: ApprovalMode) -> Vec<Effect> {
        if self.approval_mode == target {
            let mut message = format!("Already in {} mode.", target.title());
            if target == ApprovalMode::Auto {
                message.push_str("\nUse /auto model to switch classifier models.");
            }
            self.notify(message, Severity::Information, 5);
            return Vec::new();
        }
        if target == ApprovalMode::Auto && !self.config.auto_eligible {
            self.warn_mode("Auto is unavailable with a sandbox.");
            return Vec::new();
        }
        if target == ApprovalMode::Auto && !self.has_auto_mode_notice() {
            self.modal = Some(Modal::AutoNotice { approve: false });
            return Vec::new();
        }
        if target == ApprovalMode::Yolo {
            if !self.config.yolo_switcher {
                self.warn_mode("YOLO is disabled in the approval switcher.");
                return Vec::new();
            }
            if !self.has_yolo_acknowledgement() {
                self.modal = Some(Modal::YoloNotice);
                return Vec::new();
            }
        }
        vec![Effect::ApplyApprovalMode { mode: target, approve: false }]
    }

    /// Python's `_auto_usage_text`.
    pub fn auto_usage_text(&self) -> String {
        format!(
            "Usage:\n  /auto                      Switch to Auto approval mode\n  \
             /auto model                Pick the Auto classifier model\n  \
             /auto model <provider:model>\n  \
             /auto model clear          Reuse the main agent model\n\n\
             Auto reviews gated actions with a classifier model. It currently uses {}. \
             A weaker model makes that review weaker; actions it cannot review are denied, \
             and repeated review failures fall back to your approval.\n\n\
             Changes here apply to this session only. For a persistent choice, press Ctrl+S \
             in the `/auto model` picker or set `[models].auto_classifier` in config.toml.",
            self.auto_classifier_label()
        )
    }

    /// `/auto`: Python's `_handle_auto_command`.
    pub(super) fn auto_command(&mut self, command: &str) -> Vec<Effect> {
        let trimmed = command.trim();
        let remainder = trimmed.get("/auto".len()..).unwrap_or_default().trim();
        if remainder.is_empty() {
            return self.approval_mode_command(ApprovalMode::Auto);
        }
        let (subcommand, arg) = remainder.split_once(' ').unwrap_or((remainder, ""));
        self.mount(Entry::User { text: trimmed.to_owned(), cancelled: false });
        if !subcommand.eq_ignore_ascii_case("model") {
            let usage = self.auto_usage_text();
            self.mount(Entry::App(usage));
            return Vec::new();
        }
        let arg = arg.trim();
        if arg.is_empty() {
            let (provider, model) = match &self.auto_classifier {
                Some(spec) => match spec.split_once(':') {
                    Some((p, m)) => (p.to_owned(), m.to_owned()),
                    None => (String::new(), spec.clone()),
                },
                None => (self.provider.clone(), self.model.clone()),
            };
            // Ctrl+S toggles `[models].auto_classifier`
            // (Python's `AUTO_CLASSIFIER_DEFAULT_SCOPE`).
            let mut picker = ModelPicker::new(
                &provider,
                &model,
                self.config.auto_classifier.clone(),
                self.glyphs,
            );
            picker.default_hint = "set classifier default";
            self.modal = Some(Modal::ClassifierModels(picker));
            return Vec::new();
        }
        if arg.eq_ignore_ascii_case("clear") {
            return self.set_classifier(None);
        }
        self.set_classifier(Some(arg.to_owned()))
    }

    /// Python's `_set_auto_classifier_model` before the host resolves it.
    pub(super) fn set_classifier(&mut self, spec: Option<String>) -> Vec<Effect> {
        match spec {
            Some(spec) => {
                let spec = spec.strip_prefix(':').unwrap_or(&spec).to_owned();
                if spec.is_empty() {
                    self.mount(Entry::Error(
                        "Auto classifier model must not be empty. Use `/auto model clear` to review with the main agent model.".into(),
                    ));
                    return Vec::new();
                }
                vec![Effect::SetClassifier(Some(spec))]
            }
            None if self.auto_classifier.is_none() && self.classifier_cleared => {
                self.mount(Entry::App(
                    "Auto classifier model already uses the main agent model.".into(),
                ));
                Vec::new()
            }
            None => vec![Effect::SetClassifier(None)],
        }
    }

    /// The host set the classifier (Python's tail of
    /// `_set_auto_classifier_model`).
    pub fn classifier_set(&mut self, result: Result<ClassifierChange, String>) {
        let change = match result {
            Ok(change) => change,
            Err(error) => {
                self.mount(Entry::Error(error));
                return;
            }
        };
        if let Some(display) = &change.display
            && change.no_structured_output
        {
            self.mount(Entry::App(format!(
                "{display} does not advertise structured output. Auto asks the classifier for a structured verdict, so reviews may fail — those actions are denied, and repeated failures fall back to your approval."
            )));
        }
        let unchanged = change.display.is_some() && change.display == self.auto_classifier;
        self.classifier_cleared = change.display.is_none();
        self.auto_classifier = change.display.clone();
        let message = match change.display {
            Some(display) => {
                let revalidated = if unchanged { " (revalidated)" } else { "" };
                format!(
                    "Auto classifier model set to {display}{revalidated}; it reviews gated actions from the next turn, for this session. Press Ctrl+S in the `/auto model` picker, or set `[models].auto_classifier` in config.toml, to make it the default."
                )
            }
            None => "Auto classifier model cleared for this session; reviews use the main agent model again. A classifier in config.toml or the environment applies again next launch.".into(),
        };
        self.mount(Entry::App(message));
    }

    /// The "(a)" option: Python's `_on_auto_approve_enabled` before the
    /// actions are approved.
    pub(super) fn enable_auto_from_approval(&mut self) -> Vec<Effect> {
        if !self.config.auto_eligible {
            self.warn_mode("Auto is unavailable with a sandbox.");
            return Vec::new();
        }
        if !self.has_auto_mode_notice() {
            self.modal = Some(Modal::AutoNotice { approve: true });
            return Vec::new();
        }
        vec![Effect::ApplyApprovalMode { mode: ApprovalMode::Auto, approve: true }]
    }

    /// "Switch to Manual (a)" of an Auto fallback: Python's
    /// `_switch_to_manual_from_fallback`, then the approval asks again.
    pub(super) fn switch_to_manual_from_fallback(&mut self) -> Vec<Effect> {
        self.switch_manual_pending = true;
        vec![Effect::ApplyApprovalMode { mode: ApprovalMode::Manual, approve: false }]
    }

    /// Keys of the YOLO and Auto notices.
    pub(super) fn notice_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        match self.modal {
            Some(Modal::YoloNotice) => match key.code {
                KeyCode::Enter => {
                    self.modal = None;
                    let saved = self
                        .config
                        .approval_state
                        .as_deref()
                        .is_some_and(save_yolo_acknowledgement);
                    if !saved {
                        self.warn_mode(
                            "YOLO acknowledgement could not be saved; staying in the current mode.",
                        );
                        return Vec::new();
                    }
                    vec![Effect::ApplyApprovalMode { mode: ApprovalMode::Yolo, approve: false }]
                }
                KeyCode::Char('m') | KeyCode::Char('M') => {
                    self.modal = None;
                    if self.approval_mode == ApprovalMode::Manual {
                        return Vec::new();
                    }
                    vec![Effect::ApplyApprovalMode { mode: ApprovalMode::Manual, approve: false }]
                }
                KeyCode::Esc => {
                    self.modal = None;
                    self.notify("Stayed in the current approval mode.", Severity::Information, 5);
                    Vec::new()
                }
                _ => Vec::new(),
            },
            Some(Modal::AutoNotice { approve }) => match key.code {
                KeyCode::Enter => {
                    self.modal = None;
                    let saved =
                        self.config.approval_state.as_deref().is_some_and(save_auto_mode_notice);
                    if !saved && !approve {
                        self.warn_mode(
                            "Auto notice could not be saved; staying in the current mode.",
                        );
                        return Vec::new();
                    }
                    vec![Effect::ApplyApprovalMode { mode: ApprovalMode::Auto, approve }]
                }
                KeyCode::Esc => {
                    self.modal = None;
                    Vec::new()
                }
                _ => Vec::new(),
            },
            _ => Vec::new(),
        }
    }

    /// The host applied (or refused) a mode: Python's `_set_approval_mode`
    /// after `_write_live_approval_mode`.
    pub fn approval_mode_applied(
        &mut self,
        mode: ApprovalMode,
        approve: bool,
        result: Result<(), String>,
    ) -> Vec<Effect> {
        let switch_manual = std::mem::take(&mut self.switch_manual_pending);
        if result.is_err() {
            match mode {
                ApprovalMode::Auto if approve => self.warn_mode(
                    "Auto could not be persisted; this approval remains pending in Manual.",
                ),
                ApprovalMode::Auto => {
                    self.warn_mode("Auto could not be persisted; remaining in Manual.")
                }
                ApprovalMode::Yolo => {
                    self.warn_mode("YOLO could not be persisted; remaining in the previous mode.")
                }
                ApprovalMode::Manual => {
                    // Python's `_force_interrupt_active_work`.
                    self.warn_mode(
                        "Manual could not be persisted; active work was cancelled and new runs are blocked.",
                    );
                    if self.agent_running {
                        self.approval = None;
                        return self.cancel_turn();
                    }
                }
            }
            return Vec::new();
        }
        self.approval_mode = mode;
        let mut effects = Vec::new();
        match mode {
            ApprovalMode::Auto => self.notify_auto_classifier_active(),
            // Python's `_warn_yolo_active(timeout=8)`, before anything else.
            ApprovalMode::Yolo => effects.push(Effect::WarnYolo { timeout: 8 }),
            ApprovalMode::Manual => {}
        }
        if approve {
            effects.extend(self.approve_pending());
        }
        if switch_manual && let Some(approval) = self.approval.take() {
            // Python answers the fallback with `switch_manual` decisions.
            let decisions: Vec<Value> =
                approval.requests.iter().map(|_| json!({"type": "switch_manual"})).collect();
            self.answers.insert(approval.interrupt_id, json!({ "decisions": decisions }));
            effects.extend(self.next_interrupt());
        }
        if self.goal_auto_accept_enabled()
            && let Some(review) = &self.goal_review
            && matches!(review.input, GoalReviewInput::Options)
        {
            let proposal = review.proposal.clone();
            self.goal_review = None;
            effects.extend(self.accept_proposal(proposal));
        }
        effects
    }

    /// Python's `_live_goal_proposal_auto_accept_enabled`.
    pub(super) fn goal_auto_accept_enabled(&self) -> bool {
        match self.approval_mode {
            ApprovalMode::Yolo => true,
            ApprovalMode::Auto => self.config.goal_auto_accept,
            ApprovalMode::Manual => false,
        }
    }
}

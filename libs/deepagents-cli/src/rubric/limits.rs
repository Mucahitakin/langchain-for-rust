//! Size limits of goal and rubric text, Python's `goal_state_limits`.

use std::fmt;

/// Python's `GOAL_OBJECTIVE_CHAR_LIMIT`: characters of one goal objective.
pub const GOAL_OBJECTIVE_CHAR_LIMIT: usize = 8_000;

/// Python's `RUBRIC_CHAR_LIMIT`: characters of one rubric or set of goal
/// acceptance criteria.
pub const RUBRIC_CHAR_LIMIT: usize = 12_000;

/// Python's `GOAL_APPLICATION_CHAR_LIMIT`: raw characters of an objective and
/// its criteria together.
pub const GOAL_APPLICATION_CHAR_LIMIT: usize = 12_000;

/// Python's `GOAL_STATUS_NOTE_CHAR_LIMIT`.
pub const GOAL_STATUS_NOTE_CHAR_LIMIT: usize = 4_000;

/// Python's `GOAL_NOTICE_TEXT_CHAR_LIMIT`.
pub const GOAL_NOTICE_TEXT_CHAR_LIMIT: usize =
    GOAL_APPLICATION_CHAR_LIMIT + GOAL_STATUS_NOTE_CHAR_LIMIT;

/// Python's `GoalStateSizeLabel`: what a [`GoalStateSizeError`] names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GoalStateSizeLabel {
    /// `Goal objective`.
    GoalObjective,
    /// `Rubric`.
    Rubric,
    /// `Goal status note`.
    GoalStatusNote,
    /// `Prior blocker`.
    PriorBlocker,
    /// `Goal objective and criteria combined`.
    Combined,
    /// `Goal-state notice text`.
    NoticeText,
}

impl GoalStateSizeLabel {
    /// The label as the user and the model see it.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::GoalObjective => "Goal objective",
            Self::Rubric => "Rubric",
            Self::GoalStatusNote => "Goal status note",
            Self::PriorBlocker => "Prior blocker",
            Self::Combined => "Goal objective and criteria combined",
            Self::NoticeText => "Goal-state notice text",
        }
    }
}

/// Goal or rubric text over a budget, Python's `GoalStateSizeError` (a
/// `ValueError`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoalStateSizeError {
    /// What is too long.
    pub label: GoalStateSizeLabel,
    /// Its characters.
    pub actual: usize,
    /// The most allowed.
    pub limit: usize,
}

impl GoalStateSizeError {
    /// The error; `actual` must exceed `limit`.
    pub fn new(label: GoalStateSizeLabel, actual: usize, limit: usize) -> Self {
        Self { label, actual, limit }
    }

    /// Characters to remove.
    pub fn excess(&self) -> usize {
        self.actual.saturating_sub(self.limit)
    }
}

impl fmt::Display for GoalStateSizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} is {} characters; maximum is {}. Remove at least {} characters.",
            self.label.as_str(),
            thousands(self.actual),
            thousands(self.limit),
            thousands(self.excess())
        )
    }
}

impl std::error::Error for GoalStateSizeError {}

/// Python's `f"{n:,}"`.
pub fn thousands(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Python's `len` of a string: code points.
pub fn py_len(text: &str) -> usize {
    text.chars().count()
}

/// Python's `html.escape(text, quote=False)`.
pub fn html_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            c => out.push(c),
        }
    }
    out
}

fn check(label: GoalStateSizeLabel, actual: usize, limit: usize) -> Result<(), GoalStateSizeError> {
    if actual > limit { Err(GoalStateSizeError::new(label, actual, limit)) } else { Ok(()) }
}

/// Python's `validate_goal_objective`.
///
/// # Errors
///
/// When the objective is longer than [`GOAL_OBJECTIVE_CHAR_LIMIT`].
pub fn validate_goal_objective(objective: &str) -> Result<(), GoalStateSizeError> {
    check(GoalStateSizeLabel::GoalObjective, py_len(objective), GOAL_OBJECTIVE_CHAR_LIMIT)
}

/// Python's `validate_rubric`.
///
/// # Errors
///
/// When the criteria are longer than [`RUBRIC_CHAR_LIMIT`].
pub fn validate_rubric(criteria: &str) -> Result<(), GoalStateSizeError> {
    check(GoalStateSizeLabel::Rubric, py_len(criteria), RUBRIC_CHAR_LIMIT)
}

/// Python's `validate_goal_application_total`.
///
/// # Errors
///
/// When both together are longer than [`GOAL_APPLICATION_CHAR_LIMIT`].
pub fn validate_goal_application_total(
    objective: &str,
    criteria: &str,
) -> Result<(), GoalStateSizeError> {
    check(
        GoalStateSizeLabel::Combined,
        py_len(objective) + py_len(criteria),
        GOAL_APPLICATION_CHAR_LIMIT,
    )
}

/// Python's `validate_goal_application_rendered_total`.
///
/// # Errors
///
/// When both, HTML-escaped, are longer than [`GOAL_NOTICE_TEXT_CHAR_LIMIT`].
pub fn validate_goal_application_rendered_total(
    objective: &str,
    criteria: &str,
) -> Result<(), GoalStateSizeError> {
    check(
        GoalStateSizeLabel::Combined,
        py_len(&html_escape(objective)) + py_len(&html_escape(criteria)),
        GOAL_NOTICE_TEXT_CHAR_LIMIT,
    )
}

/// Python's `validate_goal_application`.
///
/// # Errors
///
/// The first budget exceeded.
pub fn validate_goal_application(
    objective: &str,
    criteria: &str,
) -> Result<(), GoalStateSizeError> {
    validate_goal_objective(objective)?;
    validate_rubric(criteria)?;
    validate_goal_application_total(objective, criteria)?;
    validate_goal_application_rendered_total(objective, criteria)
}

/// Python's `validate_goal_objective_rendered`.
///
/// # Errors
///
/// When the escaped objective leaves no room for criteria.
pub fn validate_goal_objective_rendered(objective: &str) -> Result<(), GoalStateSizeError> {
    let rendered = py_len(&html_escape(objective));
    if rendered >= GOAL_NOTICE_TEXT_CHAR_LIMIT {
        return Err(GoalStateSizeError::new(
            GoalStateSizeLabel::GoalObjective,
            rendered,
            GOAL_NOTICE_TEXT_CHAR_LIMIT - 1,
        ));
    }
    Ok(())
}

/// Python's `validate_goal_status_note`; `prior_blocker` selects the
/// `Prior blocker` label.
///
/// # Errors
///
/// When the note is longer than [`GOAL_STATUS_NOTE_CHAR_LIMIT`].
pub fn validate_goal_status_note(
    note: &str,
    prior_blocker: bool,
) -> Result<(), GoalStateSizeError> {
    let label = if prior_blocker {
        GoalStateSizeLabel::PriorBlocker
    } else {
        GoalStateSizeLabel::GoalStatusNote
    };
    check(label, py_len(note), GOAL_STATUS_NOTE_CHAR_LIMIT)
}

/// Python's `validate_goal_notice_text`.
///
/// # Errors
///
/// The first budget exceeded.
pub fn validate_goal_notice_text(
    objective: Option<&str>,
    criteria: Option<&str>,
    status_note: Option<&str>,
    prior_blocker: Option<&str>,
) -> Result<(), GoalStateSizeError> {
    match (objective, criteria) {
        (Some(objective), Some(criteria)) => validate_goal_application(objective, criteria)?,
        (Some(objective), None) => validate_goal_objective(objective)?,
        (None, Some(criteria)) => validate_rubric(criteria)?,
        (None, None) => {}
    }
    if let Some(note) = status_note {
        validate_goal_status_note(note, false)?;
    }
    if let Some(note) = prior_blocker {
        validate_goal_status_note(note, true)?;
    }
    let total: usize = [objective, criteria, status_note, prior_blocker]
        .into_iter()
        .flatten()
        .map(|value| py_len(&html_escape(value)))
        .sum();
    check(GoalStateSizeLabel::NoticeText, total, GOAL_NOTICE_TEXT_CHAR_LIMIT)
}

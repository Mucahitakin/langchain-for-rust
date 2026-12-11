//! `--goal`, `--rubric`, `--rubric-model` and `--rubric-max-iterations`:
//! Python's rubric handling of `main.py`, `client/non_interactive.py`,
//! `agent.py`, `reliable_rubric.py`, `goal_rubric.py` and
//! `goal_state_limits.py`.
//!
//! - [`args`]: the command-line checks and `--rubric` text (`@path`).
//! - [`grader`]: the grader middleware for the agent builder.
//! - [`render`]: the headless lines of the grader's stream events.
//! - [`goal`]: drafting, reviewing and starting a goal's criteria.
//! - [`limits`]: the size budgets.
//! - [`bounds`]: read-only repository inspection limits.

pub mod args;
pub mod bounds;
pub mod goal;
pub mod grader;
pub mod limits;
pub mod render;

pub use args::{
    HEADER_RUBRIC_SUFFIX, resolve_rubric_text, rubric_input, show_rubric_iterations,
    validate_goal_rubric_args, validate_rubric_resume_args,
};
pub use grader::{GraderRepository, RubricOptions, build_rubric_middleware};
pub use render::render_rubric_event;

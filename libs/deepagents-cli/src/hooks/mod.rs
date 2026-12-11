//! Hooks v2: user and project command handlers for lifecycle and tool
//! events, Python's `deepagents_code.hooks`.
//!
//! - [`config`]: `~/.deepagents/hooks.json` and the trusted project's
//!   `.deepagents/hooks.json`, validated, merged and hashed.
//! - [`trust`]: `hooks_trust.json`, session grants and the trust prompt.
//! - [`engine`]: the compiled snapshot, the presenter, the runtime.
//! - [`session`]: client events (`SessionStart`, `UserPromptSubmit`,
//!   `SessionEnd`, `PermissionRequest`, `Notification`, `PreCompact`).
//! - [`middleware`]: agent events (`PreToolUse`, `PostToolUse`,
//!   `PostToolUseFailure`, `SubagentStart`, `SubagentStop`, `Stop`).

pub mod config;
pub mod context;
pub mod engine;
pub mod middleware;
pub mod models;
pub mod reducer;
pub mod runner;
pub mod session;
pub mod tools;
pub mod trust;
pub mod wire;

pub use context::apply_hooks_context;
pub use engine::{HookPresenter, HooksRuntime, NoticeSeverity};
pub use middleware::HooksMiddleware;
pub use session::{
    ClientHookStop, HookOutcome, HookSessionIdentity, HooksManager, PromptOutcome, SharedIdentity,
};
pub use trust::{TrustCheck, WorkspaceTrust, check_project_hooks_trust};

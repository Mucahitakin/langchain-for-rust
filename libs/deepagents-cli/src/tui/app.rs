//! The state machine of the TUI, Python's `DeepAgentsApp` (`app.py`) with
//! the streaming of `tui/textual_adapter.py`. It holds no terminal and runs
//! nothing itself: keys and background results come in, [`Effect`]s go out,
//! and [`crate::tui::view`] draws it.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use langchain::Message;
use langchain::messages::{AiMessage, AiMessageChunk, ContentBlock, ContentDelta, ToolMessage};
use langgraph::Interrupt;
use serde_json::{Map, Value, json};

mod agents;
mod approval_mode;
mod auth;
mod btw;
mod cold_cache;
mod context;
mod cost;
mod custom;
mod debug;
mod display;
mod effort;
mod goal;
mod goal_state;
mod install;
mod mcp;
mod notifications;
mod offload;
mod plugins;
mod reload;
mod rename;
mod rubric;
mod theme_picker;
mod tools;
mod update_modal;

pub use agents::{AgentPicker, AgentSwitch};
pub use auth::{AuthManager, AuthPrompt, CodexEvent, CodexScreen, PromptField, PromptOrigin};
pub use context::ContextUsage;
pub use mcp::{
    INLINE_TEXT_LIMIT, McpLogin, McpLoginEvent, McpReconnectPrompt, McpRow, McpState, McpViewer,
    can_start_login, sanitize_inline,
};
pub use notifications::NotificationCenter;
pub use offload::OffloadState;
pub use plugins::{
    ClosePhase, PluginEvent, PluginManager, PluginOp, PluginOption, PluginTab, PluginView,
    auto_update_messages,
};
pub use reload::ReloadReport;
pub use theme_picker::ThemePicker;
pub use update_modal::{
    HeaderState, UpdateAvailableModal, UpdateCheck, UpdateInstallEvent, UpdateProgress,
    debug_install_steps, format_update_summary, sandbox_display_name, stale_install_sub_title,
};

pub use approval_mode::ClassifierChange;
pub use btw::{BtwExchange, BtwScreen};
/// Python's `COLD_CACHE_WARNING_THRESHOLD_USD_DEFAULT`.
pub const COLD_CACHE_THRESHOLD_DEFAULT: f64 = cold_cache::COLD_CACHE_WARNING_THRESHOLD_USD_DEFAULT;
pub use cold_cache::{
    CacheHandoffOutcome, CacheModalRequest, CacheSettings, CacheState, ColdCacheChoice,
    ColdCacheModal, EndpointKwargs, Estimate, cache_prompt_mode, handoff_seed_text,
};
pub use custom::{format_rubric_details, format_rubric_event};
pub use debug::{DebugConsole, filter_options, record_matches_filter};
pub use display::UiToggle;
pub use effort::EffortSelector;
pub use goal::{GOAL_REVIEW_LABELS, GoalReviewInput, GoalReviewState, goal_usage_text};
pub use rename::NameOutcome;
pub use rubric::GraderChange;

use crate::rubric::goal::{GoalCriteriaRequest, PendingGoalProposal};
use crate::threads::ThreadInfo;
use crate::tui::commands::{self, SlashCommand};
use crate::tui::files::{ApprovalBody, FileDiff, FileOp, approval_body};
use crate::tui::glyphs::TuiGlyphs;
use crate::tui::history::History;
use crate::tui::input::{Editor, InputMode};
use crate::tui::pickers::{ModelPicker, PickerOutcome, ThreadPicker};
use crate::tui::prompt_search::SearchOutcome;
use crate::tui::text::{
    detect_dangerous_unicode, format_token_count, iter_string_values, summarize_issues,
};
use crate::tui::tool_display::{self, TIMED_SUCCESS_TOOLS};

/// Settings of a session, fixed at launch.
#[derive(Debug, Clone)]
pub struct AppConfig {
    /// `deepagents-code` version.
    pub version: String,
    /// SDK version for `/version`.
    pub sdk_version: String,
    /// Model provider.
    pub provider: String,
    /// Model name.
    pub model: String,
    /// Context window of the model.
    pub context_limit: Option<u64>,
    /// Working directory.
    pub cwd: PathBuf,
    /// Home directory, for `~` paths.
    pub home: Option<PathBuf>,
    /// Git branch.
    pub branch: Option<String>,
    /// The thread.
    pub thread_id: String,
    /// The agent.
    pub assistant_id: String,
    /// The agent's directory, for `/memories/` paths.
    pub agent_dir: Option<PathBuf>,
    /// Glyphs.
    pub glyphs: TuiGlyphs,
    /// `DEEPAGENTS_CODE_SPLASH_SHOW_MODEL`.
    pub show_model: bool,
    /// `DEEPAGENTS_CODE_SPLASH_SHOW_CWD`.
    pub show_cwd: bool,
    /// `DEEPAGENTS_CODE_DEBUG`.
    pub debug: bool,
    /// `DEEPAGENTS_CODE_EXPERIMENTAL`.
    pub experimental: bool,
    /// `DEEPAGENTS_CODE_HIDE_SPLASH_VERSION`.
    pub hide_version: bool,
    /// `DEEPAGENTS_CODE_HIDE_CWD`.
    pub hide_cwd: bool,
    /// `DEEPAGENTS_CODE_HIDE_GIT_BRANCH`.
    pub hide_branch: bool,
    /// Python's `newline_shortcut()`.
    pub newline_shortcut: String,
    /// `$VISUAL` or `$EDITOR`.
    pub editor: Option<String>,
    /// Start in YOLO mode (`--yolo`).
    pub yolo: bool,
    /// `-m`: sent at startup.
    pub initial_prompt: Option<String>,
    /// The default model of the configuration.
    pub default_model: Option<String>,
    /// The thread is resumed: load its messages at startup.
    pub resumed: bool,
    /// `--goal`: run `/goal <objective>` at startup.
    pub initial_goal: Option<String>,
    /// `--skill`: invoke the skill at startup, with `-m` as its request.
    pub initial_skill: Option<String>,
    /// `approval.json` of the YOLO acknowledgement and the Auto notice.
    pub approval_state: Option<PathBuf>,
    /// Classifier-backed Auto can be selected (no sandbox, and the agent
    /// takes the mode at run time).
    pub auto_eligible: bool,
    /// Start in Auto (Python's resolved `startup.mode`).
    pub start_auto: bool,
    /// `startup.yolo_switcher`.
    pub yolo_switcher: bool,
    /// `goals.auto_accept_criteria`: Auto accepts goal criteria unreviewed.
    pub goal_auto_accept: bool,
    /// The configured Auto classifier spec; `None` reviews with the main
    /// agent model.
    pub auto_classifier: Option<String>,
    /// The resolved summary model spec (`""`: the main model), Python's
    /// `summarization_model` argument.
    pub summarization_model: Option<String>,
    /// `[models].summarization_default`.
    pub summarization_default: Option<String>,
    /// `DEEPAGENTS_CODE_SHOW_HEADER` is truthy.
    pub show_header: bool,
    /// The installed release's age in days when Python's
    /// `is_installation_stale()` holds at launch.
    pub stale_install_days: Option<i64>,
    /// `--sandbox` provider (Python's `_sandbox_type`).
    pub sandbox: Option<String>,
    /// `DEEPAGENTS_CODE_AUTO_CLASSIFIER_MODEL` is set.
    pub auto_classifier_env_override: bool,
    /// Python's `[ui]` display preferences: `show_scrollbar`,
    /// `show_message_timestamps` and `show_diff_line_numbers`.
    pub display: crate::tui::DisplayPrefs,
    /// Python's `warnings.session_cost_threshold_usd` (0 or less disables).
    pub session_cost_threshold_usd: f64,
    /// Python's `warnings.cold_cache_min_delta_usd`
    /// (`_cold_cache_warning_threshold_usd`; 0 disables the warnings).
    pub cold_cache_threshold_usd: f64,
    /// The active theme, Python's `_load_theme_preference`.
    pub theme: String,
    /// The theme registry.
    pub themes: crate::configuration::ThemeRegistry,
    /// `TERM_PROGRAM`, for per-terminal theme defaults.
    pub term_program: Option<String>,
    /// The profile directory holding the agents (`~/.deepagents`).
    pub agents_root: Option<PathBuf>,
    /// The program name, Python's `invoked_name()`.
    pub prog: String,
    /// Why the launch-time resume was refused (Python's
    /// `ResumeBlockedScreen`); the session starts on a new thread.
    pub resume_blocked: Option<String>,
    /// A launch toast, such as the skipped occupied threads.
    pub launch_notice: Option<String>,
    /// Python's `_load_terminal_default`.
    pub terminal_default: Option<String>,
    /// Missing optional tools at launch (Python's
    /// `_check_optional_tools_background`), posted as actionable toasts.
    pub startup_notifications: Vec<crate::notifications::PendingNotification>,
    /// The managed ripgrep install's toasts: `(is_error, text, seconds)`.
    pub tool_toasts: Vec<crate::optional_tools::ToolToast>,
    /// `config.toml` as Python's `PATHS.display` shows it.
    pub config_display: String,
    /// `DEEPAGENTS_CODE_DEBUG_NOTIFICATIONS` is set.
    pub debug_notifications: bool,
    /// The agent was built with a Tavily key (Python's
    /// `credentials.has_tavily`).
    pub has_tavily: bool,

    /// The MCP servers of the session (Python's `_mcp_server_info`).
    pub mcp_servers: Vec<crate::mcp::tools::McpServerInfo>,
    /// `--no-mcp` (Python's `_mcp_preload_kwargs is None`).
    pub mcp_disabled: bool,
    /// `DEEPAGENTS_CODE_OFFLINE`.
    pub offline: bool,
}

pub use crate::tui::approval_state::ApprovalMode;

/// Python's `_strip_frontmatter`.
pub fn strip_frontmatter(text: &str) -> String {
    let stripped = text.trim_start();
    if !stripped.starts_with("---") {
        return text.to_owned();
    }
    match stripped.get(3..).and_then(|rest| rest.find("\n---")) {
        Some(end) => stripped[3 + end + 4..].trim_start_matches('\n').to_owned(),
        None => text.to_owned(),
    }
}

/// Status of a tool row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolStatus {
    /// Waiting (for approval).
    Pending,
    /// Executing.
    Running,
    /// Done.
    Success,
    /// Failed.
    Error,
    /// Rejected by the user.
    Rejected,
    /// Not run.
    Skipped,
}

/// A tool call in the transcript, Python's `ToolCallMessage`.
#[derive(Debug, Clone)]
pub struct ToolRow {
    /// Call identifier.
    pub id: String,
    /// Tool name.
    pub name: String,
    /// Arguments.
    pub args: Map<String, Value>,
    /// Status.
    pub status: ToolStatus,
    /// Result text.
    pub output: String,
    /// Output expanded.
    pub expanded: bool,
    /// When it started running.
    pub started: Option<Instant>,
    /// Duration of a timed tool.
    pub duration: Option<f64>,
    /// Reason of a rejection.
    pub reject_reason: Option<String>,
    /// Replaced by the diff after it.
    pub superseded: bool,
}

/// Something in the transcript.
#[derive(Debug, Clone)]
pub enum Entry {
    /// The welcome banner.
    Welcome,
    /// Python's `RubricResultMessage`: a grader verdict with details.
    Rubric {
        /// The one-line verdict.
        summary: String,
        /// The grader details.
        details: String,
        /// The details are shown.
        expanded: bool,
    },
    /// Python's `SkillMessage` of a `/skill:` invocation.
    Skill {
        /// The skill.
        name: String,
        /// The user request.
        args: String,
        /// The skill's description, once pinned.
        description: String,
        /// The `SKILL.md` body without frontmatter, once pinned.
        body: String,
        /// The body is expanded.
        expanded: bool,
    },
    /// Python's `UserMessage`.
    User {
        /// The submitted text with its mode prefix.
        text: String,
        /// Interrupted turn.
        cancelled: bool,
    },
    /// Python's `AssistantMessage` (markdown).
    Assistant {
        /// Markdown source.
        text: String,
        /// Output of a `!` command rather than the agent.
        local_only: bool,
        /// Still streaming.
        streaming: bool,
    },
    /// Python's `ReasoningMessage`.
    Reasoning {
        /// The reasoning.
        text: String,
        /// Shown.
        expanded: bool,
    },
    /// Python's `ToolCallMessage`.
    Tool(ToolRow),
    /// Python's `DiffMessage`.
    Diff(FileDiff),
    /// Python's `AppMessage`.
    App(String),
    /// Python's `AppMessage(..., markdown=True)`.
    AppMarkdown(String),
    /// Python's `AppMessage` of `/help`: dim italic body with a link.
    Help(String),
    /// Python's `ErrorMessage`.
    Error(String),
}

/// A toast, Python's `notify`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Toast {
    /// Python's `Notification.identity`.
    pub id: u64,
    /// The bold first line, Python's toast `title`.
    pub title: Option<String>,
    /// Text.
    pub text: String,
    /// `information`, `warning` or `error`.
    pub severity: Severity,
    /// When it goes away.
    pub until: Instant,
}

/// Severity of a toast.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    /// Information.
    Information,
    /// Warning.
    Warning,
    /// Error.
    Error,
}

/// An open approval prompt, Python's `ApprovalMenu`.
#[derive(Debug, Clone)]
pub struct Approval {
    /// The interrupt answered.
    pub interrupt_id: String,
    /// `action_requests`: `(name, args, description)`.
    pub requests: Vec<(String, Map<String, Value>, Option<String>)>,
    /// Bodies of the non-minimal tools.
    pub bodies: Vec<ApprovalBody>,
    /// Selected option.
    pub selected: usize,
    /// The command is expanded (`e`).
    pub expanded: bool,
    /// The reject reason input is open, with its text.
    pub reason: Option<Editor>,
    /// Security warnings.
    pub warnings: Vec<String>,
    /// Python's `_show_auto_option`.
    pub show_auto_option: bool,
}

impl Approval {
    /// Option labels, Python's `_build_options`.
    pub fn options(&self) -> Vec<String> {
        let count = self.requests.len();
        let (approve, reject) = if count == 1 {
            ("Approve (y)".to_owned(), "Reject (n)".to_owned())
        } else {
            (format!("Approve all {count} (y)"), format!("Reject all {count} (n)"))
        };
        let mut options = vec![approve];
        if self.show_auto_option {
            options.push(if self.is_auto_fallback() {
                "Switch to Manual (a)".to_owned()
            } else {
                "Enable Auto for this thread (a)".to_owned()
            });
        }
        options.push(reject);
        options
    }

    /// Python's `_is_auto_fallback`: the classifier handed the call to a
    /// person.
    pub fn is_auto_fallback(&self) -> bool {
        self.requests
            .iter()
            .any(|(_, _, d)| d.as_deref().is_some_and(|d| d.starts_with("Auto human fallback")))
    }

    /// All requests are `execute` (Python's `_MINIMAL_TOOLS`).
    pub fn is_minimal(&self) -> bool {
        self.requests.iter().all(|(name, _, _)| name == "execute")
    }

    /// Python's `_check_expandable_command`.
    pub fn has_expandable_command(&self) -> bool {
        self.requests.len() == 1
            && self.requests[0].0 == "execute"
            && is_command_too_long(&command_of(&self.requests[0].1))
    }
}

/// The `command` argument as Python's `str()`.
pub fn command_of(args: &Map<String, Value>) -> String {
    args.get("command").map(crate::tui::text::py_str).unwrap_or_default()
}

/// Python's `_is_command_too_long`.
pub fn is_command_too_long(command: &str) -> bool {
    command.chars().count() > 120 || command.matches('\n').count() + 1 > 5
}

/// Python's `_truncate_command`.
pub fn truncate_command(command: &str, ellipsis: &str) -> String {
    let lines: Vec<&str> = command.split('\n').collect();
    let mut truncated = lines.len() > 5;
    let mut command = if truncated { lines[..5].join("\n") } else { command.to_owned() };
    if command.chars().count() > 120 {
        command = command.chars().take(120).collect();
        truncated = true;
    }
    if truncated { format!("{command}{ellipsis}") } else { command }
}

/// A modal screen.
#[derive(Debug)]
pub enum Modal {
    /// Python's `ColdCacheWarningScreen`.
    ColdCache(Box<ColdCacheModal>),
    /// Python's `NotificationCenterScreen` (with its detail modal).
    Notifications(NotificationCenter),
    /// Python's `AuthManagerScreen`.
    AuthManager(AuthManager),
    /// Python's `UpdateAvailableScreen`.
    UpdateAvailable(UpdateAvailableModal),
    /// Python's `MCPViewerScreen`.
    Mcp(McpViewer),
    /// Python's `PluginManagerScreen`.
    Plugins(Box<PluginManager>),
    /// The MCP reconnect prompts.
    McpReconnect(McpReconnectPrompt),
    /// Python's `RestartPromptScreen`.
    RestartPrompt {
        /// The subject.
        label: String,
        /// The past-tense verb.
        verb: String,
        /// The explanation.
        body: String,
    },
    /// Python's `CostBreakdownScreen`, rebuilt while open.
    CostBreakdown,
    /// Python's `ContextUsageScreen`.
    Context(ContextUsage),
    /// Python's `InstallPackageConfirmScreen`: the package.
    InstallPackage(String),
    /// Python's `ThemeSelectorScreen`.
    Theme(ThemePicker),
    /// Python's `AgentSelectorScreen`.
    Agents(AgentPicker),
    /// Python's `CwdSwitchPromptScreen` (abort mode `thread_switch`).
    CwdSwitch {
        /// The thread to resume.
        thread: String,
        /// The agent owning it.
        agent: String,
        /// The thread's directory.
        target: PathBuf,
        /// Switching would refresh project settings.
        settings_change: bool,
    },
    /// Python's `ResumeBlockedScreen`: the reason and the highlighted
    /// choice (0 new session, 1 exit).
    ResumeBlocked(String, usize),
    /// Python's `ThreadAgentSwitchPromptScreen`.
    ThreadAgentSwitch {
        /// The thread to resume.
        thread: String,
        /// The agent owning it.
        agent: String,
    },
    /// Python's `SessionCostWarningScreen`.
    CostWarning {
        /// The thread's estimated cost.
        cost_usd: f64,
        /// The configured threshold.
        threshold: f64,
    },
    /// `/threads`.
    Threads(ThreadPicker),
    /// `/model`.
    Models(ModelPicker),
    /// Python's `YoloModeNoticeScreen`.
    YoloNotice,
    /// Python's `AutoModeNoticeScreen`; `approve` answers the open approval
    /// once Auto is active (its "(a)" option).
    AutoNotice {
        /// Approve the pending actions after switching.
        approve: bool,
    },
    /// `/auto model` picker (Python's classifier `ModelSelectorScreen`).
    ClassifierModels(ModelPicker),
    /// `/rubric model` or `/goal model` without a model: the picker and
    /// the source command.
    GraderModels(ModelPicker, &'static str),
    /// `/offload model` picker (Python's summarization
    /// `ModelSelectorScreen`).
    SummaryModels(ModelPicker),
    /// Python's `DebugConsoleScreen`.
    DebugConsole(DebugConsole),
    /// Python's `PromptClipboardScreen` (the second Ctrl+R).
    PromptClipboard(crate::tui::prompt_search::PromptSearch),
    /// Python's `ThreadNameScreen`.
    ThreadName(rename::ThreadNameEditor),
    /// Python's `BtwScreen`.
    Btw(btw::BtwScreen),
    /// Python's `EffortSelectorScreen`.
    Effort(effort::EffortSelector),
    /// Python's `SkillTrustScreen` for a `skill_trust` interrupt.
    SkillTrust {
        /// The interrupt answered.
        interrupt_id: String,
        /// The skill.
        skill: String,
        /// Its directory.
        directory: String,
    },
}

/// What starts a turn.
#[derive(Debug, Clone, PartialEq)]
pub enum TurnInput {
    /// A prompt, with buffered `!` output to write first.
    Prompt {
        /// The message.
        text: String,
        /// `<user_shell_command>` messages from `!` commands.
        shell_context: Vec<String>,
        /// A `/skill:` invocation: the envelope's `additional_kwargs` and
        /// the pinned skill name.
        skill: Option<(Map<String, Value>, String)>,
    },
    /// Answers to interrupts by identifier.
    Resume(BTreeMap<String, Value>),
    /// A goal continuation, Python's `_continue_goal_work`: the hidden
    /// message that resumes work after a goal transition.
    Goal(Box<Message>),
}

/// Work for the runtime.
#[derive(Debug, Clone, PartialEq)]
pub enum Effect {
    /// Python's `HooksManager.notify` of a client notification.
    HookNotify {
        /// The notification kind.
        kind: crate::hooks::models::NotificationKind,
        /// The message.
        message: String,
        /// The title.
        title: String,
    },
    /// Python's `_suppress_cold_cache_warning`: `cold-cache` into
    /// `[warnings].suppress`.
    SuppressColdCache,
    /// Python's `_handoff_expired_cache`: summarize `thread_id` and seed a
    /// new thread with the summary.
    CacheHandoff {
        /// The expired thread.
        thread_id: String,
        /// The child's `_model_spec`.
        model_spec: String,
        /// The child's `_model_params`.
        model_params: Map<String, Value>,
        /// The buffered `!` command context, saved to the expired thread
        /// first (Python's `_persist_shell_for_handoff`).
        shell_messages: Vec<String>,
    },
    /// Esc during the handoff.
    CancelCacheHandoff,
    /// Python's server offload of `thread_id` (`automatic`: idle cache
    /// maintenance).
    Offload {
        /// The app's offload generation.
        generation: u64,
        /// The thread.
        thread_id: String,
        /// Idle maintenance.
        automatic: bool,
    },
    /// Cancels the running offload.
    CancelOffload,
    /// `/offload model` (`None`: the main model).
    SetSummaryModel(Option<String>),
    /// Save (or clear) `[models].summarization_default`.
    SetDefaultSummarization(Option<String>),
    /// Read the suppressed warning keys (Python's `_load_suppressed`).
    LoadSuppressedWarnings,
    /// Python's `_warn_yolo_active`: the YOLO toast unless `"yolo"` is
    /// suppressed (an unreadable config fails open).
    WarnYolo {
        /// Seconds on screen.
        timeout: u64,
    },
    /// Build the `/auth` manager's rows.
    LoadAuthRows,
    /// Start the ChatGPT browser sign-in, Python's `CodexAuthScreen` worker.
    CodexLogin,
    /// Cancel the running ChatGPT sign-in.
    CodexLoginCancel,
    /// Read the ChatGPT sign-in for Python's `CodexSignedInScreen`.
    CodexStatus,
    /// Sign out of ChatGPT, Python's `openai_codex.logout`.
    CodexLogout,
    /// Python's `_check_for_updates` (in the background).
    CheckForUpdates {
        /// The hourly recheck (bypasses the cache).
        periodic: bool,
    },
    /// Python's `mark_update_notified`.
    MarkUpdateNotified(String),
    /// Python's `clear_update_notified`.
    ClearUpdateNotified,
    /// The update entry's "Install now".
    InstallUpdate {
        /// The registry key.
        key: String,
        /// The version.
        latest: String,
        /// The upgrade command.
        command: String,
    },
    /// Python's `_start_mcp_login` worker.
    McpLogin {
        /// The server.
        server: String,
    },
    /// Cancel the running MCP login.
    McpLoginCancel,
    /// A `/plugins` operation.
    Plugins(PluginOp),
    /// The login prompt's answer.
    McpLoginInput(String),
    /// Python's `set_server_disabled` for the F2 toggle (the flip of the
    /// current state).
    ToggleMcpDisabled {
        /// The server.
        server: String,
    },
    /// Probe a provider's credentials for the key prompt.
    ProbeAuth {
        /// The provider or service.
        provider: String,
        /// Its key variable, when known.
        env_var: Option<String>,
        /// Where the prompt opens from.
        origin: PromptOrigin,
    },
    /// Store a key (Python's `auth_store.set_stored_key`).
    SaveCredential {
        /// The provider.
        provider: String,
        /// The key.
        key: String,
        /// The endpoint.
        base_url: Option<String>,
        /// The LangSmith project.
        project: Option<String>,
    },
    /// Remove a stored key.
    DeleteCredential {
        /// The provider.
        provider: String,
    },
    /// The prompt's Ctrl+R: reload settings from the environment.
    ReloadAuthEnv {
        /// The provider.
        provider: String,
        /// Its credentials were missing.
        was_blocking: bool,
    },
    /// Persist a notification-settings checkbox (Python's
    /// `suppress_warning` / `unsuppress_warning`).
    SaveWarningToggle {
        /// The warning key.
        key: String,
        /// The new checkbox value: shown.
        enabled: bool,
    },
    /// The SUPPRESS action of a missing-tool notice.
    SuppressNotification {
        /// The registry key.
        key: String,
        /// The warning key (the tool).
        tool: String,
    },
    /// Python's `open_url_async`.
    OpenUrl {
        /// The URL.
        url: String,
        /// The toast once the browser accepted it.
        opened: Option<String>,
    },
    /// Run the agent.
    Turn {
        /// The thread.
        thread_id: String,
        /// The input.
        input: TurnInput,
    },
    /// Stop the running turn.
    CancelTurn,
    /// Run a `!` command.
    Shell {
        /// The command.
        command: String,
    },
    /// Stop the running `!` command.
    CancelShell,
    /// Load the threads of the picker.
    LoadThreads,
    /// Delete a thread.
    DeleteThread(String),
    /// Load the messages of a thread for display.
    LoadThread(String),
    /// Switch the model (`provider:model`).
    SwitchModel(String),
    /// Save (or clear) the default model.
    SetDefaultModel(Option<String>),
    /// Save (or clear) `[models].auto_classifier`.
    SetDefaultClassifier(Option<String>),
    /// Copy to the clipboard.
    Copy(String),
    /// Edit text in `$EDITOR`.
    OpenEditor(String),
    /// Ring the bell.
    Bell,
    /// `/tools`: enumerate the built-in tools of the session.
    ListTools,
    /// `/update [--prerelease] [--deps]`.
    Update {
        /// `--prerelease`.
        prerelease: bool,
        /// `--deps`.
        deps_only: bool,
    },
    /// `/auto-update`.
    ToggleAutoUpdate,
    /// Python's `_start_thread_name_generation`.
    GenerateThreadName {
        /// The thread named.
        thread_id: String,
        /// After a first response rather than `/rename`.
        automatic: bool,
        /// Python's `_thread_name_revision` when it started.
        revision: u64,
    },
    /// `/effort` without arguments: resolve the selector's context.
    OpenEffortSelector {
        /// The command, echoed when the selector cannot open.
        command: String,
    },
    /// Python's `_set_effort_override`; `spec` is the selector's model,
    /// which must still be active.
    SetEffort {
        /// The effort label or a clear token.
        effort: String,
        /// The model the selector showed.
        spec: Option<String>,
    },
    /// `/btw`: Python's `_has_conversation_messages` before the screen opens.
    CheckBtw {
        /// The thread.
        thread_id: String,
        /// The question typed after `/btw`.
        question: String,
    },
    /// Python's `abtw`: answer a side question in a detached task.
    AskBtw {
        /// The thread.
        thread_id: String,
        /// The question.
        question: String,
        /// Completed exchanges of the side conversation.
        history: Vec<(String, String)>,
        /// Identifies the generation.
        generation: u64,
    },
    /// Python's `_sync_status_model`: the effort label and `/effort` hint.
    SyncStatusModel,
    /// Python's `_reset_thread_usage` from the loaded thread's checkpoint.
    RestoreThreadUsage {
        /// The thread.
        thread_id: String,
        /// Whether its history shows model usage.
        has_usage: bool,
    },
    /// `/reload` (`restart: false`) or `/restart`: refresh the environment
    /// and rebuild the agent.
    Reload {
        /// `/restart`.
        restart: bool,
    },
    /// `/context`: Python's `_get_context_usage_counts`.
    ContextUsage,
    /// `/context-doctor`: Python's `_handle_context_doctor_command`.
    ContextDoctor,
    /// Python's `_save_theme_preference_result`.
    SaveTheme(String),
    /// `/agents`: Python's `get_available_agent_names` and
    /// `load_default_agent`.
    LoadAgents,
    /// Python's `save_default_agent` (`Some`) or `clear_default_agent`.
    SaveDefaultAgent(Option<String>),
    /// Python's agent-swap restart: rebuild the agent as `name`.
    SwitchAgent {
        /// The agent.
        name: String,
        /// The thread the session left.
        previous_thread: String,
        /// That thread had server output.
        had_output: bool,
        /// The thread to resume under the agent (`None`: a new thread).
        resume: Option<String>,
    },
    /// Python's `_thread_resume_block` for a cross-agent resume.
    CheckResumeBlock {
        /// The thread.
        thread: String,
        /// Its agent.
        agent: String,
    },
    /// Python's `_thread_cwd_mismatch` for a cross-agent resume.
    CheckThreadCwd {
        /// The thread.
        thread: String,
        /// Its agent.
        agent: String,
    },
    /// Python's `_switch_process_cwd`; `resume` continues the swap.
    SwitchCwd {
        /// The directory.
        target: PathBuf,
        /// The thread and agent to resume afterwards.
        resume: Option<(String, String)>,
    },
    /// `/threads -r`: Python's `_resolve_threads_resume_target`.
    ResolveResumeTarget {
        /// The `-r <ID>` thread.
        requested: Option<String>,
        /// The session's previous thread.
        previous: Option<String>,
        /// The current thread.
        current: String,
        /// The active agent.
        agent: String,
    },
    /// Python's `_save_terminal_theme_mapping_result`.
    SaveTerminalTheme {
        /// `TERM_PROGRAM`.
        term_program: String,
        /// The theme.
        name: String,
    },
    /// `/install`: Python's `perform_install_extra` / `perform_install_package`.
    Install {
        /// The extra or package.
        name: String,
        /// `--package`.
        package: bool,
    },
    /// Python's `_sync_session_cost_from_state` after a turn.
    SyncSessionCost {
        /// The thread.
        thread_id: String,
    },
    /// Python's `_load_thread_name`.
    LoadThreadName {
        /// The thread.
        thread_id: String,
        /// Python's `_thread_name_revision` when it started.
        revision: u64,
    },
    /// Python's `rename_thread` for `/rename NAME` or a confirmed proposal.
    SaveThreadName {
        /// The thread.
        thread_id: String,
        /// The validated name.
        name: String,
    },
    /// Save a `[ui]` toggle, Python's `_save_ui_bool_result`.
    SaveUiBool {
        /// Which.
        toggle: display::UiToggle,
        /// The new value.
        value: bool,
    },
    /// Exit.
    Quit,
    /// Draft goal criteria.
    DraftGoal(GoalCriteriaRequest),
    /// Stop drafting goal criteria.
    CancelGoal,
    /// Python's `on_session_start` (a stop is shown in the chat).
    HookSessionStart(crate::hooks::models::SessionStartCause),
    /// Python's `on_session_end` for a thread.
    HookSessionEnd(crate::hooks::models::SessionEndCause, String),
    /// Python's `_write_live_approval_mode` (and the startup preference of
    /// Manual and Auto); `approve` answers the open approval afterwards.
    ApplyApprovalMode {
        /// The mode.
        mode: ApprovalMode,
        /// Approve the pending actions once applied.
        approve: bool,
    },
    /// `/auto model`: `None` reviews with the main agent model.
    SetClassifier(Option<String>),
    /// Python's `_persist_goal_rubric_state`: writes the goal channels and
    /// an optional notice to the thread.
    PersistGoalState {
        /// The thread.
        thread_id: String,
        /// The goal channels.
        update: BTreeMap<String, Value>,
        /// The goal-state notice to add.
        notice: Option<Box<Message>>,
        /// What follows.
        after: Box<goal_state::GoalPersistAfter>,
    },
    /// Rebuilds the agent with this grader model (`None`: the main model)
    /// and iterations.
    SetGrader {
        /// The grader model spec.
        model: Option<String>,
        /// `--rubric-max-iterations`; `None` is the SDK default.
        max_iterations: Option<u32>,
        /// Why.
        change: rubric::GraderChange,
    },
    /// Python's `_sync_goal_rubric_state_from_thread`: reads the goal
    /// channels back.
    SyncGoalState {
        /// The thread.
        thread_id: String,
        /// The grading run of this goal-backed turn, if graded.
        goal_grade: Option<String>,
        /// Run the queue afterwards.
        drain: bool,
    },
}

/// Results of background work.
#[derive(Debug)]
pub enum Background {
    /// The cold-cache suppression was saved, or why not.
    ColdCacheSuppressed(Result<(), String>),
    /// The expiry handoff finished.
    CacheHandoff {
        /// The expired thread.
        thread_id: String,
        /// The seeded child, or the error.
        result: Result<CacheHandoffOutcome, String>,
    },
    /// The first `count` buffered `!` command messages were saved to the
    /// expired thread by the handoff.
    HandoffShellSaved {
        /// The expired thread.
        thread_id: String,
        /// How many were saved.
        count: usize,
    },
    /// The offload finished (`Ok(None)`: offload is unsupported).
    Offloaded {
        /// The offload generation it ran for.
        generation: u64,
        /// Idle maintenance.
        automatic: bool,
        /// The operation's result, or why it failed.
        result: Result<Option<crate::offload_operation::OffloadResult>, String>,
    },
    /// `/offload model` was applied (`Ok(None)`: cleared).
    SummaryModelSet(Result<Option<String>, String>),
    /// `[models].summarization_default` was saved (`Some`) or cleared.
    DefaultSummarizationSaved(Option<String>, Result<(), String>),
    /// A background update check: `None` when PyPI was unreachable.
    UpdateChecked {
        /// What it found.
        check: Option<Box<UpdateCheck>>,
        /// The hourly recheck.
        periodic: bool,
    },
    /// The in-session install's progress.
    UpdateInstall(UpdateInstallEvent),
    /// The MCP login task's report.
    McpLogin {
        /// The server.
        server: String,
        /// What happened.
        event: McpLoginEvent,
    },
    /// A `/plugins` operation's report.
    Plugins(PluginEvent),
    /// The F2 toggle's config write.
    McpDisableToggled {
        /// The server.
        server: String,
        /// The new state.
        disabled: bool,
        /// It was written.
        ok: bool,
        /// The error or managed-shadow notice.
        detail: Option<String>,
    },
    /// The ChatGPT sign-in.
    Codex(CodexEvent),
    /// The `/auth` manager's rows and the store warning.
    AuthRows {
        /// The rows.
        rows: Vec<crate::auth_ui::AuthRow>,
        /// The unreadable-store warning.
        warning: Option<String>,
    },
    /// A provider's credentials, probed.
    AuthProbed {
        /// The provider.
        provider: String,
        /// Its key variable.
        env_var: Option<String>,
        /// Where the prompt opens from.
        origin: PromptOrigin,
        /// The probe.
        probe: crate::auth_ui::AuthProbe,
    },
    /// A key was stored, or why not.
    CredentialSaved {
        /// The provider.
        provider: String,
        /// The chmod warnings, or the error.
        result: Result<Vec<String>, String>,
    },
    /// A key was deleted (`true`), was not stored, or why not; with the
    /// chmod warnings of the rewrite.
    CredentialDeleted {
        /// The provider.
        provider: String,
        /// The outcome.
        result: Result<(bool, Vec<String>), String>,
    },
    /// The prompt's reload: the fresh probe, or the managed block
    /// (`Some`) or a failure (`None`).
    AuthEnvReloaded {
        /// The provider.
        provider: String,
        /// Its credentials were missing before.
        was_blocking: bool,
        /// The outcome.
        result: Result<Box<crate::auth_ui::AuthProbe>, Option<String>>,
    },
    /// The suppressed warning keys.
    SuppressedWarnings(Result<std::collections::BTreeSet<String>, String>),
    /// A notification-settings checkbox was saved (`ok`) or not.
    WarningToggleSaved {
        /// The warning key.
        key: String,
        /// The value written.
        enabled: bool,
        /// It was saved.
        ok: bool,
    },
    /// The SUPPRESS action finished.
    NotificationSuppressed {
        /// The registry key.
        key: String,
        /// The tool.
        tool: String,
        /// `Err` names the cause.
        result: Result<(), String>,
    },
    /// The browser took the URL (`opened`) or not.
    UrlOpened {
        /// The URL.
        url: String,
        /// The browser accepted it.
        opened: bool,
        /// The success toast.
        notice: Option<String>,
    },
    /// The agent names and the saved default.
    Agents {
        /// Names, sorted.
        names: Vec<String>,
        /// `[agents].default`.
        default: Option<String>,
    },
    /// The `[agents].default` write finished.
    DefaultAgentSaved {
        /// The new default (`None`: cleared).
        target: Option<String>,
        /// It was written.
        ok: bool,
    },
    /// The agent swap finished.
    AgentSwitched(AgentSwitch),
    /// The `/threads -r` thread and its owning agent, or the message.
    ResumeTarget(Result<(String, String), String>),
    /// The resume block of a cross-agent thread.
    ResumeBlock {
        /// The thread.
        thread: String,
        /// Its agent.
        agent: String,
        /// Why it cannot be resumed.
        block: Option<String>,
    },
    /// The thread's stored cwd compared with the current one.
    ThreadCwd {
        /// The thread.
        thread: String,
        /// Its agent.
        agent: String,
        /// The stored cwd.
        raw: Option<String>,
        /// The comparison.
        status: Option<crate::resume_policy::CwdMatch>,
        /// Switching would refresh project settings.
        settings_change: bool,
    },
    /// A message to mount (Python's `AppMessage(str(exc))`).
    AppText(String),
    /// The cwd switch finished.
    CwdSwitched {
        /// The directory.
        target: PathBuf,
        /// The outcome.
        result: Result<(), String>,
        /// The thread and agent to resume afterwards.
        resume: Option<(String, String)>,
    },
    /// The `[ui].theme` write finished (a repair note, or the error).
    ThemeSaved(Result<Option<String>, String>),
    /// The `[ui.terminal_themes]` write finished.
    TerminalThemeSaved {
        /// `TERM_PROGRAM`.
        term_program: String,
        /// The theme.
        name: String,
        /// A repair note, or the error.
        result: Result<Option<String>, String>,
    },
    /// The `/install` attempt failed.
    InstallFailed {
        /// The installer's output or refusal.
        output: String,
        /// The install log.
        log: String,
    },
    /// `/context` counts: provider-reported and estimated conversation.
    ContextUsage {
        /// `_context_tokens` of the checkpoint.
        context: Option<u64>,
        /// The effective conversation's approximate tokens.
        conversation: Option<u64>,
    },
    /// `/reload` or `/restart` finished.
    Reloaded {
        /// `/restart`.
        restart: bool,
        /// What it refreshed.
        report: ReloadReport,
    },
    /// A chunk of the top-level model.
    Chunk(AiMessageChunk),
    /// A `custom` stream payload of the main agent.
    Custom(Value),
    /// A whole top-level message.
    Message(Message),
    /// The run paused.
    Interrupts(Vec<Interrupt>),
    /// The run ended.
    TurnDone(Result<(), String>),
    /// A `!` command ended.
    ShellDone {
        /// Standard output and error, Python's format.
        output: String,
        /// Exit status.
        code: Option<i32>,
        /// Python's timeout or failure text.
        error: Option<String>,
    },
    /// Threads for the picker.
    Threads(Result<Vec<ThreadInfo>, String>),
    /// A thread was deleted.
    ThreadDeleted(String, Result<bool, String>),
    /// Messages of a thread.
    ThreadMessages(String, Result<Vec<Message>, String>),
    /// The model was switched: `(provider, model, context limit)`.
    ModelSwitched(String, Result<(String, String, Option<u64>), String>),
    /// The default model was saved.
    DefaultModelSaved(Option<String>, Result<(), String>),
    /// The editor closed with this text.
    EditorClosed(Option<String>),
    /// `[models].auto_classifier` was saved (`Some`) or cleared.
    DefaultClassifierSaved(Option<String>, Result<(), String>),
    /// The clipboard was written.
    Copied(String),
    /// Goal criteria were drafted; `Err` is the text to show.
    GoalDrafted(Result<PendingGoalProposal, String>),
    /// A goal-state write finished (`true`: saved).
    GoalStatePersisted(goal_state::GoalPersistAfter, bool),
    /// `/update` finished: its messages (`true`: an error).
    UpdateMessages(Vec<(bool, String)>),
    /// `_sync_status_model`: the effort label and the `/effort` hint.
    StatusModelSynced {
        /// The effort label.
        effort: String,
        /// The `/effort` argument hint (empty suppresses it).
        hint: String,
    },
    /// The checkpoint of a loaded thread, for its usage.
    ThreadUsageRestored {
        /// The thread.
        thread_id: String,
        /// Its state values.
        values: BTreeMap<String, Value>,
        /// Whether its history shows model usage.
        has_usage: bool,
        /// Its saved side-request subtotal.
        side: Option<crate::cost_tracking::CostBreakdown>,
    },
    /// The checkpoint after a turn, for its cost.
    SessionCostState {
        /// The thread.
        thread_id: String,
        /// Its state values.
        values: BTreeMap<String, Value>,
        /// Its saved side-request subtotal.
        side: Option<crate::cost_tracking::CostBreakdown>,
    },
    /// A side question or thread name was charged.
    SideCost {
        /// The thread.
        thread_id: String,
        /// Its saved side-request subtotal.
        breakdown: Option<crate::cost_tracking::CostBreakdown>,
    },
    /// A nested agent's `model_usage` custom event.
    NestedCostEvent(Value),
    /// Usage of a streamed model message.
    Usage {
        /// The message's usage.
        message: crate::session_stats::UsageMessage,
        /// Its stream metadata.
        metadata: Map<String, Value>,
        /// From the top-level agent.
        main: bool,
    },
    /// A toast from the runtime.
    Notify(String, Severity, u64),
    /// The effort selector's context resolved (`Err`: why it cannot open).
    EffortSelectorReady(String, Result<EffortSelector, String>),
    /// `/effort` results (`true`: an error).
    EffortMessages(Vec<(bool, String)>),
    /// `/btw` may open (`false`: the thread has no human message).
    BtwChecked {
        /// The thread.
        thread_id: String,
        /// The question.
        question: String,
        /// The thread has a human message.
        has_messages: bool,
    },
    /// A streamed side-answer fragment.
    BtwText {
        /// The generation.
        generation: u64,
        /// The text.
        fragment: String,
    },
    /// A side answer finished.
    BtwAnswered {
        /// The thread.
        thread_id: String,
        /// The question.
        question: String,
        /// The generation.
        generation: u64,
        /// The answer, or the error text.
        result: Result<String, String>,
    },
    /// A naming attempt finished.
    ThreadNameGenerated {
        /// The thread named.
        thread_id: String,
        /// After a first response rather than `/rename`.
        automatic: bool,
        /// The revision it started with.
        revision: u64,
        /// What it produced.
        outcome: NameOutcome,
    },
    /// `get_thread_name` finished.
    ThreadNameLoaded {
        /// The thread.
        thread_id: String,
        /// The revision it started with.
        revision: u64,
        /// Its name.
        name: Option<String>,
    },
    /// `rename_thread` finished (`Ok(false)`: the thread has no checkpoint).
    ThreadNameSaved {
        /// The thread.
        thread_id: String,
        /// The name.
        name: String,
        /// The outcome.
        result: Result<bool, String>,
    },
    /// `/auto-update` finished: the toast (`true`: a warning).
    AutoUpdateToggled((bool, String)),
    /// `/tools`: the built-in tools (`Err`: why they could not be listed).
    ToolsListed(Result<Vec<crate::tools_cmd::ToolEntry>, String>),
    /// A `[ui]` toggle was saved (`Ok`: a repair message).
    UiBoolSaved(
        display::UiToggle,
        Result<Option<String>, String>,
        crate::tui::runtime::ManagedVerdict,
    ),
    /// The grader was rebuilt (`Ok`: its `provider:model`).
    GraderSet(rubric::GraderChange, Result<Option<String>, String>),
    /// The goal channels of the thread were read.
    GoalStateSynced {
        /// The channel values.
        values: Result<BTreeMap<String, Value>, String>,
        /// The grading run of the goal-backed turn.
        goal_grade: Option<String>,
        /// Run the queue afterwards.
        drain: bool,
    },
}

/// A tool call being streamed.
#[derive(Debug, Default, Clone)]
struct PendingCall {
    id: Option<String>,
    name: Option<String>,
    args: String,
}

/// The state of the app.
pub struct App {
    /// Settings.
    pub config: AppConfig,
    /// Glyphs.
    pub glyphs: TuiGlyphs,
    /// Transcript.
    pub entries: Vec<Entry>,
    /// The prompt editor.
    pub editor: Editor,
    /// Prompt history.
    pub history: History,
    /// Slash completion: suggestions and the selected one.
    pub completion: Option<(Vec<&'static SlashCommand>, usize)>,
    /// `@` file completion: `(label, type hint)` rows and the selected one.
    pub file_completion: Option<(Vec<(String, String)>, usize)>,
    /// Python's file cache of `@` completion, loaded on the first `@`.
    file_index: Option<Vec<crate::tui::file_complete::FileEntry>>,
    /// Approval mode.
    pub approval_mode: ApprovalMode,
    /// The Auto classifier spec of this session; `None` reviews with the
    /// main agent model.
    pub auto_classifier: Option<String>,
    /// `/auto model clear` ran (Python's `_auto_classifier_model_cleared`).
    pub classifier_cleared: bool,
    /// Log records before this sequence number were cleared from the Debug
    /// Console (Python's `on_clear` offset, kept across reopen).
    pub debug_cleared_upto: u64,
    /// First agent invocation (Python's `_first_invocation_at`).
    pub first_invocation: Option<Instant>,
    /// Session input tokens (Python's `SessionStats`).
    pub session_input_tokens: u64,
    /// Session output tokens.
    pub session_output_tokens: u64,
    /// Session model requests.
    pub session_requests: u64,
    /// Python's `SubagentPanel`.
    pub subagent_panel: crate::tui::subagent_panel::SubagentPanel,
    /// "Switch to Manual" of an Auto fallback awaits the mode write.
    switch_manual_pending: bool,
    hook_status_pending: String,
    hook_status_visible: bool,
    hook_status_reveal_at: Option<Instant>,
    /// The inline Ctrl+R prompt search (Python's `PromptSearchPanel`).
    pub prompt_search: Option<crate::tui::prompt_search::PromptSearch>,
    /// The skill row waiting for its pinned instructions.
    pending_skill: Option<usize>,
    /// Directories whose skill trust was denied (until `/reload`).
    pub skill_trust_denied: std::collections::BTreeSet<String>,
    /// The current thread.
    pub thread_id: String,
    /// Model provider.
    pub provider: String,
    /// Model name.
    pub model: String,
    /// Context window.
    pub context_limit: Option<u64>,
    /// Context tokens, Python's `_context_tokens`.
    pub tokens: u64,
    /// The count is stale (`+`).
    pub tokens_approximate: bool,
    /// A turn runs.
    pub agent_running: bool,
    /// When the turn started (`None` once paused).
    pub run_started: Option<Instant>,
    /// Seconds when paused for approval.
    pub paused_at: Option<u64>,
    /// A `!` command runs.
    pub shell_running: bool,
    /// Messages sent while busy.
    pub queued: Vec<String>,
    /// Open approval.
    pub approval: Option<Approval>,
    /// Open modal.
    pub modal: Option<Modal>,
    /// Toasts.
    pub toasts: Vec<Toast>,
    /// The next toast identity.
    next_toast: u64,
    /// Python's `_notice_registry`.
    pub notices: crate::notifications::NotificationRegistry,
    /// Python's `AuthPromptScreen`, over any modal.
    pub auth_prompt: Option<AuthPrompt>,
    /// The running agent has `web_search`.
    tavily_bound: bool,
    /// Python's `_pending_web_search_restart`.
    pending_web_search_restart: bool,
    /// Python's `_update_available`: the newer release found this session.
    pub update_available: Option<String>,
    /// Python's `_update_message_versions`.
    update_message_versions: std::collections::HashSet<String>,
    /// Python's `_update_install_running`.
    update_install_running: bool,
    /// Python's `UpdateProgressScreen`.
    pub update_progress: Option<UpdateProgress>,
    /// When the hourly update recheck is due.
    next_update_check: Option<Instant>,
    /// The `/mcp` session state.
    pub mcp: McpState,
    /// `/offload`, Python's `_offload_worker` and
    /// `_summarization_model_override`.
    pub offload: OffloadState,
    /// The spinner's status instead of `Thinking` (Python's `_set_spinner`).
    pub spinner_status: Option<String>,
    /// Python's optional header bar.
    pub header: HeaderState,
    /// Python's `_plugin_auto_update_started`.
    plugin_auto_update_started: bool,
    /// Lines scrolled up from the bottom.
    pub scroll: usize,
    /// Exit code once quitting.
    pub exit: Option<i32>,
    /// Current time.
    pub now: Instant,
    /// Spinner frame counter.
    pub frame: usize,
    quit_pending: Option<Instant>,
    clear_pending: Option<Instant>,
    ctrl_c_presses: Vec<Instant>,
    active_user: Option<usize>,
    visible_output_started: bool,
    assistant_idx: Option<usize>,
    reasoning_idx: Option<usize>,
    pending_calls: BTreeMap<u32, PendingCall>,
    current_message_id: Option<String>,
    streamed_ids: HashSet<String>,
    tool_rows: HashMap<String, usize>,
    file_ops: HashMap<String, FileOp>,
    interrupts: Vec<Interrupt>,
    answers: BTreeMap<String, Value>,
    any_rejected: bool,
    usage_by_message: HashMap<String, u64>,
    turn_tokens: u64,
    shell_messages: Vec<String>,
    shell_command: Option<(String, bool)>,
    threads_cache: Vec<ThreadInfo>,
    /// The open goal review.
    pub goal_review: Option<GoalReviewState>,
    /// The accepted goal of the session: objective and criteria.
    pub active_goal: Option<(String, String)>,
    /// Goal criteria are being drafted.
    pub drafting_goal: bool,
    /// Python's `_goal_status`.
    pub goal_status: Option<String>,
    /// Python's `_goal_status_note`.
    pub goal_status_note: Option<String>,
    /// Python's `_pending_goal_completion_note`.
    pub pending_goal_completion_note: Option<String>,
    goal_backed_turn: bool,
    latest_goal_grade: Option<String>,
    goal_sync_warned: bool,
    /// The open `ask_user` prompt, Python's `_pending_ask_user_widget`.
    pub ask_user: Option<crate::tui::ask_user::AskUserMenu>,
    /// A rubric set with `/rubric set` (no goal).
    pub sticky_rubric: Option<String>,
    editor_for_ask_user: bool,
    /// `/scrollbar`, Python's `_show_scrollbar`.
    pub show_scrollbar: bool,
    /// `/timestamps`, Python's `_message_timestamps_visible`.
    pub show_timestamps: bool,
    /// `/line-numbers`, Python's `_show_diff_line_numbers`.
    pub show_diff_line_numbers: bool,
    /// When each entry was mounted, for its timestamp footer.
    entry_times: Vec<Option<chrono::DateTime<chrono::Local>>>,
    twenty_four_hour: bool,
    /// Python's `_next_rubric`.
    pub next_rubric: Option<String>,
    last_consumed_next_rubric: Option<String>,
    /// Python's `_rubric_model`.
    pub rubric_model: Option<String>,
    /// Python's `_rubric_model_recorded`.
    pub rubric_model_recorded: bool,
    /// Python's `_rubric_max_iterations`.
    pub rubric_max_iterations: Option<u32>,
    deferred_max_iterations: Option<Option<u32>>,
    /// Python's `_auto_named_threads`.
    auto_named_threads: HashSet<String>,
    /// Python's `_thread_response_completed`.
    response_completed: HashSet<String>,
    /// Threads whose `_thread_response_completed` entry exists (seeded).
    response_seeded: HashSet<String>,
    /// `/reload` and `/restart` progress.
    reload: reload::ReloadState,
    /// The active theme.
    pub theme: String,
    /// The theme registry.
    pub themes: crate::configuration::ThemeRegistry,
    /// Python's `_agent_switching`.
    agent_switching: bool,
    /// Python's `_thread_switching`: a thread is being loaded.
    thread_switching: bool,
    /// Python's `session_state.previous_thread_id`.
    previous_thread: Option<String>,
    /// A cross-agent resume waiting for its history to confirm.
    pending_agent_switch: Option<AgentSwitch>,
    /// The cwd before a resume's cwd switch, restored if the swap fails.
    swap_previous_cwd: Option<PathBuf>,
    /// Python's `_thread_name_tasks` (the threads being named).
    thread_name_tasks: HashSet<String>,
    /// Python's `_thread_name_revision`.
    thread_name_revision: u64,
    /// The thread of a prompt turn that may name it once it completes.
    naming_turn: Option<String>,
    /// Python's status-bar effort label (`effort?` when unknown).
    pub effort_label: String,
    /// Python's `_argument_hint_overrides`, by command name without `/`.
    pub argument_hint_overrides: HashMap<String, String>,
    /// Python's `_thread_name`: the active thread's name, for the tab title.
    pub thread_name: String,
    /// The active thread's cost and usage details.
    pub cost: cost::CostState,
    thread_name_owner: String,
    /// Python's `_btw_history`: side exchanges per thread.
    btw_history: HashMap<String, Vec<(String, String)>>,
    btw_generation: u64,
    /// Python's deferred `effort_change`: the model and the effort.
    deferred_effort: Option<(String, String)>,
    /// The prompt-cache state (Python's cold-cache fields and the status
    /// bar's cache timing).
    pub cold: CacheState,
}

const CTRL_C_WINDOW: Duration = Duration::from_secs(1);
const QUIT_TIMEOUT: Duration = Duration::from_secs(3);

fn ctrl(key: &KeyEvent, c: char) -> bool {
    key.modifiers.contains(KeyModifiers::CONTROL) && key.code == KeyCode::Char(c)
}

impl App {
    /// A new app showing the welcome banner.
    pub fn new(config: AppConfig, history: History, now: Instant) -> Self {
        let warning_threshold = config.session_cost_threshold_usd;
        let (initial_theme, initial_themes) = (config.theme.clone(), config.themes.clone());
        let approval_mode = if config.yolo {
            ApprovalMode::Yolo
        } else if config.start_auto && config.auto_eligible {
            ApprovalMode::Auto
        } else {
            ApprovalMode::Manual
        };
        let auto_classifier = config.auto_classifier.clone();
        let header = HeaderState::new(config.sandbox.as_deref(), config.stale_install_days);
        let summary_model = config.summarization_model.clone().map(|spec| {
            if spec.is_empty() {
                crate::summarization::INHERIT_SUMMARIZATION_MODEL.to_owned()
            } else {
                spec
            }
        });
        let display = config.display.clone();
        let mut app = Self {
            glyphs: config.glyphs,
            thread_id: config.thread_id.clone(),
            provider: config.provider.clone(),
            model: config.model.clone(),
            context_limit: config.context_limit,
            config,
            entries: vec![Entry::Welcome],
            editor: Editor::default(),
            history,
            completion: None,
            file_completion: None,
            file_index: None,
            approval_mode,
            auto_classifier,
            classifier_cleared: false,
            skill_trust_denied: std::collections::BTreeSet::new(),
            pending_skill: None,
            prompt_search: None,
            hook_status_pending: String::new(),
            hook_status_visible: false,
            hook_status_reveal_at: None,
            switch_manual_pending: false,
            subagent_panel: Default::default(),
            debug_cleared_upto: 0,
            first_invocation: None,
            session_input_tokens: 0,
            session_output_tokens: 0,
            session_requests: 0,
            tokens: 0,
            tokens_approximate: false,
            agent_running: false,
            run_started: None,
            paused_at: None,
            shell_running: false,
            queued: Vec::new(),
            approval: None,
            modal: None,
            toasts: Vec::new(),
            next_toast: 0,
            notices: crate::notifications::NotificationRegistry::default(),
            auth_prompt: None,
            tavily_bound: false,
            pending_web_search_restart: false,
            update_available: None,
            update_message_versions: std::collections::HashSet::new(),
            update_install_running: false,
            update_progress: None,
            next_update_check: None,
            mcp: McpState::default(),
            offload: OffloadState { summary_model, ..OffloadState::default() },
            spinner_status: None,
            header,
            plugin_auto_update_started: false,
            scroll: 0,
            exit: None,
            now,
            frame: 0,
            quit_pending: None,
            clear_pending: None,
            ctrl_c_presses: Vec::new(),
            active_user: None,
            visible_output_started: false,
            assistant_idx: None,
            reasoning_idx: None,
            pending_calls: BTreeMap::new(),
            current_message_id: None,
            streamed_ids: HashSet::new(),
            tool_rows: HashMap::new(),
            file_ops: HashMap::new(),
            interrupts: Vec::new(),
            answers: BTreeMap::new(),
            any_rejected: false,
            usage_by_message: HashMap::new(),
            turn_tokens: 0,
            shell_messages: Vec::new(),
            shell_command: None,
            threads_cache: Vec::new(),
            goal_review: None,
            active_goal: None,
            drafting_goal: false,
            goal_status: None,
            goal_status_note: None,
            pending_goal_completion_note: None,
            goal_backed_turn: false,
            latest_goal_grade: None,
            goal_sync_warned: false,
            ask_user: None,
            sticky_rubric: None,
            editor_for_ask_user: false,
            show_scrollbar: display.show_scrollbar,
            show_timestamps: display.show_message_timestamps,
            show_diff_line_numbers: display.show_diff_line_numbers,
            entry_times: Vec::new(),
            twenty_four_hour: display::uses_24_hour_clock(),
            next_rubric: None,
            last_consumed_next_rubric: None,
            rubric_model: None,
            rubric_model_recorded: false,
            rubric_max_iterations: None,
            deferred_max_iterations: None,
            auto_named_threads: HashSet::new(),
            response_completed: HashSet::new(),
            response_seeded: HashSet::new(),
            reload: reload::ReloadState::default(),
            agent_switching: false,
            thread_switching: false,
            previous_thread: None,
            pending_agent_switch: None,
            swap_previous_cwd: None,
            theme: initial_theme,
            themes: initial_themes,
            thread_name_tasks: HashSet::new(),
            thread_name_revision: 0,
            naming_turn: None,
            effort_label: String::new(),
            argument_hint_overrides: HashMap::new(),
            thread_name: String::new(),
            cost: cost::CostState { warning_threshold, ..cost::CostState::default() },
            thread_name_owner: String::new(),
            btw_history: HashMap::new(),
            btw_generation: 0,
            deferred_effort: None,
            cold: CacheState::default(),
        };
        if let Some(reason) = app.config.resume_blocked.clone() {
            app.modal = Some(Modal::ResumeBlocked(reason, 0));
        }
        if let Some(notice) = app.config.launch_notice.clone() {
            app.notify(notice, Severity::Information, 5);
        }
        app.tavily_bound = app.config.has_tavily;
        app.post_startup_notifications();
        app
    }

    /// Python's `ResumeBlockedScreen` keys.
    fn resume_blocked_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let Some(Modal::ResumeBlocked(reason, index)) = &self.modal else { return Vec::new() };
        let (reason, index) = (reason.clone(), *index);
        match key.code {
            KeyCode::Up | KeyCode::Char('k') | KeyCode::Down | KeyCode::Char('j') => {
                self.modal = Some(Modal::ResumeBlocked(reason, 1 - index.min(1)));
                Vec::new()
            }
            KeyCode::Enter if index == 0 => {
                self.modal = None;
                Vec::new()
            }
            KeyCode::Enter | KeyCode::Esc => {
                self.modal = None;
                self.exit = Some(0);
                vec![Effect::Quit]
            }
            _ => Vec::new(),
        }
    }

    /// Threads this session reserves (Python's `_thread_leases`): the
    /// current one and a cross-agent resume in flight.
    pub fn reserved_threads(&self) -> Vec<String> {
        let mut threads = vec![self.thread_id.clone()];
        if let Some(Modal::ThreadAgentSwitch { thread, .. } | Modal::CwdSwitch { thread, .. }) =
            &self.modal
        {
            threads.push(thread.clone());
        }
        if let Some(thread) = self.pending_agent_switch.as_ref().and_then(|s| s.resume.clone()) {
            threads.push(thread);
        }
        threads
    }

    /// Work to do at startup: resume a thread's messages, send `-m`.
    pub fn start(&mut self) -> Vec<Effect> {
        // Python's `_run_session_start_hook` at launch.
        let cause = if self.config.resumed {
            crate::hooks::models::SessionStartCause::Resume
        } else {
            crate::hooks::models::SessionStartCause::Startup
        };
        let mut effects = vec![Effect::HookSessionStart(cause)];
        effects.push(self.load_thread_name());
        effects.push(Effect::SyncStatusModel);
        // Python's background update check and its hourly recheck.
        let now = self.now;
        effects.push(self.schedule_update_checks(now));
        // Python's `on_mount`: the active mode's notice.
        match self.approval_mode {
            ApprovalMode::Auto => self.notify_auto_classifier_active(),
            ApprovalMode::Yolo => effects.push(Effect::WarnYolo { timeout: 10 }),
            ApprovalMode::Manual => {}
        }
        // Python's `_notify_auto_mode_not_restored` for a sandbox.
        if self.config.start_auto && !self.config.auto_eligible && !self.config.yolo {
            self.notify(
                "Auto is unavailable with a sandbox; starting in Manual.",
                Severity::Warning,
                8,
            );
        }
        if self.config.resumed {
            effects.push(Effect::LoadThread(self.thread_id.clone()));
        }
        // Python's `_submit_initial_submission`: `--skill` (with `-m` as
        // its request), else `--goal`, else `-m`.
        if let Some(skill) = self.config.initial_skill.take() {
            let args = self.config.initial_prompt.take().unwrap_or_default();
            effects.extend(self.invoke_skill(&skill, &args, None));
            return effects;
        }
        if self.config.initial_goal.is_some() {
            let goal = self.config.initial_goal.take().unwrap_or_default();
            effects.extend(self.command(&format!("/goal {goal}")));
            return effects;
        }
        if let Some(prompt) = self.config.initial_prompt.take().filter(|p| !p.trim().is_empty()) {
            // Python's `_handle_user_message`: no cold-cache gate.
            if self.busy() {
                self.queued.push(prompt);
            } else {
                effects.extend(self.start_turn(prompt));
            }
        }
        effects
    }

    /// Python's `_on_skill_pinned` with `pinned_skill_parts`: the pinned
    /// skill message fills the pending skill row instead of showing.
    fn on_pinned_skill(&mut self, message: &Message) -> bool {
        let Message::Human { additional_kwargs, .. } = message else { return false };
        if additional_kwargs.get("lc_source").and_then(Value::as_str) != Some("pinned_skill") {
            return false;
        }
        let Some(marker) = additional_kwargs.get("skill").and_then(Value::as_object) else {
            return false;
        };
        let Some(pinned) = marker.get("name").and_then(Value::as_str).filter(|n| !n.is_empty())
        else {
            return false;
        };
        let mut text = message.text();
        if text.starts_with("<skill ") && text.ends_with("\n</skill>") {
            text = text.split_once('\n').map(|(_, rest)| rest).unwrap_or_default().to_owned();
            text.truncate(text.len() - "\n</skill>".len());
        }
        let description = marker.get("description").and_then(Value::as_str).unwrap_or_default();
        if let Some(index) = self.pending_skill.take()
            && let Some(Entry::Skill { name, description: d, body, .. }) =
                self.entries.get_mut(index)
            && name == pinned
        {
            *d = description.to_owned();
            *body = strip_frontmatter(&text);
        }
        true
    }

    /// A hook stopped something: Python's chat message.
    pub fn hook_message(&mut self, text: String) {
        self.mount(Entry::App(text));
    }

    /// Python's `ErrorMessage` from the runtime.
    pub fn error_message(&mut self, text: String) {
        self.mount(Entry::Error(text));
    }

    /// Interrupts wait for an answer (no notification needed).
    pub fn awaiting_decision(&self) -> bool {
        self.approval.is_some()
            || self.ask_user.is_some()
            || !self.interrupts.is_empty()
            || matches!(self.modal, Some(Modal::SkillTrust { .. }))
    }

    /// Shows a toast.
    pub fn notify(&mut self, text: impl Into<String>, severity: Severity, seconds: u64) {
        self.notify_titled(None, text.into(), severity, seconds);
    }

    /// Shows a toast with a title; returns its identity.
    pub fn notify_titled(
        &mut self,
        title: Option<String>,
        text: String,
        severity: Severity,
        seconds: u64,
    ) -> u64 {
        self.toasts.retain(|t| t.text != text || t.title != title);
        self.next_toast += 1;
        let id = self.next_toast;
        self.toasts.push(Toast {
            id,
            title,
            text,
            severity,
            until: self.now + Duration::from_secs(seconds),
        });
        id
    }

    fn mount(&mut self, entry: Entry) -> usize {
        self.entry_times.resize(self.entries.len(), None);
        self.entry_times.push(Some(chrono::Local::now()));
        self.entries.push(entry);
        self.scroll = 0;
        self.entries.len() - 1
    }

    /// Keeps the banner only (`/clear` and a thread switch).
    fn clear_entries(&mut self) {
        let mut times = std::mem::take(&mut self.entry_times);
        times.resize(self.entries.len(), None);
        let mut kept = Vec::new();
        for (entry, time) in std::mem::take(&mut self.entries).into_iter().zip(times) {
            if matches!(entry, Entry::Welcome) {
                kept.push(time);
                self.entries.push(entry);
            }
        }
        self.entry_times = kept;
    }

    /// Advances timers.
    pub fn tick(&mut self, now: Instant) {
        self.now = now;
        self.frame = self.frame.wrapping_add(1);
        self.toasts.retain(|t| t.until > now);
        if self.quit_pending.is_some_and(|t| now.duration_since(t) >= QUIT_TIMEOUT) {
            self.quit_pending = None;
        }
        if self.clear_pending.is_some_and(|t| now.duration_since(t) >= QUIT_TIMEOUT) {
            self.clear_pending = None;
        }
        // Python's `_on_hook_status_reveal_timer`.
        if self.hook_status_reveal_at.is_some_and(|at| now >= at) {
            self.hook_status_reveal_at = None;
            if !self.hook_status_pending.is_empty() {
                self.hook_status_visible = true;
            }
        }
    }

    /// Python's `_update_hook_status`: hook progress shows after 2 s of
    /// continuous activity, so fast hooks do not flash.
    pub fn update_hook_status(&mut self, message: String) {
        self.hook_status_pending = message;
        if self.hook_status_pending.is_empty() {
            self.hook_status_visible = false;
            self.hook_status_reveal_at = None;
            return;
        }
        if !self.hook_status_visible && self.hook_status_reveal_at.is_none() {
            self.hook_status_reveal_at = Some(self.now + Duration::from_secs(2));
        }
    }

    /// The hook-owned status message shown in the status bar.
    pub fn hook_status(&self) -> Option<&str> {
        (self.hook_status_visible && !self.hook_status_pending.is_empty())
            .then_some(self.hook_status_pending.as_str())
    }

    /// The app is busy (Python's `_agent_running` or a shell command).
    pub fn busy(&self) -> bool {
        self.agent_running || self.shell_running || self.reload_busy() || self.agent_switching
    }

    // ----- keys -------------------------------------------------------------

    /// The argument hint of `/command`: Python's override, else the
    /// registered hint.
    pub fn argument_hint(&self, command: &str) -> Option<String> {
        let hint = match self.argument_hint_overrides.get(command) {
            Some(hint) => hint.clone(),
            None => commands::COMMANDS
                .iter()
                .find(|c| c.name.strip_prefix('/') == Some(command))
                .map(|c| c.argument_hint.to_owned())
                .unwrap_or_default(),
        };
        (!hint.is_empty()).then_some(hint)
    }

    /// Handles a key.
    pub fn on_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        if key.kind == KeyEventKind::Release {
            return Vec::new();
        }
        self.record_typing(&key);
        if let Some(Modal::PromptClipboard(search)) = &mut self.modal {
            // The prompt clipboard owns Ctrl+C (copy) and Esc.
            if ctrl(&key, 'c') {
                return match search.filtered().get(search.index).cloned() {
                    Some(prompt) => {
                        self.notify("Prompt copied to clipboard", Severity::Information, 3);
                        vec![Effect::Copy(prompt)]
                    }
                    None => vec![Effect::Bell],
                };
            }
            return match search.on_key(key) {
                SearchOutcome::Open => Vec::new(),
                SearchOutcome::Bell => vec![Effect::Bell],
                // Backspace in an empty filter does not close the modal.
                SearchOutcome::Cancel if key.code != KeyCode::Esc => Vec::new(),
                SearchOutcome::Cancel => {
                    self.modal = None;
                    Vec::new()
                }
                SearchOutcome::Insert(prompt) => {
                    self.modal = None;
                    self.editor.set_text(&prompt);
                    self.refresh_completion();
                    Vec::new()
                }
            };
        }
        if matches!(self.modal, Some(Modal::DebugConsole(_))) && !ctrl(&key, 'c') {
            return self.debug_console_key(key);
        }
        if self.prompt_search.is_some() && !ctrl(&key, 'c') {
            return self.prompt_search_key(key);
        }
        if ctrl(&key, 'c') {
            return self.quit_or_interrupt();
        }
        if self.auth_prompt.is_some() {
            return self.auth_prompt_key(key);
        }
        if self.mcp.login.is_some() {
            return self.mcp_login_key(key);
        }
        if matches!(self.modal, Some(Modal::Mcp(_))) {
            return self.mcp_viewer_key(key);
        }
        if matches!(self.modal, Some(Modal::Plugins(_))) {
            return self.plugins_key(key);
        }
        if self.update_progress_has_focus() {
            return self.update_progress_key(key);
        }
        if key.code == KeyCode::Esc {
            return self.interrupt();
        }
        // Python's priority `ctrl+n`, stepped aside for the model selector's
        // own `ctrl+n`.
        if ctrl(&key, 'n') && !matches!(self.modal, Some(Modal::Models(_))) {
            return self.open_notification_center();
        }
        if self.modal.is_some() {
            return self.modal_key(key);
        }
        if ctrl(&key, 'd') {
            if self.approval.is_none() && self.editor.has_text_after_cursor() {
                self.editor.delete();
                self.refresh_completion();
                return Vec::new();
            }
            self.exit = Some(0);
            return vec![Effect::Quit];
        }
        if key.code == KeyCode::BackTab {
            return self.toggle_approval_mode();
        }
        if ctrl(&key, 'o') {
            self.toggle_latest_collapsible();
            return Vec::new();
        }
        if ctrl(&key, 't') {
            // Python's `action_toggle_subagent_panel`.
            if self.subagent_panel.visible() {
                self.subagent_panel.toggle();
            }
            return Vec::new();
        }
        if key.code == KeyCode::PageUp {
            self.scroll = self.scroll.saturating_add(10);
            return Vec::new();
        }
        if key.code == KeyCode::PageDown {
            self.scroll = self.scroll.saturating_sub(10);
            return Vec::new();
        }
        if self.ask_user.is_some() {
            return self.ask_user_key(key);
        }
        if self.goal_review.is_some() {
            return self.goal_review_key(key);
        }
        if self.approval.is_some() {
            return self.approval_key(key);
        }
        if ctrl(&key, 'g') {
            return vec![Effect::OpenEditor(self.editor.text())];
        }
        if ctrl(&key, 'r') {
            return self.open_prompt_clipboard();
        }
        if ctrl(&key, '\\') || ctrl(&key, '4') {
            return self.open_debug_console();
        }
        self.input_key(key)
    }

    /// Python's `action_open_prompt_clipboard`: the inline panel first, the
    /// full modal on a second press (or directly while completion owns the
    /// rows).
    fn open_prompt_clipboard(&mut self) -> Vec<Effect> {
        use crate::tui::prompt_search::{PromptSearch, recent_prompts};
        let prompts = recent_prompts(&self.history, self.history.max_entries());
        self.history.reset_navigation();
        if let Some(search) = self.prompt_search.take() {
            let query = search.query.text();
            self.modal = Some(Modal::PromptClipboard(PromptSearch::open(query, prompts)));
            return Vec::new();
        }
        if self.file_completion.is_some() {
            // Python's "file_picker" tier: the file completion keeps the chord.
            return Vec::new();
        }
        if self.completion.is_some() {
            let query = self.editor.text();
            self.modal = Some(Modal::PromptClipboard(PromptSearch::open(query, prompts)));
            return Vec::new();
        }
        self.prompt_search = Some(PromptSearch::open(self.editor.text(), prompts));
        Vec::new()
    }

    /// Python's `_handle_prompt_search_key` while the inline panel is open.
    fn prompt_search_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        if ctrl(&key, 'r') {
            return self.open_prompt_clipboard();
        }
        let Some(search) = &mut self.prompt_search else { return Vec::new() };
        match search.on_key(key) {
            SearchOutcome::Open => Vec::new(),
            SearchOutcome::Bell => vec![Effect::Bell],
            // Only the cursor is restored; the draft was never edited.
            SearchOutcome::Cancel => {
                self.prompt_search = None;
                Vec::new()
            }
            SearchOutcome::Insert(prompt) => {
                self.prompt_search = None;
                self.editor.set_text(&prompt);
                self.refresh_completion();
                Vec::new()
            }
        }
    }

    /// Handles pasted text.
    pub fn on_paste(&mut self, text: &str) {
        if self.auth_prompt.is_some() {
            self.auth_prompt_paste(text);
            return;
        }
        if self.mcp.login.is_some() {
            self.mcp_login_paste(text);
            return;
        }
        if matches!(self.modal, Some(Modal::Mcp(_))) {
            self.mcp_viewer_paste(text);
            return;
        }
        if matches!(self.modal, Some(Modal::Plugins(_))) {
            self.plugins_paste(text);
            return;
        }
        if let Some(review) = &mut self.goal_review {
            if let GoalReviewInput::Edit(editor) | GoalReviewInput::Reject(editor) =
                &mut review.input
            {
                editor.insert(&text.replace("\r\n", "\n"));
            }
            return;
        }
        if let Some(approval) = &mut self.approval {
            if let Some(reason) = &mut approval.reason {
                reason.insert(&text.replace('\n', " "));
            }
            return;
        }
        if self.modal.is_some() {
            return;
        }
        let text = text.replace("\r\n", "\n");
        if self.editor.is_empty()
            && self.editor.mode == InputMode::Normal
            && let Some((prefix, mode)) = crate::tui::input::detect_mode_prefix(&text)
        {
            self.editor.mode = mode;
            self.editor.insert(&text[prefix.len()..]);
        } else {
            self.editor.insert(&text);
        }
        self.refresh_completion();
    }

    /// A click, Python's `on_click` handlers: tool output and reasoning
    /// expand or collapse, approval and goal options are chosen.
    pub fn on_click(&mut self, hit: crate::tui::view::Hit) -> Vec<Effect> {
        use crate::tui::view::Hit;
        match hit {
            Hit::Entry(index) => {
                match self.entries.get_mut(index) {
                    Some(Entry::Reasoning { expanded, .. }) => *expanded = !*expanded,
                    Some(Entry::Tool(row)) if !row.output.is_empty() => {
                        row.expanded = !row.expanded
                    }
                    Some(Entry::Skill { body, expanded, .. }) if !body.trim().is_empty() => {
                        *expanded = !*expanded
                    }
                    Some(Entry::Rubric { expanded, .. }) => *expanded = !*expanded,
                    _ => {}
                }
                Vec::new()
            }
            Hit::Approval(option) => {
                if self.approval.as_ref().is_some_and(|a| a.reason.is_none()) {
                    return self.select_option(option);
                }
                Vec::new()
            }
            Hit::Goal(option) => {
                let key =
                    char::from_digit(u32::try_from(option + 1).unwrap_or(4), 10).unwrap_or('4');
                if self
                    .goal_review
                    .as_ref()
                    .is_some_and(|r| matches!(r.input, GoalReviewInput::Options))
                {
                    return self
                        .goal_review_key(KeyEvent::new(KeyCode::Char(key), KeyModifiers::NONE));
                }
                Vec::new()
            }
        }
    }

    /// Scrolls the transcript by mouse wheel steps.
    pub fn on_scroll(&mut self, up: bool) {
        if up {
            self.scroll = self.scroll.saturating_add(3);
        } else {
            self.scroll = self.scroll.saturating_sub(3);
        }
    }

    fn refresh_completion(&mut self) {
        let (text, cursor) = self.editor.completion_text_and_cursor();
        let before: String = text.chars().take(cursor).collect();
        self.completion = if self.editor.mode == InputMode::Command {
            commands::suggestions(&before, self.config.experimental).map(|s| (s, 0))
        } else {
            None
        };
        self.file_completion = None;
        if self.completion.is_none()
            && let Some(at) = crate::tui::file_complete::mention_start(&text, cursor)
        {
            let search: String = text.chars().skip(at + 1).take(cursor - at - 1).collect();
            let cwd = self.config.cwd.clone();
            let index = self
                .file_index
                .get_or_insert_with(|| crate::tui::file_complete::load_file_index(&cwd));
            let rows = crate::tui::file_complete::suggestions(&search, index);
            if !rows.is_empty() {
                self.file_completion = Some((rows, 0));
            }
        }
    }

    /// Python's `FuzzyFileController._apply_selected_completion` with
    /// `replace_completion_range`.
    fn apply_file_completion(&mut self) -> bool {
        let Some((rows, selected)) = self.file_completion.take() else { return false };
        let Some((label, _)) = rows.get(selected) else { return false };
        let (text, cursor) = self.editor.completion_text_and_cursor();
        let Some(at) = crate::tui::file_complete::mention_start(&text, cursor) else {
            return false;
        };
        let prefix_len = self.editor.mode.prefix().chars().count();
        let chars: Vec<char> = self.editor.text().chars().collect();
        let start = at.saturating_sub(prefix_len).min(chars.len());
        let end = cursor.saturating_sub(prefix_len).min(chars.len()).max(start);
        let before: String = chars[..start].iter().collect();
        let suffix: String = chars[end..].iter().collect();
        let insertion = if label.ends_with('/') || suffix.starts_with(' ') {
            label.clone()
        } else {
            format!("{label} ")
        };
        self.editor.set_text(&format!("{before}{insertion}{suffix}"));
        for _ in 0..suffix.chars().count() {
            self.editor.left();
        }
        true
    }

    fn apply_completion(&mut self) -> bool {
        let Some((items, selected)) = self.completion.take() else { return false };
        let Some(entry) = items.get(selected) else { return false };
        let (_, cursor) = self.editor.completion_text_and_cursor();
        let rest: String = self.editor.text().chars().skip(cursor.saturating_sub(1)).collect();
        self.editor.mode = InputMode::Command;
        // Python's `replace_completion_range`: a space after the name unless
        // one follows already; the cursor after the insertion.
        let space = if rest.starts_with(' ') { "" } else { " " };
        self.editor.set_text(&format!("{}{space}{rest}", entry.name.trim_start_matches('/')));
        for _ in 0..rest.chars().count() {
            self.editor.left();
        }
        true
    }

    fn input_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let alt = key.modifiers.contains(KeyModifiers::ALT);
        let ctrl_mod = key.modifiers.contains(KeyModifiers::CONTROL);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);
        if self.file_completion.is_some() {
            match key.code {
                KeyCode::Tab | KeyCode::Enter if !alt && !ctrl_mod && !shift => {
                    self.apply_file_completion();
                    return Vec::new();
                }
                KeyCode::Down => {
                    if let Some((rows, selected)) = &mut self.file_completion {
                        *selected = (*selected + 1) % rows.len();
                    }
                    return Vec::new();
                }
                KeyCode::Up => {
                    if let Some((rows, selected)) = &mut self.file_completion {
                        *selected = (*selected + rows.len() - 1) % rows.len();
                    }
                    return Vec::new();
                }
                _ => {}
            }
        }
        if self.completion.is_some() {
            match key.code {
                KeyCode::Tab => {
                    self.apply_completion();
                    return Vec::new();
                }
                KeyCode::Char(' ') if !ctrl_mod && !alt => {
                    self.apply_completion();
                    return Vec::new();
                }
                KeyCode::Enter if !alt && !ctrl_mod && !shift => {
                    if self.apply_completion() {
                        return self.submit_editor();
                    }
                    return Vec::new();
                }
                KeyCode::Down => {
                    if let Some((items, selected)) = &mut self.completion {
                        *selected = (*selected + 1) % items.len();
                    }
                    return Vec::new();
                }
                KeyCode::Up => {
                    if let Some((items, selected)) = &mut self.completion {
                        *selected = (*selected + items.len() - 1) % items.len();
                    }
                    return Vec::new();
                }
                _ => {}
            }
        }
        match key.code {
            KeyCode::Enter if shift || alt || ctrl_mod => self.editor.insert("\n"),
            KeyCode::Char('j') if ctrl_mod => self.editor.insert("\n"),
            KeyCode::Enter => return self.submit_editor(),
            KeyCode::Char('z') if ctrl_mod => {
                self.editor.undo();
            }
            KeyCode::Char('u') if ctrl_mod => self.editor.delete_to_line_start(),
            KeyCode::Char('k') if ctrl_mod => self.editor.delete_to_line_end(),
            KeyCode::Char('w') if ctrl_mod => self.editor.delete_word_left(),
            KeyCode::Char('a') if ctrl_mod => self.editor.home(),
            KeyCode::Char('e') if ctrl_mod => self.editor.end(),
            KeyCode::Char(c) if !ctrl_mod => self.editor.type_char(c),
            KeyCode::Backspace if alt || ctrl_mod => self.editor.delete_word_left(),
            KeyCode::Backspace => self.editor.backspace(),
            KeyCode::Delete => self.editor.delete(),
            KeyCode::Left if ctrl_mod || alt => self.editor.word_left(),
            KeyCode::Right if ctrl_mod || alt => self.editor.word_right(),
            KeyCode::Left => self.editor.left(),
            KeyCode::Right => self.editor.right(),
            KeyCode::Home => self.editor.home(),
            KeyCode::End => self.editor.end(),
            KeyCode::Tab => self.editor.insert("    "),
            KeyCode::Up => {
                if self.editor.on_first_row() {
                    let (value, _) = self.editor.submit_value().unwrap_or_default();
                    let current = if self.editor.is_empty() && self.editor.mode == InputMode::Normal
                    {
                        String::new()
                    } else {
                        format!("{}{}", self.editor.mode.prefix(), self.editor.text())
                    };
                    let query = if self.history.in_history() { String::new() } else { value };
                    match self.history.previous(&current, &query) {
                        Some(entry) => self.editor.set_value(&entry),
                        None => return vec![Effect::Bell],
                    }
                } else {
                    self.editor.up();
                }
            }
            KeyCode::Down => {
                if self.editor.on_last_row() && self.history.in_history() {
                    if let Some(entry) = self.history.next_entry() {
                        self.editor.set_value(&entry);
                    }
                } else {
                    self.editor.down();
                }
            }
            _ => return Vec::new(),
        }
        self.refresh_completion();
        Vec::new()
    }

    fn submit_editor(&mut self) -> Vec<Effect> {
        let Some((value, mode)) = self.editor.submit_value() else { return Vec::new() };
        self.history.add(&value);
        self.editor.clear();
        self.completion = None;
        self.file_completion = None;
        self.submit(value, mode)
    }

    /// Handles a submitted value, Python's `on_chat_input_submitted`.
    pub fn submit(&mut self, value: String, mode: InputMode) -> Vec<Effect> {
        self.scroll = 0;
        match mode {
            InputMode::Command => self.command(&value),
            InputMode::Shell | InputMode::ShellIncognito => {
                if self.busy() {
                    self.queued.push(value);
                    return Vec::new();
                }
                let incognito = mode == InputMode::ShellIncognito;
                let command = value[mode.prefix().len()..].to_owned();
                self.mount(Entry::User { text: value, cancelled: false });
                self.shell_running = true;
                self.shell_command = Some((command.clone(), incognito));
                vec![Effect::Shell { command }]
            }
            InputMode::Normal => {
                if self.handoff_blocks_submission(&value) {
                    return Vec::new();
                }
                if self.busy() {
                    self.queued.push(value);
                    return Vec::new();
                }
                self.cold.last_typed_at = None;
                self.dispatch_message(value)
            }
        }
    }

    fn start_turn(&mut self, text: String) -> Vec<Effect> {
        let index = self.mount(Entry::User { text: text.clone(), cancelled: false });
        self.begin_turn(index, text, None)
    }

    /// Python's `_invoke_skill`.
    fn invoke_skill(&mut self, name: &str, args: &str, command: Option<&str>) -> Vec<Effect> {
        let name = name.trim().to_lowercase();
        if name.is_empty() {
            match command {
                Some(command) => {
                    self.mount(Entry::User { text: command.to_owned(), cancelled: false });
                    self.mount(Entry::App("Usage: /skill:<name> [args]".into()));
                }
                None => {
                    self.mount(Entry::App("Skill name is required.".into()));
                }
            }
            return Vec::new();
        }
        let envelope = crate::skills::invocation::build_skill_invocation_envelope(&name, args);
        let index = self.mount(Entry::Skill {
            name,
            args: args.to_owned(),
            description: String::new(),
            body: String::new(),
            expanded: false,
        });
        self.pending_skill = Some(index);
        self.begin_turn(
            index,
            envelope.prompt,
            Some((envelope.additional_kwargs, envelope.skill_name)),
        )
    }

    /// Python's `_handle_skill_command` (`parse_skill_command`).
    fn skill_command(&mut self, command: &str) -> Vec<Effect> {
        let after = command.trim().get("/skill:".len()..).unwrap_or_default().trim();
        let (name, args) = match after.split_once(char::is_whitespace) {
            Some((name, args)) => (name.to_lowercase(), args.trim().to_owned()),
            None => (after.to_lowercase(), String::new()),
        };
        self.invoke_skill(&name, &args, Some(command.trim()))
    }

    fn begin_turn(
        &mut self,
        index: usize,
        text: String,
        skill: Option<(Map<String, Value>, String)>,
    ) -> Vec<Effect> {
        self.active_user = Some(index);
        self.visible_output_started = false;
        self.agent_running = true;
        self.run_started = Some(self.now);
        self.first_invocation.get_or_insert(self.now);
        // Python's `SubagentPanel.prepare_turn`.
        let model = self.model.clone();
        self.subagent_panel.reset(Some(&model));
        self.paused_at = None;
        self.reset_stream();
        self.any_rejected = false;
        self.turn_tokens = 0;
        let shell_context = std::mem::take(&mut self.shell_messages);
        // Python's `_reset_blocked_goal_for_user_turn`, written before the turn.
        let mut effects = self.reset_blocked_goal();
        self.naming_turn = Some(self.thread_id.clone());
        // Python seeds resumed history once per thread.
        if self.response_seeded.insert(self.thread_id.clone())
            && self.entries.iter().any(|e| {
                matches!(e, Entry::Assistant { text, local_only: false, streaming: false, .. }
                    if !text.trim().is_empty())
            })
        {
            self.response_completed.insert(self.thread_id.clone());
        }
        self.begin_turn_stats();
        effects.extend(self.maybe_start_plugin_auto_update());
        effects.push(Effect::Turn {
            thread_id: self.thread_id.clone(),
            input: TurnInput::Prompt { text, shell_context, skill },
        });
        effects
    }

    fn reset_stream(&mut self) {
        self.assistant_idx = None;
        self.reasoning_idx = None;
        self.pending_calls.clear();
        self.current_message_id = None;
        self.streamed_ids.clear();
        self.interrupts.clear();
        self.answers.clear();
        self.usage_by_message.clear();
    }

    fn toggle_latest_collapsible(&mut self) {
        for entry in self.entries.iter_mut().rev() {
            match entry {
                Entry::Reasoning { expanded, .. } => {
                    *expanded = !*expanded;
                    return;
                }
                Entry::Tool(row) if !row.output.is_empty() && !row.superseded => {
                    row.expanded = !row.expanded;
                    return;
                }
                Entry::Skill { body, expanded, .. } if !body.trim().is_empty() => {
                    *expanded = !*expanded;
                    return;
                }
                Entry::Rubric { expanded, .. } => {
                    *expanded = !*expanded;
                    return;
                }
                _ => {}
            }
        }
    }

    /// Python's `action_quit_or_interrupt`.
    fn quit_or_interrupt(&mut self) -> Vec<Effect> {
        let now = self.now;
        self.ctrl_c_presses.retain(|t| now.duration_since(*t) <= CTRL_C_WINDOW);
        self.ctrl_c_presses.push(now);
        let rapid = self.ctrl_c_presses.len() >= 2;
        if let Some(Modal::Threads(picker)) = &self.modal {
            if let Some(id) = picker.selected_id() {
                self.notify("Thread ID copied to clipboard", Severity::Information, 3);
                return vec![Effect::Copy(id)];
            }
            return Vec::new();
        }
        if self.modal.is_some() {
            self.modal = None;
            return Vec::new();
        }
        if self.ask_user.is_some() {
            // Python's `_pending_ask_user_widget.action_cancel()`.
            self.quit_pending = None;
            return self.answer_ask_user(json!({"status": "cancelled"}));
        }
        if self.shell_running {
            self.quit_pending = None;
            return vec![Effect::CancelShell];
        }
        if self.approval.is_some() {
            self.quit_pending = None;
            return self.approval_reject_key();
        }
        if self.goal_review.is_some() {
            self.quit_pending = None;
            return self.goal_review_escape();
        }
        if self.drafting_goal {
            self.quit_pending = None;
            return self.cancel_goal_drafting();
        }
        if self.agent_running {
            if let Some(Entry::User { cancelled, .. }) =
                self.active_user.and_then(|i| self.entries.get_mut(i))
            {
                *cancelled = true;
            }
            self.quit_pending = None;
            return self.cancel_turn();
        }
        if self.quit_pending.is_some() {
            self.exit = Some(0);
            return vec![Effect::Quit];
        }
        if !rapid && !self.editor.text().trim().is_empty() {
            self.quit_pending = None;
            let text = self.editor.text();
            self.notify("Input copied to clipboard", Severity::Information, 3);
            return vec![Effect::Copy(text)];
        }
        self.quit_pending = Some(now);
        self.notify("Press Ctrl+C again to quit", Severity::Information, 3);
        Vec::new()
    }

    /// Python's `action_interrupt` (Esc).
    fn interrupt(&mut self) -> Vec<Effect> {
        let clear_was_pending = self.clear_pending.take();
        if self.ask_user.is_some() {
            return self.ask_user_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        }
        if matches!(self.modal, Some(Modal::ColdCache(_))) {
            return self.cold_cache_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        }
        if self.modal.is_none() && self.cold.handoff.is_some() {
            return self.cancel_cache_handoff();
        }
        if matches!(self.modal, Some(Modal::SkillTrust { .. })) {
            return self.answer_skill_trust(false);
        }
        if matches!(self.modal, Some(Modal::YoloNotice | Modal::AutoNotice { .. })) {
            // The notices' own `action_cancel`.
            return self.notice_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        }
        if matches!(self.modal, Some(Modal::ResumeBlocked(..))) {
            return self.resume_blocked_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        }
        if matches!(self.modal, Some(Modal::CwdSwitch { .. })) {
            return self.cwd_switch_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        }
        if matches!(self.modal, Some(Modal::ThreadAgentSwitch { .. })) {
            return self.thread_agent_switch_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        }
        if matches!(self.modal, Some(Modal::Agents(_))) {
            self.modal = None;
            return Vec::new();
        }
        if matches!(self.modal, Some(Modal::Notifications(_))) {
            return self.notification_center_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        }
        if matches!(self.modal, Some(Modal::UpdateAvailable(_))) {
            return self.update_available_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        }
        if matches!(self.modal, Some(Modal::McpReconnect(_))) {
            return self.mcp_reconnect_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        }
        if matches!(self.modal, Some(Modal::AuthManager(_))) {
            return self.auth_manager_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        }
        if matches!(self.modal, Some(Modal::RestartPrompt { .. })) {
            return self.restart_prompt_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        }
        if matches!(self.modal, Some(Modal::Theme(_))) {
            return self.theme_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        }
        if matches!(self.modal, Some(Modal::InstallPackage(_))) {
            return self.install_confirm_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        }
        if matches!(
            self.modal,
            Some(Modal::ClassifierModels(_) | Modal::GraderModels(..) | Modal::SummaryModels(_))
        ) {
            return self.modal_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        }
        if let Some(modal) = &mut self.modal {
            if let Modal::Threads(picker) = modal
                && picker.confirm_delete.is_some()
            {
                picker.confirm_delete = None;
                return Vec::new();
            }
            self.modal = None;
            return Vec::new();
        }
        if self.approval.is_none() && self.goal_review.is_none() {
            if self.completion.take().is_some() || self.file_completion.take().is_some() {
                return Vec::new();
            }
            if self.editor.mode != InputMode::Normal {
                self.editor.mode = InputMode::Normal;
                return Vec::new();
            }
        }
        if self.shell_running {
            return vec![Effect::CancelShell];
        }
        if self.approval.is_some() {
            return self.approval_reject_key();
        }
        if self.goal_review.is_some() {
            return self.goal_review_escape();
        }
        if self.drafting_goal {
            return self.cancel_goal_drafting();
        }
        if !self.queued.is_empty() {
            if let Some(last) = self.queued.pop() {
                self.editor.set_value(&last);
            }
            return Vec::new();
        }
        if self.offload.running {
            return self.cancel_offload();
        }
        if self.agent_running {
            if let Some(index) = self.active_user
                && let Some(Entry::User { text, cancelled }) = self.entries.get_mut(index)
            {
                *cancelled = true;
                if !self.visible_output_started && self.editor.text().trim().is_empty() {
                    let text = text.clone();
                    self.editor.set_value(&text);
                }
            }
            return self.cancel_turn();
        }
        if self.editor.text().is_empty() {
            return Vec::new();
        }
        if clear_was_pending.is_some() {
            self.editor.clear();
            self.notify("Input cleared (ctrl+z to undo)", Severity::Information, 3);
            return Vec::new();
        }
        self.clear_pending = Some(self.now);
        self.notify("Press Esc again to clear input", Severity::Information, 3);
        Vec::new()
    }

    pub(super) fn cancel_turn(&mut self) -> Vec<Effect> {
        self.finish_pending_calls();
        // Python's `_handle_interrupt_cleanup`.
        for entry in &mut self.entries {
            match entry {
                Entry::Tool(row)
                    if matches!(row.status, ToolStatus::Running | ToolStatus::Pending) =>
                {
                    row.status = ToolStatus::Rejected;
                }
                Entry::Assistant { streaming, .. } => *streaming = false,
                _ => {}
            }
        }
        let marker = format!("{} Interrupted by user", self.glyphs.square_filled);
        self.mount(Entry::App(marker));
        self.end_turn(true);
        let mut effects = vec![Effect::CancelTurn];
        effects.extend(self.drain_queue());
        effects
    }

    fn end_turn(&mut self, interrupted: bool) {
        self.end_turn_stats(false);
        let now = self.now;
        self.subagent_panel.finalize_running(now);
        self.agent_running = false;
        self.run_started = None;
        self.paused_at = None;
        self.approval = None;
        self.active_user = None;
        if self.turn_tokens > 0 {
            self.tokens = self.turn_tokens;
            self.tokens_approximate = interrupted;
        } else if interrupted {
            self.tokens_approximate = true;
        }
    }

    fn drain_queue(&mut self) -> Vec<Effect> {
        if self.busy() || self.queued.is_empty() {
            return Vec::new();
        }
        let next = self.queued.remove(0);
        let mode =
            crate::tui::input::detect_mode_prefix(&next).map_or(InputMode::Normal, |(_, m)| m);
        self.submit(next, mode)
    }

    // ----- approval -----------------------------------------------------------

    fn approval_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let Some(approval) = &mut self.approval else { return Vec::new() };
        if let Some(reason) = &mut approval.reason {
            match key.code {
                KeyCode::Enter => {
                    let text = reason.text().trim().to_owned();
                    return self.decide_reject(if text.is_empty() { None } else { Some(text) });
                }
                KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    reason.insert(&c.to_string())
                }
                KeyCode::Backspace => reason.backspace(),
                KeyCode::Delete => reason.delete(),
                KeyCode::Left => reason.left(),
                KeyCode::Right => reason.right(),
                KeyCode::Home => reason.home(),
                KeyCode::End => reason.end(),
                _ => {}
            }
            return Vec::new();
        }
        let count = approval.options().len();
        match key.code {
            KeyCode::Up | KeyCode::Char('k') => {
                approval.selected = (approval.selected + count - 1) % count
            }
            KeyCode::Down | KeyCode::Char('j') => {
                approval.selected = (approval.selected + 1) % count
            }
            KeyCode::Enter => {
                let selected = approval.selected;
                return self.select_option(selected);
            }
            KeyCode::Char(c @ '1'..='3') => {
                let position = (c as usize) - ('1' as usize);
                if position < count {
                    return self.select_option(position);
                }
            }
            KeyCode::Char('y') => return self.select_option(0),
            KeyCode::Char('a') => {
                if approval.show_auto_option {
                    return self.select_option(1);
                }
            }
            KeyCode::Char('n') => return self.decide_reject(None),
            KeyCode::Char('e') => {
                if approval.has_expandable_command() {
                    approval.expanded = !approval.expanded;
                }
            }
            KeyCode::Tab => {
                approval.selected = count - 1;
                approval.reason = Some(Editor::default());
            }
            _ => {}
        }
        Vec::new()
    }

    /// Python's `action_select_reject` from the app (Esc, Ctrl+C).
    fn approval_reject_key(&mut self) -> Vec<Effect> {
        if let Some(approval) = &mut self.approval
            && approval.reason.is_some()
        {
            approval.reason = None;
            return Vec::new();
        }
        self.decide_reject(None)
    }

    fn select_option(&mut self, option: usize) -> Vec<Effect> {
        let Some(approval) = &self.approval else { return Vec::new() };
        if option + 1 == approval.options().len() {
            return self.decide_reject(None);
        }
        if option == 1 && approval.show_auto_option {
            return if approval.is_auto_fallback() {
                self.switch_to_manual_from_fallback()
            } else {
                self.enable_auto_from_approval()
            };
        }
        self.approve_pending()
    }

    /// Approves every action of the open approval.
    pub(crate) fn approve_pending(&mut self) -> Vec<Effect> {
        let approval = self.approval.take();
        let Some(approval) = approval else { return Vec::new() };
        let decisions: Vec<Value> =
            approval.requests.iter().map(|_| json!({"type": "approve"})).collect();
        for (name, args, _) in &approval.requests {
            self.set_rows_running(name, args);
        }
        self.answers.insert(approval.interrupt_id, json!({ "decisions": decisions }));
        self.next_interrupt()
    }

    fn decide_reject(&mut self, message: Option<String>) -> Vec<Effect> {
        let Some(approval) = self.approval.take() else { return Vec::new() };
        let decision = match &message {
            Some(m) => json!({"type": "reject", "message": m}),
            None => json!({"type": "reject"}),
        };
        let decisions: Vec<Value> = approval.requests.iter().map(|_| decision.clone()).collect();
        self.answers.insert(approval.interrupt_id.clone(), json!({ "decisions": decisions }));
        if message.is_none() {
            // Python's `_reject_tracked_rows`: every row of the turn.
            for entry in &mut self.entries {
                if let Entry::Tool(row) = entry
                    && matches!(row.status, ToolStatus::Pending | ToolStatus::Running)
                {
                    row.status = ToolStatus::Rejected;
                }
            }
            self.any_rejected = true;
            self.interrupts.clear();
            self.mount(Entry::App(
                "Command rejected. Tell the agent what you'd like instead.".into(),
            ));
            self.end_turn(false);
            return self.drain_queue();
        }
        for (name, args, _) in &approval.requests {
            if let Some(index) = self.find_row(name, args)
                && let Some(Entry::Tool(row)) = self.entries.get_mut(index)
            {
                row.status = ToolStatus::Rejected;
                row.reject_reason = message.clone();
            }
        }
        for entry in &mut self.entries {
            if let Entry::Tool(row) = entry
                && row.status == ToolStatus::Pending
            {
                row.status = ToolStatus::Running;
                row.started = Some(self.now);
            }
        }
        self.next_interrupt()
    }

    fn find_row(&self, name: &str, args: &Map<String, Value>) -> Option<usize> {
        self.entries.iter().rposition(|e| {
            matches!(e, Entry::Tool(row) if row.name == name && &row.args == args
                && matches!(row.status, ToolStatus::Pending | ToolStatus::Running))
        })
    }

    fn set_rows_running(&mut self, name: &str, args: &Map<String, Value>) {
        if let Some(index) = self.find_row(name, args)
            && let Some(Entry::Tool(row)) = self.entries.get_mut(index)
        {
            row.status = ToolStatus::Running;
            row.started = Some(self.now);
        }
    }

    /// Shows the next unanswered interrupt, or resumes with the answers.
    /// Answers the skill trust prompt (`{"approved": bool}`); a denial is
    /// remembered for the session.
    /// Keys of the `ask_user` prompt.
    fn ask_user_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        use crate::tui::ask_user::AskUserOutcome;
        let Some(menu) = &mut self.ask_user else { return Vec::new() };
        // Python's `action_open_editor` routes Ctrl+G to a focused
        // ask-user text area.
        if ctrl(&key, 'g')
            && let Some(input) = menu.focused_input()
        {
            self.editor_for_ask_user = true;
            return vec![Effect::OpenEditor(input.text())];
        }
        match menu.on_key(key) {
            AskUserOutcome::None => Vec::new(),
            AskUserOutcome::Toast(text) => {
                self.notify(text, Severity::Warning, 3);
                Vec::new()
            }
            AskUserOutcome::Answered(answers) => {
                self.answer_ask_user(json!({"status": "answered", "answers": answers}))
            }
            AskUserOutcome::Cancelled => self.answer_ask_user(json!({"status": "cancelled"})),
        }
    }

    /// Python's `AskUserWidgetResult` as the interrupt's answer.
    fn answer_ask_user(&mut self, answer: Value) -> Vec<Effect> {
        let Some(menu) = self.ask_user.take() else { return Vec::new() };
        self.answers.insert(menu.interrupt_id, answer);
        self.next_interrupt()
    }

    fn answer_skill_trust(&mut self, approved: bool) -> Vec<Effect> {
        let Some(Modal::SkillTrust { interrupt_id, directory, .. }) = self.modal.take() else {
            return Vec::new();
        };
        if !approved {
            self.skill_trust_denied.insert(directory);
        }
        self.answers.insert(interrupt_id, json!({ "approved": approved }));
        self.next_interrupt()
    }

    pub(super) fn next_interrupt(&mut self) -> Vec<Effect> {
        while let Some(interrupt) = (!self.interrupts.is_empty()).then(|| self.interrupts.remove(0))
        {
            // Python's `_request_ask_user` for an `ask_user` interrupt.
            if interrupt.value.get("type").and_then(Value::as_str) == Some("ask_user") {
                let questions = interrupt
                    .value
                    .get("questions")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
                self.ask_user =
                    Some(crate::tui::ask_user::AskUserMenu::new(interrupt.id.clone(), &questions));
                self.scroll = 0;
                return Vec::new();
            }
            // Python's `_request_skill_trust` for a `skill_trust` interrupt.
            if let Some(request) = crate::skills::trust::parse_skill_trust_request(&interrupt.value)
            {
                if self.skill_trust_denied.contains(&request.directory) {
                    self.mount(Entry::App(format!(
                        "Skill {} was not loaded: you denied trust for {} earlier in this session. Run /reload to be asked again.",
                        request.skill, request.directory
                    )));
                    self.answers.insert(interrupt.id.clone(), json!({"approved": false}));
                    continue;
                }
                self.modal = Some(Modal::SkillTrust {
                    interrupt_id: interrupt.id.clone(),
                    skill: request.skill,
                    directory: request.directory,
                });
                return Vec::new();
            }
            let requests: Vec<(String, Map<String, Value>, Option<String>)> = interrupt
                .value
                .get("action_requests")
                .and_then(Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .map(|r| {
                            (
                                r.get("name")
                                    .and_then(Value::as_str)
                                    .unwrap_or("unknown")
                                    .to_owned(),
                                r.get("args")
                                    .and_then(Value::as_object)
                                    .cloned()
                                    .unwrap_or_default(),
                                r.get("description").and_then(Value::as_str).map(str::to_owned),
                            )
                        })
                        .collect()
                })
                .unwrap_or_default();
            if requests.is_empty() {
                continue;
            }
            if self.approval_mode == ApprovalMode::Yolo {
                let decisions: Vec<Value> =
                    requests.iter().map(|_| json!({"type": "approve"})).collect();
                for (name, args, _) in &requests {
                    self.set_rows_running(name, args);
                }
                self.answers.insert(interrupt.id.clone(), json!({ "decisions": decisions }));
                continue;
            }
            for (name, args, _) in &requests {
                if let Some(index) = self.find_row(name, args)
                    && let Some(Entry::Tool(row)) = self.entries.get_mut(index)
                {
                    row.status = ToolStatus::Pending;
                    row.started = None;
                }
            }
            let bodies = requests
                .iter()
                .map(|(name, args, _)| {
                    approval_body(name, args, &self.config.cwd, self.config.agent_dir.as_deref())
                })
                .collect();
            let mut warnings = Vec::new();
            for (name, args, _) in &requests {
                for (path, text) in iter_string_values(&Value::Object(args.clone()), "") {
                    let issues = detect_dangerous_unicode(&text);
                    if !issues.is_empty() {
                        warnings.push(format!(
                            "{name}.{path}: hidden Unicode ({})",
                            summarize_issues(&issues)
                        ));
                    }
                    if crate::tui::url_safety::looks_like_url_key(&path) {
                        let result = crate::tui::url_safety::check_url_safety(&text);
                        if result.safe {
                            continue;
                        }
                        let mut detail =
                            crate::tui::url_safety::format_warning_detail(&result.warnings);
                        if let Some(domain) = result.decoded_domain {
                            detail = format!("{detail}; decoded host: {domain}");
                        }
                        warnings.push(format!("{name}.{path}: {detail}"));
                    }
                }
            }
            if let Some(started) = self.run_started {
                self.paused_at = Some(self.now.duration_since(started).as_secs());
            }
            self.approval = Some(Approval {
                interrupt_id: interrupt.id,
                requests,
                bodies,
                selected: 0,
                expanded: false,
                reason: None,
                warnings,
                show_auto_option: false,
            });
            let auto_eligible = self.config.auto_eligible;
            if let Some(approval) = &mut self.approval {
                // A live Auto fallback always offers "Switch to Manual".
                approval.show_auto_option = approval.is_auto_fallback() || auto_eligible;
            }
            return Vec::new();
        }
        let answers = std::mem::take(&mut self.answers);
        if answers.is_empty() {
            self.end_turn(false);
            return self.drain_queue();
        }
        if let Some(paused) = self.paused_at.take() {
            self.run_started = Some(self.now - Duration::from_secs(paused));
        }
        self.reset_stream_for_resume();
        vec![Effect::Turn { thread_id: self.thread_id.clone(), input: TurnInput::Resume(answers) }]
    }

    fn reset_stream_for_resume(&mut self) {
        self.assistant_idx = None;
        self.reasoning_idx = None;
        self.pending_calls.clear();
        self.current_message_id = None;
        self.streamed_ids.clear();
    }

    // ----- modal --------------------------------------------------------------

    fn modal_key(&mut self, key: KeyEvent) -> Vec<Effect> {
        let outcome = match &mut self.modal {
            Some(Modal::Threads(picker)) => picker.on_key(key),
            Some(Modal::Models(picker)) => picker.on_key(key),
            Some(Modal::YoloNotice | Modal::AutoNotice { .. }) => return self.notice_key(key),
            // Handled ahead of the global keys in `on_key`.
            Some(Modal::PromptClipboard(_) | Modal::DebugConsole(_)) => return Vec::new(),
            Some(Modal::ThreadName(_)) => return self.thread_name_key(key),
            Some(Modal::Btw(_)) => return self.btw_key(key),
            Some(Modal::Effort(_)) => return self.effort_key(key),
            Some(Modal::CostBreakdown | Modal::CostWarning { .. }) => return self.cost_key(key),
            Some(Modal::ColdCache(_)) => return self.cold_cache_key(key),
            Some(Modal::Context(_)) => return self.context_key(key),
            Some(Modal::InstallPackage(_)) => return self.install_confirm_key(key),
            Some(Modal::Theme(_)) => return self.theme_key(key),
            Some(Modal::Agents(_)) => return self.agents_key(key),
            Some(Modal::ThreadAgentSwitch { .. }) => return self.thread_agent_switch_key(key),
            Some(Modal::CwdSwitch { .. }) => return self.cwd_switch_key(key),
            Some(Modal::ResumeBlocked(..)) => return self.resume_blocked_key(key),
            Some(Modal::Notifications(_)) => return self.notification_center_key(key),
            Some(Modal::AuthManager(_)) => return self.auth_manager_key(key),
            Some(Modal::UpdateAvailable(_)) => return self.update_available_key(key),
            Some(Modal::Mcp(_)) => return self.mcp_viewer_key(key),
            Some(Modal::Plugins(_)) => return self.plugins_key(key),
            Some(Modal::McpReconnect(_)) => return self.mcp_reconnect_key(key),
            Some(Modal::RestartPrompt { .. }) => return self.restart_prompt_key(key),
            Some(Modal::SkillTrust { .. }) => {
                return match key.code {
                    KeyCode::Enter => self.answer_skill_trust(true),
                    KeyCode::Esc => self.answer_skill_trust(false),
                    _ => Vec::new(),
                };
            }
            Some(Modal::SummaryModels(picker)) => {
                let outcome = picker.on_key(key);
                return self.summary_picker_outcome(outcome);
            }
            Some(Modal::GraderModels(picker, source)) => {
                let source = *source;
                match picker.on_key(key) {
                    PickerOutcome::Model(spec) => {
                        self.modal = None;
                        return self.grader_picked(Some(spec), source);
                    }
                    PickerOutcome::Close => {
                        self.modal = None;
                        return self.grader_picked(None, source);
                    }
                    PickerOutcome::Copy(text) => return vec![Effect::Copy(text)],
                    _ => return Vec::new(),
                }
            }
            Some(Modal::ClassifierModels(picker)) => match picker.on_key(key) {
                PickerOutcome::Model(spec) => {
                    self.modal = None;
                    return self.set_classifier(Some(spec));
                }
                PickerOutcome::Close => {
                    self.modal = None;
                    let current = self.auto_classifier_label();
                    self.mount(Entry::App(format!(
                        "Model not changed. Continuing to use {current}"
                    )));
                    return Vec::new();
                }
                PickerOutcome::Copy(text) => return vec![Effect::Copy(text)],
                PickerOutcome::DefaultModel(spec) => {
                    return vec![Effect::SetDefaultClassifier(spec)];
                }
                _ => return Vec::new(),
            },
            None => PickerOutcome::None,
        };
        match outcome {
            PickerOutcome::None => Vec::new(),
            PickerOutcome::Close => {
                self.modal = None;
                Vec::new()
            }
            PickerOutcome::Thread(id) => {
                self.modal = None;
                self.resume_thread(id)
            }
            PickerOutcome::DeleteThread(id) => vec![Effect::DeleteThread(id)],
            PickerOutcome::Copy(text) => vec![Effect::Copy(text)],
            PickerOutcome::Model(spec) => {
                self.modal = None;
                self.switch_model(&spec)
            }
            PickerOutcome::DefaultModel(spec) => vec![Effect::SetDefaultModel(spec)],
        }
    }

    fn resume_thread(&mut self, id: String) -> Vec<Effect> {
        if id == self.thread_id {
            self.notify(format!("Already on thread: {id}"), Severity::Information, 3);
            return Vec::new();
        }
        vec![Effect::LoadThread(id)]
    }

    fn switch_model(&mut self, spec: &str) -> Vec<Effect> {
        let current = format!("{}:{}", self.provider, self.model);
        if spec == current || spec == self.model {
            self.notify(format!("Already using {current}"), Severity::Information, 3);
            return Vec::new();
        }
        vec![Effect::SwitchModel(spec.to_owned())]
    }

    // ----- slash commands -----------------------------------------------------

    fn command(&mut self, command: &str) -> Vec<Effect> {
        let cmd = command.trim().to_lowercase();
        let name = cmd.split_whitespace().next().unwrap_or_default().to_owned();
        let canonical = commands::canonical(&name).map(|c| c.name);
        // Python queues commands of the `QUEUED` tier while the agent works.
        const QUEUED: [&str; 14] = [
            "/clear",
            "/copy",
            "/context",
            "/context-doctor",
            "/cost",
            "/goal",
            "/editor",
            "/offload",
            "/remember",
            "/reload",
            "/skill-creator",
            "/tokens",
            "/tools",
            "/help",
        ];
        // A second `/reload` reaches the in-flight one instead of queueing.
        let coalesce = canonical == Some("/reload") && self.reload.reloading;
        if !coalesce && self.busy() && canonical.is_some_and(|c| QUEUED.contains(&c)) {
            self.queued.push(command.trim().to_owned());
            return Vec::new();
        }
        let user = |app: &mut Self| {
            app.mount(Entry::User { text: command.trim().to_owned(), cancelled: false });
        };
        match canonical {
            Some("/quit") => {
                self.exit = Some(0);
                vec![Effect::Quit]
            }
            Some("/help") => {
                user(self);
                let body = commands::help_body(
                    self.config.experimental,
                    &self.config.newline_shortcut,
                    self.config.editor.as_deref(),
                );
                self.mount(Entry::Help(body));
                Vec::new()
            }
            Some("/version") => {
                user(self);
                self.mount(Entry::App(format!(
                    "deepagents-code version: {}\ndeepagents (SDK) version: {}",
                    self.config.version, self.config.sdk_version
                )));
                Vec::new()
            }
            Some("/clear") | Some("/force-clear") => {
                if canonical == Some("/force-clear") && self.agent_running {
                    let _ = self.cancel_turn();
                }
                let previous = self.thread_id.clone();
                self.previous_thread = Some(previous.clone());
                self.clear_entries();
                self.tokens = 0;
                self.tokens_approximate = false;
                self.thread_id = crate::cli::generate_thread_id();
                self.shell_messages.clear();
                self.cost.inflight = None;
                self.reset_thread_usage(0.0, false, None, 0.0);
                self.mount(Entry::App("Started new thread".into()));
                let mut effects = vec![
                    Effect::HookSessionEnd(crate::hooks::models::SessionEndCause::Clear, previous),
                    Effect::HookSessionStart(crate::hooks::models::SessionStartCause::Clear),
                    self.load_thread_name(),
                ];
                if canonical == Some("/force-clear") {
                    effects.push(Effect::CancelTurn);
                }
                effects
            }
            Some("/tokens") => {
                user(self);
                let text = if self.tokens > 0 {
                    let formatted = format_token_count(self.tokens);
                    let usage = match self.context_limit {
                        Some(limit) if limit > 0 => {
                            #[allow(clippy::cast_precision_loss)]
                            let pct = self.tokens as f64 / limit as f64 * 100.0;
                            format!(
                                "{formatted} / {} tokens ({pct:.0}%)",
                                format_token_count(limit)
                            )
                        }
                        _ => format!("{formatted} tokens used"),
                    };
                    if self.model.is_empty() {
                        usage
                    } else {
                        format!("{usage} {} {}", self.glyphs.separator, self.model)
                    }
                } else {
                    "No token usage yet - send a message to get started".to_owned()
                };
                let text = if self.displayed_cost_usd() > 0.0 {
                    format!("{text}\n\n{}", self.format_cost_summary())
                } else {
                    text
                };
                self.mount(Entry::App(text));
                Vec::new()
            }
            Some("/cost") => self.open_cost_breakdown(),
            Some("/reload") => self.reload_command(command),
            Some("/context") => self.context_command(),
            Some("/notifications") => self.open_notification_center(),
            Some("/auth" | "/connect") => self.auth_command(),
            Some("/mcp") => self.mcp_command(command),
            Some("/plugins") => self.plugins_command(command),
            Some("/offload") => self.offload_command(command),
            Some("/context-doctor") => {
                user(self);
                vec![Effect::ContextDoctor]
            }
            Some("/theme") => self.theme_command(),
            Some("/agents") => self.agents_command(),
            Some("/install") => self.install_command(command),
            Some("/uninstall") => self.uninstall_command(command),
            Some("/restart") => self.restart_command(command),
            Some("/copy") => {
                user(self);
                let latest = self.entries.iter().rev().find_map(|e| match e {
                    Entry::Assistant { text, local_only: false, streaming, .. }
                        if !text.trim().is_empty() =>
                    {
                        Some((text.clone(), *streaming))
                    }
                    _ => None,
                });
                match latest {
                    Some((_, true)) => {
                        self.mount(Entry::App(
                            "Latest assistant message is still streaming; try again in a moment."
                                .into(),
                        ));
                        Vec::new()
                    }
                    Some((text, false)) => {
                        self.mount(Entry::App("Copied latest response to clipboard.".into()));
                        vec![Effect::Copy(text)]
                    }
                    None => {
                        self.mount(Entry::App("No message to copy yet.".into()));
                        Vec::new()
                    }
                }
            }
            Some("/yolo") => self.approval_mode_command(ApprovalMode::Yolo),
            Some("/manual") => self.approval_mode_command(ApprovalMode::Manual),
            Some("/auto") => self.auto_command(command),
            Some("/remember") => {
                let args = command.trim().get("/remember".len()..).unwrap_or_default().trim();
                let has_conversation = self.entries.iter().any(|e| {
                    matches!(e, Entry::User { .. } | Entry::Assistant { .. } | Entry::Skill { .. })
                });
                if args.is_empty() && !has_conversation {
                    user(self);
                    self.mount(Entry::App(
                        "Nothing to remember yet. Start a conversation first, then use /remember to capture learnings.".into(),
                    ));
                    return Vec::new();
                }
                let rewritten = if args.is_empty() {
                    "/skill:remember".to_owned()
                } else {
                    format!("/skill:remember {args}")
                };
                self.skill_command(&rewritten)
            }
            Some("/skill-creator") => {
                let args = command.trim().get("/skill-creator".len()..).unwrap_or_default().trim();
                let rewritten = if args.is_empty() {
                    "/skill:skill-creator".to_owned()
                } else {
                    format!("/skill:skill-creator {args}")
                };
                self.skill_command(&rewritten)
            }
            Some("/threads") => self.threads_command(command),
            Some("/prompts") => {
                // Python's `_prompt_clipboard_block_reason`: the command says
                // why instead of doing nothing.
                let reason = if self.modal.is_some() {
                    Some("Close the open dialog before opening the prompt clipboard.")
                } else if self.approval.is_some() {
                    Some("Answer the pending approval before opening the prompt clipboard.")
                } else if self.goal_review.is_some() {
                    Some("Finish the goal review before opening the prompt clipboard.")
                } else {
                    None
                };
                match reason {
                    Some(reason) => {
                        self.mount(Entry::App(reason.into()));
                        Vec::new()
                    }
                    None => self.open_prompt_clipboard(),
                }
            }
            Some("/goal") => self.goal_command(command),
            Some("/rubric") => self.rubric_command(command),
            Some("/scrollbar") => self.toggle_ui(display::UiToggle::Scrollbar),
            Some("/tools") => self.tools_command(command),
            Some("/update") => {
                user(self);
                match crate::tui::update_cmd::parse_update_options(command) {
                    Ok((prerelease, deps_only)) => vec![Effect::Update { prerelease, deps_only }],
                    Err(message) => {
                        self.mount(Entry::App(message));
                        Vec::new()
                    }
                }
            }
            Some("/auto-update") => vec![Effect::ToggleAutoUpdate],
            Some("/btw") => self.btw_command(command),
            Some("/effort") => self.effort_command(command),
            Some("/rename") => {
                let args = command.trim().split_once(' ').map_or("", |(_, rest)| rest);
                self.rename_command(args)
            }
            Some("/trace") => {
                // Python's `/trace` without a LangSmith project.
                user(self);
                self.mount(Entry::App(
                    "LangSmith tracing is not configured. Run `/auth` and select LangSmith to \
                     enable tracing."
                        .into(),
                ));
                Vec::new()
            }
            Some("/timestamps") => self.toggle_ui(display::UiToggle::Timestamps),
            Some("/line-numbers") => self.toggle_ui(display::UiToggle::LineNumbers),
            Some("/model") => self.model_command(command),
            Some("/editor") => vec![Effect::OpenEditor(self.editor.text())],
            Some("/docs") | Some("/changelog") | Some("/feedback") => {
                let url = match canonical {
                    Some("/docs") => commands::DOCS_URL,
                    Some("/changelog") => "https://github.com/langchain-ai/deepagents/releases",
                    _ => "https://github.com/langchain-ai/deepagents/issues/new/choose",
                };
                user(self);
                self.mount(Entry::App(format!("Open: {url}")));
                Vec::new()
            }
            Some(other) => {
                user(self);
                self.mount(Entry::App(format!(
                    "{other} is not available in this version of dcode."
                )));
                Vec::new()
            }
            None => {
                if name.starts_with("/skill:") {
                    return self.skill_command(command);
                }
                // Hidden commands.
                if cmd == "/debug" {
                    return self.open_debug_console();
                }
                if cmd == "/debug-error" {
                    self.mount(Entry::Error(
                        "Server failed to start: RuntimeError: Server process exited with code 3"
                            .into(),
                    ));
                    return Vec::new();
                }
                user(self);
                self.mount(Entry::App(format!("Unknown command: {cmd}")));
                Vec::new()
            }
        }
    }

    fn threads_command(&mut self, command: &str) -> Vec<Effect> {
        let args: Vec<&str> = command.split_whitespace().skip(1).collect();
        if args.is_empty() {
            self.modal = Some(Modal::Threads(ThreadPicker::new(
                self.thread_id.clone(),
                self.config.cwd.to_string_lossy().into_owned(),
                self.threads_cache.clone(),
                self.glyphs,
            )));
            return vec![Effect::LoadThreads];
        }
        if args[0] != "-r" {
            self.mount(Entry::User { text: command.trim().to_owned(), cancelled: false });
            self.mount(Entry::App(
                "Usage: /threads (open selector) or /threads -r [ID] (resume the previous or a specific thread).".into(),
            ));
            return Vec::new();
        }
        if args.len() > 2 {
            self.mount(Entry::User { text: command.trim().to_owned(), cancelled: false });
            self.mount(Entry::App("Usage: /threads -r [ID] accepts at most one thread ID.".into()));
            return Vec::new();
        }
        self.mount(Entry::User { text: command.trim().to_owned(), cancelled: false });
        vec![Effect::ResolveResumeTarget {
            requested: args.get(1).map(|id| (*id).to_owned()),
            previous: self.previous_thread.clone(),
            current: self.thread_id.clone(),
            agent: self.config.assistant_id.clone(),
        }]
    }

    fn model_command(&mut self, command: &str) -> Vec<Effect> {
        let raw = command.trim()
            [command.trim().find(char::is_whitespace).unwrap_or(command.trim().len())..]
            .trim();
        if let Some(rest) = raw.strip_prefix("--default") {
            self.mount(Entry::User { text: command.trim().to_owned(), cancelled: false });
            let arg = rest.trim();
            if arg == "--clear" {
                return vec![Effect::SetDefaultModel(None)];
            }
            if !arg.is_empty() {
                return vec![Effect::SetDefaultModel(Some(arg.to_owned()))];
            }
            self.mount(Entry::App(
                "Usage: /model --default provider:model\n       /model --default --clear".into(),
            ));
            return Vec::new();
        }
        if !raw.is_empty() {
            self.mount(Entry::User { text: command.trim().to_owned(), cancelled: false });
            return self.switch_model(raw);
        }
        self.modal = Some(Modal::Models(ModelPicker::new(
            &self.provider,
            &self.model,
            self.config.default_model.clone(),
            self.glyphs,
        )));
        Vec::new()
    }

    // ----- background -----------------------------------------------------------

    /// Handles the result of background work.
    pub fn on_background(&mut self, event: Background) -> Vec<Effect> {
        match event {
            Background::Chunk(chunk) => {
                if self.agent_running {
                    self.on_chunk(&chunk);
                }
                Vec::new()
            }
            Background::Custom(data) => {
                if self.agent_running {
                    return self.on_custom(&data);
                }
                Vec::new()
            }
            Background::Message(message) => {
                if self.agent_running && !self.on_pinned_skill(&message) {
                    self.on_message(message);
                }
                Vec::new()
            }
            Background::Interrupts(found) => {
                if self.agent_running {
                    self.finish_pending_calls();
                    self.interrupts.extend(found);
                }
                Vec::new()
            }
            Background::TurnDone(result) => self.on_turn_done(result),
            Background::Offloaded { generation, automatic, result } => {
                self.on_offloaded(generation, automatic, result)
            }
            Background::SummaryModelSet(result) => {
                self.on_summary_model_set(result);
                Vec::new()
            }
            Background::DefaultSummarizationSaved(spec, result) => {
                self.on_default_summarization_saved(spec, result);
                Vec::new()
            }
            Background::ShellDone { output, code, error } => {
                self.on_shell_done(output, code, error)
            }
            Background::Threads(result) => {
                match result {
                    Ok(threads) => {
                        self.threads_cache.clone_from(&threads);
                        if let Some(Modal::Threads(picker)) = &mut self.modal {
                            picker.set_threads(threads);
                        }
                    }
                    Err(error) => {
                        if let Some(Modal::Threads(picker)) = &mut self.modal {
                            picker.set_threads(Vec::new());
                        }
                        self.notify(
                            format!("Could not reload threads: {error}"),
                            Severity::Error,
                            5,
                        );
                    }
                }
                Vec::new()
            }
            Background::ThreadDeleted(id, result) => {
                match result {
                    Ok(_) => {
                        self.threads_cache.retain(|t| t.thread_id != id);
                        if let Some(Modal::Threads(picker)) = &mut self.modal {
                            picker.remove(&id);
                        }
                    }
                    Err(error) => {
                        self.notify(format!("Failed to delete thread: {error}"), Severity::Error, 5)
                    }
                }
                Vec::new()
            }
            Background::ThreadMessages(id, result) => {
                match result {
                    Ok(messages) => {
                        if self.thread_id != id {
                            self.previous_thread = Some(self.thread_id.clone());
                        }
                        self.show_thread(id.clone(), &messages);
                        // Python's `_ThreadLoadPayload.has_model_usage`.
                        let has_usage =
                            messages.iter().any(|m| matches!(m, Message::Ai(_) | Message::Tool(_)));
                        self.cost.inflight = None;
                        let mut effects = vec![
                            Effect::RestoreThreadUsage { thread_id: id.clone(), has_usage },
                            self.load_thread_name(),
                            Effect::SyncGoalState {
                                thread_id: id.clone(),
                                goal_grade: None,
                                drain: false,
                            },
                        ];
                        if let Some(switch) = self
                            .pending_agent_switch
                            .take_if(|s| s.resume.as_deref() == Some(id.as_str()))
                        {
                            effects.push(Effect::HookSessionStart(
                                crate::hooks::models::SessionStartCause::Resume,
                            ));
                            effects.extend(self.confirm_agent_switch(switch));
                        }
                        return effects;
                    }
                    Err(error) => {
                        if self.pending_agent_switch.take().is_some() {
                            self.agent_switching = false;
                        }
                        self.mount(Entry::Error(format!(
                            "Failed to switch to thread {id}: {error}."
                        )));
                    }
                }
                Vec::new()
            }
            Background::ModelSwitched(spec, result) => {
                match result {
                    Ok((provider, model, limit)) => {
                        self.provider = provider;
                        self.model = model;
                        self.context_limit = limit;
                        let display = format!("{}:{}", self.provider, self.model);
                        let suffix = if self.auto_classifier.is_none() {
                            ". Auto-mode classifier model also switched."
                        } else {
                            ""
                        };
                        self.mount(Entry::App(format!("Switched to {display}{suffix}")));
                    }
                    Err(error) => {
                        let _ = spec;
                        self.mount(Entry::Error(format!("Failed to switch model: {error}")));
                    }
                }
                Vec::new()
            }
            Background::DefaultClassifierSaved(spec, result) => {
                // Python's `_set_default` with the classifier scope.
                match (spec, result) {
                    (Some(spec), Ok(())) => {
                        self.config.auto_classifier = Some(spec.clone());
                        if let Some(Modal::ClassifierModels(picker)) = &mut self.modal {
                            picker.default_spec = Some(spec.clone());
                        }
                        self.notify(
                            format!("Default classifier model set to {spec}"),
                            Severity::Information,
                            3,
                        );
                        if self.config.auto_classifier_env_override {
                            self.notify(
                                "Default classifier model saved. DEEPAGENTS_CODE_AUTO_CLASSIFIER_MODEL is currently set; if it remains set, it overrides this default at next launch.",
                                Severity::Warning,
                                10,
                            );
                        }
                    }
                    (None, Ok(())) => {
                        self.config.auto_classifier = None;
                        if let Some(Modal::ClassifierModels(picker)) = &mut self.modal {
                            picker.default_spec = None;
                        }
                        self.notify("Default classifier model cleared", Severity::Information, 3);
                    }
                    (_, Err(error)) => self.notify(error, Severity::Error, 10),
                }
                Vec::new()
            }
            Background::DefaultModelSaved(spec, result) => {
                match (spec, result) {
                    (Some(spec), Ok(())) => {
                        self.config.default_model = Some(spec.clone());
                        if let Some(Modal::Models(picker)) = &mut self.modal {
                            picker.default_spec = Some(spec.clone());
                        }
                        self.mount(Entry::App(format!("Default model set to {spec}")));
                    }
                    (None, Ok(())) => {
                        self.config.default_model = None;
                        if let Some(Modal::Models(picker)) = &mut self.modal {
                            picker.default_spec = None;
                        }
                        self.mount(Entry::App(
                            "Default model cleared. Future launches will use recent model or auto-detect.".into(),
                        ));
                    }
                    (_, Err(error)) => {
                        self.mount(Entry::Error(error));
                    }
                }
                Vec::new()
            }
            Background::EditorClosed(text) => {
                if std::mem::take(&mut self.editor_for_ask_user) {
                    // `allow_empty=True`: an emptied file clears the answer.
                    if let Some(text) = text
                        && let Some(input) =
                            self.ask_user.as_mut().and_then(|menu| menu.focused_input())
                    {
                        input.set_value(text.trim_end_matches(['\n', '\r']));
                    }
                    return Vec::new();
                }
                if let Some(text) = text {
                    let text = text.trim_end_matches(['\n', '\r']).to_owned();
                    self.editor.set_value(&text);
                }
                Vec::new()
            }
            Background::Copied(_) => Vec::new(),
            Background::GoalDrafted(result) => self.on_goal_drafted(result),
            Background::GoalStatePersisted(after, ok) => self.on_goal_persisted(after, ok),
            Background::GraderSet(change, result) => self.on_grader_set(change, result),
            Background::UiBoolSaved(toggle, result, verdict) => {
                self.ui_bool_saved(toggle, result, &verdict)
            }
            Background::ToolsListed(result) => self.tools_listed(result),
            Background::UpdateMessages(messages) => {
                for (error, text) in messages {
                    self.mount(if error { Entry::Error(text) } else { Entry::App(text) });
                }
                Vec::new()
            }
            Background::ThreadNameGenerated { thread_id, automatic, revision, outcome } => {
                self.thread_name_generated(thread_id, automatic, revision, outcome)
            }
            Background::ThreadUsageRestored { thread_id, values, has_usage, side } => {
                if thread_id == self.thread_id {
                    self.restore_thread_usage(&thread_id, &values, has_usage, side);
                    // Python's thread-load `cache_state`.
                    self.sync_cache_state_from_state(&values);
                    self.refresh_cache_timing();
                    self.skip_lapsed_cache_expiry();
                }
                Vec::new()
            }
            Background::SessionCostState { thread_id, values, side } => {
                self.sync_session_cost(&thread_id, &values, side);
                // Python's `_sync_session_cost_from_checkpoint`, then
                // `_refresh_cache_timing`.
                if thread_id == self.thread_id {
                    self.sync_cache_state_from_state(&values);
                    self.refresh_cache_timing();
                }
                Vec::new()
            }
            Background::ColdCacheSuppressed(result) => {
                self.on_cold_cache_suppressed(result);
                Vec::new()
            }
            Background::CacheHandoff { thread_id, result } => {
                self.on_cache_handoff(&thread_id, result)
            }
            Background::HandoffShellSaved { thread_id, count } => {
                if thread_id == self.thread_id {
                    let count = count.min(self.shell_messages.len());
                    self.shell_messages.drain(..count);
                }
                Vec::new()
            }
            Background::Reloaded { restart, report } => self.on_reloaded(restart, report),
            Background::InstallFailed { output, log } => self.on_install_result(output, log),
            Background::ThemeSaved(result) => self.on_theme_saved(result),
            message @ (Background::SuppressedWarnings(_)
            | Background::WarningToggleSaved { .. }
            | Background::NotificationSuppressed { .. }
            | Background::UrlOpened { .. }) => self.on_notification_background(message),
            message @ (Background::AuthRows { .. }
            | Background::Codex(_)
            | Background::AuthProbed { .. }
            | Background::CredentialSaved { .. }
            | Background::CredentialDeleted { .. }
            | Background::AuthEnvReloaded { .. }) => self.on_auth_background(message),
            Background::UpdateChecked { check, periodic } => {
                self.on_update_checked(check.map(|c| *c), periodic)
            }
            Background::UpdateInstall(event) => self.on_update_install(event),
            Background::McpLogin { server, event } => self.on_mcp_login(server, event),
            Background::Plugins(event) => self.on_plugin_event(event),
            Background::McpDisableToggled { server, disabled, ok, detail } => {
                self.on_mcp_disable_toggled(server, disabled, ok, detail)
            }
            Background::Agents { names, default } => self.on_agents(names, default),
            Background::DefaultAgentSaved { target, ok } => self.on_default_agent_saved(target, ok),
            Background::AgentSwitched(switch) => self.on_agent_switched(switch),
            Background::ResumeTarget(target) => self.on_resume_target(target),
            Background::ResumeBlock { thread, agent, block } => {
                self.on_resume_block(thread, agent, block)
            }
            Background::ThreadCwd { thread, agent, raw, status, settings_change } => {
                self.on_thread_cwd(thread, agent, raw, status, settings_change)
            }
            Background::AppText(text) => {
                self.mount(Entry::App(text));
                Vec::new()
            }
            Background::CwdSwitched { target, result, resume } => {
                self.on_cwd_switched(target, result, resume)
            }
            Background::TerminalThemeSaved { term_program, name, result } => {
                self.on_terminal_theme_saved(term_program, name, result)
            }
            Background::ContextUsage { context, conversation } => {
                self.on_context_usage(context, conversation)
            }
            Background::SideCost { thread_id, breakdown } => {
                self.side_cost_refreshed(&thread_id, breakdown);
                Vec::new()
            }
            Background::NestedCostEvent(data) => {
                if self.agent_running {
                    self.on_cost_event(&data, false);
                }
                Vec::new()
            }
            Background::Usage { message, metadata, main } => {
                if main {
                    self.cache_usage(&message, &metadata);
                }
                if self.agent_running {
                    self.record_stream_usage(&message, Some(&metadata), main);
                }
                Vec::new()
            }
            Background::StatusModelSynced { effort, hint } => {
                self.effort_label = effort;
                self.argument_hint_overrides.insert("effort".into(), hint);
                Vec::new()
            }
            Background::Notify(text, severity, seconds) => {
                self.notify(text, severity, seconds);
                Vec::new()
            }
            Background::EffortSelectorReady(command, result) => {
                self.effort_selector_ready(command, result)
            }
            Background::EffortMessages(messages) => self.effort_messages(messages),
            Background::BtwChecked { thread_id, question, has_messages } => {
                self.btw_checked(thread_id, question, has_messages)
            }
            Background::BtwText { generation, fragment } => self.btw_text(generation, &fragment),
            Background::BtwAnswered { thread_id, question, generation, result } => {
                self.btw_answered(thread_id, question, generation, result)
            }
            Background::ThreadNameLoaded { thread_id, revision, name } => {
                if thread_id == self.thread_id && revision == self.thread_name_revision {
                    self.thread_name = name.unwrap_or_default();
                }
                Vec::new()
            }
            Background::ThreadNameSaved { thread_id, name, result } => {
                self.thread_name_saved(thread_id, name, result)
            }
            Background::AutoUpdateToggled((warning, text)) => {
                let severity = if warning { Severity::Warning } else { Severity::Information };
                self.notify(text, severity, 5);
                Vec::new()
            }
            Background::GoalStateSynced { values, goal_grade, drain } => {
                self.on_goal_synced(values, goal_grade, drain)
            }
        }
    }

    fn show_thread(&mut self, id: String, messages: &[Message]) {
        self.clear_entries();
        self.thread_id = id.clone();
        self.tokens = 0;
        self.tokens_approximate = false;
        self.tool_rows.clear();
        for message in messages {
            match message {
                Message::Human { .. } => {
                    if crate::goal::notice::is_internal_message(message) {
                        continue;
                    }
                    let text = message.text();
                    if text.starts_with("<user_shell_command>") {
                        continue;
                    }
                    self.mount(Entry::User { text, cancelled: false });
                }
                Message::Ai(ai) => {
                    if let Some(usage) = &ai.usage {
                        self.tokens = usage.input_tokens + usage.output_tokens;
                    }
                    self.render_ai(ai, false);
                }
                Message::Tool(tool) => self.on_tool_result(tool, false),
                _ => {}
            }
        }
        self.assistant_idx = None;
        self.reasoning_idx = None;
        self.mount(Entry::App(format!("Resumed thread: {id}")));
    }

    fn on_turn_done(&mut self, result: Result<(), String>) -> Vec<Effect> {
        if !self.agent_running {
            return Vec::new();
        }
        self.finish_pending_calls();
        for entry in &mut self.entries {
            if let Entry::Assistant { streaming, .. } = entry {
                *streaming = false;
            }
        }
        let naming_turn = self.naming_turn.take();
        // Python clears `_cache_reconciliation_pending` when the turn ends.
        self.cold.reconciliation_pending = false;
        self.clear_retry_spinner();
        if let Err(error) = result {
            // Python's `_stamp_cache_identity_locally` for an interrupted
            // turn that reached the model.
            if self.cost.inflight.as_ref().is_some_and(|(_, stats)| stats.request_count > 0) {
                self.stamp_cache_identity_locally();
            }
            self.mount(Entry::Error(error));
            self.end_turn(false);
            return self.goal_sync_or_drain(false);
        }
        if !self.interrupts.is_empty() {
            return self.next_interrupt();
        }
        // Python's `_mark_thread_turn_completed`, then the checkpoint read.
        self.end_turn_stats(true);
        self.end_turn(false);
        let cost_sync = Effect::SyncSessionCost { thread_id: self.thread_id.clone() };
        // Python names the thread after its first completed prompt turn.
        let mut naming = Vec::new();
        if let Some(thread_id) = naming_turn
            && self.response_completed.insert(thread_id.clone())
        {
            naming = self.maybe_auto_name_thread(thread_id);
        }
        naming.extend(self.apply_deferred_effort());
        naming.extend(self.apply_deferred_mcp());
        naming.extend(self.apply_deferred_summary());
        naming.insert(0, cost_sync);
        let mut effects = self.goal_sync_or_drain(true);
        effects.splice(0..0, naming);
        effects
    }

    fn on_shell_done(
        &mut self,
        output: String,
        code: Option<i32>,
        error: Option<String>,
    ) -> Vec<Effect> {
        let Some((command, incognito)) = self.shell_command.take() else { return Vec::new() };
        self.shell_running = false;
        let body_for_model;
        if let Some(error) = error {
            self.mount(Entry::Error(error.clone()));
            body_for_model = error;
        } else {
            if output.is_empty() {
                self.mount(Entry::App("Command completed (no output)".into()));
            } else {
                self.mount(Entry::Assistant {
                    text: format!("```text\n{output}\n```"),
                    local_only: true,
                    streaming: false,
                });
            }
            if let Some(code) = code
                && code != 0
            {
                self.mount(Entry::Error(format!("Exit code: {code}")));
            }
            body_for_model = output;
        }
        if !incognito {
            let code = code.map_or_else(|| "unknown".to_owned(), |c| c.to_string());
            let body =
                if body_for_model.is_empty() { "(no output)".to_owned() } else { body_for_model };
            self.shell_messages.push(format!(
                "<user_shell_command>\n<command>\n{command}\n</command>\n<result>\nExit code: {code}\nOutput:\n{body}\n</result>\n</user_shell_command>"
            ));
        }
        self.drain_queue()
    }

    /// The `!` command was cancelled.
    pub fn on_shell_cancelled(&mut self) -> Vec<Effect> {
        if let Some((command, incognito)) = self.shell_command.take() {
            self.shell_running = false;
            if !incognito {
                self.shell_messages.push(format!(
                    "<user_shell_command>\n<command>\n{command}\n</command>\n<result>\nExit code: unknown\nOutput:\nCommand interrupted\n</result>\n</user_shell_command>"
                ));
            }
        }
        self.drain_queue()
    }

    // ----- streaming ------------------------------------------------------------

    fn record_usage(&mut self, id: Option<&str>, input: u64, output: u64) {
        let key = id.unwrap_or_default().to_owned();
        // Python's `SessionStats.record_request`.
        self.session_input_tokens += input;
        self.session_output_tokens += output;
        if !self.usage_by_message.contains_key(&key) {
            self.session_requests += 1;
        }
        let total = self.usage_by_message.entry(key).or_insert(0);
        *total += input + output;
        let total = *total;
        self.turn_tokens = self.turn_tokens.max(total);
    }

    fn on_chunk(&mut self, chunk: &AiMessageChunk) {
        if !chunk.deltas.is_empty() {
            self.clear_retry_spinner();
        }
        if chunk.id.is_some() && chunk.id != self.current_message_id {
            self.finish_pending_calls();
            self.current_message_id.clone_from(&chunk.id);
            if let Some(id) = &chunk.id {
                self.streamed_ids.insert(id.clone());
            }
            self.close_text();
        }
        if let Some(usage) = &chunk.usage {
            let id = chunk.id.clone();
            self.record_usage(id.as_deref(), usage.input_tokens, usage.output_tokens);
        }
        for delta in &chunk.deltas {
            match delta {
                ContentDelta::Text { text, .. } => self.append_text(text),
                ContentDelta::Reasoning { reasoning, .. } => self.append_reasoning(reasoning),
                ContentDelta::ToolCall { index, id, name, args } => {
                    let call = self.pending_calls.entry(*index).or_default();
                    if let Some(id) = id.as_ref().filter(|i| !i.is_empty()) {
                        call.id = Some(id.clone());
                    }
                    if let Some(name) = name.as_ref().filter(|n| !n.is_empty()) {
                        call.name = Some(name.clone());
                    }
                    call.args.push_str(args);
                }
                ContentDelta::Block { block, .. } => self.render_block(block, true),
                _ => {}
            }
        }
    }

    fn close_text(&mut self) {
        if let Some(Entry::Assistant { streaming, .. }) =
            self.assistant_idx.and_then(|i| self.entries.get_mut(i))
        {
            *streaming = false;
        }
        self.assistant_idx = None;
        self.reasoning_idx = None;
    }

    fn append_text(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        self.visible_output_started = true;
        self.reasoning_idx = None;
        match self.assistant_idx.and_then(|i| self.entries.get_mut(i)) {
            Some(Entry::Assistant { text: existing, .. }) => existing.push_str(text),
            _ => {
                if text.trim().is_empty() {
                    return;
                }
                let index = self.mount(Entry::Assistant {
                    text: text.trim_start_matches('\n').to_owned(),
                    local_only: false,
                    streaming: true,
                });
                self.assistant_idx = Some(index);
            }
        }
        if self.scroll == 0 {
            self.scroll = 0;
        }
    }

    fn append_reasoning(&mut self, text: &str) {
        if text.is_empty() {
            return;
        }
        self.visible_output_started = true;
        match self.reasoning_idx.and_then(|i| self.entries.get_mut(i)) {
            Some(Entry::Reasoning { text: existing, .. }) => existing.push_str(text),
            _ => {
                if text.trim().is_empty() {
                    return;
                }
                let index = self.mount(Entry::Reasoning { text: text.to_owned(), expanded: true });
                self.reasoning_idx = Some(index);
                self.assistant_idx = None;
            }
        }
    }

    fn render_block(&mut self, block: &ContentBlock, streamed: bool) {
        match block {
            ContentBlock::Text { text, .. } => self.append_text(text),
            ContentBlock::Reasoning(r) => self.append_reasoning(&r.reasoning),
            ContentBlock::ToolCall(call) => {
                let args = call.args.as_object().cloned().unwrap_or_default();
                self.mount_tool(&call.id, &call.name, args, streamed);
            }
            _ => {}
        }
    }

    /// Drops the tool-call fragments of an interrupted model attempt.
    pub(super) fn drop_pending_tool_calls(&mut self) {
        self.pending_calls.clear();
    }

    /// Detaches the streamed reply so the next text starts a new one.
    pub(super) fn detach_streamed_reply(&mut self) {
        self.close_text();
        self.current_message_id = None;
    }

    fn finish_pending_calls(&mut self) {
        let calls = std::mem::take(&mut self.pending_calls);
        for (_, call) in calls {
            let Some(name) = call.name else { continue };
            let args = serde_json::from_str::<Value>(&call.args)
                .ok()
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_default();
            let id = call.id.unwrap_or_default();
            self.mount_tool(&id, &name, args, true);
        }
    }

    fn mount_tool(&mut self, id: &str, name: &str, args: Map<String, Value>, live: bool) {
        if !id.is_empty() && self.tool_rows.contains_key(id) {
            // The full message repeats the streamed call: keep its parsed args.
            if let Some(Entry::Tool(row)) =
                self.tool_rows.get(id).and_then(|i| self.entries.get_mut(*i))
                && row.args.is_empty()
            {
                row.args = args;
            }
            return;
        }
        self.visible_output_started = true;
        self.assistant_idx = None;
        self.reasoning_idx = None;
        if live
            && let Some(op) =
                FileOp::start(name, &args, &self.config.cwd, self.config.agent_dir.as_deref())
        {
            self.file_ops.insert(id.to_owned(), op);
        }
        let index = self.mount(Entry::Tool(ToolRow {
            id: id.to_owned(),
            name: name.to_owned(),
            args,
            status: if live { ToolStatus::Running } else { ToolStatus::Success },
            output: String::new(),
            expanded: false,
            started: live.then_some(self.now),
            duration: None,
            reject_reason: None,
            superseded: false,
        }));
        if !id.is_empty() {
            self.tool_rows.insert(id.to_owned(), index);
        }
    }

    fn on_message(&mut self, message: Message) {
        match &message {
            Message::Ai(ai) => {
                if let Some(usage) = &ai.usage
                    && ai.id.as_ref().is_none_or(|id| !self.streamed_ids.contains(id))
                {
                    self.record_usage(ai.id.as_deref(), usage.input_tokens, usage.output_tokens);
                }
                let streamed = ai.id.as_ref().is_some_and(|id| self.streamed_ids.contains(id));
                self.finish_pending_calls();
                if streamed {
                    // Text was streamed; take the parsed tool calls only.
                    for call in ai.tool_calls() {
                        let args = call.args.as_object().cloned().unwrap_or_default();
                        self.mount_tool(&call.id, &call.name, args, true);
                    }
                    self.close_text();
                } else {
                    self.close_text();
                    self.render_ai(ai, true);
                    self.close_text();
                }
            }
            Message::Tool(tool) => {
                self.finish_pending_calls();
                self.close_text();
                self.on_tool_result(tool, true);
            }
            _ => {}
        }
    }

    fn render_ai(&mut self, ai: &AiMessage, live: bool) {
        for block in &ai.content {
            match block {
                ContentBlock::ToolCall(_) => {}
                other => self.render_block(other, live),
            }
        }
        for call in ai.tool_calls() {
            let args = call.args.as_object().cloned().unwrap_or_default();
            self.mount_tool(&call.id, &call.name, args, live);
        }
        self.close_text();
    }

    fn on_tool_result(&mut self, tool: &ToolMessage, live: bool) {
        let Some(&index) = self.tool_rows.get(&tool.tool_call_id) else { return };
        let now = self.now;
        let output = tool.text();
        let mut diff = None;
        if let Some(Entry::Tool(row)) = self.entries.get_mut(index) {
            if matches!(row.status, ToolStatus::Rejected | ToolStatus::Skipped) && live {
                return;
            }
            let is_error = tool.is_error;
            if is_error {
                row.status = ToolStatus::Error;
                let command = (row.name == "execute")
                    .then(|| command_of(&row.args))
                    .filter(|c| !c.trim().is_empty());
                row.output = match command {
                    Some(command) => format!("$ {command}\n\n{output}"),
                    None => output,
                };
                row.expanded = true;
            } else {
                let elapsed = row.started.map(|s| now.duration_since(s).as_secs_f64());
                row.status = ToolStatus::Success;
                row.duration =
                    if TIMED_SUCCESS_TOOLS.contains(&row.name.as_str()) { elapsed } else { None };
                row.output =
                    if row.name == "ask_user" { output } else { strip_success_exit_line(&output) };
                if live && let Some(op) = self.file_ops.remove(&tool.tool_call_id) {
                    diff = op.finish();
                }
            }
        }
        if let Some(mut diff) = diff
            && diff.diff.is_some()
        {
            if diff.tool == "edit_file"
                && let Some(Entry::Tool(row)) = self.entries.get_mut(index)
            {
                row.superseded = true;
            }
            diff.show_numbers = self.show_diff_line_numbers;
            self.mount(Entry::Diff(diff));
        }
    }

    /// Context usage as a percentage of the limit.
    pub fn context_percent(&self) -> Option<f64> {
        let limit = self.context_limit.filter(|l| *l > 0)?;
        #[allow(clippy::cast_precision_loss)]
        let pct = self.tokens as f64 / limit as f64 * 100.0;
        Some(pct.clamp(0.0, 100.0))
    }

    /// Whole seconds the current turn has run.
    pub fn elapsed_secs(&self) -> u64 {
        self.run_started.map_or(0, |s| self.now.duration_since(s).as_secs())
    }
}

/// Python's `_strip_success_exit_line`: drops a trailing
/// `[Command succeeded with exit code 0]` line of `execute`.
pub fn strip_success_exit_line(output: &str) -> String {
    // `\n?\[Command succeeded with exit code 0\]\s*$`
    let trimmed = output.trim_end();
    match trimmed.strip_suffix("[Command succeeded with exit code 0]") {
        Some(rest) => rest.strip_suffix('\n').unwrap_or(rest).to_owned(),
        None => output.to_owned(),
    }
}

/// The display of a tool header for tests and views.
pub fn tool_header(row: &ToolRow, cwd: &std::path::Path, glyphs: &TuiGlyphs) -> String {
    tool_display::format_tool_display(&row.name, &row.args, cwd, glyphs)
}

//! Running the app: the agent stream, `!` commands, the thread database,
//! the clipboard and the terminal. Python's Textual workers of `app.py`.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use futures::StreamExt;
use futures::stream::BoxStream;
use langchain::Message;
use langchain::agents::{Agent, AgentState};
use langgraph::{Answers, EventKind, Input, RunConfig, StreamItem, StreamMessage, StreamMode};
use ratatui::Terminal;
use ratatui::backend::Backend;
use serde_json::Value;
use tokio::sync::mpsc;

use crate::threads::ThreadFilter;
use crate::tui::app::{App, Background, CodexEvent, Effect, TurnInput};
use crate::tui::view;

/// The agent after `/model`.
pub struct SwitchedModel {
    /// The new agent.
    pub agent: Agent,
    /// Provider.
    pub provider: String,
    /// Model name.
    pub model: String,
    /// Context window.
    pub context_limit: Option<u64>,
    /// The `/goal` criteria agents of the model.
    pub goal_agents: Option<GoalAgents>,
}

/// The `/goal` criteria agent and its goal-only fallback, Python's
/// `GoalCriteriaMiddleware` agents.
#[derive(Clone)]
pub struct GoalAgents {
    /// Drafts with repository context.
    pub criteria: Agent,
    /// Drafts from the goal alone.
    pub fallback: Option<Agent>,
}

/// Builds the agent of a `provider:model` spec.
pub type ModelSwitcher<'a> = &'a (dyn Fn(&str) -> Result<SwitchedModel, String> + Send + Sync);

/// Python's `_managed_verdict` of an option after a user write.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ManagedVerdict {
    /// Managed policy supplies the effective value.
    pub decided: bool,
    /// The managed entry was rejected as malformed.
    pub rejected: bool,
    /// The managed file is unreadable.
    pub note: Option<String>,
}

/// Probes [`ManagedVerdict`] for an option key.
pub type VerdictProbe<'a> =
    &'a (dyn Fn(&'static str) -> futures::future::BoxFuture<'a, ManagedVerdict> + Send + Sync);

/// Builds a side model (thread naming, `/btw`): the spec, or the
/// conversation model with its session params when `None`.
pub type SideModel<'a> = &'a (
        dyn Fn(Option<&str>) -> Result<std::sync::Arc<dyn langchain::ChatModel>, String>
            + Send
            + Sync
    );

/// The `/effort` context of the active model.
#[derive(Debug, Clone)]
pub struct EffortContext {
    /// `provider:model`.
    pub spec: String,
    /// The model profile, with the profile overrides.
    pub profile: Option<langchain::language_models::ModelProfile>,
    /// Python's `_model_params_override`.
    pub session: crate::reasoning_effort::Params,
    /// The configured params with the session params layered on.
    pub effective: crate::reasoning_effort::Params,
}

/// Resolves the [`EffortContext`].
pub type EffortProbe<'a> = &'a (dyn Fn() -> Result<EffortContext, String> + Send + Sync);

/// The live settings of the prompt-cache warnings.
pub type CacheSettingsProbe<'a> = &'a (dyn Fn() -> crate::tui::app::CacheSettings + Send + Sync);

/// Replaces the session params and rebuilds the agent with them.
pub type ParamsSwitcher<'a> =
    &'a (dyn Fn(crate::reasoning_effort::Params) -> Result<SwitchedModel, String> + Send + Sync);

/// `/tools`: Python's `collect_built_in_tools` for the session.
pub type ToolLister<'a> = &'a (
        dyn Fn() -> futures::future::BoxFuture<'a, Result<Vec<crate::tools_cmd::ToolEntry>, String>>
            + Send
            + Sync
    );

/// Rebuilds the agent with a grader model (`None`: the main model) and
/// iterations; returns the agent and the grader's `provider:model`.
pub type GraderSwitcher<'a> = &'a (
        dyn Fn(Option<&str>, Option<u32>) -> Result<(SwitchedModel, Option<String>), String>
            + Send
            + Sync
    );

/// What `/reload` or `/restart` produced: the report and the rebuilt agent.
#[derive(Default)]
pub struct ReloadOutcome {
    /// The report the app mounts.
    pub report: crate::tui::app::ReloadReport,
    /// The rebuilt agent.
    pub switched: Option<SwitchedModel>,
}

/// Runs `/reload` (`false`) or `/restart` (`true`): re-reads the
/// environment, then rebuilds the agent with fresh MCP tools.
pub type Reloader<'a> =
    &'a (dyn Fn(bool) -> futures::future::BoxFuture<'a, ReloadOutcome> + Send + Sync);

/// `/agents`: the agent names with the saved default, and the swap.
#[derive(Clone, Copy)]
pub struct AgentOps<'a> {
    /// Python's `get_available_agent_names` and `load_default_agent`.
    pub list: &'a (dyn Fn() -> (Vec<String>, Option<String>) + Send + Sync),
    /// Rebuilds the agent as the named one (Python's server restart with a
    /// new `assistant_id`).
    pub switch: ModelSwitcher<'a>,
    /// Python's `_thread_resume_block`.
    pub resume_block:
        &'a (dyn Fn(&str) -> futures::future::BoxFuture<'a, Option<String>> + Send + Sync),
    /// Python's `_preview_project_settings_change`.
    pub preview_cwd: &'a (dyn Fn(&std::path::Path) -> bool + Send + Sync),
    /// Python's `_switch_process_cwd` (with the hooks retargeted).
    pub set_cwd: &'a (dyn Fn(&std::path::Path) -> Result<(), String> + Send + Sync),
}

/// What `/context-doctor` audits for a fresh session of the active agent.
#[derive(Debug, Clone, Default)]
pub struct DoctorParts {
    /// The base system prompt.
    pub system_prompt: Option<String>,
    /// Memory files read: `(path, text)`.
    pub memory: Vec<(String, String)>,
    /// `memory.auto_save` is off: the read-only memory template.
    pub memory_read_only: bool,
    /// Skill sources: `(path, label)`.
    pub skill_sources: Vec<(String, String)>,
    /// The discovered skills.
    pub skills: Vec<crate::skills::load::ExtendedSkill>,
    /// Built-in tool schemas.
    pub built_in: Option<Vec<Value>>,
}

/// Collects the [`DoctorParts`].
pub type DoctorProbe<'a> =
    &'a (dyn Fn() -> futures::future::BoxFuture<'a, DoctorParts> + Send + Sync);

/// Python's `suppressed` preload: the `WARNING_TOGGLES` keys
/// `is_warning_suppressed` reports (managed over `config.toml`).
async fn suppressed_warnings(
    path: &std::path::Path,
) -> Result<std::collections::BTreeSet<String>, String> {
    let managed = crate::configuration::load_managed_snapshot().await;
    let user = crate::configuration::load_config_table(path);
    Ok(crate::notifications::WARNING_TOGGLES
        .iter()
        .filter(|(key, _)| crate::optional_tools::is_warning_suppressed(key, &user, &managed.data))
        .map(|(key, _)| (*key).to_owned())
        .collect())
}

/// The live profile, configuration and environment `/auth` works on.
pub type AuthContext = (crate::paths::Paths, crate::config::Config, crate::env::Env);

/// `/auth`'s access to the live session.
pub struct AuthHost<'a> {
    /// The live paths, configuration and environment.
    pub context: &'a (dyn Fn() -> AuthContext + Send + Sync),
    /// Replaces the live environment (a stored key applied or removed).
    pub set_env: &'a (dyn Fn(crate::env::Env) + Send + Sync),
    /// Python's `_reload_settings_from_environment_serialized`: `Err(Some)`
    /// is the managed block, `Err(None)` a failure.
    pub reload_env:
        &'a (dyn Fn() -> futures::future::BoxFuture<'a, Result<(), Option<String>>> + Send + Sync),
}

/// What `/mcp login` resolves the server with (Python's
/// `_mcp_preload_kwargs`).
#[derive(Debug, Clone, Default)]
pub struct McpHost {
    /// `--mcp-config`.
    pub config_path: Option<String>,
    /// `--trust-project-mcp` or the trust decision.
    pub trust_project_mcp: Option<bool>,
    /// The working directory.
    pub cwd: PathBuf,
}

/// The ChatGPT sign-in screen as the sign-in's interaction.
struct TuiCodex(mpsc::UnboundedSender<Background>);

#[async_trait::async_trait]
impl crate::openai_codex::CodexLoginInteraction for TuiCodex {
    async fn show_authorize_url(&mut self, url: &str, opened_in_browser: bool) {
        let event = CodexEvent::Url { url: url.to_owned(), opened: opened_in_browser };
        let _ = self.0.send(Background::Codex(event));
    }
}

/// The `/mcp` login screen as the OAuth flow's interaction.
struct TuiOAuth {
    server: String,
    tx: mpsc::UnboundedSender<Background>,
    input: mpsc::UnboundedReceiver<String>,
}

impl TuiOAuth {
    fn send(&self, event: crate::tui::app::McpLoginEvent) {
        let _ = self.tx.send(Background::McpLogin { server: self.server.clone(), event });
    }
}

#[async_trait::async_trait]
impl crate::mcp::auth::OAuthInteraction for TuiOAuth {
    async fn show_authorize_url(&mut self, url: &str, opened_in_browser: bool) {
        self.send(crate::tui::app::McpLoginEvent::AuthorizeUrl {
            url: url.to_owned(),
            opened_in_browser,
        });
    }

    async fn request_callback_url(&mut self) -> Result<String, crate::mcp::auth::LoginFailure> {
        self.send(crate::tui::app::McpLoginEvent::Prompt(
            "Paste the full callback URL after approving in the browser:".into(),
        ));
        self.input
            .recv()
            .await
            .ok_or_else(|| crate::mcp::auth::LoginFailure::runtime("MCP login cancelled"))
    }

    async fn show_device_code(&mut self, verification_uri: &str, user_code: &str, expires_in: i64) {
        self.send(crate::tui::app::McpLoginEvent::DeviceCode {
            verification_uri: verification_uri.to_owned(),
            user_code: user_code.to_owned(),
            expires_in,
        });
    }

    async fn show_success(&mut self, message: &str) {
        self.send(crate::tui::app::McpLoginEvent::Success(message.to_owned()));
    }

    async fn show_notice(&mut self, message: &str) {
        self.send(crate::tui::app::McpLoginEvent::Notice(message.to_owned()));
    }
}

/// The profile, environment, working directory and configuration
/// `/plugins` works on.
pub type PluginContextParts =
    (crate::paths::Paths, crate::env::Env, PathBuf, crate::config::Config);

/// `/plugins`' access to the live session.
pub struct PluginHost<'a> {
    /// The live paths, environment, working directory and configuration.
    pub context: &'a (dyn Fn() -> PluginContextParts + Send + Sync),
    /// Python's `_session_plugin_ids`.
    pub session_plugin_ids: &'a (dyn Fn() -> std::collections::BTreeSet<String> + Send + Sync),
    /// Seeds Python's `_plugin_fingerprints` when it is still unset.
    pub seed_fingerprints: &'a (dyn Fn(crate::reload::PluginFingerprints) + Send + Sync),
}

/// Python's `_snapshot_plugin_state`: enabled ids and fingerprints.
type PluginBaseline = (std::collections::BTreeSet<String>, crate::reload::PluginFingerprints);

fn snapshot_plugin_state(parts: &PluginContextParts) -> PluginBaseline {
    let (paths, env, cwd, _) = parts;
    let ctx = crate::skills::plugins::PluginContext { paths, env, cwd };
    let enabled =
        crate::skills::plugins::store::load_enabled_plugin_ids(&ctx, false).unwrap_or_default();
    let result = crate::skills::plugins::discovery::discover_plugins(&ctx);
    (enabled, crate::reload::fingerprint_plugins(&result.plugins))
}

/// Python's `_plugin_fingerprints_changed`.
fn plugin_fingerprints_changed(
    before: &crate::reload::PluginFingerprints,
    after: &crate::reload::PluginFingerprints,
) -> bool {
    before.keys().ne(after.keys())
        || before.iter().any(|(id, old)| {
            after.get(id).is_some_and(|new| crate::reload::plugin_fingerprint_changed(old, new))
        })
}

/// Python's `plugin_auto_update_setting`: the value and its ranked source.
async fn plugin_auto_update_setting(parts: &PluginContextParts) -> (bool, String) {
    use crate::configuration::{
        ConfigSources, TomlSnapshot, load_config_table, resolve_option_value,
    };
    let (paths, env, cwd, _) = parts;
    let sources = ConfigSources {
        managed: crate::configuration::load_managed_snapshot().await,
        user: TomlSnapshot::from_table("config.toml", load_config_table(&paths.config_file())),
        env,
        cli: None,
        cwd: cwd.clone(),
        state_dir: Some(paths.state_dir()),
    };
    resolve_option_value(&sources, "plugins.auto_update")
        .map_or((true, "default".to_owned()), |(value, source)| (value.truthy(), source))
}

/// Runs one `/plugins` operation off the UI thread.
#[allow(clippy::too_many_lines)]
fn run_plugin_op(
    op: crate::tui::app::PluginOp,
    parts: &PluginContextParts,
    session: (&[crate::mcp::McpServerInfo], &std::collections::BTreeSet<String>),
    arrow_right: &str,
) -> crate::tui::app::PluginEvent {
    use crate::skills::plugins::discovery as d;
    use crate::skills::plugins::url::redact_urls_in_text;
    use crate::tui::app::{PluginEvent, PluginOp};
    let (paths, env, cwd, config) = parts;
    let ctx = crate::skills::plugins::PluginContext { paths, env, cwd };
    let done = |op: PluginOp, result: Result<String, String>| PluginEvent::Done {
        op: Box::new(op),
        result,
    };
    match op {
        PluginOp::Inspect(row) => PluginEvent::Inspected {
            plugin_id: row.plugin_id.clone(),
            result: crate::plugin_manager::inspect_plugin_row(&ctx, &row).map(Box::new),
        },
        PluginOp::Install(row) => {
            let result = d::install_plugin(&ctx, &row.plugin_id)
                .map(|instance| {
                    let login =
                        crate::skills::plugins::adapters::plugin_mcp_server_entries(&instance)
                            .iter()
                            .any(|(_, _, login)| *login);
                    login.to_string()
                })
                .map_err(|e| e.message().to_owned());
            done(PluginOp::Install(row), result)
        }
        PluginOp::Reinstall(row) => {
            let result = d::reinstall_plugin(&ctx, &row.plugin_id)
                .map(|_| String::new())
                .map_err(|e| redact_urls_in_text(e.message()));
            done(PluginOp::Reinstall(row), result)
        }
        PluginOp::ToggleEnabled(row) => {
            let result = d::set_installed_plugin_enabled(&ctx, &row.plugin_id, !row.enabled)
                .map(|()| String::new())
                .map_err(|e| e.message().to_owned());
            done(PluginOp::ToggleEnabled(row), result)
        }
        PluginOp::Update(row) => {
            let result = match d::update_plugins(&ctx, std::slice::from_ref(&row.plugin_id), false)
            {
                Err(e) => {
                    Err(format!("Could not update plugin: {}", redact_urls_in_text(e.message())))
                }
                Ok(result) if !result.errors.is_empty() => Err(result.errors[0].clone()),
                Ok(result) => Ok(if let Some(update) = result.updated.first() {
                    format!(
                        "Updated {} to {}. Run /reload to apply.",
                        row.label(),
                        update.available_version
                    )
                } else if !result.unversioned.is_empty() {
                    d::unversioned_plugin_message(&row.plugin_id)
                } else {
                    format!("{} is already up to date.", row.label())
                }),
            };
            done(PluginOp::Update(row), result)
        }
        PluginOp::Uninstall(row) => {
            let result = d::uninstall_plugin(&ctx, &row.plugin_id)
                .map(|()| String::new())
                .map_err(|e| e.message().to_owned());
            done(PluginOp::Uninstall(row), result)
        }
        PluginOp::RemoveMarketplace(row) => {
            let result = d::remove_marketplace(&ctx, &row.name)
                .map(|removed| removed.to_string())
                .map_err(|e| e.message().to_owned());
            done(PluginOp::RemoveMarketplace(row), result)
        }
        PluginOp::AddMarketplace(source) => {
            let result = d::add_marketplace_source(&ctx, &source)
                .map(|m| format!("{} ({} plugin(s))", m.name, m.plugins.len()))
                .map_err(|e| e.message().to_owned());
            done(PluginOp::AddMarketplace(source), result)
        }
        PluginOp::SaveAutoUpdate(enabled) => {
            let result = crate::config::save_bool_field(
                &paths.config_file(),
                "plugins",
                "auto_update",
                enabled,
            )
            .map(|()| String::new());
            done(PluginOp::SaveAutoUpdate(enabled), result)
        }
        PluginOp::AutoUpdate => {
            let result = d::check_plugin_updates(&ctx, config);
            PluginEvent::AutoUpdated(crate::tui::app::auto_update_messages(&result, arrow_right))
        }
        PluginOp::Open | PluginOp::Refresh { .. } | PluginOp::CloseCheck => {
            let (servers, loaded) = session;
            let view = crate::plugin_manager::SessionView {
                mcp_server_info: servers,
                mcp_connecting: false,
                loaded_plugin_ids: loaded,
            };
            let clear_search = !matches!(op, PluginOp::Refresh { clear_search: false });
            PluginEvent::Loaded {
                state: Box::new(crate::plugin_manager::load_manager_state(&ctx, view)),
                auto_update: (true, "default".into()),
                clear_search,
            }
        }
    }
}

/// What the app runs against.
pub struct Host<'a> {
    /// The agent.
    pub agent: Agent,
    /// Run settings of a thread.
    pub config_for: &'a (dyn Fn(&str) -> Result<RunConfig, String> + Send + Sync),
    /// `/model`; `None` disables switching.
    pub switch_model: Option<ModelSwitcher<'a>>,
    /// `sessions.db` for `/threads`.
    pub sessions_db: Option<PathBuf>,
    /// `config.toml` for `/model --default`.
    pub config_file: Option<PathBuf>,
    /// The profile directory, for messages.
    pub profile_display: String,
    /// The agent, to filter threads.
    pub assistant_id: String,
    /// `/goal`; `None` answers that goals need a model.
    pub goal_agents: Option<GoalAgents>,
    /// The approval mode the agent reads at run time; `None` stages modes
    /// in the app only (no Auto).
    pub approval: Option<&'a (dyn ApprovalControl + Send + Sync)>,
    /// The session's hooks.
    pub hooks: Option<crate::hooks::session::HooksManager>,
    /// `/rubric model` and `/rubric max-iterations`; `None` cannot change
    /// the grader.
    pub set_grader: Option<GraderSwitcher<'a>>,
    /// `/tools`; `None` cannot enumerate the built-in tools.
    pub list_tools: Option<ToolLister<'a>>,
    /// The managed verdict after a preference write; `None` assumes no
    /// managed policy.
    pub managed_verdict: Option<VerdictProbe<'a>>,
    /// `/update` and `/auto-update`; `None` cannot reach the release source.
    pub updater: Option<crate::update::Updater>,
    /// Side models for thread naming and `/btw`; `None` disables them.
    pub side_model: Option<SideModel<'a>>,
    /// Python's `BtwOperation` of the agent; `None` answers without a
    /// captured snapshot.
    pub btw: Option<crate::btw::BtwOperation>,
    /// The agent's `/offload` operation; `None`: offload is unsupported
    /// (Python's local agents).
    pub offload: Option<crate::offload_operation::OffloadSlot>,
    /// `/offload model`: resolves a spec (`None`: the main model) for the
    /// session's summaries; `Ok` is its `provider:model`.
    pub set_summary_model: Option<SummarySetter<'a>>,
    /// `/effort`: the active model's context; `None`: no model.
    pub effort_context: Option<EffortProbe<'a>>,
    /// `/effort`: applies session params.
    pub set_session_params: Option<ParamsSwitcher<'a>>,
    /// The prompt-cache warning settings; `None` keeps the defaults.
    pub cold_cache_settings: Option<CacheSettingsProbe<'a>>,
    /// `/reload` and `/restart`.
    pub reload: Option<Reloader<'a>>,
    /// `/agents`; `None` lists no agents and cannot switch.
    pub agents: Option<AgentOps<'a>>,
    /// `/context-doctor`; `None` audits a custom or remote agent.
    pub context_doctor: Option<DoctorProbe<'a>>,
    /// `/auth`; `None` has no credential store.
    pub auth: Option<AuthHost<'a>>,
    /// `/mcp login`'s resolution inputs; `None` disables the login.
    pub mcp: Option<McpHost>,
    /// `/plugins`; `None` disables the manager.
    pub plugins: Option<PluginHost<'a>>,
    /// Python's `webbrowser.open`; `None` opens nothing.
    pub open_url: Option<&'a (dyn Fn(&str) -> bool + Send + Sync)>,
}

/// `/offload model`'s setter.
pub type SummarySetter<'a> =
    &'a (dyn Fn(Option<&str>) -> Result<Option<String>, String> + Send + Sync);

/// How the app changes the approval mode the agent reads at run time
/// (Python's live Store write of `approval_mode` and the per-run
/// `classifier_model` context).
pub trait ApprovalControl {
    /// Python's `_write_live_approval_mode` for a thread.
    ///
    /// # Errors
    ///
    /// When the mode could not be stored.
    fn set_mode(&self, thread_id: &str, mode: crate::tui::app::ApprovalMode) -> Result<(), String>;

    /// `/auto model`: resolves `spec` (`None` reviews with the main agent
    /// model) for the next runs.
    ///
    /// # Errors
    ///
    /// The message of Python's `_build_model_switch_error_body`.
    fn set_classifier(
        &self,
        spec: Option<&str>,
    ) -> Result<crate::tui::app::ClassifierChange, String>;
}

type TurnStream = BoxStream<'static, langchain_core::Result<StreamItem<AgentState>>>;

/// Drives an [`App`] with a [`Host`]; terminal-free so tests can step it.
pub struct Runtime<'a> {
    /// The app.
    pub app: App,
    /// The host.
    pub host: Host<'a>,
    turn: Option<TurnStream>,
    /// Threads this session reserved (Python's `_thread_leases`).
    leased: std::collections::BTreeSet<String>,
    shell: Option<tokio::task::JoinHandle<()>>,
    goal: Option<tokio::task::JoinHandle<()>>,
    /// The `/plugins` manager's open baseline (`None` inside: unknown).
    plugin_baseline: Option<Option<PluginBaseline>>,
    /// The running `/offload` (Python's `_offload_worker`).
    offload_task: Option<tokio::task::JoinHandle<()>>,
    /// Python's cache handoff worker, and the child thread it seeds.
    handoff_task: Option<(tokio::task::JoinHandle<()>, String)>,
    /// The running `/mcp login` and its prompt input.
    mcp_login: Option<(tokio::task::JoinHandle<()>, mpsc::UnboundedSender<String>)>,
    /// The running ChatGPT sign-in and its cancel flag.
    codex_login: Option<(tokio::task::JoinHandle<()>, langchain_openai::chatgpt_oauth::CancelFlag)>,
    /// The `/reload` or `/restart` running off the event loop (Python's
    /// detached reload task), with whether it is a restart.
    reload: Option<(bool, futures::future::BoxFuture<'a, ReloadOutcome>)>,
    /// Detached side tasks (thread naming, `/btw`) still running.
    side_tasks: usize,
    /// Python's `TerminalTitle`; `None` leaves the tab title alone.
    pub title: Option<crate::tui::terminal_title::TerminalTitle>,
    shell_tx: mpsc::UnboundedSender<Background>,
    shell_rx: mpsc::UnboundedReceiver<Background>,
    /// Text written to the clipboard, newest last.
    pub clipboard: Vec<String>,
    /// Set when the app asked for `$EDITOR`.
    pub editor_request: Option<String>,
    /// The bell rang.
    pub bells: usize,
    /// The screen size at the last draw, for clicks.
    pub area: ratatui::layout::Rect,
    /// Hook notices from the presenter sinks, shown at the next tick.
    hook_notices:
        std::sync::Arc<std::sync::Mutex<Vec<(String, crate::hooks::engine::NoticeSeverity)>>>,
    /// Hook status texts from the presenter's status sink, oldest first.
    hook_statuses: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
}

/// Results of detached side tasks.
fn is_side_result(result: &Background) -> bool {
    matches!(
        result,
        Background::ThreadNameGenerated { .. }
            | Background::BtwAnswered { .. }
            | Background::Plugins(_)
            | Background::Offloaded { .. }
            | Background::CacheHandoff { .. }
    )
}

/// Releases this process's reservation of `thread_id`, if it holds one.
fn release_lease(sessions_db: Option<&std::path::Path>, thread_id: &str) {
    if let Some(db) = sessions_db
        && let Some(lease) = crate::thread_ownership::held_lease(thread_id, db)
    {
        lease.release();
    }
}

fn human_with_source(text: String) -> Message {
    let mut message = Message::human(text);
    if let Message::Human { additional_kwargs, .. } = &mut message {
        additional_kwargs.insert("lc_source".into(), Value::from("user_shell_command"));
    }
    message
}

impl<'a> Runtime<'a> {
    /// A runtime for the app.
    pub fn new(app: App, host: Host<'a>) -> Self {
        let (shell_tx, shell_rx) = mpsc::unbounded_channel();
        let hook_notices: std::sync::Arc<
            std::sync::Mutex<Vec<(String, crate::hooks::engine::NoticeSeverity)>>,
        > = std::sync::Arc::default();
        let hook_statuses: std::sync::Arc<std::sync::Mutex<Vec<String>>> =
            std::sync::Arc::default();
        if let Some(hooks) = &host.hooks {
            let statuses = std::sync::Arc::clone(&hook_statuses);
            let status: crate::hooks::engine::StatusSink = std::sync::Arc::new(move |text| {
                if let Ok(mut list) = statuses.lock() {
                    list.push(text.to_owned());
                }
            });
            let notices = std::sync::Arc::clone(&hook_notices);
            let notice: crate::hooks::engine::NoticeSink =
                std::sync::Arc::new(move |text, severity| {
                    if let Ok(mut list) = notices.lock() {
                        list.push((text.to_owned(), severity));
                    }
                });
            hooks.presenter().attach(Some(notice), Some(status));
        }
        let mut runtime = Self {
            app,
            host,
            turn: None,
            leased: std::collections::BTreeSet::new(),
            shell: None,
            goal: None,
            mcp_login: None,
            codex_login: None,
            plugin_baseline: None,
            reload: None,
            offload_task: None,
            handoff_task: None,
            side_tasks: 0,
            title: None,
            shell_tx,
            shell_rx,
            clipboard: Vec::new(),
            editor_request: None,
            bells: 0,
            area: ratatui::layout::Rect::default(),
            hook_notices,
            hook_statuses,
        };
        runtime.refresh_cache_context();
        runtime
    }

    /// Gives the app the main model's effective settings and the live
    /// prompt-cache settings.
    fn refresh_cache_context(&mut self) {
        let model = self.effort_context().ok().map(|ctx| crate::cold_cache::EffectiveModel {
            spec: ctx.spec,
            effective: ctx.effective,
            overrides: ctx.session,
        });
        let settings = match self.host.cold_cache_settings {
            Some(probe) => probe(),
            None => self.app.cold.settings.clone(),
        };
        self.app.set_cache_context(model, settings);
    }

    /// Reads the live prompt-cache settings again, as Python does in each
    /// check and on each send.
    fn refresh_cache_settings(&mut self) {
        if let Some(probe) = self.host.cold_cache_settings {
            self.app.set_cache_settings(probe());
        }
    }

    /// The app's due work: the 1-second cache checks read the live settings
    /// first.
    pub fn due_effects(&mut self) -> Vec<Effect> {
        if self.app.cache_checks_due() {
            self.refresh_cache_settings();
        }
        self.app.due_effects()
    }

    /// Python's `_handoff_expired_cache` worker: the handoff summary, then
    /// the seeded child thread.
    fn start_cache_handoff(
        &mut self,
        thread_id: String,
        model_spec: String,
        model_params: serde_json::Map<String, Value>,
        shell_messages: Vec<String>,
    ) -> Vec<Effect> {
        let fail = |runtime: &mut Self, thread_id: String, error: String| {
            runtime.app.on_background(Background::CacheHandoff { thread_id, result: Err(error) })
        };
        let operation =
            self.host.offload.as_ref().and_then(crate::offload_operation::slot_operation);
        let Some(operation) = operation else {
            return fail(self, thread_id, "No dcode server is connected".into());
        };
        let child_id = crate::cli::generate_thread_id();
        let configs = (self.host.config_for)(&thread_id)
            .and_then(|parent| (self.host.config_for)(&child_id).map(|child| (parent, child)));
        let (config, child_config) = match configs {
            Ok(configs) => configs,
            Err(error) => return fail(self, thread_id, error),
        };
        let agent = self.host.agent.clone();
        let tx = self.shell_tx.clone();
        let sessions_db = self.host.sessions_db.clone();
        let child = child_id.clone();
        self.side_tasks += 1;
        let task = tokio::spawn(async move {
            let result = async {
                let graph = agent.graph();
                // Python's `_persist_shell_for_handoff`: the buffered `!`
                // context is saved to the expired thread before it is
                // summarized, with stable ids, the node inferred.
                if !shell_messages.is_empty() {
                    let messages: Vec<Message> = shell_messages
                        .iter()
                        .map(|text| {
                            let mut message = human_with_source(text.clone());
                            message.set_id(Some(langchain_core::utils::uuid4()));
                            message
                        })
                        .collect();
                    let write = langchain::agents::AgentUpdate { messages, ..Default::default() };
                    graph.update_state(&config, write, None).await.map_err(|e| e.to_string())?;
                    let _ = tx.send(Background::HandoffShellSaved {
                        thread_id: thread_id.clone(),
                        count: shell_messages.len(),
                    });
                }
                let result = operation.run(&agent, &config, &thread_id, true).await?;
                let summary = result.summary.clone().unwrap_or_default();
                let archive = result.archive_path.clone().unwrap_or_default();
                if result.status != crate::offload_operation::OffloadStatus::Summarized
                    || summary.trim().is_empty()
                    || archive.is_empty()
                {
                    return Err(result
                        .error
                        .clone()
                        .filter(|e| !e.is_empty())
                        .unwrap_or_else(|| "The conversation could not be summarized".to_owned()));
                }
                let text = crate::tui::app::handoff_seed_text(&summary, &thread_id, &archive);
                let mut write = langchain::agents::AgentUpdate {
                    messages: vec![Message::human(text)],
                    ..Default::default()
                };
                let spec =
                    if model_spec.is_empty() { Value::Null } else { Value::String(model_spec) };
                write.replace_data.insert("_model_spec".into(), spec);
                write.replace_data.insert("_model_params".into(), Value::Object(model_params));
                // Python's `_seed_handoff_thread`: the child is owned while
                // it is seeded, and released if seeding fails.
                if let Some(db) = &sessions_db {
                    crate::thread_ownership::ensure_owned(&child_id, db)?;
                }
                let seeded = async {
                    graph
                        .update_state(&child_config, write, Some("model"))
                        .await
                        .map_err(|e| e.to_string())?;
                    graph
                        .bulk_update_state(
                            &child_config,
                            vec![vec![langgraph::StateUpdate::clear()]],
                        )
                        .await
                        .map_err(|e| e.to_string())
                }
                .await;
                if let Err(error) = seeded {
                    release_lease(sessions_db.as_deref(), &child_id);
                    return Err(error);
                }
                Ok(crate::tui::app::CacheHandoffOutcome {
                    child_id,
                    archive_ephemeral: result.archive_ephemeral,
                })
            }
            .await;
            let _ = tx.send(Background::CacheHandoff { thread_id, result });
        });
        self.handoff_task = Some((task, child));
        Vec::new()
    }

    /// Shows hook notices collected since the last call (Python's
    /// presenter `notify`).
    pub fn drain_hook_notices(&mut self) {
        use crate::hooks::engine::NoticeSeverity;
        let notices =
            self.hook_notices.lock().map(|mut l| std::mem::take(&mut *l)).unwrap_or_default();
        for (text, severity) in notices {
            let severity = match severity {
                NoticeSeverity::Information => crate::tui::app::Severity::Information,
                NoticeSeverity::Warning => crate::tui::app::Severity::Warning,
                NoticeSeverity::Error => crate::tui::app::Severity::Error,
            };
            self.app.notify(text, severity, 5);
        }
        let statuses =
            self.hook_statuses.lock().map(|mut l| std::mem::take(&mut *l)).unwrap_or_default();
        for status in statuses {
            self.app.update_hook_status(status);
        }
    }

    /// Points the hooks at the current thread and approval mode.
    fn sync_hook_identity(&self) {
        if let Some(hooks) = &self.host.hooks
            && let Ok(mut identity) = hooks.identity().lock()
        {
            identity.thread_id.clone_from(&self.app.thread_id);
            identity.approval_mode = self.app.approval_mode;
        }
    }

    /// Python's `on_session_end(PromptInputExit)` when the app quits.
    pub async fn end_session(&mut self) {
        self.sync_hook_identity();
        if let Some(hooks) = &self.host.hooks {
            hooks
                .on_session_end(crate::hooks::models::SessionEndCause::PromptInputExit, None)
                .await;
        }
    }

    /// Something runs in the background.
    pub fn busy(&self) -> bool {
        self.turn.is_some() || self.shell.is_some() || self.goal.is_some() || self.reload.is_some()
    }

    /// Detached side tasks (thread naming, `/btw`) still running.
    pub fn side_tasks(&self) -> usize {
        self.side_tasks
    }

    /// Runs the effects of the app, and those they cause.
    pub async fn apply(&mut self, effects: Vec<Effect>) {
        let mut queue: std::collections::VecDeque<Effect> = effects.into();
        while let Some(effect) = queue.pop_front() {
            // Boxed: the effect future is large in debug builds and would
            // otherwise sit on the caller's stack.
            let more = Box::pin(self.run_effect(effect)).await;
            queue.extend(more);
        }
        self.sync_thread_leases();
    }

    /// Python's `_get_context_usage_counts`: the provider-reported context
    /// and the conversation estimate.
    async fn context_usage_counts(host: &Host<'a>, thread_id: &str) -> (Option<u64>, Option<u64>) {
        match thread_state(host, thread_id).await {
            Ok(state) => {
                let reported =
                    state.data.get("_context_tokens").and_then(Value::as_u64).filter(|t| *t > 0);
                if state.messages.is_empty() {
                    (reported, None)
                } else {
                    let effective = crate::btw::conversation(
                        &state.messages,
                        state.data.get("_summarization_event"),
                    );
                    let count = langchain_core::messages::count_tokens_approximately(&effective);
                    (reported, u64::try_from(count).ok())
                }
            }
            Err(error) => {
                tracing::debug!("Failed to retrieve context usage: {error}");
                (None, None)
            }
        }
    }

    /// Python's `_reserve_thread` / `_release_thread`: the threads the app
    /// is on are reserved, abandoned ones released.
    pub fn sync_thread_leases(&mut self) {
        let Some(db) = self.host.sessions_db.clone() else { return };
        let wanted = self.app.reserved_threads();
        for thread in &wanted {
            if !self.leased.contains(thread)
                && crate::thread_ownership::ensure_owned(thread, &db).is_ok()
            {
                self.leased.insert(thread.clone());
            }
        }
        let stale: Vec<String> =
            self.leased.iter().filter(|t| !wanted.contains(t)).cloned().collect();
        for thread in stale {
            if let Some(lease) = crate::thread_ownership::held_lease(&thread, &db) {
                lease.release();
            }
            self.leased.remove(&thread);
        }
    }

    /// Runs a `/plugins` operation: the open's baseline and the close check
    /// here, the rest in a blocking task that reports back.
    async fn run_plugin_effect(&mut self, op: crate::tui::app::PluginOp) -> Vec<Effect> {
        use crate::tui::app::{PluginEvent, PluginOp};
        let Some(host) = &self.host.plugins else {
            if op == PluginOp::CloseCheck {
                return self
                    .app
                    .on_background(Background::Plugins(PluginEvent::CloseChecked(None)));
            }
            return Vec::new();
        };
        let parts = (host.context)();
        if op == PluginOp::Open {
            let snapshot = parts.clone();
            let baseline =
                tokio::task::spawn_blocking(move || snapshot_plugin_state(&snapshot)).await.ok();
            if let Some((_, fingerprints)) = &baseline {
                (host.seed_fingerprints)(fingerprints.clone());
            }
            self.plugin_baseline = Some(baseline);
        }
        if op == PluginOp::CloseCheck {
            let baseline = self.plugin_baseline.take().flatten();
            let snapshot = parts.clone();
            let current =
                tokio::task::spawn_blocking(move || snapshot_plugin_state(&snapshot)).await.ok();
            let required = match (baseline, current) {
                (Some((enabled, fingerprints)), Some((now_enabled, now_fingerprints))) => Some(
                    enabled != now_enabled
                        || plugin_fingerprints_changed(&fingerprints, &now_fingerprints),
                ),
                _ => None,
            };
            return self
                .app
                .on_background(Background::Plugins(PluginEvent::CloseChecked(required)));
        }
        let loaded = (host.session_plugin_ids)();
        let servers = self.app.config.mcp_servers.clone();
        let arrow = self.app.glyphs.arrow_right;
        let tx = self.shell_tx.clone();
        let loads_state = matches!(op, PluginOp::Open | PluginOp::Refresh { .. });
        self.side_tasks += 1;
        tokio::spawn(async move {
            let auto_update =
                if loads_state { Some(plugin_auto_update_setting(&parts).await) } else { None };
            let event = tokio::task::spawn_blocking(move || {
                run_plugin_op(op, &parts, (&servers, &loaded), arrow)
            })
            .await;
            // A failed task still reports, so the side-task count settles.
            let mut event = event.unwrap_or(PluginEvent::AutoUpdated(Vec::new()));
            if let (PluginEvent::Loaded { auto_update: setting, .. }, Some(value)) =
                (&mut event, auto_update)
            {
                *setting = value;
            }
            let _ = tx.send(Background::Plugins(event));
        });
        Vec::new()
    }

    /// Python's `_run_offload_task`: the agent's offload operation on the
    /// thread, off the event loop.
    fn start_offload(
        &mut self,
        generation: u64,
        thread_id: String,
        automatic: bool,
    ) -> Vec<Effect> {
        let operation =
            self.host.offload.as_ref().and_then(crate::offload_operation::slot_operation);
        let Some(operation) = operation else {
            return self.app.on_background(Background::Offloaded {
                generation,
                automatic,
                result: Ok(None),
            });
        };
        let config = match (self.host.config_for)(&thread_id) {
            Ok(config) => config,
            Err(error) => {
                return self.app.on_background(Background::Offloaded {
                    generation,
                    automatic,
                    result: Err(error),
                });
            }
        };
        let agent = self.host.agent.clone();
        let tx = self.shell_tx.clone();
        self.side_tasks += 1;
        self.offload_task = Some(tokio::spawn(async move {
            let result = operation.run(&agent, &config, &thread_id, false).await.map(Some);
            let _ = tx.send(Background::Offloaded { generation, automatic, result });
        }));
        Vec::new()
    }

    /// Python's `_run_mcp_login_worker`: resolve, check the transport,
    /// then run the OAuth flow in the background.
    fn start_mcp_login(&mut self, server: String) -> Vec<Effect> {
        use crate::tui::app::McpLoginEvent;
        let (Some(mcp), Some(auth)) = (&self.host.mcp, &self.host.auth) else { return Vec::new() };
        let (paths, _, env) = (auth.context)();
        let resolution = match crate::mcp::resolve_mcp_config(
            &paths,
            &env,
            &mcp.cwd,
            mcp.config_path.as_deref(),
            mcp.trust_project_mcp,
        ) {
            Ok(resolution) => resolution,
            Err(error) => {
                let event = McpLoginEvent::Failed(error.message);
                return self.app.on_background(Background::McpLogin { server, event });
            }
        };
        let config = match crate::mcp::select_server(&resolution, &server) {
            Ok(config) => config,
            Err(error) => {
                let event = McpLoginEvent::Failed(error.message);
                return self.app.on_background(Background::McpLogin { server, event });
            }
        };
        let transport = crate::mcp::config::resolve_server_type(&config);
        if transport != "http" && transport != "sse" {
            let text = format!(
                "MCP server {} uses {} transport; OAuth login is only valid for http/sse.",
                crate::paths::py_repr(&server),
                crate::paths::py_repr(&transport)
            );
            let event = McpLoginEvent::Rejected(text);
            return self.app.on_background(Background::McpLogin { server, event });
        }
        let effects = self.app.on_background(Background::McpLogin {
            server: server.clone(),
            event: McpLoginEvent::Opened,
        });
        let tx = self.shell_tx.clone();
        let (input_tx, input) = mpsc::unbounded_channel();
        let task = tokio::spawn(async move {
            let mut ui = TuiOAuth { server: server.clone(), tx: tx.clone(), input };
            let result = crate::mcp::auth::login(&paths, &env, &server, &config, &mut ui)
                .await
                .map_err(|f| crate::mcp::auth::format_login_failure(&f, true));
            let event = McpLoginEvent::Finished(result);
            let _ = tx.send(Background::McpLogin { server, event });
        });
        if let Some((old, _)) = self.mcp_login.replace((task, input_tx)) {
            old.abort();
        }
        effects
    }

    async fn run_effect(&mut self, effect: Effect) -> Vec<Effect> {
        match effect {
            Effect::Turn { thread_id, input } => {
                // The thread's live mode follows the app's (the Store is
                // keyed by thread, the app's mode by session).
                if let Some(control) = self.host.approval
                    && let Err(error) = control.set_mode(&thread_id, self.app.approval_mode)
                {
                    tracing::warn!("could not record the approval mode: {error}");
                }
                let config = match (self.host.config_for)(&thread_id) {
                    Ok(config) => config,
                    Err(error) => return self.app.on_background(Background::TurnDone(Err(error))),
                };
                // Python's per-turn rubric: the accepted goal's criteria
                // unless the goal is paused or complete.
                let rubric = match &input {
                    TurnInput::Resume(_) => None,
                    _ => {
                        let turn = self.app.begin_goal_turn();
                        if let Some((update, notice)) = turn.write
                            && !persist_goal_state(&self.host, &thread_id, update, notice).await
                        {
                            // Python refuses the turn when the one-shot
                            // rubric could not be written.
                            self.app.error_message(
                                "Goal/rubric state could not be saved, so this message was not \
                                 sent. Retry after the thread state is available."
                                    .into(),
                            );
                            return self.app.on_background(Background::TurnDone(Ok(())));
                        }
                        turn.rubric
                    }
                };
                let with_rubric = |update: langchain::agents::AgentUpdate| match &rubric {
                    Some(rubric) => update.with_data("rubric", serde_json::json!(rubric)),
                    None => update,
                };
                let input = match input {
                    TurnInput::Prompt { text, shell_context, skill } => {
                        // Python's `execute_task_textual`: `UserPromptSubmit`
                        // may stop the turn, add context or drop the prompt;
                        // `SessionStart` context goes first.
                        self.sync_hook_identity();
                        let mut prefix: Vec<Message> = Vec::new();
                        let mut keep_prompt = true;
                        if let Some(hooks) = self.host.hooks.clone() {
                            let outcome = hooks.on_user_prompt(&text).await;
                            if !outcome.ok {
                                let reason = outcome.stop_reason.unwrap_or_else(|| {
                                    "User prompt submission stopped by hook".into()
                                });
                                self.app
                                    .hook_message(format!("Operation stopped by hook: {reason}"));
                                return self.app.on_background(Background::TurnDone(Ok(())));
                            }
                            let pending = hooks.take_pending_context(None);
                            if !pending.is_empty() {
                                prefix.push(Message::system(pending.join("\n\n")));
                            }
                            if !outcome.context.is_empty() {
                                prefix.push(Message::system(outcome.context.join("\n\n")));
                            }
                            keep_prompt = !outcome.suppress_original_prompt;
                        }
                        let mut messages: Vec<Message> =
                            shell_context.into_iter().map(human_with_source).collect();
                        let app = &self.app.config;
                        let mut pinned = None;
                        if keep_prompt {
                            let mut human =
                                Message::human(crate::tui::mentions::expand_file_mentions(
                                    &text,
                                    &app.cwd,
                                    app.home.as_deref(),
                                ));
                            if let Some((kwargs, name)) = skill
                                && let Message::Human { additional_kwargs, .. } = &mut human
                            {
                                additional_kwargs.extend(kwargs);
                                pinned = Some(name);
                            }
                            messages.push(human);
                        }
                        prefix.append(&mut messages);
                        let messages = prefix;
                        if let Some(name) = pinned {
                            // Python's `stream_input["pinned_skills"]`.
                            let update = with_rubric(Agent::new_run(messages).with_data(
                                deepagents::middleware::PINNED_SKILLS_KEY,
                                serde_json::json!([name]),
                            ));
                            // The hooks context carries the prompt id the
                            // `UserPromptSubmit` hook just set.
                            let config = (self.host.config_for)(&thread_id).unwrap_or(config);
                            self.turn = Some(self.host.agent.stream(
                                langgraph::Input::New(update),
                                &config,
                                &[StreamMode::Messages, StreamMode::Updates, StreamMode::Custom],
                            ));
                            return Vec::new();
                        }
                        Input::New(with_rubric(Agent::new_run(messages)))
                    }
                    TurnInput::Resume(answers) => Input::Resume(Answers::ById(answers)),
                    TurnInput::Goal(message) => {
                        Input::New(with_rubric(Agent::new_run(vec![*message])))
                    }
                };
                let config = (self.host.config_for)(&thread_id).unwrap_or(config);
                self.turn = Some(self.host.agent.stream(
                    input,
                    &config,
                    &[StreamMode::Messages, StreamMode::Updates, StreamMode::Custom],
                ));
                Vec::new()
            }
            Effect::CancelTurn => {
                self.turn = None;
                Vec::new()
            }
            Effect::DraftGoal(request) => {
                let Some(agents) = self.host.goal_agents.clone() else {
                    let error = "Could not generate acceptance criteria for this goal. Run `/goal` again to retry.";
                    return self.app.on_background(Background::GoalDrafted(Err(error.to_owned())));
                };
                let messages =
                    thread_messages(&self.host, &self.app.thread_id).await.unwrap_or_default();
                let tx = self.shell_tx.clone();
                self.goal = Some(tokio::spawn(async move {
                    let result = crate::rubric::goal::draft_goal_criteria(
                        &agents.criteria,
                        agents.fallback.as_ref(),
                        &request,
                        &messages,
                    )
                    .await
                    .map_err(|e| crate::rubric::goal::goal_criteria_error_text(&e));
                    let _ = tx.send(Background::GoalDrafted(result));
                }));
                Vec::new()
            }
            Effect::ApplyApprovalMode { mode, approve } => {
                let result = match self.host.approval {
                    Some(control) => control.set_mode(&self.app.thread_id, mode),
                    None => Ok(()),
                };
                let ok = result.is_ok();
                let effects = self.app.approval_mode_applied(mode, approve, result);
                // Python's `_persist_startup_approval_mode`: Manual and Auto
                // become the next bare launch's mode; YOLO never.
                if ok
                    && mode != crate::tui::app::ApprovalMode::Yolo
                    && let Some(path) = &self.host.config_file
                    && crate::config::save_field(path, "startup", "recent", mode.value()).is_err()
                {
                    let display = &self.host.profile_display;
                    self.app.notify(
                        format!(
                            "Approval mode changed for this session, but the startup preference could not be saved. Check permissions for {display}."
                        ),
                        crate::tui::app::Severity::Warning,
                        5,
                    );
                }
                effects
            }
            Effect::SetClassifier(spec) => {
                let result = match self.host.approval {
                    Some(control) => control.set_classifier(spec.as_deref()),
                    None => Err("Auto is unavailable in this session.".to_owned()),
                };
                self.app.classifier_set(result);
                Vec::new()
            }
            Effect::HookSessionStart(cause) => {
                self.sync_hook_identity();
                if let Some(hooks) = self.host.hooks.clone() {
                    let model = self.app.model.clone();
                    let outcome = hooks.on_session_start(cause, Some(&model)).await;
                    if !outcome.ok {
                        self.app.hook_message(
                            outcome
                                .stop_reason
                                .unwrap_or_else(|| "Session start was stopped by a hook.".into()),
                        );
                    }
                }
                Vec::new()
            }
            Effect::HookSessionEnd(cause, thread) => {
                if let Some(hooks) = self.host.hooks.clone() {
                    hooks.on_session_end(cause, Some(&thread)).await;
                }
                Vec::new()
            }
            Effect::CancelGoal => {
                if let Some(task) = self.goal.take() {
                    task.abort();
                }
                Vec::new()
            }
            Effect::Shell { command } => {
                let tx = self.shell_tx.clone();
                let cwd = self.app.config.cwd.clone();
                self.shell = Some(tokio::spawn(async move {
                    let result = run_shell(&command, &cwd).await;
                    let _ = tx.send(result);
                }));
                Vec::new()
            }
            Effect::CancelShell => {
                if let Some(task) = self.shell.take() {
                    task.abort();
                }
                self.app.on_shell_cancelled()
            }
            Effect::LoadThreads => {
                let result = match &self.host.sessions_db {
                    Some(db) => {
                        let filter = ThreadFilter {
                            agent_name: None,
                            branch: None,
                            cwd: None,
                            sort_by: "updated".into(),
                            limit: crate::threads::DEFAULT_THREAD_LIMIT,
                        };
                        crate::threads::list_threads(db, &filter, true).await
                    }
                    None => Ok(Vec::new()),
                };
                self.app.on_background(Background::Threads(result))
            }
            Effect::DeleteThread(id) => {
                let result = match &self.host.sessions_db {
                    // Python's `adelete_thread`: reserved for the delete.
                    Some(db) => match crate::thread_ownership::try_acquire(&id, db) {
                        Ok(Some(lease)) => {
                            let deleted = crate::threads::delete_thread(db, &id);
                            lease.release();
                            deleted
                        }
                        Ok(None) => {
                            Err(format!("Thread {id} is open elsewhere. Close it before deleting."))
                        }
                        Err(error) => Err(error.to_string()),
                    },
                    None => Ok(false),
                };
                self.app.on_background(Background::ThreadDeleted(id, result))
            }
            Effect::PersistGoalState { thread_id, update, notice, after } => {
                let ok =
                    persist_goal_state(&self.host, &thread_id, update, notice.map(|n| *n)).await;
                self.app.on_background(Background::GoalStatePersisted(*after, ok))
            }
            Effect::SetGrader { model, max_iterations, change } => {
                let result = match self.host.set_grader {
                    Some(set) => {
                        set(model.as_deref(), max_iterations).map(|(switched, display)| {
                            self.host.agent = switched.agent;
                            self.host.goal_agents = switched.goal_agents;
                            display
                        })
                    }
                    None => Err("Max-iterations switching is unavailable in this session because \
                                 it does not own a restartable server."
                        .to_owned()),
                };
                self.app.on_background(Background::GraderSet(change, result))
            }
            Effect::SyncGoalState { thread_id, goal_grade, drain } => {
                let values = thread_values(&self.host, &thread_id).await;
                self.app.on_background(Background::GoalStateSynced { values, goal_grade, drain })
            }
            Effect::LoadThread(id) => {
                // Python's `_reserve_thread` before reading or adopting it.
                if let Some(db) = &self.host.sessions_db
                    && let Err(message) = crate::thread_ownership::ensure_owned(&id, db)
                {
                    return self.app.on_background(Background::AppText(message));
                }
                if self.host.sessions_db.is_some() {
                    self.leased.insert(id.clone());
                }
                self.app.set_thread_switching(true);
                let result = thread_messages(&self.host, &id).await;
                let effects = self.app.on_background(Background::ThreadMessages(id, result));
                self.app.set_thread_switching(false);
                effects
            }
            Effect::SwitchModel(spec) => {
                let result = match self.host.switch_model {
                    Some(switch) => switch(&spec).map(|switched| {
                        self.host.agent = switched.agent;
                        self.host.goal_agents = switched.goal_agents;
                        (switched.provider, switched.model, switched.context_limit)
                    }),
                    None => Err("Model switching is not available.".to_owned()),
                };
                let mut effects = self.app.on_background(Background::ModelSwitched(spec, result));
                effects.push(Effect::SyncStatusModel);
                effects
            }
            Effect::SetDefaultModel(spec) => {
                let display = &self.host.profile_display;
                let result = match (&self.host.config_file, &spec) {
                    (Some(path), Some(spec)) => {
                        crate::config::save_field(path, "models", "default", spec).map_err(|_| {
                            format!("Could not save default model. Check permissions for {display}")
                        })
                    }
                    (Some(path), None) => {
                        if crate::config::clear_field(path, "models", "default") {
                            Ok(())
                        } else {
                            Err(format!(
                                "Could not clear default model. Check permissions for {display}"
                            ))
                        }
                    }
                    (None, _) => Ok(()),
                };
                self.app.on_background(Background::DefaultModelSaved(spec, result))
            }
            Effect::Offload { generation, thread_id, automatic } => {
                self.start_offload(generation, thread_id, automatic)
            }
            Effect::CancelOffload => {
                if let Some(task) = self.offload_task.take()
                    && !task.is_finished()
                {
                    task.abort();
                    self.side_tasks = self.side_tasks.saturating_sub(1);
                }
                Vec::new()
            }
            Effect::SetSummaryModel(spec) => {
                let result = match self.host.set_summary_model {
                    Some(set) => set(spec.as_deref()),
                    None => {
                        Err("The summarization model cannot be changed in this session.".into())
                    }
                };
                self.app.on_background(Background::SummaryModelSet(result))
            }
            Effect::SetDefaultSummarization(spec) => {
                // Python's `SUMMARIZATION_DEFAULT_SCOPE` writers.
                let display = &self.host.profile_display;
                let remedy = format!(
                    "Could not update {display}. It may be unwritable (check permissions) or malformed; see the log for the specific error."
                );
                let result = match (&self.host.config_file, &spec) {
                    (Some(path), Some(spec)) => {
                        crate::config::save_field(path, "models", "summarization_default", spec)
                            .map_err(|_| remedy)
                    }
                    (Some(path), None) => {
                        if crate::config::clear_field(path, "models", "summarization_default") {
                            Ok(())
                        } else {
                            Err(remedy)
                        }
                    }
                    (None, _) => Ok(()),
                };
                self.app.on_background(Background::DefaultSummarizationSaved(spec, result))
            }
            Effect::SetDefaultClassifier(spec) => {
                // Python's `AUTO_CLASSIFIER_DEFAULT_SCOPE` writers.
                let display = &self.host.profile_display;
                let remedy = format!(
                    "Could not update {display}. It may be unwritable (check permissions) or malformed; see the log for the specific error."
                );
                let result = match (&self.host.config_file, &spec) {
                    (Some(path), Some(spec)) => {
                        crate::config::save_field(path, "models", "auto_classifier", spec)
                            .map_err(|_| remedy)
                    }
                    (Some(path), None) => {
                        if crate::config::clear_field(path, "models", "auto_classifier") {
                            Ok(())
                        } else {
                            Err(remedy)
                        }
                    }
                    (None, _) => Ok(()),
                };
                self.app.on_background(Background::DefaultClassifierSaved(spec, result))
            }
            Effect::Copy(text) => {
                self.clipboard.push(text);
                Vec::new()
            }
            Effect::OpenEditor(text) => {
                self.editor_request = Some(text);
                Vec::new()
            }
            Effect::Update { prerelease, deps_only } => {
                let messages = match &self.host.updater {
                    Some(updater) => {
                        crate::tui::update_cmd::run_update(updater, prerelease, deps_only).await
                    }
                    None => vec![(
                        true,
                        "Update failed: RuntimeError: no release source in this session".into(),
                    )],
                };
                self.app.on_background(Background::UpdateMessages(messages))
            }
            Effect::GenerateThreadName { thread_id, automatic, revision } => {
                self.generate_thread_name(thread_id, automatic, revision).await
            }
            Effect::RestoreThreadUsage { thread_id, has_usage } => {
                let values = thread_values(&self.host, &thread_id).await.unwrap_or_default();
                let side = side_cost(self.host.sessions_db.as_deref(), &thread_id, None).await;
                self.app.on_background(Background::ThreadUsageRestored {
                    thread_id,
                    values,
                    has_usage,
                    side,
                })
            }
            Effect::SyncSessionCost { thread_id } => {
                self.refresh_cache_context();
                match thread_values(&self.host, &thread_id).await {
                    Ok(values) => {
                        let side =
                            side_cost(self.host.sessions_db.as_deref(), &thread_id, None).await;
                        self.app.on_background(Background::SessionCostState {
                            thread_id,
                            values,
                            side,
                        })
                    }
                    Err(error) => {
                        tracing::warn!("Could not read thread cost: {error}");
                        Vec::new()
                    }
                }
            }
            Effect::Reload { restart } => {
                let task: futures::future::BoxFuture<'a, ReloadOutcome> = match self.host.reload {
                    Some(reload) => reload(restart),
                    None => Box::pin(async {
                        ReloadOutcome {
                            report: crate::tui::app::ReloadReport {
                                restarted: Some(Err("unavailable".into())),
                                ..Default::default()
                            },
                            switched: None,
                        }
                    }),
                };
                self.reload = Some((restart, task));
                Vec::new()
            }
            Effect::Install { name, package } => {
                let log = self
                    .host
                    .updater
                    .as_ref()
                    .map(|u| u.create_update_log_path().display().to_string())
                    .unwrap_or_default();
                let outcome = if package {
                    crate::update::perform_install_package()
                } else {
                    crate::update::perform_install_extra(&name)
                };
                self.app.on_background(Background::InstallFailed { output: outcome.output, log })
            }
            Effect::LoadAgents => {
                let (names, default) = self.host.agents.map(|ops| (ops.list)()).unwrap_or_default();
                self.app.on_background(Background::Agents { names, default })
            }
            Effect::SaveDefaultAgent(target) => {
                let ok = match (&self.host.config_file, &target) {
                    (Some(path), Some(name)) => {
                        crate::config::save_field(path, "agents", "default", name).is_ok()
                    }
                    (Some(path), None) => crate::config::clear_field(path, "agents", "default"),
                    (None, _) => false,
                };
                self.app.on_background(Background::DefaultAgentSaved { target, ok })
            }
            Effect::ResolveResumeTarget { requested, previous, current, agent } => {
                let target = match &self.host.sessions_db {
                    Some(db) => resolve_resume_target(db, requested, previous, &current, &agent),
                    None => Err(format!("No previous threads for '{agent}' to resume.")),
                };
                self.app.on_background(Background::ResumeTarget(target))
            }
            Effect::CheckResumeBlock { thread, agent } => {
                // Python reserves the target before asking.
                if let Some(db) = &self.host.sessions_db {
                    match crate::thread_ownership::ensure_owned(&thread, db) {
                        Ok(_) => {
                            self.leased.insert(thread.clone());
                        }
                        Err(message) => {
                            return self.app.on_background(Background::AppText(message));
                        }
                    }
                }
                let block = match self.host.agents {
                    Some(ops) => (ops.resume_block)(&thread).await,
                    None => None,
                };
                self.app.on_background(Background::ResumeBlock { thread, agent, block })
            }
            Effect::CheckThreadCwd { thread, agent } => {
                let raw = self
                    .host
                    .sessions_db
                    .as_ref()
                    .and_then(|db| crate::resume_policy::thread_cwd(db, &thread));
                let status = raw.as_deref().map(|raw| {
                    crate::resume_policy::classify_thread_cwd(
                        raw,
                        &self.app.config.cwd,
                        self.app.config.home.as_deref(),
                    )
                });
                let settings_change = match (&status, self.host.agents) {
                    (Some(crate::resume_policy::CwdMatch::Mismatch(target)), Some(ops)) => {
                        (ops.preview_cwd)(target)
                    }
                    _ => false,
                };
                self.app.on_background(Background::ThreadCwd {
                    thread,
                    agent,
                    raw,
                    status,
                    settings_change,
                })
            }
            Effect::SwitchCwd { target, resume } => {
                let result = match self.host.agents {
                    Some(ops) => (ops.set_cwd)(&target),
                    None => Err("The working directory cannot change.".to_owned()),
                };
                self.app.on_background(Background::CwdSwitched { target, result, resume })
            }
            Effect::SwitchAgent { name, previous_thread, had_output, resume } => {
                let result = match self.host.agents {
                    Some(ops) => (ops.switch)(&name).map(|switched| {
                        self.host.agent = switched.agent;
                        self.host.goal_agents = switched.goal_agents;
                        self.host.assistant_id.clone_from(&name);
                        (switched.provider, switched.model, switched.context_limit)
                    }),
                    None => Err("Agent switching is not available.".to_owned()),
                };
                let saved = result.is_ok()
                    && (resume.is_some()
                        || self.host.config_file.as_ref().is_none_or(|path| {
                            crate::config::save_field(path, "agents", "recent", &name).is_ok()
                        }));
                let resumable = self
                    .host
                    .sessions_db
                    .as_ref()
                    .is_some_and(|db| crate::threads::thread_exists(db, &previous_thread));
                self.app.on_background(Background::AgentSwitched(crate::tui::app::AgentSwitch {
                    name,
                    previous_thread,
                    had_output,
                    resumable,
                    result,
                    saved,
                    resume,
                }))
            }
            Effect::CheckForUpdates { periodic } => {
                let Some(updater) = self.host.updater.clone() else { return Vec::new() };
                let tx = self.shell_tx.clone();
                tokio::spawn(async move {
                    let check = updater.in_session_check(periodic).await.map(Box::new);
                    let _ = tx.send(Background::UpdateChecked { check, periodic });
                });
                Vec::new()
            }
            Effect::McpLogin { server } => self.start_mcp_login(server),
            Effect::Plugins(op) => self.run_plugin_effect(op).await,
            Effect::CodexLogin => {
                let Some(auth) = &self.host.auth else { return Vec::new() };
                let (paths, _, env) = (auth.context)();
                let store = crate::openai_codex::default_store_path(&paths);
                let tx = self.shell_tx.clone();
                let cancel = langchain_openai::chatgpt_oauth::CancelFlag::new();
                let flag = cancel.clone();
                let task = tokio::spawn(async move {
                    let mut ui = TuiCodex(tx.clone());
                    let mut options = crate::openai_codex::BrowserLoginOptions::new(store);
                    // Python's `webbrowser.open`, `BROWSER` included.
                    options.open_browser = Some(std::sync::Arc::new(move |url: &str| {
                        crate::mcp::auth::open_browser(url, &env)
                    }));
                    let result =
                        crate::openai_codex::run_browser_login(&mut ui, options, Some(&flag)).await;
                    let _ = tx.send(Background::Codex(CodexEvent::Finished(result)));
                });
                if let Some((old, flag)) = self.codex_login.replace((task, cancel)) {
                    flag.cancel();
                    old.abort();
                }
                Vec::new()
            }
            Effect::CodexLoginCancel => {
                if let Some((task, flag)) = self.codex_login.take() {
                    flag.cancel();
                    task.abort();
                }
                Vec::new()
            }
            Effect::CodexStatus => {
                let Some(auth) = &self.host.auth else { return Vec::new() };
                let (paths, _, _) = (auth.context)();
                let store = crate::openai_codex::default_store_path(&paths);
                let status = crate::openai_codex::get_status(&store);
                self.app.on_background(Background::Codex(CodexEvent::Status(status)))
            }
            Effect::CodexLogout => {
                let Some(auth) = &self.host.auth else { return Vec::new() };
                let (paths, _, _) = (auth.context)();
                let store = crate::openai_codex::default_store_path(&paths);
                let result = crate::openai_codex::logout(&store).map_err(|e| e.to_string());
                self.app.on_background(Background::Codex(CodexEvent::LoggedOut(result)))
            }
            Effect::McpLoginCancel => {
                if let Some((task, _)) = self.mcp_login.take() {
                    task.abort();
                }
                Vec::new()
            }
            Effect::McpLoginInput(text) => {
                if let Some((_, input)) = &self.mcp_login {
                    let _ = input.send(text);
                }
                Vec::new()
            }
            Effect::ToggleMcpDisabled { server } => {
                let Some(config_path) = self.host.config_file.clone() else { return Vec::new() };
                let managed = crate::configuration::load_managed_snapshot().await;
                let disabled =
                    !crate::mcp::disabled::is_server_disabled(&server, &config_path, &managed);
                let (ok, detail) = crate::mcp::disabled::set_server_disabled(
                    &server,
                    disabled,
                    &config_path,
                    &managed,
                );
                self.app.on_background(Background::McpDisableToggled {
                    server,
                    disabled,
                    ok,
                    detail,
                })
            }
            Effect::MarkUpdateNotified(latest) => {
                if let Some(updater) = &self.host.updater {
                    updater.mark_update_notified(&latest);
                }
                Vec::new()
            }
            Effect::ClearUpdateNotified => {
                if let Some(updater) = &self.host.updater {
                    updater.clear_update_notified();
                }
                Vec::new()
            }
            Effect::InstallUpdate { key, latest, command } => {
                use crate::tui::app::UpdateInstallEvent;
                let Some(updater) = self.host.updater.clone() else { return Vec::new() };
                // Claimed before any progress UI shows.
                let Some(lock) = updater.try_update_lock() else {
                    return self
                        .app
                        .on_background(Background::UpdateInstall(UpdateInstallEvent::Busy));
                };
                let log_path = updater.create_update_log_path();
                let mut effects = self.app.on_background(Background::UpdateInstall(
                    UpdateInstallEvent::Started {
                        key,
                        latest: latest.clone(),
                        command,
                        log_path: log_path.clone(),
                    },
                ));
                if updater.env.get("DEEPAGENTS_CODE_DEBUG_UPDATE").is_some_and(|v| !v.is_empty()) {
                    // Python's `_run_debug_update_install`.
                    let tx = self.shell_tx.clone();
                    tokio::spawn(async move {
                        let _lock = lock;
                        let steps = crate::tui::app::debug_install_steps(&latest);
                        let mut log = log_path
                            .parent()
                            .map_or(Ok(()), std::fs::create_dir_all)
                            .and_then(|()| std::fs::File::create(&log_path))
                            .ok();
                        if let Some(file) = &mut log {
                            use std::io::Write as _;
                            let _ = writeln!(file, "$ debug mock update");
                        }
                        for (line, ms) in steps {
                            if let Some(file) = &mut log {
                                use std::io::Write as _;
                                let _ = writeln!(file, "{line}");
                                let _ = file.flush();
                            }
                            let _ =
                                tx.send(Background::UpdateInstall(UpdateInstallEvent::Line(line)));
                            tokio::time::sleep(std::time::Duration::from_millis(ms)).await;
                        }
                        let _ = tx.send(Background::UpdateInstall(UpdateInstallEvent::Finished {
                            success: true,
                            output: String::new(),
                            mock: true,
                        }));
                    });
                    return effects;
                }
                let (success, output) = crate::update::perform_upgrade();
                drop(lock);
                effects.extend(self.app.on_background(Background::UpdateInstall(
                    UpdateInstallEvent::Finished { success, output, mock: false },
                )));
                effects
            }
            Effect::LoadAuthRows => {
                let Some(auth) = &self.host.auth else { return Vec::new() };
                let (paths, config, env) = (auth.context)();
                let (rows, warning) = crate::auth_ui::manager_rows(&paths, &config, &env);
                self.app.on_background(Background::AuthRows { rows, warning })
            }
            Effect::ProbeAuth { provider, env_var, origin } => {
                let Some(auth) = &self.host.auth else { return Vec::new() };
                let (paths, config, env) = (auth.context)();
                let env_var =
                    env_var.or_else(|| crate::auth::credential_env_var(&config, &provider));
                let probe = crate::auth_ui::probe(&paths, &config, &env, &provider);
                self.app.on_background(Background::AuthProbed { provider, env_var, origin, probe })
            }
            Effect::SaveCredential { provider, key, base_url, project } => {
                let Some(auth) = &self.host.auth else { return Vec::new() };
                let (paths, config, mut env) = (auth.context)();
                let result = crate::auth::set_stored_key(
                    &paths,
                    &provider,
                    &key,
                    base_url.as_deref(),
                    project.as_deref(),
                );
                if result.is_ok() {
                    // Python's `clear_caches`: models resolve the stored key.
                    crate::auth::apply_stored_credentials(&paths, &config, &mut env);
                    (auth.set_env)(env);
                }
                self.app.on_background(Background::CredentialSaved { provider, result })
            }
            Effect::DeleteCredential { provider } => {
                let Some(auth) = &self.host.auth else { return Vec::new() };
                let (paths, config, mut env) = (auth.context)();
                let previous = crate::auth::load_credentials(&paths)
                    .ok()
                    .and_then(|c| c.into_iter().find(|(p, _)| *p == provider))
                    .map(|(_, c)| c.key);
                let result = crate::auth::delete_stored_key(&paths, &provider);
                if let (Ok((true, _)), Some(old), Some(var)) =
                    (&result, previous, crate::auth::credential_env_var(&config, &provider))
                    && env.get(&var) == Some(old.as_str())
                {
                    env.remove(&var);
                    (auth.set_env)(env);
                }
                self.app.on_background(Background::CredentialDeleted { provider, result })
            }
            Effect::ReloadAuthEnv { provider, was_blocking } => {
                let Some(auth) = &self.host.auth else { return Vec::new() };
                let result = match (auth.reload_env)().await {
                    Ok(()) => {
                        let (paths, config, env) = (auth.context)();
                        Ok(Box::new(crate::auth_ui::probe(&paths, &config, &env, &provider)))
                    }
                    Err(error) => Err(error),
                };
                self.app.on_background(Background::AuthEnvReloaded {
                    provider,
                    was_blocking,
                    result,
                })
            }
            Effect::WarnYolo { timeout } => {
                let suppressed = match &self.host.config_file {
                    Some(path) => suppressed_warnings(path)
                        .await
                        .is_ok_and(|keys| keys.contains(crate::notifications::YOLO_WARNING_KEY)),
                    None => false,
                };
                if !suppressed {
                    self.app.notify(
                        "YOLO is active: gated actions run without review.",
                        crate::tui::app::Severity::Warning,
                        timeout,
                    );
                }
                Vec::new()
            }
            Effect::LoadSuppressedWarnings => {
                let result = match &self.host.config_file {
                    Some(path) => suppressed_warnings(path).await,
                    None => Ok(std::collections::BTreeSet::new()),
                };
                self.app.on_background(Background::SuppressedWarnings(result))
            }
            Effect::SaveWarningToggle { key, enabled } => {
                let ok = match &self.host.config_file {
                    Some(path) if enabled => {
                        crate::notifications::unsuppress_warning(path, &key).is_ok()
                    }
                    Some(path) => crate::notifications::suppress_warning(path, &key).is_ok(),
                    None => true,
                };
                // Python reads the suppression on every cold-cache check.
                self.refresh_cache_context();
                self.app.on_background(Background::WarningToggleSaved { key, enabled, ok })
            }
            Effect::SuppressNotification { key, tool } => {
                let result = match &self.host.config_file {
                    Some(path) => crate::notifications::suppress_warning(path, &tool),
                    None => Ok(()),
                };
                if let Err(error) = &result {
                    tracing::error!("Could not save warning suppression for '{tool}': {error}");
                }
                self.app.on_background(Background::NotificationSuppressed { key, tool, result })
            }
            Effect::OpenUrl { url, opened } => {
                // Python's `urlsplit(url).scheme`.
                let scheme = url
                    .split_once(':')
                    .map(|(s, _)| s)
                    .filter(|s| {
                        s.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
                            && s.chars().all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c))
                    })
                    .map(str::to_lowercase)
                    .unwrap_or_default();
                if scheme != "http" && scheme != "https" {
                    tracing::warn!("Blocked URL with unsupported scheme: {url}");
                    self.app.notify(
                        format!(
                            "Blocked link with unsupported scheme: {}\nOnly http and https links \
                             can be opened.",
                            crate::tui::text::strip_dangerous_unicode(&url)
                        ),
                        crate::tui::app::Severity::Warning,
                        5,
                    );
                    return Vec::new();
                }
                let accepted = match self.host.open_url {
                    Some(open) => open(&url),
                    None => false,
                };
                self.app.on_background(Background::UrlOpened {
                    url,
                    opened: accepted,
                    notice: opened,
                })
            }
            Effect::SaveTheme(name) => {
                let result = match &self.host.config_file {
                    Some(path) => crate::config::save_ui_theme(path, &name),
                    None => Ok(None),
                };
                self.app.on_background(Background::ThemeSaved(result))
            }
            Effect::SaveTerminalTheme { term_program, name } => {
                let result = match &self.host.config_file {
                    Some(path) => crate::config::save_terminal_theme(path, &term_program, &name),
                    None => Ok(None),
                };
                self.app.on_background(Background::TerminalThemeSaved {
                    term_program,
                    name,
                    result,
                })
            }
            Effect::ContextDoctor => {
                let parts = match self.host.context_doctor {
                    Some(probe) => Some(probe().await),
                    None => None,
                };
                let (provider, conversation) =
                    Self::context_usage_counts(&self.host, &self.app.thread_id.clone()).await;
                let template = if parts.as_ref().is_some_and(|p| p.memory_read_only) {
                    crate::prompt::MEMORY_READONLY_SYSTEM_PROMPT
                } else {
                    deepagents::middleware::MEMORY_SYSTEM_PROMPT
                };
                let memory_prompt = parts
                    .as_ref()
                    .map(|p| crate::context_doctor::format_memory_prompt(&p.memory, template));
                let skills = parts.as_ref().map(|p| p.skills.clone()).unwrap_or_default();
                let skills_prompt = crate::context_doctor::format_skills_prompt(
                    &skills,
                    parts.as_ref().map(|p| p.skill_sources.as_slice()).unwrap_or_default(),
                );
                let built_in: Option<Vec<Option<Value>>> = parts
                    .as_ref()
                    .and_then(|p| p.built_in.clone())
                    .map(|tools| tools.into_iter().map(Some).collect());
                let report = crate::context_doctor::build_context_doctor_report(
                    &crate::context_doctor::DoctorInputs {
                        system_prompt: parts.as_ref().and_then(|p| p.system_prompt.as_deref()),
                        memory_prompt: memory_prompt.as_deref(),
                        memory_files: parts.as_ref().map_or(0, |p| p.memory.len()),
                        skills_prompt: Some(&skills_prompt),
                        skills: &skills,
                        built_in_tools: built_in.as_deref(),
                        mcp_servers: &self.app.config.mcp_servers,
                        conversation_tokens: conversation,
                        provider_tokens: provider,
                        ellipsis: self.app.glyphs.ellipsis,
                    },
                );
                self.app.on_background(Background::AppText(
                    crate::context_doctor::render_context_doctor_report(&report),
                ))
            }
            Effect::ContextUsage => {
                let (context, conversation) =
                    Self::context_usage_counts(&self.host, &self.app.thread_id.clone()).await;
                self.app.on_background(Background::ContextUsage { context, conversation })
            }
            Effect::HookNotify { kind, message, title } => {
                if let Some(hooks) = self.host.hooks.clone() {
                    self.sync_hook_identity();
                    if hooks.notify(kind, &message, Some(&title)).await.is_err() {
                        if kind == crate::hooks::models::NotificationKind::CacheExpiring {
                            tracing::info!("Cache-expiring notification was stopped by a hook");
                        } else {
                            tracing::info!("Cold-cache warning notification was stopped by a hook");
                        }
                    }
                }
                Vec::new()
            }
            Effect::SuppressColdCache => {
                let result = match &self.host.config_file {
                    Some(path) => crate::notifications::suppress_warning(
                        path,
                        crate::cold_cache::COLD_CACHE_WARNING_KEY,
                    ),
                    None => Ok(()),
                };
                self.app.on_background(Background::ColdCacheSuppressed(result))
            }
            Effect::CacheHandoff { thread_id, model_spec, model_params, shell_messages } => {
                self.start_cache_handoff(thread_id, model_spec, model_params, shell_messages)
            }
            Effect::CancelCacheHandoff => {
                if let Some((task, child)) = self.handoff_task.take()
                    && !task.is_finished()
                {
                    task.abort();
                    self.side_tasks = self.side_tasks.saturating_sub(1);
                    // Python's `finally`: a child seeded or being seeded is
                    // not stranded with its reservation.
                    if !self.leased.contains(&child) {
                        release_lease(self.host.sessions_db.as_deref(), &child);
                    }
                }
                Vec::new()
            }
            Effect::SyncStatusModel => {
                self.refresh_cache_context();
                let synced = self.status_model();
                self.app.on_background(synced)
            }
            Effect::OpenEffortSelector { command } => {
                let result = self.effort_context().and_then(|ctx| {
                    let efforts = crate::reasoning_effort::available_efforts(
                        &ctx.spec,
                        ctx.profile.as_ref(),
                        &ctx.effective,
                    );
                    if efforts.is_empty() {
                        return Err(format!(
                            "Reasoning effort is not configurable for {}.",
                            ctx.spec
                        ));
                    }
                    Ok(crate::tui::app::EffortSelector::new(
                        ctx.spec.clone(),
                        efforts,
                        crate::reasoning_effort::current_effort(&ctx.spec, &ctx.session),
                        crate::reasoning_effort::default_effort(ctx.profile.as_ref()),
                    ))
                });
                self.app.on_background(Background::EffortSelectorReady(command, result))
            }
            Effect::SetEffort { effort, spec } => {
                if let Some(spec) = spec
                    && self.effort_context().map(|c| c.spec).ok().as_deref() != Some(spec.as_str())
                {
                    return self.app.on_background(Background::Notify(
                        "Model changed; reopen the effort selector to choose an effort.".into(),
                        crate::tui::app::Severity::Warning,
                        5,
                    ));
                }
                let messages = self.set_effort_override(&effort);
                let mut effects = self.app.on_background(Background::EffortMessages(messages));
                effects.push(Effect::SyncStatusModel);
                effects
            }
            Effect::CheckBtw { thread_id, question } => {
                // Python's `_has_conversation_messages`: errors count as yes.
                let has_messages = thread_messages(&self.host, &thread_id)
                    .await
                    .map_or(true, |m| m.iter().any(|m| matches!(m, Message::Human { .. })));
                self.app.on_background(Background::BtwChecked { thread_id, question, has_messages })
            }
            Effect::AskBtw { thread_id, question, history, generation } => {
                self.ask_btw(thread_id, question, history, generation).await
            }
            Effect::LoadThreadName { thread_id, revision } => {
                let name = match &self.host.sessions_db {
                    Some(db) => crate::thread_names::get_thread_name(db, &thread_id)
                        .unwrap_or_else(|error| {
                            tracing::warn!("Could not load thread name: {error}");
                            None
                        }),
                    None => None,
                };
                self.app.on_background(Background::ThreadNameLoaded { thread_id, revision, name })
            }
            Effect::SaveThreadName { thread_id, name } => {
                let result = match &self.host.sessions_db {
                    Some(db) => crate::thread_names::rename_thread(db, &thread_id, &name, false),
                    None => Ok(false),
                };
                self.app.on_background(Background::ThreadNameSaved { thread_id, name, result })
            }
            Effect::ToggleAutoUpdate => {
                let toast = match &self.host.updater {
                    Some(updater) => crate::tui::update_cmd::toggle_auto_update(updater),
                    None => {
                        (true, "Auto-update toggle failed: RuntimeError: no update settings".into())
                    }
                };
                self.app.on_background(Background::AutoUpdateToggled(toast))
            }
            Effect::ListTools => {
                let result = match self.host.list_tools {
                    Some(list) => list().await,
                    None => Err("no tool lister".to_owned()),
                };
                self.app.on_background(Background::ToolsListed(result))
            }
            Effect::SaveUiBool { toggle, value } => {
                let result = match &self.host.config_file {
                    Some(path) => crate::config::save_ui_bool(path, toggle.toml_key(), value),
                    None => Ok(None),
                };
                let verdict = match (&result, self.host.managed_verdict) {
                    (Ok(_), Some(probe)) => probe(toggle.option_key()).await,
                    _ => ManagedVerdict::default(),
                };
                self.app.on_background(Background::UiBoolSaved(toggle, result, verdict))
            }
            Effect::Bell => {
                self.bells += 1;
                Vec::new()
            }
            Effect::Quit => Vec::new(),
        }
    }

    /// The thread has a checkpoint, for the resume hint.
    pub async fn thread_has_checkpoint(&mut self) -> bool {
        let id = self.app.thread_id.clone();
        thread_messages(&self.host, &id).await.is_ok()
    }

    /// Feeds one stream item to the app. `None` ends the turn.
    pub async fn on_turn_item(
        &mut self,
        item: Option<langchain_core::Result<StreamItem<AgentState>>>,
    ) {
        let effects = match item {
            None => {
                self.turn = None;
                self.refresh_cache_settings();
                let effects = self.app.on_background(Background::TurnDone(Ok(())));
                // Python's `AGENT_COMPLETED` once no decision is pending.
                if !self.app.awaiting_decision()
                    && let Some(hooks) = self.host.hooks.clone()
                    && let Err(stop) = hooks
                        .notify(
                            crate::hooks::models::NotificationKind::AgentCompleted,
                            "Agent completed",
                            None,
                        )
                        .await
                {
                    self.app.hook_message(format!("Operation stopped by hook: {}", stop.0));
                }
                effects
            }
            Some(Err(error)) => {
                self.turn = None;
                self.refresh_cache_settings();
                self.app.on_background(Background::TurnDone(Err(error.to_string())))
            }
            Some(Ok(StreamItem::Event(event))) => {
                let top_level = event.namespace.is_empty();
                match event.kind {
                    EventKind::Interrupt(found) => {
                        // Python's `PERMISSION_REQUIRED` before the approval
                        // menu (YOLO answers without one).
                        if self.app.approval_mode != crate::tui::app::ApprovalMode::Yolo
                            && let Some(hooks) = self.host.hooks.clone()
                            && let Err(stop) = hooks
                                .notify(
                                    crate::hooks::models::NotificationKind::PermissionRequired,
                                    "Permission required",
                                    None,
                                )
                                .await
                        {
                            self.app.hook_message(format!("Operation stopped by hook: {}", stop.0));
                        }
                        self.app.on_background(Background::Interrupts(found))
                    }
                    EventKind::Message { message, metadata } => {
                        // Python accounts cost and tokens before its render
                        // filters, nested agents included.
                        let usage = match &message {
                            StreamMessage::Chunk(chunk) if chunk.usage.is_some() => {
                                Some(crate::session_stats::UsageMessage::from_chunk(chunk))
                            }
                            StreamMessage::Message(langchain::messages::Message::Ai(reply))
                                if reply.usage.is_some() =>
                            {
                                Some(crate::session_stats::UsageMessage::from_message(reply))
                            }
                            _ => None,
                        };
                        let mut effects = match usage {
                            Some(message) => self.app.on_background(Background::Usage {
                                message,
                                metadata,
                                main: top_level,
                            }),
                            None => Vec::new(),
                        };
                        if top_level {
                            effects.extend(match message {
                                StreamMessage::Chunk(chunk) => {
                                    self.app.on_background(Background::Chunk(chunk))
                                }
                                StreamMessage::Message(message) => {
                                    self.app.on_background(Background::Message(message))
                                }
                                StreamMessage::Protocol(_) => Vec::new(),
                            });
                        }
                        effects
                    }
                    EventKind::Custom(data) if top_level => {
                        self.app.on_background(Background::Custom(data))
                    }
                    EventKind::Custom(data)
                        if crate::session_stats::is_model_usage_event(&data) =>
                    {
                        self.app.on_background(Background::NestedCostEvent(data))
                    }
                    _ => Vec::new(),
                }
            }
            Some(Ok(_)) => Vec::new(),
        };
        self.apply(effects).await;
    }

    /// Feeds a finished `!` command to the app.
    pub async fn on_shell_result(&mut self, result: Background) {
        if matches!(result, Background::GoalDrafted(_)) {
            self.goal = None;
        } else if is_side_result(&result) {
            self.side_tasks = self.side_tasks.saturating_sub(1);
        } else if matches!(
            result,
            Background::BtwText { .. }
                | Background::SideCost { .. }
                | Background::HandoffShellSaved { .. }
        ) {
            // A fragment of a side task still running.
        } else {
            self.shell = None;
        }
        if let Background::CacheHandoff { result, .. } = &result {
            self.handoff_task = None;
            // Python's `_reserve_thread(child_id)`, released unless the app
            // switches to it.
            if let (Ok(outcome), Some(_)) = (result, &self.host.sessions_db) {
                self.leased.insert(outcome.child_id.clone());
            }
        }
        let effects = self.app.on_background(result);
        self.apply(effects).await;
    }

    /// Python's `_sync_status_model`: the effort label and `/effort` hint.
    fn status_model(&self) -> Background {
        use crate::reasoning_effort as re;
        let Ok(ctx) = self.effort_context() else {
            return Background::StatusModelSynced { effort: String::new(), hint: String::new() };
        };
        let efforts = re::available_efforts(&ctx.spec, ctx.profile.as_ref(), &ctx.effective);
        let hint = if efforts.is_empty() {
            String::new()
        } else {
            format!("[{}|clear]", efforts.join("|"))
        };
        let effort = re::current_effort(&ctx.spec, &ctx.session)
            .or_else(|| re::default_effort(ctx.profile.as_ref()))
            .unwrap_or_else(|| if efforts.is_empty() { String::new() } else { "effort?".into() });
        Background::StatusModelSynced { effort, hint }
    }

    fn effort_context(&self) -> Result<EffortContext, String> {
        let unavailable = || "No model is configured yet. Run `/model` to choose one.".to_owned();
        match self.host.effort_context {
            Some(probe) => probe().map_err(|error| {
                tracing::warn!("could not resolve the effort context: {error}");
                unavailable()
            }),
            None => Err(unavailable()),
        }
    }

    fn apply_session_params(&mut self, params: crate::reasoning_effort::Params) -> bool {
        let Some(switch) = self.host.set_session_params else { return false };
        match switch(params) {
            Ok(switched) => {
                self.host.agent = switched.agent;
                self.host.goal_agents = switched.goal_agents;
                true
            }
            Err(error) => {
                tracing::warn!("could not apply the session model params: {error}");
                false
            }
        }
    }

    /// Python's `_set_effort_override`: the messages to mount (`true`: an
    /// `ErrorMessage`).
    fn set_effort_override(&mut self, effort: &str) -> Vec<(bool, String)> {
        use crate::reasoning_effort as re;
        let ctx = match self.effort_context() {
            Ok(ctx) => ctx,
            Err(message) => return vec![(false, message)],
        };
        let spec = ctx.spec.clone();
        let failed = || {
            vec![(
                true,
                format!("Failed to apply reasoning effort {}.", crate::paths::py_repr(effort)),
            )]
        };
        let config_file = self.host.config_file.clone();
        if re::CLEAR_TOKENS.contains(&effort.to_lowercase().as_str()) {
            let had_override = re::has_explicit_effort(&spec, &ctx.session);
            let cleaned = re::without_effort(&spec, &ctx.session).unwrap_or_default();
            if !self.apply_session_params(cleaned) {
                return failed();
            }
            let saved = config_file
                .as_deref()
                .is_none_or(|path| re::update_effort_for_model(path, &spec, None));
            if !saved {
                return vec![(
                    true,
                    format!(
                        "Reasoning effort cleared for {spec} in this session, but the saved                          preference could not be removed."
                    ),
                )];
            }
            let message = if had_override {
                format!("Reasoning effort override cleared for {spec}.")
            } else {
                format!("No reasoning effort override was set for {spec}.")
            };
            return vec![(false, message)];
        }
        let efforts = re::available_efforts(&spec, ctx.profile.as_ref(), &ctx.effective);
        if efforts.is_empty() {
            return vec![(false, format!("Reasoning effort is not configurable for {spec}."))];
        }
        let folded = effort.to_lowercase();
        let Some(matched) = efforts.iter().find(|e| e.to_lowercase() == folded).cloned() else {
            return vec![(
                true,
                format!(
                    "Unsupported reasoning effort {} for {spec}. Supported efforts: {}",
                    crate::paths::py_repr(effort),
                    efforts.join(", ")
                ),
            )];
        };
        if !self.apply_session_params(re::with_effort(&spec, &ctx.session, &matched)) {
            return failed();
        }
        let saved = config_file
            .as_deref()
            .is_none_or(|path| re::update_effort_for_model(path, &spec, Some(&matched)));
        if !saved {
            return vec![(
                true,
                format!(
                    "Reasoning effort for {spec} set to {matched} in this session, but the                      preference could not be saved."
                ),
            )];
        }
        vec![(false, format!("Reasoning effort for {spec} set to {matched}."))]
    }

    /// Python's `abtw`: reads the thread, then answers in a detached task
    /// that streams fragments back.
    async fn ask_btw(
        &mut self,
        thread_id: String,
        question: String,
        history: Vec<(String, String)>,
        generation: u64,
    ) -> Vec<Effect> {
        let failed = |error: String| Background::BtwAnswered {
            thread_id: thread_id.clone(),
            question: question.clone(),
            generation,
            result: Err(error),
        };
        let config = match (self.host.config_for)(&thread_id) {
            Ok(config) => config,
            Err(error) => return self.app.on_background(failed(error)),
        };
        let snapshot = match self.host.agent.graph().get_state(&config).await {
            Ok(snapshot) => snapshot,
            Err(error) => return self.app.on_background(failed(error.to_string())),
        };
        let state = snapshot.map(|s| s.state).unwrap_or_default();
        let db = self.host.sessions_db.clone();
        let fallback = self.host.side_model.and_then(|build| build(None).ok());
        let operation =
            self.host.btw.clone().unwrap_or_else(|| {
                crate::btw::BtwOperation::new(self.host.sessions_db.clone(), None)
            });
        let tx = self.shell_tx.clone();
        self.side_tasks += 1;
        tokio::spawn(async move {
            let text_tx = tx.clone();
            let on_text = move |fragment: String| {
                let _ = text_tx.send(Background::BtwText { generation, fragment });
            };
            let ask = crate::btw::BtwQuestion {
                thread_id: &thread_id,
                messages: &state.messages,
                data: &state.data,
                question: &question,
                history: &history,
            };
            // Python's `answer_with_cost` and `_refresh_side_cost`.
            let (result, total) = crate::btw_cost::answer_with_cost(
                operation.answer(ask, fallback, &on_text),
                db.as_deref(),
                &thread_id,
                &state,
            )
            .await;
            let breakdown = side_cost(db.as_deref(), &thread_id, total).await;
            let _ = tx.send(Background::SideCost { thread_id: thread_id.clone(), breakdown });
            let _ = tx.send(Background::BtwAnswered { thread_id, question, generation, result });
        });
        Vec::new()
    }

    /// Python's `_generate_thread_name`: reads the thread, then names it in
    /// a detached task.
    async fn generate_thread_name(
        &mut self,
        thread_id: String,
        automatic: bool,
        revision: u64,
    ) -> Vec<Effect> {
        use crate::tui::app::NameOutcome;
        let done = |outcome| crate::tui::app::Background::ThreadNameGenerated {
            thread_id: thread_id.clone(),
            automatic,
            revision,
            outcome,
        };
        let (auto_rename, rename_model) =
            crate::thread_names::naming_settings(self.host.config_file.as_deref());
        if automatic && !auto_rename {
            return self.app.on_background(done(NameOutcome::Nothing));
        }
        let db = self.host.sessions_db.clone();
        if automatic
            && let Some(db) = &db
            && matches!(crate::thread_names::get_thread_name(db, &thread_id), Ok(Some(_)))
        {
            return self.app.on_background(done(NameOutcome::Nothing));
        }
        let mut state = match thread_state(&self.host, &thread_id).await {
            Ok(state) => state,
            Err(error) => return self.app.on_background(done(NameOutcome::Failed(error))),
        };
        let mut messages: Vec<Message> = state
            .messages
            .clone()
            .into_iter()
            .filter(|m| {
                !crate::goal::notice::is_internal_message(m)
                    && !crate::goal::notice::is_conversation_control_message(m)
            })
            .collect();
        if automatic {
            messages = crate::thread_names::first_thread_name_turn(messages);
        }
        if messages.is_empty() {
            let outcome = if automatic { NameOutcome::Nothing } else { NameOutcome::NeedMessage };
            return self.app.on_background(done(outcome));
        }
        let spec = Some(rename_model.as_str()).filter(|s| !s.is_empty());
        let model = match self.host.side_model.map(|build| build(spec)) {
            Some(Ok(model)) => model,
            Some(Err(error)) => return self.app.on_background(done(NameOutcome::Failed(error))),
            None => {
                return self.app.on_background(done(NameOutcome::Failed(
                    "Thread naming is unavailable in this session.".into(),
                )));
            }
        };
        // Python prices naming against `{**values, "_model_spec": model_spec}`.
        let model_spec = format!("{}:{}", model.provider(), model.model_name());
        state.data.insert("_model_spec".into(), serde_json::Value::from(model_spec));
        let sessions = self.host.sessions_db.clone();
        let tx = self.shell_tx.clone();
        self.side_tasks += 1;
        let task_thread = thread_id.clone();
        tokio::spawn(async move {
            let thread_id = task_thread;
            let (named, total) = crate::btw_cost::answer_with_cost(
                crate::thread_names::generate_thread_name(model, &messages),
                sessions.as_deref(),
                &thread_id,
                &state,
            )
            .await;
            // Python's `_refresh_thread_name_cost`.
            let breakdown = side_cost(sessions.as_deref(), &thread_id, total).await;
            let _ = tx.send(crate::tui::app::Background::SideCost {
                thread_id: thread_id.clone(),
                breakdown,
            });
            let outcome = match named {
                Ok(name) if automatic => {
                    let saved = db
                        .as_deref()
                        .map(|db| crate::thread_names::rename_thread(db, &thread_id, &name, true));
                    match saved {
                        Some(Ok(true)) => NameOutcome::Name(name),
                        _ => NameOutcome::Nothing,
                    }
                }
                Ok(name) => NameOutcome::Name(name),
                Err(error) => NameOutcome::Failed(error),
            };
            let message = crate::tui::app::Background::ThreadNameGenerated {
                thread_id,
                automatic,
                revision,
                outcome,
            };
            let _ = tx.send(message);
        });
        Vec::new()
    }

    /// Waits for the running `/reload` or `/restart`, then reports it.
    async fn finish_reload(&mut self) {
        let Some((restart, task)) = self.reload.take() else { return };
        let outcome = task.await;
        if let Some(switched) = outcome.switched {
            self.host.agent = switched.agent;
            self.host.goal_agents = switched.goal_agents;
        }
        let effects =
            self.app.on_background(Background::Reloaded { restart, report: outcome.report });
        self.apply(effects).await;
    }

    /// Waits for and handles the next background result; false when idle.
    pub async fn step(&mut self) -> bool {
        if self.reload.is_some() {
            self.finish_reload().await;
            return true;
        }
        if let Some(turn) = &mut self.turn {
            let item = turn.next().await;
            self.on_turn_item(item).await;
            return true;
        }
        if (self.shell.is_some() || self.goal.is_some() || self.side_tasks > 0)
            && let Some(result) = self.shell_rx.recv().await
        {
            self.on_shell_result(result).await;
            return true;
        }
        false
    }

    /// Handles a terminal event.
    pub async fn on_event(&mut self, event: crossterm::event::Event) {
        use crossterm::event::{Event, MouseEventKind};
        let effects = match event {
            Event::Key(key) => {
                // Python reads the cache settings when a message is sent.
                if key.code == crossterm::event::KeyCode::Enter {
                    self.refresh_cache_settings();
                }
                self.app.on_key(key)
            }
            Event::Paste(text) => {
                self.app.on_paste(&text);
                Vec::new()
            }
            Event::Mouse(mouse) => match mouse.kind {
                MouseEventKind::ScrollUp => {
                    self.app.on_scroll(true);
                    Vec::new()
                }
                MouseEventKind::ScrollDown => {
                    self.app.on_scroll(false);
                    Vec::new()
                }
                MouseEventKind::Down(crossterm::event::MouseButton::Left) => {
                    match view::hit_test(&self.app, self.area, mouse.column, mouse.row) {
                        Some(hit) => self.app.on_click(hit),
                        None => Vec::new(),
                    }
                }
                _ => Vec::new(),
            },
            _ => Vec::new(),
        };
        self.apply(effects).await;
    }

    /// Draws the app.
    ///
    /// # Errors
    ///
    /// Terminal errors.
    pub fn draw<B: Backend>(&mut self, terminal: &mut Terminal<B>) -> Result<(), B::Error> {
        if let Some(title) = &mut self.title {
            // Python's `_update_terminal_title`.
            let cwd = self.app.config.cwd.display().to_string();
            let branch = self.app.config.branch.clone().unwrap_or_default();
            title.update(&self.app.thread_name, &cwd, &branch);
        }
        let completed = terminal.draw(|frame| view::draw(frame, &self.app))?;
        self.area = completed.area;
        Ok(())
    }
}

/// Python's `_aupdate_thread_state` of the goal channels and a notice.
async fn persist_goal_state(
    host: &Host<'_>,
    id: &str,
    update: BTreeMap<String, Value>,
    notice: Option<Message>,
) -> bool {
    let config = match (host.config_for)(id) {
        Ok(config) => config,
        Err(error) => {
            tracing::warn!("Failed to persist goal/rubric state: {error}");
            return false;
        }
    };
    let write = langchain::agents::AgentUpdate {
        replace_data: update,
        messages: notice.into_iter().collect(),
        ..Default::default()
    };
    // Python's `_aupdate_thread_state` writes as the model node (the
    // server path), so the update is never ambiguous.
    match host.agent.graph().update_state(&config, write, Some("model")).await {
        Ok(_) => true,
        Err(error) => {
            tracing::warn!("Failed to persist goal/rubric state: {error}");
            false
        }
    }
}

/// The data channels of a thread, Python's `_get_thread_state_values`.
async fn thread_values(host: &Host<'_>, id: &str) -> Result<BTreeMap<String, Value>, String> {
    let config = (host.config_for)(id)?;
    let snapshot = host.agent.graph().get_state(&config).await.map_err(|e| e.to_string())?;
    Ok(snapshot.map(|snapshot| snapshot.state.data).unwrap_or_default())
}

async fn thread_state(host: &Host<'_>, id: &str) -> Result<langchain::agents::AgentState, String> {
    let config = (host.config_for)(id)?;
    let snapshot = host.agent.graph().get_state(&config).await.map_err(|e| e.to_string())?;
    Ok(snapshot.map(|snapshot| snapshot.state).unwrap_or_default())
}

/// Python's `_refresh_side_cost`: the settled subtotal, else the saved one.
async fn side_cost(
    db: Option<&std::path::Path>,
    thread_id: &str,
    total: Option<crate::cost_tracking::CostBreakdown>,
) -> Option<crate::cost_tracking::CostBreakdown> {
    if total.is_some() {
        return total;
    }
    let db = db?.to_owned();
    let thread = thread_id.to_owned();
    tokio::task::spawn_blocking(move || crate::btw_cost::load_cost(&db, &thread))
        .await
        .ok()
        .flatten()
}

async fn thread_messages(host: &Host<'_>, id: &str) -> Result<Vec<Message>, String> {
    let config = (host.config_for)(id)?;
    let snapshot = host.agent.graph().get_state(&config).await.map_err(|e| e.to_string())?;
    match snapshot {
        Some(snapshot) => Ok(snapshot.state.messages),
        None => Err("thread not found".into()),
    }
}

/// Python's `!` worker: the shell in `cwd`, 60 s, stdout and stderr.
async fn run_shell(command: &str, cwd: &std::path::Path) -> Background {
    let mut cmd = if cfg!(windows) {
        let mut c = tokio::process::Command::new("cmd");
        c.arg("/C").arg(command);
        c
    } else {
        let mut c = tokio::process::Command::new("/bin/sh");
        c.arg("-c").arg(command);
        c
    };
    cmd.current_dir(cwd)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let child = match cmd.spawn() {
        Ok(child) => child,
        Err(e) => {
            return Background::ShellDone {
                output: String::new(),
                code: None,
                error: Some(format!("Failed to run command: {e}")),
            };
        }
    };
    match tokio::time::timeout(Duration::from_secs(60), child.wait_with_output()).await {
        Err(_) => Background::ShellDone {
            output: String::new(),
            code: None,
            error: Some("Command timed out (60s limit)".into()),
        },
        Ok(Err(e)) => Background::ShellDone {
            output: String::new(),
            code: None,
            error: Some(format!("Failed to run command: {e}")),
        },
        Ok(Ok(out)) => {
            let mut output = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
            if !stderr.is_empty() {
                output.push_str(&format!("\n[stderr]\n{stderr}"));
            }
            Background::ShellDone { output, code: out.status.code(), error: None }
        }
    }
}

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard base64, for the OSC 52 clipboard sequence.
pub fn base64(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [chunk[0], chunk.get(1).copied().unwrap_or(0), chunk.get(2).copied().unwrap_or(0)];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(char::from(B64[((n >> (18 - 6 * i)) & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn copy_osc52(text: &str) {
    let mut stdout = std::io::stdout();
    let _ = write!(stdout, "\x1b]52;c;{}\x07", base64(text.as_bytes()));
    let _ = stdout.flush();
}

/// Python's `_open_in_editor`: the text in `$VISUAL`/`$EDITOR` (or a
/// platform default), `None` when it fails or is cancelled.
fn edit_externally(text: &str, editor: Option<&str>) -> Option<String> {
    let path = std::env::temp_dir().join(format!("dcode-{}.md", uuid::Uuid::now_v7()));
    std::fs::write(&path, text).ok()?;
    let fallback = if cfg!(windows) { "notepad" } else { "vi" };
    let editor = editor.unwrap_or(fallback);
    let mut parts = editor.split_whitespace();
    let program = parts.next()?;
    let status = std::process::Command::new(program).args(parts).arg(&path).status().ok()?;
    let result = if status.success() { std::fs::read_to_string(&path).ok() } else { None };
    let _ = std::fs::remove_file(&path);
    result
}

struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> std::io::Result<Self> {
        use crossterm::{event, execute, terminal};
        terminal::enable_raw_mode()?;
        let mut stdout = std::io::stdout();
        execute!(
            stdout,
            terminal::EnterAlternateScreen,
            event::EnableBracketedPaste,
            event::EnableMouseCapture
        )?;
        let _ = execute!(
            stdout,
            event::PushKeyboardEnhancementFlags(
                event::KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES
            )
        );
        Ok(Self)
    }

    fn leave() {
        use crossterm::{event, execute, terminal};
        let mut stdout = std::io::stdout();
        let _ = execute!(stdout, event::PopKeyboardEnhancementFlags);
        let _ = execute!(
            stdout,
            event::DisableMouseCapture,
            event::DisableBracketedPaste,
            terminal::LeaveAlternateScreen,
            crossterm::cursor::Show
        );
        let _ = terminal::disable_raw_mode();
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        Self::leave();
    }
}

fn spawn_input(
    tx: mpsc::UnboundedSender<crossterm::event::Event>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        while !stop.load(std::sync::atomic::Ordering::Relaxed) {
            match crossterm::event::poll(Duration::from_millis(50)) {
                Ok(true) => match crossterm::event::read() {
                    Ok(event) => {
                        if tx.send(event).is_err() {
                            return;
                        }
                    }
                    Err(_) => return,
                },
                Ok(false) => {}
                Err(_) => return,
            }
        }
    })
}

/// Runs the full-screen app until it quits; returns the exit code and
/// whether the thread has a checkpoint (for the resume hint).
///
/// # Errors
///
/// Terminal errors.
pub async fn run_terminal(runtime: &mut Runtime<'_>) -> std::io::Result<(i32, bool)> {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    let guard = TerminalGuard::enter()?;
    let mut terminal = Terminal::new(ratatui::backend::CrosstermBackend::new(std::io::stdout()))?;
    terminal.clear()?;
    let (tx, mut rx) = mpsc::unbounded_channel();
    let stop = Arc::new(AtomicBool::new(false));
    let mut reader = Some(spawn_input(tx.clone(), Arc::clone(&stop)));
    let mut tick = tokio::time::interval(Duration::from_millis(100));
    let start = runtime.app.start();
    runtime.apply(start).await;
    loop {
        runtime.app.tick(Instant::now());
        let due = runtime.due_effects();
        if !due.is_empty() {
            runtime.apply(due).await;
        }
        runtime.drain_hook_notices();
        for text in runtime.clipboard.drain(..) {
            copy_osc52(&text);
        }
        if let Some(text) = runtime.editor_request.take() {
            stop.store(true, Ordering::Relaxed);
            if let Some(handle) = reader.take() {
                let _ = handle.join();
            }
            TerminalGuard::leave();
            let edited = edit_externally(&text, runtime.app.config.editor.as_deref());
            let _ = TerminalGuard::enter()?;
            terminal.clear()?;
            stop.store(false, Ordering::Relaxed);
            reader = Some(spawn_input(tx.clone(), Arc::clone(&stop)));
            // Python's `_on_terminal_resume`: the editor may have set its own title.
            if let Some(title) = &mut runtime.title {
                title.invalidate();
            }
            let effects = runtime.app.on_background(Background::EditorClosed(edited));
            runtime.apply(effects).await;
        }
        if runtime.bells > 0 {
            runtime.bells = 0;
            let _ = write!(std::io::stdout(), "\x07");
        }
        if runtime.app.exit.is_some() {
            break;
        }
        runtime.draw(&mut terminal)?;
        let turn_active = runtime.turn.is_some();
        let reload_active = runtime.reload.is_some();
        let shell_active =
            runtime.shell.is_some() || runtime.goal.is_some() || runtime.side_tasks > 0;
        tokio::select! {
            event = rx.recv() => {
                match event {
                    Some(event) => runtime.on_event(event).await,
                    None => break,
                }
            }
            item = async {
                match runtime.turn.as_mut() {
                    Some(turn) => turn.next().await,
                    None => std::future::pending().await,
                }
            }, if turn_active => runtime.on_turn_item(item).await,
            outcome = async {
                match runtime.reload.as_mut() {
                    Some((_, task)) => task.await,
                    None => std::future::pending().await,
                }
            }, if reload_active => {
                if let Some((restart, _)) = runtime.reload.take() {
                    runtime.reload = Some((restart, Box::pin(async move { outcome })));
                    runtime.finish_reload().await;
                }
            }
            result = runtime.shell_rx.recv(), if shell_active => {
                if let Some(result) = result {
                    runtime.on_shell_result(result).await;
                }
            }
            _ = tick.tick() => {}
        }
    }
    stop.store(true, Ordering::Relaxed);
    if let Some(handle) = reader.take() {
        let _ = handle.join();
    }
    runtime.turn = None;
    if let Some(task) = runtime.goal.take() {
        task.abort();
    }
    if let Some(task) = runtime.shell.take() {
        task.abort();
    }
    drop(terminal);
    drop(guard);
    let has_checkpoint = runtime.thread_has_checkpoint().await;
    Ok((runtime.app.exit.unwrap_or(0), has_checkpoint))
}

/// Python's `_resolve_threads_resume_target`: the thread and its owning
/// agent, or the message to mount.
fn resolve_resume_target(
    db: &std::path::Path,
    requested: Option<String>,
    previous: Option<String>,
    current: &str,
    agent: &str,
) -> Result<(String, String), String> {
    use crate::threads::{
        find_similar_threads, most_recent_thread_excluding, thread_agent, thread_exists,
    };
    if let Some(id) = requested {
        if thread_exists(db, &id) {
            return match thread_agent(db, &id) {
                Some(owner) if !owner.is_empty() => Ok((id, owner)),
                _ => Err(format!(
                    "Could not verify which agent owns thread '{id}', so it was not resumed."
                )),
            };
        }
        let mut hint = format!("Thread '{id}' not found.");
        let similar = find_similar_threads(db, &id, 3);
        if !similar.is_empty() {
            hint.push_str(&format!(" Did you mean: {}?", similar.join(", ")));
        }
        return Err(hint);
    }
    if let Some(previous) = previous.filter(|p| thread_exists(db, p))
        && let Some(owner) = thread_agent(db, &previous).filter(|o| !o.is_empty())
    {
        return Ok((previous, owner));
    }
    match most_recent_thread_excluding(db, agent, current) {
        Some(candidate) => Ok((candidate, agent.to_owned())),
        None => Err(format!("No previous threads for '{agent}' to resume.")),
    }
}

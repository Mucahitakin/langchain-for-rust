//! The full-screen interactive app, Python's Textual `DeepAgentsApp`, drawn
//! with ratatui and crossterm.
//!
//! [`app`] is the state machine (keys and background results in, effects
//! out), [`view`] draws it, [`runtime`] runs the effects against the agent
//! and the terminal. The pieces it needs are ported module by module:
//! [`commands`] (the slash command registry and `/help`), [`input`] (the
//! prompt editor with `!`, `!!` and `/` modes), [`history`]
//! (`history.jsonl`), [`tool_display`] (tool headers and outputs),
//! [`files`] (file previews, diffs, `.env` redaction), [`diff`] (Python's
//! `difflib`), [`markdown`], [`pickers`] (`/threads`, `/model`), [`text`],
//! [`theme`] and [`glyphs`].
//!
//! Not ported: Auto approval mode and its classifier (the approval mode
//! cycles Manual and YOLO), the subagent panel, the debug console, prompt
//! search, `@` file mentions, MCP, plugins, extensions, goals, rubrics,
//! skills management, themes, updates, LangSmith links, and the commands
//! built on them, which answer that they are not available.

pub mod app;
pub mod approval_state;
pub mod ask_user;
pub mod commands;
pub mod cost_breakdown;
pub mod debug_buffer;
pub mod diff;
pub mod file_complete;
pub mod files;
pub mod glyphs;
pub mod history;
pub mod input;
pub mod markdown;
pub mod mentions;
pub mod pickers;
pub mod prompt_search;
pub mod runtime;
pub mod subagent_panel;
pub mod terminal_title;
pub mod text;
pub mod theme;
pub mod tool_display;
pub mod update_cmd;
pub mod url_safety;
pub mod view;

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use crate::env::Env;
use crate::tui::app::{App, AppConfig};
use crate::tui::history::History;
use crate::tui::runtime::{Host, Runtime};

/// Python's `HistoryManager` default size.
pub const HISTORY_MAX_ENTRIES: usize = 100;

/// What `dcode` starts the app with.
pub struct Launch<'a> {
    /// Agent, thread settings, model switching, databases.
    pub host: Host<'a>,
    /// The environment, for the `DEEPAGENTS_CODE_*` display switches.
    pub env: &'a Env,
    /// Model provider.
    pub provider: String,
    /// Model name.
    pub model: String,
    /// Context window.
    pub context_limit: Option<u64>,
    /// Working directory.
    pub cwd: PathBuf,
    /// The thread.
    pub thread_id: String,
    /// `-r`: the thread exists.
    pub resumed: bool,
    /// The agent's directory.
    pub agent_dir: Option<PathBuf>,
    /// Glyphs of the command line.
    pub glyphs: crate::glyphs::Glyphs,
    /// `--yolo`.
    pub yolo: bool,
    /// `-m`.
    pub initial_prompt: Option<String>,
    /// `--goal`.
    pub initial_goal: Option<String>,
    /// `--skill`, normalized.
    pub initial_skill: Option<String>,
    /// The update check of the session; `None` skips it.
    pub updater: Option<crate::update::Updater>,
    /// `[models].default`.
    pub default_model: Option<String>,
    /// `history.jsonl`.
    pub history_file: Option<PathBuf>,
    /// `dcode` or `deepagents-code`.
    pub prog: String,
    /// The private state directory, for `approval.json`.
    pub state_dir: Option<PathBuf>,
    /// Auto can be selected.
    pub auto_eligible: bool,
    /// The resolved `startup.mode` is Auto.
    pub start_auto: bool,
    /// `startup.yolo_switcher`.
    pub yolo_switcher: bool,
    /// `goals.auto_accept_criteria`.
    pub goal_auto_accept: bool,
    /// The configured Auto classifier spec.
    pub auto_classifier: Option<String>,
    /// The resolved summary model spec (`""`: the main model), Python's
    /// `summarization_model` app argument.
    pub summarization_model: Option<String>,
    /// `[models].summarization_default`.
    pub summarization_default: Option<String>,
    /// The installed release's age when the installation is stale.
    pub stale_install_days: Option<i64>,
    /// `--sandbox` provider.
    pub sandbox: Option<String>,
    /// The MCP servers of the session.
    pub mcp_servers: Vec<crate::mcp::tools::McpServerInfo>,
    /// `--no-mcp`.
    pub mcp_disabled: bool,
    /// `DEEPAGENTS_CODE_OFFLINE`.
    pub offline: bool,
    /// Python's `[ui]` display preferences: `show_scrollbar`,
    /// `show_message_timestamps` and `show_diff_line_numbers`.
    pub display: DisplayPrefs,
    /// Python's `warnings.session_cost_threshold_usd`.
    pub session_cost_threshold_usd: f64,
    /// Python's `warnings.cold_cache_min_delta_usd`.
    pub cold_cache_threshold_usd: f64,
    /// The theme preference and the registry it names.
    pub theme: (String, crate::configuration::ThemeRegistry),
    /// The profile directory holding the agents.
    pub agents_root: Option<PathBuf>,
    /// Why the launch resume was refused.
    pub resume_blocked: Option<String>,
    /// A launch toast.
    pub launch_notice: Option<String>,
    /// `[terminal].tab_title`, Python's `load_terminal_tab_title`.
    pub tab_title: String,
    /// Missing optional tools, as actionable notices.
    pub startup_notifications: Vec<crate::notifications::PendingNotification>,
    /// The managed ripgrep install's toasts.
    pub tool_toasts: Vec<crate::optional_tools::ToolToast>,
    /// `config.toml` for display.
    pub config_display: String,
    /// The first agent has `web_search`.
    pub has_tavily: bool,
}

/// Python's `is_env_truthy`.
/// Python's `is_env_truthy`.
pub(crate) fn truthy(env: &Env, name: &str) -> bool {
    env.get(name)
        .is_some_and(|v| matches!(v.trim().to_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

/// Python's `newline_shortcut`.
fn newline_shortcut(env: &Env) -> String {
    if truthy(env, "DEEPAGENTS_CODE_KITTY_KEYBOARD")
        || crossterm::terminal::supports_keyboard_enhancement().unwrap_or(false)
    {
        return "Shift+Enter".into();
    }
    if cfg!(target_os = "macos") {
        return "Option+Enter".into();
    }
    "Ctrl+J".into()
}

/// The settings of the app from a launch.
pub fn app_config(launch: &Launch<'_>) -> AppConfig {
    let env = launch.env;
    AppConfig {
        version: crate::VERSION.into(),
        sdk_version: crate::VERSION.into(),
        provider: launch.provider.clone(),
        model: launch.model.clone(),
        context_limit: launch.context_limit,
        cwd: launch.cwd.clone(),
        home: env.home(),
        branch: crate::cli::git_branch(&launch.cwd),
        thread_id: launch.thread_id.clone(),
        assistant_id: launch.host.assistant_id.clone(),
        agent_dir: launch.agent_dir.clone(),
        glyphs: glyphs::TuiGlyphs::from_glyphs(&launch.glyphs),
        show_model: truthy(env, "DEEPAGENTS_CODE_SPLASH_SHOW_MODEL"),
        show_cwd: truthy(env, "DEEPAGENTS_CODE_SPLASH_SHOW_CWD"),
        debug: truthy(env, "DEEPAGENTS_CODE_DEBUG"),
        experimental: truthy(env, "DEEPAGENTS_CODE_EXPERIMENTAL"),
        hide_version: truthy(env, "DEEPAGENTS_CODE_HIDE_SPLASH_VERSION"),
        hide_cwd: truthy(env, "DEEPAGENTS_CODE_HIDE_CWD"),
        hide_branch: truthy(env, "DEEPAGENTS_CODE_HIDE_GIT_BRANCH"),
        newline_shortcut: newline_shortcut(env),
        editor: env
            .get("VISUAL")
            .or_else(|| env.get("EDITOR"))
            .filter(|e| !e.trim().is_empty())
            .map(str::to_owned),
        yolo: launch.yolo,
        initial_prompt: launch.initial_prompt.clone(),
        default_model: launch.default_model.clone(),
        resumed: launch.resumed,
        initial_goal: launch.initial_goal.clone(),
        initial_skill: launch.initial_skill.clone(),
        approval_state: launch.state_dir.as_deref().map(approval_state::approval_state_path),
        auto_eligible: launch.auto_eligible,
        start_auto: launch.start_auto,
        yolo_switcher: launch.yolo_switcher,
        goal_auto_accept: launch.goal_auto_accept,
        auto_classifier: launch.auto_classifier.clone(),
        summarization_model: launch.summarization_model.clone(),
        summarization_default: launch.summarization_default.clone(),
        show_header: truthy(env, "DEEPAGENTS_CODE_SHOW_HEADER"),
        stale_install_days: launch.stale_install_days,
        sandbox: launch.sandbox.clone(),
        auto_classifier_env_override: env.get("DEEPAGENTS_CODE_AUTO_CLASSIFIER_MODEL").is_some(),
        mcp_servers: launch.mcp_servers.clone(),
        mcp_disabled: launch.mcp_disabled,
        offline: launch.offline,
        display: launch.display.clone(),
        session_cost_threshold_usd: launch.session_cost_threshold_usd,
        cold_cache_threshold_usd: launch.cold_cache_threshold_usd,
        theme: launch.theme.0.clone(),
        agents_root: launch.agents_root.clone(),
        prog: launch.prog.clone(),
        resume_blocked: launch.resume_blocked.clone(),
        launch_notice: launch.launch_notice.clone(),
        startup_notifications: launch.startup_notifications.clone(),
        tool_toasts: launch.tool_toasts.clone(),
        config_display: launch.config_display.clone(),
        has_tavily: launch.has_tavily,
        debug_notifications: env
            .get("DEEPAGENTS_CODE_DEBUG_NOTIFICATIONS")
            .is_some_and(|v| !v.is_empty()),
        themes: launch.theme.1.clone(),
        term_program: env
            .get("TERM_PROGRAM")
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_owned),
        terminal_default: terminal_default(env, &launch.theme.1),
    }
}

/// Python's `_load_terminal_default`: `[ui.terminal_themes][TERM_PROGRAM]`
/// (managed over `config.toml`) resolved against the registry.
fn terminal_default(env: &Env, registry: &crate::configuration::ThemeRegistry) -> Option<String> {
    let term = env.get("TERM_PROGRAM").map(str::trim).filter(|t| !t.is_empty())?;
    let home = env.home()?;
    let path = home.join(".deepagents").join("config.toml");
    let table = crate::configuration::load_config_table(&path);
    let ui = table.get("ui")?;
    crate::configuration::resolve_terminal_mapping(ui, term, registry)
}

/// Python's `_load_theme_preference` with the registry: the resolved
/// `display.theme`, or the default theme.
pub(crate) async fn theme_preference(
    env: &Env,
    cwd: &std::path::Path,
    paths: &crate::paths::Paths,
) -> (String, crate::configuration::ThemeRegistry) {
    use crate::configuration::{
        ConfigSources, Resolver, TomlSnapshot, load_config_table, load_managed_snapshot,
    };
    let sources = ConfigSources {
        managed: load_managed_snapshot().await,
        user: TomlSnapshot::from_table("config.toml", load_config_table(&paths.config_file())),
        env,
        cli: None,
        cwd: cwd.to_path_buf(),
        state_dir: Some(paths.state_dir()),
    };
    let resolver = Resolver::new(sources);
    let registry = resolver.themes().clone();
    let name = crate::configuration::get_option("display.theme")
        .and_then(|option| match resolver.get(option).value {
            crate::configuration::PyValue::Str(name) => Some(name),
            _ => None,
        })
        .filter(|name| registry.entries().iter().any(|(key, _)| key == name))
        .unwrap_or_else(|| crate::configuration::DEFAULT_THEME.to_owned());
    (name, registry)
}

/// Runs the app in the terminal until it quits, then prints Python's
/// resume hint. Returns the exit code.
pub async fn run(launch: Launch<'_>) -> i32 {
    debug_buffer::install();
    let config = app_config(&launch);
    if let Some((_, entry)) = config.themes.entries().iter().find(|(key, _)| *key == config.theme) {
        theme::set_palette(theme::Palette::of(entry));
    }
    let history = History::new(launch.history_file.clone(), HISTORY_MAX_ENTRIES);
    let prog = launch.prog.clone();
    let launch_updater = launch.updater;
    let app = App::new(config, history, Instant::now());
    let mut runtime = Runtime::new(app, launch.host);
    let mut title = terminal_title::TerminalTitle::new(&launch.tab_title, &prog);
    title.start(launch.env);
    runtime.title = Some(title);
    let result = runtime::run_terminal(&mut runtime).await;
    // Python's exit banner reads the in-session check's `_update_available`.
    let latest = runtime.app.update_available.clone();
    runtime.end_session().await;
    if let Some(title) = &mut runtime.title {
        title.restore();
    }
    let (code, has_checkpoint) = match result {
        Ok(result) => result,
        Err(error) => {
            eprintln!("Error: {error}");
            return 1;
        }
    };
    let mut stdout = std::io::stdout();
    if has_checkpoint {
        let _ = writeln!(stdout, "\n\x1b[2mResume this thread with:\x1b[0m");
        let _ = writeln!(stdout, "\x1b[36m{prog} -r {}\x1b[0m", runtime.app.thread_id);
    }
    if let (Some(updater), Some(latest)) = (&launch_updater, latest) {
        let mut io = crate::stream::Io {
            stdout: Box::new(std::io::stdout()),
            stderr: Box::new(std::io::stderr()),
            quiet: false,
        };
        crate::update::print_exit_update_banner(updater, &mut io, &latest);
    }
    code
}

/// What `dcode`'s interactive mode passes to `Cli::run_tui`.
pub struct CliLaunch<'a> {
    /// Parsed arguments.
    pub args: &'a crate::args::Args,
    /// Profile paths.
    pub paths: &'a crate::paths::Paths,
    /// `config.toml`.
    pub config: &'a crate::config::Config,
    /// Glyphs.
    pub glyphs: &'a crate::glyphs::Glyphs,
    /// `--yolo`.
    pub yolo: bool,
    /// `--sandbox`.
    pub sandbox: Option<&'a crate::sandbox::Sandbox>,
    /// MCP tools, hooks and launch settings.
    pub extras: &'a crate::cli::LaunchExtras,
}

impl crate::cli::Cli {
    /// The interactive mode in a terminal: the full-screen app.
    pub(crate) async fn run_tui(
        &self,
        launch: CliLaunch<'_>,
        choice: crate::model::ModelChoice,
        assistant_id: String,
        checkpointer: std::sync::Arc<dyn langgraph::CheckpointSaver>,
    ) -> i32 {
        use std::sync::Arc;
        let CliLaunch { args, paths, config, glyphs, yolo, sandbox, extras } = launch;
        // Python's `owned_saver_class`: writes to a thread another client
        // reserved are refused.
        let checkpointer: Arc<dyn langgraph::CheckpointSaver> =
            Arc::new(crate::thread_ownership::OwnedSaver::new(checkpointer, paths.sessions_file()));
        // Python's `_assistant_id`, changed by `/agents`.
        let live_agent: std::sync::Mutex<String> = std::sync::Mutex::new(assistant_id.clone());
        let agent_now =
            || live_agent.lock().map(|a| a.clone()).unwrap_or_else(|_| assistant_id.clone());
        // The session's working directory, changed by a thread's cwd switch.
        let live_cwd: std::sync::Mutex<std::path::PathBuf> =
            std::sync::Mutex::new(self.cwd.clone());
        let cwd_now = || live_cwd.lock().map(|c| c.clone()).unwrap_or_else(|_| self.cwd.clone());
        // The environment and `config.toml` `/reload` refreshes, Python's
        // `settings` and the shared config resolver.
        // Python's `_ensure_managed_ripgrep` and
        // `_check_optional_tools_background`: the managed `rg` before the
        // first agent is built, so its tools find it on `PATH`.
        let (tools_env, startup_notifications, tool_toasts) = {
            let managed = crate::configuration::load_managed_snapshot().await;
            let user = crate::configuration::load_config_table(&paths.config_file());
            let has_tavily =
                self.env.resolve("TAVILY_API_KEY").is_some_and(|k| !k.trim().is_empty());
            let (env, missing, toasts) = crate::optional_tools::check_for_tui(
                paths,
                &self.env,
                &user,
                &managed.data,
                has_tavily,
            )
            .await;
            let mut tools: Vec<String> = missing;
            // Python's `_inject_debug_notifications`.
            if env.get("DEEPAGENTS_CODE_DEBUG_NOTIFICATIONS").is_some_and(|v| !v.is_empty()) {
                for tool in ["ripgrep", "tavily"] {
                    if !tools.iter().any(|t| t == tool) {
                        tools.push(tool.to_owned());
                    }
                }
            }
            let notices: Vec<_> = tools
                .iter()
                .map(|tool| crate::notifications::build_missing_tool_notification(tool, &env))
                .collect();
            (env, notices, toasts)
        };
        let live_env: std::sync::Mutex<(crate::env::Env, crate::config::Config)> =
            std::sync::Mutex::new((tools_env, config.clone()));
        let env_now = || live_env.lock().map(|l| l.0.clone()).unwrap_or_else(|_| self.env.clone());
        let config_now = || live_env.lock().map(|l| l.1.clone()).unwrap_or_else(|_| config.clone());
        // The managed policy snapshot of the shared resolver, refreshed by
        // `/reload`, so each agent build resolves `memory.auto_save` afresh
        // as Python's server does on each graph build.
        let live_managed =
            std::sync::Mutex::new(crate::configuration::load_managed_snapshot().await);
        let memory_auto_save_now = |env: &crate::env::Env, cwd: &std::path::Path| {
            let managed = live_managed.lock().map(|m| m.clone()).ok();
            managed
                .is_none_or(|managed| crate::cli::memory_auto_save_with(managed, paths, env, cwd))
        };
        // The MCP tools the agent is built with; `/reload` and `/restart`
        // re-read them (Python respawns the server, which reloads MCP).
        let live_mcp: std::sync::Mutex<crate::mcp::LoadedMcp> =
            std::sync::Mutex::new(extras.mcp.clone());
        // Python switches modes through the run context and the Store the
        // agent's approval middleware reads after every model call.
        let live = crate::approvals::control::LiveApproval::new(self.env.clone(), config.clone());
        let live_ref = &live;
        // The grader settings of `/rubric model` and `/rubric
        // max-iterations`, Python's `_rubric_model` and
        // `_rubric_max_iterations` (applied by respawning the server).
        type Grader =
            (Option<(crate::model::ModelChoice, Arc<dyn langchain::ChatModel>)>, Option<u32>);
        let grader: std::sync::Mutex<Grader> = std::sync::Mutex::new((None, None));
        // The classifier the agent reviews with (Python's
        // `_auto_classifier_model`; the inherit sentinel is `None`).
        let classifier: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        // Python keeps `--model-params` as the session override
        // (`_model_params_override`) layered over the configured params.
        let cli_params: crate::reasoning_effort::Params = args
            .main
            .text("model_params")
            .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok())
            .and_then(|value| value.as_object().cloned())
            .unwrap_or_default();
        let base_choice = if cli_params.is_empty() {
            choice.clone()
        } else {
            match crate::model::resolve_model(&choice.spec(), &self.env, config) {
                Ok(mut base) => {
                    base.profile_overrides.clone_from(&choice.profile_overrides);
                    base.cli_max_retries = choice.cli_max_retries;
                    base
                }
                Err(_) => choice.clone(),
            }
        };
        let current = std::sync::Mutex::new(base_choice.clone());
        // Python's `BtwOperation`, shared by every agent this session builds.
        let btw = crate::btw::BtwOperation::new(
            Some(paths.sessions_file()),
            args.main.int("max_retries").and_then(|r| u32::try_from(r).ok()),
        );
        // Python's `attach_offload_operation` target and
        // `_summarization_model_override`, shared by every agent this
        // session builds.
        let offload_slot: crate::offload_operation::OffloadSlot = Arc::default();
        let summary_choice: crate::summarization::SummaryOverride = Arc::new(
            std::sync::Mutex::new(extras.settings.summarization_model.clone().map(|spec| {
                if spec.is_empty() {
                    crate::summarization::INHERIT_SUMMARIZATION_MODEL.to_owned()
                } else {
                    spec
                }
            })),
        );
        // Python's `_model_params_override` (the `/effort` session params),
        // seeded from the saved `[effort.by_model]` preference.
        let session_params: std::sync::Mutex<crate::reasoning_effort::Params> =
            std::sync::Mutex::new(cli_params.clone());
        let build = |choice: &crate::model::ModelChoice| -> Result<runtime::SwitchedModel, String> {
            let env = env_now();
            let current_config = config_now();
            let cli = crate::cli::Cli { env: env.clone(), cwd: cwd_now(), ..self.clone() };
            let mut options = cli.agent_options(choice, &agent_now(), paths, cwd_now())?;
            extras.apply(&mut options);
            // Python's `_model_params_override`: the session params the
            // model runs with, recorded as the runtime overrides.
            if let Some(state) = &mut options.model_state {
                state.overrides = session_params.lock().map(|s| s.clone()).unwrap_or_default();
            }
            options.memory_auto_save = memory_auto_save_now(&env, &options.cwd);
            if let Ok(mcp) = live_mcp.lock() {
                options.mcp_tools = mcp.tools.iter().filter(|t| !t.skill_only()).cloned().collect();
                options.skill_tools =
                    mcp.tools.iter().filter(|t| t.skill_only()).cloned().collect();
            }
            options.mcp_tool_timeout =
                crate::mcp::config::resolve_mcp_tool_timeout(&env, &current_config.document);
            options.mcp_provider_tool_search =
                crate::mcp::provider_tool_search_enabled(&env, &current_config.document);
            if let Ok(mut classifier) = classifier.lock() {
                classifier.clone_from(&options.auto_classifier_model);
            }
            if let Ok(grader) = grader.lock() {
                options.rubric_model = grader.0.as_ref().map(|(_, model)| Arc::clone(model));
                options.rubric_max_iterations = grader.1;
            }
            options.store = Some(live_ref.store());
            options.sandbox = sandbox.map(|s| {
                (Arc::clone(&s.backend), crate::cli::sandbox_working_dir(config, &s.provider))
            });
            options.checkpointer = Some(Arc::clone(&checkpointer));
            options.btw = Some(btw.clone());
            options.offload = Some(Arc::clone(&offload_slot));
            options.summarization_override = Some(Arc::clone(&summary_choice));
            let context_limit = crate::model::context_limit(options.model.as_ref());
            Ok(runtime::SwitchedModel {
                agent: crate::agent::create_cli_agent(&options)?,
                provider: choice.provider.clone(),
                model: choice.model_name.clone(),
                context_limit,
                goal_agents: goal_agents(&options).ok(),
            })
        };
        // Python's `_restore_effort_override`: the configured choice with the
        // session params (and the saved effort when they set none).
        let restore_effort = |base: &crate::model::ModelChoice| -> crate::model::ModelChoice {
            let session = session_params.lock().map(|s| s.clone()).unwrap_or_default();
            let mut effective = base.clone();
            effective.params.extend(session.clone());
            let profile = (self.model_factory)(&effective).ok().and_then(|m| m.profile());
            if let Some(restored) = crate::reasoning_effort::restored_effort_params(
                &paths.config_file(),
                &base.spec(),
                profile.as_ref(),
                &session,
                &effective.params,
            ) {
                effective = base.clone();
                effective.params.extend(restored.clone());
                if let Ok(mut session) = session_params.lock() {
                    *session = restored;
                }
            }
            effective
        };
        let first = match build(&restore_effort(&base_choice)) {
            Ok(first) => first,
            Err(message) => {
                eprintln!("{message}");
                return 1;
            }
        };
        let switch = |spec: &str| -> Result<runtime::SwitchedModel, String> {
            let mut choice = crate::model::resolve_model(spec, &env_now(), &config_now())?;
            // Python passes `cli_max_retries` to the switched model.
            choice.cli_max_retries =
                args.main.int("max_retries").and_then(|r| u32::try_from(r).ok());
            if let Ok(mut session) = session_params.lock() {
                session.clear();
            }
            let switched = build(&restore_effort(&choice))?;
            if let Ok(mut current) = current.lock() {
                *current = choice;
            }
            Ok(switched)
        };
        let with_session = |choice: &crate::model::ModelChoice| {
            let mut choice = choice.clone();
            if let Ok(session) = session_params.lock() {
                choice.params.extend(session.clone());
            }
            choice
        };
        // Python's `_discovered_skills` names, refreshed by `/reload`.
        let discover_skill_names = |env: &crate::env::Env,
                                    config: &crate::config::Config|
         -> std::collections::BTreeSet<String> {
            let project_root = crate::paths::find_project_root(&cwd_now());
            let plugins = crate::skills::plugin_skill_state(paths, env, &cwd_now());
            let (skills, _) = crate::skills::invocation::discover_skills_and_roots(
                paths,
                config,
                env,
                &cwd_now(),
                &agent_now(),
                project_root.as_deref(),
                &plugins,
            );
            skills.into_iter().map(|skill| skill.name).collect()
        };
        let skill_names = std::sync::Mutex::new(discover_skill_names(&self.env, config));
        // Python's `_plugin_fingerprints` (`None` until the first `/reload`).
        let plugin_fingerprints: std::sync::Mutex<Option<crate::reload::PluginFingerprints>> =
            std::sync::Mutex::new(None);
        // Python's `_session_plugin_ids`: the plugins the agent was built with.
        let session_plugin_ids: std::sync::Mutex<std::collections::BTreeSet<String>> = {
            let cwd = cwd_now();
            let ctx = crate::skills::plugins::PluginContext { paths, env: &self.env, cwd: &cwd };
            std::sync::Mutex::new(
                crate::skills::plugins::discovery::discover_plugins(&ctx)
                    .plugins
                    .into_iter()
                    .map(|p| p.plugin_id)
                    .collect(),
            )
        };
        // `/reload` and `/restart`: Python's `reload_from_environment`, skill
        // and plugin re-discovery, the hooks reload and the server respawn
        // (here: MCP re-read with the launch trust and the agent rebuilt).
        let reload = |restart: bool| -> futures::future::BoxFuture<'_, runtime::ReloadOutcome> {
            let (live_env, live_mcp, current) = (&live_env, &live_mcp, &current);
            let live_managed = &live_managed;
            let (skill_names, plugin_fingerprints) = (&skill_names, &plugin_fingerprints);
            let session_plugin_ids = &session_plugin_ids;
            let (env_now, config_now, build) = (&env_now, &config_now, &build);
            let (discover_skill_names, with_session) = (&discover_skill_names, &with_session);
            let cwd = cwd_now();
            Box::pin(async move {
                use crate::reload as rl;
                let mut outcome = runtime::ReloadOutcome::default();
                let (old_env, old_config) = (env_now(), config_now());
                let cli_shell = args.main.text("shell_allow_list");
                let previous = rl::reload_values(
                    &old_env,
                    &old_config,
                    &cwd,
                    cli_shell,
                    &rl::ReloadValues::default(),
                );
                let (env, new_config) =
                    crate::cli::Cli { env: old_env, cwd: cwd.clone(), ..self.clone() }
                        .reloaded_environment(paths);
                if let Some(error) = rl::managed_policy_error(&env, &cwd).await {
                    outcome.report.blocked =
                        Some(format!("{}{error}", rl::MANAGED_RELOAD_BLOCKED_PREFIX));
                    return outcome;
                }
                let refreshed = rl::reload_values(&env, &new_config, &cwd, cli_shell, &previous);
                outcome.report.changes = rl::format_reload_changes(&previous, &refreshed);
                if let Ok(mut live) = live_env.lock() {
                    *live = (env.clone(), new_config.clone());
                }
                let managed = crate::configuration::load_managed_snapshot().await;
                if let Ok(mut live) = live_managed.lock() {
                    *live = managed;
                }
                // Python's `clear_caches`: the model resolves again against
                // the refreshed environment (its API key included).
                if let Ok(mut current) = current.lock()
                    && let Ok(mut fresh) =
                        crate::model::resolve_model(&current.spec(), &env, &new_config)
                {
                    fresh.profile_overrides.clone_from(&current.profile_overrides);
                    fresh.cli_max_retries = current.cli_max_retries;
                    *current = fresh;
                }
                if !restart {
                    let (name, registry) = theme_preference(&env, &cwd, paths).await;
                    outcome.report.themes = Some((registry, name));
                    let names = discover_skill_names(&env, &new_config);
                    let old = skill_names
                        .lock()
                        .map(|mut old| std::mem::replace(&mut *old, names.clone()))
                        .unwrap_or_default();
                    outcome.report.skills = Some((
                        names.difference(&old).cloned().collect(),
                        old.difference(&names).cloned().collect(),
                    ));
                    let ctx = crate::skills::plugins::PluginContext { paths, env: &env, cwd: &cwd };
                    let result = crate::skills::plugins::discovery::discover_plugins(&ctx);
                    extras.hooks.reload(&cwd, paths, &env, Some(&result));
                    let fingerprints = rl::fingerprint_plugins(&result.plugins);
                    if let Ok(mut ids) = session_plugin_ids.lock() {
                        *ids = result.plugins.iter().map(|p| p.plugin_id.clone()).collect();
                    }
                    let old_fingerprints = plugin_fingerprints
                        .lock()
                        .ok()
                        .and_then(|mut slot| slot.replace(fingerprints.clone()));
                    let project_dir = crate::paths::find_project_root(&cwd);
                    let mcp_count: usize = crate::skills::plugins::adapters::plugin_mcp_configs(
                        &result.plugins,
                        project_dir.as_deref(),
                        &cwd,
                    )
                    .iter()
                    .filter_map(|layer| layer.get("mcpServers").and_then(|s| s.as_object()))
                    .map(serde_json::Map::len)
                    .sum();
                    outcome.report.plugin_report = Some(rl::plugin_report(
                        &result,
                        old_fingerprints.as_ref(),
                        &fingerprints,
                        &names,
                        mcp_count,
                        crate::cli::glyph_separator(glyphs),
                    ));
                }
                // The respawn: MCP re-read, then the agent rebuilt.
                outcome.report.mcp_disabled = args.main.flag("no_mcp");
                let cli = crate::cli::Cli { env: env.clone(), cwd: cwd.clone(), ..self.clone() };
                match cli.load_mcp(args, paths, &new_config, extras.mcp_trust).await {
                    Ok(mcp) => {
                        outcome.report.mcp_servers = Some(mcp.server_infos.clone());
                        let old: Option<crate::mcp::LoadedMcp> =
                            live_mcp.lock().ok().map(|mut live| std::mem::replace(&mut *live, mcp));
                        if let Some(old) = old {
                            old.sessions.cleanup().await;
                        }
                    }
                    Err(error) => outcome.report.mcp_error = Some(error),
                }
                let base: Result<crate::model::ModelChoice, String> =
                    current.lock().map(|c| c.clone()).map_err(|e| e.to_string());
                let rebuilt = base.and_then(|base| build(&with_session(&base)));
                outcome.report.restarted = Some(rebuilt.as_ref().map(|_| ()).map_err(Clone::clone));
                outcome.switched = rebuilt.ok();
                outcome
            })
        };
        let effort_context = || -> Result<runtime::EffortContext, String> {
            let base = current.lock().map(|c| c.clone()).map_err(|e| e.to_string())?;
            let choice = with_session(&base);
            let profile = (self.model_factory)(&choice)?.profile();
            let session = session_params.lock().map(|s| s.clone()).unwrap_or_default();
            Ok(runtime::EffortContext {
                spec: choice.spec(),
                profile,
                session,
                effective: choice.params,
            })
        };
        // The live prompt-cache settings: Python resolves
        // `warnings.cache_prompt`, `history.idle_compaction_tokens`,
        // `warnings.trusted_cache_endpoints`, the debug flag and the
        // `cold-cache` suppression on every check.
        let cold_cache_settings = || -> crate::tui::app::CacheSettings {
            use crate::configuration::{
                ConfigSources, PyValue, TomlSnapshot, load_config_table, resolve_option_value,
            };
            let env = env_now();
            let Ok(managed) = live_managed.lock().map(|m| m.clone()) else {
                return crate::tui::app::CacheSettings::default();
            };
            let user = load_config_table(&paths.config_file());
            let sources = ConfigSources {
                managed: managed.clone(),
                user: TomlSnapshot::from_table("config.toml", user.clone()),
                env: &env,
                cli: None,
                cwd: cwd_now(),
                state_dir: Some(paths.state_dir()),
            };
            let value = |key: &str| resolve_option_value(&sources, key).map(|(value, _)| value);
            let prompt_mode = match value("warnings.cache_prompt") {
                None => crate::tui::app::cache_prompt_mode(None),
                Some(PyValue::Str(mode)) => crate::tui::app::cache_prompt_mode(Some(&mode)),
                Some(other) => crate::tui::app::cache_prompt_mode(Some(&other.py_repr())),
            };
            let idle_compaction_tokens = match value("history.idle_compaction_tokens") {
                Some(PyValue::Int(tokens)) => tokens,
                _ => 0,
            };
            let trusted = value("warnings.trusted_cache_endpoints").map(|v| v.to_json());
            let trusted_endpoints =
                crate::cold_cache::trusted_cache_endpoints_from_option(trusted.as_ref())
                    .into_iter()
                    .collect();
            // Python's `_cache_timing_policy`: `ModelConfig.load()` and the
            // environment as they are now.
            let endpoint_config = config_now();
            let endpoint_env = env.clone();
            let endpoint_kwargs = crate::tui::app::EndpointKwargs(Arc::new(
                move |provider: &str,
                      model: &str,
                      overrides: &serde_json::Map<String, serde_json::Value>| {
                    crate::model::effective_kwargs(
                        &endpoint_config,
                        &endpoint_env,
                        provider,
                        model,
                        overrides,
                    )
                },
            ));
            crate::tui::app::CacheSettings {
                prompt_mode,
                idle_compaction_tokens,
                trusted_endpoints,
                // Python's `is_env_truthy(DEBUG_COLD_CACHE)`.
                debug: crate::configuration::is_env_truthy(
                    &env,
                    "DEEPAGENTS_CODE_DEBUG_COLD_CACHE",
                ),
                endpoint_kwargs: Some(endpoint_kwargs),
                suppressed: crate::optional_tools::is_warning_suppressed(
                    crate::cold_cache::COLD_CACHE_WARNING_KEY,
                    &user,
                    &managed.data,
                ),
            }
        };
        let set_session_params =
            |params: crate::reasoning_effort::Params| -> Result<runtime::SwitchedModel, String> {
                let base = current.lock().map(|c| c.clone()).map_err(|e| e.to_string())?;
                let mut choice = base;
                choice.params.extend(params.clone());
                // The agent records the new session params as its overrides.
                let previous = session_params
                    .lock()
                    .map(|mut session| std::mem::replace(&mut *session, params))
                    .ok();
                let switched = build(&choice);
                if switched.is_err()
                    && let (Some(previous), Ok(mut session)) = (previous, session_params.lock())
                {
                    *session = previous;
                }
                switched
            };
        // Thread naming and `/btw` fallbacks: the spec, or the conversation
        // model with its session params.
        let side_model = |spec: Option<&str>| -> Result<Arc<dyn langchain::ChatModel>, String> {
            let choice = match spec {
                Some(spec) => crate::model::resolve_model(spec, &env_now(), &config_now())?,
                None => {
                    with_session(&current.lock().map(|c| c.clone()).map_err(|e| e.to_string())?)
                }
            };
            (self.model_factory)(&choice)
        };
        let verdict =
            |key: &'static str| -> futures::future::BoxFuture<'_, runtime::ManagedVerdict> {
                let cwd = cwd_now();
                Box::pin(async move { managed_verdict(&self.env, &cwd, paths, key).await })
            };
        let list_tools = || -> futures::future::BoxFuture<'_, Result<Vec<crate::tools_cmd::ToolEntry>, String>> {
            let (agent, cwd) = (agent_now(), cwd_now());
            Box::pin(async move {
                crate::tools_cmd::collect_built_in_tools_with(
                    paths,
                    &self.env,
                    config,
                    &cwd,
                    &agent,
                    &self.prog,
                    extras.settings.enable_interpreter,
                    extras.settings.fs_tools.clone(),
                )
                .await
            })
        };
        // `/auth`: the live profile and environment.
        let auth_context = || (paths.clone(), config_now(), env_now());
        let plugin_context = || (paths.clone(), env_now(), cwd_now(), config_now());
        let plugin_session_ids =
            || session_plugin_ids.lock().map(|ids| ids.clone()).unwrap_or_default();
        let seed_plugin_fingerprints = |fingerprints: crate::reload::PluginFingerprints| {
            if let Ok(mut slot) = plugin_fingerprints.lock()
                && slot.is_none()
            {
                *slot = Some(fingerprints);
            }
        };
        let auth_set_env = |env: crate::env::Env| {
            if let Ok(mut live) = live_env.lock() {
                live.0 = env;
            }
        };
        let auth_reload = || -> futures::future::BoxFuture<'_, Result<(), Option<String>>> {
            Box::pin(async {
                let cwd = cwd_now();
                let (env, new_config) =
                    crate::cli::Cli { env: env_now(), cwd: cwd.clone(), ..self.clone() }
                        .reloaded_environment(paths);
                if let Some(error) = crate::reload::managed_policy_error(&env, &cwd).await {
                    return Err(Some(format!(
                        "{}{error}",
                        crate::reload::MANAGED_RELOAD_BLOCKED_PREFIX
                    )));
                }
                if let Ok(mut live) = live_env.lock() {
                    *live = (env, new_config);
                }
                Ok(())
            })
        };
        // Python's `webbrowser.open`.
        let open_url = |url: &str| crate::mcp::auth::open_browser(url, &env_now());
        // `/context-doctor`: Python's managed-server branch.
        let context_doctor = || -> futures::future::BoxFuture<'_, runtime::DoctorParts> {
            let (agent, cwd, env, config_now_value) =
                (agent_now(), cwd_now(), env_now(), config_now());
            let choice = current.lock().map(|c| c.clone()).ok();
            Box::pin(async move {
                let mut parts = runtime::DoctorParts::default();
                let cli = crate::cli::Cli { env: env.clone(), cwd: cwd.clone(), ..self.clone() };
                if let Some(choice) = choice
                    && let Ok(mut options) = cli.agent_options(&choice, &agent, paths, cwd.clone())
                {
                    extras.apply(&mut options);
                    options.memory_auto_save = memory_auto_save_now(&env, &cwd);
                    parts.memory_read_only = !options.memory_auto_save;
                    match crate::agent::context_doctor_parts(&options) {
                        Ok((system, memory, sources)) => {
                            parts.system_prompt = Some(system);
                            parts.memory = memory;
                            parts.skill_sources = sources;
                        }
                        Err(error) => tracing::warn!("context doctor: {error}"),
                    }
                }
                let project_root = crate::paths::find_project_root(&cwd);
                let plugins = crate::skills::plugin_skill_state(paths, &env, &cwd);
                parts.skills = crate::skills::invocation::discover_skills_and_roots(
                    paths,
                    &config_now_value,
                    &env,
                    &cwd,
                    &agent,
                    project_root.as_deref(),
                    &plugins,
                )
                .0;
                parts.built_in = crate::tools_cmd::collect_built_in_tool_schemas(
                    paths,
                    &env,
                    &config_now_value,
                    &cwd,
                    &agent,
                    &self.prog,
                    extras.settings.enable_interpreter,
                    extras.settings.fs_tools.clone(),
                )
                .await
                .map_err(|error| tracing::warn!("context doctor tools: {error}"))
                .ok();
                parts
            })
        };
        let set_grader = |spec: Option<&str>,
                          iterations: Option<u32>|
         -> Result<(runtime::SwitchedModel, Option<String>), String> {
            let model = match spec {
                Some(spec) => {
                    let choice = crate::model::resolve_model(spec, &env_now(), &config_now())?;
                    let model = (self.model_factory)(&choice)?;
                    Some((choice, model))
                }
                None => None,
            };
            let display = model.as_ref().map(|(choice, _)| choice.spec());
            let previous = grader
                .lock()
                .map(|mut grader| std::mem::replace(&mut *grader, (model, iterations)))
                .map_err(|_| "The grader settings are unavailable.".to_owned())?;
            let choice = current
                .lock()
                .map(|current| current.clone())
                .map_err(|_| "The model is unavailable.".to_owned())?;
            match build(&choice) {
                Ok(switched) => Ok((switched, display)),
                Err(error) => {
                    if let Ok(mut grader) = grader.lock() {
                        *grader = previous;
                    }
                    Err(error)
                }
            }
        };
        // Python's `_resolve_resume_thread` with `_claim_recent_thread` and
        // `_reserve_thread`: a thread another client holds is not resumed.
        let db = paths.sessions_file();
        let mut resume_blocked: Option<String> = None;
        let mut launch_notice: Option<String> = None;
        let (mut thread_id, mut resumed) = match args.main.text("resume_thread") {
            Some("__MOST_RECENT__") => {
                let candidates = crate::threads::recent_thread_ids(&db, Some(&assistant_id));
                let claimed = candidates.iter().enumerate().find_map(|(skipped, id)| {
                    crate::thread_ownership::try_acquire(id, &db)
                        .ok()
                        .flatten()
                        .map(|_| (skipped, id.clone()))
                });
                match claimed {
                    Some((skipped, id)) => {
                        if skipped > 0 {
                            launch_notice = Some(format!(
                                "Skipped {skipped} thread(s) open elsewhere; resuming {id}."
                            ));
                        }
                        (id, true)
                    }
                    None => {
                        if !candidates.is_empty() {
                            resume_blocked = Some(
                                "All matching previous threads are open elsewhere. Close one \
                                 there to resume."
                                    .into(),
                            );
                        }
                        (crate::cli::generate_thread_id(), false)
                    }
                }
            }
            Some(id) => match crate::thread_ownership::ensure_owned(id, &db) {
                Ok(_) => (id.to_owned(), true),
                Err(message) => {
                    resume_blocked = Some(message);
                    (crate::cli::generate_thread_id(), false)
                }
            },
            None => (crate::cli::generate_thread_id(), false),
        };
        if resumed {
            use crate::configuration::{
                ConfigSources, TomlSnapshot, load_config_table, load_managed_snapshot,
            };
            let sources = ConfigSources {
                managed: load_managed_snapshot().await,
                user: TomlSnapshot::from_table(
                    "config.toml",
                    load_config_table(&paths.config_file()),
                ),
                env: &self.env,
                cli: None,
                cwd: self.cwd.clone(),
                state_dir: Some(paths.state_dir()),
            };
            let policy = crate::resume_policy::resume_cutoff(&sources);
            if let Some(block) =
                crate::resume_policy::thread_resume_block(&db, &thread_id, policy.as_ref())
            {
                if let Some(lease) = crate::thread_ownership::held_lease(&thread_id, &db) {
                    lease.release();
                }
                resume_blocked = Some(block);
                launch_notice = None;
                thread_id = crate::cli::generate_thread_id();
                resumed = false;
            }
        }
        let _ = crate::thread_ownership::ensure_owned(&thread_id, &db);
        let (live_agent_ref, live_cwd_ref) = (&live_agent, &live_cwd);
        let config_for = move |thread: &str| {
            let agent_name = live_agent_ref.lock().map(|a| a.clone()).map_err(|e| e.to_string())?;
            let cwd = live_cwd_ref.lock().map(|c| c.clone()).map_err(|e| e.to_string())?;
            crate::cli::build_stream_config(thread, &agent_name, &cwd, false).map(|config| {
                // Python's `HooksManager.apply_graph_context`: the snapshot id,
                // server events and prompt id the server hooks gate reads.
                let mut context = live_ref.context(thread);
                extras.hooks.apply_graph_context(&mut context);
                config.with_context(context)
            })
        };
        // `/agents`: Python's `get_available_agent_names`, `load_default_agent`
        // and the agent-swap restart (`_restart_server_for_owned_agent_swap`).
        let list_agents = || -> (Vec<String>, Option<String>) {
            (
                paths.available_agent_names(),
                crate::config::Config::load(&paths.config_file()).default_agent,
            )
        };
        // Python's `_thread_resume_block` with the configured cutoff.
        let resume_block = |thread: &str| -> futures::future::BoxFuture<'_, Option<String>> {
            let (thread, env, cwd) = (thread.to_owned(), env_now(), cwd_now());
            Box::pin(async move {
                use crate::configuration::{
                    ConfigSources, TomlSnapshot, load_config_table, load_managed_snapshot,
                };
                let sources = ConfigSources {
                    managed: load_managed_snapshot().await,
                    user: TomlSnapshot::from_table(
                        "config.toml",
                        load_config_table(&paths.config_file()),
                    ),
                    env: &env,
                    cli: None,
                    cwd,
                    state_dir: Some(paths.state_dir()),
                };
                let policy = crate::resume_policy::resume_cutoff(&sources);
                crate::resume_policy::thread_resume_block(
                    &paths.sessions_file(),
                    &thread,
                    policy.as_ref(),
                )
            })
        };
        // Python's `_preview_project_settings_change` and `_switch_process_cwd`.
        let cli_shell = args.main.text("shell_allow_list");
        let preview_cwd = |target: &std::path::Path| -> bool {
            use crate::reload as rl;
            let (env, config) = (env_now(), config_now());
            let before = rl::reload_values(
                &env,
                &config,
                &cwd_now(),
                cli_shell,
                &rl::ReloadValues::default(),
            );
            let (new_env, new_config) =
                crate::cli::Cli { env, cwd: target.to_path_buf(), ..self.clone() }
                    .reloaded_environment(paths);
            let after = rl::reload_values(&new_env, &new_config, target, cli_shell, &before);
            !rl::format_reload_changes(&before, &after).is_empty()
        };
        let set_cwd = |target: &std::path::Path| -> Result<(), String> {
            let (env, config) =
                crate::cli::Cli { env: env_now(), cwd: target.to_path_buf(), ..self.clone() }
                    .reloaded_environment(paths);
            std::env::set_current_dir(target).map_err(|e| e.to_string())?;
            if let Ok(mut live) = live_env.lock() {
                *live = (env.clone(), config);
            }
            if let Ok(mut cwd) = live_cwd.lock() {
                *cwd = target.to_path_buf();
            }
            extras.hooks.reload(target, paths, &env, None);
            Ok(())
        };
        let switch_agent = |name: &str| -> Result<runtime::SwitchedModel, String> {
            let previous = live_agent
                .lock()
                .map(|mut agent| std::mem::replace(&mut *agent, name.to_owned()))
                .map_err(|e| e.to_string())?;
            let base = current.lock().map(|c| c.clone()).map_err(|e| e.to_string());
            match base.and_then(|base| build(&with_session(&base))) {
                Ok(switched) => {
                    let env = env_now();
                    extras.hooks.reload(&cwd_now(), paths, &env, None);
                    let names = discover_skill_names(&env, &config_now());
                    if let Ok(mut skills) = skill_names.lock() {
                        *skills = names;
                    }
                    Ok(switched)
                }
                Err(error) => {
                    if let Ok(mut agent) = live_agent.lock() {
                        *agent = previous;
                    }
                    Err(error)
                }
            }
        };
        let profile_display = paths.display(
            &paths.config_file().parent().map(std::path::Path::to_path_buf).unwrap_or_default(),
        );
        let settings = launch_settings(&self.env, &self.cwd, paths).await;
        let updater = {
            let ctx = crate::commands::CommandContext {
                ns: &args.main,
                command: "",
                paths,
                config,
                env: &self.env,
                cwd: &self.cwd,
                json_output: false,
                stdin: &crate::cli::Stdin::Terminal,
                stdout_is_terminal: self.stdout_is_terminal,
                prog: &self.prog,
                glyphs,
                width: crate::cli::terminal_width(&self.env),
            };
            crate::update::Updater::from_context(&ctx)
        };
        // Python's `_set_summarization_model` after `_resolve_auxiliary_model`.
        let set_summary_model = |spec: Option<&str>| -> Result<Option<String>, String> {
            let (value, display) = match spec {
                None => (crate::summarization::INHERIT_SUMMARIZATION_MODEL.to_owned(), None),
                Some(spec) => {
                    let choice = crate::model::resolve_model(spec, &env_now(), &config_now())?;
                    (choice.spec(), Some(choice.spec()))
                }
            };
            *summary_choice
                .lock()
                .map_err(|_| "The summarization model is unavailable.".to_owned())? = Some(value);
            Ok(display)
        };
        let host = Host {
            agent: first.agent,
            config_for: &config_for,
            switch_model: Some(&switch),
            sessions_db: Some(paths.sessions_file()),
            config_file: Some(paths.config_file()),
            profile_display,
            assistant_id: assistant_id.clone(),
            goal_agents: first.goal_agents,
            approval: Some(&live),
            hooks: Some(extras.hooks.clone()),
            set_grader: Some(&set_grader),
            list_tools: Some(&list_tools),
            managed_verdict: Some(&verdict),
            updater: Some(updater.clone()),
            side_model: Some(&side_model),
            btw: Some(btw.clone()),
            offload: Some(Arc::clone(&offload_slot)),
            set_summary_model: Some(&set_summary_model),
            effort_context: Some(&effort_context),
            cold_cache_settings: Some(&cold_cache_settings),
            set_session_params: Some(&set_session_params),
            reload: Some(&reload),
            context_doctor: Some(&context_doctor),
            open_url: Some(&open_url),
            auth: Some(runtime::AuthHost {
                context: &auth_context,
                set_env: &auth_set_env,
                reload_env: &auth_reload,
            }),
            plugins: Some(runtime::PluginHost {
                context: &plugin_context,
                session_plugin_ids: &plugin_session_ids,
                seed_fingerprints: &seed_plugin_fingerprints,
            }),
            mcp: Some(runtime::McpHost {
                config_path: args.main.text("mcp_config").map(str::to_owned),
                trust_project_mcp: if args.main.flag("trust_project_mcp") {
                    Some(true)
                } else {
                    extras.mcp_trust
                },
                cwd: cwd_now(),
            }),
            agents: Some(runtime::AgentOps {
                list: &list_agents,
                switch: &switch_agent,
                resume_block: &resume_block,
                preview_cwd: &preview_cwd,
                set_cwd: &set_cwd,
            }),
        };
        let launch = Launch {
            host,
            env: &self.env,
            provider: first.provider,
            model: first.model,
            context_limit: first.context_limit,
            cwd: self.cwd.clone(),
            thread_id,
            resumed,
            agent_dir: paths.agent_dir(&assistant_id).ok(),
            glyphs: *glyphs,
            yolo,
            initial_prompt: args.main.text("initial_prompt").map(str::to_owned),
            initial_goal: args.main.text("goal").map(str::to_owned),
            initial_skill: args
                .main
                .text("initial_skill")
                .map(|s| s.trim().to_lowercase())
                .filter(|s| !s.is_empty()),
            default_model: config.default_model.clone(),
            history_file: Some(paths.state_dir().join("history.jsonl")),
            prog: self.prog.clone(),
            state_dir: Some(paths.state_dir()),
            // Python's `is_installation_stale()` and `installed_days_old()`.
            stale_install_days: if updater.is_installation_stale() {
                updater.installed_days_old()
            } else {
                None
            },
            updater: Some(updater),
            // Python's `_auto_mode_eligible`: Auto is local only.
            auto_eligible: sandbox.is_none(),
            start_auto: settings.start_auto
                && !args.main.flag("yolo")
                && !args.main.flag("auto_approve"),
            yolo_switcher: settings.yolo_switcher,
            goal_auto_accept: settings.goal_auto_accept,
            auto_classifier: classifier
                .lock()
                .ok()
                .and_then(|c| c.clone())
                .filter(|c| c != crate::configuration::INHERIT_CLASSIFIER_MODEL),
            summarization_model: extras.settings.summarization_model.clone(),
            summarization_default: config
                .document
                .get("models")
                .and_then(|m| m.get("summarization_default"))
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned),
            sandbox: sandbox.map(|s| s.provider.clone()),
            mcp_servers: extras.mcp.server_infos.clone(),
            mcp_disabled: args.main.flag("no_mcp"),
            offline: crate::skills::plugins::manifest::env_truthy(
                &self.env,
                "DEEPAGENTS_CODE_OFFLINE",
            ),
            display: settings.display.clone(),
            session_cost_threshold_usd: settings.session_cost_threshold_usd,
            cold_cache_threshold_usd: settings.cold_cache_threshold_usd,
            theme: theme_preference(&self.env, &self.cwd, paths).await,
            agents_root: Some(paths.root.clone()),
            resume_blocked,
            launch_notice,
            startup_notifications,
            tool_toasts,
            config_display: paths.display(&paths.config_file()),
            has_tavily: env_now().resolve("TAVILY_API_KEY").is_some_and(|k| !k.trim().is_empty()),
            tab_title: terminal_title::load_terminal_tab_title(&config.document),
        };
        let code = run(launch).await;
        // Python's `release_all` once the writable session stops.
        crate::thread_ownership::release_all();
        // The sessions a `/reload` opened (the launch's are closed by the
        // caller; closing twice is harmless).
        let sessions: Option<crate::mcp::McpSessions> =
            live_mcp.lock().ok().map(|mcp| mcp.sessions.clone());
        if let Some(sessions) = sessions {
            sessions.cleanup().await;
        }
        code
    }
}

/// Python's `[ui]` display preferences at launch.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DisplayPrefs {
    /// `display.show_scrollbar` (default off).
    pub show_scrollbar: bool,
    /// `display.show_message_timestamps` (default off).
    pub show_message_timestamps: bool,
    /// `display.show_diff_line_numbers` (default on).
    pub show_diff_line_numbers: bool,
}

/// Python's `_managed_verdict` after a user write: whether managed policy
/// still decides the option, whether its managed entry was rejected as
/// malformed, and a note when the managed file is unreadable
/// (`_managed_source_health_note`; this port keeps no last readable
/// version, so only the unreadable note applies).
pub async fn managed_verdict(
    env: &Env,
    cwd: &std::path::Path,
    paths: &crate::paths::Paths,
    option_key: &str,
) -> runtime::ManagedVerdict {
    use crate::configuration::{
        ConfigSources, MANAGED_RANK, ProviderResult, TomlSnapshot, load_config_table,
        load_managed_snapshot, managed_decided, resolve_option,
    };
    let sources = ConfigSources {
        managed: load_managed_snapshot().await,
        user: TomlSnapshot::from_table("config.toml", load_config_table(&paths.config_file())),
        env,
        cli: None,
        cwd: cwd.to_path_buf(),
        state_dir: Some(paths.state_dir()),
    };
    let Some(resolved) = resolve_option(&sources, option_key) else {
        return runtime::ManagedVerdict::default();
    };
    let rejected =
        matches!(resolved.tier_health.get(&MANAGED_RANK), Some(ProviderResult::Invalid(_)));
    let status = &sources.managed.status;
    let note = (!status.usable()).then(|| {
        let mut detail = status.health.value().to_owned();
        if let Some(extra) = &status.detail {
            detail = format!("{detail}: {extra}");
        }
        format!("A managed config file is present but unreadable: {detail}.")
    });
    runtime::ManagedVerdict { decided: managed_decided(&resolved.source()), rejected, note }
}

/// Options the TUI reads at launch.
struct LaunchSettings {
    yolo_switcher: bool,
    goal_auto_accept: bool,
    /// The resolved `startup.mode` (Python's `_resolve_approval_mode`
    /// without a CLI flag) is Auto.
    start_auto: bool,
    display: DisplayPrefs,
    session_cost_threshold_usd: f64,
    cold_cache_threshold_usd: f64,
}

/// Python's `is_yolo_switcher_enabled` and
/// `resolve_goal_auto_accept_criteria`.
async fn launch_settings(
    env: &Env,
    cwd: &std::path::Path,
    paths: &crate::paths::Paths,
) -> LaunchSettings {
    use crate::configuration::{
        ConfigSources, TomlSnapshot, load_config_table, load_managed_snapshot, resolve_option_value,
    };
    let sources = ConfigSources {
        managed: load_managed_snapshot().await,
        user: TomlSnapshot::from_table("config.toml", load_config_table(&paths.config_file())),
        env,
        cli: None,
        cwd: cwd.to_path_buf(),
        state_dir: Some(paths.state_dir()),
    };
    let flag = |key: &str, default: bool| {
        resolve_option_value(&sources, key).map_or(default, |(value, _)| value.truthy())
    };
    // Python's `_load_bool_display_preference`.
    let display = DisplayPrefs {
        show_scrollbar: flag("display.show_scrollbar", false),
        show_message_timestamps: flag("display.show_message_timestamps", false),
        show_diff_line_numbers: flag("display.show_diff_line_numbers", true),
    };
    let yolo_switcher = flag("startup.yolo_switcher", true);
    let goal_auto_accept = flag("goals.auto_accept_criteria", false);
    // Python's `_load_float_option`: an unusable value keeps the default.
    let session_cost_threshold_usd =
        match resolve_option_value(&sources, "warnings.session_cost_threshold_usd") {
            Some((crate::configuration::PyValue::Float(value), _)) if value.is_finite() => value,
            #[allow(clippy::cast_precision_loss)]
            Some((crate::configuration::PyValue::Int(value), _)) => value as f64,
            _ => 50.0,
        };
    // Python's `_load_float_option(..., minimum=0.0)`.
    let cold_cache_threshold_usd =
        match resolve_option_value(&sources, "warnings.cold_cache_min_delta_usd") {
            Some((crate::configuration::PyValue::Float(value), _))
                if value.is_finite() && value >= 0.0 =>
            {
                value
            }
            #[allow(clippy::cast_precision_loss)]
            Some((crate::configuration::PyValue::Int(value), _)) if value >= 0 => value as f64,
            None => crate::tui::app::COLD_CACHE_THRESHOLD_DEFAULT,
            Some((value, _)) => {
                tracing::warn!(
                    "Invalid cold-cache warning threshold {}; using the default",
                    value.py_repr()
                );
                crate::tui::app::COLD_CACHE_THRESHOLD_DEFAULT
            }
        };
    let resolver = crate::configuration::Resolver::new(sources);
    let (mode, _) = crate::configuration::resolve_startup_mode_with_source(&resolver);
    LaunchSettings {
        yolo_switcher,
        goal_auto_accept,
        start_auto: mode == "auto",
        display,
        session_cost_threshold_usd,
        cold_cache_threshold_usd,
    }
}

/// The `/goal` criteria agents of an agent's settings, with the context
/// tools and repository of its rubric grader (see
/// [`crate::agent::create_cli_agent`]).
///
/// # Errors
///
/// When a tool or an agent cannot be built.
pub fn goal_agents(options: &crate::agent::CliAgentOptions) -> Result<runtime::GoalAgents, String> {
    use std::sync::Arc;
    let mut context_tools: Vec<Arc<dyn langchain::agents::AgentTool>> =
        vec![Arc::new(langchain::agents::PlainTool::new(Arc::new(
            crate::fetch::fetch_url_tool().map_err(|e| e.to_string())?,
        )))];
    if let Some(key) = &options.tavily_api_key {
        context_tools.push(Arc::new(langchain::agents::PlainTool::new(Arc::new(
            crate::tools::web_search_tool(key).map_err(|e| e.to_string())?,
        ))));
    }
    let repository = match &options.sandbox {
        Some((sandbox, working_dir)) => crate::rubric::GraderRepository::Sandbox {
            backend: Arc::clone(sandbox),
            working_dir: working_dir.clone(),
        },
        None => crate::rubric::GraderRepository::Local(options.cwd.clone()),
    };
    let criteria = crate::rubric::goal::create_goal_criteria_agent(
        Arc::clone(&options.model),
        &repository,
        &context_tools,
        None,
        &options.retry_budget,
    )?;
    let fallback = crate::rubric::goal::create_goal_criteria_fallback_agent(
        Arc::clone(&options.model),
        &options.retry_budget,
    )
    .ok();
    Ok(runtime::GoalAgents { criteria, fallback })
}

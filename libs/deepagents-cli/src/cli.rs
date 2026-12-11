//! The command line, Python's `cli_main`.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use deepagents_acp::{AgentServerAcp, AgentSessionContext, AgentSource, ModelOption};
use langgraph::{CheckpointSaver, RunConfig};
use langgraph_checkpoint_sqlite::SqliteSaver;
use tokio::io::{AsyncBufRead, AsyncRead, AsyncWrite};

use crate::agent::{CliAgentOptions, create_cli_agent, list_agents, reset_agent};
use crate::args::{Args, ParseOutcome, parse_args};
use crate::config::{Config, clear_field, save_field};
use crate::env::Env;
use crate::glyphs::Glyphs;
use crate::headless::{HeadlessOptions, run_non_interactive};
use crate::help;
use crate::interactive::{Session, run_session};
use crate::model::{
    ModelChoice, ModelFactory, default_model_spec, detect_provider, init_model_factory,
    resolve_model,
};
use crate::paths::{DEFAULT_AGENT_NAME, Paths, find_project_root, validate_agent_name};
use crate::shell::{ShellAllowList, parse_shell_allow_list, parse_shell_allow_list_items};
use crate::stream::Io;
use crate::threads::{
    ListOptions, ThreadFilter, delete_thread_command, list_threads_command, thread_exists,
    thread_limit,
};

/// The version of the application.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// Piped input is limited to this, Python's `max_stdin_bytes`.
pub const MAX_STDIN_BYTES: usize = 10 * 1024 * 1024;

/// What standard input is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stdin {
    /// A terminal.
    Terminal,
    /// Piped text, already read.
    Piped(String),
    /// Piped input that was not text.
    Invalid,
    /// Piped input over the limit.
    TooLarge,
}

/// The command line with what it reads from the outside.
#[derive(Clone)]
pub struct Cli {
    /// The environment.
    pub env: Env,
    /// The working directory.
    pub cwd: PathBuf,
    /// Creates chat models.
    pub model_factory: ModelFactory,
    /// The command name, `dcode` or `deepagents-code`.
    pub prog: String,
    /// Standard output is a terminal.
    pub stdout_is_terminal: bool,
}

/// The thread identifier of a new thread: a UUID7, as in Python.
pub fn generate_thread_id() -> String {
    uuid::Uuid::now_v7().to_string()
}

/// The current branch from `.git/HEAD`, Python's `_get_git_branch`.
pub fn git_branch(cwd: &std::path::Path) -> Option<String> {
    let root = find_project_root(cwd)?;
    let git = root.join(".git");
    let head_path = if git.is_file() {
        let text = std::fs::read_to_string(&git).ok()?;
        let dir = text.trim().strip_prefix("gitdir:")?.trim();
        root.join(dir).join("HEAD")
    } else {
        git.join("HEAD")
    };
    let head = std::fs::read_to_string(head_path).ok()?;
    match head.trim().strip_prefix("ref: refs/heads/") {
        Some(branch) => Some(branch.to_owned()),
        None => Some("HEAD".into()),
    }
}

/// The run settings of a turn, Python's `build_stream_config`: the thread
/// and the metadata the thread list reads.
///
/// # Errors
///
/// When the thread identifier is not valid.
pub fn build_stream_config(
    thread_id: &str,
    assistant_id: &str,
    cwd: &std::path::Path,
    auto_approve: bool,
) -> Result<RunConfig, String> {
    let mut config = RunConfig::thread(thread_id)
        .map_err(|e| e.to_string())?
        .with_metadata("thread_id", thread_id)
        .with_metadata("cwd", cwd.display().to_string())
        .with_metadata("editable", false)
        .with_metadata("lc_versions", serde_json::json!({ "deepagents-code": VERSION }))
        .with_metadata("dcode_agent_name", assistant_id)
        .with_metadata("agent_name", assistant_id)
        .with_metadata(
            "updated_at",
            chrono::Utc::now().format("%Y-%m-%dT%H:%M:%S%.6f+00:00").to_string(),
        );
    if let Some(branch) = git_branch(cwd) {
        config = config.with_metadata("git_branch", branch);
    }
    if auto_approve {
        config = config.with_metadata("dcode_auto_approve", true);
    }
    Ok(config)
}

fn usage_error(io: &mut Io, prog: &str, message: &str) -> i32 {
    let _ = writeln!(io.stderr, "usage: {prog} [options]\n{prog}: error: {message}");
    2
}

fn error_line(io: &mut Io, message: &str) {
    let _ = writeln!(io.stderr, "Error: {message}");
}

impl Cli {
    /// The command line of this process.
    pub fn from_process(prog: &str) -> Result<Self, String> {
        let env = Env::from_process();
        let cwd = std::env::current_dir().map_err(|e| e.to_string())?;
        let prog = env
            .get("DEEPAGENTS_CODE_INVOKED_AS")
            .filter(|n| !n.trim().is_empty())
            .unwrap_or(prog)
            .trim()
            .to_owned();
        Ok(Self {
            env,
            cwd,
            model_factory: init_model_factory(),
            prog,
            stdout_is_terminal: std::io::IsTerminal::is_terminal(&std::io::stdout()),
        })
    }

    /// The version text, Python's `build_version_text`.
    pub fn version_text() -> String {
        format!("deepagents-code {VERSION}\ndeepagents (SDK) {VERSION}")
    }

    /// Runs a command line (without the program name) and returns the exit
    /// code. `stdin` is used by the interactive session and `--acp`.
    pub async fn run<R>(
        &self,
        argv: &[String],
        stdin: Stdin,
        io: &mut Io,
        input: R,
        acp_output: Option<Box<dyn AsyncWrite + Send + Unpin>>,
    ) -> i32
    where
        R: AsyncBufRead + AsyncRead + Send + Unpin + 'static,
    {
        if argv.len() == 1 && (argv[0] == "-v" || argv[0] == "--version") {
            let _ = writeln!(io.stdout, "{}", Self::version_text());
            return 0;
        }
        let paths = match Paths::resolve(&self.env) {
            Ok(paths) => paths,
            Err(message) => {
                error_line(io, &message);
                return 1;
            }
        };
        let loaded = self.with_dotenv(&paths, io);
        let this = &loaded;
        let width = terminal_width(&this.env);
        let args = match parse_args(argv) {
            Ok(args) => args,
            Err(ParseOutcome::Error { parser, message }) => {
                let parser = crate::argparse::parser_at(parser);
                let _ = io.stderr.write_all(
                    crate::argparse::format_error(&this.prog, parser, &message, width).as_bytes(),
                );
                return 2;
            }
            Err(ParseOutcome::Help { parser, .. }) => {
                let _ =
                    io.stdout.write_all(help::screen(parser, &paths, &this.prog, width).as_bytes());
                return 0;
            }
            Err(ParseOutcome::Version) => {
                let _ = writeln!(io.stdout, "{}", Self::version_text());
                return 0;
            }
        };
        let mut args = args;
        if args.command.is_empty()
            && let Some(code) = apply_stdin(&mut args, &stdin, io)
        {
            return code;
        }
        if let Some(code) = this.validate(&args, io) {
            return code;
        }
        let glyphs = Glyphs::detect(&this.env);
        let json_output = args.main.text("output_format") == Some("json");
        let config = Config::load(&paths.config_file());
        if let Err(message) = resolve_and_validate_sandbox(&mut args, &paths, &config) {
            let parser = crate::argparse::parser_at("");
            let _ = io.stderr.write_all(
                crate::argparse::format_error(&this.prog, parser, &message, width).as_bytes(),
            );
            return 2;
        }

        // Python's `_parse_allow_fs_tools_flag`, before anything else runs.
        if let Err(code) = crate::interpreter::parse_allow_fs_tools_flag(
            args.main.text("allow_fs_tools"),
            &mut *io.stderr,
        ) {
            return code;
        }

        // Python's `_show_bare_command_group_help`.
        if let Some(group) = crate::help::bare_group(&args.command_path()) {
            let _ = io.stdout.write_all(help::screen(group, &paths, &this.prog, width).as_bytes());
            return 0;
        }
        if !args.command.is_empty() {
            return Box::pin(this.run_command(
                &args,
                &paths,
                &config,
                &glyphs,
                json_output,
                &stdin,
                io,
            ))
            .await;
        }
        // Python's `--update` / `--install` / `--uninstall` / `--auto-update`.
        {
            let ctx = crate::commands::CommandContext {
                ns: &args.main,
                command: "",
                paths: &paths,
                config: &config,
                env: &this.env,
                cwd: &this.cwd,
                json_output,
                stdin: &stdin,
                stdout_is_terminal: this.stdout_is_terminal,
                prog: &this.prog,
                glyphs: &glyphs,
                width: terminal_width(&this.env),
            };
            if let Some(code) = Box::pin(crate::update::run_update_flags(&ctx, io)).await {
                return code;
            }
        }
        if args.main.flag("clear_default_model") {
            if clear_field(&paths.config_file(), "models", "default") {
                let _ = writeln!(io.stdout, "Default model cleared.");
                return 0;
            }
            error_line(
                io,
                "Could not clear default model. Check permissions on the profile directory.",
            );
            return 1;
        }
        if let Some(spec) = args.main.text("default_model") {
            if spec == "__SHOW__" {
                match &config.default_model {
                    Some(model) => {
                        let _ = writeln!(io.stdout, "Default model: {model}");
                    }
                    None => {
                        let _ = writeln!(io.stdout, "No default model set.");
                    }
                }
                return 0;
            }
            let mut spec = spec.to_owned();
            if !spec.split_once(':').is_some_and(|(p, m)| !p.is_empty() && !m.is_empty())
                && let Some(provider) = detect_provider(&spec, &this.env)
            {
                spec = format!("{provider}:{spec}");
            }
            return match save_field(&paths.config_file(), "models", "default", &spec) {
                Ok(()) => {
                    let _ = writeln!(io.stdout, "Default model set to {spec}");
                    0
                }
                Err(_) => {
                    error_line(
                        io,
                        "Could not save default model. Check permissions on the profile directory.",
                    );
                    1
                }
            };
        }

        if args.main.flag("acp") {
            return this.run_acp(&args, &paths, &config, io, input, acp_output).await;
        }
        if args.main.text("non_interactive_message").is_some_and(|m| !m.is_empty()) {
            return Box::pin(this.run_headless(&args, &paths, &config, io, &glyphs)).await;
        }
        Box::pin(this.run_interactive(&args, &paths, &config, io, input, &glyphs)).await
    }

    /// Runs a subcommand of Python's `cli_main`.
    #[allow(clippy::too_many_arguments)]
    async fn run_command(
        &self,
        args: &Args,
        paths: &Paths,
        config: &Config,
        glyphs: &Glyphs,
        json_output: bool,
        stdin: &Stdin,
        io: &mut Io,
    ) -> i32 {
        let ns = &args.main;
        let command = args.command_path();
        match command.as_str() {
            "auth list" | "auth status" | "auth set" | "auth remove" | "auth path" => {
                crate::auth::run_auth_command(
                    &command,
                    ns,
                    paths,
                    config,
                    &self.env,
                    stdin,
                    &mut *io.stdout,
                    &mut *io.stderr,
                )
            }
            "agents list" => {
                list_agents(paths, glyphs, json_output, &mut *io.stdout).map_or(1, |()| 0)
            }
            "agents reset" => reset_agent(
                paths,
                glyphs,
                ns.text("agent").unwrap_or_default(),
                ns.text("source_agent"),
                ns.flag("dry_run"),
                json_output,
                &mut *io.stdout,
            )
            .unwrap_or(1),
            "completion" => crate::completion::run_completion_command(
                ns.text("shell"),
                &ns.list("prog"),
                self.stdout_is_terminal,
                &help::screen("completion", paths, &self.prog, 78),
                &mut *io.stdout,
                &mut *io.stderr,
            ),
            "threads list" => self.threads_list(paths, config, ns, json_output, io).await,
            "threads delete" => {
                let id = ns.text("thread_id").unwrap_or_default().to_owned();
                match delete_thread_command(
                    paths,
                    (&self.env, &self.cwd),
                    &id,
                    ns.flag("dry_run"),
                    json_output,
                    &mut *io.stdout,
                ) {
                    Ok(code) => code,
                    Err(message) => {
                        error_line(io, &message);
                        1
                    }
                }
            }
            other => {
                let ctx = crate::commands::CommandContext {
                    ns,
                    command: other,
                    paths,
                    config,
                    env: &self.env,
                    cwd: &self.cwd,
                    json_output,
                    stdin,
                    stdout_is_terminal: self.stdout_is_terminal,
                    prog: &self.prog,
                    glyphs,
                    width: terminal_width(&self.env),
                };
                let group = other.split(' ').next().unwrap_or_default();
                match group {
                    "config" => Box::pin(crate::config_cmd::run_config_command(&ctx, io)).await,
                    "doctor" => Box::pin(crate::doctor::run_doctor_command(&ctx, io)).await,
                    "skills" => Box::pin(crate::skills_cmd::run_skills_command(&ctx, io)).await,
                    "plugin" => Box::pin(crate::plugin::run_plugin_command(&ctx, io)).await,
                    "mcp" => Box::pin(crate::mcp::run_mcp_command(&ctx, io)).await,
                    "tools" => Box::pin(crate::tools_cmd::run_tools_command(&ctx, io)).await,
                    "update" | "install" | "uninstall" => {
                        Box::pin(crate::update::run_update_command(&ctx, io)).await
                    }
                    _ => {
                        error_line(
                            io,
                            &format!(
                                "'{} {other}' is not available in the Rust port of deepagents-code.",
                                self.prog
                            ),
                        );
                        1
                    }
                }
            }
        }
    }

    /// The checks of Python's `cli_main` before anything runs.
    fn validate(&self, args: &Args, io: &mut Io) -> Option<i32> {
        let main = &args.main;
        let headless = main.text("non_interactive_message").is_some_and(|m| !m.is_empty());
        if main.flag("package") && main.text("uninstall").is_some() {
            return Some(usage_error(io, &self.prog, "--package cannot be used with uninstall"));
        }
        if (main.flag("trust_project_extensions") || !main.list("extension").is_empty())
            && !crate::configuration::is_env_truthy(&self.env, "DEEPAGENTS_CODE_EXPERIMENTAL")
        {
            return Some(usage_error(
                io,
                &self.prog,
                "--extension and --trust-project-extensions require DEEPAGENTS_CODE_EXPERIMENTAL=1",
            ));
        }
        let stderr_error = |io: &mut Io, text: &str| {
            let _ = writeln!(io.stderr, "Error: {text}");
            Some(2)
        };
        if headless && (main.flag("auto_approve") || main.flag("yolo")) {
            let flag = if main.flag("yolo") { "--yolo" } else { "--auto-approve" };
            let _ = writeln!(
                io.stderr,
                "Warning: {flag} has no effect in headless mode; ignoring it. Shell access is governed by \
                 --shell-allow-list, and MCP routing is fail-closed."
            );
        }
        if main.flag("no_mcp") && main.text("mcp_config").is_some() {
            return stderr_error(
                io,
                "--no-mcp and --mcp-config are mutually exclusive. Use one or the other.\n  dcode --mcp-config \
                 path/to/config.json\n  dcode --no-mcp",
            );
        }
        let classifier_flag =
            crate::auto_mode::normalize_auto_classifier_flag(main.text("auto_classifier_model"));
        if let Err(code) = crate::auto_mode::check_auto_classifier_flag(
            classifier_flag.as_deref(),
            headless,
            main.text("sandbox"),
            &mut *io.stderr,
            crate::config_cmd::rich_width(&self.env),
        ) {
            return Some(code);
        }
        if main.text("initial_skill").is_some_and(|s| !s.is_empty())
            && !headless
            && (main.flag("quiet") || main.flag("no_stream"))
        {
            return stderr_error(
                io,
                "--skill requires --non-interactive (-n) when combined with --quiet or --no-stream.\n  dcode --skill \
                 code-review -m 'review this patch'\n  dcode --skill code-review -n 'review this patch'",
            );
        }
        if main.get("max_turns").is_some() && !headless {
            return stderr_error(
                io,
                "--max-turns requires --non-interactive (-n) or piped stdin\n  dcode -n 'refactor auth module' --max-turns 5",
            );
        }
        if main.get("timeout").is_some() && !headless {
            return stderr_error(
                io,
                "--timeout requires --non-interactive (-n) or piped stdin\n  dcode -n 'run the test suite' --timeout 120",
            );
        }
        if let Err((code, text)) = crate::rubric::validate_goal_rubric_args(main) {
            let _ = writeln!(io.stderr, "{text}");
            return Some(code);
        }
        if main.text("resume_thread") == Some("__MOST_RECENT__") && headless {
            return stderr_error(
                io,
                &format!(
                    "-r needs a thread ID with --non-interactive (-n) or piped stdin\n  {} -r <ID> -n 'continue the refactor'",
                    self.prog
                ),
            );
        }
        if let Err((code, text)) = crate::rubric::validate_rubric_resume_args(main) {
            let _ = writeln!(io.stderr, "{text}");
            return Some(code);
        }
        if (main.flag("quiet") || main.flag("no_stream")) && !headless && !main.flag("acp") {
            let mut flags = Vec::new();
            if main.flag("quiet") {
                flags.push("--quiet");
            }
            if main.flag("no_stream") {
                flags.push("--no-stream");
            }
            let flag = flags.join(" and ");
            return stderr_error(
                io,
                &format!(
                    "{flag} requires --non-interactive (-n) or piped stdin
  dcode -n 'summarize README.md' --quiet"
                ),
            );
        }
        // Extensions are Python modules (`extension` factories imported with
        // `importlib`), which the Rust port cannot load.
        if let Some(path) = main.list("extension").first() {
            let _ = writeln!(
                io.stderr,
                "Error: extension {path} is a Python extension; the Rust port of deepagents-code cannot load \
                 Python extensions."
            );
            return Some(1);
        }
        None
    }

    /// Starts the `--sandbox` provider, Python's `create_sandbox`.
    async fn open_sandbox(
        &self,
        args: &Args,
        config: &Config,
        glyphs: &Glyphs,
        io: &mut Io,
    ) -> Result<Option<crate::sandbox::Sandbox>, i32> {
        let Some(provider) = args.main.text("sandbox").filter(|s| *s != "none") else {
            return Ok(None);
        };
        let registry = crate::sandbox::Registry::load(config);
        let result = crate::sandbox::create_sandbox(
            &registry,
            provider,
            &self.env,
            args.main.text("sandbox_id"),
            args.main.text("sandbox_snapshot_name"),
            args.main.text("sandbox_setup"),
            glyphs,
            status_writer(io),
        )
        .await;
        match result {
            Ok(sandbox) => Ok(Some(sandbox)),
            Err(error) => {
                // Python's `_print_startup_error`.
                let _ = writeln!(io.stderr, "{}", error.message(provider));
                Err(1)
            }
        }
    }

    /// Python's `reload_from_environment` sources: `config.toml` re-read and
    /// the `.env` files re-loaded over the shell environment (the values the
    /// previous load added dropped first), stored credentials on top.
    pub(crate) fn reloaded_environment(&self, paths: &Paths) -> (Env, Config) {
        let config = Config::load(&paths.config_file());
        let base_url_envs = crate::model::configured_base_url_envs(&config);
        let mut env = self.env.without_dotenv();
        let report = crate::dotenv::load_dotenv(
            &mut env,
            &self.cwd,
            &paths.root.join(".env"),
            config.read_project_dotenv,
            &base_url_envs,
        );
        for warning in report.warnings {
            tracing::warn!("{warning}");
        }
        for (key, file) in report.provenance {
            env.record_dotenv(&key, file);
        }
        crate::auth::apply_stored_credentials(paths, &config, &mut env);
        (env, config)
    }

    /// This command line with the `.env` files loaded into its environment.
    fn with_dotenv(&self, paths: &Paths, io: &mut Io) -> Self {
        let config = Config::load(&paths.config_file());
        let base_url_envs = crate::model::configured_base_url_envs(&config);
        let mut env = self.env.clone();
        let report = crate::dotenv::load_dotenv(
            &mut env,
            &self.cwd,
            &paths.root.join(".env"),
            config.read_project_dotenv,
            &base_url_envs,
        );
        for warning in report.warnings {
            let _ = writeln!(io.stderr, "{warning}");
        }
        for (key, file) in report.provenance {
            env.record_dotenv(&key, file);
        }
        // Python's `apply_stored_credentials`: keys saved with `dcode auth set`
        // (or `/auth`) win over the shell's.
        crate::auth::apply_stored_credentials(paths, &config, &mut env);
        Self { env, ..self.clone() }
    }

    async fn threads_list(
        &self,
        paths: &Paths,
        config: &Config,
        ns: &crate::args::Namespace,
        json_output: bool,
        io: &mut Io,
    ) -> i32 {
        let cwd = ns.text("cwd").map(|raw| {
            if raw.is_empty() {
                self.cwd.display().to_string()
            } else {
                let path = PathBuf::from(raw);
                let absolute = if path.is_absolute() { path } else { self.cwd.join(path) };
                crate::paths::normalize(&absolute).display().to_string()
            }
        });
        if let (Some(raw), Some(filter)) = (ns.text("cwd"), &cwd)
            && !raw.is_empty()
            && !std::path::Path::new(filter).exists()
        {
            let _ = writeln!(
                io.stderr,
                "Warning: --cwd path {} does not exist; filtering by stored metadata anyway.",
                crate::paths::py_repr(filter)
            );
        }
        let sort_by = ns.text("sort").map(str::to_owned).unwrap_or_else(|| {
            if config.thread_sort_order == "created_at" {
                "created".into()
            } else {
                "updated".into()
            }
        });
        let limit = match ns.int("limit") {
            Some(n) => usize::try_from(n.max(1)).unwrap_or(1),
            None => thread_limit(&self.env),
        };
        let options = ListOptions {
            filter: ThreadFilter {
                agent_name: ns.text("agent").map(str::to_owned),
                branch: ns.text("branch").map(str::to_owned),
                cwd,
                sort_by,
                limit,
            },
            verbose: ns.flag("verbose"),
            relative: ns.tri("relative").unwrap_or(config.thread_relative_time),
            json: json_output,
        };
        match list_threads_command(paths, &options, &mut *io.stdout).await {
            Ok(()) => 0,
            Err(message) => {
                error_line(io, &message);
                1
            }
        }
    }

    /// The agent name, Python's `_resolve_agent_arg`.
    /// The interactive launch, Python's `cli_main` before the app: launch
    /// settings, the project MCP trust prompt and MCP tools, the project
    /// hooks trust prompt and the hooks; `Err` is the exit code.
    pub(crate) async fn launch_extras(
        &self,
        args: &Args,
        paths: &Paths,
        config: &Config,
        glyphs: &Glyphs,
        thread_id: &str,
        io: &mut Io,
    ) -> Result<LaunchExtras, i32> {
        let settings = resolve_launch_settings(args, paths, &self.env, &self.cwd, io).await?;
        // Prompts read the terminal, as Python's restored stdin does.
        let mut lines = if self.stdout_is_terminal {
            crate::mcp::auth::InputLines::Terminal
        } else {
            crate::mcp::auth::InputLines::Closed
        };
        let decision = crate::mcp::check_mcp_project_trust(
            paths,
            &self.env,
            &self.cwd,
            args.main.flag("trust_project_mcp"),
            glyph_separator(glyphs),
            &mut *io.stderr,
            &mut lines,
        )
        .await;
        let trust = match decision {
            crate::mcp::TrustDecision::Interrupted => return Err(130),
            crate::mcp::TrustDecision::Cancelled => {
                let _ = writeln!(io.stderr, "Aborted; no project MCP servers loaded.");
                return Err(0);
            }
            other => other.as_trust_flag(),
        };
        let trust_flag = trust;
        let mcp = match self.load_mcp(args, paths, config, trust).await {
            Ok(mcp) => mcp,
            Err(message) => {
                error_line(io, &message);
                return Err(1);
            }
        };
        let hooks_trust = {
            let stdin = std::io::stdin();
            let mut terminal = stdin.lock();
            let mut closed: &[u8] = &[];
            let input: &mut dyn std::io::BufRead =
                if self.stdout_is_terminal { &mut terminal } else { &mut closed };
            crate::hooks::trust::check_project_hooks_trust(
                &self.cwd,
                &paths.root,
                args.main.flag("trust_project_hooks"),
                &mut *io.stderr,
                input,
                glyph_separator(glyphs),
                crate::config_cmd::rich_width(&self.env),
            )
        };
        let trust = match hooks_trust {
            crate::hooks::trust::TrustCheck::Trust(trust) => trust,
            crate::hooks::trust::TrustCheck::Interrupted => return Err(130),
        };
        let identity =
            Arc::new(std::sync::Mutex::new(crate::hooks::session::HookSessionIdentity {
                thread_id: thread_id.to_owned(),
                approval_mode: if args.main.flag("yolo") {
                    crate::hooks::models::ApprovalMode::Yolo
                } else {
                    crate::hooks::models::ApprovalMode::Manual
                },
                prompt_id: None,
            }));
        let hooks = crate::hooks::session::HooksManager::create_with_plugins(
            &self.cwd, paths, &self.env, identity, &trust,
        );
        Ok(LaunchExtras {
            settings,
            mcp_tool_timeout: crate::mcp::config::resolve_mcp_tool_timeout(
                &self.env,
                &config.document,
            ),
            mcp_provider_tool_search: crate::mcp::provider_tool_search_enabled(
                &self.env,
                &config.document,
            ),
            mcp,
            mcp_trust: trust_flag,
            hooks,
        })
    }

    /// Python's `resolve_and_load_mcp_tools` for this run; `trust` is the
    /// project trust prompt's answer.
    pub(crate) async fn load_mcp(
        &self,
        args: &Args,
        paths: &Paths,
        config: &Config,
        trust: Option<bool>,
    ) -> Result<crate::mcp::LoadedMcp, String> {
        let options = crate::mcp::LoadOptions {
            explicit_config_path: args.main.text("mcp_config").map(str::to_owned),
            no_mcp: args.main.flag("no_mcp"),
            trust_project_mcp: if args.main.flag("trust_project_mcp") { Some(true) } else { trust },
            cwd: self.cwd.clone(),
            // Python's plugin MCP layers (`discover_plugin_mcp_configs`).
            additional_configs: crate::skills::plugins::adapters::discover_plugin_mcp_configs(
                &crate::skills::plugins::PluginContext { paths, env: &self.env, cwd: &self.cwd },
                find_project_root(&self.cwd).as_deref(),
            )
            .into_iter()
            .map(serde_json::Value::Object)
            .collect(),
        };
        crate::mcp::resolve_and_load_mcp_tools(paths, &self.env, &config.document, &options)
            .await
            .map_err(|e| match e {
                crate::mcp::LoadMcpError::NotFound(m) | crate::mcp::LoadMcpError::Other(m) => m,
            })
    }

    /// Adds loaded MCP tools to agent options (skill-only tools left out).
    pub(crate) fn apply_mcp(
        &self,
        options: &mut CliAgentOptions,
        mcp: &crate::mcp::LoadedMcp,
        config: &Config,
    ) {
        options.mcp_tools = mcp.tools.iter().filter(|t| !t.skill_only()).cloned().collect();
        options.skill_tools = mcp.tools.iter().filter(|t| t.skill_only()).cloned().collect();
        options.mcp_tool_timeout =
            crate::mcp::config::resolve_mcp_tool_timeout(&self.env, &config.document);
        options.mcp_provider_tool_search =
            crate::mcp::provider_tool_search_enabled(&self.env, &config.document);
    }

    fn resolve_agent(&self, args: &Args, paths: &Paths, config: &Config) -> Result<String, String> {
        if let Some(agent) = args.main.text("agent") {
            validate_agent_name(agent)?;
            return Ok(agent.to_owned());
        }
        if args.main.text("resume_thread").is_some() {
            return Ok(DEFAULT_AGENT_NAME.into());
        }
        let valid = |name: &String| {
            validate_agent_name(name).is_ok() && paths.root.join(name).join("AGENTS.md").is_file()
        };
        Ok(config
            .default_agent
            .clone()
            .filter(valid)
            .or_else(|| config.recent_agent.clone().filter(valid))
            .unwrap_or_else(|| DEFAULT_AGENT_NAME.into()))
    }

    fn model_choice(&self, args: &Args, config: &Config) -> Result<ModelChoice, String> {
        let spec = match args.main.text("model").filter(|m| !m.is_empty()) {
            Some(model) => model.to_owned(),
            None => default_model_spec(config)?,
        };
        let mut choice = resolve_model(&spec, &self.env, config)?;
        if let Some(raw) = args.main.text("model_params") {
            let value: serde_json::Value = serde_json::from_str(raw)
                .map_err(|e| format!("Error: --model-params is not valid JSON: {e}"))?;
            match value {
                serde_json::Value::Object(map) => choice.params.extend(map),
                _ => return Err("Error: --model-params must be a JSON object".into()),
            }
        }
        // Python's `cli_max_retries`: the model-node retry budget.
        choice.cli_max_retries = args.main.int("max_retries").and_then(|r| u32::try_from(r).ok());
        if let Some(raw) = args.main.text("profile_override").filter(|r| !r.is_empty()) {
            let value: serde_json::Value = serde_json::from_str(raw)
                .map_err(|e| format!("Error: --profile-override is not valid JSON: {e}"))?;
            match value {
                serde_json::Value::Object(map) => choice.profile_overrides.extend(map),
                _ => return Err("Error: --profile-override must be a JSON object".into()),
            }
        }
        Ok(choice)
    }

    fn checkpointer(&self, paths: &Paths) -> Result<Arc<dyn CheckpointSaver>, String> {
        std::fs::create_dir_all(paths.state_dir()).map_err(|e| e.to_string())?;
        Ok(Arc::new(SqliteSaver::open(paths.sessions_file()).map_err(|e| e.to_string())?))
    }

    fn shell_allow_list(
        &self,
        args: &Args,
        config: &Config,
    ) -> Result<Option<ShellAllowList>, String> {
        if let Some(value) = args.main.text("shell_allow_list") {
            return parse_shell_allow_list(Some(value));
        }
        if let Some(value) =
            self.env.get("DEEPAGENTS_CODE_SHELL_ALLOW_LIST").filter(|v| !v.is_empty())
        {
            return parse_shell_allow_list(Some(value));
        }
        match &config.shell_allow_list {
            Some(items) => {
                parse_shell_allow_list_items(&items.iter().map(String::as_str).collect::<Vec<_>>())
            }
            None => Ok(None),
        }
    }

    pub(crate) fn agent_options(
        &self,
        choice: &ModelChoice,
        assistant_id: &str,
        paths: &Paths,
        cwd: PathBuf,
    ) -> Result<CliAgentOptions, String> {
        let model = (self.model_factory)(choice)?;
        let mut options = CliAgentOptions::new(model, assistant_id, paths.clone(), cwd);
        options.model_name = Some(choice.model_name.clone());
        options.provider = Some(choice.provider.clone()).filter(|p| !p.is_empty());
        options.cli_name = self.prog.clone();
        options.tavily_api_key =
            self.env.resolve("TAVILY_API_KEY").filter(|k| !k.trim().is_empty()).map(str::to_owned);
        options.env = self.env.clone();
        options.config = Config::load(&paths.config_file());
        options.model_factory = Some(Arc::clone(&self.model_factory));
        options.retry_budget = choice.retry_budget();
        crate::model_retry::set_model_retry_budget(options.retry_budget.clone());
        // Python's persisted model state: the effective settings, with
        // `--model-params` as the runtime overrides.
        options.model_state = Some(crate::cold_cache::EffectiveModel {
            spec: choice.spec(),
            effective: choice.params.clone(),
            overrides: serde_json::Map::new(),
        });
        Ok(options)
    }

    async fn run_headless(
        &self,
        args: &Args,
        paths: &Paths,
        config: &Config,
        io: &mut Io,
        glyphs: &Glyphs,
    ) -> i32 {
        io.quiet = args.main.flag("quiet");
        let mut assistant_id = match self.resolve_agent(args, paths, config) {
            Ok(id) => id,
            Err(message) => {
                let _ = writeln!(io.stderr, "{message}");
                return 1;
            }
        };
        let db = paths.sessions_file();
        let thread_id = match args.main.text("resume_thread") {
            Some(id) => {
                if !thread_exists(&db, id) {
                    io.status(&format!("Error: Thread '{id}' not found."));
                    return 1;
                }
                if args.main.text("agent").is_none()
                    && let Some(agent) = crate::threads::thread_agent(&db, id)
                {
                    assistant_id = agent;
                }
                id.to_owned()
            }
            None => generate_thread_id(),
        };
        let choice = match self.model_choice(args, config) {
            Ok(choice) => choice,
            Err(message) => {
                let _ = writeln!(io.stderr, "{message}");
                return 1;
            }
        };
        // Python's optional-tools check before a non-interactive run.
        let tools_env = {
            use crate::configuration::{load_config_table, load_managed_snapshot};
            let managed = load_managed_snapshot().await;
            let user = load_config_table(&paths.config_file());
            let has_tavily =
                self.env.resolve("TAVILY_API_KEY").is_some_and(|k| !k.trim().is_empty());
            let (env, notices) = crate::optional_tools::check_and_warn(
                paths,
                &self.env,
                &user,
                &managed.data,
                has_tavily,
            )
            .await;
            let _ = write!(io.stderr, "{notices}");
            env
        };
        let owned;
        let this: &Self = if tools_env == self.env {
            self
        } else {
            owned = Self { env: tools_env, ..self.clone() };
            &owned
        };
        if let Err(message) = this.shell_allow_list(args, config) {
            error_line(io, &message);
            return 1;
        }
        let launch = match resolve_launch_settings(args, paths, &this.env, &this.cwd, io).await {
            Ok(launch) => launch,
            Err(code) => return code,
        };
        // Python's `_resolve_rubric_text`.
        let home = this.env.home();
        let rubric = match crate::rubric::resolve_rubric_text(
            args.main.text("rubric"),
            &this.cwd,
            home.as_deref(),
        ) {
            Ok(rubric) => rubric,
            Err(message) => {
                let _ = writeln!(io.stderr, "Error: {message}");
                return 2;
            }
        };
        let rubric_model = match args.main.text("rubric_model") {
            Some(spec) => match resolve_model(spec, &this.env, config)
                .and_then(|c| (this.model_factory)(&c))
            {
                Ok(model) => Some(model),
                Err(message) => {
                    let _ = writeln!(io.stderr, "{message}");
                    return 1;
                }
            },
            None => None,
        };
        let rubric_run = RubricRun {
            rubric,
            model: rubric_model,
            max_iterations: args
                .main
                .int("rubric_max_iterations")
                .and_then(|n| u32::try_from(n).ok()),
            launch,
            mcp: None,
        };
        // Python's `resolve_and_load_mcp_tools` (no trust prompt headless).
        let mcp = match this.load_mcp(args, paths, config, None).await {
            Ok(mcp) => mcp,
            Err(message) => {
                io.status(&format!("\nError: {message}"));
                return 1;
            }
        };
        let mut rubric_run = rubric_run;
        rubric_run.mcp = Some(mcp);
        let sandbox = match this.open_sandbox(args, config, glyphs, io).await {
            Ok(sandbox) => sandbox,
            Err(code) => return code,
        };
        let code = self
            .run_headless_with(
                args,
                paths,
                config,
                &choice,
                assistant_id,
                thread_id,
                sandbox.as_ref(),
                &rubric_run,
                io,
                glyphs,
            )
            .await;
        if let Some(mcp) = &rubric_run.mcp {
            mcp.sessions.cleanup().await;
        }
        if let Some(sandbox) = &sandbox {
            sandbox.close(glyphs, status_writer(io)).await;
        }
        code
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_headless_with(
        &self,
        args: &Args,
        paths: &Paths,
        config: &Config,
        choice: &ModelChoice,
        assistant_id: String,
        thread_id: String,
        sandbox: Option<&crate::sandbox::Sandbox>,
        rubric_run: &RubricRun,
        io: &mut Io,
        glyphs: &Glyphs,
    ) -> i32 {
        let allow_list = match self.shell_allow_list(args, config) {
            Ok(list) => list,
            Err(message) => {
                error_line(io, &message);
                return 1;
            }
        };
        let enable_shell = allow_list.as_ref().is_some_and(|l| !l.names().is_empty());
        let unrestricted = matches!(allow_list, Some(ShellAllowList::All));
        let auto_approve = !enable_shell || unrestricted;
        let checkpointer = match self.checkpointer(paths) {
            Ok(saver) => saver,
            Err(message) => {
                error_line(io, &message);
                return 1;
            }
        };
        // Python's headless `HooksManager.create`: project hooks only with
        // `--trust-project-hooks`, never from the saved trust store.
        let identity =
            Arc::new(std::sync::Mutex::new(crate::hooks::session::HookSessionIdentity {
                thread_id: thread_id.clone(),
                approval_mode: if auto_approve {
                    crate::hooks::models::ApprovalMode::Yolo
                } else {
                    crate::hooks::models::ApprovalMode::Manual
                },
                prompt_id: None,
            }));
        let trust = crate::hooks::trust::WorkspaceTrust::explicit_only(
            &self.cwd,
            args.main.flag("trust_project_hooks"),
            crate::hooks::trust::default_store_path(&paths.state_dir()),
        );
        let hooks = crate::hooks::session::HooksManager::create_with_plugins(
            &self.cwd, paths, &self.env, identity, &trust,
        );
        let hook_notices = crate::headless::HookNotices::default();
        hooks.presenter().attach(Some(crate::headless::hook_notice_sink(&hook_notices)), None);
        let hooks_runtime = hooks.runtime().map(|runtime| (runtime, hooks.identity()));
        let agent = match self
            .agent_options(choice, &assistant_id, paths, self.cwd.clone())
            .and_then(|mut options| {
                if let Some(state) = &mut options.model_state {
                    state.overrides = cli_model_params(args);
                }
                options.hooks = hooks_runtime.clone();
                options.sandbox = sandbox
                    .map(|s| (Arc::clone(&s.backend), sandbox_working_dir(config, &s.provider)));
                options.interactive = false;
                options.enable_ask_user = false;
                options.rubric_model = rubric_run.model.clone();
                options.rubric_max_iterations = rubric_run.max_iterations;
                rubric_run.launch.apply(&mut options);
                if let Some(mcp) = &rubric_run.mcp {
                    self.apply_mcp(&mut options, mcp, config);
                }
                options.auto_approve = auto_approve;
                options.enable_shell = enable_shell;
                options.shell_allow_list = allow_list.clone();
                options.checkpointer = Some(checkpointer);
                create_cli_agent(&options)
            }) {
            Ok(agent) => agent,
            Err(message) => {
                io.status(&format!("\nError: {message}"));
                return 1;
            }
        };
        let mut run_config =
            match build_stream_config(&thread_id, &assistant_id, &self.cwd, auto_approve) {
                Ok(config) => config,
                Err(message) => {
                    error_line(io, &message);
                    return 1;
                }
            };
        if let Some(limit) = args.main.int("recursion_limit").and_then(|l| usize::try_from(l).ok())
        {
            run_config = run_config.with_recursion_limit(limit);
        }
        // Python's headless `CLIContext(thread_id=...)` with
        // `apply_graph_context` and the resolved approval mode.
        {
            let mode = if auto_approve {
                crate::approvals::mode::ApprovalMode::Yolo
            } else {
                crate::approvals::mode::ApprovalMode::Manual
            };
            let mut context = crate::approvals::mode::CliContext {
                thread_id: Some(thread_id.clone()).filter(|id| !id.is_empty()),
                ..Default::default()
            };
            hooks.apply_graph_context(&mut context);
            context.approval_mode = mode.as_str().to_owned();
            context.auto_approve = auto_approve;
            run_config = run_config.with_context(context);
        }
        let options = HeadlessOptions {
            message: args.main.text("non_interactive_message").unwrap_or_default().to_owned(),
            thread_id,
            assistant_id,
            model_name: Some(choice.model_name.clone()),
            version: VERSION.into(),
            stream: !args.main.flag("no_stream"),
            show_reasoning: args.main.flag("show_reasoning"),
            max_turns: args.main.int("max_turns").and_then(|m| u64::try_from(m).ok()),
            shell_allow_list: allow_list,
            resumed: args.main.text("resume_thread").is_some(),
            show_rubric_iterations: crate::rubric::show_rubric_iterations(&args.main),
            rubric: rubric_run.rubric.clone(),
            skill: args.main.text("initial_skill").map(str::to_owned),
            hooks: Some(hooks),
            hook_notices,
            startup_cmd: args.main.text("startup_cmd").map(str::to_owned),
            env: self.env.vars().iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        };
        let run = Box::pin(run_non_interactive(&agent, &options, &run_config, io, glyphs));
        match args.main.int("timeout").and_then(|t| u64::try_from(t).ok()) {
            Some(seconds) => match tokio::time::timeout(Duration::from_secs(seconds), run).await {
                Ok(code) => code,
                Err(_) => {
                    let _ = writeln!(
                        io.stderr,
                        "Error: agent timed out after {}s. Retry with a larger --timeout, or use --max-turns for a \
                         turn-count limit.",
                        seconds
                    );
                    124
                }
            },
            None => run.await,
        }
    }

    async fn run_interactive<R>(
        &self,
        args: &Args,
        paths: &Paths,
        config: &Config,
        io: &mut Io,
        input: R,
        glyphs: &Glyphs,
    ) -> i32
    where
        R: AsyncBufRead + Unpin,
    {
        let assistant_id = match self.resolve_agent(args, paths, config) {
            Ok(id) => id,
            Err(message) => {
                error_line(io, &message);
                return 1;
            }
        };
        let choice = match self.model_choice(args, config) {
            Ok(choice) => choice,
            Err(message) => {
                let _ = writeln!(io.stderr, "{message}");
                return 1;
            }
        };
        let checkpointer = match self.checkpointer(paths) {
            Ok(saver) => saver,
            Err(message) => {
                error_line(io, &message);
                return 1;
            }
        };
        let yolo = args.main.flag("yolo");
        let extras =
            match self.launch_extras(args, paths, config, glyphs, &thread_hint(args), io).await {
                Ok(extras) => extras,
                Err(code) => return code,
            };
        // Python's startup auto-update, before the app starts.
        {
            let ctx = crate::commands::CommandContext {
                ns: &args.main,
                command: "",
                paths,
                config,
                env: &self.env,
                cwd: &self.cwd,
                json_output: false,
                stdin: &Stdin::Terminal,
                stdout_is_terminal: self.stdout_is_terminal,
                prog: &self.prog,
                glyphs,
                width: terminal_width(&self.env),
            };
            let updater = crate::update::Updater::from_context(&ctx);
            crate::update::run_startup_auto_update(
                &updater,
                io,
                args.main.text("resume_thread").is_some(),
            )
            .await;
        }
        let sandbox = match self.open_sandbox(args, config, glyphs, io).await {
            Ok(sandbox) => sandbox,
            Err(code) => return code,
        };
        let code = self
            .run_interactive_with(
                args,
                paths,
                config,
                io,
                input,
                glyphs,
                choice,
                assistant_id,
                checkpointer,
                yolo,
                sandbox.as_ref(),
                &extras,
            )
            .await;
        extras.mcp.sessions.cleanup().await;
        if let Some(sandbox) = &sandbox {
            sandbox.close(glyphs, status_writer(io)).await;
        }
        code
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_interactive_with<R>(
        &self,
        args: &Args,
        paths: &Paths,
        config: &Config,
        io: &mut Io,
        input: R,
        glyphs: &Glyphs,
        choice: ModelChoice,
        assistant_id: String,
        checkpointer: Arc<dyn CheckpointSaver>,
        yolo: bool,
        sandbox: Option<&crate::sandbox::Sandbox>,
        extras: &LaunchExtras,
    ) -> i32
    where
        R: AsyncBufRead + Unpin,
    {
        let mut input = input;
        // Python always mounts the Textual app; with piped stdin (`-m`) it
        // reads keys from the controlling terminal, as crossterm does. Only
        // without a terminal (where Textual fails) does the line session run.
        if self.stdout_is_terminal {
            let tui = crate::tui::CliLaunch { args, paths, config, glyphs, yolo, sandbox, extras };
            return self.run_tui(tui, choice, assistant_id, checkpointer).await;
        }
        if args.main.text("goal").is_some() {
            error_line(io, "--goal needs the interactive terminal UI.");
            return 1;
        }
        let agent = match self
            .agent_options(&choice, &assistant_id, paths, self.cwd.clone())
            .and_then(|mut options| {
                options.sandbox = sandbox
                    .map(|s| (Arc::clone(&s.backend), sandbox_working_dir(config, &s.provider)));
                options.checkpointer = Some(checkpointer);
                extras.apply(&mut options);
                create_cli_agent(&options)
            }) {
            Ok(agent) => agent,
            Err(message) => {
                error_line(io, &message);
                return 1;
            }
        };
        let thread_id = match args.main.text("resume_thread") {
            Some("__MOST_RECENT__") => {
                crate::threads::most_recent_thread(&paths.sessions_file(), Some(&assistant_id))
                    .unwrap_or_else(generate_thread_id)
            }
            Some(id) => id.to_owned(),
            None => generate_thread_id(),
        };
        let cwd = self.cwd.clone();
        let agent_name = assistant_id.clone();
        let graph_hooks = extras.hooks.clone();
        // With the hooks session identity, Python's `apply_graph_context`.
        let config_for = move |thread: &str| {
            let mut context = crate::approvals::mode::CliContext {
                thread_id: Some(thread.to_owned()).filter(|id| !id.is_empty()),
                ..Default::default()
            };
            graph_hooks.apply_graph_context(&mut context);
            build_stream_config(thread, &agent_name, &cwd, false)
                .map(|config| config.with_context(context))
        };
        let mut session = Session {
            agent: &agent,
            config_for: &config_for,
            new_thread: &generate_thread_id,
            thread_id,
            yolo,
            version: VERSION.into(),
            glyphs: *glyphs,
            initial_prompt: args.main.text("initial_prompt").map(str::to_owned),
            initial_skill: args.main.text("initial_skill").map(str::to_owned),
            hooks: Some(extras.hooks.clone()),
        };
        if let Ok(mut identity) = extras.hooks.identity().lock() {
            identity.thread_id.clone_from(&session.thread_id);
        }
        let cause = if args.main.text("resume_thread").is_some() {
            crate::hooks::models::SessionStartCause::Resume
        } else {
            crate::hooks::models::SessionStartCause::Startup
        };
        let start = extras.hooks.on_session_start(cause, Some(&choice.model_name)).await;
        if !start.ok {
            extras.hooks.on_session_end(crate::hooks::models::SessionEndCause::Other, None).await;
            io.status(&format!(
                "Operation stopped by hook: {}",
                start.stop_reason.as_deref().unwrap_or("Session start stopped by hook")
            ));
            return 0;
        }
        if let Some(command) =
            args.main.text("startup_cmd").map(str::trim).filter(|c| !c.is_empty())
        {
            let env: Vec<(String, String)> =
                self.env.vars().iter().map(|(k, v)| (k.clone(), v.clone())).collect();
            crate::headless::run_startup_command(command, &env, &mut *io.stdout, false).await;
        }
        let code = run_session(&mut session, &mut input, io).await;
        extras
            .hooks
            .on_session_end(crate::hooks::models::SessionEndCause::PromptInputExit, None)
            .await;
        code
    }

    async fn run_acp<R>(
        &self,
        args: &Args,
        paths: &Paths,
        config: &Config,
        io: &mut Io,
        input: R,
        output: Option<Box<dyn AsyncWrite + Send + Unpin>>,
    ) -> i32
    where
        R: AsyncRead + Send + Unpin + 'static,
    {
        let assistant_id = match self.resolve_agent(args, paths, config) {
            Ok(id) => id,
            Err(message) => {
                error_line(io, &message);
                return 1;
            }
        };
        let choice = match self.model_choice(args, config) {
            Ok(choice) => choice,
            Err(message) => {
                error_line(io, &message);
                return 1;
            }
        };
        let checkpointer = match self.checkpointer(paths) {
            Ok(saver) => saver,
            Err(message) => {
                error_line(io, &message);
                return 1;
            }
        };
        let resolved = format!("{}:{}", choice.provider, choice.model_name);
        let cli = self.clone();
        let paths_for = paths.clone();
        let yolo = args.main.flag("yolo");
        let base_choice = choice.clone();
        let acp_config = config.clone();
        let build =
            move |context: &AgentSessionContext| -> langchain::Result<langchain::agents::Agent> {
                let choice = match context.model.as_deref() {
                    Some(spec) if spec != resolved => resolve_model(spec, &cli.env, &acp_config)
                        .map_err(langchain::Error::Config)?,
                    _ => base_choice.clone(),
                };
                let mut options = cli
                    .agent_options(&choice, &assistant_id, &paths_for, PathBuf::from(&context.cwd))
                    .map_err(langchain::Error::Config)?;
                options.auto_approve = yolo;
                options.checkpointer = Some(Arc::clone(&checkpointer));
                create_cli_agent(&options).map_err(langchain::Error::Config)
            };
        let models = vec![ModelOption {
            value: format!("{}:{}", choice.provider, choice.model_name),
            name: format!("{}:{}", choice.provider, choice.model_name),
            description: None,
        }];
        let server = match AgentServerAcp::new(
            AgentSource::Factory(Arc::new(build)),
            None,
            Some(models),
            true,
        ) {
            Ok(server) => server,
            Err(message) => {
                error_line(io, &message);
                return 1;
            }
        };
        let server = Arc::new(server);
        match output {
            Some(writer) => deepagents_acp::run_agent(server, input, writer).await,
            None => deepagents_acp::run_agent(server, input, tokio::io::stdout()).await,
        }
        0
    }
}

/// Python's `apply_stdin_pipe`. Returns an exit code to stop with.
fn apply_stdin(args: &mut Args, stdin: &Stdin, io: &mut Io) -> Option<i32> {
    let explicit = args.main.flag("stdin");
    let text = match stdin {
        Stdin::Terminal => {
            if explicit {
                error_line(
                    io,
                    "--stdin was passed but stdin is a terminal. Pipe input or use -n instead.\n  cat prompt.txt | dcode --stdin -q",
                );
                return Some(1);
            }
            return None;
        }
        Stdin::Invalid => {
            error_line(io, "Could not read piped input — ensure the input is valid text");
            return Some(1);
        }
        Stdin::TooLarge => {
            error_line(
                io,
                &format!(
                    "Piped input exceeds {} MiB limit. Consider writing the content to a file and referencing it instead.",
                    MAX_STDIN_BYTES / (1024 * 1024)
                ),
            );
            return Some(1);
        }
        Stdin::Piped(text) => text.trim(),
    };
    if text.is_empty() {
        return None;
    }
    let main = &mut args.main;
    if let Some(message) =
        main.text("non_interactive_message").filter(|m| !m.is_empty()).map(str::to_owned)
    {
        main.set_text("non_interactive_message", format!("{text}\n\n{message}"));
    } else if let Some(prompt) = main.text("initial_prompt").map(str::to_owned) {
        let joined =
            if prompt.is_empty() { text.to_owned() } else { format!("{text}\n\n{prompt}") };
        main.set_text("initial_prompt", joined);
    } else if main.text("initial_skill").is_some_and(|s| !s.is_empty()) && !explicit {
        main.set_text("initial_prompt", text);
    } else {
        main.set_text("non_interactive_message", text);
    }
    None
}

/// argparse's formatter width: `shutil.get_terminal_size().columns - 2`
/// (`COLUMNS`, then the terminal, then 80).
pub fn terminal_width(env: &Env) -> usize {
    let columns = env
        .get("COLUMNS")
        .and_then(|c| c.trim().parse::<usize>().ok())
        .filter(|c| *c > 0)
        .or_else(|| {
            crossterm::terminal::size().ok().map(|(w, _)| usize::from(w)).filter(|w| *w > 0)
        })
        .unwrap_or(80);
    columns.saturating_sub(2)
}

/// Where status lines go: standard error when `--quiet`, else standard output.
fn status_writer(io: &mut Io) -> &mut (dyn Write + Send) {
    if io.quiet { &mut *io.stderr } else { &mut *io.stdout }
}

/// The working directory of a sandbox provider, Python's
/// `get_default_working_dir`.
pub(crate) fn sandbox_working_dir(config: &Config, provider: &str) -> String {
    crate::sandbox::Registry::load(config)
        .metadata(provider)
        .map_or_else(|| "/workspace".to_owned(), |m| m.working_dir)
}

/// Python's `_resolve_and_validate_sandbox`: the bare `--sandbox` names
/// `[sandboxes].default`, the provider must be known, and the snapshot and
/// ID options must be supported. Errors are `parser.error` messages.
fn resolve_and_validate_sandbox(
    args: &mut Args,
    paths: &Paths,
    config: &Config,
) -> Result<(), String> {
    let sandbox = args.main.text("sandbox").map(str::to_owned);
    if sandbox.as_deref().is_none_or(|s| s == "none") {
        if args.main.text("sandbox_snapshot_name").is_some() {
            return Err("--sandbox-snapshot-name requires a --sandbox provider".into());
        }
        if args.main.text("sandbox_id").is_some() {
            return Err("--sandbox-id requires a --sandbox provider".into());
        }
        return Ok(());
    }
    let registry = crate::sandbox::Registry::load(config);
    let config_display = paths.display(&paths.config_file());
    let mut name = sandbox.unwrap_or_default();
    if name == "\u{0}default" {
        let Some(default) = registry.default_provider() else {
            return Err(format!(
                "--sandbox was given with no value but no [sandboxes].default is configured in {config_display}. \
                 Pass a provider name explicitly or set [sandboxes].default."
            ));
        };
        name = default.to_owned();
        args.main.set_text("sandbox", &name);
    }
    if !registry.is_available(&name) {
        return Err(format!(
            "Unknown sandbox provider '{name}'.\nAvailable providers: {}.\n\nIf this is a third-party provider, \
             install the package that publishes it and re-run:\n  /install <package-name> --package\nor declare \
             [sandboxes.providers.{name}] in {config_display}.",
            registry.available_providers().join(", ")
        ));
    }
    let metadata = registry.metadata(&name);
    if args.main.text("sandbox_snapshot_name").is_some()
        && !metadata.as_ref().is_some_and(|m| m.supports_snapshot_name)
    {
        return Err(format!("--sandbox-snapshot-name is not supported by provider '{name}'"));
    }
    if args.main.text("sandbox_id").is_some()
        && metadata.as_ref().is_some_and(|m| !m.supports_sandbox_id)
    {
        return Err(format!("--sandbox-id is not supported by provider '{name}'"));
    }
    Ok(())
}

/// `--rubric`, `--rubric-model` and `--rubric-max-iterations`, resolved.
struct RubricRun {
    rubric: Option<String>,
    model: Option<Arc<dyn langchain::language_models::ChatModel>>,
    max_iterations: Option<u32>,
    launch: LaunchSettings,
    mcp: Option<crate::mcp::LoadedMcp>,
}

/// The launch settings Python's `cli_main` resolves before it starts an
/// agent: the interpreter, `--allow-fs-tools`, the summary model and the
/// Auto classifier.
pub(crate) struct LaunchSettings {
    pub(crate) enable_interpreter: bool,
    pub(crate) interpreter: crate::interpreter::InterpreterConfig,
    pub(crate) fs_tools: Option<Vec<String>>,
    pub(crate) summarization_model: Option<String>,
    /// The classifier from `--auto-classifier-model` or the configuration
    /// (Python's launch-time `auto_classifier_model`), before the
    /// provider's default.
    pub(crate) auto_classifier_model: Option<String>,
    /// A configured classifier was ignored.
    pub(crate) auto_classifier_problem: bool,
    /// The provider default chosen with the first agent's provider, as
    /// Python resolves it once at launch.
    pub(crate) auto_classifier_default: std::sync::OnceLock<Option<String>>,
    /// `resolve_auto_classifier_timeout()`.
    pub(crate) auto_classifier_timeout: f64,
    /// Python's `is_memory_auto_save_enabled()` (`memory.auto_save`).
    pub(crate) memory_auto_save: bool,
}

impl LaunchSettings {
    /// Applies the settings to agent options. Interactive agents get
    /// classifier-backed Auto, as Python's server sets `auto_mode_enabled`
    /// for interactive runs (a sandbox turns it off in the agent).
    pub(crate) fn apply(&self, options: &mut CliAgentOptions) {
        options.enable_interpreter = self.enable_interpreter;
        options.interpreter = self.interpreter.clone();
        options.fs_tools.clone_from(&self.fs_tools);
        options.summarization_model.clone_from(&self.summarization_model);
        options.auto_mode_enabled = options.interactive;
        options.auto_classifier_timeout = self.auto_classifier_timeout;
        options.auto_classifier_model = self.auto_classifier_for(options);
        options.memory_auto_save = self.memory_auto_save;
    }

    /// Python's `resolve_auto_classifier_model_for_provider` with the
    /// launch-time value.
    fn auto_classifier_for(&self, options: &CliAgentOptions) -> Option<String> {
        use crate::configuration::INHERIT_CLASSIFIER_MODEL;
        if let Some(spec) = &self.auto_classifier_model {
            return Some(spec.clone());
        }
        if self.auto_classifier_problem {
            return Some(INHERIT_CLASSIFIER_MODEL.to_owned());
        }
        let provider = options.provider.clone().unwrap_or_default();
        let launch = self
            .auto_classifier_default
            .get_or_init(|| {
                crate::auto_mode::default_auto_classifier_model(&provider).map(str::to_owned)
            })
            .clone();
        let selected = launch.or_else(|| {
            crate::auto_mode::default_auto_classifier_model(&provider).map(str::to_owned)
        })?;
        if crate::auto_mode::classifier_policy_error(&selected, &options.env, &options.config)
            .is_some()
        {
            return Some(INHERIT_CLASSIFIER_MODEL.to_owned());
        }
        Some(selected)
    }
}

/// Python's `_resolve_summarization_model`, `_resolve_interpreter_enabled`,
/// `_parse_interpreter_tools_flag` and the interpreter warnings, in
/// `cli_main`'s order; `Err` is the exit code.
pub(crate) async fn resolve_launch_settings(
    args: &Args,
    paths: &Paths,
    env: &Env,
    cwd: &Path,
    io: &mut Io,
) -> Result<LaunchSettings, i32> {
    use crate::configuration::{
        ConfigSources, Resolver, TomlSnapshot, load_config_table, load_managed_snapshot,
    };
    let main = &args.main;
    let managed = load_managed_snapshot().await;
    let sources = ConfigSources {
        managed: TomlSnapshot::from_table("managed config", managed.data),
        user: TomlSnapshot::from_table("config.toml", load_config_table(&paths.config_file())),
        env,
        cli: Some(main),
        cwd: cwd.to_path_buf(),
        state_dir: Some(paths.state_dir()),
    };
    let resolver = Resolver::new(sources);
    let width = crate::config_cmd::rich_width(env);
    let summarization_model = crate::summarization::resolve_summarization_model(
        main.text("summarization_model"),
        &resolver,
    );
    let fs_tools = crate::interpreter::parse_allow_fs_tools_flag(
        main.text("allow_fs_tools"),
        &mut std::io::sink(),
    )?;
    let sandbox = main.text("sandbox").filter(|s| *s != "none");
    let enable_interpreter = crate::interpreter::resolve_interpreter_enabled(
        &resolver,
        sandbox,
        true,
        &mut *io.stdout,
        &mut *io.stderr,
        width,
    )?;
    let ptc = crate::interpreter::parse_interpreter_tools_flag(
        main.text("interpreter_tools"),
        &mut *io.stderr,
    )?;
    crate::interpreter::warn_if_interpreter_tools_without_interpreter(
        main.text("interpreter_tools"),
        enable_interpreter,
        &mut *io.stderr,
        width,
    );
    crate::interpreter::warn_if_interpreter_disabled_by_sandbox(
        &resolver,
        main.tri("interpreter"),
        sandbox,
        &mut *io.stderr,
        width,
    );
    let interpreter = crate::interpreter::InterpreterConfig::from_resolver(
        &resolver,
        ptc,
        false,
        &mut *io.stderr,
    );
    // Python's launch-time classifier resolution, before the provider's
    // default, which the first agent picks (see `LaunchSettings::apply`).
    let auto_classifier_model = crate::auto_mode::resolve_startup_auto_classifier_model(
        main.text("auto_classifier_model"),
        "",
        &resolver,
        env,
        &crate::config::Config::load(&paths.config_file()),
        &mut *io.stderr,
        width,
    );
    let (_, problem) = crate::auto_mode::resolve_auto_classifier_model_with_problem(&resolver, env);
    let _ = resolver.take_warnings();
    let auto_classifier_problem = main.text("auto_classifier_model").is_none() && problem.is_some();
    let auto_classifier_timeout = crate::auto_mode::auto_classifier_timeout(&resolver);
    let memory_auto_save = memory_auto_save_enabled(&resolver, &mut *io.stderr);
    Ok(LaunchSettings {
        enable_interpreter,
        interpreter,
        fs_tools,
        summarization_model,
        auto_classifier_model,
        auto_classifier_problem,
        auto_classifier_default: std::sync::OnceLock::new(),
        auto_classifier_timeout,
        memory_auto_save,
    })
}

/// [`memory_auto_save_enabled`] against the given managed snapshot, the
/// current `config.toml` and environment, as Python's server resolves it on
/// each graph build; warnings go to the log.
pub(crate) fn memory_auto_save_with(
    managed: crate::configuration::TomlSnapshot,
    paths: &Paths,
    env: &Env,
    cwd: &Path,
) -> bool {
    use crate::configuration::{ConfigSources, Resolver, TomlSnapshot, load_config_table};
    let resolver = Resolver::new(ConfigSources {
        managed,
        user: TomlSnapshot::from_table("config.toml", load_config_table(&paths.config_file())),
        env,
        cli: None,
        cwd: cwd.to_path_buf(),
        state_dir: Some(paths.state_dir()),
    });
    let mut log = Vec::new();
    let enabled = memory_auto_save_enabled(&resolver, &mut log);
    for line in String::from_utf8_lossy(&log).lines() {
        tracing::warn!("{line}");
    }
    enabled
}

/// Python's `is_memory_auto_save_enabled`: `memory.auto_save` from the
/// environment or `config.toml`, on by default.
pub(crate) fn memory_auto_save_enabled(
    resolver: &crate::configuration::Resolver<'_>,
    stderr: &mut dyn std::io::Write,
) -> bool {
    let Some(option) = crate::configuration::get_option("memory.auto_save") else {
        return true;
    };
    let resolved = resolver.get(option);
    resolver.emit_diagnostics(option, &resolved, true);
    for warning in resolver.take_warnings() {
        let _ = writeln!(stderr, "{warning}");
    }
    resolved.value.truthy()
}

/// What an interactive launch resolves before the session starts, Python's
/// `cli_main` before `run_textual_app`: the interpreter and summary
/// settings, the MCP tools (after the project trust prompt) and the hooks
/// (after the project hooks trust prompt). Apply it to every agent the
/// session builds with [`LaunchExtras::apply`].
pub struct LaunchExtras {
    /// Interpreter, `--allow-fs-tools` and summary model.
    pub(crate) settings: LaunchSettings,
    /// The loaded MCP tools; close with `mcp.sessions.cleanup()` at exit.
    pub mcp: crate::mcp::LoadedMcp,
    /// The launch's project-MCP trust decision, reused when `/reload`
    /// re-reads the MCP config (Python approves only at startup).
    pub mcp_trust: Option<bool>,
    /// The MCP tool timeout.
    pub mcp_tool_timeout: f64,
    /// Provider-side tool search over the MCP tools.
    pub mcp_provider_tool_search: bool,
    /// The session's hooks: call `on_session_start` / `on_user_prompt` /
    /// `notify` / `on_session_end` as Python's TUI does.
    pub hooks: crate::hooks::session::HooksManager,
}

impl LaunchExtras {
    /// Sets the agent options from the launch: interpreter, file tools,
    /// summary model, MCP tools and the hooks middleware.
    pub fn apply(&self, options: &mut CliAgentOptions) {
        self.settings.apply(options);
        options.mcp_tools = self.mcp.tools.iter().filter(|t| !t.skill_only()).cloned().collect();
        options.skill_tools = self.mcp.tools.iter().filter(|t| t.skill_only()).cloned().collect();
        options.mcp_tool_timeout = self.mcp_tool_timeout;
        options.mcp_provider_tool_search = self.mcp_provider_tool_search;
        options.hooks = self.hooks.runtime().map(|runtime| (runtime, self.hooks.identity()));
    }
}

/// The thread the hooks identity starts with: `-r ID`, or empty until the
/// session picks one.
fn thread_hint(args: &Args) -> String {
    args.main
        .text("resume_thread")
        .filter(|t| *t != "__MOST_RECENT__")
        .unwrap_or_default()
        .to_owned()
}

/// Python's `glyphs.separator`: `·`, or `|` with ASCII glyphs.
pub(crate) fn glyph_separator(glyphs: &Glyphs) -> &'static str {
    if glyphs.ellipsis == "..." { "|" } else { "\u{b7}" }
}

/// `--model-params` as Python's runtime `model_params` (empty when unset or
/// not a JSON object).
fn cli_model_params(args: &Args) -> serde_json::Map<String, serde_json::Value> {
    args.main
        .text("model_params")
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok())
        .and_then(|value| value.as_object().cloned())
        .unwrap_or_default()
}

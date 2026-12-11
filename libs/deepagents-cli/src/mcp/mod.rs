//! `dcode mcp` (Python's `client/commands/mcp.py` and
//! `mcp_login_service.py`), the project MCP trust prompt
//! (`main._check_mcp_project_trust`), and the MCP runtime of the agent.

pub mod auth;
pub mod config;
pub mod disabled;
pub mod middleware;
pub mod pyjson;
pub mod tools;
pub mod trust;

use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::commands::CommandContext;
use crate::env::Env;
use crate::paths::{Paths, py_repr};
use crate::stream::Io;

pub use middleware::{McpProviderToolSearch, McpToolMiddleware, provider_tool_search_enabled};
pub use tools::{
    LoadMcpError, LoadOptions, LoadedMcp, McpAgentTool, McpServerInfo, McpSessions, McpToolInfo,
    resolve_and_load_mcp_tools,
};

/// Runs `dcode mcp login` or `dcode mcp config`; the exit code.
pub async fn run_mcp_command(ctx: &CommandContext<'_>, io: &mut Io) -> i32 {
    match ctx.command {
        "mcp login" => {
            let own = ctx.ns.text("config_path").map(str::to_owned);
            let config_path = own.clone().or_else(|| ctx.ns.text("mcp_config").map(str::to_owned));
            if let (Some(path), None) = (&config_path, &own) {
                let _ = writeln!(io.stderr, "Using --mcp-config from top-level: {path}");
            }
            match ctx.ns.text("server") {
                Some(server) => run_mcp_login(ctx, io, server, config_path.as_deref()).await,
                None => run_mcp_login_list(ctx, io, config_path.as_deref()).await,
            }
        }
        "mcp config" => run_mcp_config(ctx.paths, ctx.cwd, io),
        other => {
            let _ = writeln!(
                io.stderr,
                "Error: '{} {other}' is not available in the Rust port of deepagents-code.",
                ctx.prog
            );
            1
        }
    }
}

/// Python's `run_mcp_config`.
pub fn run_mcp_config(paths: &Paths, cwd: &Path, io: &mut Io) -> i32 {
    let root = config::project_config_base(cwd);
    let user = config::user_mcp_config_file(paths);
    let rows = [
        (paths.display(&user), "user-level", user.is_file()),
        (
            config::PROJECT_DISCOVERY_ROWS[0].0.to_owned(),
            config::PROJECT_DISCOVERY_ROWS[0].1,
            root.join(".deepagents").join(".mcp.json").is_file(),
        ),
        (
            config::PROJECT_DISCOVERY_ROWS[1].0.to_owned(),
            config::PROJECT_DISCOVERY_ROWS[1].1,
            root.join(".mcp.json").is_file(),
        ),
    ];
    let width = rows.iter().map(|(d, _, _)| d.chars().count()).max().unwrap_or(0);
    let out = &mut io.stdout;
    let _ = writeln!(out, "MCP config discovery paths (lowest to highest precedence):");
    for (display, label, exists) in &rows {
        let marker = if *exists { "found" } else { "missing" };
        let pad = width - display.chars().count();
        let _ = writeln!(out, "  [{marker:>7}]  {display}{}  ({label})", " ".repeat(pad));
    }
    let _ = writeln!(out);
    let _ = writeln!(out, "<project-root> = nearest ancestor with `.git`, else current directory.");
    let _ = writeln!(
        out,
        "Override via `--mcp-config <path>` at the top level or on `dcode mcp login <server>`."
    );
    0
}

// ---------------------------------------------------------------------------
// Login service, Python's `mcp_login_service.py`
// ---------------------------------------------------------------------------

/// Python's `ConfigErrorKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigErrorKind {
    /// `--mcp-config` could not be loaded.
    ExplicitLoadFailed,
    /// Nothing was discovered.
    NoConfigFound,
    /// Nothing discovered could be used.
    NoUsableConfig,
    /// The server is not configured.
    UnknownServer,
    /// The server's entry is invalid.
    InvalidServerConfig,
}

/// Notices shared by resolutions and errors.
#[derive(Debug, Clone, Default)]
pub struct ResolutionNotices {
    /// Project configs with skipped servers.
    pub untrusted_project_paths: Vec<PathBuf>,
    /// Names of the ignored legacy allow list.
    pub legacy_ignored: Vec<String>,
    /// The unreadable trust policy.
    pub policy_error: Option<String>,
    /// The removed env variable is set.
    pub legacy_env_ignored: bool,
    /// Malformed approval rows.
    pub malformed_approvals: usize,
}

/// Python's `ConfigResolutionError`.
#[derive(Debug, Clone)]
pub struct ConfigResolutionError {
    /// Why.
    pub kind: ConfigErrorKind,
    /// Shown to the user.
    pub message: String,
    /// Notices.
    pub notices: ResolutionNotices,
}

/// Python's `ConfigResolution`.
#[derive(Debug, Clone)]
pub struct ConfigResolution {
    /// The merged `mcpServers`.
    pub servers: Map<String, Value>,
    /// Paths merged, in precedence order.
    pub used_paths: Vec<PathBuf>,
    /// Notices.
    pub notices: ResolutionNotices,
    /// Discovered configs that failed to load.
    pub load_errors: Vec<(PathBuf, String)>,
}

impl ConfigResolution {
    fn search_label(&self) -> String {
        self.used_paths.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")
    }
}

fn policy_error_message(paths: &Paths, policy_error: &str) -> String {
    format!(
        "Refusing to trust project MCP servers: {policy_error}. Fix {}, or pass --mcp-config \
         <path> to load a file explicitly.",
        paths.display(&paths.config_file())
    )
}

/// Python's `resolve_mcp_config`.
///
/// # Errors
///
/// Why no usable config could be assembled.
pub fn resolve_mcp_config(
    paths: &Paths,
    env: &Env,
    cwd: &Path,
    config_path: Option<&str>,
    trust_project_mcp: Option<bool>,
) -> Result<ConfigResolution, ConfigResolutionError> {
    if let Some(path) = config_path {
        return match config::load_mcp_config_in(path, cwd) {
            Ok(loaded) => Ok(ConfigResolution {
                servers: config::servers_of(&loaded),
                used_paths: vec![PathBuf::from(path)],
                notices: ResolutionNotices::default(),
                load_errors: Vec::new(),
            }),
            Err(e) => Err(ConfigResolutionError {
                kind: ConfigErrorKind::ExplicitLoadFailed,
                message: format!("Failed to load MCP config {path}: {e}"),
                notices: ResolutionNotices::default(),
            }),
        };
    }
    let project_root = config::project_config_base(cwd);
    let found = config::discover_mcp_config_sources(paths, &project_root);
    if found.is_empty() {
        return Err(ConfigResolutionError {
            kind: ConfigErrorKind::NoConfigFound,
            message: "No MCP config file found in any auto-discovered location. Pass \
                      --mcp-config <path>, or run `dcode mcp login --help` to see the search \
                      paths and config format."
                .into(),
            notices: ResolutionNotices::default(),
        });
    }
    let sources = config::ConfigSources::from_sources(&found);
    let mut configs: Vec<Value> = Vec::new();
    let mut used_paths: Vec<PathBuf> = Vec::new();
    let mut load_errors: Vec<(PathBuf, String)> = Vec::new();
    let mut notices = ResolutionNotices::default();
    for path in &sources.user_paths {
        match config::load_mcp_config_with_error(path) {
            (Some(loaded), _) => {
                configs.push(loaded);
                used_paths.push(path.clone());
            }
            (None, Some(error)) => load_errors.push((path.clone(), error)),
            (None, None) => {}
        }
    }
    if !sources.project_paths.is_empty() {
        let lists = trust::load_trust_lists(&paths.config_file(), env);
        notices.legacy_ignored = lists.legacy_ignored.iter().cloned().collect();
        notices.legacy_env_ignored = lists.legacy_env_ignored;
        notices.malformed_approvals = lists.malformed_approvals;
        notices.policy_error = lists.read_error.clone();
        let config_trusted = trust_project_mcp == Some(true) && !lists.load_failed();
        let mut loaded_projects = Vec::new();
        for path in &sources.project_paths {
            match config::load_mcp_config_top_level_with_error(path) {
                (Some(loaded), _) => loaded_projects.push((path.clone(), loaded)),
                (None, Some(error)) => load_errors.push((path.clone(), error)),
                (None, None) => {}
            }
        }
        if !loaded_projects.is_empty() {
            let (servers, server_sources) =
                config::merge_mcp_configs_with_sources(&loaded_projects);
            let mut kept = Map::new();
            for (name, server) in &servers {
                let source = &server_sources[name];
                let root = sources
                    .project_roots
                    .get(source)
                    .cloned()
                    .unwrap_or_else(|| project_root.clone());
                let one: Map<String, Value> =
                    [(name.clone(), server.clone())].into_iter().collect();
                kept.extend(trust::filter_trusted_project_servers(
                    &one,
                    &lists,
                    &root,
                    config_trusted,
                    env,
                ));
            }
            if !kept.is_empty() {
                let (valid, errors) = config::drop_invalid_mcp_config_servers(&kept);
                for (name, error) in errors {
                    load_errors.push((server_sources[&name].clone(), error));
                }
                if !valid.is_empty() {
                    let kept_sources: Vec<&PathBuf> =
                        valid.keys().map(|n| &server_sources[n]).collect();
                    used_paths.extend(
                        sources.project_paths.iter().filter(|p| kept_sources.contains(p)).cloned(),
                    );
                    configs.push(serde_json::json!({ "mcpServers": valid }));
                }
            }
            let dropped: Vec<&PathBuf> = servers
                .keys()
                .filter(|n| !kept.contains_key(*n))
                .map(|n| &server_sources[n])
                .collect();
            notices.untrusted_project_paths =
                sources.project_paths.iter().filter(|p| dropped.contains(p)).cloned().collect();
        }
    }
    if configs.is_empty() {
        let message = if let Some(error) = &notices.policy_error {
            policy_error_message(paths, error)
        } else if !load_errors.is_empty() {
            let detail = load_errors
                .iter()
                .map(|(p, e)| format!("{}: {e}", p.display()))
                .collect::<Vec<_>>()
                .join("; ");
            format!("No usable MCP config found (load errors: {detail})")
        } else {
            let labels: Vec<String> = found.iter().map(|s| s.path.display().to_string()).collect();
            format!("No usable MCP config found in: {}", labels.join(", "))
        };
        return Err(ConfigResolutionError {
            kind: ConfigErrorKind::NoUsableConfig,
            message,
            notices,
        });
    }
    Ok(ConfigResolution {
        servers: config::merge_mcp_configs(&configs),
        used_paths,
        notices,
        load_errors,
    })
}

/// Python's `select_server`: the validated entry of `server`.
///
/// # Errors
///
/// An unknown or invalid server.
pub fn select_server(
    resolution: &ConfigResolution,
    server: &str,
) -> Result<Map<String, Value>, ConfigResolutionError> {
    let Some(entry) = resolution.servers.get(server) else {
        let mut known: Vec<&String> = resolution.servers.keys().collect();
        known.sort();
        let known = known.iter().map(|k| py_repr(k)).collect::<Vec<_>>().join(", ");
        return Err(ConfigResolutionError {
            kind: ConfigErrorKind::UnknownServer,
            message: format!(
                "Server {} not found in {}. Known servers: [{known}]",
                py_repr(server),
                resolution.search_label()
            ),
            notices: ResolutionNotices::default(),
        });
    };
    if let Err(e) = config::validate_server_config(server, entry) {
        return Err(ConfigResolutionError {
            kind: ConfigErrorKind::InvalidServerConfig,
            message: format!("Invalid MCP server config for {}: {e}", py_repr(server)),
            notices: ResolutionNotices::default(),
        });
    }
    Ok(entry.as_object().cloned().unwrap_or_default())
}

fn untrusted_notice(paths: &[PathBuf]) -> Option<String> {
    (!paths.is_empty()).then(|| {
        format!(
            "Skipping untrusted project MCP server entries (not yet approved or disabled): {}. \
             Approve them by running `dcode` in this project, or pass --mcp-config <path> to use \
             the file explicitly.",
            paths.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ")
        )
    })
}

fn shared_notices(notices: &ResolutionNotices) -> Vec<String> {
    let mut out = Vec::new();
    if !notices.legacy_ignored.is_empty() {
        let mut names = notices.legacy_ignored.clone();
        names.sort();
        out.push(format!(
            "[mcp].enabled_project_servers is no longer used; re-approve by running `dcode` in \
             this project to keep loading: {}",
            names.join(", ")
        ));
    }
    if notices.legacy_env_ignored {
        out.push(
            "DEEPAGENTS_CODE_ENABLED_PROJECT_MCP_SERVERS is no longer used; it was renamed to \
             DEEPAGENTS_CODE_DANGEROUSLY_ENABLE_PROJECT_MCP_SERVERS"
                .into(),
        );
    }
    if notices.malformed_approvals > 0 {
        let count = notices.malformed_approvals;
        let word = if count == 1 { "entry" } else { "entries" };
        out.push(format!(
            "{count} [mcp].enabled_project_server_approvals {word} could not be read and were \
             ignored; re-approve by running `dcode` in this project to keep loading affected \
             servers"
        ));
    }
    out
}

fn print_resolution_notices(paths: &Paths, resolution: &ConfigResolution, io: &mut Io) {
    let notices = &resolution.notices;
    if let Some(error) = &notices.policy_error {
        let _ = writeln!(io.stderr, "{}", policy_error_message(paths, error));
    } else if let Some(notice) = untrusted_notice(&notices.untrusted_project_paths) {
        let _ = writeln!(io.stderr, "{notice}");
    }
    for notice in shared_notices(notices) {
        let _ = writeln!(io.stderr, "{notice}");
    }
    if !resolution.load_errors.is_empty() {
        let lines: Vec<String> = resolution
            .load_errors
            .iter()
            .map(|(p, e)| format!("Ignoring MCP config {}: {e}", p.display()))
            .collect();
        let _ = writeln!(io.stderr, "{}", lines.join("\n"));
    }
}

fn print_resolution_error(error: &ConfigResolutionError, io: &mut Io) {
    if error.notices.policy_error.is_none()
        && let Some(notice) = untrusted_notice(&error.notices.untrusted_project_paths)
    {
        let _ = writeln!(io.stderr, "{notice}");
    }
    for notice in shared_notices(&error.notices) {
        let _ = writeln!(io.stderr, "{notice}");
    }
    let _ = writeln!(io.stderr, "{}", error.message);
}

fn resolution_exit(error: &ConfigResolutionError) -> i32 {
    if error.kind == ConfigErrorKind::NoConfigFound { 2 } else { 1 }
}

/// Python's `run_mcp_login_list`.
pub async fn run_mcp_login_list(
    ctx: &CommandContext<'_>,
    io: &mut Io,
    config_path: Option<&str>,
) -> i32 {
    let resolution = match resolve_mcp_config(ctx.paths, ctx.env, ctx.cwd, config_path, None) {
        Ok(r) => r,
        Err(e) => {
            print_resolution_error(&e, io);
            return resolution_exit(&e);
        }
    };
    print_resolution_notices(ctx.paths, &resolution, io);
    let (valid, errors) = config::drop_invalid_mcp_config_servers(&resolution.servers);
    for (name, error) in &errors {
        let _ = writeln!(io.stderr, "Invalid MCP server config for {}: {error}", py_repr(name));
    }
    let mut needs_login = Vec::new();
    let mut unreadable = errors.len() + resolution.load_errors.len();
    for (name, server) in &valid {
        let Some(server) = server.as_object() else { continue };
        if server.get("auth").and_then(Value::as_str) != Some("oauth") {
            continue;
        }
        let resolved = match config::resolve_mcp_server_env(name, server, ctx.env) {
            Ok(r) => r,
            Err(e) => {
                let _ = writeln!(io.stderr, "Invalid MCP server config for {}: {e}", py_repr(name));
                unreadable += 1;
                continue;
            }
        };
        let url = resolved.get("url").and_then(Value::as_str).unwrap_or_default();
        let client_id =
            resolved.get("oauth").and_then(|o| o.get("client_id")).and_then(Value::as_str);
        let tokens = auth::TokenStorage::new(ctx.paths, name, Some(url), client_id)
            .map_err(auth::LoginFailure::new_value_error)
            .and_then(|storage| storage.get_tokens());
        match tokens {
            Ok(None) => needs_login.push(name.clone()),
            Ok(Some(_)) => {}
            Err(failure) => {
                let detail =
                    if failure.chain.first().is_some_and(|c| c == "RuntimeError" || c == "OSError")
                    {
                        failure.message.clone()
                    } else {
                        auth::format_login_failure(&failure, false)
                    };
                let _ = writeln!(
                    io.stderr,
                    "Could not read login state for {}: {detail}",
                    py_repr(name)
                );
                unreadable += 1;
            }
        }
    }
    let out = &mut io.stdout;
    if !needs_login.is_empty() {
        let _ = writeln!(out, "MCP servers needing login:");
        for name in &needs_login {
            let _ = writeln!(out, "  {name}");
        }
        let _ = writeln!(out);
        let _ = writeln!(out, "Run `{} mcp login <server>` to authenticate.", ctx.prog);
    } else if unreadable == 0 {
        let _ = writeln!(out, "No MCP servers need login.");
    }
    if unreadable > 0 {
        if !needs_login.is_empty() {
            let _ = writeln!(out);
        }
        let _ = writeln!(out, "{unreadable} server(s) could not be checked; see errors above.");
        return 1;
    }
    0
}

/// Python's `run_mcp_login`.
pub async fn run_mcp_login(
    ctx: &CommandContext<'_>,
    io: &mut Io,
    server: &str,
    config_path: Option<&str>,
) -> i32 {
    let resolution = match resolve_mcp_config(ctx.paths, ctx.env, ctx.cwd, config_path, None) {
        Ok(r) => r,
        Err(e) => {
            print_resolution_error(&e, io);
            return resolution_exit(&e);
        }
    };
    print_resolution_notices(ctx.paths, &resolution, io);
    let selected = match select_server(&resolution, server) {
        Ok(s) => s,
        Err(e) => {
            let _ = writeln!(io.stderr, "{}", e.message);
            return 1;
        }
    };
    let result = {
        let mut ui = auth::CliOAuthInteraction {
            out: &mut *io.stdout,
            input: auth::InputLines::from_stdin(ctx.stdin),
        };
        auth::login(ctx.paths, ctx.env, server, &selected, &mut ui).await
    };
    match result {
        Ok(()) => 0,
        Err(failure) => {
            if let auth::FailureKind::Permission(detail) = &failure.kind {
                let store = ctx.paths.display(&auth::token_store_dir(ctx.paths));
                let _ = writeln!(
                    io.stderr,
                    "Login failed: cannot write to the MCP tokens store ({detail}). Check \
                     permissions on {store} and retry `dcode mcp login {server}`."
                );
                return 1;
            }
            let _ =
                writeln!(io.stderr, "Login failed: {}", auth::format_login_failure(&failure, true));
            1
        }
    }
}

// ---------------------------------------------------------------------------
// Project trust prompt, Python's `main._check_mcp_project_trust`
// ---------------------------------------------------------------------------

/// Python's `_check_mcp_project_trust` results.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrustDecision {
    /// No project servers to decide about (`None`).
    NoDecision,
    /// Allow project servers (`True`).
    Allow,
    /// Deny them (`False`).
    Deny,
    /// Ctrl+C: exit 130.
    Interrupted,
    /// Aborted: print "Aborted; no project MCP servers loaded." and stop.
    Cancelled,
}

impl TrustDecision {
    /// The `trust_project_mcp` value for [`LoadOptions`].
    pub fn as_trust_flag(self) -> Option<bool> {
        match self {
            Self::Allow => Some(true),
            Self::Deny => Some(false),
            _ => None,
        }
    }
}

/// Python's `_check_mcp_project_trust` with the text prompt (Python's
/// fallback when its arrow-key pickers cannot run). Prompts go to `err`;
/// answers come from `input`.
pub async fn check_mcp_project_trust(
    paths: &Paths,
    env: &Env,
    cwd: &Path,
    trust_flag: bool,
    glyph_separator: &str,
    err: &mut (dyn Write + Send),
    input: &mut auth::InputLines,
) -> TrustDecision {
    let project_root = config::project_config_base(cwd);
    let found = config::discover_mcp_config_sources(paths, &project_root);
    let project_configs = config::ConfigSources::from_sources(&found).project_paths;
    if project_configs.is_empty() {
        return TrustDecision::NoDecision;
    }
    let config_file = paths.config_file();
    let lists = trust::load_trust_lists(&config_file, env);
    let merged = config::load_merged_mcp_configs_lenient(&project_configs, &lists.disabled)
        .unwrap_or_default();
    let all_servers = config::extract_project_server_summaries(&merged);
    if all_servers.is_empty() {
        return TrustDecision::NoDecision;
    }
    if trust_flag {
        return TrustDecision::Allow;
    }
    let prompt_servers: Vec<&config::ProjectServerSummary> = all_servers
        .iter()
        .filter(|s| !lists.disabled.contains(&s.name))
        .filter(|s| {
            let server = merged.get(&s.name).cloned().unwrap_or_else(|| Value::Object(Map::new()));
            !lists.is_enabled(&s.name, &project_root, &server, env)
        })
        .collect();
    if let Some(error) = &lists.read_error {
        let _ = writeln!(err, "Warning: {error}; treating project MCP servers as untrusted.");
        return TrustDecision::Deny;
    }
    if prompt_servers.is_empty() {
        return TrustDecision::NoDecision;
    }
    let _ = writeln!(err);
    let _ = writeln!(err, "Approve project MCP servers:");
    let sources = config::resolve_mcp_server_sources(&project_configs);
    for s in &prompt_servers {
        let _ = writeln!(err, "  \"{}\" ({}):  {}", s.name, s.kind, s.summary);
        if s.summary.contains("${") {
            let effective = config::preview_env_interpolation(&s.summary, env);
            if effective != s.summary {
                let verb = if s.kind == "stdio" { "runs" } else { "connects to" };
                let _ = writeln!(err, "    {verb}: {effective}");
            }
        }
        if let Some(source) = sources.get(&s.name) {
            let _ = writeln!(err, "    from {}", paths.display(source));
        }
    }
    if crate::paths::find_project_root(cwd).is_none()
        && prompt_servers.iter().any(|s| {
            sources.get(&s.name).is_some_and(|p| config::is_user_mcp_config_path(paths, p))
        })
    {
        let _ = writeln!(
            err,
            "  This is your user MCP config. It is gated as a project config because {} is not \
             in a git repository; start inside a repository to load it without approval.",
            paths.display(&project_root)
        );
    }
    let _ = writeln!(err);
    let count = prompt_servers.len();
    let noun = if count == 1 { "server" } else { "servers" };
    let sep = format!(" {glyph_separator} ");
    let choices = [
        "Allow once [y]",
        "Allow for this project — until changed [r]",
        "Deny for this session [N]",
        "Always deny selected names — across all projects [d]",
    ]
    .join(&sep);
    let _ = writeln!(err, "{choices}");
    let _ = write!(err, "Choose [y/r/N/d]: ");
    let _ = err.flush();
    let answer = input.read_line().await.map(|a| a.trim().to_lowercase());
    let action = match answer.as_deref() {
        None => "deny",
        Some("d" | "always deny") => "always_deny",
        Some("y" | "yes") => "allow_once",
        Some("r" | "remember" | "a" | "always") => "remember",
        Some(_) => "deny",
    };
    match action {
        "deny" => {
            let _ = writeln!(err, "Denied {count} project MCP {noun}.");
            return TrustDecision::Deny;
        }
        "allow_once" => {
            let _ = writeln!(
                err,
                "Allowing {count} project MCP {noun} for this session; remembering 0."
            );
            return TrustDecision::Allow;
        }
        _ => {}
    }
    let deny = action == "always_deny";
    let mut names: Vec<String> = prompt_servers.iter().map(|s| s.name.clone()).collect();
    if names.len() > 1 {
        let _ = writeln!(err);
        for (index, s) in prompt_servers.iter().enumerate() {
            let _ = writeln!(err, "  {}. \"{}\" ({}):  {}", index + 1, s.name, s.kind, s.summary);
        }
        let verb = if deny { "always deny across all projects" } else { "remember" };
        let _ = write!(err, "Enter numbers to {verb} (e.g. 1,3), 'all', or blank to abort: ");
        let _ = err.flush();
        let Some(raw) = input.read_line().await else { return TrustDecision::Cancelled };
        if raw.trim().is_empty() {
            return TrustDecision::Cancelled;
        }
        if !matches!(raw.trim().to_lowercase().as_str(), "a" | "all") {
            let mut picked: Vec<usize> = Vec::new();
            for token in raw.replace(',', " ").split_whitespace() {
                if let Ok(index) = token.parse::<usize>()
                    && (1..=names.len()).contains(&index)
                    && !picked.contains(&index)
                {
                    picked.push(index);
                }
            }
            names = picked.into_iter().map(|i| names[i - 1].clone()).collect();
        }
    }
    if names.is_empty() {
        let _ = writeln!(err, "No servers selected; denied {count} project MCP {noun}.");
        return TrustDecision::Deny;
    }
    if deny {
        let saved = trust::add_disabled_project_mcp_servers(&names, &config_file);
        if !saved {
            let _ = writeln!(
                err,
                "Denied for this session, but the choice could not be remembered — you'll be \
                 asked again next time."
            );
        }
        let _ = writeln!(
            err,
            "Denied {count} project MCP {noun} for this session; always denying {} selected \
             names across all projects. To undo, edit mcp.disabled_project_servers in \
             ~/.deepagents/config.toml.",
            if saved { names.len() } else { 0 }
        );
        return TrustDecision::Deny;
    }
    let saved =
        trust::add_enabled_project_mcp_servers(&names, &config_file, &project_root, &merged, env);
    if !saved {
        let _ = writeln!(
            err,
            "Approved for this session, but the choice could not be remembered — you'll be \
             asked again next time."
        );
    }
    let _ = writeln!(
        err,
        "Allowing {count} project MCP {noun} for this session; remembering {} for this project.",
        if saved { names.len() } else { 0 }
    );
    TrustDecision::Allow
}

/// Python's `server_info` payload of `resolve_and_load_mcp_tools` as JSON
/// (`dataclasses.asdict`).
pub fn server_infos_json(infos: &[McpServerInfo]) -> Value {
    serde_json::to_value(infos).unwrap_or(Value::Null)
}

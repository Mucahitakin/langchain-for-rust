//! `dcode tools`, Python's `client/commands/tools.py`, with the tool catalog
//! (`tool_catalog.py`) and the managed ripgrep installer (`managed_tools.py`).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::commands::CommandContext;
use crate::env::Env;
use crate::mcp::{LoadOptions, McpServerInfo, resolve_and_load_mcp_tools};
use crate::paths::{DEFAULT_AGENT_NAME, Paths, validate_agent_name};
use crate::stream::Io;

/// Runs the command; the exit code.
pub async fn run_tools_command(ctx: &CommandContext<'_>, io: &mut Io) -> i32 {
    match ctx.command {
        "tools install" => run_tools_install(ctx, io).await,
        "tools list" => run_tools_list(ctx, io).await,
        _ => {
            let text = crate::help::screen("tools", ctx.paths, ctx.prog, ctx.width);
            let _ = write!(io.stdout, "{text}");
            0
        }
    }
}

// ---------------------------------------------------------------------------
// Catalog, Python's `tool_catalog.py`
// ---------------------------------------------------------------------------

/// The group of the agent's own tools.
pub const BUILT_IN_GROUP: &str = "Built-in";

/// Python's `ToolEntry`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolEntry {
    /// Name.
    pub name: String,
    /// First line of the description.
    pub description: String,
}

/// Python's `ToolGroup`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolGroup {
    /// `Built-in` or the server name.
    pub label: String,
    /// `built-in` or `mcp`.
    pub source: &'static str,
    /// The tools.
    pub tools: Vec<ToolEntry>,
}

/// Python's `UnavailableServer`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnavailableServer {
    /// Server name.
    pub name: String,
    /// Non-`ok` status.
    pub status: String,
    /// Why.
    pub detail: String,
}

/// Python's `ToolCatalog`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ToolCatalog {
    /// Groups, built-in first.
    pub groups: Vec<ToolGroup>,
    /// Servers without tools.
    pub unavailable: Vec<UnavailableServer>,
    /// Discovery failure notice.
    pub mcp_error: Option<String>,
}

/// Python's `_first_line`.
pub fn first_line(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .unwrap_or_default()
}

/// Python's `unavailable_server_display`.
pub fn unavailable_server_display(server: &UnavailableServer) -> (String, String) {
    if server.status == "disabled" {
        let status = if server.detail.is_empty() {
            "disabled by user".to_owned()
        } else {
            server.detail.clone()
        };
        return (status, String::new());
    }
    (server.status.clone(), server.detail.clone())
}

/// Python's `split_mcp_server_info`.
pub fn split_mcp_server_info(infos: &[McpServerInfo]) -> (Vec<ToolGroup>, Vec<UnavailableServer>) {
    let mut groups = Vec::new();
    let mut unavailable = Vec::new();
    for server in infos {
        if !server.tools.is_empty() {
            groups.push(ToolGroup {
                label: server.name.clone(),
                source: "mcp",
                tools: server
                    .tools
                    .iter()
                    .map(|t| ToolEntry {
                        name: t.name.clone(),
                        description: first_line(&t.description),
                    })
                    .collect(),
            });
        } else if server.status != "ok" {
            let mut detail = server.error.clone().unwrap_or_default();
            if server.status == "disabled" && !server.pending_reconnect {
                detail.clear();
            }
            unavailable.push(UnavailableServer {
                name: server.name.clone(),
                status: server.status.clone(),
                detail,
            });
        }
    }
    (groups, unavailable)
}

/// Python's `collect_built_in_tools`: builds the agent with a stand-in model
/// and reads the tools the model is offered.
///
/// # Errors
///
/// When the agent cannot be built.
pub async fn collect_built_in_tools(
    paths: &Paths,
    env: &Env,
    config: &crate::config::Config,
    cwd: &Path,
    assistant_id: &str,
    prog: &str,
) -> Result<Vec<ToolEntry>, String> {
    collect_built_in_tools_with(paths, env, config, cwd, assistant_id, prog, false, None).await
}

/// The tool definitions of Python's `collect_built_in_tools`: a catalog
/// agent compiled with a fake model, its first request read back.
#[allow(clippy::too_many_arguments)]
async fn built_in_tool_definitions(
    paths: &Paths,
    env: &Env,
    config: &crate::config::Config,
    cwd: &Path,
    assistant_id: &str,
    prog: &str,
    enable_interpreter: bool,
    fs_tools: Option<Vec<String>>,
) -> Result<Vec<langchain_core::tools::ToolDefinition>, String> {
    use langchain_core::testing::FakeChatModel;
    let model = Arc::new(FakeChatModel::new([Ok(langchain_core::AiMessage::new(""))]));
    let mut options = crate::agent::CliAgentOptions::new(
        Arc::clone(&model) as Arc<dyn langchain::language_models::ChatModel>,
        assistant_id,
        paths.clone(),
        cwd.to_path_buf(),
    );
    options.cli_name = prog.to_owned();
    options.tavily_api_key =
        env.resolve("TAVILY_API_KEY").filter(|k| !k.trim().is_empty()).map(str::to_owned);
    options.env = env.clone();
    options.config = config.clone();
    options.enable_interpreter = enable_interpreter;
    options.fs_tools.clone_from(&fs_tools);
    let agent = crate::agent::create_cli_agent(&options)?;
    let _outcome = agent
        .invoke(vec![langchain::Message::human("catalog")], &langgraph::RunConfig::default())
        .await
        .map_err(|e| e.to_string())?;
    let request = model
        .requests()
        .into_iter()
        .next()
        .ok_or("Compiled agent does not expose a LangGraph tool node")?;
    Ok(request.tools.clone())
}

/// Python's `collect_built_in_tools` with explicit inputs.
///
/// # Errors
///
/// When the catalog agent cannot be built or run.
#[allow(clippy::too_many_arguments)]
pub async fn collect_built_in_tools_with(
    paths: &Paths,
    env: &Env,
    config: &crate::config::Config,
    cwd: &Path,
    assistant_id: &str,
    prog: &str,
    enable_interpreter: bool,
    fs_tools: Option<Vec<String>>,
) -> Result<Vec<ToolEntry>, String> {
    let tools = built_in_tool_definitions(
        paths,
        env,
        config,
        cwd,
        assistant_id,
        prog,
        enable_interpreter,
        fs_tools,
    )
    .await?;
    Ok(tools
        .iter()
        .map(|t| ToolEntry { name: t.name.clone(), description: first_line(&t.description) })
        .collect())
}

/// The built-in tools' schemas as Python's `convert_to_openai_tool` gives
/// them (`ToolEntry.schema`).
///
/// # Errors
///
/// When the catalog agent cannot be built or run.
#[allow(clippy::too_many_arguments)]
pub async fn collect_built_in_tool_schemas(
    paths: &Paths,
    env: &Env,
    config: &crate::config::Config,
    cwd: &Path,
    assistant_id: &str,
    prog: &str,
    enable_interpreter: bool,
    fs_tools: Option<Vec<String>>,
) -> Result<Vec<Value>, String> {
    let tools = built_in_tool_definitions(
        paths,
        env,
        config,
        cwd,
        assistant_id,
        prog,
        enable_interpreter,
        fs_tools,
    )
    .await?;
    Ok(tools
        .iter()
        .map(|t| {
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            })
        })
        .collect())
}

/// Python's `collect_mcp_catalog`.
pub async fn collect_mcp_catalog(
    paths: &Paths,
    env: &Env,
    document: &Value,
    cwd: &Path,
    mcp_config_path: Option<&str>,
    trust_project_mcp: Option<bool>,
) -> (Vec<ToolGroup>, Vec<UnavailableServer>, Option<String>) {
    let options = LoadOptions {
        explicit_config_path: mcp_config_path.map(str::to_owned),
        no_mcp: false,
        trust_project_mcp,
        cwd: cwd.to_path_buf(),
        additional_configs: Vec::new(),
    };
    match resolve_and_load_mcp_tools(paths, env, document, &options).await {
        Ok(loaded) => {
            loaded.sessions.cleanup().await;
            let (groups, unavailable) = split_mcp_server_info(&loaded.server_infos);
            (groups, unavailable, None)
        }
        Err(e) => {
            tracing::warn!("MCP tool discovery failed for `tools list`: {e}");
            (
                Vec::new(),
                Vec::new(),
                Some("MCP discovery failed; showing built-in tools only.".into()),
            )
        }
    }
}

fn resolve_agent(ctx: &CommandContext<'_>) -> Result<String, String> {
    if let Some(agent) = ctx.ns.text("agent") {
        validate_agent_name(agent)?;
        return Ok(agent.to_owned());
    }
    let valid = |name: &String| {
        validate_agent_name(name).is_ok() && ctx.paths.root.join(name).join("AGENTS.md").is_file()
    };
    Ok(ctx
        .config
        .default_agent
        .clone()
        .filter(valid)
        .or_else(|| ctx.config.recent_agent.clone().filter(valid))
        .unwrap_or_else(|| DEFAULT_AGENT_NAME.into()))
}

async fn run_tools_list(ctx: &CommandContext<'_>, io: &mut Io) -> i32 {
    let mcp_config_path = ctx.ns.text("mcp_config").map(str::to_owned);
    let assistant_id = match resolve_agent(ctx) {
        Ok(a) => a,
        Err(e) => {
            let _ = writeln!(io.stderr, "Error: {e}");
            return 1;
        }
    };
    // Python's `_resolve_interpreter_enabled(args, strict=False)` and
    // `_parse_allow_fs_tools_flag`, as the launch resolves them.
    let enable_interpreter = {
        use crate::configuration::{
            ConfigSources, Resolver, TomlSnapshot, load_config_table, load_managed_snapshot,
        };
        let managed = load_managed_snapshot().await;
        let sources = ConfigSources {
            managed: TomlSnapshot::from_table("managed config", managed.data),
            user: TomlSnapshot::from_table(
                "config.toml",
                load_config_table(&ctx.paths.config_file()),
            ),
            env: ctx.env,
            cli: Some(ctx.ns),
            cwd: ctx.cwd.to_path_buf(),
            state_dir: Some(ctx.paths.state_dir()),
        };
        let resolver = Resolver::new(sources);
        let sandbox = ctx.ns.text("sandbox").filter(|s| *s != "none");
        crate::interpreter::resolve_interpreter_enabled(
            &resolver,
            sandbox,
            false,
            &mut std::io::sink(),
            &mut *io.stderr,
            ctx.width,
        )
        .unwrap_or(false)
    };
    let fs_tools = match crate::interpreter::parse_allow_fs_tools_flag(
        ctx.ns.text("allow_fs_tools"),
        &mut *io.stderr,
    ) {
        Ok(fs_tools) => fs_tools,
        Err(code) => return code,
    };
    let built_in = match collect_built_in_tools_with(
        ctx.paths,
        ctx.env,
        ctx.config,
        ctx.cwd,
        &assistant_id,
        ctx.prog,
        enable_interpreter,
        fs_tools,
    )
    .await
    {
        Ok(tools) => tools,
        Err(e) => {
            let _ = writeln!(io.stderr, "Error: {e}");
            return 1;
        }
    };
    let mut catalog = ToolCatalog {
        groups: vec![ToolGroup {
            label: BUILT_IN_GROUP.into(),
            source: "built-in",
            tools: built_in,
        }],
        ..ToolCatalog::default()
    };
    if !ctx.ns.flag("no_mcp") {
        let trust = ctx.ns.flag("trust_project_mcp").then_some(true);
        let (groups, unavailable, error) = collect_mcp_catalog(
            ctx.paths,
            ctx.env,
            &ctx.config.document,
            ctx.cwd,
            mcp_config_path.as_deref(),
            trust,
        )
        .await;
        catalog.groups.extend(groups);
        catalog.unavailable = unavailable;
        catalog.mcp_error = error;
    }
    let exit_code = i32::from(catalog.mcp_error.is_some() && mcp_config_path.is_some());
    if ctx.json_output {
        let tools: Vec<Value> = catalog
            .groups
            .iter()
            .flat_map(|g| {
                g.tools.iter().map(move |t| {
                    json!({"name": t.name, "description": t.description, "group": g.label, "source": g.source})
                })
            })
            .collect();
        let count = tools.len();
        let unavailable: Vec<Value> = catalog
            .unavailable
            .iter()
            .map(|s| json!({"name": s.name, "status": s.status, "detail": s.detail}))
            .collect();
        let _ = crate::output::write_json(
            &mut *io.stdout,
            "tools list",
            json!({"tools": tools, "count": count, "unavailable": unavailable, "mcp_error": catalog.mcp_error}),
        );
        return exit_code;
    }
    let text = render_catalog(&catalog, ctx.width, ctx.glyphs.ellipsis);
    let _ = write!(io.stdout, "{text}");
    exit_code
}

fn crop(line: &str, width: usize) -> String {
    line.chars().take(width).collect()
}

/// Python's `_truncate`.
pub fn truncate(text: &str, width: isize, ellipsis: &str) -> String {
    let len = text.chars().count();
    let Ok(width) = usize::try_from(width) else { return text.to_owned() };
    if width == 0 || len <= width {
        return text.to_owned();
    }
    let e = ellipsis.chars().count();
    if width <= e {
        return text.chars().take(width).collect();
    }
    let head: String = text.chars().take(width - e).collect();
    format!("{}{ellipsis}", head.trim_end())
}

/// Python's `_print_catalog` as text.
pub fn render_catalog(catalog: &ToolCatalog, width: usize, ellipsis: &str) -> String {
    let mut out = String::new();
    let total: usize = catalog.groups.iter().map(|g| g.tools.len()).sum();
    let noun = if total == 1 { "tool" } else { "tools" };
    out.push('\n');
    out.push_str(&crate::update::rich_wrap(&format!("{total} {noun} available"), width));
    out.push('\n');
    for group in &catalog.groups {
        if group.tools.is_empty() {
            continue;
        }
        let name_width = group.tools.iter().map(|t| t.name.chars().count()).max().unwrap_or(0);
        let desc_width = isize::try_from(width).unwrap_or(isize::MAX)
            - 4
            - isize::try_from(name_width).unwrap_or(0);
        out.push('\n');
        out.push_str(&crate::update::rich_wrap(&group.label, width));
        out.push('\n');
        for entry in &group.tools {
            let pad = name_width - entry.name.chars().count();
            let description = truncate(&entry.description, desc_width, ellipsis);
            let line = format!("  {}{}  {description}", entry.name, " ".repeat(pad));
            out.push_str(&crop(line.trim_end(), width));
            out.push('\n');
        }
    }
    if !catalog.unavailable.is_empty() {
        let name_width =
            catalog.unavailable.iter().map(|s| s.name.chars().count()).max().unwrap_or(0);
        out.push('\n');
        out.push_str("Unavailable MCP servers\n");
        for server in &catalog.unavailable {
            let pad = name_width - server.name.chars().count();
            let (status, detail) = unavailable_server_display(server);
            let detail = if detail.is_empty() { String::new() } else { format!(": {detail}") };
            let line = format!("  {}{}  {status}{detail}", server.name, " ".repeat(pad));
            out.push_str(&crop(line.trim_end(), width));
            out.push('\n');
        }
    }
    if let Some(error) = &catalog.mcp_error {
        out.push('\n');
        out.push_str(&crate::update::rich_wrap(&format!("Note: {error}"), width));
        out.push('\n');
    }
    out.push('\n');
    out
}

// ---------------------------------------------------------------------------
// `tools install`
// ---------------------------------------------------------------------------

fn emit_install_result(
    ctx: &CommandContext<'_>,
    io: &mut Io,
    status: &str,
    message: &str,
    path: Option<&Path>,
) -> i32 {
    let ok = status != "error";
    if ctx.json_output {
        let mut payload = serde_json::Map::new();
        payload.insert("status".into(), json!(status));
        payload.insert("ok".into(), json!(ok));
        payload.insert("message".into(), json!(message));
        if let Some(path) = path {
            payload.insert("path".into(), json!(path.display().to_string()));
        }
        let _ = crate::output::write_json(&mut *io.stdout, "tools install", Value::Object(payload));
    } else {
        let _ = writeln!(io.stdout, "{}", crate::update::rich_wrap(message, ctx.width));
    }
    i32::from(!ok)
}

async fn run_tools_install(ctx: &CommandContext<'_>, io: &mut Io) -> i32 {
    let installer = ripgrep::Installer::for_installation(ctx.paths, ctx.env);
    let managed_target = installer.managed_rg_path();
    match installer.ensure_ripgrep().await {
        Err(ripgrep::EnsureError::ChecksumMismatch(detail)) => {
            tracing::error!(
                "ripgrep install aborted: SHA-256 mismatch on downloaded archive: {detail}"
            );
            emit_install_result(
                ctx,
                io,
                "error",
                "ripgrep install aborted: the downloaded archive failed SHA-256 verification. \
                 Refusing to install.",
                None,
            )
        }
        Err(ripgrep::EnsureError::Unavailable { message, .. }) => {
            emit_install_result(ctx, io, "error", &message, None)
        }
        Ok(Some(installed)) => {
            let message = if installed == managed_target {
                format!(
                    "Managed ripgrep {} ready at {}",
                    ripgrep::RIPGREP_VERSION,
                    installed.display()
                )
            } else {
                format!("Using ripgrep already on PATH at {}", installed.display())
            };
            emit_install_result(ctx, io, "ok", &message, Some(&installed))
        }
        Ok(None) if installer.prefers_system() => emit_install_result(
            ctx,
            io,
            "skipped",
            "Skipped managed ripgrep install: DEEPAGENTS_CODE_RIPGREP_INSTALLER=system. Install \
             ripgrep with your package manager, or unset the variable to use the managed binary.",
            None,
        ),
        Ok(None) if installer.is_offline() => emit_install_result(
            ctx,
            io,
            "skipped",
            "Skipped managed ripgrep install: DEEPAGENTS_CODE_OFFLINE is set. Unset it to \
             download the managed binary.",
            None,
        ),
        Ok(None) => emit_install_result(
            ctx,
            io,
            "error",
            "Could not install ripgrep (download failure). See logs, or install ripgrep manually.",
            None,
        ),
    }
}

/// The managed ripgrep binary, Python's `managed_tools.py`.
pub mod ripgrep {
    use super::{Digest, Duration, Env, Path, PathBuf, Paths, Sha256};
    use std::io::Read;

    /// The pinned version.
    pub const RIPGREP_VERSION: &str = "14.1.1";
    /// Where releases are downloaded from.
    pub const RELEASE_URL_PREFIX: &str =
        "https://github.com/BurntSushi/ripgrep/releases/download/14.1.1";
    const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(120);

    /// Python's `RIPGREP_ASSETS`: archive name and its SHA-256.
    pub fn asset(platform: &str, arch: &str) -> Option<(String, &'static str)> {
        let (target, sha) = match (platform, arch) {
            ("darwin", "arm64") => (
                "aarch64-apple-darwin.tar.gz",
                "24ad76777745fbff131c8fbc466742b011f925bfa4fffa2ded6def23b5b937be",
            ),
            ("darwin", "x86_64") => (
                "x86_64-apple-darwin.tar.gz",
                "fc87e78f7cb3fea12d69072e7ef3b21509754717b746368fd40d88963630e2b3",
            ),
            ("linux", "arm64") => (
                "aarch64-unknown-linux-gnu.tar.gz",
                "c827481c4ff4ea10c9dc7a4022c8de5db34a5737cb74484d62eb94a95841ab2f",
            ),
            ("linux", "x86_64") => (
                "x86_64-unknown-linux-musl.tar.gz",
                "4cf9f2741e6c465ffdb7c26f38056a59e2a2544b51f7cc128ef28337eeae4d8e",
            ),
            ("win32", "arm64" | "x86_64") => (
                "x86_64-pc-windows-msvc.zip",
                "d0f534024c42afd6cb4d38907c25cd2b249b79bbe6cc1dbee8e3e37c2b6e25a1",
            ),
            _ => return None,
        };
        Some((format!("ripgrep-{RIPGREP_VERSION}-{target}"), sha))
    }

    /// Python's `RIPGREP_BINARY_SHA256`.
    pub fn binary_sha256(platform: &str, arch: &str) -> Option<&'static str> {
        Some(match (platform, arch) {
            ("darwin", "arm64") => {
                "0e0cb83f5195f1f51bb8feef1fff5b0b171e82bd1db6bd35deee701a3e7102f8"
            }
            ("darwin", "x86_64") => {
                "923dcc25cab57d33f4e7dd0476d4b74a554401a38817e246a8d6101dcd51c50f"
            }
            ("linux", "arm64") => {
                "e07d5c85fa9ca740ff4ab8bbac60a1e11c7a5ce242435f7820a03f7c20ef6276"
            }
            ("linux", "x86_64") => {
                "f401154e2393f9002ac77e419f9ee5521c18f4f8cd3e32293972f493ba06fce7"
            }
            ("win32", "arm64" | "x86_64") => {
                "f162b54de2adfc72d78adb1dbada2dedda111ae0a5e2f6e9500f4f909664c5d2"
            }
            _ => return None,
        })
    }

    /// Python's `sys.platform` of this build.
    pub fn current_platform() -> &'static str {
        match std::env::consts::OS {
            "windows" => "win32",
            "macos" => "darwin",
            "android" => "android",
            "linux" => "linux",
            other => other,
        }
    }

    /// Python's `_normalized_arch`.
    pub fn normalized_arch(raw: &str) -> Option<&'static str> {
        match raw.to_lowercase().as_str() {
            "aarch64" | "arm64" => Some("arm64"),
            "amd64" | "x86_64" | "x64" => Some("x86_64"),
            _ => None,
        }
    }

    /// Why `ensure_ripgrep` raised.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum EnsureError {
        /// `ChecksumMismatchError`.
        ChecksumMismatch(String),
        /// `ManagedToolUnavailableError`.
        Unavailable {
            /// `unsupported`, `artifact_not_found` or `permission_denied`.
            reason: &'static str,
            /// Shown to the user.
            message: String,
        },
    }

    enum InstallError {
        NotFound404,
        Download(String),
        Checksum(String),
        Archive(String),
        NoWritableBinDir,
        Permission,
        Os(String),
    }

    /// Settings of the installer; [`Installer::for_installation`] gives
    /// Python's.
    #[derive(Debug, Clone)]
    pub struct Installer {
        /// Python's `BIN_DIR` (installation `share/deepagents-code/bin`).
        pub bin_dir: PathBuf,
        /// Python's `FALLBACK_BIN_DIR` (`<profile>/bin`).
        pub fallback_bin_dir: PathBuf,
        /// Release download prefix.
        pub release_url_prefix: String,
        /// `win32`, `darwin`, `linux`, ...
        pub platform: String,
        /// Raw machine name.
        pub machine: String,
        /// The environment (`PATH`, opt-outs).
        pub env: Env,
        /// Archive name and SHA-256 to use instead of the pinned table (for
        /// mirrors and tests).
        pub asset_override: Option<(String, String)>,
    }

    impl Installer {
        /// Python's paths: `<prefix>/share/deepagents-code/bin`, where
        /// `<prefix>` is the directory above the executable's, then
        /// `<profile>/bin`.
        pub fn for_installation(paths: &Paths, env: &Env) -> Self {
            let prefix = std::env::current_exe()
                .ok()
                .and_then(|exe| exe.parent().and_then(Path::parent).map(Path::to_path_buf))
                .unwrap_or_else(|| paths.root.clone());
            Self {
                bin_dir: prefix.join("share").join("deepagents-code").join("bin"),
                fallback_bin_dir: paths.root.join("bin"),
                release_url_prefix: RELEASE_URL_PREFIX.to_owned(),
                platform: current_platform().to_owned(),
                machine: std::env::consts::ARCH.to_owned(),
                env: env.clone(),
                asset_override: None,
            }
        }

        fn rg_filename(&self) -> &'static str {
            if self.platform == "win32" { "rg.exe" } else { "rg" }
        }

        /// Python's `managed_rg_path`.
        pub fn managed_rg_path(&self) -> PathBuf {
            let candidates: Vec<PathBuf> = [&self.bin_dir, &self.fallback_bin_dir]
                .iter()
                .map(|d| d.join(self.rg_filename()))
                .collect();
            let existing: Vec<&PathBuf> =
                candidates.iter().filter(|c| c.metadata().is_ok()).collect();
            match existing.as_slice() {
                [] => candidates[0].clone(),
                [one] => (*one).clone(),
                many => many
                    .iter()
                    .find(|c| self.binary_is_current(c))
                    .map_or_else(|| many[0].clone(), |c| (*c).clone()),
            }
        }

        /// Python's `is_offline`.
        pub fn is_offline(&self) -> bool {
            crate::mcp::auth::env_truthy(&self.env, "DEEPAGENTS_CODE_OFFLINE")
        }

        /// Python's `prefers_system_ripgrep`.
        pub fn prefers_system(&self) -> bool {
            let raw = self
                .env
                .get("DEEPAGENTS_CODE_RIPGREP_INSTALLER")
                .unwrap_or_default()
                .trim()
                .to_lowercase();
            if !raw.is_empty() && raw != "system" && raw != "managed" {
                tracing::warn!(
                    "Unrecognized DEEPAGENTS_CODE_RIPGREP_INSTALLER={raw:?}; expected 'managed' or \
                     'system'. Defaulting to 'managed'."
                );
            }
            raw == "system"
        }

        fn arch(&self) -> Option<&'static str> {
            normalized_arch(&self.machine)
        }

        fn binary_is_verified(&self, binary: &Path) -> bool {
            let Some(expected) = self.arch().and_then(|a| binary_sha256(&self.platform, a)) else {
                return false;
            };
            sha256_file(binary).is_ok_and(|h| h == expected)
        }

        fn binary_is_current(&self, binary: &Path) -> bool {
            if !self.binary_is_verified(binary) {
                return false;
            }
            match std::process::Command::new(binary).arg("--version").output() {
                Ok(out) if out.status.success() => String::from_utf8_lossy(&out.stdout)
                    .lines()
                    .next()
                    .is_some_and(|l| l.contains(RIPGREP_VERSION)),
                _ => false,
            }
        }

        fn which_rg(&self, without_managed: bool) -> Option<PathBuf> {
            let mut env = self.env.clone();
            if without_managed {
                let path = env.get("PATH").map(str::to_owned)?;
                let sep = if cfg!(windows) { ';' } else { ':' };
                let managed: Vec<PathBuf> = [&self.bin_dir, &self.fallback_bin_dir]
                    .iter()
                    .map(|d| dunce::canonicalize(d).unwrap_or_else(|_| (*d).clone()))
                    .collect();
                let kept: Vec<&str> = path
                    .split(sep)
                    .filter(|p| {
                        p.is_empty() || {
                            let r = dunce::canonicalize(p).unwrap_or_else(|_| PathBuf::from(p));
                            !managed.contains(&r)
                        }
                    })
                    .collect();
                env.set("PATH", kept.join(&sep.to_string()));
            }
            crate::mcp::config::which("rg", &env)
        }

        fn unsupported(&self, arch: Option<&str>) -> EnsureError {
            let target =
                arch.map_or_else(|| self.platform.clone(), |a| format!("{}/{a}", self.platform));
            EnsureError::Unavailable {
                reason: "unsupported",
                message: format!(
                    "Managed ripgrep is not available for this system ({target}). Install ripgrep \
                     manually, or set DEEPAGENTS_CODE_RIPGREP_INSTALLER=system."
                ),
            }
        }

        /// Python's `ensure_ripgrep`: the `rg` to use, `None` when skipped
        /// or the download failed.
        ///
        /// # Errors
        ///
        /// A checksum mismatch, or a missing artifact, unsupported system or
        /// unwritable bin directories.
        pub async fn ensure_ripgrep(&self) -> Result<Option<PathBuf>, EnsureError> {
            let managed = self.managed_rg_path();
            let managed_exists = managed.symlink_metadata().is_ok();
            if self.prefers_system() {
                return Ok(self.which_rg(true));
            }
            if managed_exists && self.binary_is_current(&managed) {
                return Ok(Some(managed));
            }
            if !managed_exists && let Some(system) = self.which_rg(false) {
                return Ok(Some(system));
            }
            if self.is_offline() {
                return Ok(None);
            }
            if self.platform == "android" {
                return self.which_rg(true).map(Some).ok_or_else(|| self.unsupported(None));
            }
            let Some(arch) = self.arch() else {
                return self
                    .which_rg(true)
                    .map(Some)
                    .ok_or_else(|| self.unsupported(Some(&self.machine)));
            };
            let pinned = self
                .asset_override
                .clone()
                .or_else(|| asset(&self.platform, arch).map(|(a, s)| (a, s.to_owned())));
            let Some((asset, sha)) = pinned else {
                return self.which_rg(true).map(Some).ok_or_else(|| self.unsupported(Some(arch)));
            };
            if managed_exists {
                tracing::info!(
                    "Managed ripgrep at {} is stale; replacing with {RIPGREP_VERSION}",
                    managed.display()
                );
            }
            match self.install(&asset, &sha).await {
                Ok(path) => Ok(Some(path)),
                Err(InstallError::NotFound404) => {
                    tracing::warn!(
                        "Managed ripgrep artifact was not found: {}/{arch}",
                        self.platform
                    );
                    Err(EnsureError::Unavailable {
                        reason: "artifact_not_found",
                        message: format!(
                            "Managed ripgrep artifact for {}/{arch} was not found in pinned \
                             ripgrep {RIPGREP_VERSION}. Install ripgrep manually, or try a newer \
                             dcode version.",
                            self.platform
                        ),
                    })
                }
                Err(InstallError::Checksum(detail)) => Err(EnsureError::ChecksumMismatch(detail)),
                Err(InstallError::NoWritableBinDir | InstallError::Permission) => {
                    tracing::error!(
                        "ripgrep install failed: cannot write to {} or {}",
                        self.bin_dir.display(),
                        self.fallback_bin_dir.display()
                    );
                    Err(EnsureError::Unavailable {
                        reason: "permission_denied",
                        message: format!(
                            "Could not write ripgrep to {} or {}. Check that one of them is \
                             writable and that the filesystem is not full or read-only, or \
                             install ripgrep with your package manager.",
                            self.bin_dir.display(),
                            self.fallback_bin_dir.display()
                        ),
                    })
                }
                Err(InstallError::Download(e)) => {
                    tracing::warn!(
                        "Could not download ripgrep from {}: {e}",
                        self.release_url_prefix
                    );
                    Ok(None)
                }
                Err(InstallError::Archive(e) | InstallError::Os(e)) => {
                    tracing::error!("ripgrep install failed: {e}");
                    Ok(None)
                }
            }
        }

        fn resolve_install_bin_dir(&self) -> Result<PathBuf, InstallError> {
            for dir in [&self.bin_dir, &self.fallback_bin_dir] {
                if probe_writable(dir).is_ok() {
                    if dir != &self.bin_dir {
                        tracing::warn!(
                            "Installing ripgrep to the profile directory {} because the shared \
                             installation directory {} is not writable",
                            dir.display(),
                            self.bin_dir.display()
                        );
                    }
                    return Ok(dir.clone());
                }
            }
            Err(InstallError::NoWritableBinDir)
        }

        async fn install(&self, asset: &str, sha256: &str) -> Result<PathBuf, InstallError> {
            let bin_dir = self.resolve_install_bin_dir()?;
            let url = format!("{}/{asset}", self.release_url_prefix);
            let tmp = bin_dir.join(format!(".deepagents-rg-{}", random_hex()));
            std::fs::create_dir(&tmp).map_err(classify_io)?;
            let result = self.install_in(&tmp, &bin_dir, &url, asset, sha256).await;
            let _ = std::fs::remove_dir_all(&tmp);
            result
        }

        async fn install_in(
            &self,
            tmp: &Path,
            bin_dir: &Path,
            url: &str,
            asset: &str,
            sha256: &str,
        ) -> Result<PathBuf, InstallError> {
            let archive = tmp.join(asset);
            download_to(url, &archive).await?;
            let actual = sha256_file(&archive).map_err(classify_io)?;
            if actual != sha256 {
                return Err(InstallError::Checksum(format!(
                    "Checksum mismatch for {asset}: expected {sha256}, got {actual}"
                )));
            }
            let target_name = self.rg_filename();
            let extracted = tmp.join("unpacked").join(target_name);
            std::fs::create_dir_all(tmp.join("unpacked")).map_err(classify_io)?;
            let bytes = std::fs::read(&archive).map_err(classify_io)?;
            let binary = if asset.ends_with(".zip") {
                extract_from_zip(&bytes, target_name)?
            } else {
                extract_from_tar_gz(&bytes, target_name)?
            };
            let Some(binary) = binary else {
                return Err(InstallError::Archive(format!(
                    "Could not find {target_name} inside {asset}"
                )));
            };
            std::fs::write(&extracted, binary).map_err(classify_io)?;
            let dest = bin_dir.join(target_name);
            if self.platform == "win32" {
                std::fs::rename(&extracted, &dest).map_err(classify_io)?;
                return Ok(dest);
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&extracted, std::fs::Permissions::from_mode(0o755))
                    .map_err(classify_io)?;
                let real_name = format!("rg-{RIPGREP_VERSION}");
                std::fs::rename(&extracted, bin_dir.join(&real_name)).map_err(classify_io)?;
                let link = tmp.join("rg-link");
                std::os::unix::fs::symlink(&real_name, &link).map_err(classify_io)?;
                std::fs::rename(&link, &dest).map_err(classify_io)?;
            }
            #[cfg(not(unix))]
            {
                std::fs::rename(&extracted, &dest).map_err(classify_io)?;
            }
            Ok(dest)
        }
    }

    fn classify_io(e: std::io::Error) -> InstallError {
        if e.kind() == std::io::ErrorKind::PermissionDenied {
            InstallError::Permission
        } else {
            InstallError::Os(e.to_string())
        }
    }

    fn random_hex() -> String {
        let mut bytes = [0u8; 8];
        let _ = getrandom::fill(&mut bytes);
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn probe_writable(dir: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        let probe = dir.join(format!(".deepagents-probe-{}", random_hex()));
        std::fs::OpenOptions::new().write(true).create_new(true).open(&probe)?;
        let _ = std::fs::remove_file(&probe);
        Ok(())
    }

    /// SHA-256 of a file, lowercase hex.
    ///
    /// # Errors
    ///
    /// When the file cannot be read.
    pub fn sha256_file(path: &Path) -> std::io::Result<String> {
        let mut file = std::fs::File::open(path)?;
        let mut hasher = Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        Ok(hasher.finalize().iter().map(|b| format!("{b:02x}")).collect())
    }

    async fn download_to(url: &str, dest: &Path) -> Result<(), InstallError> {
        let client = reqwest::Client::builder()
            .timeout(DOWNLOAD_TIMEOUT)
            .build()
            .map_err(|e| InstallError::Download(e.to_string()))?;
        let response =
            client.get(url).send().await.map_err(|e| InstallError::Download(e.to_string()))?;
        let status = response.status().as_u16();
        if status == 404 {
            return Err(InstallError::NotFound404);
        }
        if status != 200 {
            return Err(InstallError::Download(format!(
                "Unexpected HTTP {status} response fetching {url}"
            )));
        }
        let bytes = response.bytes().await.map_err(|e| InstallError::Download(e.to_string()))?;
        std::fs::write(dest, &bytes).map_err(classify_io)
    }

    fn safe_member(name: &str) -> bool {
        let path = Path::new(name);
        !path.is_absolute()
            && !path.components().any(|c| {
                matches!(c, std::path::Component::ParentDir | std::path::Component::Prefix(_))
            })
    }

    fn base_name(name: &str) -> &str {
        name.rsplit(['/', '\\']).next().unwrap_or(name)
    }

    fn extract_from_zip(bytes: &[u8], target: &str) -> Result<Option<Vec<u8>>, InstallError> {
        let mut zip = zip::ZipArchive::new(std::io::Cursor::new(bytes))
            .map_err(|e| InstallError::Archive(e.to_string()))?;
        for i in 0..zip.len() {
            let file = zip.by_index(i).map_err(|e| InstallError::Archive(e.to_string()))?;
            let name = file.name().map_err(|e| InstallError::Archive(e.to_string()))?;
            if !safe_member(&name) {
                return Err(InstallError::Archive(format!(
                    "Refusing to extract unsafe zip member {}",
                    crate::paths::py_repr(&name)
                )));
            }
        }
        for i in 0..zip.len() {
            let mut file = zip.by_index(i).map_err(|e| InstallError::Archive(e.to_string()))?;
            let name = file.name().map_err(|e| InstallError::Archive(e.to_string()))?.into_owned();
            if file.is_file() && base_name(&name) == target {
                let mut out = Vec::new();
                file.read_to_end(&mut out).map_err(|e| InstallError::Archive(e.to_string()))?;
                return Ok(Some(out));
            }
        }
        Ok(None)
    }

    fn tar_field(block: &[u8]) -> String {
        let end = block.iter().position(|b| *b == 0).unwrap_or(block.len());
        String::from_utf8_lossy(&block[..end]).into_owned()
    }

    fn tar_size(block: &[u8]) -> Result<usize, InstallError> {
        let text = tar_field(block);
        let text = text.trim_matches(|c: char| c == ' ' || c == '\0');
        if text.is_empty() {
            return Ok(0);
        }
        usize::from_str_radix(text, 8)
            .map_err(|_| InstallError::Archive("invalid tar header".into()))
    }

    fn extract_from_tar_gz(bytes: &[u8], target: &str) -> Result<Option<Vec<u8>>, InstallError> {
        let mut data = Vec::new();
        flate2::read::GzDecoder::new(bytes)
            .read_to_end(&mut data)
            .map_err(|e| InstallError::Archive(e.to_string()))?;
        let mut offset = 0;
        let mut long_name: Option<String> = None;
        while offset + 512 <= data.len() {
            let header = &data[offset..offset + 512];
            if header.iter().all(|b| *b == 0) {
                break;
            }
            let size = tar_size(&header[124..136])?;
            let kind = header[156];
            let start = offset + 512;
            let end = start
                .checked_add(size)
                .filter(|e| *e <= data.len())
                .ok_or_else(|| InstallError::Archive("unexpected end of data".into()))?;
            let body = &data[start..end];
            offset = start + size.div_ceil(512) * 512;
            if kind == b'L' {
                long_name = Some(tar_field(body));
                continue;
            }
            let name = long_name.take().unwrap_or_else(|| {
                let prefix = tar_field(&header[345..500]);
                let name = tar_field(&header[0..100]);
                if &header[257..262] == b"ustar" && !prefix.is_empty() {
                    format!("{prefix}/{name}")
                } else {
                    name
                }
            });
            if !safe_member(&name) {
                return Err(InstallError::Archive(format!("unsafe tar member {name}")));
            }
            if (kind == b'0' || kind == 0) && base_name(&name) == target {
                return Ok(Some(body.to_vec()));
            }
        }
        Ok(None)
    }
}

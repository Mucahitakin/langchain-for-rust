//! Loading MCP tools for the agent, Python's `resolve_and_load_mcp_tools`
//! and `_load_tools_from_config`, through `langchain-mcp-adapters`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures::StreamExt as _;
use langchain_core::Result as LcResult;
use langchain_core::tools::{Tool, ToolCommand, ToolDefinition, ToolResponseFormat, ToolRuntime};
use langchain_mcp_adapters::{
    Connection, HttpConnection, McpLimits, McpSession, McpTool, SseConnection, StdioConnection,
};
use serde::Serialize;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use super::auth::{Probe, StoredOAuth, TokenStorage, bearer_challenge, probe_server};
use super::config::{
    self as cfg, ConfigSources, LoadError, ProjectServerSummary, SUPPORTED_REMOTE_TYPES,
    check_stdio_server, config_uses_env_interpolation, discover_mcp_config_sources,
    drop_invalid_mcp_config_servers, extract_project_server_summaries, load_mcp_config,
    load_mcp_config_top_level_with_error, load_mcp_config_with_error, merge_mcp_configs,
    merge_mcp_configs_with_sources, py_repr_value, resolve_mcp_server_env, resolve_server_type,
    validate_server_config,
};
use super::trust::{
    DANGEROUSLY_ENABLE_PROJECT_MCP_SERVERS, LEGACY_ENABLED_PROJECT_MCP_SERVERS, TrustLists,
    filter_trusted_project_servers, get_disabled_servers, load_trust_lists,
};
use crate::env::Env;
use crate::paths::{Paths, py_repr};

/// Metadata key marking MCP tools.
pub const MCP_MARKER: &str = "_deepagents_code_mcp";
/// Metadata key with the server name.
pub const MCP_SERVER: &str = "_deepagents_code_mcp_server";
/// Metadata key with the server-side tool name.
pub const MCP_ORIGINAL_TOOL_NAME: &str = "_deepagents_code_mcp_tool";
/// Metadata key of tools only skills may use.
pub const MCP_SKILL_ONLY: &str = "_deepagents_code_skill_only";

const MCP_TOOL_NAME_MAX_LENGTH: usize = 64;
const MCP_TOOL_NAME_HASH_LENGTH: usize = 12;
const MCP_LOAD_CONCURRENCY: usize = 8;
const MCP_REMOTE_CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
const UNTRUSTED_PROJECT_SERVER_ERROR: &str = "Not approved for this project. Restart to review \
                                              it in the approval prompt, or launch with \
                                              --trust-project-mcp.";
const DISABLED_ERROR: &str = "Disabled by user (F2 to re-enable).";

// ---------------------------------------------------------------------------
// Server info
// ---------------------------------------------------------------------------

/// Python's `MCPToolInfo`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct McpToolInfo {
    /// Exported tool name.
    pub name: String,
    /// Description.
    pub description: String,
    /// Raw input schema.
    pub input_schema: Option<Value>,
}

/// Python's `MCPServerInfo`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct McpServerInfo {
    /// Server name.
    pub name: String,
    /// `stdio`, `sse`, `http`, `config` or `unknown`.
    pub transport: String,
    /// Tools (empty unless `ok`).
    pub tools: Vec<McpToolInfo>,
    /// `ok`, `unauthenticated`, `awaiting_reconnect`, `error`, `disabled`,
    /// `untrusted`.
    pub status: String,
    /// Why it is not `ok`.
    pub error: Option<String>,
    /// A re-enabled server awaiting reconnect.
    pub pending_reconnect: bool,
    /// Whether the connection carries OAuth.
    pub uses_oauth: bool,
    /// Discovery time.
    pub duration_ms: Option<u64>,
}

impl McpServerInfo {
    fn failed(name: &str, transport: &str, status: &str, error: impl Into<String>) -> Self {
        Self {
            name: name.to_owned(),
            transport: transport.to_owned(),
            tools: Vec::new(),
            status: status.to_owned(),
            error: Some(error.into()),
            pending_reconnect: false,
            uses_oauth: false,
            duration_ms: None,
        }
    }

    /// Python's `needs_attention`.
    pub fn needs_attention(&self) -> bool {
        self.status == "unauthenticated"
    }
}

// ---------------------------------------------------------------------------
// Tool names and filters
// ---------------------------------------------------------------------------

fn sanitize_part(text: &str) -> String {
    let mut out = String::new();
    let mut in_run = false;
    for c in text.chars() {
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
            out.push(c);
            in_run = false;
        } else if !in_run {
            out.push('_');
            in_run = true;
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() { "unnamed".to_owned() } else { trimmed.to_owned() }
}

/// Python's `_mcp_tool_name`.
pub fn mcp_tool_name(server_name: &str, tool_name: &str) -> String {
    let raw = format!("{server_name}_{tool_name}");
    let sanitized = sanitize_part(&raw);
    if sanitized == raw && sanitized.chars().count() <= MCP_TOOL_NAME_MAX_LENGTH {
        return sanitized;
    }
    let digest =
        super::trust::hex(&Sha256::digest(format!("{server_name}\0{tool_name}").as_bytes()));
    let digest = &digest[..MCP_TOOL_NAME_HASH_LENGTH];
    let server: Vec<char> = sanitize_part(server_name).chars().collect();
    let tool: Vec<char> = sanitize_part(tool_name).chars().collect();
    let available = MCP_TOOL_NAME_MAX_LENGTH - digest.len() - 2;
    let mut tool_length = tool.len().min(available / 2);
    let server_length = server.len().min(available - tool_length);
    tool_length = tool.len().min(available - server_length);
    format!(
        "{}_{}_{digest}",
        server[..server_length].iter().collect::<String>(),
        tool[..tool_length].iter().collect::<String>()
    )
}

/// Python's `_unique_mcp_tool_names`.
pub fn unique_mcp_tool_names(identities: &[(String, String)]) -> HashMap<(String, String), String> {
    let reserved: HashSet<String> = identities.iter().map(|(s, t)| mcp_tool_name(s, t)).collect();
    let mut sorted = identities.to_vec();
    sorted.sort();
    let mut used = HashSet::new();
    let mut names = HashMap::new();
    for identity in sorted {
        let base = mcp_tool_name(&identity.0, &identity.1);
        let mut name = base.clone();
        let mut index = 1;
        while used.contains(&name) || (name != base && reserved.contains(&name)) {
            let suffix = format!("_{index}");
            let keep: String = base.chars().take(MCP_TOOL_NAME_MAX_LENGTH - suffix.len()).collect();
            name = format!("{keep}{suffix}");
            index += 1;
        }
        used.insert(name.clone());
        names.insert(identity, name);
    }
    names
}

/// Python's `fnmatch.fnmatchcase`.
pub fn fnmatchcase(name: &str, pattern: &str) -> bool {
    let mut regex = String::from("(?s)^");
    let chars: Vec<char> = pattern.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        i += 1;
        match c {
            '*' => regex.push_str(".*"),
            '?' => regex.push('.'),
            '[' => {
                let mut j = i;
                if j < chars.len() && chars[j] == '!' {
                    j += 1;
                }
                if j < chars.len() && chars[j] == ']' {
                    j += 1;
                }
                while j < chars.len() && chars[j] != ']' {
                    j += 1;
                }
                if j >= chars.len() {
                    regex.push_str("\\[");
                } else {
                    let mut class: String = chars[i..j].iter().collect();
                    i = j + 1;
                    class = class.replace('\\', "\\\\");
                    if let Some(rest) = class.strip_prefix('!') {
                        regex.push_str(&format!("[^{rest}]"));
                    } else if class.starts_with('^') {
                        regex.push_str(&format!("[\\{class}]"));
                    } else {
                        regex.push_str(&format!("[{class}]"));
                    }
                }
            }
            other => regex.push_str(&regex::escape(&other.to_string())),
        }
    }
    regex.push('$');
    regex::Regex::new(&regex).is_ok_and(|r| r.is_match(name))
}

fn entry_matches_tool(entry: &str, tool_name: &str, prefix: &str, original: Option<&str>) -> bool {
    let mut candidates = vec![tool_name.to_owned()];
    if let Some(original) = original {
        candidates.push(original.to_owned());
        candidates.push(format!("{prefix}{original}"));
    } else if let Some(rest) = tool_name.strip_prefix(prefix) {
        candidates.push(rest.to_owned());
    }
    if entry.contains(['*', '?', '[']) {
        candidates.iter().any(|c| fnmatchcase(c, entry))
    } else {
        candidates.iter().any(|c| c == entry)
    }
}

fn apply_tool_filter(
    tools: Vec<McpAgentTool>,
    server_name: &str,
    server_config: &Map<String, Value>,
) -> Vec<McpAgentTool> {
    let list = |key: &str| {
        server_config
            .get(key)
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_str).map(str::to_owned).collect::<Vec<_>>())
    };
    let allowed = list("allowedTools");
    let (entries, field) = match (&allowed, list("disabledTools")) {
        (Some(a), _) => (a.clone(), "allowedTools"),
        (None, Some(d)) => (d, "disabledTools"),
        (None, None) => return tools,
    };
    let prefix = format!("{server_name}_");
    let matches = |entry: &str, tool: &McpAgentTool| {
        entry_matches_tool(entry, &tool.definition.name, &prefix, Some(&tool.original_name))
    };
    let missing: Vec<&String> =
        entries.iter().filter(|e| !tools.iter().any(|t| matches(e, t))).collect();
    if !missing.is_empty() {
        tracing::warn!(
            "MCP server '{server_name}' {field} entries matched no tools: {}",
            missing.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ")
        );
    }
    let allow = allowed.is_some();
    tools.into_iter().filter(|tool| entries.iter().any(|e| matches(e, tool)) == allow).collect()
}

// ---------------------------------------------------------------------------
// The tool
// ---------------------------------------------------------------------------

/// Python's `normalize_mcp_arguments`.
pub fn normalize_mcp_arguments(arguments: &Value, input_schema: Option<&Value>) -> Value {
    let (Value::Object(args), Some(Value::Object(schema))) = (arguments, input_schema) else {
        return arguments.clone();
    };
    let required: HashSet<&str> = schema
        .get("required")
        .and_then(Value::as_array)
        .map(|r| r.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let properties = schema.get("properties").and_then(Value::as_object);
    let mut cleaned = Map::new();
    for (key, value) in args {
        if value.as_str() != Some("") || required.contains(key.as_str()) {
            cleaned.insert(key.clone(), value.clone());
            continue;
        }
        let prop = properties.and_then(|p| p.get(key));
        let prop_type = prop.and_then(|p| p.get("type")).filter(|t| !t.is_null());
        let is_string_typed = match prop_type {
            Some(Value::String(t)) => t == "string",
            Some(Value::Array(types)) => types.iter().any(|t| t.as_str() == Some("string")),
            _ => false,
        };
        if prop.is_some_and(Value::is_object) && !is_string_typed && prop_type.is_some() {
            cleaned.insert(key.clone(), value.clone());
        }
    }
    Value::Object(cleaned)
}

/// An MCP tool as the agent sees it: Python's tool name, metadata badges,
/// and argument normalization around the adapter's tool.
#[derive(Clone)]
pub struct McpAgentTool {
    inner: McpTool,
    definition: ToolDefinition,
    metadata: Map<String, Value>,
    original_name: String,
    input_schema: Option<Value>,
}

impl std::fmt::Debug for McpAgentTool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpAgentTool").field("name", &self.definition.name).finish_non_exhaustive()
    }
}

impl McpAgentTool {
    /// The server.
    pub fn server_name(&self) -> &str {
        self.inner.server_name()
    }

    /// The server-side name.
    pub fn original_name(&self) -> &str {
        &self.original_name
    }

    /// Whether only skills may use it.
    pub fn skill_only(&self) -> bool {
        self.metadata.get(MCP_SKILL_ONLY).is_some_and(|v| v == &Value::Bool(true))
    }
}

#[async_trait]
impl Tool for McpAgentTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    fn metadata(&self) -> Option<&Map<String, Value>> {
        Some(&self.metadata)
    }

    fn response_format(&self) -> ToolResponseFormat {
        ToolResponseFormat::ContentAndArtifact
    }

    async fn call(&self, args: Value) -> LcResult<String> {
        self.inner.call(normalize_mcp_arguments(&args, self.input_schema.as_ref())).await
    }

    async fn call_with_runtime(&self, args: Value, runtime: ToolRuntime) -> LcResult<ToolCommand> {
        let args = normalize_mcp_arguments(&args, self.input_schema.as_ref());
        self.inner.call_with_runtime(args, runtime).await
    }
}

// ---------------------------------------------------------------------------
// Sessions
// ---------------------------------------------------------------------------

/// The open MCP sessions of a load, Python's `MCPSessionManager`.
#[derive(Default, Clone)]
pub struct McpSessions {
    sessions: Vec<McpSession>,
}

impl std::fmt::Debug for McpSessions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpSessions").field("count", &self.sessions.len()).finish()
    }
}

impl McpSessions {
    /// Closes every session (stdio servers are stopped).
    pub async fn cleanup(&self) {
        for session in &self.sessions {
            session.close().await;
        }
    }
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

/// Options of [`resolve_and_load_mcp_tools`].
#[derive(Debug, Clone)]
pub struct LoadOptions {
    /// `--mcp-config`, resolved against the user's directory.
    pub explicit_config_path: Option<String>,
    /// `--no-mcp`.
    pub no_mcp: bool,
    /// `--trust-project-mcp` (`Some(true)`), or the prompt's answer.
    pub trust_project_mcp: Option<bool>,
    /// The working directory (project discovery and stdio `cwd` fallback).
    pub cwd: PathBuf,
    /// Extra config layers, Python's `additional_configs` (plugins).
    pub additional_configs: Vec<Value>,
}

/// What [`resolve_and_load_mcp_tools`] produced.
#[derive(Debug, Clone, Default)]
pub struct LoadedMcp {
    /// The tools, sorted by name.
    pub tools: Vec<McpAgentTool>,
    /// The sessions the tools call through.
    pub sessions: McpSessions,
    /// One entry per configured server.
    pub server_infos: Vec<McpServerInfo>,
}

/// A fatal load error: Python's `FileNotFoundError` for a missing explicit
/// config, or another error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadMcpError {
    /// `FileNotFoundError`.
    NotFound(String),
    /// Anything else.
    Other(String),
}

impl std::fmt::Display for LoadMcpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFound(m) | Self::Other(m) => f.write_str(m),
        }
    }
}

fn trust_list_notices(lists: &TrustLists, config_file: &Path) -> Vec<(PathBuf, String)> {
    let mut notices = Vec::new();
    if let Some(error) = &lists.read_error {
        notices.push((config_file.to_path_buf(), error.clone()));
    }
    if !lists.legacy_ignored.is_empty() {
        notices.push((
            config_file.to_path_buf(),
            format!(
                "[mcp].enabled_project_servers is no longer used; re-approve via the project MCP \
                 prompt to keep loading: {}",
                lists.legacy_ignored.iter().cloned().collect::<Vec<_>>().join(", ")
            ),
        ));
    }
    if lists.legacy_env_ignored {
        notices.push((
            PathBuf::from("<env>"),
            format!(
                "{LEGACY_ENABLED_PROJECT_MCP_SERVERS} is no longer used; it was renamed to \
                 {DANGEROUSLY_ENABLE_PROJECT_MCP_SERVERS}"
            ),
        ));
    }
    if lists.malformed_approvals > 0 {
        let count = lists.malformed_approvals;
        let word = if count == 1 { "entry" } else { "entries" };
        notices.push((
            config_file.to_path_buf(),
            format!(
                "{count} [mcp].enabled_project_server_approvals {word} could not be read and \
                 were ignored; re-approve via the project MCP prompt to keep loading affected \
                 servers"
            ),
        ));
    }
    notices
}

fn log_skipped(dropped: &[ProjectServerSummary], trust: Option<bool>, config_trusted: bool) {
    let list = dropped
        .iter()
        .map(|s| format!("- {} [{}]: {}", s.name, s.kind, s.summary))
        .collect::<Vec<_>>()
        .join("\n");
    if config_trusted {
        tracing::warn!(
            "Skipped project MCP servers rejected by user config (disabled_project_servers):\n{list}"
        );
    } else if trust == Some(false) {
        tracing::warn!("Skipped untrusted project MCP servers:\n{list}");
    } else {
        tracing::warn!(
            "Skipped untrusted project MCP servers (config changed or not yet approved):\n{list}"
        );
    }
}

fn file_name(path: &Path) -> String {
    path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// Python's `resolve_and_load_mcp_tools`.
///
/// # Errors
///
/// Errors of the explicit config (missing, invalid JSON or shape) and a
/// merged config that does not validate (`Invalid MCP server configuration:
/// ...`).
pub async fn resolve_and_load_mcp_tools(
    paths: &Paths,
    env: &Env,
    document: &Value,
    options: &LoadOptions,
) -> Result<LoadedMcp, LoadMcpError> {
    if options.no_mcp {
        return Ok(LoadedMcp::default());
    }
    let project_root = cfg::project_config_base(&options.cwd);
    let found = discover_mcp_config_sources(paths, &project_root);
    let sources = ConfigSources::from_sources(&found);
    let mut load_errors: Vec<(PathBuf, String)> = Vec::new();
    let mut configs: Vec<Value> = Vec::new();
    let mut session_cwd_servers: BTreeSet<String> = BTreeSet::new();
    for path in &sources.user_paths {
        let (config, error) = load_mcp_config_with_error(path);
        if let Some(error) = error {
            load_errors.push((path.clone(), error));
        }
        configs.extend(config);
    }
    let config_file = paths.config_file();
    let mut lists: Option<TrustLists> = None;
    if !options.additional_configs.is_empty() || !sources.project_paths.is_empty() {
        let loaded = load_trust_lists(&config_file, env);
        load_errors.extend(trust_list_notices(&loaded, &config_file));
        lists = Some(loaded);
    }
    if let Some(lists) = &lists {
        for plugin_config in &options.additional_configs {
            let Some(plugin) = plugin_config.as_object() else { continue };
            let servers = plugin.get("mcpServers");
            if servers.is_none_or(|s| s.is_null() || s.as_object().is_some_and(Map::is_empty)) {
                continue;
            }
            let Some(Value::Object(servers)) = servers else {
                load_errors.push((
                    PathBuf::from("<plugin>"),
                    format!(
                        "plugin 'mcpServers' must be a mapping of name to server definition, got {}",
                        cfg::py_type_name(servers.unwrap_or(&Value::Null))
                    ),
                ));
                continue;
            };
            let kept = filter_trusted_project_servers(
                servers,
                lists,
                &project_root,
                !lists.load_failed(),
                env,
            );
            if !kept.is_empty() {
                let mut layer = plugin.clone();
                layer.insert("mcpServers".into(), Value::Object(kept));
                configs.push(Value::Object(layer));
            }
        }
    }
    let mut loaded_projects: Vec<(PathBuf, Value)> = Vec::new();
    for path in &sources.project_paths {
        let (config, error) = load_mcp_config_top_level_with_error(path);
        if let Some(error) = error {
            load_errors.push((path.clone(), error));
        }
        if let Some(config) = config {
            loaded_projects.push((path.clone(), config));
        }
    }
    let mut untrusted: Vec<ProjectServerSummary> = Vec::new();
    if let (false, Some(lists)) = (loaded_projects.is_empty(), &lists) {
        let (project_servers, server_sources) = merge_mcp_configs_with_sources(&loaded_projects);
        let summaries = extract_project_server_summaries(&project_servers);
        let config_trusted = options.trust_project_mcp == Some(true) && !lists.load_failed();
        let mut kept = Map::new();
        for (name, server) in &project_servers {
            let root = sources
                .project_roots
                .get(&server_sources[name])
                .cloned()
                .unwrap_or_else(|| project_root.clone());
            let one: Map<String, Value> = [(name.clone(), server.clone())].into_iter().collect();
            kept.extend(filter_trusted_project_servers(&one, lists, &root, config_trusted, env));
        }
        if !kept.is_empty() {
            let (valid, errors) = drop_invalid_mcp_config_servers(&kept);
            for (name, error) in errors {
                tracing::warn!(
                    "Skipping invalid trusted project MCP server {}: {error}",
                    py_repr(&name)
                );
                load_errors.push((server_sources[&name].clone(), error));
            }
            if !valid.is_empty() {
                session_cwd_servers.extend(valid.keys().cloned());
                configs.push(serde_json::json!({ "mcpServers": valid }));
            }
        } else if summaries.is_empty() {
            let merged = serde_json::json!({ "mcpServers": project_servers });
            if let Err(e) = cfg::validate_mcp_config_servers(&merged)
                && let Some((path, _)) = loaded_projects.last()
            {
                load_errors.push((path.clone(), e.message().to_owned()));
            }
        }
        let dropped: Vec<ProjectServerSummary> =
            summaries.into_iter().filter(|s| !kept.contains_key(&s.name)).collect();
        if !dropped.is_empty() {
            log_skipped(&dropped, options.trust_project_mcp, config_trusted);
        }
        if options.trust_project_mcp != Some(false) {
            untrusted = dropped.into_iter().filter(|s| !lists.disabled.contains(&s.name)).collect();
        }
    }
    if let Some(explicit) = &options.explicit_config_path {
        let path = if Path::new(explicit).is_absolute() {
            PathBuf::from(explicit)
        } else {
            options.cwd.join(explicit)
        };
        let config = load_mcp_config(&path.display().to_string()).map_err(|e| match e {
            LoadError::NotFound(m) => LoadMcpError::NotFound(m),
            other => LoadMcpError::Other(other.message().to_owned()),
        })?;
        session_cwd_servers.extend(cfg::servers_of(&config).keys().cloned());
        configs.push(config);
    }
    let disabled_names: BTreeSet<String> = if configs.is_empty() && untrusted.is_empty() {
        BTreeSet::new()
    } else {
        get_disabled_servers(&config_file)
    };
    let supplied: BTreeSet<String> = configs
        .iter()
        .flat_map(|c| cfg::servers_of(c).keys().cloned().collect::<Vec<_>>())
        .collect();
    let untrusted_infos: Vec<McpServerInfo> = untrusted
        .iter()
        .filter(|s| !supplied.contains(&s.name))
        .map(|s| {
            if disabled_names.contains(&s.name) {
                McpServerInfo::failed(&s.name, &s.kind, "disabled", DISABLED_ERROR)
            } else {
                McpServerInfo::failed(&s.name, &s.kind, "untrusted", UNTRUSTED_PROJECT_SERVER_ERROR)
            }
        })
        .collect();
    let bad_config_infos: Vec<McpServerInfo> = load_errors
        .iter()
        .map(|(path, error)| {
            McpServerInfo::failed(
                &format!("<config:{}>", file_name(path)),
                "config",
                "error",
                format!("{}: {error}", path.display()),
            )
        })
        .collect();
    let finish = |mut infos: Vec<McpServerInfo>| {
        infos.extend(untrusted_infos.iter().cloned());
        infos.extend(bad_config_infos.iter().cloned());
        infos
    };
    if configs.is_empty() {
        return Ok(LoadedMcp { server_infos: finish(Vec::new()), ..LoadedMcp::default() });
    }
    let merged = merge_mcp_configs(&configs);
    if merged.is_empty() {
        return Ok(LoadedMcp { server_infos: finish(Vec::new()), ..LoadedMcp::default() });
    }
    let mut disabled_infos = Vec::new();
    let mut active = Map::new();
    for (name, server) in merged {
        if disabled_names.contains(&name) {
            let transport =
                server.as_object().map_or_else(|| "unknown".to_owned(), resolve_server_type);
            disabled_infos.push(McpServerInfo::failed(
                &name,
                &transport,
                "disabled",
                DISABLED_ERROR,
            ));
        } else {
            active.insert(name, server);
        }
    }
    if active.is_empty() {
        return Ok(LoadedMcp { server_infos: finish(disabled_infos), ..LoadedMcp::default() });
    }
    for (name, server) in &active {
        validate_server_config(name, server).map_err(|e| {
            LoadMcpError::Other(format!("Invalid MCP server configuration: {}", e.message()))
        })?;
    }
    let server_cwds: BTreeMap<String, PathBuf> =
        session_cwd_servers.into_iter().map(|n| (n, options.cwd.clone())).collect();
    let mut loaded = load_tools_from_config(paths, env, document, &active, &server_cwds).await;
    loaded.server_infos.extend(disabled_infos);
    loaded.server_infos = finish(loaded.server_infos);
    Ok(loaded)
}

enum Prepared {
    Skip(&'static str, String),
    Ready {
        connection: Box<Connection>,
        oauth: Option<Arc<StoredOAuth>>,
        headers: BTreeMap<String, String>,
    },
}

fn prepare(
    paths: &Paths,
    env: &Env,
    name: &str,
    raw: &Map<String, Value>,
    server_type: &str,
    cwd: Option<&PathBuf>,
) -> Prepared {
    let config = match resolve_mcp_server_env(name, raw, env) {
        Ok(config) => config,
        Err(e) => {
            tracing::warn!("MCP server '{name}' skipped: config error: {e}");
            return Prepared::Skip("error", e.message().to_owned());
        }
    };
    if server_type == "stdio" {
        if let Err(e) = check_stdio_server(name, &config, env) {
            tracing::warn!("MCP server '{name}' skipped: pre-flight failed: {e}");
            return Prepared::Skip("error", e);
        }
        let command = cfg::py_str(config.get("command").unwrap_or(&Value::Null));
        let args: Vec<String> = config
            .get("args")
            .and_then(Value::as_array)
            .map(|a| a.iter().map(cfg::py_str).collect())
            .unwrap_or_default();
        let resolved_command =
            cfg::which(&command, env).map_or_else(|| command.clone(), |p| p.display().to_string());
        let mut stdio = StdioConnection::new(resolved_command, args);
        if let Some(Value::Object(vars)) = config.get("env") {
            for (k, v) in vars {
                stdio = stdio.env(k.clone(), cfg::py_str(v));
            }
        }
        let configured_cwd = config.get("cwd").and_then(Value::as_str).map(PathBuf::from);
        if let Some(dir) = configured_cwd.or_else(|| cwd.cloned()) {
            stdio = stdio.cwd(dir);
        }
        return Prepared::Ready {
            connection: Box::new(Connection::Stdio(stdio)),
            oauth: None,
            headers: BTreeMap::new(),
        };
    }
    let url = cfg::py_str(config.get("url").unwrap_or(&Value::Null));
    let headers: BTreeMap<String, String> = config
        .get("headers")
        .and_then(Value::as_object)
        .map(|h| h.iter().map(|(k, v)| (k.clone(), cfg::py_str(v))).collect())
        .unwrap_or_default();
    let explicit_oauth = config.get("auth").and_then(Value::as_str) == Some("oauth");
    let has_authorization = headers.keys().any(|k| k.eq_ignore_ascii_case("authorization"));
    let client_id = config.get("oauth").and_then(|o| o.get("client_id")).and_then(Value::as_str);
    let storage = match TokenStorage::new(paths, name, Some(&url), client_id) {
        Ok(storage) => storage,
        Err(e) => return Prepared::Skip("error", e),
    };
    let stored = match storage.get_tokens() {
        Ok(tokens) => tokens,
        Err(failure) => {
            let error = if config_uses_env_interpolation(raw) {
                format!(
                    "MCP server {}: setup failed after resolving environment variables.",
                    py_repr(name)
                )
            } else {
                failure.message
            };
            return Prepared::Skip("error", error);
        }
    };
    if explicit_oauth && stored.is_none() {
        tracing::warn!("MCP server '{name}' skipped: not authenticated.");
        return Prepared::Skip(
            "unauthenticated",
            format!("MCP server {} needs re-authentication.", py_repr(name)),
        );
    }
    let oauth = (explicit_oauth || (stored.is_some() && !has_authorization))
        .then(|| Arc::new(StoredOAuth::new(name, &url, storage)));
    let connection = if server_type == "sse" {
        let mut sse = SseConnection::new(url);
        sse.headers = headers.clone();
        sse.allow_insecure_http = true;
        if let Some(auth) = &oauth {
            sse = sse.auth(Arc::clone(auth) as Arc<dyn langchain_mcp_adapters::McpAuth>);
        }
        Connection::Sse(sse)
    } else {
        let mut http = HttpConnection::new(url);
        http.headers = headers.clone();
        http.allow_insecure_http = true;
        http.connect_timeout = MCP_REMOTE_CONNECT_TIMEOUT;
        if let Some(auth) = &oauth {
            http = http.auth(Arc::clone(auth) as Arc<dyn langchain_mcp_adapters::McpAuth>);
        }
        Connection::StreamableHttp(http)
    };
    Prepared::Ready { connection: Box::new(connection), oauth, headers }
}

/// Python's `_startup_timeout_message`.
pub fn startup_timeout_message(name: &str, seconds: f64) -> String {
    format!(
        "MCP server {} did not finish connecting and listing its tools within {}s. Raise \
         `startupTimeout` for this server in its MCP config, or `[mcp].startup_timeout` in \
         config.toml (DEEPAGENTS_CODE_MCP_STARTUP_TIMEOUT).",
        py_repr(name),
        cfg::py_g(seconds)
    )
}

struct Connected {
    session: McpSession,
    tools: Vec<McpTool>,
}

async fn classify_failure(
    name: &str,
    error: String,
    redact: bool,
    oauth: Option<&StoredOAuth>,
    connection: &Connection,
    headers: &BTreeMap<String, String>,
) -> (&'static str, String) {
    if oauth.is_some_and(StoredOAuth::reauth_required) {
        let message = super::auth::reauth_message(name);
        tracing::warn!("MCP server '{name}' skipped: {message} (token refresh failed)");
        return ("unauthenticated", format!("{message} (token refresh failed)"));
    }
    let remote = match connection {
        Connection::StreamableHttp(h) => Some((h.url.clone(), "http")),
        Connection::Sse(s) => Some((s.url.clone(), "sse")),
        _ => None,
    };
    if let Some((url, transport)) = remote
        && let Ok(Probe::Unauthorized(www)) = probe_server(&url, transport, headers).await
        && bearer_challenge(&www).is_some_and(|(resource, _)| resource.is_some())
    {
        let message = format!(
            "MCP server {} requires authentication; run `dcode mcp login {name}`.",
            py_repr(name)
        );
        tracing::warn!("MCP server '{name}' skipped: {message}");
        return ("unauthenticated", message);
    }
    if redact {
        tracing::warn!(
            "MCP server '{name}' skipped: connection failed (details redacted because config \
             uses environment interpolation)"
        );
        return (
            "error",
            format!(
                "MCP server {}: connection failed after resolving environment variables.",
                py_repr(name)
            ),
        );
    }
    tracing::warn!("MCP server '{name}' skipped: connection failed: {error}");
    ("error", error)
}

async fn load_tools_from_config(
    paths: &Paths,
    env: &Env,
    document: &Value,
    servers: &Map<String, Value>,
    server_cwds: &BTreeMap<String, PathBuf>,
) -> LoadedMcp {
    let default_timeout = cfg::resolve_mcp_startup_timeout(env, document);
    let items: Vec<(String, Map<String, Value>)> = servers
        .iter()
        .map(|(n, s)| (n.clone(), s.as_object().cloned().unwrap_or_default()))
        .collect();
    let transports: HashMap<String, String> =
        items.iter().map(|(n, s)| (n.clone(), resolve_server_type(s))).collect();
    let results = futures::stream::iter(items.iter().cloned())
        .map(|(name, raw)| {
            let transport = transports[&name].clone();
            let cwd = server_cwds.get(&name).cloned();
            async move {
                let started = Instant::now();
                let timeout =
                    raw.get("startupTimeout").and_then(Value::as_f64).unwrap_or(default_timeout);
                let redact = config_uses_env_interpolation(&raw);
                let outcome = match prepare(paths, env, &name, &raw, &transport, cwd.as_ref()) {
                    Prepared::Skip(status, error) => Err((status, error, false)),
                    Prepared::Ready { connection, oauth, headers } => {
                        let limits = McpLimits {
                            startup_timeout: Duration::from_secs_f64(timeout),
                            call_timeout: Duration::from_secs(24 * 60 * 60),
                            ..McpLimits::default()
                        };
                        let attempt = async {
                            let session = McpSession::connect(&name, &connection, limits).await?;
                            let tools =
                                langchain_mcp_adapters::load_mcp_tools(&session, None).await;
                            match tools {
                                Ok(tools) => Ok(Connected { session, tools }),
                                Err(e) => {
                                    session.close().await;
                                    Err(e)
                                }
                            }
                        };
                        match tokio::time::timeout(Duration::from_secs_f64(timeout), attempt).await
                        {
                            Ok(Ok(connected)) => Ok((connected, oauth.is_some())),
                            Ok(Err(e)) => {
                                let (status, error) = classify_failure(
                                    &name,
                                    e.to_string(),
                                    redact,
                                    oauth.as_deref(),
                                    &connection,
                                    &headers,
                                )
                                .await;
                                Err((status, error, true))
                            }
                            Err(_) => {
                                tracing::warn!("MCP server '{name}' skipped: startup timed out");
                                Err(("error", startup_timeout_message(&name, timeout), true))
                            }
                        }
                    }
                };
                let millis = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                (name, outcome, millis)
            }
        })
        .buffered(MCP_LOAD_CONCURRENCY)
        .collect::<Vec<_>>()
        .await;

    let identities: Vec<(String, String)> = results
        .iter()
        .filter_map(|(name, outcome, _)| outcome.as_ref().ok().map(|(c, _)| (name, c)))
        .flat_map(|(name, c)| c.tools.iter().map(|t| (name.clone(), t.remote_name().to_owned())))
        .collect();
    let names = unique_mcp_tool_names(&identities);

    let mut all_tools = Vec::new();
    let mut infos = Vec::new();
    let mut sessions = McpSessions::default();
    for (name, outcome, millis) in results {
        let raw = &servers[&name];
        let transport = transports[&name].clone();
        match outcome {
            Err((status, error, attempted)) => {
                let mut info = McpServerInfo::failed(&name, &transport, status, error);
                info.duration_ms = attempted.then_some(millis);
                infos.push(info);
            }
            Ok((connected, uses_oauth)) => {
                sessions.sessions.push(connected.session.clone());
                let skill_only = raw.get("skillOnly") == Some(&Value::Bool(true));
                let mut tools: Vec<McpAgentTool> = connected
                    .tools
                    .into_iter()
                    .map(|tool| {
                        let original = tool.remote_name().to_owned();
                        let exported = names
                            .get(&(name.clone(), original.clone()))
                            .cloned()
                            .unwrap_or_else(|| mcp_tool_name(&name, &original));
                        let mut definition = tool.definition().clone();
                        let schema = Some(definition.parameters.clone());
                        definition.name = exported;
                        let mut metadata = Map::new();
                        if let Some(base) = tool.metadata() {
                            for (k, v) in base {
                                if !v.is_null() && k != "_meta" {
                                    metadata.insert(k.clone(), v.clone());
                                }
                            }
                        }
                        metadata.insert(MCP_MARKER.into(), Value::Bool(true));
                        metadata.insert(MCP_SERVER.into(), Value::String(name.clone()));
                        metadata
                            .insert(MCP_ORIGINAL_TOOL_NAME.into(), Value::String(original.clone()));
                        if skill_only {
                            metadata.insert(MCP_SKILL_ONLY.into(), Value::Bool(true));
                        }
                        McpAgentTool {
                            inner: tool,
                            definition,
                            metadata,
                            original_name: original,
                            input_schema: schema,
                        }
                    })
                    .collect();
                tools = apply_tool_filter(tools, &name, raw.as_object().unwrap_or(&Map::new()));
                let tool_infos = tools
                    .iter()
                    .map(|t| McpToolInfo {
                        name: t.definition.name.clone(),
                        description: t.definition.description.clone(),
                        input_schema: t.input_schema.clone(),
                    })
                    .collect();
                infos.push(McpServerInfo {
                    name: name.clone(),
                    transport,
                    tools: tool_infos,
                    status: "ok".into(),
                    error: None,
                    pending_reconnect: false,
                    uses_oauth,
                    duration_ms: Some(millis),
                });
                all_tools.extend(tools);
            }
        }
    }
    all_tools.sort_by(|a, b| a.definition.name.cmp(&b.definition.name));
    LoadedMcp { tools: all_tools, sessions, server_infos: infos }
}

/// Python's `split_mcp_server_info` helper for messages: whether a value is
/// a remote transport.
pub fn is_remote(transport: &str) -> bool {
    SUPPORTED_REMOTE_TYPES.contains(&transport)
}

/// Renders a JSON value as Python's `repr`, for messages.
pub fn repr(value: &Value) -> String {
    py_repr_value(value)
}

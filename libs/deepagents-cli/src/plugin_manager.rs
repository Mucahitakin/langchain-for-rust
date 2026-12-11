//! The `/plugins` manager's view models, state loading and copy (Python's
//! `tui/modals/plugin_manager/models.py`, `state.py` and `content.py`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::mcp::McpServerInfo;
use crate::skills::plugins::adapters::{
    plugin_hook_event_names, plugin_mcp_server_entries, plugin_skill_sources,
};
use crate::skills::plugins::discovery::{
    discover_plugins, load_record_marketplace, plugin_from_install_path,
};
use crate::skills::plugins::marketplace::materialize_plugin_source;
use crate::skills::plugins::store::{
    load_available_plugin_updates, load_enabled_plugin_ids, load_installed_plugins,
    load_marketplace_records,
};
use crate::skills::plugins::url::{redact_marketplace_source, redact_urls_in_text};
use crate::skills::plugins::{
    MarketplacePluginEntry, PluginContext, PluginInstance, PluginMarketplace, PluginSource,
};

/// Python's `PluginLoadState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadState {
    /// Installed but not enabled.
    Disabled,
    /// Enabled state differs from the session.
    PendingReload,
    /// Enabled and loaded.
    Enabled,
    /// Failed to load.
    Error,
    /// Registered but its files are missing.
    NeedsRepair,
}

/// Python's `_PluginRow`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PluginRow {
    /// `name@marketplace`.
    pub plugin_id: String,
    /// The description.
    pub description: String,
    /// Enabled in the plugin state.
    pub enabled: bool,
    /// The installed version.
    pub version: Option<String>,
    /// The author.
    pub author: Option<String>,
    /// The display name.
    pub display_name: String,
    /// The skill count; `None` until inspected.
    pub skill_count: Option<usize>,
    /// The skill names.
    pub skill_names: Vec<String>,
    /// Whether its MCP servers connected (`None`: unknown).
    pub mcp_connected: Option<bool>,
    /// The MCP server labels.
    pub mcp_server_names: Vec<String>,
    /// The scoped servers needing a login.
    pub mcp_login_servers: Vec<String>,
    /// The hook events.
    pub hook_events: Vec<String>,
    /// Unsupported component directories.
    pub unsupported_components: Vec<String>,
    /// Loaded into the current session.
    pub session_loaded: bool,
    /// Why an installed plugin could not load.
    pub load_error: Option<String>,
    /// Registered but its files are missing.
    pub needs_repair: bool,
    /// A newer marketplace version.
    pub available_version: Option<String>,
}

impl PluginRow {
    /// Python's `load_state`.
    pub fn load_state(&self) -> LoadState {
        if self.needs_repair {
            LoadState::NeedsRepair
        } else if self.load_error.is_some() {
            LoadState::Error
        } else if self.enabled != self.session_loaded {
            LoadState::PendingReload
        } else if self.enabled {
            LoadState::Enabled
        } else {
            LoadState::Disabled
        }
    }

    /// Python's `has_supported_components`.
    pub fn has_supported_components(&self) -> bool {
        !self.skill_names.is_empty()
            || !self.mcp_server_names.is_empty()
            || !self.hook_events.is_empty()
    }

    /// Python's `label`.
    pub fn label(&self) -> String {
        if self.display_name.is_empty() {
            self.plugin_id.split('@').next().unwrap_or_default().to_owned()
        } else {
            self.display_name.clone()
        }
    }

    /// The marketplace part of the id.
    pub fn marketplace(&self) -> &str {
        self.plugin_id.split_once('@').map_or("", |(_, m)| m)
    }
}

/// Python's `_MarketplaceRow`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarketplaceRow {
    /// The name.
    pub name: String,
    /// The redacted source.
    pub source: String,
    /// Plugins it lists; `None` when it failed to load.
    pub plugin_count: Option<usize>,
    /// Installed plugins from it.
    pub installed_count: usize,
    /// The load failure.
    pub error: Option<String>,
}

impl MarketplaceRow {
    /// Python's `has_error`.
    pub fn has_error(&self) -> bool {
        self.error.is_some()
    }
}

/// Python's `_ManagerState`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ManagerState {
    /// Not-installed plugins.
    pub available_plugins: Vec<PluginRow>,
    /// Installed plugins.
    pub installed_plugins: Vec<PluginRow>,
    /// Marketplaces.
    pub marketplaces: Vec<MarketplaceRow>,
    /// Errors, deduplicated.
    pub errors: Vec<String>,
}

fn extract_name(value: Option<&serde_json::Value>) -> Option<String> {
    match value? {
        serde_json::Value::String(text) => Some(text.clone()),
        serde_json::Value::Object(map) => map.get("name")?.as_str().map(str::to_owned),
        _ => None,
    }
}

/// Python's `_list_plugin_skill_names`.
fn list_plugin_skill_names(instance: &PluginInstance, cwd: &Path) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for (path, _label, namespace) in plugin_skill_sources(std::slice::from_ref(instance)) {
        let source = crate::skills::util::resolve(&path, cwd);
        let mut errors = Vec::new();
        let skills = crate::skills::load::load_namespaced_skills(
            &source.to_string_lossy(),
            &namespace,
            cwd,
            &mut errors,
        );
        for skill in skills {
            if !names.contains(&skill.name) {
                names.push(skill.name);
            }
        }
    }
    names
}

/// Python's `_plugin_mcp_connected`.
fn plugin_mcp_connected(instance: &PluginInstance, servers: &[McpServerInfo]) -> Option<bool> {
    let expected: BTreeSet<String> =
        plugin_mcp_server_entries(instance).into_iter().map(|(_, scoped, _)| scoped).collect();
    if expected.is_empty() {
        return None;
    }
    let connected: BTreeSet<&str> =
        servers.iter().filter(|s| s.status == "ok").map(|s| s.name.as_str()).collect();
    Some(expected.iter().all(|name| connected.contains(name.as_str())))
}

fn repair_error(plugin_id: &str) -> String {
    format!("{plugin_id}: installed files are missing; reinstall or disable it.")
}

/// The session-side inputs of a row.
#[derive(Debug, Clone, Copy)]
pub struct SessionView<'a> {
    /// Python's `_mcp_server_info`.
    pub mcp_server_info: &'a [McpServerInfo],
    /// MCP is still connecting.
    pub mcp_connecting: bool,
    /// Python's `_session_plugin_ids`.
    pub loaded_plugin_ids: &'a BTreeSet<String>,
}

/// What `_row_from_instance` reads besides the instance.
struct RowInput<'a> {
    plugin_id: &'a str,
    description: String,
    author: Option<String>,
    enabled: bool,
    load_error: Option<String>,
    display_name: String,
    needs_repair: bool,
    available_version: Option<String>,
}

/// Python's `_row_from_instance`.
fn row_from_instance(
    input: RowInput<'_>,
    instance: Option<&PluginInstance>,
    session: SessionView<'_>,
    cwd: &Path,
) -> PluginRow {
    let session_loaded = session.loaded_plugin_ids.contains(input.plugin_id);
    let entries = instance.map(plugin_mcp_server_entries).unwrap_or_default();
    let skill_names = instance.map(|i| list_plugin_skill_names(i, cwd)).unwrap_or_default();
    PluginRow {
        plugin_id: input.plugin_id.to_owned(),
        description: input.description,
        enabled: input.enabled,
        version: instance.and_then(|i| i.version.clone()),
        author: input.author,
        display_name: input.display_name,
        skill_count: instance.map(|_| skill_names.len()),
        skill_names,
        mcp_connected: match instance {
            Some(instance) if session_loaded && !session.mcp_connecting => {
                plugin_mcp_connected(instance, session.mcp_server_info)
            }
            _ => None,
        },
        mcp_server_names: entries.iter().map(|(label, _, _)| label.clone()).collect(),
        mcp_login_servers: entries
            .iter()
            .filter(|(_, _, login)| *login)
            .map(|(_, scoped, _)| scoped.clone())
            .collect(),
        hook_events: instance.map(plugin_hook_event_names).unwrap_or_default(),
        unsupported_components: instance
            .map(|i| i.inventory.unsupported.clone())
            .unwrap_or_default(),
        session_loaded,
        load_error: input.load_error,
        needs_repair: input.needs_repair,
        available_version: match instance {
            Some(i) if input.available_version != i.version => input.available_version,
            _ => None,
        },
    }
}

/// Python's `_plugin_display_name`.
fn plugin_display_name(
    marketplace_display_name: Option<&str>,
    instance: Option<&PluginInstance>,
    plugin_name: &str,
) -> String {
    if let Some(name) = marketplace_display_name.filter(|n| !n.is_empty()) {
        return name.to_owned();
    }
    if let Some(name) = instance
        .and_then(|i| i.manifest.as_ref())
        .and_then(|m| m.display_name.as_deref())
        .filter(|n| !n.is_empty())
    {
        return name.to_owned();
    }
    plugin_name.to_owned()
}

/// Python's `_instance_for_manager_row`.
fn instance_for_manager_row(
    ctx: &PluginContext<'_>,
    plugin_id: &str,
    discovered: &BTreeMap<String, PluginInstance>,
    installed: &BTreeMap<String, crate::skills::plugins::InstalledPluginEntry>,
    errors: &mut Vec<String>,
    broken: &mut BTreeSet<String>,
) -> Option<PluginInstance> {
    if let Some(instance) = discovered.get(plugin_id) {
        return Some(instance.clone());
    }
    let entry = installed.get(plugin_id)?;
    let root = std::path::PathBuf::from(&entry.install_path);
    if !root.is_dir() {
        tracing::debug!("Plugin {plugin_id} install path {} is not a directory", root.display());
        errors.push(repair_error(plugin_id));
        broken.insert(plugin_id.to_owned());
        return None;
    }
    let (plugin_name, marketplace_name) = plugin_id.split_once('@').unwrap_or((plugin_id, ""));
    let (loaded, warnings) =
        plugin_from_install_path(ctx, plugin_id, &root, marketplace_name, plugin_name);
    errors.extend(warnings);
    loaded
}

/// Python's `_preview_local_plugin_instance`: a preview from a local source.
fn preview_local_plugin_instance(
    ctx: &PluginContext<'_>,
    marketplace: &PluginMarketplace,
    plugin: &MarketplacePluginEntry,
    plugin_id: &str,
) -> Option<PluginInstance> {
    if !matches!(plugin.source, PluginSource::Local { .. }) {
        return None;
    }
    let root = materialize_plugin_source(ctx, marketplace, plugin, &mut Vec::new()).ok()??;
    if !root.is_dir() {
        return None;
    }
    let (plugin_name, marketplace_name) = plugin_id.split_once('@').unwrap_or((plugin_id, ""));
    plugin_from_install_path(ctx, plugin_id, &root, marketplace_name, plugin_name).0
}

/// Python's `_load_manager_state`.
pub fn load_manager_state(ctx: &PluginContext<'_>, session: SessionView<'_>) -> ManagerState {
    let records = load_marketplace_records(ctx, false).unwrap_or_default();
    let enabled = load_enabled_plugin_ids(ctx, false).unwrap_or_default();
    let installed = load_installed_plugins(ctx, false).unwrap_or_default();
    let available_updates = load_available_plugin_updates(ctx);
    let mut errors: Vec<String> = Vec::new();
    let result = discover_plugins(ctx);
    errors.extend(result.warnings.iter().cloned());
    errors.extend(result.broken.iter().map(|b| repair_error(&b.plugin_id)));
    let mut broken: BTreeSet<String> = BTreeSet::new();
    let discovered: BTreeMap<String, PluginInstance> =
        result.plugins.into_iter().map(|p| (p.plugin_id.clone(), p)).collect();
    let mut state = ManagerState::default();
    let installed_from =
        |name: &str| installed.keys().filter(|id| id.ends_with(&format!("@{name}"))).count();
    for (name, record) in &records {
        let marketplace = match load_record_marketplace(ctx, record, false) {
            Ok(marketplace) => marketplace,
            Err(error) => {
                let mut detail = redact_urls_in_text(error.message());
                if record.source_type != "directory" && record.source_type != "file" {
                    detail = detail.replace(&record.install_location, "<managed cache>");
                }
                errors.push(format!("{name}: {detail}"));
                state.marketplaces.push(MarketplaceRow {
                    name: name.clone(),
                    source: redact_marketplace_source(&record.source),
                    plugin_count: None,
                    installed_count: installed_from(name),
                    error: Some(detail),
                });
                continue;
            }
        };
        state.marketplaces.push(MarketplaceRow {
            name: marketplace.name.clone(),
            source: redact_marketplace_source(&record.source),
            plugin_count: Some(marketplace.plugins.len()),
            installed_count: installed_from(&marketplace.name),
            error: None,
        });
        errors.extend(marketplace.warnings.iter().map(|w| format!("{}: {w}", marketplace.name)));
        for plugin in &marketplace.plugins {
            let plugin_id = format!("{}@{}", plugin.name, marketplace.name);
            let is_installed = installed.contains_key(&plugin_id);
            let mut row_errors = Vec::new();
            let mut instance = instance_for_manager_row(
                ctx,
                &plugin_id,
                &discovered,
                &installed,
                &mut row_errors,
                &mut broken,
            );
            if instance.is_none() && !is_installed {
                instance = preview_local_plugin_instance(ctx, &marketplace, plugin, &plugin_id);
            }
            errors.extend(row_errors.iter().cloned());
            let needs_repair = broken.contains(&plugin_id);
            let load_error = (is_installed && instance.is_none() && !needs_repair).then(|| {
                row_errors
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "installed plugin could not be loaded".to_owned())
            });
            let row = row_from_instance(
                RowInput {
                    plugin_id: &plugin_id,
                    description: plugin.description.clone().unwrap_or_default(),
                    author: extract_name(plugin.author.as_ref()),
                    enabled: enabled.contains(&plugin_id),
                    load_error,
                    display_name: plugin_display_name(
                        plugin.display_name.as_deref(),
                        instance.as_ref(),
                        &plugin.name,
                    ),
                    needs_repair,
                    available_version: available_updates.get(&plugin_id).cloned(),
                },
                instance.as_ref(),
                session,
                ctx.cwd,
            );
            if is_installed {
                state.installed_plugins.push(row);
            } else {
                state.available_plugins.push(row);
            }
        }
    }
    let mut seen = BTreeSet::new();
    state.errors = errors.into_iter().filter(|e| seen.insert(e.clone())).collect();
    state
}

/// Python's `_inspect_plugin`: the row with its inspected components.
///
/// # Errors
///
/// The `Could not inspect contents: ...` text.
pub fn inspect_plugin_row(ctx: &PluginContext<'_>, row: &PluginRow) -> Result<PluginRow, String> {
    let instance = crate::skills::plugins::discovery::inspect_plugin(ctx, &row.plugin_id)
        .map_err(|e| format!("Could not inspect contents: {}", redact_urls_in_text(e.message())))?;
    let empty = BTreeSet::new();
    let session =
        SessionView { mcp_server_info: &[], mcp_connecting: false, loaded_plugin_ids: &empty };
    Ok(row_from_instance(
        RowInput {
            plugin_id: &row.plugin_id,
            description: row.description.clone(),
            author: row.author.clone(),
            enabled: row.enabled,
            load_error: None,
            display_name: row.display_name.clone(),
            needs_repair: false,
            available_version: None,
        },
        Some(&instance),
        session,
        ctx.cwd,
    ))
}

// ---------------------------------------------------------------------------
// Copy (Python's `content.py`)
// ---------------------------------------------------------------------------

/// How a span of manager copy is styled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    /// Unstyled.
    Plain,
    /// `dim`.
    Dim,
    /// `bold`.
    Bold,
    /// `bold $error`.
    BoldError,
    /// `bold $warning`.
    BoldWarning,
    /// `$warning`.
    Warning,
    /// `$success`.
    Success,
    /// `$error`.
    Error,
}

/// A line of styled spans.
pub type StyledLine = Vec<(String, Tone)>;

fn line(text: impl Into<String>, tone: Tone) -> StyledLine {
    vec![(text.into(), tone)]
}

/// The glyphs the copy uses.
#[derive(Debug, Clone, Copy)]
pub struct CopyGlyphs {
    /// `checkmark`.
    pub checkmark: &'static str,
    /// `separator`.
    pub separator: &'static str,
    /// `bullet`.
    pub bullet: &'static str,
    /// `error`.
    pub error: &'static str,
}

/// Python's `_load_state_label`.
fn load_state_label(row: &PluginRow, g: CopyGlyphs) -> Option<String> {
    match row.load_state() {
        LoadState::NeedsRepair => Some("needs repair".into()),
        LoadState::Error => Some("error".into()),
        LoadState::PendingReload => Some("pending /reload".into()),
        LoadState::Enabled => Some(format!("{} enabled", g.checkmark)),
        LoadState::Disabled => None,
    }
}

/// Python's `_plugin_prompt`: the two-line option label.
pub fn plugin_prompt(row: &PluginRow, status: Option<&str>, g: CopyGlyphs) -> Vec<StyledLine> {
    let mut meta: Vec<(String, Tone)> =
        vec![("Plugin".into(), Tone::Dim), (row.marketplace().to_owned(), Tone::Dim)];
    let state = row.load_state();
    if let Some(label) = load_state_label(row, g) {
        let tone = match state {
            LoadState::Enabled => Tone::Bold,
            LoadState::Error => Tone::BoldError,
            LoadState::NeedsRepair => Tone::BoldWarning,
            _ => Tone::Dim,
        };
        meta.push((label, tone));
    }
    if row.available_version.is_some() {
        meta.push(("update available".into(), Tone::BoldWarning));
    }
    if let Some(count) = row.skill_count.filter(|c| *c > 0) {
        let label = if count == 1 { "skill" } else { "skills" };
        meta.push((format!("{count} {label}"), Tone::Dim));
    }
    if state == LoadState::Enabled {
        match row.mcp_connected {
            Some(true) => meta.push((format!("{} connected", g.checkmark), Tone::Dim)),
            Some(false) => meta.push(("run /reload to connect".into(), Tone::BoldWarning)),
            None => {}
        }
    } else if state == LoadState::PendingReload
        && row.session_loaded
        && row.mcp_connected == Some(true)
    {
        meta.push((format!("{} connected", g.checkmark), Tone::Dim));
    }
    if let Some(status) = status {
        meta.push((status.to_owned(), Tone::Dim));
    }
    let separator = format!(" {} ", g.separator);
    let mut first = vec![(row.label(), Tone::Plain), (separator.clone(), Tone::Dim)];
    for (index, part) in meta.into_iter().enumerate() {
        if index > 0 {
            first.push((separator.clone(), Tone::Dim));
        }
        first.push(part);
    }
    let description = if row.description.is_empty() {
        "No description provided.".to_owned()
    } else {
        row.description.clone()
    };
    vec![first, vec![("  ".into(), Tone::Plain), (description, Tone::Dim)]]
}

/// Python's `_component_summary_lines`.
fn component_summary_lines(row: &PluginRow) -> Vec<String> {
    let mut lines = Vec::new();
    if !row.skill_names.is_empty() {
        lines.push(format!("Skills: {}", row.skill_names.join(", ")));
    } else if let Some(count) = row.skill_count.filter(|c| *c > 0) {
        lines.push(format!("Skills: {count}"));
    }
    if !row.mcp_server_names.is_empty() {
        lines.push(format!("MCP: {}", row.mcp_server_names.join(", ")));
    }
    if !row.hook_events.is_empty() {
        lines.push(format!("Hooks: {}", row.hook_events.join(", ")));
    }
    if !row.unsupported_components.is_empty() {
        lines.push(format!("Unsupported (not loaded): {}", slashed(&row.unsupported_components)));
    }
    lines
}

fn slashed(components: &[String]) -> String {
    components.iter().map(|c| format!("{c}/")).collect::<Vec<_>>().join(", ")
}

/// Python's `_unsupported_summary`.
fn unsupported_summary(components: &[String]) -> String {
    format!("Found unsupported: {}.", slashed(components))
}

const NO_SUPPORTED: &str = "No supported components (skills/MCP/hooks).";

/// Python's `_will_install_lines`.
fn will_install_lines(row: &PluginRow) -> Vec<String> {
    let lines = component_summary_lines(row);
    if row.has_supported_components() || row.skill_count.is_some_and(|c| c > 0) {
        return lines;
    }
    if !row.unsupported_components.is_empty() {
        return vec![NO_SUPPORTED.into(), unsupported_summary(&row.unsupported_components)];
    }
    if row.skill_count.is_none() {
        return vec!["Contents not inspected. Choose Inspect contents to preview.".into()];
    }
    vec![NO_SUPPORTED.into(), "agents/ and commands/ are not loaded by deepagents-code.".into()]
}

/// Python's `_installed_component_lines`.
fn installed_component_lines(row: &PluginRow) -> Vec<String> {
    if row.needs_repair {
        return vec!["Unavailable until the plugin is reinstalled.".into()];
    }
    let lines = component_summary_lines(row);
    if !lines.is_empty() {
        if !row.has_supported_components() && !row.unsupported_components.is_empty() {
            return vec![NO_SUPPORTED.into(), unsupported_summary(&row.unsupported_components)];
        }
        return lines;
    }
    vec!["No components found.".into()]
}

/// Python's `_status_lines`.
fn status_lines(row: &PluginRow, g: CopyGlyphs) -> Vec<StyledLine> {
    match row.load_state() {
        LoadState::NeedsRepair => vec![
            line(
                "Status: Needs repair \u{2014} installed files are missing, so this plugin's \
                 tools are unavailable.",
                Tone::Warning,
            ),
            line("Reinstall to restore its files, or disable it.", Tone::Dim),
        ],
        LoadState::Error => {
            let detail = row.load_error.as_deref().unwrap_or("Plugin failed to load.");
            vec![
                line(format!("Status: Error \u{2014} {detail}"), Tone::Dim),
                line("Fix the error, then run /reload.", Tone::Dim),
            ]
        }
        LoadState::Disabled => vec![
            line("Status: Disabled", Tone::Dim),
            line("Enable the plugin, then run /reload to load it.", Tone::Dim),
        ],
        LoadState::PendingReload if row.enabled => vec![
            line(format!("Status: Installed {} pending /reload", g.separator), Tone::Dim),
            line("Run /reload to load this plugin into the current session.", Tone::Dim),
        ],
        LoadState::PendingReload => vec![
            line(format!("Status: Disabled {} pending /reload", g.separator), Tone::Dim),
            line("Run /reload to unload this plugin from the current session.", Tone::Dim),
        ],
        LoadState::Enabled => {
            let mut lines = vec![line(format!("Status: {} Enabled", g.checkmark), Tone::Success)];
            if row.mcp_connected == Some(false) {
                lines.push(line(
                    "Run /reload to rebuild the agent with this plugin's MCP tools.",
                    Tone::Dim,
                ));
            }
            lines
        }
    }
}

/// Splits multi-line text into dim/plain lines.
fn text_lines(text: &str, tone: Tone) -> Vec<StyledLine> {
    text.split('\n').map(|l| line(l, tone)).collect()
}

/// Python's `_plugin_details_content`.
pub fn plugin_details_content(row: &PluginRow, inspecting: bool) -> Vec<StyledLine> {
    let mut lines = vec![
        line("Plugin details", Tone::Bold),
        Vec::new(),
        line(row.label(), Tone::Bold),
        line(format!("from {}", row.marketplace()), Tone::Dim),
    ];
    if let Some(version) = &row.version {
        lines.push(line(format!("Version: {version}"), Tone::Dim));
    }
    if !row.description.is_empty() {
        lines.push(Vec::new());
        lines.extend(text_lines(&row.description, Tone::Plain));
    }
    if let Some(author) = &row.author {
        lines.push(Vec::new());
        lines.push(line(format!("By: {author}"), Tone::Dim));
    }
    lines.push(Vec::new());
    lines.push(line("Will install:", Tone::Bold));
    let items = if inspecting {
        vec!["Downloading and inspecting contents...".to_owned()]
    } else {
        will_install_lines(row)
    };
    lines.extend(items.into_iter().map(|i| vec![("  ".into(), Tone::Plain), (i, Tone::Dim)]));
    lines.push(Vec::new());
    lines.push(line(
        "Make sure you trust a plugin before installing, updating, or using it.",
        Tone::Dim,
    ));
    lines
}

/// Python's `_installed_plugin_details_content`.
pub fn installed_plugin_details_content(row: &PluginRow, g: CopyGlyphs) -> Vec<StyledLine> {
    let mut lines = vec![line(format!("{} @ {}", row.label(), row.marketplace()), Tone::Bold)];
    if let Some(version) = &row.version {
        lines.push(line(format!("Version: {version}"), Tone::Dim));
    }
    if let Some(available) = &row.available_version {
        lines.push(line(format!("Update available: {available}"), Tone::BoldWarning));
    }
    if !row.description.is_empty() {
        lines.push(Vec::new());
        lines.extend(text_lines(&row.description, Tone::Plain));
    }
    if let Some(author) = &row.author {
        lines.push(Vec::new());
        lines.push(line(format!("Author: {author}"), Tone::Dim));
    }
    lines.push(Vec::new());
    lines.extend(status_lines(row, g));
    lines.push(Vec::new());
    lines.push(line("Installed components:", Tone::Bold));
    lines.extend(
        installed_component_lines(row)
            .into_iter()
            .map(|i| vec![("  ".into(), Tone::Plain), (i, Tone::Dim)]),
    );
    lines
}

/// Python's `_marketplace_label`.
pub fn marketplace_label(row: &MarketplaceRow, g: CopyGlyphs) -> StyledLine {
    let prefix = format!("{} {} {} {} ", row.name, g.bullet, row.source, g.bullet);
    if row.has_error() {
        return vec![(prefix, Tone::Plain), (format!("{} Error", g.error), Tone::Error)];
    }
    vec![(format!("{prefix}{} available", row.plugin_count.unwrap_or_default()), Tone::Plain)]
}

/// Python's `_marketplace_details_content`.
pub fn marketplace_details_content(row: &MarketplaceRow) -> Vec<StyledLine> {
    let available = if row.has_error() {
        "Unavailable".to_owned()
    } else {
        format!("{} available", row.plugin_count.unwrap_or_default())
    };
    vec![
        line(row.name.clone(), Tone::Bold),
        line(format!("Source: {}", row.source), Tone::Dim),
        line(format!("Plugins: {available}"), Tone::Dim),
        line(format!("Installed: {}", row.installed_count), Tone::Dim),
    ]
}

/// Python's `_marketplace_removal_content`.
pub fn marketplace_removal_content(row: &MarketplaceRow) -> Vec<StyledLine> {
    let suffix = if row.installed_count == 1 { "" } else { "s" };
    let detail = if row.installed_count > 0 {
        format!(
            "This removes the marketplace and uninstalls {} plugin{suffix} from it.",
            row.installed_count
        )
    } else {
        "This removes the marketplace from your installed list.".to_owned()
    };
    vec![
        line(format!("Remove marketplace {}?", row.name), Tone::Bold),
        Vec::new(),
        line(detail, Tone::Dim),
    ]
}

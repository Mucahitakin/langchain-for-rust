//! Plugins, Python's `deepagents_code.plugins`: marketplaces (local
//! directories and files, GitHub and Git repositories cloned with `git`,
//! JSON catalogs over HTTPS), installs in a versioned cache, enablement,
//! updates, and what a plugin brings: skills, MCP servers and hooks.
//!
//! Plugins' `pythonExtensions` (Python files loaded into the agent with
//! `DEEPAGENTS_CODE_EXPERIMENTAL`) are the one part that is not ported: they
//! are Python code.

pub mod adapters;
pub mod discovery;
pub mod manifest;
pub mod marketplace;
pub mod store;
pub mod url;

use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::env::Env;
use crate::paths::Paths;

/// What plugin code reads from the outside: the profile, the environment
/// snapshot (for `DEEPAGENTS_CODE_PLUGIN_CACHE_DIR`, `~` and `git`), and the
/// working directory relative paths resolve against.
#[derive(Debug, Clone, Copy)]
pub struct PluginContext<'a> {
    /// The profile.
    pub paths: &'a Paths,
    /// The environment.
    pub env: &'a Env,
    /// The working directory.
    pub cwd: &'a Path,
}

/// A failure, by the Python exception it stands for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PluginError {
    /// `MarketplaceError` (a `ValueError`).
    Marketplace(String),
    /// `PluginManifestError` (a `ValueError`).
    Manifest(String),
    /// `PluginStateError` (an `OSError`).
    State(String),
    /// `FileNotFoundError`.
    NotFound(String),
    /// Another `OSError`.
    Os(String),
    /// A `ValueError`.
    Value(String),
    /// `filelock.Timeout`: another plugin operation holds the lock.
    Timeout(String),
}

impl PluginError {
    /// `str(exc)`.
    pub fn message(&self) -> &str {
        match self {
            Self::Marketplace(m)
            | Self::Manifest(m)
            | Self::State(m)
            | Self::NotFound(m)
            | Self::Os(m)
            | Self::Value(m)
            | Self::Timeout(m) => m,
        }
    }

    /// The qualified Python exception name, as a traceback's last line
    /// shows it.
    pub fn python_name(&self) -> &'static str {
        match self {
            Self::Marketplace(_) => "deepagents_code.plugins.marketplace.MarketplaceError",
            Self::Manifest(_) => "deepagents_code.plugins.manifest.PluginManifestError",
            Self::State(_) => "deepagents_code.plugins.store.PluginStateError",
            Self::NotFound(_) => "FileNotFoundError",
            Self::Os(_) => "OSError",
            Self::Value(_) => "ValueError",
            Self::Timeout(_) => "filelock._error.Timeout",
        }
    }
}

impl std::fmt::Display for PluginError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

impl From<std::io::Error> for PluginError {
    fn from(error: std::io::Error) -> Self {
        Self::Os(error.to_string())
    }
}

/// A result of plugin code.
pub type PluginResult<T> = Result<T, PluginError>;

/// How a marketplace was added, Python's `MarketplaceSourceType`.
pub const MARKETPLACE_SOURCE_TYPES: [&str; 5] = ["directory", "file", "github", "git", "url"];

/// A parsed marketplace source, Python's `MarketplaceSource`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MarketplaceSource {
    /// `directory` or `file`.
    Local {
        /// `directory` or `file`.
        source_type: String,
        /// The resolved path.
        value: String,
    },
    /// `github` (`owner/repo`) or `git` (a clone URL), with a branch or tag.
    Repository {
        /// `github` or `git`.
        source_type: String,
        /// `owner/repo` or the URL.
        value: String,
        /// Branch or tag.
        git_ref: Option<String>,
    },
    /// A marketplace JSON over HTTPS.
    Url {
        /// The URL.
        value: String,
    },
}

impl MarketplaceSource {
    /// `source.source_type`.
    pub fn source_type(&self) -> &str {
        match self {
            Self::Local { source_type, .. } | Self::Repository { source_type, .. } => source_type,
            Self::Url { .. } => "url",
        }
    }

    /// `source.value`.
    pub fn value(&self) -> &str {
        match self {
            Self::Local { value, .. } | Self::Repository { value, .. } | Self::Url { value } => {
                value
            }
        }
    }
}

/// Where a marketplace plugin comes from, Python's `PluginSource`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PluginSource {
    /// A path relative to the marketplace.
    Local {
        /// The path.
        path: String,
    },
    /// `github`, `git-subdir` or `url`: a repository and an optional ref and
    /// subdirectory.
    Repository {
        /// `github`, `git-subdir` or `url`.
        source_type: String,
        /// `owner/repo` for `github`, otherwise the URL.
        location: String,
        /// Branch or tag.
        git_ref: Option<String>,
        /// Subdirectory of the plugin.
        path: Option<String>,
    },
}

impl PluginSource {
    /// Python's dataclass `repr`.
    pub fn py_repr(&self) -> String {
        let opt = |v: &Option<String>| v.as_deref().map_or("None".into(), crate::paths::py_repr);
        match self {
            Self::Local { path } => format!(
                "LocalPluginSource(source_type='local', path={})",
                crate::paths::py_repr(path)
            ),
            Self::Repository { source_type, location, git_ref, path } => {
                let (class, field) = match source_type.as_str() {
                    "github" => ("GithubPluginSource", "repo"),
                    "git-subdir" => ("GitSubdirectoryPluginSource", "url"),
                    _ => ("UrlPluginSource", "url"),
                };
                format!(
                    "{class}(source_type={}, {field}={}, ref={}, path={})",
                    crate::paths::py_repr(source_type),
                    crate::paths::py_repr(location),
                    opt(git_ref),
                    opt(path)
                )
            }
        }
    }
}

/// A plugin of a marketplace catalog, Python's `MarketplacePluginEntry`.
#[derive(Debug, Clone, PartialEq)]
pub struct MarketplacePluginEntry {
    /// The plugin name.
    pub name: String,
    /// Where it comes from.
    pub source: PluginSource,
    /// `description`.
    pub description: Option<String>,
    /// `author`: a string or an object.
    pub author: Option<Value>,
    /// `displayName`.
    pub display_name: Option<String>,
}

/// A parsed marketplace, Python's `PluginMarketplace`.
#[derive(Debug, Clone, PartialEq)]
pub struct PluginMarketplace {
    /// The name.
    pub name: String,
    /// The root plugin paths are relative to.
    pub root: PathBuf,
    /// The manifest file.
    pub manifest_path: PathBuf,
    /// `metadata`.
    pub metadata: Map<String, Value>,
    /// The plugins.
    pub plugins: Vec<MarketplacePluginEntry>,
    /// Entries skipped.
    pub warnings: Vec<String>,
}

/// A configured marketplace, Python's `MarketplaceRecord`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MarketplaceRecord {
    /// The name.
    pub name: String,
    /// One of [`MARKETPLACE_SOURCE_TYPES`].
    pub source_type: String,
    /// The source as added.
    pub source: String,
    /// The local directory or file.
    pub install_location: String,
    /// Branch or tag of a repository.
    pub git_ref: Option<String>,
}

/// An install record, Python's `InstalledPluginEntry`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstalledPluginEntry {
    /// The cached plugin root.
    pub install_path: String,
    /// The manifest version.
    pub version: Option<String>,
}

/// A parsed plugin manifest, Python's `PluginManifest`.
#[derive(Debug, Clone, PartialEq)]
pub struct PluginManifest {
    /// `name`.
    pub name: Option<String>,
    /// `version`.
    pub version: Option<String>,
    /// Paths of `skills`, `mcpServers` and `hooks`.
    pub component_paths: Vec<(String, Vec<PathBuf>)>,
    /// Inline `mcpServers`.
    pub inline_mcp: Map<String, Value>,
    /// Inline `hooks`, as a `hooks.json` document.
    pub inline_hooks: Map<String, Value>,
    /// `pythonExtensions` entry files (not loaded by the port).
    pub python_extensions: Vec<PathBuf>,
    /// `displayName`.
    pub display_name: Option<String>,
    /// `extensions["com.langchain.deepagents.code"].autoUpdate`.
    pub auto_update: bool,
}

impl PluginManifest {
    /// The paths of a component field.
    pub fn component(&self, field: &str) -> &[PathBuf] {
        self.component_paths.iter().find(|(f, _)| f == field).map_or(&[], |(_, p)| p.as_slice())
    }
}

/// What a plugin brings, Python's `ComponentInventory`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ComponentInventory {
    /// Skill directories (or a root `SKILL.md`).
    pub skills: Vec<PathBuf>,
    /// MCP configuration files.
    pub mcp_files: Vec<PathBuf>,
    /// `hooks.json` documents.
    pub hook_files: Vec<PathBuf>,
    /// `agents` and `commands` directories, which are not loaded.
    pub unsupported: Vec<String>,
    /// Problems found.
    pub warnings: Vec<String>,
}

/// An installed, enabled plugin, Python's `PluginInstance`.
#[derive(Debug, Clone, PartialEq)]
pub struct PluginInstance {
    /// `name@marketplace`.
    pub plugin_id: String,
    /// The plugin name.
    pub name: String,
    /// The marketplace.
    pub marketplace: String,
    /// The manifest version.
    pub version: Option<String>,
    /// The plugin root.
    pub root: PathBuf,
    /// Its writable data directory.
    pub data_dir: PathBuf,
    /// The manifest.
    pub manifest: Option<PluginManifest>,
    /// Its components.
    pub inventory: ComponentInventory,
}

/// An enabled plugin whose files are missing, Python's `BrokenPluginInstall`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrokenPluginInstall {
    /// `name@marketplace`.
    pub plugin_id: String,
    /// The registered path.
    pub install_path: String,
}

impl BrokenPluginInstall {
    /// The notice for the user.
    pub fn message(&self) -> String {
        format!(
            "Plugin {} needs repair: its installed files are missing, so its tools are \
             unavailable. Reinstall or disable it from /plugins.",
            self.plugin_id
        )
    }
}

/// Python's `PluginDiscoveryResult`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PluginDiscoveryResult {
    /// The plugins.
    pub plugins: Vec<PluginInstance>,
    /// Problems.
    pub warnings: Vec<String>,
    /// Enabled plugins whose files are missing.
    pub broken: Vec<BrokenPluginInstall>,
}

/// A version of a plugin that differs from the installed one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginUpdate {
    /// `name@marketplace`.
    pub plugin_id: String,
    /// The installed version.
    pub installed_version: Option<String>,
    /// The marketplace version.
    pub available_version: String,
}

impl PluginUpdate {
    /// The installed version, or `unversioned`.
    pub fn installed_label(&self) -> &str {
        self.installed_version.as_deref().unwrap_or("unversioned")
    }
}

/// Python's `PluginUpdateResult`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PluginUpdateResult {
    /// Updates installed.
    pub updated: Vec<PluginUpdate>,
    /// Updates not installed.
    pub available: Vec<PluginUpdate>,
    /// Those of `available` not reported before.
    pub newly_available: Vec<PluginUpdate>,
    /// Plugins without a version on either side.
    pub unversioned: Vec<String>,
    /// Failures, redacted.
    pub errors: Vec<String>,
}

/// Python's `split_plugin_id`.
///
/// # Errors
///
/// When either part is missing.
pub fn split_plugin_id(plugin_id: &str) -> Result<(String, String), PluginError> {
    let invalid = || {
        PluginError::Value(format!(
            "Invalid plugin id {}; expected name@marketplace",
            crate::paths::py_repr(plugin_id)
        ))
    };
    let (plugin, marketplace) = plugin_id.rsplit_once('@').ok_or_else(invalid)?;
    if plugin.is_empty() || marketplace.is_empty() {
        return Err(invalid());
    }
    Ok((plugin.to_owned(), marketplace.to_owned()))
}

/// Python's `json_value`: keeps what JSON can hold (everything a decoded
/// document holds).
pub fn json_object(value: Option<&Value>) -> Map<String, Value> {
    match value {
        Some(Value::Object(map)) => map.clone(),
        _ => Map::new(),
    }
}

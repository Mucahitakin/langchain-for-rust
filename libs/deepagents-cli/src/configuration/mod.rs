//! The configuration manifest and its ranked resolver, Python's
//! `config_manifest` and `configuration` package.
//!
//! Every option `dcode` reads is declared once in [`OPTIONS`] (generated from
//! Python's `get_config_options()`), with its environment variables, its
//! `config.toml` path, its CLI flag and its typed default. [`Resolver`]
//! resolves an option through the ranked provider chain — managed policy
//! (`managed_config.toml`), the CLI, the environment (honouring the
//! `DEEPAGENTS_CODE_` prefix), the user's `config.toml`, then the default —
//! and reports the effective value with its source.
//!
//! The quickest entry point is [`resolve_option`]:
//!
//! ```no_run
//! # use deepagents_cli::configuration::{ConfigSources, resolve_option};
//! # fn demo(sources: &ConfigSources<'_>) {
//! if let Some(resolved) = resolve_option(sources, "interpreter.memory_limit_mb") {
//!     println!("{} from {}", resolved.value.py_str(), resolved.source());
//! }
//! # }
//! ```

mod managed;
mod options;
mod resolve;
mod theme;
mod value;

pub use managed::{
    ENFORCED_MANAGED_KEYS, MANAGED_SOURCE, MANAGED_TABLE_PATHS, ManagedHealth, ResolvedManagedPath,
    load_managed_snapshot, managed_config_path, managed_policy_violations, managed_rejections,
    managed_snapshot_health, resolve_managed_path, set_managed_config_path_override,
    validate_remote_source_url,
};
pub use options::OPTIONS;
pub use resolve::{
    CLI_RANK, ConfigSources, DEFAULT_RANK, ENVIRONMENT_RANK, MANAGED_RANK, ProviderHealth,
    ProviderResult, ProviderStatus, RankedValue, ResolvedValue, Resolver, TomlSnapshot, USER_RANK,
    classify_env_bool, coerce_environment_value, coerce_toml_value, is_env_truthy,
    load_config_table, load_toml_file, managed_decided, normalize_duration, normalize_iso_datetime,
    parse_interpreter_ptc, parse_model_allowlist, resolve_auto_classifier_model_with_source,
    resolve_auto_classifier_timeout_with_source, resolve_mcp_startup_timeout_with_source,
    resolve_mcp_tool_timeout_with_source, resolve_option, resolve_option_value,
    resolve_read_project_dotenv, resolve_startup_mode_with_source,
};
pub use theme::{DEFAULT_THEME, ThemeEntry, ThemeRegistry, resolve_terminal_mapping};
pub use value::{PyValue, float_repr, parse_toml};

/// How an option's raw env/TOML value is coerced, Python's `OptionKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptionKind {
    /// `1`/`true`/`yes`/`on` or `0`/`false`/`no`/`off`.
    Bool,
    /// A bool whose default follows debug or experimental mode.
    BoolModeDefault,
    /// Any non-empty env value enables the flag.
    BoolPresence,
    /// An integer.
    Int,
    /// An integer `>= 0`.
    NonNegativeInt,
    /// A number.
    Float,
    /// A string.
    Str,
    /// A stripped, non-empty string.
    NonEmptyStr,
    /// An ISO 8601 date or aware datetime, normalized to UTC.
    IsoDatetime,
    /// A duration such as `7d`.
    DurationSeconds,
    /// A list of `provider:model` specs and `provider:*` wildcards.
    ModelList,
    /// `ask`, `always` or `never`.
    ExtensionTrust,
    /// A log level.
    LogLevel,
    /// A shell allow-list.
    ShellList,
    /// Extra skill directories.
    SkillsDirs,
    /// The interpreter's programmatic tool-calling list.
    Ptc,
    /// `block` or `underline`.
    CursorStyle,
    /// `manual`, `auto` or `yolo`.
    StartupMode,
    /// A theme name.
    Theme,
    /// A user-defined table passed through for display.
    Structured,
}

impl OptionKind {
    /// Python's `_KIND_TYPE_LABEL`, the `type` shown by `config --verbose`.
    pub fn type_label(self) -> &'static str {
        match self {
            Self::Bool | Self::BoolModeDefault | Self::BoolPresence => "bool",
            Self::Int => "int",
            Self::NonNegativeInt => "int (>= 0)",
            Self::Float => "float",
            Self::Str
            | Self::ExtensionTrust
            | Self::LogLevel
            | Self::CursorStyle
            | Self::StartupMode => "str",
            Self::NonEmptyStr => "non-empty str",
            Self::IsoDatetime => "ISO 8601 date or timezone-aware datetime",
            Self::DurationSeconds => "duration (for example, 7d)",
            Self::ModelList => "list[provider:model]",
            Self::ShellList => "list[str]",
            Self::SkillsDirs => "list[path]",
            Self::Ptc => "str | list[str]",
            Self::Theme => "theme",
            Self::Structured => "table",
        }
    }
}

/// How valid provider values compose, Python's `MergeStrategy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeStrategy {
    /// The strongest tier wins.
    Replace,
    /// Lists accumulate from the weakest tier up.
    Union,
    /// Tables merge leaf by leaf.
    DeepMerge,
}

/// A manifest default, Python's `ConfigOption.default`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DefaultValue {
    /// `None`.
    None,
    /// A bool.
    Bool(bool),
    /// An int.
    Int(i64),
    /// A float.
    Float(f64),
    /// A string.
    Str(&'static str),
}

impl DefaultValue {
    /// The default as a value.
    pub fn to_value(self) -> PyValue {
        match self {
            Self::None => PyValue::None,
            Self::Bool(b) => PyValue::Bool(b),
            Self::Int(i) => PyValue::Int(i),
            Self::Float(f) => PyValue::Float(f),
            Self::Str(s) => PyValue::str(s),
        }
    }

    /// Whether the default is `None`.
    pub fn is_none(self) -> bool {
        matches!(self, Self::None)
    }
}

/// A session flag bound to an option, Python's `CliSpec`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CliSpec {
    /// The long flag, such as `--auto-approve`.
    pub flag: &'static str,
    /// The argparse destination, when it is not derived from `flag`.
    pub dest: Option<&'static str>,
    /// Other flags that set the option, such as `--yolo`.
    pub companion_flags: &'static [&'static str],
}

impl CliSpec {
    /// Python's `dest_name`.
    pub fn dest_name(&self) -> String {
        self.dest.map_or_else(|| dest_of(self.flag), str::to_owned)
    }

    /// Python's `display_flags`.
    pub fn display_flags(&self) -> String {
        std::iter::once(self.flag)
            .chain(self.companion_flags.iter().copied())
            .collect::<Vec<_>>()
            .join("/")
    }
}

/// The argparse destination of a long flag.
pub fn dest_of(flag: &str) -> String {
    flag.trim_start_matches('-').replace('-', "_")
}

/// One configuration option, Python's `ConfigOption`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConfigOption {
    /// The dotted key, such as `interpreter.memory_limit_mb`.
    pub key: &'static str,
    /// The display group.
    pub group: &'static str,
    /// One-line description.
    pub summary: &'static str,
    /// How raw values are coerced.
    pub kind: OptionKind,
    /// The typed default.
    pub default: DefaultValue,
    /// The environment variable.
    pub env_var: Option<&'static str>,
    /// Further environment variables, weaker than `env_var`.
    pub fallback_env_vars: &'static [&'static str],
    /// Whether the fallbacks honour the `DEEPAGENTS_CODE_` prefix.
    pub prefix_aware_fallbacks: bool,
    /// The `config.toml` path.
    pub toml_keys: Option<&'static [&'static str]>,
    /// Whether the TOML boolean means the opposite of the option.
    pub invert_toml_bool: bool,
    /// The flag shown in the catalog.
    pub cli_flag: Option<&'static str>,
    /// The session flag that sets the option.
    pub cli: Option<CliSpec>,
    /// Whether the value is secret.
    pub redacted: bool,
    /// The Python module the provider integration needs.
    pub dependency_module: Option<&'static str>,
    /// The Python extra that installs it.
    pub install_extra: Option<&'static str>,
    /// The provider a credential belongs to.
    pub provider: Option<&'static str>,
    /// Whether a blank env value means `False`.
    pub empty_env_is_false: bool,
    /// How tiers compose.
    pub merge_strategy: MergeStrategy,
}

impl ConfigOption {
    /// Python's `type` property.
    pub fn type_label(&self) -> &'static str {
        self.kind.type_label()
    }

    /// Python's `toml_path`: `[section].key`, or the bare leaf.
    pub fn toml_path(&self) -> Option<String> {
        let keys = self.toml_keys?;
        let (leaf, sections) = keys.split_last()?;
        if sections.is_empty() {
            return Some((*leaf).to_owned());
        }
        Some(format!("[{}].{leaf}", sections.join(".")))
    }
}

/// Every option, Python's `get_config_options()`.
pub fn get_config_options() -> &'static [ConfigOption] {
    &OPTIONS
}

/// The option for `key`, Python's `get_option`.
pub fn get_option(key: &str) -> Option<&'static ConfigOption> {
    OPTIONS.iter().find(|opt| opt.key == key)
}

/// Every key in manifest order, Python's `option_keys`.
pub fn option_keys() -> Vec<&'static str> {
    OPTIONS.iter().map(|opt| opt.key).collect()
}

/// Options under a dotted section, case-insensitively, Python's
/// `options_with_key_prefix`.
pub fn options_with_key_prefix(prefix: &str) -> Vec<&'static ConfigOption> {
    if prefix.is_empty() {
        return Vec::new();
    }
    let section = format!("{}.", casefold(prefix));
    OPTIONS.iter().filter(|opt| casefold(opt.key).starts_with(&section)).collect()
}

/// The option that owns a TOML path, Python's `option_for_toml_path`.
pub fn option_for_toml_path(path: &[&str]) -> Option<&'static ConfigOption> {
    OPTIONS.iter().find(|opt| opt.toml_keys.is_some_and(|keys| keys == path))
}

/// Group names in first-seen order, Python's `iter_groups`.
pub fn iter_groups<'a>(options: impl IntoIterator<Item = &'a ConfigOption>) -> Vec<&'static str> {
    let mut groups: Vec<&'static str> = Vec::new();
    for opt in options {
        if !groups.contains(&opt.group) {
            groups.push(opt.group);
        }
    }
    groups
}

/// Python's `str.casefold` for the keys and names this module compares.
pub fn casefold(text: &str) -> String {
    text.chars()
        .flat_map(|c| match c {
            'ß' => vec!['s', 's'],
            c => c.to_lowercase().collect(),
        })
        .collect()
}

/// Python's `LANGSMITH_PROJECT_DEFAULT`.
pub const LANGSMITH_PROJECT_DEFAULT: &str = "deepagents-code";

/// Python's `AUTO_CLASSIFIER_TIMEOUT_SECONDS_DEFAULT`.
pub const AUTO_CLASSIFIER_TIMEOUT_SECONDS_DEFAULT: f64 = 20.0;
/// Python's `AUTO_CLASSIFIER_TIMEOUT_FLOOR`.
pub const AUTO_CLASSIFIER_TIMEOUT_FLOOR: f64 = 1.0;
/// Python's `AUTO_CLASSIFIER_TIMEOUT_CEILING`.
pub const AUTO_CLASSIFIER_TIMEOUT_CEILING: f64 = 300.0;
/// Python's `MCP_TOOL_TIMEOUT_SECONDS_DEFAULT`.
pub const MCP_TOOL_TIMEOUT_SECONDS_DEFAULT: f64 = 120.0;
/// Python's `MCP_TOOL_TIMEOUT_FLOOR`.
pub const MCP_TOOL_TIMEOUT_FLOOR: f64 = 1.0;
/// Python's `MCP_TOOL_TIMEOUT_CEILING`.
pub const MCP_TOOL_TIMEOUT_CEILING: f64 = 900.0;
/// Python's `MCP_STARTUP_TIMEOUT_SECONDS_DEFAULT`.
pub const MCP_STARTUP_TIMEOUT_SECONDS_DEFAULT: f64 = 30.0;
/// Python's `MCP_STARTUP_TIMEOUT_FLOOR`.
pub const MCP_STARTUP_TIMEOUT_FLOOR: f64 = 1.0;
/// Python's `MCP_STARTUP_TIMEOUT_CEILING`.
pub const MCP_STARTUP_TIMEOUT_CEILING: f64 = 600.0;
/// Python's `RECURSION_LIMIT_FLOOR`.
pub const RECURSION_LIMIT_FLOOR: i64 = 25;
/// Python's `RECURSION_LIMIT_CEILING`.
pub const RECURSION_LIMIT_CEILING: i64 = 100_000;
/// Python's `INHERIT_CLASSIFIER_MODEL`.
pub const INHERIT_CLASSIFIER_MODEL: &str = "__dcode_inherit_classifier__";
/// Python's `AUTO_NOTICE_VERSION`.
pub const AUTO_NOTICE_VERSION: &str = "2026-07-24";

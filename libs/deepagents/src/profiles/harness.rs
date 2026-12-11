//! Harness profiles, Python's `profiles/harness/harness_profiles.py`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use langchain::agents::middleware::Middleware;
use langchain::utils::python::repr_str;
use langchain::{Error, Result};
use serde_json::{Map, Value};

use super::excluded::REQUIRED_MIDDLEWARE_NAMES;

/// The short names [`HarnessProfile::excludes`] understands, from before
/// exclusions matched [`Middleware::name`] exactly.
#[doc(hidden)]
pub const MIDDLEWARE_NAMES: [&str; 11] = [
    "filesystem",
    "subagents",
    "summarization",
    "patch_tool_calls",
    "offload",
    "memory",
    "skills",
    "todo_list",
    "anthropic_prompt_caching",
    "unsupported_content",
    "model_refusal",
];

/// Edits of the auto-added `general-purpose` subagent, Python's
/// `GeneralPurposeSubagentProfile`. They apply only to the subagent that
/// [`create_deep_agent`](crate::create_deep_agent) adds when no subagent named
/// `general-purpose` is given. Unset fields keep the default.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GeneralPurposeSubAgent {
    /// Whether to add it: `None` inherits when merging and otherwise means
    /// yes, `Some(true)` forces it (a model profile can re-enable what a
    /// provider profile disabled), `Some(false)` leaves it out. Without it and
    /// without other synchronous subagents the main agent has no `task` tool.
    pub enabled: Option<bool>,
    /// What the main agent is told about it, instead of the default.
    pub description: Option<String>,
    /// Its system prompt, instead of the default. It wins over the profile's
    /// [`base_system_prompt`](HarnessProfile::base_system_prompt) for this
    /// subagent; the profile's suffix still follows.
    pub system_prompt: Option<String>,
}

/// Python's name for [`GeneralPurposeSubAgent`].
pub type GeneralPurposeSubagentProfile = GeneralPurposeSubAgent;

const GENERAL_PURPOSE_KEYS: [&str; 3] = ["enabled", "description", "system_prompt"];

impl GeneralPurposeSubAgent {
    /// The plain form, Python's `to_dict`: only the fields that are set.
    pub fn to_value(&self) -> Value {
        let mut out = Map::new();
        if let Some(enabled) = self.enabled {
            out.insert("enabled".into(), Value::Bool(enabled));
        }
        if let Some(description) = &self.description {
            out.insert("description".into(), Value::String(description.clone()));
        }
        if let Some(system_prompt) = &self.system_prompt {
            out.insert("system_prompt".into(), Value::String(system_prompt.clone()));
        }
        Value::Object(out)
    }

    /// Reads the plain form, Python's `from_dict`. Fails with
    /// [`Error::InvalidInput`] (Python's `TypeError`) for unknown keys and
    /// values of the wrong type.
    pub fn from_value(data: &Value) -> Result<Self> {
        let Value::Object(data) = data else {
            return Err(type_error(format!(
                "`general_purpose_subagent` must be a mapping, got {}",
                py_type(data)
            )));
        };
        unknown_keys(data, &GENERAL_PURPOSE_KEYS, "GeneralPurposeSubagentProfile")?;
        let enabled = match data.get("enabled") {
            None | Some(Value::Null) => None,
            Some(Value::Bool(enabled)) => Some(*enabled),
            Some(other) => {
                return Err(type_error(format!(
                    "`enabled` must be bool or None, got {}",
                    py_type(other)
                )));
            }
        };
        Ok(Self {
            enabled,
            description: str_or_none(data.get("description"), "description")?,
            system_prompt: str_or_none(data.get("system_prompt"), "system_prompt")?,
        })
    }

    /// Python's `_merge_general_purpose_subagent_profiles` for set fields:
    /// whichever side sets a field wins, `other` first.
    fn merged(&self, other: &Self) -> Self {
        Self {
            enabled: other.enabled.or(self.enabled),
            description: other.description.clone().or_else(|| self.description.clone()),
            system_prompt: other.system_prompt.clone().or_else(|| self.system_prompt.clone()),
        }
    }
}

/// Makes a fresh set of middleware for every stack, Python's zero-argument
/// `extra_middleware` factory.
pub type ExtraMiddlewareFactory = Arc<dyn Fn() -> Vec<Arc<dyn Middleware>> + Send + Sync>;

/// Changes to the harness for a model or a provider, Python's
/// `HarnessProfile`, applied by [`create_deep_agent`](crate::create_deep_agent)
/// once the chat model exists: prompt assembly, tool visibility, middleware,
/// and the default subagent. Register one with
/// [`register_harness_profile`](super::register_harness_profile) under a
/// provider (`"openai"`) or a `provider:model` key (`"openai:gpt-5.4"`).
///
/// Python checks the fields when a profile is made; here
/// [`validate`](Self::validate) does, which registration and
/// `create_deep_agent` call.
#[derive(Clone, Default)]
pub struct HarnessProfile {
    /// The `BASE` of prompt assembly: replaces the base prompt of every stack
    /// it applies to (there is none in the main agent, which puts your
    /// [`system`](crate::DeepAgentBuilder::system) prompt first).
    pub base_system_prompt: Option<String>,
    /// The `SUFFIX` of prompt assembly: comes last, after a blank line, in
    /// the main agent, declarative subagents with this profile's model, and
    /// the `general-purpose` subagent.
    pub system_prompt_suffix: Option<String>,
    /// Descriptions that replace those of tools with these names: the file
    /// tools, the `task` tool, and tools you give. A `"task"` description
    /// should contain `{available_agents}`, which is replaced with the list of
    /// subagents. Names of tools that do not exist are ignored.
    pub tool_description_overrides: BTreeMap<String, String>,
    /// Tools the model is not offered, whoever adds them; calls of them are
    /// refused. Merged profiles exclude the tools of both.
    pub excluded_tools: BTreeSet<String>,
    /// Middleware left out of every stack the profile applies to, by their
    /// exact [`Middleware::name`] (such as `"SummarizationMiddleware"`).
    /// Names may not be empty, contain `:`, or start with `_`, and
    /// `FilesystemMiddleware` and `SubAgentMiddleware` cannot be left out
    /// (exclude their tools instead). A name that matches nothing in any
    /// assembled stack is an error. Python also accepts middleware classes;
    /// a Rust middleware's identity is its name.
    pub excluded_middleware: BTreeSet<String>,
    /// Settings of the `general-purpose` subagent.
    pub general_purpose_subagent: GeneralPurposeSubAgent,
    /// Middleware added to every stack the harness assembles (the main agent,
    /// the `general-purpose` subagent, and declarative subagents), after the
    /// built-in and your own middleware and before prompt caching, memory,
    /// and approvals. The same instances are shared by all stacks; use
    /// [`extra_middleware_factory`](Self::extra_middleware_factory) for fresh
    /// ones.
    pub extra_middleware: Vec<Arc<dyn Middleware>>,
    /// Makes [`extra_middleware`](Self::extra_middleware) anew for every stack
    /// instead, Python's factory form. Set one of the two.
    pub extra_middleware_factory: Option<ExtraMiddlewareFactory>,
}

impl fmt::Debug for HarnessProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let extra: Vec<String> = self.extra_middleware.iter().map(|m| m.name()).collect();
        f.debug_struct("HarnessProfile")
            .field("base_system_prompt", &self.base_system_prompt)
            .field("system_prompt_suffix", &self.system_prompt_suffix)
            .field("tool_description_overrides", &self.tool_description_overrides)
            .field("excluded_tools", &self.excluded_tools)
            .field("excluded_middleware", &self.excluded_middleware)
            .field("general_purpose_subagent", &self.general_purpose_subagent)
            .field("extra_middleware", &extra)
            .field("extra_middleware_factory", &self.extra_middleware_factory.is_some())
            .finish()
    }
}

/// Equal settings, with the same middleware instances and factory.
impl PartialEq for HarnessProfile {
    fn eq(&self, other: &Self) -> bool {
        let same_extra = self.extra_middleware.len() == other.extra_middleware.len()
            && self
                .extra_middleware
                .iter()
                .zip(&other.extra_middleware)
                .all(|(a, b)| Arc::ptr_eq(a, b));
        let same_factory = match (&self.extra_middleware_factory, &other.extra_middleware_factory) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        self.base_system_prompt == other.base_system_prompt
            && self.system_prompt_suffix == other.system_prompt_suffix
            && self.tool_description_overrides == other.tool_description_overrides
            && self.excluded_tools == other.excluded_tools
            && self.excluded_middleware == other.excluded_middleware
            && self.general_purpose_subagent == other.general_purpose_subagent
            && same_extra
            && same_factory
    }
}

impl HarnessProfile {
    /// Python's checks when a profile is made: every `excluded_middleware`
    /// name is non-empty, has no `:` and no leading `_`, and is not required
    /// scaffolding. Also fails when both forms of extra middleware are set.
    pub fn validate(&self) -> Result<()> {
        validate_excluded_names(&self.excluded_middleware)?;
        if self.extra_middleware_factory.is_some() && !self.extra_middleware.is_empty() {
            return Err(Error::Config(
                "HarnessProfile sets both `extra_middleware` and `extra_middleware_factory`; \
                 set one of them."
                    .into(),
            ));
        }
        Ok(())
    }

    /// [`validate`](Self::validate), and, until the agent matches exclusions
    /// by name, that every excluded name is one [`excludes`](Self::excludes)
    /// knows.
    #[doc(hidden)]
    pub fn check(&self) -> Result<()> {
        self.validate()?;
        for name in &self.excluded_middleware {
            if !MIDDLEWARE_NAMES.contains(&normalize(name).as_str()) {
                return Err(Error::Config(format!(
                    "unknown middleware `{name}`; known: {}",
                    MIDDLEWARE_NAMES.join(", ")
                )));
            }
        }
        Ok(())
    }

    /// The extra middleware for one stack, Python's
    /// `materialize_extra_middleware`: a fresh list, from the factory if
    /// there is one.
    pub fn materialize_extra_middleware(&self) -> Vec<Arc<dyn Middleware>> {
        match &self.extra_middleware_factory {
            Some(factory) => factory(),
            None => self.extra_middleware.clone(),
        }
    }

    /// Puts `other` over this one, Python's `_merge_profiles(self, other)`;
    /// see [`merge_profiles`].
    pub fn merge(&mut self, other: HarnessProfile) {
        *self = merge_profiles(self, &other);
    }

    /// Python's `_apply_profile_prompt`; see [`apply_profile_prompt`].
    pub(crate) fn apply_prompt(&self, base: &str) -> String {
        apply_profile_prompt(self, base)
    }

    /// Whether a built-in middleware is left out, by a short name of
    /// [`MIDDLEWARE_NAMES`] or the middleware's name.
    #[doc(hidden)]
    pub fn excludes(&self, name: &str) -> bool {
        self.excluded_middleware.iter().any(|excluded| normalize(excluded) == name)
    }
}

/// `SubAgentMiddleware`, `sub_agents`, and `subagents` name the same thing.
fn normalize(name: &str) -> String {
    let lower = name.to_ascii_lowercase().replace(['_', '-'], "");
    let lower = lower.strip_suffix("middleware").unwrap_or(&lower);
    let found = MIDDLEWARE_NAMES.iter().find(|known| known.replace('_', "") == lower);
    match (found, lower) {
        (Some(known), _) => (*known).to_owned(),
        (None, "subagent") => "subagents".to_owned(),
        (None, "todo" | "todos") => "todo_list".to_owned(),
        (None, other) => other.to_owned(),
    }
}

/// Python's `_apply_profile_prompt`: `base_system_prompt`, when set,
/// replaces `base`; `system_prompt_suffix`, when set, follows after a blank
/// line, or alone when the prompt is empty. An empty string is set, unlike
/// `None`.
pub fn apply_profile_prompt(profile: &HarnessProfile, base: &str) -> String {
    let prompt = profile.base_system_prompt.as_deref().unwrap_or(base);
    match &profile.system_prompt_suffix {
        Some(suffix) if prompt.is_empty() => suffix.clone(),
        Some(suffix) => format!("{prompt}\n\n{suffix}"),
        None => prompt.to_owned(),
    }
}

/// Layers `over` on `base`, Python's `_merge_profiles`: prompts of `over` win
/// where set; description overrides merge with `over` winning per tool;
/// excluded tools and middleware are joined; extra middleware merges by name
/// (an instance of `over` replaces one of `base` with its name in place, the
/// others of `over` come after); the `general-purpose` settings merge field
/// by field.
pub fn merge_profiles(base: &HarnessProfile, over: &HarnessProfile) -> HarnessProfile {
    let mut tool_description_overrides = base.tool_description_overrides.clone();
    tool_description_overrides.extend(over.tool_description_overrides.clone());
    let (extra_middleware, extra_middleware_factory) = merge_middleware(base, over);
    HarnessProfile {
        base_system_prompt: over
            .base_system_prompt
            .clone()
            .or_else(|| base.base_system_prompt.clone()),
        system_prompt_suffix: over
            .system_prompt_suffix
            .clone()
            .or_else(|| base.system_prompt_suffix.clone()),
        tool_description_overrides,
        excluded_tools: base.excluded_tools.union(&over.excluded_tools).cloned().collect(),
        excluded_middleware: base
            .excluded_middleware
            .union(&over.excluded_middleware)
            .cloned()
            .collect(),
        general_purpose_subagent: base
            .general_purpose_subagent
            .merged(&over.general_purpose_subagent),
        extra_middleware,
        extra_middleware_factory,
    }
}

/// Whether a profile has extra middleware, Python's truthiness of the field.
fn has_extra(profile: &HarnessProfile) -> bool {
    profile.extra_middleware_factory.is_some() || !profile.extra_middleware.is_empty()
}

/// Python's `_merge_middleware`: when one side has none, the other as it is;
/// otherwise a factory that merges what both make, by name.
fn merge_middleware(
    base: &HarnessProfile,
    over: &HarnessProfile,
) -> (Vec<Arc<dyn Middleware>>, Option<ExtraMiddlewareFactory>) {
    let pick = |profile: &HarnessProfile| {
        (profile.extra_middleware.clone(), profile.extra_middleware_factory.clone())
    };
    if !has_extra(base) || !has_extra(over) {
        return if has_extra(over) { pick(over) } else { pick(base) };
    }
    let (base, over) = (base.clone(), over.clone());
    let factory: ExtraMiddlewareFactory = Arc::new(move || {
        merge_by_name(base.materialize_extra_middleware(), over.materialize_extra_middleware())
    });
    (Vec::new(), Some(factory))
}

/// One merge of `_merge_middleware`'s factory: an entry of `over` replaces
/// the first of `base` with its name, later ones of that name are dropped,
/// and the entries of `over` with new names come after, in order.
fn merge_by_name(
    base: Vec<Arc<dyn Middleware>>,
    over: Vec<Arc<dyn Middleware>>,
) -> Vec<Arc<dyn Middleware>> {
    let mut by_name: BTreeMap<String, Arc<dyn Middleware>> = BTreeMap::new();
    for middleware in &over {
        by_name.insert(middleware.name(), Arc::clone(middleware));
    }
    let mut replaced = BTreeSet::new();
    let mut merged = Vec::new();
    for middleware in base {
        let name = middleware.name();
        match by_name.get(&name) {
            Some(replacement) => {
                if replaced.insert(name) {
                    merged.push(Arc::clone(replacement));
                }
            }
            None => merged.push(middleware),
        }
    }
    merged.extend(over.into_iter().filter(|m| !replaced.contains(&m.name())));
    merged
}

/// The file-friendly part of a [`HarnessProfile`], Python's
/// `HarnessProfileConfig`: what YAML or JSON can hold. Runtime-only settings
/// such as extra middleware need a [`HarnessProfile`]. Register one with
/// [`register_harness_profile_config`](super::register_harness_profile_config),
/// which turns it into a profile.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HarnessProfileConfig {
    /// See [`HarnessProfile::base_system_prompt`].
    pub base_system_prompt: Option<String>,
    /// See [`HarnessProfile::system_prompt_suffix`].
    pub system_prompt_suffix: Option<String>,
    /// See [`HarnessProfile::tool_description_overrides`].
    pub tool_description_overrides: BTreeMap<String, String>,
    /// See [`HarnessProfile::excluded_tools`].
    pub excluded_tools: BTreeSet<String>,
    /// See [`HarnessProfile::excluded_middleware`]; checked by
    /// [`validate`](Self::validate).
    pub excluded_middleware: BTreeSet<String>,
    /// See [`HarnessProfile::general_purpose_subagent`]. `Some` of an empty
    /// one stays distinct from `None` in [`to_value`](Self::to_value).
    pub general_purpose_subagent: Option<GeneralPurposeSubAgent>,
}

const CONFIG_KEYS: [&str; 6] = [
    "base_system_prompt",
    "system_prompt_suffix",
    "tool_description_overrides",
    "excluded_tools",
    "excluded_middleware",
    "general_purpose_subagent",
];

impl HarnessProfileConfig {
    /// Python's checks when a config is made: see
    /// [`HarnessProfile::validate`].
    pub fn validate(&self) -> Result<()> {
        validate_excluded_names(&self.excluded_middleware)
    }

    /// The plain form, Python's `to_dict`: only the fields that are set, with
    /// sets as sorted lists, ready for JSON or YAML.
    pub fn to_value(&self) -> Value {
        let mut out = Map::new();
        if let Some(base) = &self.base_system_prompt {
            out.insert("base_system_prompt".into(), Value::String(base.clone()));
        }
        if let Some(suffix) = &self.system_prompt_suffix {
            out.insert("system_prompt_suffix".into(), Value::String(suffix.clone()));
        }
        if !self.tool_description_overrides.is_empty() {
            let overrides = self
                .tool_description_overrides
                .iter()
                .map(|(name, text)| (name.clone(), Value::String(text.clone())))
                .collect();
            out.insert("tool_description_overrides".into(), Value::Object(overrides));
        }
        let list = |set: &BTreeSet<String>| set.iter().cloned().map(Value::String).collect();
        if !self.excluded_tools.is_empty() {
            out.insert("excluded_tools".into(), Value::Array(list(&self.excluded_tools)));
        }
        if !self.excluded_middleware.is_empty() {
            out.insert("excluded_middleware".into(), Value::Array(list(&self.excluded_middleware)));
        }
        if let Some(general) = &self.general_purpose_subagent {
            out.insert("general_purpose_subagent".into(), general.to_value());
        }
        Value::Object(out)
    }

    /// Reads the plain form, Python's `from_dict`. Fails with
    /// [`Error::InvalidInput`] (Python's `TypeError`) for unknown keys
    /// (`extra_middleware` included) and values of the wrong shape, and with
    /// [`Error::Config`] when [`validate`](Self::validate) does.
    pub fn from_value(data: &Value) -> Result<Self> {
        let Value::Object(data) = data else {
            return Err(type_error(format!(
                "HarnessProfileConfig data must be a mapping, got {}",
                py_type(data)
            )));
        };
        unknown_keys(data, &CONFIG_KEYS, "HarnessProfileConfig")?;
        let general_purpose_subagent = match data.get("general_purpose_subagent") {
            None | Some(Value::Null) => None,
            Some(value) => Some(GeneralPurposeSubAgent::from_value(value)?),
        };
        let config = Self {
            base_system_prompt: str_or_none(data.get("base_system_prompt"), "base_system_prompt")?,
            system_prompt_suffix: str_or_none(
                data.get("system_prompt_suffix"),
                "system_prompt_suffix",
            )?,
            tool_description_overrides: str_mapping(
                data.get("tool_description_overrides"),
                "tool_description_overrides",
            )?,
            excluded_tools: str_set(data.get("excluded_tools"), "excluded_tools")?,
            excluded_middleware: str_set(data.get("excluded_middleware"), "excluded_middleware")?,
            general_purpose_subagent,
        };
        config.validate()?;
        Ok(config)
    }

    /// The runtime profile with these settings, Python's
    /// `to_harness_profile`.
    pub fn to_harness_profile(&self) -> HarnessProfile {
        HarnessProfile {
            base_system_prompt: self.base_system_prompt.clone(),
            system_prompt_suffix: self.system_prompt_suffix.clone(),
            tool_description_overrides: self.tool_description_overrides.clone(),
            excluded_tools: self.excluded_tools.clone(),
            excluded_middleware: self.excluded_middleware.clone(),
            general_purpose_subagent: self.general_purpose_subagent.clone().unwrap_or_default(),
            extra_middleware: Vec::new(),
            extra_middleware_factory: None,
        }
    }

    /// The file-friendly part of a runtime profile, Python's
    /// `from_harness_profile`. Fails when the profile has extra middleware,
    /// which only exists at runtime. Default `general-purpose` settings
    /// become `None`, as they mean the same.
    pub fn from_harness_profile(profile: &HarnessProfile) -> Result<Self> {
        if has_extra(profile) {
            return Err(Error::Config(
                "HarnessProfileConfig.from_harness_profile() cannot export `extra_middleware`. \
                 Middleware instances and factories are runtime-only; keep them in \
                 `HarnessProfile`."
                    .into(),
            ));
        }
        let general = &profile.general_purpose_subagent;
        Ok(Self {
            base_system_prompt: profile.base_system_prompt.clone(),
            system_prompt_suffix: profile.system_prompt_suffix.clone(),
            tool_description_overrides: profile.tool_description_overrides.clone(),
            excluded_tools: profile.excluded_tools.clone(),
            excluded_middleware: profile.excluded_middleware.clone(),
            general_purpose_subagent: (*general != GeneralPurposeSubAgent::default())
                .then(|| general.clone()),
        })
    }
}

impl From<HarnessProfileConfig> for HarnessProfile {
    fn from(config: HarnessProfileConfig) -> Self {
        config.to_harness_profile()
    }
}

/// Python's `__post_init__` checks of `excluded_middleware`: the grammar of
/// each name, then required scaffolding, all reported at once.
fn validate_excluded_names(names: &BTreeSet<String>) -> Result<()> {
    let mut violations = Vec::new();
    for name in names {
        validate_middleware_name(name, "excluded_middleware")?;
        if REQUIRED_MIDDLEWARE_NAMES.contains(&name.as_str()) {
            violations.push(format!("{} (string)", repr_str(name)));
        }
    }
    if violations.is_empty() { Ok(()) } else { Err(scaffolding_rejection(violations)) }
}

/// Python's `_validate_config_middleware_string`.
fn validate_middleware_name(entry: &str, field: &str) -> Result<()> {
    if entry.chars().all(char::is_whitespace) {
        return Err(Error::Config(format!(
            "`{field}` entries must be non-empty, non-whitespace strings"
        )));
    }
    if entry.contains(':') {
        return Err(Error::Config(format!(
            "`{field}` entries must be plain middleware names; class-path (`module:Class`) \
             entries are not currently supported, got {}.",
            repr_str(entry)
        )));
    }
    if entry.starts_with('_') {
        return Err(Error::Config(format!(
            "`{field}` entry {} cannot start with '_' (underscore-prefixed names refer to \
             private middleware classes not part of the public exclusion surface).",
            repr_str(entry)
        )));
    }
    Ok(())
}

/// Python's `_format_scaffolding_rejection`.
pub(crate) fn scaffolding_rejection(violations: Vec<String>) -> Error {
    let labels: BTreeSet<String> = violations.into_iter().collect();
    let labels: Vec<String> = labels.into_iter().collect();
    Error::Config(format!(
        "HarnessProfile.excluded_middleware is invalid:\n  - required scaffolding cannot be \
         excluded: {} (back filesystem tools, subagent dispatch, and permission enforcement — \
         use excluded_tools for per-tool visibility or adjust profile settings instead of \
         stripping scaffolding)",
        labels.join(", ")
    ))
}

fn type_error(message: String) -> Error {
    Error::InvalidInput(message)
}

/// Python's `type(value).__name__` of a JSON value.
fn py_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

fn unknown_keys(data: &Map<String, Value>, known: &[&str], what: &str) -> Result<()> {
    let unknown: Vec<&str> =
        data.keys().map(String::as_str).filter(|key| !known.contains(key)).collect();
    if unknown.is_empty() {
        return Ok(());
    }
    let mut sorted = unknown;
    sorted.sort_unstable();
    Err(type_error(format!(
        "Unknown keys in {what} dict: {}",
        langchain::utils::python::repr_str_list(&sorted)
    )))
}

/// Python's `_coerce_str_or_none`.
fn str_or_none(value: Option<&Value>, field: &str) -> Result<Option<String>> {
    match value {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(other) => {
            Err(type_error(format!("`{field}` must be str or None, got {}", py_type(other))))
        }
    }
}

/// Python's `_coerce_str_mapping`.
fn str_mapping(value: Option<&Value>, field: &str) -> Result<BTreeMap<String, String>> {
    match value {
        None | Some(Value::Null) => Ok(BTreeMap::new()),
        Some(Value::Object(map)) => map
            .iter()
            .map(|(key, value)| match value {
                Value::String(text) => Ok((key.clone(), text.clone())),
                _ => Err(type_error(format!("`{field}` keys and values must be strings"))),
            })
            .collect(),
        Some(other) => {
            Err(type_error(format!("`{field}` must be a mapping, got {}", py_type(other))))
        }
    }
}

/// Python's `_coerce_frozen_strset`.
fn str_set(value: Option<&Value>, field: &str) -> Result<BTreeSet<String>> {
    match value {
        None | Some(Value::Null) => Ok(BTreeSet::new()),
        Some(Value::Array(items)) => items
            .iter()
            .map(|item| match item {
                Value::String(text) => Ok(text.clone()),
                other => Err(type_error(format!(
                    "`{field}` entries must be strings, got {} ({})",
                    py_type(other),
                    langchain::utils::python::repr_value(other)
                ))),
            })
            .collect(),
        Some(other) => Err(type_error(format!(
            "`{field}` must be a list/set of strings, got {}",
            py_type(other)
        ))),
    }
}

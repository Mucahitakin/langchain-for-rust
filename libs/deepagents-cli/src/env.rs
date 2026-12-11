//! The environment the command line reads, as a snapshot.
//!
//! Python reads and changes `os.environ`; in Rust 2024 changing the process
//! environment is `unsafe`, so the command line takes a copy at start and
//! hands values to what it builds instead (for example an API key to the
//! model). Tests give their own.

use std::collections::BTreeMap;
use std::path::PathBuf;

/// Prefix of the command line's own overrides, Python's `_ENV_PREFIX`.
pub const ENV_PREFIX: &str = "DEEPAGENTS_CODE_";

/// A variable name as the host spells it, Python's `_environment_key`:
/// uppercase on Windows, where names ignore case.
pub fn environment_key(name: &str) -> String {
    if cfg!(windows) { name.to_uppercase() } else { name.to_owned() }
}

/// Environment variables by name.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Env {
    vars: BTreeMap<String, String>,
    /// Values the `.env` loader added, with their file, Python's
    /// `_dotenv_loaded_values` and `_dotenv_provenance`.
    dotenv: BTreeMap<String, (String, PathBuf)>,
}

impl Env {
    /// The environment of this process. Variables that are not Unicode are
    /// left out.
    pub fn from_process() -> Self {
        Self {
            vars: std::env::vars_os()
                .filter_map(|(k, v)| {
                    Some((environment_key(&k.into_string().ok()?), v.into_string().ok()?))
                })
                .collect(),
            dotenv: BTreeMap::new(),
        }
    }

    /// An environment of these variables.
    pub fn from_pairs<K: Into<String>, V: Into<String>>(
        pairs: impl IntoIterator<Item = (K, V)>,
    ) -> Self {
        Self {
            vars: pairs.into_iter().map(|(k, v)| (environment_key(&k.into()), v.into())).collect(),
            dotenv: BTreeMap::new(),
        }
    }

    /// Records that the `.env` loader added `name` from `file`, with the
    /// value it now has.
    pub fn record_dotenv(&mut self, name: &str, file: PathBuf) {
        let key = environment_key(name);
        if let Some(value) = self.vars.get(&key).cloned() {
            self.dotenv.insert(key, (value, file));
        }
    }

    /// The `.env` file `name` came from, when it still holds the value the
    /// loader gave it, Python's `_dotenv_provenance` check of
    /// `_attribute_env_source`.
    pub fn dotenv_source(&self, name: &str) -> Option<&std::path::Path> {
        let key = environment_key(name);
        let (value, file) = self.dotenv.get(&key)?;
        (self.vars.get(&key) == Some(value)).then_some(file.as_path())
    }

    /// This environment without the values the `.env` loader added (and
    /// that still hold them), Python's `_dotenv_loaded_values` rollback
    /// before `/reload` re-reads the files.
    pub fn without_dotenv(&self) -> Self {
        let mut vars = self.vars.clone();
        for (key, (value, _)) in &self.dotenv {
            if vars.get(key) == Some(value) {
                vars.remove(key);
            }
        }
        Self { vars, dotenv: BTreeMap::new() }
    }

    /// Sets a variable in the snapshot.
    pub fn set(&mut self, name: impl Into<String>, value: impl Into<String>) {
        self.vars.insert(environment_key(&name.into()), value.into());
    }

    /// Removes a variable.
    pub fn remove(&mut self, name: &str) {
        self.vars.remove(&environment_key(name));
    }

    /// A variable, present even if empty.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.vars.get(&environment_key(name)).map(String::as_str)
    }

    /// Whether a variable is present.
    pub fn contains(&self, name: &str) -> bool {
        self.vars.contains_key(&environment_key(name))
    }

    /// All variables.
    pub fn vars(&self) -> &BTreeMap<String, String> {
        &self.vars
    }

    /// A variable with the `DEEPAGENTS_CODE_` override, Python's
    /// `resolve_env_var`: when `DEEPAGENTS_CODE_{name}` is present (even
    /// empty) it decides; empty values are `None`.
    pub fn resolve(&self, name: &str) -> Option<&str> {
        if !name.starts_with(ENV_PREFIX)
            && let Some(value) = self.get(&format!("{ENV_PREFIX}{name}"))
        {
            return Some(value).filter(|v| !v.is_empty());
        }
        self.get(name).filter(|v| !v.is_empty())
    }

    /// The user's home directory, Python's `Path.home()`: `HOME`, then
    /// `USERPROFILE` (and `HOMEDRIVE` + `HOMEPATH`) on Windows.
    pub fn home(&self) -> Option<PathBuf> {
        let nonempty = |name: &str| self.get(name).filter(|v| !v.is_empty()).map(PathBuf::from);
        if cfg!(windows) {
            nonempty("USERPROFILE").or_else(|| {
                let drive = self.get("HOMEDRIVE").unwrap_or_default();
                let path = self.get("HOMEPATH")?;
                Some(PathBuf::from(format!("{drive}{path}")))
            })
        } else {
            nonempty("HOME")
        }
    }
}

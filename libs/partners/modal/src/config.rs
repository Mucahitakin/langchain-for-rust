//! Settings of the Python client (`modal.config`): `MODAL_*` variables first,
//! then the active profile of `~/.modal.toml`, then the defaults.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use crate::error::{ModalError, ModalResult};

/// Reads one environment variable by its exact name.
pub type EnvLookup = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// `DEFAULT_SERVER_URL`: the API and its fallback, raced on connect.
pub const DEFAULT_SERVER_URL: &str = "https://api.modal.com,https://api.modal2.com";

/// The resolved configuration.
#[derive(Clone)]
pub struct ModalConfig {
    env: EnvLookup,
    path: PathBuf,
    profiles: toml::Table,
    profile: String,
}

impl fmt::Debug for ModalConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModalConfig")
            .field("path", &self.path)
            .field("profile", &self.profile)
            .finish_non_exhaustive()
    }
}

/// `repr()` of a Python string, for error messages.
pub(crate) fn py_repr(value: &str) -> String {
    if value.contains('\'') && !value.contains('"') {
        format!("\"{value}\"")
    } else {
        format!("'{}'", value.replace('\\', "\\\\").replace('\'', "\\'"))
    }
}

/// `_to_boolean`: anything but `""`, `"0"` and `"false"` is true.
fn to_boolean(value: &str) -> bool {
    !matches!(value.to_lowercase().as_str(), "" | "0" | "false")
}

impl ModalConfig {
    /// Reads the configuration as the Python client does at import time,
    /// with `env` for the environment variables.
    pub fn from_env(env: EnvLookup) -> ModalResult<Self> {
        let path = match env("MODAL_CONFIG_PATH").filter(|p| !p.is_empty()) {
            Some(path) => PathBuf::from(path),
            None => home_dir(&*env).join(".modal.toml"),
        };
        let remote = env("MODAL_IS_REMOTE").as_deref() == Some("1");
        let mut profiles = toml::Table::new();
        if !remote && path.exists() {
            let problem = match std::fs::read_to_string(&path) {
                Err(error) => error.to_string(),
                Ok(text) => match text.parse::<toml::Table>() {
                    Err(error) => error.to_string(),
                    Ok(table) => {
                        if table.values().all(toml::Value::is_table) {
                            profiles = table;
                            String::new()
                        } else {
                            "TOML file must contain table sections for each profile.".to_owned()
                        }
                    }
                },
            };
            if !problem.is_empty() {
                return Err(ModalError::new(
                    "InvalidError",
                    format!(
                        "\nError when reading the modal configuration from `{}`.\n\n{problem}",
                        path.display()
                    ),
                ));
            }
        }
        let active = profiles
            .iter()
            .find(|(_, values)| {
                values.get("active").and_then(toml::Value::as_bool).unwrap_or(false)
            })
            .map(|(name, _)| name.clone());
        let profile = env("MODAL_PROFILE")
            .filter(|p| !p.is_empty())
            .or(active)
            .unwrap_or_else(|| "default".to_owned());
        Ok(Self { env, path, profiles, profile })
    }

    /// The process environment.
    pub fn from_process_env() -> ModalResult<Self> {
        Self::from_env(Arc::new(|name: &str| std::env::var(name).ok()))
    }

    /// Path of the user configuration file.
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    /// The active profile.
    pub fn profile(&self) -> &str {
        &self.profile
    }

    /// One environment variable.
    pub(crate) fn env(&self, name: &str) -> Option<String> {
        (self.env)(name)
    }

    /// `config.get(key)` before its transform: `MODAL_<KEY>` when set (even
    /// empty), else the profile's value.
    pub fn get(&self, key: &str) -> Option<String> {
        if let Some(value) = self.env(&format!("MODAL_{}", key.to_uppercase())) {
            return Some(value);
        }
        let value = self.profiles.get(&self.profile)?.get(key)?;
        Some(match value {
            toml::Value::String(text) => text.clone(),
            // `str()` of Python values.
            toml::Value::Boolean(true) => "True".to_owned(),
            toml::Value::Boolean(false) => "False".to_owned(),
            toml::Value::Integer(number) => number.to_string(),
            toml::Value::Float(number) => number.to_string(),
            other => format!("{other:?}"),
        })
    }

    /// A boolean setting whose default is false.
    pub(crate) fn flag(&self, key: &str) -> bool {
        self.get(key).is_some_and(|value| to_boolean(&value))
    }

    /// `sandbox_v2`, `None` when unset.
    pub(crate) fn optional_flag(&self, key: &str) -> Option<bool> {
        self.get(key).map(|value| to_boolean(&value))
    }

    /// `config["server_url"]`.
    pub fn server_url(&self) -> String {
        self.get("server_url").unwrap_or_else(|| DEFAULT_SERVER_URL.to_owned())
    }

    /// `config.get("environment") or ""`.
    pub fn environment(&self) -> String {
        self.get("environment").unwrap_or_default()
    }

    /// `_check_config`: at most one profile is active, and one is chosen
    /// when there are several.
    pub fn check(&self) -> ModalResult<()> {
        let active = self
            .profiles
            .values()
            .filter(|v| v.get("active").and_then(toml::Value::as_bool).unwrap_or(false))
            .count();
        if active > 1 {
            return Err(ModalError::new(
                "InvalidError",
                format!(
                    "More than one Modal profile is active. Please fix with `modal profile \
                     activate` or by editing your Modal config file ({}).",
                    self.path.display()
                ),
            ));
        }
        if self.profiles.len() > 1 && active == 0 && self.profile == "default" {
            return Err(ModalError::new(
                "InvalidError",
                format!(
                    "No Modal profile is active.\n\nPlease fix by running `modal profile \
                     activate` or by editing your Modal config file ({}).",
                    self.path.display()
                ),
            ));
        }
        Ok(())
    }

    /// Whether the active profile is in the file.
    pub(crate) fn has_profile(&self) -> bool {
        self.profiles.contains_key(&self.profile)
    }

    /// `override_headers`: `<header>:<value>` pairs separated by commas.
    pub(crate) fn override_headers(&self) -> ModalResult<Vec<(String, String)>> {
        let Some(text) = self.get("override_headers") else {
            return Ok(Vec::new());
        };
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let invalid = || {
            ModalError::new(
                "InvalidError",
                format!(
                    "Invalid value for override_headers config ({}): Must be a comma-separated \
                     list of `<header>:<value>` pairs (whitespace is ignored). <header> and \
                     <value> must contain at least one non-whitespace character, and may not \
                     contain commas.",
                    py_repr(&text)
                ),
            )
        };
        let mut headers: Vec<(String, String)> = Vec::new();
        for pair in text.split(',') {
            let (header, value) = pair.split_once(':').ok_or_else(invalid)?;
            let (header, value) = (header.trim(), value.trim());
            if header.is_empty() || value.is_empty() {
                return Err(invalid());
            }
            headers.retain(|(h, _)| h != header);
            headers.push((header.to_owned(), value.to_owned()));
        }
        Ok(headers)
    }

    /// `_agent_environment`: the agent harness the client runs in.
    pub(crate) fn agent_environment(&self) -> Option<String> {
        if let Some(agent) = self.env("AGENT").filter(|v| !v.is_empty()) {
            return Some(agent);
        }
        [
            ("CLAUDECODE", "claude-code"),
            ("CODEX_THREAD_ID", "codex"),
            ("GEMINI_CLI", "gemini-cli"),
            ("CURSOR_AGENT", "cursor"),
            ("CLINE_ACTIVE", "cline"),
            ("AUGMENT_AGENT", "augment"),
            ("OPENCODE_CLIENT", "opencode"),
            ("GOOSE_TERMINAL", "goose"),
            ("TRAE_AI_SHELL_ID", "trae"),
        ]
        .iter()
        .find(|(name, _)| self.env(name).is_some_and(|v| !v.is_empty()))
        .map(|(_, agent)| (*agent).to_owned())
    }
}

/// `os.path.expanduser("~")`.
fn home_dir(env: &(dyn Fn(&str) -> Option<String> + Send + Sync)) -> PathBuf {
    let home = if cfg!(windows) {
        env("USERPROFILE").or_else(|| {
            let drive = env("HOMEDRIVE")?;
            Some(format!("{drive}{}", env("HOMEPATH")?))
        })
    } else {
        env("HOME")
    };
    PathBuf::from(home.unwrap_or_else(|| "~".to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(vars: &[(&str, &str)], file: Option<&str>) -> ModalResult<ModalConfig> {
        let dir = std::env::temp_dir().join(format!("modal-config-{}", fastrand::u64(..)));
        std::fs::create_dir_all(&dir).map_err(|e| ModalError::new("OSError", e.to_string()))?;
        let path = dir.join("modal.toml");
        if let Some(text) = file {
            std::fs::write(&path, text).map_err(|e| ModalError::new("OSError", e.to_string()))?;
        }
        let mut vars: Vec<(String, String)> =
            vars.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect();
        vars.push(("MODAL_CONFIG_PATH".into(), path.display().to_string()));
        ModalConfig::from_env(Arc::new(move |name: &str| {
            vars.iter().find(|(k, _)| k == name).map(|(_, v)| v.clone())
        }))
    }

    #[test]
    fn reads_the_active_profile_and_lets_variables_win() -> ModalResult<()> {
        let file = "[a]\ntoken_id = \"ak\"\n[b]\nactive = true\ntoken_id = \"bk\"\n\
                    environment = \"dev\"\n";
        let cfg = config(&[], Some(file))?;
        assert_eq!(cfg.profile(), "b");
        assert_eq!(cfg.get("token_id").as_deref(), Some("bk"));
        assert_eq!(cfg.environment(), "dev");
        assert_eq!(cfg.server_url(), DEFAULT_SERVER_URL);
        cfg.check()?;
        let cfg = config(&[("MODAL_PROFILE", "a"), ("MODAL_TOKEN_ID", "")], Some(file))?;
        assert_eq!(cfg.get("token_id").as_deref(), Some(""));
        assert_eq!(cfg.get("environment"), None);
        Ok(())
    }

    #[test]
    fn rejects_bad_files_and_profiles() -> ModalResult<()> {
        let error = config(&[], Some("x = 1\n")).err();
        assert!(error.is_some_and(|e| e.message.contains("TOML file must contain table sections")));
        let cfg = config(&[], Some("[a]\n[b]\n"))?;
        assert!(cfg.check().is_err_and(|e| e.message.starts_with("No Modal profile is active.")));
        let cfg = config(&[], Some("[a]\nactive = true\n[b]\nactive = true\n"))?;
        assert!(cfg.check().is_err_and(|e| e.message.starts_with("More than one Modal profile")));
        Ok(())
    }

    #[test]
    fn parses_override_headers() -> ModalResult<()> {
        let cfg = config(&[("MODAL_OVERRIDE_HEADERS", " a : 1 ,b:2")], None)?;
        assert_eq!(
            cfg.override_headers()?,
            vec![("a".to_owned(), "1".to_owned()), ("b".to_owned(), "2".to_owned())]
        );
        let cfg = config(&[("MODAL_OVERRIDE_HEADERS", "a")], None)?;
        assert!(cfg.override_headers().is_err());
        assert!(to_boolean("True") && !to_boolean("0") && !to_boolean("FALSE"));
        Ok(())
    }
}

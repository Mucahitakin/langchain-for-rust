//! Skill directories trusted outside the standard roots, Python's
//! `skills/trust.py`: `<profile>/.state/skill_trust.json`.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use super::pyjson;
use super::util::{expanduser_str, path_str, resolve, utc_now_iso};
use crate::env::Env;
use crate::paths::Paths;

const STORAGE_VERSION: i64 = 1;

/// `type` of the interrupt that asks to trust a skill's directory.
pub const SKILL_TRUST_INTERRUPT_TYPE: &str = "skill_trust";

/// A request to trust a skill's directory, Python's `SkillTrustRequest`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillTrustRequest {
    /// The skill the user invoked.
    pub skill: String,
    /// The resolved directory to trust.
    pub directory: String,
}

impl SkillTrustRequest {
    /// The interrupt payload.
    pub fn to_json(&self) -> Value {
        json!({"type": SKILL_TRUST_INTERRUPT_TYPE, "skill": self.skill, "directory": self.directory})
    }
}

/// Python's `parse_skill_trust_request`.
pub fn parse_skill_trust_request(value: &Value) -> Option<SkillTrustRequest> {
    if value.get("type").and_then(Value::as_str) != Some(SKILL_TRUST_INTERRUPT_TYPE) {
        return None;
    }
    Some(SkillTrustRequest {
        skill: value.get("skill")?.as_str()?.to_owned(),
        directory: value.get("directory")?.as_str()?.to_owned(),
    })
}

/// Outcome of [`TrustStore::revoke`], Python's `RevokeResult`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RevokeResult {
    /// An entry was removed.
    Removed,
    /// No entry matched.
    NotFound,
    /// The store could not be read or written.
    Error,
}

impl RevokeResult {
    /// The enum value.
    pub fn value(self) -> &'static str {
        match self {
            Self::Removed => "removed",
            Self::NotFound => "not_found",
            Self::Error => "error",
        }
    }
}

/// The trust store of a profile.
#[derive(Debug, Clone)]
pub struct TrustStore<'a> {
    /// The file.
    pub path: PathBuf,
    /// For `~` and relative paths.
    pub env: &'a Env,
    /// Relative paths resolve against it.
    pub cwd: &'a Path,
}

impl<'a> TrustStore<'a> {
    /// The profile's store.
    pub fn new(paths: &Paths, env: &'a Env, cwd: &'a Path) -> Self {
        Self { path: paths.state_dir().join("skill_trust.json"), env, cwd }
    }

    fn normalize(&self, target: &str) -> String {
        path_str(&resolve(Path::new(&expanduser_str(target, self.env)), self.cwd))
    }

    fn approved_key(&self, target: &str) -> String {
        expanduser_str(target, self.env)
    }

    /// Python's `_load_store`; `Err` only when `strict`.
    fn load(&self, strict: bool) -> Result<Map<String, Value>, String> {
        if !self.path.exists() {
            return Ok(Map::new());
        }
        let shown = path_str(&self.path);
        let data = match std::fs::read(&self.path) {
            Ok(bytes) => match String::from_utf8(bytes) {
                Ok(text) => pyjson::loads(&text),
                Err(e) => Err(format!(
                    "'utf-8' codec can't decode byte 0x{:02x} in position {}: invalid start byte",
                    e.as_bytes().get(e.utf8_error().valid_up_to()).copied().unwrap_or(0),
                    e.utf8_error().valid_up_to()
                )),
            },
            Err(e) => {
                let message = super::util::py_os_error(&e, &self.path);
                if strict {
                    return Err(message);
                }
                tracing::warn!(
                    "Could not read skill trust store {shown}; treating as empty: {message}"
                );
                return Ok(Map::new());
            }
        };
        let data = match data {
            Ok(data) => data,
            Err(message) => {
                if strict {
                    return Err(message);
                }
                tracing::warn!(
                    "Skill trust store {shown} is corrupt; treating as empty: {message}"
                );
                return Ok(Map::new());
            }
        };
        let Value::Object(map) = data else {
            if strict {
                return Err(format!("Skill trust store {shown} is not a JSON object"));
            }
            tracing::warn!("Skill trust store {shown} is not a JSON object; ignoring");
            return Ok(Map::new());
        };
        if let Some(version) = map.get("version").filter(|v| !v.is_null()) {
            let ok = match version {
                Value::Bool(b) => i64::from(*b) <= STORAGE_VERSION,
                Value::Number(n) => n.as_i64().is_some_and(|n| n <= STORAGE_VERSION),
                _ => false,
            };
            if !ok {
                let repr = pyjson::py_repr(version);
                if strict {
                    return Err(format!(
                        "Skill trust store {shown} has an unrecognized schema version {repr} (this \
                         build understands <= {STORAGE_VERSION}); refusing to read it"
                    ));
                }
                tracing::warn!(
                    "Skill trust store {shown} has an unrecognized schema version {repr}; treating \
                     as empty"
                );
                return Ok(Map::new());
            }
        }
        Ok(map)
    }

    fn save(&self, data: &Map<String, Value>) -> bool {
        let text = pyjson::dumps(&Value::Object(data.clone()), 2, false);
        match super::util::atomic_write(&self.path, "tmp", &text) {
            Ok(()) => true,
            Err(error) => {
                tracing::error!(
                    "Failed to save skill trust store to {}: {error}",
                    self.path.display()
                );
                false
            }
        }
    }

    fn dirs(&self, strict: bool) -> Result<Map<String, Value>, String> {
        Ok(match self.load(strict)?.remove("dirs") {
            Some(Value::Object(dirs)) => dirs,
            _ => Map::new(),
        })
    }

    /// Python's `is_skill_dir_trusted`.
    pub fn is_trusted(&self, target: &str) -> bool {
        self.dirs(false).is_ok_and(|d| d.contains_key(&self.normalize(target)))
    }

    /// Python's `trust_skill_dir`: saves the directory as given.
    pub fn trust(&self, target: &str) -> bool {
        let Ok(mut data) = self.load(true) else {
            tracing::error!(
                "Refusing to persist skill trust: could not read existing store {}",
                self.path.display()
            );
            return false;
        };
        let key = self.approved_key(target);
        if key != self.normalize(target) {
            tracing::warn!(
                "trust_skill_dir called with a non-canonical path {}; the stored entry will be \
                 dropped at read time. Pass an already-resolved directory.",
                crate::paths::py_repr(target)
            );
        }
        let mut dirs = match data.remove("dirs") {
            Some(Value::Object(dirs)) => dirs,
            _ => Map::new(),
        };
        dirs.insert(key, json!({"trusted_at": utc_now_iso()}));
        let mut store = Map::new();
        store.insert("version".into(), Value::from(STORAGE_VERSION));
        store.insert("dirs".into(), Value::Object(dirs));
        self.save(&store)
    }

    /// Python's `revoke_skill_dir_trust`.
    pub fn revoke(&self, target: &str) -> RevokeResult {
        let Ok(mut data) = self.load(true) else {
            tracing::error!(
                "Refusing to revoke skill trust: could not read existing store {}",
                self.path.display()
            );
            return RevokeResult::Error;
        };
        let Some(Value::Object(dirs)) = data.get_mut("dirs") else {
            return RevokeResult::NotFound;
        };
        let mut removed = false;
        for key in [self.approved_key(target), self.normalize(target)] {
            if dirs.shift_remove(&key).is_some() {
                removed = true;
            }
        }
        if !removed {
            return RevokeResult::NotFound;
        }
        data.insert("version".into(), Value::from(STORAGE_VERSION));
        if self.save(&data) { RevokeResult::Removed } else { RevokeResult::Error }
    }

    /// Python's `clear_trusted_skill_dirs`.
    pub fn clear(&self) -> bool {
        if !self.path.exists() {
            return true;
        }
        let mut store = Map::new();
        store.insert("version".into(), Value::from(STORAGE_VERSION));
        store.insert("dirs".into(), Value::Object(Map::new()));
        self.save(&store)
    }

    /// Python's `list_trusted_skill_dirs`.
    ///
    /// # Errors
    ///
    /// With `strict`, why an existing store could not be read.
    pub fn list(&self, strict: bool) -> Result<Vec<String>, String> {
        let mut dirs: Vec<String> = self.dirs(strict)?.keys().cloned().collect();
        dirs.sort();
        Ok(dirs)
    }

    /// Python's `list_trusted_skill_dir_entries`: `(path, trusted_at)`.
    ///
    /// # Errors
    ///
    /// With `strict`, why an existing store could not be read.
    pub fn entries(&self, strict: bool) -> Result<Vec<(String, String)>, String> {
        let mut entries: Vec<(String, String)> = self
            .dirs(strict)?
            .into_iter()
            .map(|(path, entry)| {
                let at = entry.get("trusted_at").and_then(Value::as_str).unwrap_or_default();
                (path, at.to_owned())
            })
            .collect();
        entries.sort();
        Ok(entries)
    }

    /// Python's `load_trusted_skill_dirs`: entries that still resolve to
    /// themselves.
    pub fn load_trusted(&self) -> Vec<PathBuf> {
        let mut verified = Vec::new();
        for entry in self.list(false).unwrap_or_default() {
            let stored = PathBuf::from(&entry);
            if path_str(&resolve(&stored, self.cwd)) == path_str(&stored) {
                verified.push(stored);
            } else {
                tracing::warn!(
                    "Trusted skill directory {entry} no longer resolves to itself (a symlink may \
                     have been introduced since approval); ignoring the stale trust entry."
                );
            }
        }
        verified
    }
}

//! Reasoning effort for `/effort`, Python's `deepagents_code.reasoning_effort`
//! and the `[effort.by_model]` preferences of `model_config`
//! (`save_effort_for_model`, `load_effort_for_model`,
//! `clear_effort_for_model`).
//!
//! Supported levels and defaults come from the model profile; providers
//! translate the standard `reasoning_effort` constructor parameter.

use std::path::Path;

use langchain::language_models::ModelProfile;
use serde_json::{Map, Value};

/// Python's `_CLEAR_TOKENS` of `/effort`.
pub const CLEAR_TOKENS: [&str; 3] = ["clear", "--clear", "reset"];

/// Python's `CODEX_PROVIDER`.
const CODEX_PROVIDER: &str = "openai_codex";

/// Params as Python's `dict[str, Any]`.
pub type Params = Map<String, Value>;

fn provider_of(spec: &str) -> &str {
    spec.split_once(':').filter(|(p, m)| !p.is_empty() && !m.is_empty()).map_or("", |(p, _)| p)
}

fn reasoning_profile(profile: Option<&ModelProfile>) -> Option<&ModelProfile> {
    profile.filter(|p| p.reasoning_output == Some(true))
}

/// Python's `supported_efforts_for_model`.
pub fn supported_efforts(profile: Option<&ModelProfile>) -> Vec<String> {
    reasoning_profile(profile).and_then(|p| p.reasoning_effort_levels.clone()).unwrap_or_default()
}

/// Python's `available_efforts_for_model`: `effective` is the configured
/// params with the session overrides layered on.
pub fn available_efforts(
    spec: &str,
    profile: Option<&ModelProfile>,
    effective: &Params,
) -> Vec<String> {
    let levels = supported_efforts(profile);
    if provider_of(spec) == "anthropic"
        && effective
            .get("thinking")
            .and_then(Value::as_object)
            .and_then(|t| t.get("type"))
            .and_then(Value::as_str)
            == Some("between_tools")
    {
        return levels
            .into_iter()
            .filter(|l| matches!(l.as_str(), "low" | "medium" | "high"))
            .collect();
    }
    levels
}

/// Python's `default_effort_for_model`.
pub fn default_effort(profile: Option<&ModelProfile>) -> Option<String> {
    reasoning_profile(profile).and_then(|p| p.reasoning_effort_default.clone())
}

/// Python's `is_effort_supported_for_model`.
pub fn is_effort_supported(profile: Option<&ModelProfile>, effort: &str) -> bool {
    supported_efforts(profile).iter().any(|l| l == effort)
}

/// Python's `_effort_paths`: where each provider keeps its effort setting.
pub(crate) fn effort_paths(provider: &str) -> Vec<Vec<&'static str>> {
    match provider {
        "openai" | CODEX_PROVIDER => vec![vec!["reasoning", "effort"], vec!["reasoning_effort"]],
        "anthropic" => {
            vec![vec!["effort"], vec!["reasoning_effort"], vec!["output_config", "effort"]]
        }
        "google_genai" => vec![
            vec!["thinking_level"],
            vec!["reasoning_effort"],
            vec!["thinking_config", "thinking_level"],
        ],
        "fireworks" => vec![vec!["reasoning_effort"], vec!["model_kwargs", "reasoning_effort"]],
        "xai" => vec![vec!["reasoning_effort"], vec!["extra_body", "reasoning_effort"]],
        _ => vec![vec!["reasoning_effort"]],
    }
}

fn path_is_present(params: &Params, path: &[&str]) -> bool {
    match path {
        [key] => params.contains_key(*key),
        [container, key] => {
            params.get(*container).and_then(Value::as_object).is_some_and(|n| n.contains_key(*key))
        }
        _ => false,
    }
}

fn str_or_none(value: &Value, key: &str) -> Option<String> {
    match value {
        Value::String(s) => Some(s.clone()),
        Value::Null => None,
        other => {
            tracing::warn!("Ignoring non-str {key} of type {}", json_type(other));
            None
        }
    }
}

fn json_type(value: &Value) -> &'static str {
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

/// `(present, value)` of one path, Python's `_effort_value` and
/// `_nested_effort_value`.
fn path_value(params: &Params, path: &[&str]) -> (bool, Option<String>) {
    let value = match path {
        [key] => params.get(*key),
        [container, key] => {
            params.get(*container).and_then(Value::as_object).and_then(|n| n.get(*key))
        }
        _ => None,
    };
    match value {
        None | Some(Value::Null) => (false, None),
        Some(value) => (true, str_or_none(value, &path.join("."))),
    }
}

fn first_effort_value(params: &Params, paths: &[Vec<&str>]) -> Option<String> {
    for path in paths {
        let (present, value) = path_value(params, path);
        if present {
            return value;
        }
    }
    None
}

/// Python's `has_explicit_effort_model_params`.
pub fn has_explicit_effort(spec: &str, params: &Params) -> bool {
    !spec.is_empty()
        && !params.is_empty()
        && effort_paths(provider_of(spec)).iter().any(|p| path_is_present(params, p))
}

/// Python's `current_effort_from_model_params`.
pub fn current_effort(spec: &str, params: &Params) -> Option<String> {
    if spec.is_empty() || params.is_empty() {
        return None;
    }
    let provider = provider_of(spec);
    let paths = effort_paths(provider);
    match provider {
        "openai" | CODEX_PROVIDER => {
            if let Some(reasoning) = params.get("reasoning").and_then(Value::as_object)
                && let Some(effort) = reasoning.get("effort")
            {
                return str_or_none(effort, "reasoning.effort");
            }
        }
        "anthropic" if params.contains_key("effort") => {
            return match params.get("effort") {
                Some(Value::Null) | None => {
                    first_effort_value(params, &[vec!["output_config", "effort"]])
                }
                Some(effort) => str_or_none(effort, "effort"),
            };
        }
        "google_genai" if params.contains_key("thinking_level") => {
            return match params.get("thinking_level") {
                Some(Value::Null) | None => {
                    first_effort_value(params, &[vec!["thinking_config", "thinking_level"]])
                }
                Some(effort) => str_or_none(effort, "thinking_level"),
            };
        }
        "fireworks" if paths.iter().all(|p| path_is_present(params, p)) => {
            tracing::warn!("Ignoring conflicting Fireworks reasoning effort parameters");
            return None;
        }
        _ => {}
    }
    first_effort_value(params, &paths)
}

fn remove_nested_key(params: &mut Params, container: &str, key: &str) {
    let Some(Value::Object(nested)) = params.get(container) else { return };
    let mut remaining = nested.clone();
    remaining.shift_remove(key);
    if remaining.is_empty() {
        params.shift_remove(container);
    } else {
        params.insert(container.to_owned(), Value::Object(remaining));
    }
}

/// Python's `without_effort_model_params` (`None` when nothing remains).
pub fn without_effort(spec: &str, existing: &Params) -> Option<Params> {
    if existing.is_empty() {
        return None;
    }
    let mut cleaned = existing.clone();
    cleaned.shift_remove("reasoning_effort");
    match provider_of(spec) {
        "openai" | CODEX_PROVIDER => remove_nested_key(&mut cleaned, "reasoning", "effort"),
        "anthropic" => {
            cleaned.shift_remove("effort");
            remove_nested_key(&mut cleaned, "output_config", "effort");
            let legacy = serde_json::json!({"type": "adaptive", "display": "summarized"});
            if cleaned.get("thinking") == Some(&legacy) {
                cleaned.shift_remove("thinking");
            }
        }
        "google_genai" => {
            cleaned.shift_remove("thinking_level");
            remove_nested_key(&mut cleaned, "thinking_config", "thinking_level");
        }
        "fireworks" => remove_nested_key(&mut cleaned, "model_kwargs", "reasoning_effort"),
        "xai" => remove_nested_key(&mut cleaned, "extra_body", "reasoning_effort"),
        _ => {}
    }
    (!cleaned.is_empty()).then_some(cleaned)
}

/// Python's `with_effort_model_params`.
pub fn with_effort(spec: &str, existing: &Params, effort: &str) -> Params {
    let mut updated = without_effort(spec, existing).unwrap_or_default();
    updated.insert("reasoning_effort".into(), Value::String(effort.to_owned()));
    updated
}

/// Python's `load_effort_for_model` from `[effort.by_model]`.
pub fn load_effort_for_model(config_file: &Path, spec: &str) -> Option<String> {
    let text = std::fs::read_to_string(config_file).ok()?;
    let doc = match text.parse::<toml_edit::DocumentMut>() {
        Ok(doc) => doc,
        Err(error) => {
            tracing::error!("Could not load reasoning effort preference for {spec}: {error}");
            return None;
        }
    };
    let section = doc.get("effort")?;
    let Some(section) = section.as_table_like() else {
        tracing::warn!(
            "Ignoring malformed [effort] in {}: expected a table",
            config_file.display()
        );
        return None;
    };
    let by_model = section.get("by_model")?;
    let Some(by_model) = by_model.as_table_like() else {
        tracing::warn!(
            "Ignoring malformed [effort.by_model] in {}: expected a table",
            config_file.display()
        );
        return None;
    };
    let effort = by_model.get(spec)?;
    let Some(effort) = effort.as_str() else {
        tracing::warn!(
            "Ignoring malformed reasoning effort for {spec} in {}: expected a string",
            config_file.display()
        );
        return None;
    };
    Some(effort.trim().to_owned()).filter(|e| !e.is_empty())
}

/// Python's `_update_effort_for_model`: whether the update succeeded.
pub fn update_effort_for_model(config_file: &Path, spec: &str, effort: Option<&str>) -> bool {
    if effort.is_none() && !config_file.exists() {
        return true;
    }
    let result = (|| -> Result<(), String> {
        if let Some(parent) = config_file.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let mut doc = if config_file.exists() {
            std::fs::read_to_string(config_file)
                .map_err(|e| e.to_string())?
                .parse::<toml_edit::DocumentMut>()
                .map_err(|e| e.to_string())?
        } else {
            toml_edit::DocumentMut::new()
        };
        if doc.get("effort").is_none() {
            doc.insert("effort", toml_edit::Item::Table(toml_edit::Table::new()));
        }
        let section = doc["effort"]
            .as_table_like_mut()
            .ok_or_else(|| "[effort] must be a table".to_owned())?;
        if section.get("by_model").is_none() {
            section.insert("by_model", toml_edit::Item::Table(toml_edit::Table::new()));
        }
        let by_model = section
            .get_mut("by_model")
            .and_then(toml_edit::Item::as_table_like_mut)
            .ok_or_else(|| "[effort.by_model] must be a table".to_owned())?;
        match effort {
            None => {
                if by_model.get(spec).is_none() {
                    return Ok(());
                }
                by_model.remove(spec);
                if by_model.is_empty() {
                    section.remove("by_model");
                }
                if section.is_empty() {
                    doc.remove("effort");
                }
            }
            Some(effort) => {
                by_model.insert(spec, toml_edit::value(effort));
            }
        }
        let tmp = config_file.with_extension("toml.tmp");
        std::fs::write(&tmp, doc.to_string()).map_err(|e| e.to_string())?;
        std::fs::rename(&tmp, config_file).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            e.to_string()
        })
    })();
    match result {
        Ok(()) => true,
        Err(error) => {
            tracing::error!("Could not update reasoning effort preference for {spec}: {error}");
            false
        }
    }
}

/// Python's `_restore_effort_override`: the session params with the saved
/// effort filled in when valid for the model; `None` leaves them.
pub fn restored_effort_params(
    config_file: &Path,
    spec: &str,
    profile: Option<&ModelProfile>,
    session: &Params,
    effective: &Params,
) -> Option<Params> {
    if has_explicit_effort(spec, session) {
        return None;
    }
    let effort = load_effort_for_model(config_file, spec)?;
    if !is_effort_supported(profile, &effort) {
        if !update_effort_for_model(config_file, spec, None) {
            tracing::warn!("Could not clear invalid reasoning effort {effort:?} for {spec}");
        }
        return None;
    }
    if !available_efforts(spec, profile, effective).contains(&effort) {
        return None;
    }
    Some(with_effort(spec, session, &effort))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn params(value: Value) -> Params {
        value.as_object().cloned().unwrap_or_default()
    }

    #[test]
    fn params_follow_python() {
        let existing = params(json!({"reasoning": {"effort": "low", "summary": "auto"}, "t": 1}));
        assert_eq!(current_effort("openai:o3", &existing), Some("low".into()));
        assert_eq!(
            with_effort("openai:o3", &existing, "high"),
            params(json!({"reasoning": {"summary": "auto"}, "t": 1, "reasoning_effort": "high"}))
        );
        let legacy = params(
            json!({"thinking": {"type": "adaptive", "display": "summarized"}, "effort": "max"}),
        );
        assert_eq!(without_effort("anthropic:claude", &legacy), None);
        assert!(has_explicit_effort("anthropic:claude", &legacy));
    }

    #[test]
    fn preferences_round_trip() {
        let dir = std::env::temp_dir().join(format!("effort-{}", std::process::id()));
        let file = dir.join("config.toml");
        assert!(update_effort_for_model(&file, "openai:o3", Some("high")));
        assert_eq!(load_effort_for_model(&file, "openai:o3"), Some("high".into()));
        assert!(update_effort_for_model(&file, "openai:o3", None));
        assert_eq!(load_effort_for_model(&file, "openai:o3"), None);
        assert_eq!(std::fs::read_to_string(&file).unwrap_or_default().trim(), "");
        let _ = std::fs::remove_dir_all(dir);
    }
}

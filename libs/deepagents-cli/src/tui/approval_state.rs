//! Approval modes of the TUI: Python's `approval_mode.py` (the Shift+Tab
//! cycle and the install-local `approval.json` of the YOLO acknowledgement
//! and the Auto notice) and the notice texts of `yolo_mode_notice.py` and
//! `auto_mode_notice.py`.

use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

pub use crate::configuration::AUTO_NOTICE_VERSION;

/// Python's `YOLO_ACKNOWLEDGEMENT_POLICY_VERSION`.
pub const YOLO_ACKNOWLEDGEMENT_POLICY_VERSION: &str = "2026-07-14";

/// Python's `YOLO_MODE_DOCS_URL` (and `AUTO_MODE_DOCS_URL`).
pub const APPROVAL_MODES_DOCS_URL: &str =
    "https://docs.langchain.com/oss/python/deepagents/code/approval-modes";

/// Python's `AUTO_MODE_NOTICE_MODEL_ANCHOR`.
const AUTO_MODE_NOTICE_MODEL_ANCHOR: &str = "**classifier model**";

/// Approval mode, Python's `ApprovalMode` (shared with the hooks).
pub use crate::hooks::models::ApprovalMode;

impl ApprovalMode {
    /// The status bar badge (Python's indicator text).
    pub fn badge(self) -> &'static str {
        match self {
            Self::Manual => "manual",
            Self::Auto => "auto",
            Self::Yolo => "YOLO",
        }
    }

    /// The name in toasts (`value.capitalize()`).
    pub fn title(self) -> &'static str {
        match self {
            Self::Manual => "Manual",
            Self::Auto => "Auto",
            Self::Yolo => "Yolo",
        }
    }

    /// The stored value.
    pub fn value(self) -> &'static str {
        match self {
            Self::Manual => "manual",
            Self::Auto => "auto",
            Self::Yolo => "yolo",
        }
    }
}

/// Python's `next_approval_mode`.
pub fn next_approval_mode(
    current: ApprovalMode,
    auto_eligible: bool,
    yolo_switcher_enabled: bool,
) -> Option<ApprovalMode> {
    match current {
        ApprovalMode::Manual if auto_eligible => Some(ApprovalMode::Auto),
        ApprovalMode::Manual if yolo_switcher_enabled => Some(ApprovalMode::Yolo),
        ApprovalMode::Manual => None,
        ApprovalMode::Auto if yolo_switcher_enabled => Some(ApprovalMode::Yolo),
        ApprovalMode::Auto | ApprovalMode::Yolo => Some(ApprovalMode::Manual),
    }
}

/// Python's `yolo_acknowledgement_path` under a state directory.
pub fn approval_state_path(state_dir: &Path) -> PathBuf {
    state_dir.join("approval.json")
}

/// Python's `_load_approval_state`: `{}` when missing or invalid.
fn load(path: &Path) -> Map<String, Value> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|value| match value {
            Value::Object(map) => Some(map),
            _ => None,
        })
        .unwrap_or_default()
}

/// Python's `_merge_approval_state`: an atomic private write of the merged
/// fields with `"version": 1`.
fn merge(path: &Path, updates: &[(&str, Value)]) -> bool {
    let mut payload = load(path);
    for (key, value) in updates {
        payload.insert((*key).to_owned(), value.clone());
    }
    payload.insert("version".into(), Value::from(1));
    let Some(parent) = path.parent() else { return false };
    if std::fs::create_dir_all(parent).is_err() {
        return false;
    }
    let Ok(mut text) = serde_json::to_string(&Value::Object(payload)) else { return false };
    text.push('\n');
    let tmp = parent.join(format!(".approval.{}.tmp", std::process::id()));
    if std::fs::write(&tmp, text).is_err() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
    }
    if std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(&tmp);
        return false;
    }
    true
}

/// Python's `has_yolo_acknowledgement`.
pub fn has_yolo_acknowledgement(path: &Path) -> bool {
    let data = load(path);
    data.get("version") == Some(&Value::from(1))
        && data.get("policy_version").and_then(Value::as_str)
            == Some(YOLO_ACKNOWLEDGEMENT_POLICY_VERSION)
        && data.get("acknowledged") == Some(&Value::Bool(true))
}

/// Python's `save_yolo_acknowledgement`.
pub fn save_yolo_acknowledgement(path: &Path) -> bool {
    merge(
        path,
        &[
            ("policy_version", Value::from(YOLO_ACKNOWLEDGEMENT_POLICY_VERSION)),
            ("acknowledged", Value::Bool(true)),
        ],
    )
}

/// Python's `has_auto_mode_notice`.
pub fn has_auto_mode_notice(path: &Path) -> bool {
    let data = load(path);
    data.get("auto_notice_shown") == Some(&Value::Bool(true))
        && data.get("auto_notice_version").and_then(Value::as_str) == Some(AUTO_NOTICE_VERSION)
}

/// Python's `save_auto_mode_notice`.
pub fn save_auto_mode_notice(path: &Path) -> bool {
    merge(
        path,
        &[
            ("auto_notice_version", Value::from(AUTO_NOTICE_VERSION)),
            ("auto_notice_shown", Value::Bool(true)),
        ],
    )
}

/// Python's `YOLO_MODE_NOTICE_BODY`.
pub fn yolo_notice_body() -> String {
    format!(
        "You are about to enable **YOLO mode**. The agent may run shell commands, \
         edit files, make network calls, and use other tools on this machine \
         **without asking you first**.\n\n\
         Only continue if you're comfortable letting it act unsupervised.\n\n\
         Leave YOLO any time with **Shift+Tab**.\n\n\
         This notice appears **once** on this machine.\n\n\
         [Learn more about approval modes]({APPROVAL_MODES_DOCS_URL})"
    )
}

/// Python's `escape_markdown` for the model label.
fn escape_markdown(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if "\\`*_{}[]()#+-.!|<>~".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Python's `build_auto_mode_notice_body`.
pub fn auto_notice_body(model_label: Option<&str>, distinct_from_main_model: bool) -> String {
    let named = model_label.map(|l| format!(" ({})", escape_markdown(l))).unwrap_or_default();
    let description = if distinct_from_main_model {
        format!(
            "a separate {AUTO_MODE_NOTICE_MODEL_ANCHOR}{named} — not the model writing your code"
        )
    } else {
        format!(
            "the {AUTO_MODE_NOTICE_MODEL_ANCHOR}, which is the same model writing your code{named}"
        )
    };
    format!(
        "You switched to **Auto**. The agent can approve **routine gated actions** \
         without asking first — for example, file edits and read-only Git \
         commands.\n\n\
         Anything uncertain is reviewed by {description}. If review keeps failing, you're asked \
         to approve.\n\n\
         This is **not a sandbox**. The agent still runs on this machine and can \
         change files, run commands, and use tools when Auto allows them.\n\n\
         This notice appears **once** on this machine after you continue.\n\n\
         [Learn more about approval modes]({APPROVAL_MODES_DOCS_URL})"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cycle_matches_python() {
        use ApprovalMode::{Auto, Manual, Yolo};
        assert_eq!(next_approval_mode(Manual, true, true), Some(Auto));
        assert_eq!(next_approval_mode(Manual, false, true), Some(Yolo));
        assert_eq!(next_approval_mode(Manual, false, false), None);
        assert_eq!(next_approval_mode(Auto, true, true), Some(Yolo));
        assert_eq!(next_approval_mode(Auto, true, false), Some(Manual));
        assert_eq!(next_approval_mode(Yolo, true, true), Some(Manual));
    }

    #[test]
    fn acknowledgements_merge() {
        let dir = std::env::temp_dir().join(format!("dcode-approval-{}", std::process::id()));
        let path = approval_state_path(&dir);
        let _ = std::fs::remove_file(&path);
        assert!(!has_yolo_acknowledgement(&path));
        assert!(save_auto_mode_notice(&path));
        assert!(save_yolo_acknowledgement(&path));
        assert!(has_yolo_acknowledgement(&path));
        assert!(has_auto_mode_notice(&path));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

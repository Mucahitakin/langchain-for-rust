//! The deterministic Auto-mode rules against outputs recorded from Python's
//! `auto_mode.py` (fixtures/approvals_rules.json).
#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};

use deepagents_cli::approvals::auto::rules::{
    self, GitOption, deterministic_allow, expanduser_with_env, file_tool_path,
    fixed_repo_command_allowed, git_option_allowed, git_read_args_allowed, is_mcp_tool,
    is_sensitive_write_path, is_within, mcp_tool_is_coherently_read_only,
    narrow_configured_command_allowed, redact_remote, redact_url, resolve_path,
    routine_write_allowed, sanitize_auto_reason, secret_key_search, summarize_value,
    unresolvable_write_path_reason, unresolvable_write_path_reason_with_env, validate_path,
};
use langchain_core::ToolCall;
use serde_json::{Map, Value, json};

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/approvals_rules.json")).unwrap()
}

fn rows<'a>(fixture: &'a Value, key: &str) -> &'a Vec<Value> {
    fixture[key].as_array().unwrap()
}

fn s(value: &Value) -> &str {
    value.as_str().unwrap()
}

fn strings(value: &Value) -> Vec<String> {
    value.as_array().unwrap().iter().map(|v| s(v).to_owned()).collect()
}

/// A temporary worktree laid out as the oracle's.
struct Worktree {
    root: PathBuf,
}

impl Worktree {
    fn new(tag: &str) -> Self {
        let base = std::env::temp_dir().join(format!("rules-test-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        for dir in ["sub", ".git", "src", ".github/workflows", "docs"] {
            std::fs::create_dir_all(base.join(dir)).unwrap();
        }
        for file in ["inside.txt", "sub/a.py", "src/main.rs"] {
            std::fs::write(base.join(file), "x").unwrap();
        }
        Self { root: dunce::canonicalize(&base).unwrap() }
    }

    fn name(&self) -> String {
        self.root.file_name().unwrap().to_string_lossy().into_owned()
    }

    /// The oracle's `<ROOT>`, `<PARENT>` and `<HOME>` placeholders.
    fn expand(&self, text: &str) -> String {
        let parent = self.root.parent().unwrap().to_string_lossy().into_owned();
        let home =
            std::env::var(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).unwrap_or_default();
        text.replace("<ROOT>", &self.root.to_string_lossy())
            .replace("<PARENT>", &parent)
            .replace("<HOME>", &home)
            .replace("<NAME>", &self.name())
    }

    /// The root as a `validate_path` virtual path (drive dropped).
    fn vroot(&self) -> String {
        let text = self.root.to_string_lossy().into_owned();
        if cfg!(windows) { text[2..].replace('\\', "/") } else { text }
    }
}

impl Drop for Worktree {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn windows_fixture(fixture: &Value) -> bool {
    fixture["platform"] == "nt"
}

#[test]
fn sanitize_matches_python() {
    let fixture = fixture();
    let secrets = vec!["sekret-value-123".to_owned(), String::new(), "here".to_owned()];
    for row in rows(&fixture, "sanitize") {
        assert_eq!(sanitize_auto_reason(s(&row[0]), &secrets), s(&row[1]), "input {:?}", row[0]);
    }
}

#[test]
fn redaction_matches_python() {
    let fixture = fixture();
    for row in rows(&fixture, "redact_remote") {
        assert_eq!(redact_remote(s(&row[0])), s(&row[1]), "remote {:?}", row[0]);
    }
    for row in rows(&fixture, "redact_url") {
        assert_eq!(redact_url(s(&row[0])), s(&row[1]), "url {:?}", row[0]);
    }
    for row in rows(&fixture, "secret_key") {
        assert_eq!(secret_key_search(s(&row[0])), row[1].as_bool().unwrap(), "key {:?}", row[0]);
    }
}

#[test]
fn summarize_matches_python() {
    let fixture = fixture();
    for row in rows(&fixture, "summarize") {
        assert_eq!(
            summarize_value(s(&row[0]), &row[1], 0),
            row[2],
            "value {:?} {}",
            row[0],
            row[1]
        );
    }
}

#[test]
fn mcp_annotations_match_python() {
    let fixture = fixture();
    for row in rows(&fixture, "mcp") {
        let metadata: Option<&Map<String, Value>> = row[0].as_object();
        assert_eq!(
            mcp_tool_is_coherently_read_only(metadata),
            row[1].as_bool().unwrap(),
            "{}",
            row[0]
        );
        assert_eq!(is_mcp_tool(metadata), row[2].as_bool().unwrap(), "{}", row[0]);
    }
}

#[test]
fn shlex_matches_python() {
    let fixture = fixture();
    for row in rows(&fixture, "shlex") {
        let actual = match deepagents_acp::utils::shlex_split(s(&row[0])) {
            Ok(tokens) => json!(tokens),
            Err(error) => json!(format!("ERR:{error}")),
        };
        assert_eq!(actual, row[1], "shlex {:?}", row[0]);
    }
}

#[test]
fn git_options_match_python() {
    let fixture = fixture();
    for row in rows(&fixture, "git_option") {
        let expected = match s(&row[2]) {
            "allowed" => GitOption::Allowed,
            "value" => GitOption::NeedsValue,
            _ => GitOption::Denied,
        };
        assert_eq!(git_option_allowed(s(&row[1]), s(&row[0])), expected, "{row:?}");
    }
    for row in rows(&fixture, "git_args") {
        assert_eq!(
            git_read_args_allowed(s(&row[0]), &strings(&row[1])),
            row[2].as_bool().unwrap(),
            "{row:?}"
        );
    }
}

#[test]
fn commands_match_python() {
    let fixture = fixture();
    let tree = Worktree::new("commands");
    for row in rows(&fixture, "fixed") {
        assert_eq!(
            fixed_repo_command_allowed(row[0].as_str(), &tree.root),
            row[1].as_bool().unwrap(),
            "{:?}",
            row[0]
        );
    }
    for row in rows(&fixture, "narrow") {
        assert_eq!(
            narrow_configured_command_allowed(row[0].as_str(), &strings(&row[1])),
            row[2].as_bool().unwrap(),
            "{:?} {}",
            row[0],
            row[1]
        );
    }
}

#[test]
fn paths_match_python() {
    let fixture = fixture();
    if windows_fixture(&fixture) != cfg!(windows) {
        return;
    }
    let tree = Worktree::new("paths");
    for row in rows(&fixture, "resolve") {
        let raw = tree.expand(s(&row[0]));
        let expected = row[1].as_str().map(|path| tree.expand(path));
        let actual = resolve_path(&tree.root, Some(&raw)).map(|p| p.to_string_lossy().into_owned());
        assert_eq!(actual, expected, "resolve {raw:?}");
    }
    for row in rows(&fixture, "unresolvable") {
        let raw = tree.expand(s(&row[0]));
        assert_eq!(
            unresolvable_write_path_reason(&tree.root, Some(&raw)).as_deref(),
            row[1].as_str(),
            "{raw:?}"
        );
    }
    for row in rows(&fixture, "expanduser") {
        let env: Map<String, Value> = row[0].as_object().unwrap().clone();
        let lookup = move |name: &str| env.get(name).and_then(Value::as_str).map(str::to_owned);
        let raw = s(&row[1]);
        let actual = match expanduser_with_env(raw, &lookup) {
            Ok(path) => json!(["ok", path]),
            Err(error) => json!(["err", format!("{}: {}", error.kind, error.message)]),
        };
        assert_eq!(actual, row[2], "expanduser {raw:?} with {}", row[0]);
        let reason = unresolvable_write_path_reason_with_env(&tree.root, Some(raw), &lookup);
        assert_eq!(reason.as_deref(), row[3].as_str(), "reason {raw:?} with {}", row[0]);
    }
    for row in rows(&fixture, "sensitive") {
        let path = match s(&row[0]) {
            "<outside>" => tree.root.parent().unwrap().join("x.py"),
            "<root>" => tree.root.clone(),
            relative => tree.root.join(relative),
        };
        assert_eq!(
            is_sensitive_write_path(&tree.root, &path),
            row[1].as_bool().unwrap(),
            "{:?}",
            row[0]
        );
    }
    for row in rows(&fixture, "within") {
        let path = match s(&row[0]) {
            "upper" => PathBuf::from(tree.root.to_string_lossy().to_uppercase()),
            relative => resolve_path(&tree.root, Some(&tree.expand(relative))).unwrap(),
        };
        assert_eq!(is_within(&tree.root, &path), row[1].as_bool().unwrap(), "{:?}", row[0]);
    }
    for row in rows(&fixture, "validate_path") {
        let actual = validate_path(s(&row[0])).unwrap_or_else(|error| format!("ERR:{error}"));
        assert_eq!(actual, s(&row[1]), "{:?}", row[0]);
    }
}

#[test]
fn routine_writes_match_python() {
    let fixture = fixture();
    if windows_fixture(&fixture) != cfg!(windows) {
        return;
    }
    let tree = Worktree::new("writes");
    let cwd = std::env::current_dir().unwrap();
    let same_drive = cwd.to_string_lossy().get(..2).map(str::to_lowercase)
        == tree.root.to_string_lossy().get(..2).map(str::to_lowercase);
    assert_eq!(fixture["root_on_cwd_drive"], json!(true));
    if !same_drive {
        return;
    }
    for row in rows(&fixture, "file_tool_path") {
        let actual = file_tool_path(Some(s(&row[0])));
        match row[1].as_str() {
            Some(expected) => assert_eq!(actual, Some(PathBuf::from(expected)), "{:?}", row[0]),
            None => assert_eq!(actual, None, "{:?}", row[0]),
        }
    }
    let call = |args: Value| ToolCall {
        extras: Default::default(),
        id: "1".into(),
        name: "write_file".into(),
        args,
    };
    for row in rows(&fixture, "routine") {
        let file_path = format!("{}/{}", tree.vroot(), s(&row[0]));
        let allowed = routine_write_allowed(&tree.root, &call(json!({ "file_path": file_path })));
        assert_eq!(allowed, row[1].as_bool().unwrap(), "{:?}", row[0]);
    }
    for row in rows(&fixture, "routine_raw") {
        let args = match row[0].as_str() {
            Some("<noargs>") => json!({}),
            _ => json!({ "file_path": row[0] }),
        };
        assert_eq!(
            routine_write_allowed(&tree.root, &call(args)),
            row[1].as_bool().unwrap(),
            "{:?}",
            row[0]
        );
    }
    let allow = vec!["ls".to_owned(), "cat".to_owned()];
    let marker = |read_only: bool| {
        let mut map = Map::new();
        map.insert(deepagents_cli::mcp::tools::MCP_MARKER.into(), json!(true));
        if read_only {
            map.insert("readOnlyHint".into(), json!(true));
        }
        map
    };
    let (mcp_ro, mcp_rw) = (marker(true), marker(false));
    for row in rows(&fixture, "deterministic") {
        let mut args = row[1].clone();
        if let Some(path) = args.get_mut("file_path")
            && let Some(text) = path.as_str()
        {
            *path = json!(text.replace("<VROOT>/", &format!("{}/", tree.vroot())));
        }
        let metadata = match row[2].as_str() {
            Some("mcp_ro") => Some(&mcp_ro),
            Some("mcp_rw") => Some(&mcp_rw),
            _ => None,
        };
        let call =
            ToolCall { extras: Default::default(), id: "1".into(), name: s(&row[0]).into(), args };
        let allowed = deterministic_allow(
            &tree.root,
            &call,
            metadata,
            !row[2].is_null(),
            &allow,
            row[3].as_bool().unwrap(),
        );
        assert_eq!(allowed, row[4].as_bool().unwrap(), "{row:?}");
    }
}

#[test]
fn constants_match_python() {
    assert_eq!(rules::REASON_LIMIT, 512);
    assert_eq!(rules::MIN_COMMAND_PARTS, 2);
    assert_eq!(rules::MAX_ARGUMENT_DEPTH, 4);
    assert_eq!(rules::WRITE_PATH_TOOLS, ["write_file", "edit_file", "delete"]);
    assert!(Path::new(".").is_relative());
}

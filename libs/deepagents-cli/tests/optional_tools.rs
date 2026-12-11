//! Python's `is_warning_suppressed` and `format_tool_warning_cli`.
#![allow(clippy::unwrap_used)]

use deepagents_cli::configuration::{PyValue, parse_toml};
use deepagents_cli::env::Env;
use deepagents_cli::optional_tools::{format_tool_warning, is_warning_suppressed};
use deepagents_cli::paths::Paths;

fn toml(text: &str) -> PyValue {
    parse_toml(text).unwrap()
}

#[test]
fn suppression_reads_managed_over_user() {
    let empty = PyValue::Dict(Vec::new());
    let user = toml("[warnings]\nsuppress = [\"ripgrep\"]\n");
    assert!(is_warning_suppressed("ripgrep", &user, &empty));
    assert!(!is_warning_suppressed("tavily", &user, &empty));
    // Managed leaves win.
    let managed = toml("[warnings]\nsuppress = [\"tavily\"]\n");
    assert!(!is_warning_suppressed("ripgrep", &user, &managed));
    assert!(is_warning_suppressed("tavily", &user, &managed));
    // Malformed sections suppress nothing.
    assert!(!is_warning_suppressed("ripgrep", &toml("warnings = [\"ripgrep\"]\n"), &empty));
    assert!(!is_warning_suppressed(
        "ripgrep",
        &toml("[warnings]\nsuppress = \"ripgrep\"\n"),
        &empty
    ));
}

#[test]
fn unknown_tools_get_the_short_warning() {
    let paths = Paths::at(std::env::temp_dir().join("dcode-optional-tools"), None);
    assert_eq!(format_tool_warning("jq", &paths, &Env::default()), "jq is not installed.");
}

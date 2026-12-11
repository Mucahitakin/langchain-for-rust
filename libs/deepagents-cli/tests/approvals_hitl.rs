//! The approval prompts of Python's `_add_interrupt_on`.
#![allow(clippy::unwrap_used)]

use deepagents_cli::approvals::hitl::{
    format_delete_description, format_edit_file_description, format_fetch_url_description,
    format_task_description, format_web_search_description, format_write_file_description,
    interrupt_on, sanitize_control_chars,
};
use deepagents_cli::glyphs::{ASCII_GLYPHS, UNICODE_GLYPHS};
use deepagents_cli::mcp::McpAgentTool;
use langchain_core::ToolCall;
use serde_json::{Value, json};

fn call(name: &str, args: Value) -> ToolCall {
    serde_json::from_value(json!({"id": "c1", "name": name, "args": args})).unwrap()
}

#[test]
fn file_descriptions_match_python() {
    let missing = call("write_file", json!({"file_path": "/definitely/missing/file.txt"}));
    assert_eq!(format_write_file_description(&missing), "Action: Create file");
    let existing = call("write_file", json!({"file_path": "Cargo.toml"}));
    assert_eq!(format_write_file_description(&existing), "Action: Overwrite file");
    let edit = call("edit_file", json!({"replace_all": true}));
    assert_eq!(format_edit_file_description(&edit), "Action: Replace text (all occurrences)");
    let edit = call("edit_file", json!({}));
    assert_eq!(format_edit_file_description(&edit), "Action: Replace text (single occurrence)");
    assert_eq!(format_delete_description(&edit), "Action: Delete file or directory");
}

#[test]
fn web_descriptions_match_python() {
    let search = call("web_search", json!({"query": "rust", "max_results": 3}));
    assert_eq!(
        format_web_search_description(&search, &UNICODE_GLYPHS),
        "Query: rust\nMax results: 3\n\n⚠  This will use Tavily API credits"
    );
    let search = call("web_search", json!({}));
    assert_eq!(
        format_web_search_description(&search, &ASCII_GLYPHS),
        "Query: unknown\nMax results: 5\n\n[!]  This will use Tavily API credits"
    );
    let fetch = call("fetch_url", json!({"url": "https://example.com/a"}));
    assert_eq!(
        format_fetch_url_description(&fetch, &UNICODE_GLYPHS),
        "URL: https://example.com/a\nTimeout: 30s\n\n⚠  Will fetch and convert web content to \
         markdown"
    );
}

#[test]
fn task_description_truncates_at_500_characters() {
    let long = "é".repeat(600);
    let task = call("task", json!({"description": long, "subagent_type": "general-purpose"}));
    let text = format_task_description(&task, &UNICODE_GLYPHS);
    let expected = format!(
        "Subagent Type: general-purpose\n\n⚠ Subagent will have access to file operations and \
         shell commands ⚠\n\nTask Instructions:\n{}\n{}...",
        "─".repeat(40),
        "é".repeat(500)
    );
    assert_eq!(text, expected);
    let short = call("task", json!({}));
    assert!(
        format_task_description(&short, &ASCII_GLYPHS)
            .ends_with(&format!("[!]\n\nTask Instructions:\n{}\nunknown", "-".repeat(40)))
    );
}

#[test]
fn control_characters_are_neutralized() {
    assert_eq!(sanitize_control_chars("a\tb\u{1b}c", false, false), "a b c");
    assert_eq!(sanitize_control_chars("  a \n b  ", false, true), "a b");
    assert_eq!(sanitize_control_chars("a \n  b", true, true), "a\nb");
}

#[test]
fn interrupt_map_has_python_keys() {
    let names: Vec<String> =
        interrupt_on::<McpAgentTool>(&[], true, UNICODE_GLYPHS, std::path::PathBuf::from("."))
            .into_iter()
            .map(|(name, _)| name)
            .collect();
    assert_eq!(
        names,
        [
            "execute",
            "write_file",
            "edit_file",
            "delete",
            "web_search",
            "fetch_url",
            "task",
            "start_async_task",
            "update_async_task",
            "cancel_async_task",
            "compact_conversation",
        ]
    );
}

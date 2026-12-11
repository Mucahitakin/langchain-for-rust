//! The helpers of Python's `deepagents_acp.utils`, with Python's test cases.
#![allow(clippy::unwrap_used)]

use deepagents_acp::schema::{EmbeddedResource, ImageContent, ResourceContents, ResourceLink};
use deepagents_acp::utils::{
    contains_dangerous_patterns, convert_embedded_resource_block_to_content_blocks,
    convert_image_block_to_content_blocks, convert_resource_block_to_content_blocks,
    convert_text_block_to_content_blocks, extract_command_types, format_execute_result,
    shlex_split, truncate_execute_command_for_display,
};
use serde_json::json;

#[test]
fn dangerous_patterns() {
    for safe in ["ls -la", "cat file.txt", "grep -r pattern .", "python -m pytest tests/"] {
        assert!(!contains_dangerous_patterns(safe), "{safe}");
    }
    for bad in [
        "ls $(rm -rf /)",
        "echo `whoami`",
        "echo ${HOME}",
        "echo ${var:-$(cmd)}",
        "echo $HOME",
        "ls $PATH",
        "echo $'\\x41'",
        "ls\nrm -rf /",
        "ls\rrm -rf /",
        "ls\trm -rf /",
        "diff <(cat a) <(cat b)",
        "tee >(grep error)",
        "cat <<EOF",
        "cat <<<'hello'",
        "ls > /tmp/out",
        "ls >> /tmp/out",
        "cat < /etc/passwd",
        "sleep 999 &",
        "rm -rf / & echo done",
    ] {
        assert!(contains_dangerous_patterns(bad), "{bad:?}");
    }
    assert!(!contains_dangerous_patterns("cd dir && ls"));
    assert!(!contains_dangerous_patterns("make && make test"));
}

fn types(command: &str) -> Vec<String> {
    extract_command_types(command)
}

#[test]
fn command_types() {
    assert_eq!(types("ls ; rm -rf /"), ["ls", "rm"]);
    assert_eq!(types("test -f foo || echo missing"), ["test", "echo"]);
    assert_eq!(types("cd dir && ls ; echo done || cat file"), ["cd", "ls", "echo", "cat"]);
    assert_eq!(types("cd /path && npm install"), ["cd", "npm install"]);
    assert_eq!(types("ls -la | grep foo"), ["ls", "grep"]);
    assert_eq!(
        types("cd /Users/test/project && python -m pytest tests/test_agent.py -v"),
        ["cd", "python -m pytest"]
    );
    assert_eq!(types("npm run build"), ["npm run build"]);
    assert_eq!(types("npm start"), ["npm start"]);
    assert_eq!(types("python3 -m pip install package"), ["python3 -m pip"]);
    assert_eq!(types("python -c 'print(1)'"), ["python -c"]);
    assert_eq!(types("python3 -c \"import os\""), ["python3 -c"]);
    assert_eq!(types("python3 my_script.py --arg value"), ["python3"]);
    assert_eq!(types("node -e 'console.log(1)'"), ["node -e"]);
    assert_eq!(types("node -p 'process.version'"), ["node -p"]);
    assert_eq!(types("node script.js"), ["node"]);
    assert_eq!(types("npx prettier --write ."), ["npx prettier"]);
    assert_eq!(types("yarn run build"), ["yarn run build"]);
    assert_eq!(types("uv run python script.py"), ["uv run python"]);
    assert_eq!(types("uv pip install package"), ["uv pip"]);
    assert_eq!(types("mkdir dir && cd dir && npm test"), ["mkdir", "cd", "npm test"]);
    assert_eq!(types("ls -la | grep foo && cat file.txt"), ["ls", "grep", "cat"]);
    assert_eq!(types("cd dir && ls | wc -l"), ["cd", "ls", "wc"]);
    assert!(types("").is_empty());
    assert!(types("   ").is_empty());
    assert_eq!(types("cd /path&& npm install"), ["cd", "npm install"]);
    assert_eq!(types("npm run arbitrary-script"), ["npm run arbitrary-script"]);
    // An unclosed quote drops the rest of its segment, as Python's
    // `shlex.split` raising `ValueError` does.
    assert_eq!(types("echo 'open && ls"), ["ls"]);
}

#[test]
fn shlex_is_posix_without_comments() {
    assert_eq!(shlex_split("a 'b c' \"d\\\"e\" f\\ g").unwrap(), ["a", "b c", "d\"e", "f g"]);
    assert_eq!(shlex_split("x '' y").unwrap(), ["x", "", "y"]);
    assert_eq!(shlex_split("a #b").unwrap(), ["a", "#b"]);
    assert_eq!(shlex_split("\"a\\nb\"").unwrap(), ["a\\nb"]);
    assert_eq!(shlex_split("'open").unwrap_err(), "No closing quotation");
    assert_eq!(shlex_split("a\\").unwrap_err(), "No escaped character");
}

#[test]
fn content_conversions() {
    assert_eq!(convert_text_block_to_content_blocks("hi"), [json!({"type": "text", "text": "hi"})]);
    let image = |data: &str| ImageContent {
        data: data.into(),
        mime_type: "image/png".into(),
        uri: None,
        annotations: None,
        meta: None,
    };
    assert_eq!(
        convert_image_block_to_content_blocks(&image("AAAA")),
        [json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}})]
    );
    assert_eq!(
        convert_image_block_to_content_blocks(&image("")),
        [json!({"type": "text", "text": "[Image: no data available]"})]
    );
    let link = ResourceLink {
        name: "file".into(),
        uri: "file:///root/subdir/file.txt".into(),
        description: None,
        mime_type: None,
        size: None,
        title: None,
        annotations: None,
        meta: None,
    };
    assert_eq!(
        convert_resource_block_to_content_blocks(&link, "/root"),
        [json!({"type": "text", "text": "[Resource: file\nURI: file://subdir/file.txt]"})]
    );
    let embedded = EmbeddedResource {
        resource: ResourceContents::Text {
            text: "hello".into(),
            uri: "file:///mem.txt".into(),
            mime_type: Some("text/plain".into()),
        },
        annotations: None,
        meta: None,
    };
    assert_eq!(
        convert_embedded_resource_block_to_content_blocks(&embedded),
        [json!({"type": "text", "text": "[Embedded text/plain resource: hello"})]
    );
}

#[test]
fn execute_results_are_formatted() {
    let text = format_execute_result("ls", "a\nb\n[Command succeeded with exit code 0]");
    assert_eq!(
        text,
        "**Command:**\n```bash\nls\n```\n\n**Output:**\n```\na\nb\n```\n\n**Status:** Command succeeded with exit code 0"
    );
    let text = format_execute_result("true", "\n[Output was truncated]");
    assert_eq!(
        text,
        "**Command:**\n```bash\ntrue\n```\n\n**Output:** _(empty)_\n\n\n_Output was truncated_"
    );
    assert_eq!(truncate_execute_command_for_display("short"), "short");
    let long = "x".repeat(120);
    assert_eq!(truncate_execute_command_for_display(&long), format!("{long}..."));
}

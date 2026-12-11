//! Turning ACP content into LangChain content, and shell command helpers;
//! Python's `deepagents_acp.utils`.

use serde_json::{Value, json};

use crate::schema::{AudioContent, EmbeddedResource, ImageContent, ResourceContents, ResourceLink};

/// An ACP text block as LangChain content blocks.
pub fn convert_text_block_to_content_blocks(text: &str) -> Vec<Value> {
    vec![json!({ "type": "text", "text": text })]
}

/// An ACP image block as LangChain content blocks: a data URI in an
/// `image_url` block, or a note when the block has no data.
pub fn convert_image_block_to_content_blocks(block: &ImageContent) -> Vec<Value> {
    if !block.data.is_empty() {
        let data_uri = format!("data:{};base64,{}", block.mime_type, block.data);
        return vec![json!({ "type": "image_url", "image_url": { "url": data_uri } })];
    }
    vec![json!({ "type": "text", "text": "[Image: no data available]" })]
}

/// An ACP audio block: not supported, as in Python.
///
/// # Errors
///
/// Always, with Python's `NotImplementedError` message.
pub fn convert_audio_block_to_content_blocks(_block: &AudioContent) -> Result<Vec<Value>, String> {
    Err("Audio is not currently supported.".into())
}

/// An ACP resource link as a LangChain text block, with its path made
/// relative to `root_dir`.
pub fn convert_resource_block_to_content_blocks(
    block: &ResourceLink,
    root_dir: &str,
) -> Vec<Value> {
    let file_prefix = "file://";
    let mut resource_text = format!("[Resource: {}", block.name);
    if !block.uri.is_empty() {
        let uri = block.uri.as_str();
        let has_file_prefix = uri.starts_with(file_prefix);
        let mut path = if has_file_prefix { &uri[file_prefix.len()..] } else { uri };
        if let Some(rest) = path.strip_prefix(root_dir) {
            path = rest.trim_start_matches('/');
        }
        let uri = if has_file_prefix { format!("file://{path}") } else { path.to_owned() };
        resource_text.push_str(&format!("\nURI: {uri}"));
    }
    if let Some(description) = block.description.as_deref().filter(|text| !text.is_empty()) {
        resource_text.push_str(&format!("\nDescription: {description}"));
    }
    if let Some(mime_type) = block.mime_type.as_deref().filter(|text| !text.is_empty()) {
        resource_text.push_str(&format!("\nMIME type: {mime_type}"));
    }
    resource_text.push(']');
    vec![json!({ "type": "text", "text": resource_text })]
}

/// An ACP embedded resource as a LangChain text block. A missing MIME type
/// shows as Python's `None`.
pub fn convert_embedded_resource_block_to_content_blocks(block: &EmbeddedResource) -> Vec<Value> {
    match &block.resource {
        ResourceContents::Text { text, mime_type, .. } => {
            let mime_type = mime_type.as_deref().unwrap_or("None");
            vec![
                json!({ "type": "text", "text": format!("[Embedded {mime_type} resource: {text}") }),
            ]
        }
        ResourceContents::Blob { blob, mime_type, .. } => {
            let mime_type = mime_type.as_deref().unwrap_or("None");
            let data_uri = format!("data:{mime_type};base64,{blob}");
            vec![json!({ "type": "text", "text": format!("[Embedded resource: {data_uri}]") })]
        }
    }
}

/// Literal substrings that indicate shell injection risk, Python's
/// `DANGEROUS_SHELL_PATTERNS`.
pub const DANGEROUS_SHELL_PATTERNS: [&str; 14] =
    ["$(", "`", "$'", "\n", "\r", "\t", "<(", ">(", "<<<", "<<", ">>", ">", "<", "${"];

/// Whether a command contains dangerous shell patterns: substitution,
/// redirects, control characters, bare variable expansion, or a lone `&`.
pub fn contains_dangerous_patterns(command: &str) -> bool {
    if DANGEROUS_SHELL_PATTERNS.iter().any(|pattern| command.contains(pattern)) {
        return true;
    }
    // `\$[A-Za-z_]`
    let bytes = command.as_bytes();
    if bytes
        .windows(2)
        .any(|pair| pair[0] == b'$' && (pair[1].is_ascii_alphabetic() || pair[1] == b'_'))
    {
        return true;
    }
    // `(?<![&])&(?![&])`
    bytes.iter().enumerate().any(|(i, &byte)| {
        byte == b'&'
            && (i == 0 || bytes[i - 1] != b'&')
            && bytes.get(i + 1).is_none_or(|&next| next != b'&')
    })
}

/// Splits a command like Python's `shlex.split` (POSIX mode, no comments).
///
/// # Errors
///
/// Python's `ValueError` messages for an open quotation or a trailing
/// escape.
pub fn shlex_split(text: &str) -> Result<Vec<String>, String> {
    #[derive(PartialEq, Clone, Copy)]
    enum State {
        Space,
        Word,
        Quote(char),
        Escape,
    }
    let is_space = |c: char| matches!(c, ' ' | '\t' | '\r' | '\n');
    let mut tokens = Vec::new();
    let mut token = String::new();
    let mut quoted = false;
    let mut state = State::Space;
    let mut escaped_state = State::Word;
    for c in text.chars() {
        match state {
            State::Space | State::Word => {
                if is_space(c) {
                    if state == State::Word || quoted {
                        tokens.push(std::mem::take(&mut token));
                        quoted = false;
                    }
                    state = State::Space;
                } else if c == '\\' {
                    escaped_state = State::Word;
                    state = State::Escape;
                } else if c == '\'' || c == '"' {
                    state = State::Quote(c);
                } else {
                    token.push(c);
                    state = State::Word;
                }
            }
            State::Quote(quote) => {
                quoted = true;
                if c == quote {
                    state = State::Word;
                } else if c == '\\' && quote == '"' {
                    escaped_state = state;
                    state = State::Escape;
                } else {
                    token.push(c);
                }
            }
            State::Escape => {
                if let State::Quote(quote) = escaped_state
                    && c != quote
                    && c != '\\'
                {
                    token.push('\\');
                }
                token.push(c);
                state = escaped_state;
            }
        }
    }
    match state {
        State::Quote(_) => return Err("No closing quotation".into()),
        State::Escape => return Err("No escaped character".into()),
        State::Word => tokens.push(token),
        State::Space if quoted => tokens.push(token),
        State::Space => {}
    }
    Ok(tokens)
}

/// The command signatures of a shell command, split at `&&`, `||`, `;` and
/// pipes; Python's `extract_command_types`. Security-sensitive commands keep
/// their subcommand, module, script or package so that allowing one does
/// not allow the others.
pub fn extract_command_types(command: &str) -> Vec<String> {
    if command.trim().is_empty() {
        return Vec::new();
    }
    let mut command_types = Vec::new();
    for raw_segment in split_compound(command) {
        let segment = raw_segment.trim();
        if segment.is_empty() {
            continue;
        }
        for raw_pipe_segment in segment.split('|') {
            let pipe_segment = raw_pipe_segment.trim();
            if pipe_segment.is_empty() {
                continue;
            }
            let Ok(tokens) = shlex_split(pipe_segment) else { break };
            let Some(base) = tokens.first() else { continue };
            command_types.push(signature(base, &tokens));
        }
    }
    command_types
}

/// `re.split(r"&&|\|\||;", command)`.
fn split_compound(command: &str) -> Vec<&str> {
    let bytes = command.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        let two = bytes.get(i..i + 2);
        if two == Some(b"&&") || two == Some(b"||") {
            parts.push(&command[start..i]);
            i += 2;
            start = i;
        } else if bytes[i] == b';' {
            parts.push(&command[start..i]);
            i += 1;
            start = i;
        } else {
            i += 1;
        }
    }
    parts.push(&command[start..]);
    parts
}

fn signature(base: &str, tokens: &[String]) -> String {
    let second = tokens.get(1).map(String::as_str);
    let third = tokens.get(2).map(String::as_str);
    match base {
        "python" | "python3" => match (second, third) {
            (Some("-m"), Some(module)) => format!("{base} -m {module}"),
            (Some("-c"), _) => format!("{base} -c"),
            _ => base.to_owned(),
        },
        "node" => match second {
            Some("-e") => format!("{base} -e"),
            Some("-p") => format!("{base} -p"),
            _ => base.to_owned(),
        },
        "npm" | "yarn" | "pnpm" | "uv" => match (second, third) {
            (Some("run"), Some(name)) => format!("{base} run {name}"),
            (Some(subcommand), _) => format!("{base} {subcommand}"),
            (None, _) => base.to_owned(),
        },
        "npx" => match second {
            Some(package) => format!("{base} {package}"),
            None => base.to_owned(),
        },
        _ => base.to_owned(),
    }
}

const MAX_DISPLAY_COMMAND_LENGTH: usize = 120;

/// A command cut to 120 characters, with `...` when cut.
pub fn truncate_execute_command_for_display(command: &str) -> String {
    if command.chars().count() >= MAX_DISPLAY_COMMAND_LENGTH {
        let cut: String = command.chars().take(MAX_DISPLAY_COMMAND_LENGTH).collect();
        return cut + "...";
    }
    command.to_owned()
}

/// The result of the `execute` tool as Markdown: the command, its output,
/// its exit status, and whether the output was truncated.
pub fn format_execute_result(command: &str, result: &str) -> String {
    let mut output_lines = Vec::new();
    let mut exit_code_line = None;
    let mut truncated_line = None;
    for line in result.split('\n') {
        if line.starts_with("[Command ") && line.contains("exit code") {
            exit_code_line = Some(line);
        } else if line.starts_with("[Output was truncated") {
            truncated_line = Some(line);
        } else {
            output_lines.push(line);
        }
    }
    let output = output_lines.join("\n");
    let output = output.trim_end();
    let mut parts = vec![format!("**Command:**\n```bash\n{command}\n```\n")];
    if output.is_empty() {
        parts.push("**Output:** _(empty)_\n".into());
    } else {
        parts.push(format!("**Output:**\n```\n{output}\n```\n"));
    }
    if let Some(line) = exit_code_line {
        parts.push(format!("**Status:** {}", line.trim_matches(|c| c == '[' || c == ']')));
    }
    if let Some(line) = truncated_line {
        parts.push(format!("\n_{}_", line.trim_matches(|c| c == '[' || c == ']')));
    }
    parts.join("\n")
}

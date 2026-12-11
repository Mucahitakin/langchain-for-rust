//! Shrinking the newest tool results of a request the provider refused as too
//! long, Python Deep Agents' `_overflow_clip` with the helpers of
//! `_message_eviction` it uses.

use std::collections::HashMap;

use langchain::agents::AgentUpdate;
use langchain::{ContentBlock, Message, ToolCall, ToolMessage};
use sha2::{Digest, Sha256};

use crate::VirtualPath;
use crate::backends::{Backend, Run, artifacts_path};

/// Python's `_TOO_LARGE_TOOL_MSG`, filled by [`too_large_tool_message`].
const TOO_LARGE_TOOL_MSG: [&str; 3] = [
    "Tool result too large, the result of this tool call ",
    " was saved in the filesystem at this path: ",
    "\n\nYou can read the result from the filesystem by using the read_file tool, but make sure \
     to only read part of the result at a time.\n\nYou can do this by specifying an offset and \
     limit in the read_file tool call. For example, to read the first 100 lines, you can use the \
     read_file tool with offset=0 and limit=100.\n\n",
];

/// Python's `PREVIEW_LINE_CHAR_LIMIT`.
const PREVIEW_LINE_CHAR_LIMIT: usize = 1000;

/// Python's `_VISIBLE_TOOL_CALL_ID_LIMIT`.
const VISIBLE_TOOL_CALL_ID_LIMIT: usize = 32;

/// Python's `_MAX_TOOL_CALL_PATH_COMPONENT_BYTES`.
const MAX_TOOL_CALL_PATH_COMPONENT_BYTES: usize = 128;

/// Python's `_clip_overflow_tail` with `keep=("tokens", 1)`, as the
/// summarization middleware calls it: when the messages end with tool
/// results, each is replaced by a shorter one. A `read_file` result keeps its
/// first 4,000 characters and points at the file it read; any other is
/// written to `<artifacts root>/large_tool_results/<tool call id>` and replaced
/// by a preview.
/// Returns the messages, the replaced results to save in the state, and the
/// state change of the writes. A result whose write failed stays.
pub(crate) async fn clip_overflow_tail(
    messages: &[Message],
    backend: &dyn Backend,
    run: Run<'_>,
) -> (Vec<Message>, Vec<Message>, AgentUpdate) {
    let mut update = AgentUpdate::default();
    let start = messages.iter().rposition(|message| !matches!(message, Message::Tool(_)));
    let start = start.map_or(0, |index| index + 1);
    // With a keep budget of one token, any tool result is large enough.
    if start == messages.len() {
        return (messages.to_vec(), Vec::new(), update);
    }
    let calls: HashMap<&str, &ToolCall> = messages
        .iter()
        .filter_map(|message| match message {
            Message::Ai(reply) => Some(reply.tool_calls()),
            _ => None,
        })
        .flatten()
        .filter(|call| !call.id.is_empty())
        .map(|call| (call.id.as_str(), call))
        .collect();
    let mut clipped = messages[..start].to_vec();
    let mut replacements = Vec::new();
    for message in &messages[start..] {
        let Message::Tool(result) = message else { continue };
        let replacement = match read_file_path(result, &calls) {
            Some(path) => Some(slice_read_file(result, path)),
            None => {
                let text = message_text(result);
                match offload(result, text, backend, run).await {
                    Some((replacement, written)) => {
                        update.merge(written);
                        Some(replacement)
                    }
                    None => None,
                }
            }
        };
        match replacement {
            Some(replacement) => {
                // Without an id it is added to the state like a new message,
                // as Python's fresh `uuid4` makes it.
                let replacement = Message::Tool(replacement);
                clipped.push(replacement.clone());
                replacements.push(replacement);
            }
            None => clipped.push(message.clone()),
        }
    }
    if replacements.is_empty() {
        return (messages.to_vec(), Vec::new(), update);
    }
    (clipped, replacements, update)
}

/// Python's `_read_file_original_path`.
fn read_file_path<'a>(
    result: &ToolMessage,
    calls: &HashMap<&str, &'a ToolCall>,
) -> Option<&'a str> {
    let call =
        calls.get(result.tool_call_id.as_str()).filter(|_| !result.tool_call_id.is_empty())?;
    if call.name != "read_file" {
        return None;
    }
    call.args.get("file_path")?.as_str().filter(|path| !path.is_empty())
}

/// Python's `_slice_read_file_tm`.
fn slice_read_file(result: &ToolMessage, path: &str) -> ToolMessage {
    let content: String = message_text(result).chars().take(4_000).collect();
    let notice = format!(
        "\n\n[Output was truncated due to context window size limits. The full content is at \
         {path}. Use read_file with offset and limit parameters to retrieve specific portions. \
         For example, to read the first 100 lines, call read_file with file_path='{path}', \
         offset=0, limit=100.]"
    );
    ToolMessage {
        content: content + &notice,
        content_blocks: Vec::new(),
        list_content: false,
        ..result.clone()
    }
}

/// Python's `_extract_text_from_message`: the text blocks, one per line.
fn message_text(result: &ToolMessage) -> String {
    if result.content_blocks.is_empty() {
        return result.content.clone();
    }
    let texts: Vec<&str> = result
        .content_blocks
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    texts.join("\n")
}

/// Python's `_offload_tool_message_content`: the result written to a file and
/// the message that replaces it, or `None` if the write failed.
async fn offload(
    result: &ToolMessage,
    text: String,
    backend: &dyn Backend,
    run: Run<'_>,
) -> Option<(ToolMessage, AgentUpdate)> {
    let id = if result.tool_call_id.is_empty() {
        format!("unknown-{:08x}", fastrand::u32(..))
    } else {
        sanitize_tool_call_id(&result.tool_call_id)
    };
    // Python's `large_tool_results_prefix`, below the artifacts root.
    let file_path = format!("{}/{id}", artifacts_path(backend, "large_tool_results"));
    let path = VirtualPath::parse(&file_path).ok()?;
    let replacement = too_large_tool_message(&result.tool_call_id, &file_path, &text);
    let update = backend.write(&path, text, true, run).await.ok()?;
    Some((evicted(result, replacement), update))
}

/// Python's `_build_evicted_content` and `_build_evicted_tool_message`: text
/// content becomes the replacement text; other blocks such as images stay
/// after it.
fn evicted(result: &ToolMessage, replacement: String) -> ToolMessage {
    let media: Vec<ContentBlock> = result
        .content_blocks
        .iter()
        .filter(|block| !matches!(block, ContentBlock::Text { .. }))
        .cloned()
        .collect();
    let content_blocks = if media.is_empty() {
        Vec::new()
    } else {
        std::iter::once(ContentBlock::text(replacement.clone())).chain(media).collect()
    };
    ToolMessage { content: replacement, content_blocks, ..result.clone() }
}

/// Python's `sanitize_tool_call_id`.
fn sanitize_tool_call_id(id: &str) -> String {
    let sanitized = id.replace(['.', '/', '\\'], "_");
    if sanitized.len() > MAX_TOOL_CALL_PATH_COMPONENT_BYTES {
        let digest = Sha256::digest(id.as_bytes());
        let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        return format!("call-{hex}");
    }
    sanitized
}

/// Python's `_render_too_large_tool_msg`.
fn too_large_tool_message(tool_call_id: &str, file_path: &str, content: &str) -> String {
    let visible = if tool_call_id.chars().count() > VISIBLE_TOOL_CALL_ID_LIMIT {
        let head: String = tool_call_id.chars().take(VISIBLE_TOOL_CALL_ID_LIMIT).collect();
        format!("{head}...")
    } else {
        tool_call_id.to_owned()
    };
    let preview = content_preview(content);
    let [start, middle, end] = TOO_LARGE_TOOL_MSG;
    format!(
        "{start}{visible}{middle}{file_path}{end}{}\n\n{}\n",
        preview_note(preview.lines_omitted, preview.lines_clipped),
        preview.text
    )
}

/// Python's `ContentPreview`.
struct Preview {
    text: String,
    lines_omitted: bool,
    lines_clipped: bool,
}

/// Python's `_preview_note` for a `result`.
fn preview_note(lines_omitted: bool, lines_clipped: bool) -> String {
    let mut note = if lines_omitted {
        "Here is a preview showing the head and tail of the result".to_owned()
    } else {
        "Here is a preview of the result".to_owned()
    };
    let mut caveats = Vec::new();
    if lines_omitted {
        caveats.push(
            "lines of the form `... [N lines truncated] ...` indicate omitted lines in the \
             middle of the content"
                .to_owned(),
        );
    }
    if lines_clipped {
        caveats.push(format!(
            "the output contains lines longer than {PREVIEW_LINE_CHAR_LIMIT} characters; this \
             preview shows only their first {PREVIEW_LINE_CHAR_LIMIT} characters"
        ));
    }
    if !caveats.is_empty() {
        note = format!("{note} ({})", caveats.join("; "));
    }
    note + ":"
}

/// Python's `_create_content_preview` with five head and five tail lines.
fn content_preview(content: &str) -> Preview {
    const HEAD: usize = 5;
    const TAIL: usize = 5;
    let lines = python_splitlines(content);
    let clip = |shown: &[&str]| -> (Vec<String>, bool) {
        let clipped = shown.iter().any(|line| line.chars().count() > PREVIEW_LINE_CHAR_LIMIT);
        let lines =
            shown.iter().map(|line| line.chars().take(PREVIEW_LINE_CHAR_LIMIT).collect()).collect();
        (lines, clipped)
    };
    if lines.len() <= HEAD + TAIL {
        let (shown, clipped) = clip(&lines);
        return Preview {
            text: with_line_numbers(&shown, 1),
            lines_omitted: false,
            lines_clipped: clipped,
        };
    }
    let (head, head_clipped) = clip(&lines[..HEAD]);
    let (tail, tail_clipped) = clip(&lines[lines.len() - TAIL..]);
    let omitted = lines.len() - HEAD - TAIL;
    let text = format!(
        "{}\n... [{omitted} lines truncated] ...\n{}",
        with_line_numbers(&head, 1),
        with_line_numbers(&tail, lines.len() - TAIL + 1)
    );
    Preview { text, lines_omitted: true, lines_clipped: head_clipped || tail_clipped }
}

/// Python's `format_content_with_line_numbers` for a list of lines. Preview
/// lines are at most 1,000 characters, below the 5,000 at which Python splits
/// a line into numbered parts.
fn with_line_numbers(lines: &[String], start: usize) -> String {
    let width = lines.len().checked_sub(1).map_or(0, |last| (start + last).to_string().len());
    let rows: Vec<String> = lines
        .iter()
        .enumerate()
        .map(|(index, line)| format!("{:>width$}  {line}", index + start))
        .collect();
    rows.join("\n")
}

/// Python's `str.splitlines()`.
fn python_splitlines(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((index, c)) = chars.next() {
        let end = match c {
            '\r' => {
                if let Some(&(next, '\n')) = chars.peek() {
                    chars.next();
                    next + 1
                } else {
                    index + 1
                }
            }
            '\n' | '\u{0b}' | '\u{0c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}' | '\u{2028}'
            | '\u{2029}' => index + c.len_utf8(),
            _ => continue,
        };
        lines.push(&text[start..index]);
        start = end;
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn previews_look_like_python() {
        let content: String = (1..=12).map(|i| format!("line {i}\n")).collect();
        let message = too_large_tool_message("call_1", "/large_tool_results/call_1", &content);
        let expected = "Tool result too large, the result of this tool call call_1 was saved in \
                        the filesystem at this path: /large_tool_results/call_1\n\nYou can read \
                        the result from the filesystem by using the read_file tool, but make \
                        sure to only read part of the result at a time.\n\nYou can do this by \
                        specifying an offset and limit in the read_file tool call. For example, \
                        to read the first 100 lines, you can use the read_file tool with \
                        offset=0 and limit=100.\n\nHere is a preview showing the head and tail \
                        of the result (lines of the form `... [N lines truncated] ...` indicate \
                        omitted lines in the middle of the content):\n\n1  line 1\n2  line \
                        2\n3  line 3\n4  line 4\n5  line 5\n... [2 lines truncated] ...\n 8  \
                        line 8\n 9  line 9\n10  line 10\n11  line 11\n12  line 12\n";
        // Head and tail are numbered apart, each with its own width, as in
        // Python.
        assert_eq!(message, expected);
        let short = content_preview("a\r\nb\rc");
        assert_eq!(short.text, "1  a\n2  b\n3  c");
        assert!(!short.lines_omitted && !short.lines_clipped);
        let long = content_preview(&"x".repeat(1001));
        assert!(long.lines_clipped && long.text.ends_with(&"x".repeat(1000)));
    }

    #[test]
    fn ids_become_file_names_like_python() {
        assert_eq!(sanitize_tool_call_id("a.b/c\\d"), "a_b_c_d");
        let long = sanitize_tool_call_id(&"x".repeat(129));
        assert!(long.starts_with("call-") && long.len() == 69, "{long}");
        let visible = too_large_tool_message(&"y".repeat(40), "/p", "");
        assert!(visible.contains(&format!("{}... was saved", "y".repeat(32))));
    }
}

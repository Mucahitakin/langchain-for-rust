//! How tool calls look in the transcript: Python's `tool_display.py`
//! (`format_tool_display`) and the output formatters of `ToolCallMessage`
//! in `tui/widgets/messages.py`.

use std::path::Path;

use ratatui::text::{Line, Span};
use serde_json::{Map, Value};

use crate::tui::glyphs::TuiGlyphs;
use crate::tui::text::{char_len, py_repr, py_str, py_truthy, strip_dangerous_unicode, take_chars};
use crate::tui::theme;

/// Python's `MAX_ARG_LENGTH`.
pub const MAX_ARG_LENGTH: usize = 150;
/// Python's `EXECUTE_HEADER_MAX_LENGTH` and `JS_EVAL_HEADER_MAX_LENGTH`.
pub const HEADER_MAX_LENGTH: usize = 120;
/// The SDK's `DEFAULT_EXECUTE_TIMEOUT`.
pub const DEFAULT_EXECUTE_TIMEOUT: i64 = 120;
const HIDDEN_CHAR_MARKER: &str = " [hidden chars removed]";
/// Python's `ToolCallMessage._PREVIEW_LINES`.
pub const PREVIEW_LINES: usize = 6;
/// Python's `ToolCallMessage._PREVIEW_CHARS`.
pub const PREVIEW_CHARS: usize = 400;
const MAX_TODO_CONTENT_LEN: usize = 70;
const MAX_INLINE_ARGS: usize = 3;
const MAX_WEB_CONTENT_LEN: usize = 100;

/// Python's `_TOOLS_WITH_HEADER_INFO`.
pub const TOOLS_WITH_HEADER_INFO: [&str; 15] = [
    "ls",
    "read_file",
    "write_file",
    "edit_file",
    "delete",
    "glob",
    "grep",
    "execute",
    "js_eval",
    "web_search",
    "fetch_url",
    "ask_user",
    "task",
    "write_todos",
    "compact_conversation",
];
/// Python's `_COLLAPSE_OUTPUT_BY_DEFAULT`.
pub const COLLAPSE_OUTPUT_BY_DEFAULT: [&str; 3] = ["read_file", "grep", "glob"];
/// Python's `_ALWAYS_PREVIEW_TOOLS`.
pub const ALWAYS_PREVIEW_TOOLS: [&str; 2] = ["write_todos", "ask_user"];
/// Python's `_TIMED_SUCCESS_TOOLS`.
pub const TIMED_SUCCESS_TOOLS: [&str; 2] = ["execute", "task"];

fn truncate_value(value: &str, max_length: usize, g: &TuiGlyphs) -> String {
    if char_len(value) > max_length {
        format!("{}{}", take_chars(value, max_length), g.ellipsis)
    } else {
        value.to_owned()
    }
}

fn sanitize(value: &str, max_length: usize, g: &TuiGlyphs) -> String {
    let sanitized = strip_dangerous_unicode(value);
    let display = truncate_value(&sanitized, max_length, g);
    if sanitized == value { display } else { format!("{display}{HIDDEN_CHAR_MARKER}") }
}

fn format_timeout(seconds: i64) -> String {
    if seconds < 60 {
        format!("{seconds}s")
    } else if seconds < 3600 && seconds % 60 == 0 {
        format!("{}m", seconds / 60)
    } else if seconds % 3600 == 0 {
        format!("{}h", seconds / 3600)
    } else {
        format!("{seconds}s")
    }
}

fn coerce_timeout(value: Option<&Value>) -> Option<i64> {
    match value? {
        Value::Number(n) => n.as_i64(),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// Python's `Path(path).name`.
pub fn path_name(path: &str) -> String {
    Path::new(path).file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned())
}

/// Python's `abbreviate_path` against the session's working directory.
fn abbreviate_path(path_str: &str, cwd: &Path, max_length: usize) -> String {
    let path = Path::new(path_str);
    if path.components().count() <= 1 {
        return path_str.to_owned();
    }
    if let Ok(rel) = path.strip_prefix(cwd) {
        let rel = rel.to_string_lossy().into_owned();
        if char_len(&rel) < char_len(path_str) && char_len(&rel) <= max_length {
            return rel;
        }
    }
    if char_len(path_str) <= max_length {
        return path_str.to_owned();
    }
    path_name(path_str)
}

fn scope_path(value: Option<&Value>, cwd: &Path) -> String {
    let Some(value) = value.filter(|v| !v.is_null()) else { return String::new() };
    let raw = py_str(value);
    if raw.is_empty() || raw == "/" {
        return String::new();
    }
    let sanitized = strip_dangerous_unicode(&raw);
    let mut display = abbreviate_path(&sanitized, cwd, 60);
    if sanitized != raw {
        display.push_str(HIDDEN_CHAR_MARKER);
    }
    format!(" in {display}")
}

fn path_arg(args: &Map<String, Value>) -> Option<&Value> {
    args.get("file_path")
        .filter(|v| !v.is_null())
        .or_else(|| args.get("path"))
        .filter(|v| !v.is_null())
}

/// Python's `is_skill_read`.
pub fn is_skill_read(name: &str, args: &Map<String, Value>) -> bool {
    name == "read_file"
        && path_arg(args)
            .and_then(Value::as_str)
            .is_some_and(|p| path_name(p).to_lowercase() == "skill.md")
}

/// Python's `format_tool_display`.
pub fn format_tool_display(
    name: &str,
    args: &Map<String, Value>,
    cwd: &Path,
    g: &TuiGlyphs,
) -> String {
    let prefix = g.tool_prefix;
    match name {
        "read_file" | "write_file" | "edit_file" | "delete" => {
            if let Some(value) = path_arg(args) {
                let raw = py_str(value);
                let path_raw = strip_dangerous_unicode(&raw);
                let mut path = abbreviate_path(&path_raw, cwd, 60);
                if path_raw != raw {
                    path.push_str(HIDDEN_CHAR_MARKER);
                }
                if is_skill_read(name, args) {
                    let p = Path::new(&path_raw);
                    let parent = p
                        .parent()
                        .and_then(Path::file_name)
                        .map(|n| n.to_string_lossy().into_owned())
                        .filter(|n| !n.is_empty())
                        .unwrap_or_else(|| path_name(&path_raw));
                    return format!(
                        "{prefix} read_file({path}) [skill: {}]",
                        truncate_value(&parent, MAX_ARG_LENGTH, g)
                    );
                }
                return format!("{prefix} {name}({path})");
            }
        }
        "web_search" => {
            if let Some(q) = args.get("query") {
                return format!("{prefix} {name}(\"{}\")", sanitize(&py_str(q), 100, g));
            }
        }
        "grep" => {
            if let Some(p) = args.get("pattern") {
                let scope = scope_path(args.get("path"), cwd);
                return format!("{prefix} {name}(\"{}\"{scope})", sanitize(&py_str(p), 70, g));
            }
        }
        "execute" => {
            if let Some(c) = args.get("command") {
                let command = sanitize(&py_str(c), HEADER_MAX_LENGTH, g);
                if let Some(timeout) = coerce_timeout(args.get("timeout"))
                    && timeout != DEFAULT_EXECUTE_TIMEOUT
                {
                    return format!(
                        "{prefix} {name}(\"{command}\", timeout={})",
                        format_timeout(timeout)
                    );
                }
                return format!("{prefix} {name}(\"{command}\")");
            }
        }
        "js_eval" => {
            if let Some(code) =
                args.get("code").and_then(Value::as_str).filter(|c| !c.trim().is_empty())
            {
                let non_blank: Vec<&str> = code.lines().filter(|l| !l.trim().is_empty()).collect();
                let first = non_blank.first().map_or("", |l| l.trim());
                let snippet = sanitize(first, HEADER_MAX_LENGTH, g);
                let ellipsis = if non_blank.len() > 1 { g.ellipsis } else { "" };
                return format!("{prefix} {name}(\"{snippet}{ellipsis}\")");
            }
            return format!("{prefix} {name}()");
        }
        "ls" => {
            if let Some(p) = args.get("path").filter(|v| py_truthy(v)) {
                let raw = py_str(p);
                let path_raw = strip_dangerous_unicode(&raw);
                let mut path = abbreviate_path(&path_raw, cwd, 60);
                if path_raw != raw {
                    path.push_str(HIDDEN_CHAR_MARKER);
                }
                return format!("{prefix} {name}({path})");
            }
            return format!("{prefix} {name}()");
        }
        "glob" => {
            if let Some(p) = args.get("pattern") {
                let scope = scope_path(args.get("path"), cwd);
                return format!("{prefix} {name}(\"{}\"{scope})", sanitize(&py_str(p), 80, g));
            }
        }
        "fetch_url" => {
            if let Some(u) = args.get("url") {
                return format!("{prefix} {name}(\"{}\")", sanitize(&py_str(u), 80, g));
            }
        }
        "task" => {
            let agent_type = args.get("subagent_type").map(py_str).unwrap_or_default();
            if !agent_type.is_empty() {
                return format!("{prefix} {name} [{}]", sanitize(&agent_type, 40, g));
            }
            return format!("{prefix} {name}");
        }
        "ask_user" => {
            if let Some(Value::Array(qs)) = args.get("questions") {
                let label = if qs.len() == 1 { "question" } else { "questions" };
                return format!("{prefix} {name}({} {label})", qs.len());
            }
        }
        "compact_conversation" => return format!("{prefix} {name}()"),
        "write_todos" => {
            if let Some(Value::Array(todos)) = args.get("todos") {
                return format!("{prefix} {name}({} items)", todos.len());
            }
        }
        _ => {}
    }
    let args_str = args
        .iter()
        .map(|(k, v)| format!("{}={}", sanitize(k, 30, g), sanitize(&py_str(v), 50, g)))
        .collect::<Vec<_>>()
        .join(", ");
    format!("{prefix} {name}({args_str})")
}

/// The dim `(k='v', ...)` line of tools without header info.
pub fn inline_args(name: &str, args: &Map<String, Value>) -> Option<String> {
    if TOOLS_WITH_HEADER_INFO.contains(&name) || args.is_empty() {
        return None;
    }
    let mut text = args
        .iter()
        .take(MAX_INLINE_ARGS)
        .map(|(k, v)| format!("{k}={}", py_repr(v)))
        .collect::<Vec<_>>()
        .join(", ");
    if args.len() > MAX_INLINE_ARGS {
        text.push_str(", ...");
    }
    Some(format!("({text})"))
}

/// Parses a Python literal (`ast.literal_eval` of lists, tuples, dicts,
/// strings, numbers, `True`/`False`/`None`) into JSON.
pub fn py_literal(text: &str) -> Option<Value> {
    let chars: Vec<char> = text.chars().collect();
    let mut pos = 0;
    let value = parse_literal(&chars, &mut pos)?;
    skip_ws(&chars, &mut pos);
    (pos == chars.len()).then_some(value)
}

fn skip_ws(c: &[char], pos: &mut usize) {
    while *pos < c.len() && c[*pos].is_whitespace() {
        *pos += 1;
    }
}

fn parse_sequence(c: &[char], pos: &mut usize, close: char) -> Option<Value> {
    *pos += 1;
    let mut items = Vec::new();
    loop {
        skip_ws(c, pos);
        if c.get(*pos) == Some(&close) {
            *pos += 1;
            return Some(Value::Array(items));
        }
        items.push(parse_literal(c, pos)?);
        skip_ws(c, pos);
        match *c.get(*pos)? {
            ',' => *pos += 1,
            x if x == close => {}
            _ => return None,
        }
    }
}

fn parse_dict(c: &[char], pos: &mut usize) -> Option<Value> {
    *pos += 1;
    let mut map = Map::new();
    loop {
        skip_ws(c, pos);
        if c.get(*pos) == Some(&'}') {
            *pos += 1;
            return Some(Value::Object(map));
        }
        let key = parse_literal(c, pos)?;
        skip_ws(c, pos);
        if c.get(*pos) != Some(&':') {
            return None;
        }
        *pos += 1;
        let value = parse_literal(c, pos)?;
        map.insert(py_str(&key), value);
        skip_ws(c, pos);
        match *c.get(*pos)? {
            ',' => *pos += 1,
            '}' => {}
            _ => return None,
        }
    }
}

fn parse_string(c: &[char], pos: &mut usize, quote: char) -> Option<Value> {
    *pos += 1;
    let mut out = String::new();
    while let Some(&ch) = c.get(*pos) {
        *pos += 1;
        if ch == quote {
            return Some(Value::String(out));
        }
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        let esc = *c.get(*pos)?;
        *pos += 1;
        match esc {
            'n' => out.push('\n'),
            't' => out.push('\t'),
            'r' => out.push('\r'),
            '\\' => out.push('\\'),
            '\'' => out.push('\''),
            '"' => out.push('"'),
            'x' | 'u' | 'U' => {
                let n = match esc {
                    'x' => 2,
                    'u' => 4,
                    _ => 8,
                };
                let hex: String = c.get(*pos..*pos + n)?.iter().collect();
                *pos += n;
                out.push(char::from_u32(u32::from_str_radix(&hex, 16).ok()?)?);
            }
            other => {
                out.push('\\');
                out.push(other);
            }
        }
    }
    None
}

fn parse_literal(c: &[char], pos: &mut usize) -> Option<Value> {
    skip_ws(c, pos);
    match *c.get(*pos)? {
        '[' => parse_sequence(c, pos, ']'),
        '(' => parse_sequence(c, pos, ')'),
        '{' => parse_dict(c, pos),
        q @ ('\'' | '"') => parse_string(c, pos, q),
        _ => {
            let start = *pos;
            while *pos < c.len() && (c[*pos].is_alphanumeric() || "-+._".contains(c[*pos])) {
                *pos += 1;
            }
            let word: String = c[start..*pos].iter().collect();
            match word.as_str() {
                "True" => Some(Value::Bool(true)),
                "False" => Some(Value::Bool(false)),
                "None" => Some(Value::Null),
                _ => match word.parse::<i64>() {
                    Ok(i) => Some(Value::from(i)),
                    Err(_) => word
                        .parse::<f64>()
                        .ok()
                        .and_then(serde_json::Number::from_f64)
                        .map(Value::Number),
                },
            }
        }
    }
}

/// Formatted tool output, Python's `FormattedOutput`.
#[derive(Debug, Clone, Default)]
pub struct Formatted {
    /// The lines.
    pub lines: Vec<Line<'static>>,
    /// What was left out, e.g. `3 more lines`.
    pub truncation: Option<String>,
}

impl Formatted {
    fn plain(text: &str) -> Self {
        Self {
            lines: text.split('\n').map(|l| Line::from(l.to_owned())).collect(),
            truncation: None,
        }
    }

    fn of(lines: Vec<String>, truncation: Option<String>) -> Self {
        Self { lines: lines.into_iter().map(Line::from).collect(), truncation }
    }

    /// The output has visible text.
    pub fn has_text(&self) -> bool {
        self.lines.iter().any(|l| !crate::tui::text::line_text(l).trim().is_empty())
    }
}

/// Python's `_parse_todo_items`.
pub fn parse_todo_items(output: &str) -> Option<Vec<Value>> {
    let flat = output.replace('\n', " ");
    if let (Some(start), Some(end)) = (flat.find("[{"), flat.rfind("}]"))
        && end > start
    {
        return match py_literal(&flat[start..end + 2]) {
            Some(Value::Array(items)) => Some(items),
            _ => None,
        };
    }
    match py_literal(output) {
        Some(Value::Array(items)) => Some(items),
        _ => None,
    }
}

fn todo_text(item: &Value) -> String {
    match item {
        Value::Object(map) => map.get("content").map_or_else(|| py_repr(item), py_str),
        other => py_str(other),
    }
}

/// Python's `_format_todos_output` of parsed items.
pub fn format_todos(items: &[Value], is_preview: bool, g: &TuiGlyphs) -> Formatted {
    if items.is_empty() {
        return Formatted { lines: vec![Line::styled("No todos", theme::dim())], truncation: None };
    }
    let status = |i: &Value| i.get("status").and_then(Value::as_str).map(str::to_owned);
    let completed = items.iter().filter(|i| status(i).as_deref() == Some("completed")).count();
    let active = items.iter().filter(|i| status(i).as_deref() == Some("in_progress")).count();
    let pending = items.len() - completed - active;
    let mut stats: Vec<Span<'static>> = Vec::new();
    let mut push = |text: String, style| {
        if !stats.is_empty() {
            stats.push(Span::styled(" | ", theme::dim()));
        }
        stats.push(Span::styled(text, style));
    };
    if active > 0 {
        push(format!("{active} active"), theme::fg(theme::warning()));
    }
    if pending > 0 {
        push(format!("{pending} pending"), theme::dim());
    }
    if completed > 0 {
        push(format!("{completed} done"), theme::fg(theme::success()));
    }
    let mut lines = vec![Line::from(stats), Line::from("")];
    let max_items = if is_preview { 4 } else { items.len() };
    for item in items.iter().take(max_items) {
        let mut text = todo_text(item);
        if is_preview && char_len(&text) > MAX_TODO_CONTENT_LEN {
            text = format!("{}...", take_chars(&text, MAX_TODO_CONTENT_LEN - 3));
        }
        let st = if item.is_object() {
            status(item).unwrap_or_else(|| "pending".into())
        } else {
            "pending".into()
        };
        let line = match st.as_str() {
            "completed" => Line::from(vec![
                Span::styled(format!("{} done   ", g.checkmark), theme::fg(theme::success())),
                Span::styled(text, theme::dim()),
            ]),
            "in_progress" => Line::from(vec![
                Span::styled(format!("{} active ", g.circle_filled), theme::fg(theme::warning())),
                Span::raw(text),
            ]),
            _ => Line::from(vec![
                Span::styled(format!("{} todo   ", g.circle_empty), theme::dim()),
                Span::raw(text),
            ]),
        };
        lines.push(line);
    }
    let mut truncation = None;
    if is_preview {
        let hidden = items.len().saturating_sub(max_items);
        if hidden > 0 {
            truncation = Some(format!("{hidden} more"));
        } else if items
            .iter()
            .take(max_items)
            .any(|i| char_len(&todo_text(i)) > MAX_TODO_CONTENT_LEN)
        {
            truncation = Some("full todo text".into());
        }
    }
    Formatted { lines, truncation }
}

/// Python's `_truncate_to_budget`.
fn truncate_to_budget(
    lines: &[String],
    max_lines: usize,
    budget: Option<usize>,
) -> (Vec<String>, usize, bool) {
    let mut shown: Vec<String> = Vec::new();
    let mut used = 0;
    let mut truncated = false;
    for line in lines.iter().take(max_lines) {
        let mut display = line.clone();
        if let Some(budget) = budget {
            let sep = usize::from(!shown.is_empty());
            let remaining = budget.saturating_sub(used + sep);
            if remaining == 0 {
                truncated = true;
                break;
            }
            if char_len(line) > remaining {
                display = take_chars(line, remaining);
                truncated = true;
            }
            used += sep + char_len(&display);
        }
        shown.push(display);
        if truncated {
            break;
        }
    }
    (shown, used, truncated)
}

/// Python's `_build_truncation_hint` with the output's facts.
struct Budgeted<'a> {
    output: &'a str,
    lines: &'a [String],
    trailing: bool,
    max_lines: usize,
    is_preview: bool,
    unit: &'a str,
}

impl Budgeted<'_> {
    fn run(&self) -> Formatted {
        let budget = self.is_preview.then_some(PREVIEW_CHARS);
        let (shown, used, char_truncated) = truncate_to_budget(self.lines, self.max_lines, budget);
        let mut hint = None;
        if self.is_preview {
            if self.lines.len() > shown.len() {
                hint = Some(format!("{} more {}", self.lines.len() - shown.len(), self.unit));
            } else if char_truncated {
                let effective = char_len(self.output) - usize::from(self.trailing);
                hint = Some(format!("{} more chars", effective.saturating_sub(used)));
            }
        }
        Formatted::of(shown, hint)
    }
}

fn parse_gutter(line: &str) -> Option<(String, String)> {
    let trimmed = line.trim_start_matches(' ');
    let end = trimmed.find(|c: char| !(c.is_ascii_digit() || c == '.')).unwrap_or(trimmed.len());
    let marker = &trimmed[..end];
    let valid = !marker.is_empty()
        && marker.split('.').count() <= 2
        && marker
            .split('.')
            .all(|part| !part.is_empty() && part.chars().all(|c| c.is_ascii_digit()));
    if !valid {
        return None;
    }
    let rest = &trimmed[end..];
    let source = rest.strip_prefix('\t').or_else(|| rest.strip_prefix("  "))?;
    Some((marker.to_owned(), source.to_owned()))
}

/// Python's `_compact_line_gutter` of `read_file` output.
fn compact_line_gutter(output: &str) -> String {
    let lines: Vec<&str> = output.split('\n').collect();
    for (index, line) in lines.iter().take(4).enumerate() {
        if let Some(rest) = line.strip_prefix("@@ lines ")
            && line.ends_with(" @@")
            && let Some((start, _)) = rest.split_once('-')
            && let Ok(start) = start.parse::<usize>()
        {
            let source = &lines[index + 1..];
            let width =
                if source.is_empty() { 0 } else { (start + source.len() - 1).to_string().len() };
            let mut out: Vec<String> = lines[..index].iter().map(|s| (*s).to_owned()).collect();
            out.extend(
                source.iter().enumerate().map(|(o, l)| format!("{:>width$}  {l}", start + o)),
            );
            return out.join("\n");
        }
    }
    let parsed: Vec<Option<(String, String)>> = lines.iter().map(|l| parse_gutter(l)).collect();
    let width = parsed.iter().flatten().map(|(m, _)| m.len()).max().unwrap_or(0);
    if width == 0 {
        return output.to_owned();
    }
    lines
        .iter()
        .zip(parsed)
        .map(|(line, row)| match row {
            Some((m, s)) => format!("{m:>width$}  {s}"),
            None => (*line).to_owned(),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn lines_output(lines: &[String], is_preview: bool) -> Formatted {
    let max = if is_preview { 4 } else { lines.len() };
    Formatted::of(
        lines.iter().take(max).cloned().collect(),
        (is_preview && lines.len() > max).then(|| format!("{} more lines", lines.len() - max)),
    )
}

fn split_trailing(output: &str) -> (Vec<String>, bool) {
    let mut lines: Vec<String> = output.split('\n').map(str::to_owned).collect();
    let trailing = lines.last().is_some_and(String::is_empty);
    if trailing {
        lines.pop();
    }
    (lines, trailing)
}

fn split_lines(text: &str) -> Vec<String> {
    text.split('\n').map(str::to_owned).collect()
}

/// What a tool row needs to format its output.
pub struct OutputContext<'a> {
    /// Tool name.
    pub tool: &'a str,
    /// Tool arguments.
    pub args: &'a Map<String, Value>,
    /// Row status is `success`.
    pub success: bool,
    /// Working directory.
    pub cwd: &'a Path,
    /// Glyphs.
    pub glyphs: &'a TuiGlyphs,
}

/// Python's `ToolCallMessage._format_output`.
pub fn format_output(ctx: &OutputContext<'_>, output: &str, is_preview: bool) -> Formatted {
    let output = output.trim_end().trim_start_matches('\n');
    if output.is_empty() {
        return Formatted::default();
    }
    match ctx.tool {
        "write_todos" => match parse_todo_items(output) {
            Some(items) => format_todos(&items, is_preview, ctx.glyphs),
            // The SDK's `write_todos` answers with a fixed sentence; the
            // items then come from the call's arguments.
            None => match ctx.args.get("todos") {
                Some(Value::Array(items)) => format_todos(items, is_preview, ctx.glyphs),
                _ => Formatted::plain(output),
            },
        },
        "ls" => format_ls(output, is_preview),
        "read_file" | "write_file" | "edit_file" => {
            if ctx.tool == "edit_file" && ctx.success && is_preview {
                return Formatted::default();
            }
            let compact = compact_line_gutter(output);
            let (lines, trailing) = split_trailing(&compact);
            let max_lines = if is_preview { 4 } else { lines.len() };
            Budgeted {
                output: &compact,
                lines: &lines,
                trailing,
                max_lines,
                is_preview,
                unit: "lines",
            }
            .run()
        }
        "grep" | "glob" => {
            let (lines, unit): (Vec<String>, &str) = match py_literal(output.trim()) {
                Some(Value::Array(items)) => (
                    items
                        .iter()
                        .map(|i| {
                            let s = py_str(i);
                            match Path::new(&s).strip_prefix(ctx.cwd) {
                                Ok(rel) => rel.to_string_lossy().into_owned(),
                                Err(_) => path_name(&s),
                            }
                        })
                        .collect(),
                    "files",
                ),
                _ => (
                    output
                        .split('\n')
                        .map(str::trim)
                        .filter(|l| !l.is_empty())
                        .map(str::to_owned)
                        .collect(),
                    "lines",
                ),
            };
            let joined = lines.join("\n");
            let max_lines = if is_preview { 5 } else { lines.len() };
            Budgeted {
                output: &joined,
                lines: &lines,
                trailing: false,
                max_lines,
                is_preview,
                unit,
            }
            .run()
        }
        "execute" => {
            let (lines, trailing) = split_trailing(output);
            let max_lines = if is_preview { 4 } else { lines.len() };
            let mut f =
                Budgeted { output, lines: &lines, trailing, max_lines, is_preview, unit: "lines" }
                    .run();
            if let Some(first) = f.lines.first_mut()
                && crate::tui::text::line_text(first).starts_with("$ ")
            {
                *first = first.clone().style(theme::dim());
            }
            f
        }
        "web_search" | "fetch_url" => {
            let data = if output.trim().starts_with('{') {
                serde_json::from_str::<Value>(output).ok()
            } else {
                py_literal(output)
            };
            match data {
                Some(Value::Object(map)) => format_web_dict(&map, is_preview),
                _ => lines_output(&split_lines(output), is_preview),
            }
        }
        "task" => lines_output(&split_lines(output), is_preview),
        _ => {
            if is_preview {
                let lines = split_lines(output);
                if lines.len() > 4 {
                    return lines_output(&lines, true);
                }
                if char_len(output) > 300 {
                    return Formatted::of(
                        split_lines(&take_chars(output, 300)),
                        Some(format!("{} more chars", char_len(output) - 300)),
                    );
                }
            }
            Formatted::plain(output)
        }
    }
}

fn format_ls(output: &str, is_preview: bool) -> Formatted {
    let Some(Value::Array(items)) = py_literal(output) else { return Formatted::plain(output) };
    let max = if is_preview { 5 } else { items.len() };
    let lines = items
        .iter()
        .take(max)
        .map(|item| {
            let s = py_str(item);
            let name = path_name(&s);
            let ext = Path::new(&s).extension().map(|e| e.to_string_lossy().into_owned());
            match ext.as_deref() {
                None => Line::styled(format!("{name}/"), theme::fg(theme::primary())),
                Some("py" | "pyx") => Line::styled(name, theme::fg(theme::warning())),
                Some("json" | "yaml" | "yml" | "toml") => {
                    Line::styled(name, theme::fg(theme::success()))
                }
                Some(_) => Line::from(name),
            }
        })
        .collect();
    Formatted {
        lines,
        truncation: (is_preview && items.len() > max)
            .then(|| format!("{} more", items.len() - max)),
    }
}

fn format_web_dict(data: &Map<String, Value>, is_preview: bool) -> Formatted {
    if let Some(results) = data.get("results") {
        let results = results.as_array().cloned().unwrap_or_default();
        if results.is_empty() {
            return Formatted {
                lines: vec![Line::styled("No results", theme::dim())],
                truncation: None,
            };
        }
        let max = if is_preview { 3 } else { results.len() };
        let mut lines = Vec::new();
        for r in results.iter().take(max) {
            let title = r.get("title").map(py_str).unwrap_or_default();
            let url = r.get("url").map(py_str).unwrap_or_default();
            lines.push(Line::styled(format!("  {title}"), theme::bold()));
            lines.push(Line::styled(format!("  {url}"), theme::dim()));
        }
        let truncation = (is_preview && results.len() > max)
            .then(|| format!("{} more results", results.len() - max));
        return Formatted { lines, truncation };
    }
    if let Some(md) = data.get("markdown_content") {
        return lines_output(&split_lines(&py_str(md)), is_preview);
    }
    let max = if is_preview { 3 } else { data.len() };
    let lines = data
        .iter()
        .take(max)
        .map(|(k, v)| {
            let mut s = py_str(v);
            if is_preview && char_len(&s) > MAX_WEB_CONTENT_LEN {
                s = format!("{}...", take_chars(&s, MAX_WEB_CONTENT_LEN));
            }
            format!("  {k}: {s}")
        })
        .collect();
    Formatted::of(
        lines,
        (is_preview && data.len() > max).then(|| format!("{} more", data.len() - max)),
    )
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;
    use crate::tui::glyphs::UNICODE;

    fn args(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn headers_like_python() {
        let cwd = Path::new("/work");
        let g = UNICODE;
        let show = |name: &str, v: Value| format_tool_display(name, &args(v), cwd, &g);
        assert_eq!(
            show("read_file", json!({"file_path": "/work/src/a.rs"})),
            "⏺ read_file(src/a.rs)"
        );
        assert_eq!(
            show("execute", json!({"command": "ls", "timeout": 300})),
            "⏺ execute(\"ls\", timeout=5m)"
        );
        assert_eq!(show("execute", json!({"command": "ls"})), "⏺ execute(\"ls\")");
        assert_eq!(show("grep", json!({"pattern": "x", "path": "/"})), "⏺ grep(\"x\")");
        assert_eq!(show("ls", json!({})), "⏺ ls()");
        assert_eq!(show("task", json!({"subagent_type": "general"})), "⏺ task [general]");
        assert_eq!(show("write_todos", json!({"todos": [1, 2]})), "⏺ write_todos(2 items)");
        assert_eq!(show("my_tool", json!({"a": 1, "b": "x"})), "⏺ my_tool(a=1, b=x)");
        assert_eq!(
            show("web_search", json!({"query": "a\u{200B}b"})),
            "⏺ web_search(\"ab [hidden chars removed]\")"
        );
        assert_eq!(
            inline_args("my_tool", &args(json!({"a": "x", "b": true}))).unwrap(),
            "(a='x', b=True)"
        );
    }

    #[test]
    fn todos_from_python_output() {
        let items = parse_todo_items(
            "Updated todo list to [{'content': 'a', 'status': 'completed'}, {'content': 'b', 'status': 'in_progress'}]",
        )
        .unwrap();
        let f = format_todos(&items, true, &UNICODE);
        let texts: Vec<String> = f.lines.iter().map(crate::tui::text::line_text).collect();
        assert_eq!(texts, vec!["1 active | 1 done", "", "✓ done   a", "● active b"]);
    }

    #[test]
    fn generic_preview_truncates() {
        let empty = Map::new();
        let ctx = OutputContext {
            tool: "x",
            args: &empty,
            success: true,
            cwd: Path::new("/"),
            glyphs: &UNICODE,
        };
        let f = format_output(&ctx, "1\n2\n3\n4\n5\n6", true);
        assert_eq!(f.lines.len(), 4);
        assert_eq!(f.truncation.as_deref(), Some("2 more lines"));
    }

    #[test]
    fn read_file_gutter_compacts() {
        assert_eq!(compact_line_gutter("     1\tfoo\n     2\tbar"), "1  foo\n2  bar");
    }
}

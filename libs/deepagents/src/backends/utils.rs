//! Helpers shared by backends and the file tools, Python's
//! `deepagents.backends.utils`.

use std::fmt::Write as _;

use super::protocol::{FileData, FileInfo, GrepMatch, GrepOptions, GrepResult, ReadResult};

/// Python's `EMPTY_CONTENT_WARNING`.
pub const EMPTY_CONTENT_WARNING: &str = "System reminder: File exists but has empty contents";
/// Python's `EMPTY_OLD_STRING_ERROR`.
pub const EMPTY_OLD_STRING_ERROR: &str =
    "Error: old_string cannot be empty. Provide the exact text to replace.";
/// Python's `MAX_VIDEO_INPUT_BYTES`.
pub const MAX_VIDEO_INPUT_BYTES: u64 = 1024 * 1024 * 1024;
/// Python's `MAX_LINE_LENGTH`.
pub const MAX_LINE_LENGTH: usize = 5000;
/// Python's `TOOL_RESULT_TOKEN_LIMIT`.
pub const TOOL_RESULT_TOKEN_LIMIT: usize = 20000;
/// Python's `TRUNCATION_GUIDANCE`.
pub const TRUNCATION_GUIDANCE: &str =
    "... [results truncated, try being more specific with your parameters]";
/// Most patterns one brace expansion may give, wcmatch's default limit.
const MAX_BRACE_EXPANSIONS: usize = 1000;

/// How a file is classified by its extension, Python's `FileType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileType {
    /// Text, read by lines.
    Text,
    /// An image.
    Image,
    /// Audio.
    Audio,
    /// Video.
    Video,
    /// Another binary file, such as a PDF or a presentation.
    File,
}

impl FileType {
    /// Python's name of the type, also the type of the content block.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Video => "video",
            Self::File => "file",
        }
    }
}

/// The extension with its dot, in lower case, as Python's
/// `PurePosixPath(path).suffix.lower()`.
pub(crate) fn suffix(path: &str) -> String {
    let name = path.rsplit('/').next().unwrap_or(path);
    let trimmed = name.trim_start_matches('.');
    match trimmed.rfind('.') {
        Some(dot) if dot + 1 < trimmed.len() => trimmed[dot..].to_lowercase(),
        _ => String::new(),
    }
}

/// Python's `_get_file_type`, from `_EXTENSION_TO_FILE_TYPE`.
pub fn get_file_type(path: &str) -> FileType {
    match suffix(path).as_str() {
        ".png" | ".jpeg" | ".jpg" | ".webp" | ".gif" | ".heic" | ".heif" => FileType::Image,
        ".mp4" | ".mpeg" | ".mov" | ".avi" | ".flv" | ".mpg" | ".webm" | ".wmv" | ".3gpp" => {
            FileType::Video
        }
        ".wav" | ".mp3" | ".aiff" | ".aac" | ".ogg" | ".flac" => FileType::Audio,
        ".pdf" | ".ppt" | ".pptx" => FileType::File,
        _ => FileType::Text,
    }
}

/// Python's `_VIDEO_EXTRA_EXTENSIONS`.
pub(crate) fn is_extra_video(path: &str) -> bool {
    suffix(path) == ".mkv"
}

/// Python's `_get_backend_read_file_type`: `.mkv` counts as video, so that
/// backends read it as binary.
pub fn get_backend_read_file_type(path: &str) -> FileType {
    if is_extra_video(path) { FileType::Video } else { get_file_type(path) }
}

/// Python's `mimetypes.guess_type("file" + suffix)[0]` for the extensions
/// `read_file` sends as content blocks, or `None`.
pub(crate) fn guess_mime_type(path: &str) -> Option<&'static str> {
    Some(match suffix(path).as_str() {
        ".png" => "image/png",
        ".jpg" | ".jpeg" => "image/jpeg",
        ".gif" => "image/gif",
        ".webp" => "image/webp",
        ".heic" => "image/heic",
        ".heif" => "image/heif",
        ".mp4" => "video/mp4",
        ".mpeg" | ".mpg" => "video/mpeg",
        ".mov" => "video/quicktime",
        ".avi" => "video/x-msvideo",
        ".flv" => "video/x-flv",
        ".webm" => "video/webm",
        ".wmv" => "video/x-ms-wmv",
        ".3gpp" => "video/3gpp",
        ".mkv" => "video/x-matroska",
        ".wav" => "audio/x-wav",
        ".mp3" => "audio/mpeg",
        ".aiff" => "audio/x-aiff",
        ".aac" => "audio/aac",
        ".ogg" => "audio/ogg",
        ".flac" => "audio/flac",
        ".pdf" => "application/pdf",
        ".ppt" => "application/vnd.ms-powerpoint",
        ".pptx" => "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ".json" => "application/json",
        ".zip" => "application/zip",
        ".txt" => "text/plain",
        ".csv" => "text/csv",
        ".html" | ".htm" => "text/html",
        ".xml" => "text/xml",
        ".bin" => "application/octet-stream",
        _ => return None,
    })
}

/// Python's `datetime.now(UTC).isoformat()`.
pub(crate) fn now_iso() -> String {
    let now = chrono::Utc::now();
    iso(now.naive_utc(), "+00:00")
}

/// Python's `datetime.isoformat()`: microseconds only when not zero.
pub(crate) fn iso(time: chrono::NaiveDateTime, offset: &str) -> String {
    use chrono::Timelike;
    let micros = time.nanosecond() / 1000;
    let base = time.format("%Y-%m-%dT%H:%M:%S");
    if micros == 0 { format!("{base}{offset}") } else { format!("{base}.{micros:06}{offset}") }
}

/// Python's `datetime.fromtimestamp(st_mtime).isoformat()`, in local time.
pub(crate) fn local_iso(time: std::time::SystemTime) -> String {
    let local: chrono::DateTime<chrono::Local> = time.into();
    iso(local.naive_local(), "")
}

/// Python's `_encodable_text`. Rust strings are always valid UTF-8.
fn encodable_text(content: String) -> String {
    content
}

/// Python's `create_file_data`.
pub fn create_file_data(content: String, created_at: Option<String>, encoding: &str) -> FileData {
    let now = now_iso();
    let content = if encoding == "utf-8" { encodable_text(content) } else { content };
    FileData {
        content,
        encoding: encoding.to_owned(),
        created_at: Some(created_at.unwrap_or_else(|| now.clone())),
        modified_at: Some(now),
    }
}

/// Python's `update_file_data`: new content, the creation time kept.
pub fn update_file_data(file_data: &FileData, content: String) -> FileData {
    FileData {
        content: if file_data.encoding == "utf-8" { encodable_text(content) } else { content },
        encoding: file_data.encoding.clone(),
        created_at: file_data.created_at.clone(),
        modified_at: Some(now_iso()),
    }
}

/// Python's `_copy_file_data_with_content`: times carried over unchanged.
pub(crate) fn copy_with_content(file_data: &FileData, content: String) -> FileData {
    FileData { content, ..file_data.clone() }
}

/// Python's `check_empty_content`.
pub fn check_empty_content(content: &str) -> Option<&'static str> {
    is_blank(content).then_some(EMPTY_CONTENT_WARNING)
}

/// Python's `not content or content.strip() == ""`.
pub(crate) fn is_blank(content: &str) -> bool {
    content.chars().all(is_py_whitespace)
}

/// Python's `str.isspace` for one character.
fn is_py_whitespace(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

/// Python's `normalize_read_bounds`: both bounds floored at zero.
pub fn normalize_read_bounds(offset: i64, limit: i64) -> (usize, usize) {
    let floor = |n: i64| usize::try_from(n.max(0)).unwrap_or(usize::MAX);
    (floor(offset), floor(limit))
}

/// Python's `str.splitlines(keepends=True)`.
pub(crate) fn split_lines_keep_ends(content: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = content.char_indices().peekable();
    while let Some((index, c)) = chars.next() {
        let end = match c {
            '\r' => match chars.peek() {
                Some((_, '\n')) => {
                    chars.next();
                    index + 2
                }
                _ => index + 1,
            },
            '\n' | '\u{0b}' | '\u{0c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}' | '\u{2028}'
            | '\u{2029}' => index + c.len_utf8(),
            _ => continue,
        };
        lines.push(&content[start..end]);
        start = end;
    }
    if start < content.len() {
        lines.push(&content[start..]);
    }
    lines
}

/// Python's `slice_read_response`: the requested lines without line
/// numbers, and where they are in the file.
pub fn slice_read_response(file_data: &FileData, offset: i64, limit: i64) -> ReadResult {
    let content = &file_data.content;
    let (offset, limit) = normalize_read_bounds(offset, limit);
    if is_blank(content) {
        return ReadResult::data(copy_with_content(file_data, content.clone()));
    }
    if limit == 0 {
        return ReadResult {
            file_data: Some(copy_with_content(file_data, String::new())),
            no_lines_requested: true,
            ..ReadResult::default()
        };
    }
    let lines = split_lines_keep_ends(content);
    let total = lines.len();
    if offset >= total {
        return ReadResult::error(format!(
            "Line offset {offset} exceeds file length ({total} lines)"
        ));
    }
    let end = offset.saturating_add(limit).min(total);
    let sliced = lines[offset..end].concat().replace("\r\n", "\n").replace('\r', "\n");
    ReadResult {
        error: None,
        file_data: Some(copy_with_content(file_data, sliced)),
        total_lines: Some(total),
        start_line: Some(offset + 1),
        end_line: Some(end),
        next_offset: (end < total).then_some(end),
        no_lines_requested: false,
    }
}

/// Python's `perform_string_replacement`: the new content and the number of
/// replacements, or the error text for the model.
pub fn perform_string_replacement(
    content: &str,
    old: &str,
    new: &str,
    replace_all: bool,
) -> Result<(String, usize), String> {
    if old.is_empty() {
        return Err(EMPTY_OLD_STRING_ERROR.to_owned());
    }
    let occurrences = content.matches(old).count();
    if occurrences == 0 {
        if let Some(stripped) = old.strip_suffix('\n')
            && old.chars().count() > 1
            && content.ends_with(stripped)
        {
            let count = content.matches(stripped).count();
            if count == 1 {
                return Err("Error: old_string ends with a newline, but the file does not end \
                            with a newline. Retry with the trailing newline removed from \
                            old_string (and from new_string if it also ends with a newline)."
                    .to_owned());
            }
            return Err(format!(
                "Error: old_string ends with a newline, but the file does not end with a \
                 newline. With the trailing newline removed, old_string would appear {count} \
                 times in the file. Retry with the trailing newline removed and add surrounding \
                 context so the match is unique."
            ));
        }
        return Err(format!("Error: String not found in file: '{old}'"));
    }
    if occurrences > 1 && !replace_all {
        return Err(format!(
            "Error: String '{old}' appears {occurrences} times in file. Use replace_all=True to \
             replace all instances, or provide a more specific string with surrounding context."
        ));
    }
    Ok((content.replace(old, new), occurrences))
}

/// Python's `repr` of a string.
pub(crate) fn py_str_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c if (0x80..0xa0).contains(&(c as u32)) => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python's `str(list_of_strings)`.
pub(crate) fn py_str_list(items: &[String]) -> String {
    let parts: Vec<String> = items.iter().map(|item| py_str_repr(item)).collect();
    format!("[{}]", parts.join(", "))
}

/// Python's `truncate_if_too_long` for a list of strings shown with `str()`.
pub fn truncate_list_if_too_long(result: Vec<String>) -> Vec<String> {
    let limit = TOOL_RESULT_TOKEN_LIMIT * 4;
    let budget = limit.saturating_sub(py_str_repr(TRUNCATION_GUIDANCE).chars().count() + 2);
    let mut used = 0;
    for (kept, item) in result.iter().enumerate() {
        used += py_str_repr(item).chars().count() + 2;
        if used > budget {
            let mut truncated = result[..kept].to_vec();
            truncated.push(TRUNCATION_GUIDANCE.to_owned());
            return truncated;
        }
    }
    result
}

/// Python's `truncate_if_too_long` for text.
pub fn truncate_if_too_long(result: &str) -> String {
    let limit = TOOL_RESULT_TOKEN_LIMIT * 4;
    if result.chars().count() > limit {
        let keep = limit - TRUNCATION_GUIDANCE.chars().count() - 1;
        let head: String = result.chars().take(keep).collect();
        return format!("{head}\n{TRUNCATION_GUIDANCE}");
    }
    result.to_owned()
}

/// Python's `format_content_with_line_numbers`: a gutter of right-aligned
/// line numbers, two spaces, and the line; long lines are split into rows
/// numbered `5.1`, `5.2`, ...
pub fn format_content_with_line_numbers(content: &str, start_line: usize) -> String {
    let mut lines: Vec<&str> = content.split('\n').collect();
    if lines.last() == Some(&"") {
        lines.pop();
    }
    let mut rows = Vec::new();
    let mut width = 0;
    for (i, line) in lines.iter().enumerate() {
        let number = i + start_line;
        let chars: Vec<char> = line.chars().collect();
        let chunks: Vec<String> = if chars.is_empty() {
            vec![String::new()]
        } else {
            chars.chunks(MAX_LINE_LENGTH).map(|chunk| chunk.iter().collect()).collect()
        };
        for (index, chunk) in chunks.into_iter().enumerate() {
            let marker = if index == 0 { number.to_string() } else { format!("{number}.{index}") };
            width = width.max(marker.len());
            rows.push((marker, chunk));
        }
    }
    rows.iter()
        .map(|(marker, line)| format!("{marker:>width$}  {line}"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Splits content into rows as `_format_source_block` does for a string.
pub(crate) fn source_rows(content: &str) -> Vec<String> {
    let mut rows: Vec<String> = content.split('\n').map(str::to_owned).collect();
    if rows.last().is_some_and(String::is_empty) {
        rows.pop();
    }
    rows
}

/// Python's `validate_path`: the path normalized, or why it is refused.
pub fn validate_path(path: &str) -> Result<String, String> {
    let posix = path.replace('\\', "/");
    if posix.split('/').any(|part| part == "..") || path.starts_with('~') {
        return Err(format!("Path traversal not allowed: {path}"));
    }
    let bytes = path.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(format!(
            "Windows absolute paths are not supported: {path}. Please use virtual paths \
             starting with / (e.g., /workspace/file.txt)"
        ));
    }
    Ok(normpath(&posix))
}

/// Python's `os.path.normpath` on POSIX, with a leading `/` added.
fn normpath(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split('/') {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            part => parts.push(part),
        }
    }
    format!("/{}", parts.join("/"))
}

/// Python's `_normalize_path`.
pub(crate) fn normalize_path(path: Option<&str>) -> Result<String, String> {
    let path = path.filter(|path| !path.is_empty()).unwrap_or("/");
    if path.trim().is_empty() {
        return Err("Path cannot be empty".into());
    }
    let normalized = if path.starts_with('/') { path.to_owned() } else { format!("/{path}") };
    if normalized != "/" && normalized.ends_with('/') {
        return Ok(normalized.trim_end_matches('/').to_owned());
    }
    Ok(normalized)
}

/// Python's `_filter_files_by_path`.
pub(crate) fn filter_files_by_path<'a>(
    files: &'a [(String, FileData)],
    normalized: &str,
) -> Vec<&'a (String, FileData)> {
    if let Some(exact) = files.iter().find(|(path, _)| path == normalized) {
        return vec![exact];
    }
    if normalized == "/" {
        return files.iter().filter(|(path, _)| path.starts_with('/')).collect();
    }
    let prefix = format!("{normalized}/");
    files.iter().filter(|(path, _)| path.starts_with(&prefix)).collect()
}

/// Python's `_relative_to_root`.
pub(crate) fn relative_to_root<'a>(file_path: &'a str, normalized: &str) -> &'a str {
    if normalized == "/" {
        return file_path.get(1..).unwrap_or_default();
    }
    if file_path == normalized {
        return file_path.rsplit('/').next().unwrap_or(file_path);
    }
    file_path.get(normalized.len() + 1..).unwrap_or_default()
}

/// Python's `str.casefold`, for the characters where it differs from
/// lower case in practice.
pub(crate) fn casefold(text: &str) -> String {
    let lower = text.to_lowercase();
    if lower.is_ascii() {
        return lower;
    }
    lower.replace('ß', "ss").replace('ς', "σ").replace('ſ', "s")
}

/// Python's `grep_matches_from_files`: literal search of files kept as
/// [`FileData`].
pub fn grep_matches_from_files(
    files: &[(String, FileData)],
    pattern: &str,
    path: Option<&str>,
    glob: Option<&str>,
    options: GrepOptions,
) -> GrepResult {
    let Ok(normalized) = normalize_path(path) else {
        return GrepResult { matches: Some(Vec::new()), ..GrepResult::default() };
    };
    let mut filtered = filter_files_by_path(files, &normalized);
    if let Some(glob) = glob.filter(|glob| !glob.is_empty()) {
        let matcher = match GlobMatcher::new(glob) {
            Ok(matcher) => matcher,
            Err(error) => return GrepResult { error: Some(error), ..GrepResult::default() },
        };
        filtered.retain(|(file, _)| matcher.is_match(relative_to_root(file, &normalized)));
    }
    let needle = if options.ignore_case { casefold(pattern) } else { pattern.to_owned() };
    let mut matches = Vec::new();
    for (file, data) in filtered {
        if data.is_binary() {
            continue;
        }
        for (number, line) in data.content.split('\n').enumerate() {
            let found = if options.ignore_case {
                casefold(line).contains(&needle)
            } else {
                line.contains(&needle)
            };
            if found {
                if options.max_count.is_some_and(|max| matches.len() >= max) {
                    return GrepResult { error: None, matches: Some(matches), truncated: true };
                }
                matches.push(GrepMatch::new(file.clone(), number + 1, line));
            }
        }
    }
    GrepResult { error: None, matches: Some(matches), truncated: false }
}

/// Python's `_glob_search_files`: paths below `path` matching `pattern`,
/// the most recently changed first. Fails for a pattern the matcher refuses.
pub fn glob_search_files(
    files: &[(String, FileData)],
    pattern: &str,
    path: Option<&str>,
) -> Result<Vec<FileInfo>, String> {
    let Ok(normalized) = normalize_path(path) else { return Ok(Vec::new()) };
    let filtered = filter_files_by_path(files, &normalized);
    let matcher = GlobMatcher::new(pattern)?;
    let mut matches: Vec<&(String, FileData)> = filtered
        .into_iter()
        .filter(|(file, _)| matcher.is_match(relative_to_root(file, &normalized)))
        .collect();
    // Stable, as Python's `sort(reverse=True)`.
    matches.sort_by(|a, b| {
        let key = |item: &(String, FileData)| item.1.modified_at.clone().unwrap_or_default();
        key(b).cmp(&key(a))
    });
    Ok(matches
        .into_iter()
        .map(|(file, data)| {
            FileInfo::new(
                file.clone(),
                false,
                data.content.len() as u64,
                data.modified_at.clone().unwrap_or_default(),
            )
        })
        .collect())
}

/// Python's `_format_grep_results` and `format_grep_matches`.
pub fn format_grep_matches(matches: &[GrepMatch], output_mode: &str) -> String {
    if matches.is_empty() {
        return "No matches found".into();
    }
    let with_context = output_mode == "content"
        && matches.iter().any(|m| m.context_before.is_some() || m.context_after.is_some());
    let mut grouped: std::collections::BTreeMap<&str, Vec<&GrepMatch>> = Default::default();
    for m in matches {
        grouped.entry(&m.path).or_default().push(m);
    }
    let mut lines = Vec::new();
    match output_mode {
        "files_with_matches" => lines.extend(grouped.keys().map(|path| (*path).to_owned())),
        "count" => {
            lines.extend(grouped.iter().map(|(path, found)| format!("{path}: {}", found.len())));
        }
        _ if with_context => {
            for (path, found) in &grouped {
                let matching: std::collections::BTreeSet<usize> =
                    found.iter().map(|m| m.line).collect();
                let mut shown: std::collections::BTreeMap<usize, &str> = Default::default();
                for m in found {
                    for c in m.context_before.iter().flatten() {
                        shown.insert(c.line, &c.text);
                    }
                    shown.insert(m.line, &m.text);
                    for c in m.context_after.iter().flatten() {
                        shown.insert(c.line, &c.text);
                    }
                }
                lines.push(format!("{path}:"));
                let mut previous: Option<usize> = None;
                for (number, text) in shown {
                    if previous.is_some_and(|p| number > p + 1) {
                        lines.push("  --".into());
                    }
                    let separator = if matching.contains(&number) { ':' } else { '-' };
                    lines.push(format!("  {number}{separator} {text}"));
                    previous = Some(number);
                }
            }
        }
        _ => {
            for (path, found) in &grouped {
                lines.push(format!("{path}:"));
                lines.extend(found.iter().map(|m| format!("  {}: {}", m.line, m.text)));
            }
        }
    }
    lines.join("\n")
}

/// Python's `regex_literal_hint`.
pub fn regex_literal_hint(pattern: &str) -> Option<&'static str> {
    let bytes = pattern.as_bytes();
    let signal = pattern.contains('|')
        || pattern.contains(".*")
        || pattern.contains(".+")
        || bytes
            .windows(2)
            .any(|pair| pair[0] == b'\\' && b".wWdDsSbB(){}[]|+*?^$".contains(&pair[1]));
    signal.then_some(
        "Note: grep matches literal text, not regex, so characters like `|`, `.*`, and `\\.` are \
         searched verbatim. Search for the literal text you need instead; for `|` alternation, \
         run a separate search per alternative.",
    )
}

/// Python's `compile_grep_include_glob`: wcmatch's `BRACE | GLOBSTAR`
/// matching of a path below the search root.
///
/// A pattern without `/` matches the name at any depth; one with `/` the
/// whole relative path, and a leading `/` anchors it. Names starting with a
/// dot match only a pattern segment that starts with a dot, and `**` does not
/// enter such directories.
#[derive(Debug, Clone)]
pub struct GlobMatcher {
    anchored: bool,
    patterns: Vec<Vec<String>>,
}

impl GlobMatcher {
    /// Compiles a pattern; fails with Python's message for `..` or too many
    /// brace alternatives.
    pub fn new(pattern: &str) -> Result<Self, String> {
        if pattern.replace('\\', "/").split('/').any(|part| part == "..") {
            return Err(format!(
                "Path traversal not allowed in glob pattern {}",
                py_str_repr(pattern)
            ));
        }
        let anchored = pattern.contains('/');
        let stripped = pattern.trim_start_matches('/');
        let mut expanded = Vec::new();
        expand_braces(stripped, &mut expanded)?;
        let patterns =
            expanded.into_iter().map(|p| p.split('/').map(str::to_owned).collect()).collect();
        Ok(Self { anchored, patterns })
    }

    /// Whether a path relative to the search root matches.
    pub fn is_match(&self, relative: &str) -> bool {
        let name;
        let parts: Vec<&str> = if self.anchored {
            relative.split('/').collect()
        } else {
            name = relative.rsplit('/').next().unwrap_or(relative);
            vec![name]
        };
        self.patterns.iter().any(|pattern| match_segments(pattern, &parts))
    }
}

/// Expands `{a,b}` alternatives, nested ones too. An unclosed brace is
/// literal.
fn expand_braces(pattern: &str, out: &mut Vec<String>) -> Result<(), String> {
    let chars: Vec<char> = pattern.chars().collect();
    let Some((open, close, alternatives)) = first_brace(&chars) else {
        out.push(pattern.to_owned());
        return Ok(());
    };
    let head: String = chars[..open].iter().collect();
    let tail: String = chars[close + 1..].iter().collect();
    for alternative in alternatives {
        if out.len() > MAX_BRACE_EXPANSIONS {
            return Err(format!(
                "Invalid glob pattern {}: Pattern exceeded the maximum expansion limit of {MAX_BRACE_EXPANSIONS}",
                py_str_repr(pattern)
            ));
        }
        expand_braces(&format!("{head}{alternative}{tail}"), out)?;
    }
    if out.len() > MAX_BRACE_EXPANSIONS {
        return Err(format!(
            "Invalid glob pattern {}: Pattern exceeded the maximum expansion limit of {MAX_BRACE_EXPANSIONS}",
            py_str_repr(pattern)
        ));
    }
    Ok(())
}

/// The first brace group with a comma at its top level.
fn first_brace(chars: &[char]) -> Option<(usize, usize, Vec<String>)> {
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '\\' => i += 2,
            '[' => i = class_end(chars, i).map_or(i + 1, |end| end + 1),
            '{' => {
                let mut depth = 0;
                let mut parts = Vec::new();
                let mut current = String::new();
                let mut j = i;
                while j < chars.len() {
                    let c = chars[j];
                    match c {
                        '{' => {
                            depth += 1;
                            if depth > 1 {
                                current.push(c);
                            }
                        }
                        '}' => {
                            depth -= 1;
                            if depth == 0 {
                                parts.push(std::mem::take(&mut current));
                                if parts.len() > 1 {
                                    return Some((i, j, parts));
                                }
                                break;
                            }
                            current.push(c);
                        }
                        ',' if depth == 1 => parts.push(std::mem::take(&mut current)),
                        '\\' if j + 1 < chars.len() => {
                            current.push(c);
                            current.push(chars[j + 1]);
                            j += 1;
                        }
                        c => current.push(c),
                    }
                    j += 1;
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    None
}

/// The index of the `]` closing a class that starts at `start`.
fn class_end(chars: &[char], start: usize) -> Option<usize> {
    let mut j = start + 1;
    if matches!(chars.get(j), Some('!' | '^')) {
        j += 1;
    }
    if chars.get(j) == Some(&']') {
        j += 1;
    }
    while j < chars.len() {
        if chars[j] == ']' {
            return Some(j);
        }
        if chars[j] == '/' {
            return None;
        }
        j += 1;
    }
    None
}

fn match_segments(pattern: &[String], parts: &[&str]) -> bool {
    match pattern.split_first() {
        None => parts.is_empty(),
        Some((first, rest)) if first == "**" => {
            // Zero or more directories that do not start with a dot.
            (0..=parts.len()).any(|skip| {
                parts[..skip].iter().all(|part| !part.starts_with('.'))
                    && match_segments(rest, &parts[skip..])
            })
        }
        Some((first, rest)) => match parts.split_first() {
            Some((part, others)) => match_name(first, part) && match_segments(rest, others),
            None => false,
        },
    }
}

/// fnmatch of one name; a leading dot must be matched literally.
fn match_name(pattern: &str, name: &str) -> bool {
    let pattern: Vec<char> = pattern.chars().collect();
    let name: Vec<char> = name.chars().collect();
    if name.first() == Some(&'.') && pattern.first() != Some(&'.') {
        // wcmatch: wildcards never match a leading dot.
        return false;
    }
    match_chars(&pattern, &name)
}

fn match_chars(pattern: &[char], name: &[char]) -> bool {
    let (mut p, mut n) = (0, 0);
    let mut star: Option<(usize, usize)> = None;
    while n < name.len() {
        if p < pattern.len() {
            match pattern[p] {
                '*' => {
                    star = Some((p, n));
                    p += 1;
                    continue;
                }
                '?' => {
                    p += 1;
                    n += 1;
                    continue;
                }
                '[' => {
                    if let Some(end) = class_end(pattern, p) {
                        if class_matches(&pattern[p + 1..end], name[n]) {
                            p = end + 1;
                            n += 1;
                            continue;
                        }
                    } else if name[n] == '[' {
                        p += 1;
                        n += 1;
                        continue;
                    }
                }
                '\\' if p + 1 < pattern.len() => {
                    if pattern[p + 1] == name[n] {
                        p += 2;
                        n += 1;
                        continue;
                    }
                }
                c if c == name[n] => {
                    p += 1;
                    n += 1;
                    continue;
                }
                _ => {}
            }
        }
        match star {
            Some((star_p, star_n)) => {
                p = star_p + 1;
                n = star_n + 1;
                star = Some((star_p, star_n + 1));
            }
            None => return false,
        }
    }
    pattern[p..].iter().all(|&c| c == '*')
}

fn class_matches(class: &[char], c: char) -> bool {
    let (negated, class) = match class.first() {
        Some('!' | '^') => (true, &class[1..]),
        _ => (false, class),
    };
    let mut found = false;
    let mut i = 0;
    while i < class.len() {
        if i + 2 < class.len() && class[i + 1] == '-' {
            if class[i] <= c && c <= class[i + 2] {
                found = true;
            }
            i += 3;
        } else {
            if class[i] == c {
                found = true;
            }
            i += 1;
        }
    }
    found != negated
}

#[cfg(test)]
mod tests {
    use super::*;

    fn glob(pattern: &str, path: &str) -> bool {
        GlobMatcher::new(pattern).unwrap().is_match(path)
    }

    #[test]
    fn globs_follow_wcmatch() {
        assert!(glob("*.py", "src/app/main.py"));
        assert!(glob("src/**/*.py", "src/app/main.py"));
        assert!(glob("src/**/*.py", "src/main.py"));
        assert!(glob("/*.py", "top.py"));
        assert!(!glob("/*.py", "src/app/main.py"));
        assert!(glob("*.yml", ".github/workflows/ci.yml"));
        assert!(!glob("**/*.yml", ".github/workflows/ci.yml"));
        assert!(glob(".env", ".env"));
        assert!(!glob("*", ".env"));
        assert!(glob("*.{ts,tsx}", "a/b.tsx"));
        assert!(glob("test[0-9].txt", "test3.txt"));
        assert!(!glob("*.{py", "a.py"));
        assert!(GlobMatcher::new("../*.py").is_err());
    }

    #[test]
    fn slices_like_python() {
        let data = create_file_data("a\nb\r\nc".into(), None, "utf-8");
        let read = slice_read_response(&data, 1, 1);
        assert_eq!(read.file_data.unwrap().content, "b\n");
        assert_eq!((read.start_line, read.end_line, read.next_offset), (Some(2), Some(2), Some(2)));
        assert_eq!(read.total_lines, Some(3));
        let read = slice_read_response(&data, 5, 1);
        assert_eq!(read.error.unwrap(), "Line offset 5 exceeds file length (3 lines)");
        assert!(slice_read_response(&data, 0, 0).no_lines_requested);
    }

    #[test]
    fn formats_like_python() {
        assert_eq!(py_str_list(&["/a".into(), "it's".into()]), "['/a', \"it's\"]");
        assert_eq!(format_content_with_line_numbers("a\n\nb\n", 9), " 9  a\n10  \n11  b");
        assert_eq!(validate_path("foo//./bar").unwrap(), "/foo/bar");
        assert!(validate_path("C:/x").is_err());
    }
}

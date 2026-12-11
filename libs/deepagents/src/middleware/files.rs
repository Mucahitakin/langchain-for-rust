//! What the file tools do, Python's `FilesystemMiddleware` tools.

use langchain::agents::ToolOutput;
use langchain::{ContentBlock, Error, Result};
use schemars::JsonSchema;
use serde::Deserialize;

use super::FileTools;
use super::video::handle_video_read;
use crate::backends::Run;
use crate::backends::protocol::{GlobTruncationReason, GrepOptions, GrepResult, ReadResult};
use crate::backends::utils::{
    FileType, check_empty_content, format_grep_matches, get_file_type, guess_mime_type,
    is_extra_video, py_str_list, regex_literal_hint, source_rows, truncate_if_too_long,
    truncate_list_if_too_long, validate_path,
};
use crate::{Access, Operation, VirtualPath};

/// Python's `DEFAULT_READ_LIMIT`.
pub(crate) const DEFAULT_READ_LIMIT: i64 = 1000;
/// Python's `NUM_CHARS_PER_TOKEN`.
const NUM_CHARS_PER_TOKEN: usize = 4;
/// Python's `GREP_LINE_CHAR_LIMIT`.
const GREP_LINE_CHAR_LIMIT: usize = 2000;
/// Python's `NO_LINES_REQUESTED_WARNING`.
const NO_LINES_REQUESTED_WARNING: &str = "System reminder: no lines were read because `limit` \
     was {limit}. The file was not inspected and may have contents; retry with `limit` >= 1 to \
     read it.";
/// Python's `READ_FILE_TRUNCATION_MSG`.
const READ_FILE_TRUNCATION_MSG: &str = "\n\n[Output was truncated due to size limits. The file \
     content is very large. Consider reformatting the file to make it easier to navigate. For \
     example, if this is JSON, use execute(command='jq . {file_path}') to pretty-print it with \
     line breaks. For other formats, you can use appropriate formatting tools to split long \
     lines.]";
/// Python's `GREP_TRUNCATION_NOTE`.
const GREP_TRUNCATION_NOTE: &str = "Note: the search stopped early (it hit its time limit or \
     the maximum match count). The matches above are valid but incomplete. Narrow the search (a \
     more specific pattern or a narrower path), or raise max_count, to see the rest.";
/// Python's `GLOB_TRUNCATION_NOTE`.
const GLOB_TRUNCATION_NOTE: &str = "Note: the search stopped early because it hit its time or \
     size limit. The paths above are valid but incomplete. Narrow the search (a more specific \
     pattern or a narrower path) to see the rest.";
/// Python's `GLOB_UNREADABLE_NOTE`.
const GLOB_UNREADABLE_NOTE: &str = "Note: some directories could not be read, so the paths \
     above are valid but incomplete. Narrowing the search will NOT reveal the missing files -- \
     they are inaccessible. Continue with what is listed, or report the access problem rather \
     than retrying.";
/// Python's `GLOB_PATHLESS_DENIED_HINT`.
const GLOB_PATHLESS_DENIED_HINT: &str = ". A glob without 'path' is authorized against the \
     backend's default root, not the directories named in 'pattern'. Retry with an explicit \
     'path' inside an allowed directory and a 'pattern' relative to it.";
/// Python's `GLOB_TIMEOUT`, seconds.
const GLOB_TIMEOUT: f64 = 10.0;

/// Python's `LsSchema`.
#[derive(Deserialize, JsonSchema)]
pub(super) struct Ls {
    /// Absolute path to the directory to list. Must be absolute, not relative.
    path: String,
}

/// Python's `ReadFileSchema`.
#[derive(Deserialize, JsonSchema)]
pub(super) struct ReadFile {
    /// Absolute path to the file to read. Must be absolute, not relative.
    file_path: String,
    /// Line number to start reading from (0-indexed). Use for pagination of large files.
    #[serde(default)]
    offset: i64,
    /// Maximum number of lines to read. Use for pagination of large files.
    #[serde(default = "read_limit")]
    limit: i64,
}

/// Python's `ReadVideoFileSchema`, when videos can be decoded.
#[derive(Deserialize, JsonSchema)]
pub(super) struct ReadVideoFile {
    /// Absolute path to the file to read. Must be absolute, not relative.
    file_path: String,
    /// Line number to start reading from for text files (0-indexed). For videos, seconds into the source to start sampling.
    #[serde(default)]
    offset: i64,
    /// Maximum number of lines to read for text files. For videos, seconds of source to sample.
    #[serde(default = "read_limit")]
    limit: i64,
}

impl From<ReadVideoFile> for ReadFile {
    fn from(args: ReadVideoFile) -> Self {
        Self { file_path: args.file_path, offset: args.offset, limit: args.limit }
    }
}

/// Python's `WriteFileSchema`.
#[derive(Deserialize, JsonSchema)]
pub(super) struct WriteFile {
    /// Absolute path where the file should be written. Must be absolute, not relative.
    file_path: String,
    /// The text content to write to the file. This parameter is required.
    content: String,
}

/// Python's `EditFileSchema`.
#[derive(Deserialize, JsonSchema)]
pub(super) struct EditFile {
    /// Absolute path to the file to edit. Must be absolute, not relative.
    file_path: String,
    /// The exact text to find and replace. Must be unique in the file unless replace_all is True.
    old_string: String,
    /// The text to replace old_string with. Must be different from old_string.
    new_string: String,
    /// If True, replace all occurrences of old_string. If False (default), old_string must be unique.
    #[serde(default)]
    replace_all: bool,
}

/// Python's `DeleteSchema`.
#[derive(Deserialize, JsonSchema)]
pub(super) struct Delete {
    /// Absolute path to the file to delete. Must be absolute, not relative.
    file_path: String,
}

/// Python's `GlobSchema`.
#[derive(Deserialize, JsonSchema)]
pub(super) struct GlobFiles {
    /// Glob pattern to match files (e.g., '*.py', '**/*.py', '/subdir/**/*.md'). A pattern without '/' matches the file name at any depth; a pattern containing '/' matches the search-root-relative path; a leading '/' anchors to the search root ('/*.py' matches only top-level files). Leading-dot names are excluded unless the pattern segment starts with '.', so prefer the bare form '*.py' over '**/*.py' -- '**' will not descend into dot-directories like '.github'.
    pattern: String,
    /// Base directory to search from. Defaults to the backend's default root.
    #[serde(default)]
    path: Option<String>,
}

/// Python's `output_mode`.
#[derive(Debug, Clone, Copy, Default, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub(super) enum GrepOutput {
    #[default]
    /// Matching file paths.
    FilesWithMatches,
    /// Matching lines by file.
    Content,
    /// Matches per file.
    Count,
}

impl GrepOutput {
    fn as_str(self) -> &'static str {
        match self {
            Self::FilesWithMatches => "files_with_matches",
            Self::Content => "content",
            Self::Count => "count",
        }
    }
}

/// Python's `GrepSchema`.
#[derive(Deserialize, JsonSchema)]
pub(super) struct Grep {
    /// Text pattern to search for (literal string, not regex).
    pattern: String,
    /// Directory to search in. Defaults to current working directory.
    #[serde(default)]
    path: Option<String>,
    /// Glob pattern (NOT regex) limiting which files are searched (e.g. '*.py', '*.ts'). A pattern without '/' matches the file name at any depth; a pattern containing '/' matches the search-root-relative path (e.g. 'src/**/*.py'). This is an in-tool file filter, not a call to the separate glob tool. Brace expansion (e.g. '*.{ts,tsx}') is not supported on all backends; run a separate search per extension for reliable results.
    #[serde(default)]
    glob: Option<String>,
    /// Shape of the returned text. 'files_with_matches' (default): newline-separated matching file paths. 'content': matching lines grouped by file under a '<path>:' header, each line indented and formatted '<line_number>: <line text>' (only the matched line, no surrounding context). 'count': one '<path>: <match_count>' line per file.
    #[serde(default)]
    output_mode: GrepOutput,
    /// Optional cap on the total number of matches returned across all files. Leave unset to use the configured default. When the cap is hit, results are truncated and a note says so; narrow the pattern or path to see the rest.
    #[serde(default)]
    #[schemars(range(min = 1))]
    max_count: Option<u64>,
    /// Match the pattern case-insensitively. Use it when you don't know how the text is capitalized, such as terms in prose or documents you haven't read.
    #[serde(default)]
    ignore_case: bool,
}

fn read_limit() -> i64 {
    DEFAULT_READ_LIMIT
}

/// The text of Python's `ValueError` from `validate_path`, as the tools show it.
fn validated(path: &str) -> std::result::Result<String, Box<ToolOutput>> {
    validate_path(path).map_err(|e| Box::new(ToolOutput::error(format!("Error: {e}"))))
}

/// Python's `_format_file_paths`.
fn format_file_paths(paths: Vec<String>) -> String {
    if paths.is_empty() {
        return "No files found".into();
    }
    py_str_list(&truncate_list_if_too_long(paths))
}

/// Python's `_clip_grep_line`.
fn clip_grep_line(text: &str, pattern: &str, ignore_case: bool) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= GREP_LINE_CHAR_LIMIT {
        return text.to_owned();
    }
    let found = if ignore_case {
        text.to_lowercase()
            .find(&pattern.to_lowercase())
            .map(|at| text.to_lowercase()[..at].chars().count())
    } else {
        text.find(pattern).map(|at| text[..at].chars().count())
    };
    let center = found.unwrap_or(0) + pattern.chars().count() / 2;
    let start =
        center.saturating_sub(GREP_LINE_CHAR_LIMIT / 2).min(chars.len() - GREP_LINE_CHAR_LIMIT);
    let end = start + GREP_LINE_CHAR_LIMIT;
    let before = if start > 0 { format!("[{start} chars clipped] ") } else { String::new() };
    let after = if end < chars.len() {
        format!(" [{} chars clipped]", chars.len() - end)
    } else {
        String::new()
    };
    format!("{before}{}{after}", chars[start..end].iter().collect::<String>())
}

/// Python's `_format_grep_tool_result`.
fn format_grep_tool_result(
    result: GrepResult,
    output_mode: GrepOutput,
    pattern: &str,
    backend_had_matches: bool,
    ignore_case: bool,
) -> ToolOutput {
    let mut matches = result.matches.unwrap_or_default();
    for found in &mut matches {
        found.text = clip_grep_line(&found.text, pattern, ignore_case);
        for line in found.context_before.iter_mut().chain(found.context_after.iter_mut()).flatten()
        {
            line.text = clip_grep_line(&line.text, pattern, ignore_case);
        }
    }
    if let Some(error) = &result.error
        && matches.is_empty()
    {
        return ToolOutput::error(error.clone());
    }
    let formatted = truncate_if_too_long(&format_grep_matches(&matches, output_mode.as_str()));
    if let Some(error) = result.error {
        let error = truncate_if_too_long(&error);
        return ToolOutput::error(format!("{error}\n\nPartial matches:\n{formatted}"));
    }
    let mut notes = Vec::new();
    if result.truncated {
        notes.push(GREP_TRUNCATION_NOTE);
    }
    if !result.truncated
        && matches.is_empty()
        && !backend_had_matches
        && let Some(hint) = regex_literal_hint(pattern)
    {
        notes.push(hint);
    }
    if notes.is_empty() {
        return formatted.into();
    }
    format!("{formatted}\n\n{}", notes.join("\n\n")).into()
}

/// Python's `_format_glob_tool_result`.
fn format_glob_tool_result(
    paths: Vec<String>,
    truncated: bool,
    reason: Option<GlobTruncationReason>,
) -> String {
    let content = format_file_paths(paths);
    if !truncated {
        return content;
    }
    let note = if reason == Some(GlobTruncationReason::Unreadable) {
        GLOB_UNREADABLE_NOTE
    } else {
        GLOB_TRUNCATION_NOTE
    };
    format!("{content}\n\n{note}")
}

/// Python's `_window_fields`.
fn window_fields(read: &ReadResult) -> Vec<String> {
    let (Some(start), Some(end)) = (read.start_line, read.end_line) else { return Vec::new() };
    let mut span = format!("lines {start}-{end}");
    if let Some(total) = read.total_lines {
        span.push_str(&format!(" of {total}"));
    }
    let mut fields = vec![span];
    if let Some(next) = read.next_offset
        && read.total_lines.is_none_or(|total| end < total)
    {
        fields.push(format!("next offset {next}"));
    }
    fields
}

/// Python's `_assemble_read`.
fn assemble_read(body: &str, fields: &[String], notices: &[String]) -> String {
    let mut parts: Vec<String> = notices.to_vec();
    parts.push(format!("@@ {} @@", fields.join(" | ")));
    parts.push(body.to_owned());
    parts.join("\n")
}

/// Python's `_prepare_read_window` with `_pad_blank_rows`.
fn prepare_read_window(mut read: ReadResult, content: &str, offset: i64) -> (ReadResult, String) {
    let mut rows = source_rows(content);
    if let (Some(start), Some(end)) = (read.start_line, read.end_line) {
        let wanted = (end + 1).saturating_sub(start);
        // Python pads only rows lost to a final empty row.
        let mut raw: Vec<&str> = content.split('\n').collect();
        if raw.last() == Some(&"") {
            raw.pop();
        }
        if wanted > raw.len() {
            rows = raw.iter().map(|row| (*row).to_owned()).collect();
            rows.resize(wanted, String::new());
        }
        return (read, rows.join("\n"));
    }
    let body = rows.join("\n");
    let start = offset.max(0) as usize + 1;
    read.start_line = Some(start);
    read.end_line = Some(start + body.matches('\n').count());
    (read, body)
}

fn char_len(text: &str) -> usize {
    text.chars().count()
}

fn char_prefix(text: &str, chars: usize) -> &str {
    match text.char_indices().nth(chars) {
        Some((at, _)) => &text[..at],
        None => text,
    }
}

/// Python's `_midline_truncated_read`.
fn midline_truncated_read(
    body: &str,
    read: &ReadResult,
    threshold: usize,
    notices: &[String],
) -> String {
    let oversized = char_len(body.split('\n').next().unwrap_or_default());
    let clipped = ReadResult {
        total_lines: read.total_lines,
        start_line: read.start_line,
        end_line: read.start_line,
        next_offset: None,
        ..ReadResult::default()
    };
    let fields = |shown: usize| {
        let mut fields = window_fields(&clipped);
        fields.push("truncated mid-line".into());
        fields.push(format!("{shown} of {oversized} chars"));
        fields
    };
    let reserved = char_len(&assemble_read("", &fields(oversized), notices));
    let shown = oversized.min(threshold.saturating_sub(reserved));
    assemble_read(char_prefix(body, shown), &fields(shown), notices)
}

/// Python's `_truncate_paginated_read`.
fn truncate_paginated_read(
    body: &str,
    file_path: &str,
    read: &ReadResult,
    token_limit: Option<usize>,
    notices: &[String],
) -> String {
    let result = assemble_read(body, &window_fields(read), notices);
    let Some(token_limit) = token_limit.filter(|limit| *limit > 0) else { return result };
    let threshold = NUM_CHARS_PER_TOKEN * token_limit;
    if char_len(&result) < threshold {
        return result;
    }
    let message = READ_FILE_TRUNCATION_MSG.replace("{file_path}", file_path).trim().to_owned();
    let mut with_message = notices.to_vec();
    with_message.push(message);
    if let (Some(start), Some(end)) = (read.start_line, read.end_line) {
        let mut position = 0;
        let mut boundaries = Vec::new();
        for (source_line, row) in (start..).zip(body.split('\n')) {
            if source_line > end {
                break;
            }
            position += row.len();
            boundaries.push((position, source_line));
            position += 1;
        }
        for (boundary, end_line) in boundaries.into_iter().rev() {
            let adjusted = ReadResult {
                total_lines: read.total_lines,
                start_line: read.start_line,
                end_line: Some(end_line),
                next_offset: Some(end_line),
                ..ReadResult::default()
            };
            let mut fields = window_fields(&adjusted);
            fields.push("truncated due to size".into());
            let candidate = assemble_read(&body[..boundary], &fields, &with_message);
            if char_len(&candidate) <= threshold {
                return candidate;
            }
        }
    }
    midline_truncated_read(body, read, threshold, &with_message)
}

/// Python's `_clamped_offset_notice`, stripped.
fn clamped_offset_notice(offset: i64) -> Option<String> {
    (offset < 0).then(|| {
        format!(
            "[Requested offset {offset} is before the start of the file; read from line 1 \
             instead.]"
        )
    })
}

/// Python's `_get_read_file_type`.
fn read_file_type(path: &str, video_enabled: bool) -> FileType {
    if video_enabled && is_extra_video(path) {
        return FileType::Video;
    }
    get_file_type(path)
}

impl FileTools {
    /// Python's `_is_denied` for results: denied by name or by the name
    /// it resolves to, or not resolvable; with a scope, asking about a path
    /// outside it counts as denied too. Calls reaching what a rule asks
    /// about were approved before they got here.
    fn denied(&self, operation: Operation, path: &str, scope: Option<&[VirtualPath]>) -> bool {
        if self.permissions.is_empty() {
            return false;
        }
        let Ok(parsed) = VirtualPath::parse(path.trim_end_matches('/')) else { return true };
        if self.permissions.check(operation, &parsed) == Access::Deny {
            return true;
        }
        let Ok(real) = self.backend.real_path(&parsed) else { return true };
        if self.permissions.check(operation, &real) == Access::Deny {
            return true;
        }
        scope.is_some_and(|scope| {
            [&parsed, &real].into_iter().any(|candidate| {
                self.permissions.check(operation, candidate) == Access::Ask
                    && !scope.iter().any(|root| candidate.within(root).is_some())
            })
        })
    }

    /// Python's `_bulk_scope`.
    fn bulk_scope(&self, path: &VirtualPath, pattern: Option<&str>) -> Option<Vec<VirtualPath>> {
        if !self.permissions.may_ask(Operation::Read) {
            return None;
        }
        let mut scope = vec![path.clone()];
        scope.extend(self.backend.real_path(path).ok());
        if let Some(pattern) = pattern {
            let posix = pattern.replace('\\', "/");
            if posix.starts_with('/') {
                scope.extend(VirtualPath::parse(&crate::permissions::glob_anchor(&posix)).ok());
            } else if posix.split('/').any(|part| part == "..") {
                scope.push(VirtualPath::root());
            }
        }
        Some(scope)
    }

    /// Python's `_permission_error`: the path and the name it resolves to
    /// must not be denied. Calls that need approval were approved before
    /// they got here.
    fn permission_error(&self, operation: Operation, path: &str) -> Option<String> {
        let name = match operation {
            Operation::Read => "read",
            Operation::Write => "write",
        };
        let parsed = match VirtualPath::parse(path) {
            Ok(parsed) => parsed,
            Err(_) if self.permissions.is_empty() => return None,
            Err(_) => return Some(format!("Error: cannot resolve {path}")),
        };
        if self.permissions.check(operation, &parsed) == Access::Deny {
            return Some(format!("Error: permission denied for {name} on {path}"));
        }
        self.resolved_permission_error(operation, &parsed)
    }

    /// Python's `_resolved_permission_error`.
    fn resolved_permission_error(
        &self,
        operation: Operation,
        path: &VirtualPath,
    ) -> Option<String> {
        if self.permissions.is_empty() {
            return None;
        }
        let name = match operation {
            Operation::Read => "read",
            Operation::Write => "write",
        };
        let Ok(real) = self.backend.real_path(path) else {
            return Some(format!("Error: cannot resolve {path}"));
        };
        (real != *path && self.permissions.check(operation, &real) == Access::Deny)
            .then(|| format!("Error: permission denied for {name} on {path} (resolves to {real})"))
    }

    pub(super) async fn ls(&self, args: Ls, run: Run<'_>) -> Result<ToolOutput> {
        let path = match validated(&args.path) {
            Ok(path) => path,
            Err(output) => return Ok(*output),
        };
        if let Some(error) = self.permission_error(Operation::Read, &path) {
            return Ok(ToolOutput::error(error));
        }
        let result = self.backend.ls(&path, run).await?;
        if let Some(error) = result.error {
            return Ok(ToolOutput::error(format!("Error: {error}")));
        }
        let scope = VirtualPath::parse(&path).ok().and_then(|dir| self.bulk_scope(&dir, None));
        let paths = result
            .entries
            .unwrap_or_default()
            .into_iter()
            .map(|entry| entry.path)
            .filter(|entry| !self.denied(Operation::Read, entry, scope.as_deref()))
            .collect();
        Ok(format_file_paths(paths).into())
    }

    pub(super) async fn read_file(
        &self,
        args: ReadFile,
        call_id: &str,
        run: Run<'_>,
    ) -> Result<ToolOutput> {
        let path = match validated(&args.file_path) {
            Ok(path) => path,
            Err(output) => return Ok(*output),
        };
        if let Some(error) = self.permission_error(Operation::Read, &path) {
            return Ok(ToolOutput::error(error));
        }
        let read = self.backend.read_file(&path, args.offset, args.limit, run).await?;
        Ok(self.handle_read_result(read, &path, call_id, args.offset, args.limit))
    }

    /// Python's `_handle_read_result`.
    fn handle_read_result(
        &self,
        read: ReadResult,
        path: &str,
        call_id: &str,
        offset: i64,
        limit: i64,
    ) -> ToolOutput {
        if let Some(error) = &read.error {
            return ToolOutput::error(format!("Error: {error}"));
        }
        let Some(file_data) = read.file_data.clone() else {
            return ToolOutput::error(format!("Error: no data returned for '{path}'"));
        };
        let video = self.video.as_deref();
        let file_type = read_file_type(path, video.is_some());
        let content = file_data.content;
        let whole_file = read.start_line.is_none()
            || (read.start_line == Some(1) && read.total_lines == read.end_line);
        if let Some(empty) = check_empty_content(&content)
            && whole_file
        {
            if content.is_empty() && read.no_lines_requested {
                return NO_LINES_REQUESTED_WARNING.replace("{limit}", &limit.to_string()).into();
            }
            return empty.to_owned().into();
        }
        if let Some(decoder) = video
            && file_type == FileType::Video
        {
            return handle_video_read(decoder, &content, path, call_id, offset, limit);
        }
        if file_data.encoding == "base64" || file_type != FileType::Text {
            let kind = if file_type == FileType::Text { FileType::File } else { file_type };
            let mime = guess_mime_type(path).unwrap_or("application/octet-stream");
            let data = langchain::messages::DataContent::from_base64(mime, content);
            let block = match kind {
                FileType::Image => ContentBlock::Image(data),
                FileType::Audio => ContentBlock::Audio(data),
                FileType::Video => ContentBlock::Video(data),
                _ => ContentBlock::File(data),
            };
            let mut output = ToolOutput::blocks(vec![block]);
            output.additional_kwargs.insert("read_file_path".into(), path.into());
            output.additional_kwargs.insert("read_file_media_type".into(), mime.into());
            return output;
        }
        let (read, body) = prepare_read_window(read, &content, offset);
        let notices: Vec<String> = clamped_offset_notice(offset).into_iter().collect();
        truncate_paginated_read(&body, path, &read, self.token_limit, &notices).into()
    }

    pub(super) async fn write_file(&self, args: WriteFile, run: Run<'_>) -> Result<ToolOutput> {
        let path = match validated(&args.file_path) {
            Ok(path) => path,
            Err(output) => return Ok(*output),
        };
        if let Some(error) = self.permission_error(Operation::Write, &path) {
            return Ok(ToolOutput::error(error));
        }
        let result = self.backend.write_file(&path, args.content, run).await?;
        if let Some(error) = result.error {
            return Ok(ToolOutput::error(error));
        }
        let written = result.path.unwrap_or(path);
        Ok(ToolOutput::from(format!("Updated file {written}")).with_update(result.update))
    }

    pub(super) async fn edit_file(&self, args: EditFile, run: Run<'_>) -> Result<ToolOutput> {
        let path = match validated(&args.file_path) {
            Ok(path) => path,
            Err(output) => return Ok(*output),
        };
        if let Some(error) = self.permission_error(Operation::Write, &path) {
            return Ok(ToolOutput::error(error));
        }
        let result = self
            .backend
            .edit(&path, &args.old_string, &args.new_string, args.replace_all, run)
            .await?;
        if let Some(error) = result.error {
            return Ok(ToolOutput::error(error));
        }
        let edited = result.path.unwrap_or(path);
        let count = result.occurrences.unwrap_or_default();
        Ok(ToolOutput::from(format!(
            "Successfully replaced {count} instance(s) of the string in '{edited}'"
        ))
        .with_update(result.update))
    }

    /// Python's `_delete_target_may_have_descendants`.
    async fn may_have_descendants(&self, target: &str, run: Run<'_>) -> Result<bool> {
        if self.permissions.is_empty() {
            return Ok(false);
        }
        let listed = self.backend.ls(target, run).await?;
        if let Some(error) = &listed.error {
            return Ok(!error.contains("not_a_directory"));
        }
        if listed.entries.as_ref().is_some_and(|entries| !entries.is_empty()) {
            return Ok(true);
        }
        let parent = match target.trim_end_matches('/').rsplit_once('/') {
            Some(("", _)) | None => "/",
            Some((parent, _)) => parent,
        };
        let parent = self.backend.ls(parent, run).await?;
        // Python's `_leaf_from_parent_listing`.
        if parent.error.is_some() {
            return Ok(true);
        }
        let target = target.trim_end_matches('/');
        let found: Vec<_> = parent
            .entries
            .unwrap_or_default()
            .into_iter()
            .filter(|entry| entry.path.trim_end_matches('/') == target)
            .collect();
        Ok(found.is_empty() || found.iter().any(|entry| entry.is_dir == Some(true)))
    }

    pub(super) async fn delete(&self, args: Delete, run: Run<'_>) -> Result<ToolOutput> {
        let path = match validated(&args.file_path) {
            Ok(path) => path,
            Err(output) => return Ok(*output),
        };
        let has_descendants = self.may_have_descendants(&path, run).await?;
        // Python's `_delete_permission_error`.
        let target = match VirtualPath::parse(&path) {
            Ok(target) => target,
            Err(e) => return Ok(ToolOutput::error(format!("Error: {}", reason(e)))),
        };
        let patterns = self.permissions.delete_deny_patterns(&target, has_descendants);
        if !patterns.is_empty() {
            return Ok(ToolOutput::error(format!(
                "Error: permission denied for write on {path} (matches deny rule(s): {})",
                patterns.join(", ")
            )));
        }
        if !self.permissions.is_empty() {
            let Ok(real) = self.backend.real_path(&target) else {
                return Ok(ToolOutput::error(format!("Error: cannot resolve {path}")));
            };
            if real != target
                && !self.permissions.delete_deny_patterns(&real, has_descendants).is_empty()
            {
                return Ok(ToolOutput::error(format!(
                    "Error: permission denied for write on {path} (resolves to {real})"
                )));
            }
        }
        let result = self.backend.delete_file(&path, run).await?;
        if let Some(error) = result.error {
            return Ok(ToolOutput::error(error));
        }
        let deleted = result.path.unwrap_or(path);
        Ok(ToolOutput::from(format!("Deleted {deleted}")).with_update(result.update))
    }

    pub(super) async fn glob_files(&self, args: GlobFiles, run: Run<'_>) -> Result<ToolOutput> {
        let permission_path = match validated(args.path.as_deref().unwrap_or("/")) {
            Ok(path) => path,
            Err(output) => return Ok(*output),
        };
        let parsed = VirtualPath::parse(&permission_path);
        if let Ok(parsed) = &parsed
            && self.permissions.check(Operation::Read, parsed) == Access::Deny
        {
            let hint = if args.path.is_none() { GLOB_PATHLESS_DENIED_HINT } else { "" };
            return Ok(ToolOutput::error(format!(
                "Error: permission denied for read on {permission_path}{hint}"
            )));
        }
        let resolved = match &parsed {
            Ok(parsed) => self.resolved_permission_error(Operation::Read, parsed),
            Err(_) if self.permissions.is_empty() => None,
            Err(_) => Some(format!("Error: cannot resolve {permission_path}")),
        };
        if let Some(error) = resolved {
            return Ok(ToolOutput::error(error));
        }
        let backend_path = args.path.as_ref().map(|_| permission_path.as_str());
        let search = self.backend.glob(&args.pattern, backend_path, run);
        let result = match tokio::time::timeout(
            std::time::Duration::from_secs_f64(GLOB_TIMEOUT),
            search,
        )
        .await
        {
            Ok(result) => result,
            Err(_) => {
                return Ok(ToolOutput::error(format!(
                    "Error: glob timed out after {GLOB_TIMEOUT:?}s. Try a more specific pattern or \
                     a narrower path."
                )));
            }
        };
        let result = match result {
            Ok(result) => result,
            Err(Error::Tool(e) | Error::InvalidInput(e)) => {
                return Ok(ToolOutput::error(format!("Error: glob failed: {e}")));
            }
            Err(e) => return Err(e),
        };
        if let Some(error) = result.error {
            return Ok(ToolOutput::error(format!("Error: {error}")));
        }
        let scope = parsed.ok().and_then(|dir| self.bulk_scope(&dir, Some(&args.pattern)));
        let paths = result
            .matches
            .unwrap_or_default()
            .into_iter()
            .map(|info| info.path)
            .filter(|found| !self.denied(Operation::Read, found, scope.as_deref()))
            .collect();
        Ok(format_glob_tool_result(paths, result.truncated, result.truncation_reason).into())
    }

    pub(super) async fn grep(&self, args: Grep, run: Run<'_>) -> Result<ToolOutput> {
        let path = match &args.path {
            Some(path) => {
                let path = match validated(path) {
                    Ok(path) => path,
                    Err(output) => return Ok(*output),
                };
                if let Some(error) = self.permission_error(Operation::Read, &path) {
                    return Ok(ToolOutput::error(error));
                }
                Some(path)
            }
            None => None,
        };
        if args.max_count == Some(0) {
            return Err(Error::InvalidInput("max_count: Input should be greater than 0".into()));
        }
        let max_count = args.max_count.map(|count| count as usize).or(self.grep_max_count);
        let options = GrepOptions { max_count, ignore_case: args.ignore_case };
        let result = self
            .backend
            .grep(&args.pattern, path.as_deref(), args.glob.as_deref(), options, run)
            .await?;
        let result = crate::backends::protocol::apply_grep_max_count(result, max_count);
        let matches = result.matches.clone().unwrap_or_default();
        let had_matches = !matches.is_empty();
        let scope = VirtualPath::parse(path.as_deref().unwrap_or("/"))
            .ok()
            .and_then(|dir| self.bulk_scope(&dir, None));
        let filtered = matches
            .into_iter()
            .filter(|found| !self.denied(Operation::Read, &found.path, scope.as_deref()))
            .collect();
        let result = GrepResult { matches: Some(filtered), ..result };
        Ok(format_grep_tool_result(
            result,
            args.output_mode,
            &args.pattern,
            had_matches,
            args.ignore_case,
        ))
    }
}

/// The text of an error.
fn reason(error: Error) -> String {
    match error {
        Error::Tool(message) | Error::InvalidInput(message) => message,
        error => error.to_string(),
    }
}

/// Data field that once held media read in a turn; cleared by subagents.
pub(crate) const IMAGES: &str = "images";

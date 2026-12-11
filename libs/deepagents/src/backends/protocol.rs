//! The results of backend operations, Python's `deepagents.backends.protocol`.

use langchain::agents::AgentUpdate;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

/// Python's `DEFAULT_GREP_TIMEOUT`: seconds of one search.
pub const DEFAULT_GREP_TIMEOUT: u64 = 15;

/// Python's `ASYNC_GREP_TIMEOUT`: seconds a caller waits for a search.
pub const ASYNC_GREP_TIMEOUT: u64 = 2 * DEFAULT_GREP_TIMEOUT + 5;

/// One entry of a listing or a glob, Python's `FileInfo`. Only `path` is
/// always there; the other fields are best effort.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileInfo {
    /// Absolute path; directories of a listing end with `/`.
    pub path: String,
    /// Whether the entry is a directory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_dir: Option<bool>,
    /// Size in bytes, approximately.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
    /// ISO 8601 time of the last change, if known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modified_at: Option<String>,
}

impl FileInfo {
    /// An entry with every field set.
    pub fn new(path: impl Into<String>, is_dir: bool, size: u64, modified_at: String) -> Self {
        Self {
            path: path.into(),
            is_dir: Some(is_dir),
            size: Some(size),
            modified_at: Some(modified_at),
        }
    }
}

/// A file as [`StateBackend`](super::StateBackend) and
/// [`StoreBackend`](super::StoreBackend) keep it, Python's `FileData`:
/// `{"content": str, "encoding": "utf-8" | "base64", "created_at": str,
/// "modified_at": str}`. Content kept as a list of lines by earlier versions
/// is read as the lines joined with `\n`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileData {
    /// UTF-8 text, or base64 of binary content.
    #[serde(deserialize_with = "content_or_lines")]
    pub content: String,
    /// `"utf-8"` for text, `"base64"` for binary content.
    #[serde(default = "utf8")]
    pub encoding: String,
    /// ISO 8601 time of creation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_at: Option<String>,
    /// ISO 8601 time of the last change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modified_at: Option<String>,
}

fn utf8() -> String {
    "utf-8".into()
}

/// Python's `_normalize_content`: a string, or a legacy list of lines.
fn content_or_lines<'de, D: Deserializer<'de>>(deserializer: D) -> Result<String, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Content {
        Text(String),
        Lines(Vec<String>),
    }
    Ok(match Content::deserialize(deserializer)? {
        Content::Text(text) => text,
        Content::Lines(lines) => lines.join("\n"),
    })
}

impl FileData {
    /// Whether the content is base64 of binary content.
    pub fn is_binary(&self) -> bool {
        self.encoding == "base64"
    }

    /// Reads a stored file: a [`FileData`] object, or a plain string as
    /// earlier versions of this crate kept text.
    pub fn from_value(value: &Value) -> Option<Self> {
        match value {
            Value::String(text) => Some(Self {
                content: text.clone(),
                encoding: utf8(),
                created_at: None,
                modified_at: None,
            }),
            Value::Object(_) => serde_json::from_value(value.clone()).ok(),
            _ => None,
        }
    }

    /// The stored form.
    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

/// Result of [`Backend::read_file`](super::Backend::read_file), Python's
/// `ReadResult`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReadResult {
    /// Why it failed.
    pub error: Option<String>,
    /// The requested lines of a text file, or a whole binary file.
    pub file_data: Option<FileData>,
    /// Lines of the file, when known.
    pub total_lines: Option<usize>,
    /// First line returned, counted from 1.
    pub start_line: Option<usize>,
    /// Last line returned, counted from 1.
    pub end_line: Option<usize>,
    /// Offset of the next line not returned, counted from 0.
    pub next_offset: Option<usize>,
    /// The read asked for no lines and the file was not looked at.
    pub no_lines_requested: bool,
}

impl ReadResult {
    /// A failed read.
    pub fn error(error: impl Into<String>) -> Self {
        Self { error: Some(error.into()), ..Self::default() }
    }

    /// A read of a whole file.
    pub fn data(file_data: FileData) -> Self {
        Self { file_data: Some(file_data), ..Self::default() }
    }
}

/// Result of [`Backend::write_file`](super::Backend::write_file), Python's
/// `WriteResult`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WriteResult {
    /// Why it failed.
    pub error: Option<String>,
    /// The file written.
    pub path: Option<String>,
    /// The change to the agent's state, for backends that keep files there.
    /// Python's `StateBackend` sends it to the graph itself
    /// (`CONFIG_KEY_SEND`); here the caller applies it, like the
    /// `files_update` of earlier Python versions.
    pub update: AgentUpdate,
}

impl WriteResult {
    /// A failed write.
    pub fn error(error: impl Into<String>) -> Self {
        Self { error: Some(error.into()), ..Self::default() }
    }

    /// A write of `path`.
    pub fn written(path: impl Into<String>, update: AgentUpdate) -> Self {
        Self { error: None, path: Some(path.into()), update }
    }
}

/// Result of [`Backend::edit`](super::Backend::edit), Python's `EditResult`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EditResult {
    /// Why it failed.
    pub error: Option<String>,
    /// The file changed.
    pub path: Option<String>,
    /// How many times the text was replaced.
    pub occurrences: Option<usize>,
    /// The change to the agent's state; see [`WriteResult::update`].
    pub update: AgentUpdate,
}

impl EditResult {
    /// A failed edit.
    pub fn error(error: impl Into<String>) -> Self {
        Self { error: Some(error.into()), ..Self::default() }
    }
}

/// Result of [`Backend::delete_file`](super::Backend::delete_file), Python's
/// `DeleteResult`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DeleteResult {
    /// Why it failed.
    pub error: Option<String>,
    /// The path deleted.
    pub path: Option<String>,
    /// The change to the agent's state; see [`WriteResult::update`].
    pub update: AgentUpdate,
}

/// Result of [`Backend::ls`](super::Backend::ls), Python's `LsResult`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LsResult {
    /// Why it failed.
    pub error: Option<String>,
    /// The entries, `None` on failure.
    pub entries: Option<Vec<FileInfo>>,
}

/// A line next to a grep match, Python's `ContextLine`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextLine {
    /// Line number, counted from 1.
    pub line: usize,
    /// The line.
    pub text: String,
}

/// One matching line, Python's `GrepMatch`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrepMatch {
    /// The file.
    pub path: String,
    /// Line number, counted from 1.
    pub line: usize,
    /// The line.
    pub text: String,
    /// Lines before it, when asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_before: Option<Vec<ContextLine>>,
    /// Lines after it, when asked for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_after: Option<Vec<ContextLine>>,
}

impl GrepMatch {
    /// A match without context.
    pub fn new(path: impl Into<String>, line: usize, text: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            line,
            text: text.into(),
            context_before: None,
            context_after: None,
        }
    }
}

/// Result of [`Backend::grep`](super::Backend::grep), Python's `GrepResult`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GrepResult {
    /// Why it failed.
    pub error: Option<String>,
    /// The matches; also those found before a search stopped early. `None`
    /// only when it failed outright.
    pub matches: Option<Vec<GrepMatch>>,
    /// The search stopped early, so `matches` is incomplete.
    pub truncated: bool,
}

/// Options of [`Backend::grep`](super::Backend::grep).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GrepOptions {
    /// Most matches over all files; more are reported as `truncated`.
    pub max_count: Option<usize>,
    /// Compares case-insensitively, still literally.
    pub ignore_case: bool,
}

/// Python's `_apply_grep_max_count`: enforces a cap after a search.
pub fn apply_grep_max_count(result: GrepResult, max_count: Option<usize>) -> GrepResult {
    match (&result.matches, max_count) {
        (Some(matches), Some(max)) if matches.len() > max => GrepResult {
            error: result.error,
            matches: Some(matches[..max].to_vec()),
            truncated: true,
        },
        _ => result,
    }
}

/// Why a [`GlobResult`] is incomplete, Python's `GlobTruncationReason`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlobTruncationReason {
    /// The walk ran out of time or matches.
    Budget,
    /// A directory could not be read.
    Unreadable,
    /// The sandbox cut the output.
    Transport,
}

/// Result of [`Backend::glob`](super::Backend::glob), Python's `GlobResult`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GlobResult {
    /// Why it failed.
    pub error: Option<String>,
    /// The files; also those found before a walk stopped early. `None` only
    /// when it failed outright.
    pub matches: Option<Vec<FileInfo>>,
    /// The walk stopped early.
    pub truncated: bool,
    /// Why it stopped early, if known.
    pub truncation_reason: Option<GlobTruncationReason>,
}

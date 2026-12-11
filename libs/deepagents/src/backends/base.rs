//! The interface.

use async_trait::async_trait;
use base64::Engine;
use langchain::agents::{AgentState, AgentUpdate};
use langchain::{Error, Result};
use langgraph::Context;

use super::SandboxBackend;
use super::protocol::{
    DeleteResult, EditResult, FileData, FileInfo, GlobResult, GrepMatch, GrepOptions, GrepResult,
    LsResult, ReadResult, WriteResult,
};
use super::sandbox::{FileDownloadResponse, FileOperationError, FileUploadResponse};
use super::utils::{
    FileType, GlobMatcher, casefold, get_backend_read_file_type, normalize_path,
    perform_string_replacement, relative_to_root, slice_read_response,
};
use crate::VirtualPath;

/// Files one search of the default [`Backend::grep`] and [`Backend::glob`]
/// looks at.
const MAX_SEARCHED_FILES: usize = 50_000;

/// The run that uses a backend.
#[derive(Clone, Copy)]
pub struct Run<'a> {
    /// State of the agent.
    pub state: &'a AgentState,
    /// The graph.
    pub context: &'a Context,
}

/// An entry of a directory.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Entry {
    /// Absolute path.
    pub path: VirtualPath,
    /// Whether it is a directory.
    pub is_dir: bool,
}

/// Keeps text files.
///
/// Directories exist because of the files in them. Error texts of
/// [`Error::Tool`](langchain::Error::Tool) are shown to the model.
#[async_trait]
pub trait Backend: Send + Sync {
    /// Lists a directory; empty if it does not exist.
    async fn list(&self, dir: &VirtualPath, run: Run<'_>) -> Result<Vec<Entry>>;

    /// Lists the files in and below a directory, or the file itself, in order.
    /// Returns at most `limit`.
    async fn files(
        &self,
        dir: &VirtualPath,
        limit: usize,
        run: Run<'_>,
    ) -> Result<Vec<VirtualPath>>;

    /// Reads a file.
    async fn read(&self, path: &VirtualPath, run: Run<'_>) -> Result<Option<String>>;

    /// Reads a file that may not be text, such as an image. By default only
    /// text files can be read.
    async fn read_bytes(&self, path: &VirtualPath, run: Run<'_>) -> Result<Option<Vec<u8>>> {
        Ok(self.read(path, run).await?.map(String::into_bytes))
    }

    /// Writes a file. Fails if it exists and `replace` is false.
    async fn write(
        &self,
        path: &VirtualPath,
        content: String,
        replace: bool,
        run: Run<'_>,
    ) -> Result<AgentUpdate>;

    /// Deletes a file, or a directory with everything in it.
    async fn delete(&self, path: &VirtualPath, run: Run<'_>) -> Result<AgentUpdate>;

    /// Writes a file that may not be text. By default only UTF-8 content can
    /// be written.
    async fn write_bytes(
        &self,
        path: &VirtualPath,
        content: Vec<u8>,
        replace: bool,
        run: Run<'_>,
    ) -> Result<AgentUpdate> {
        let text = String::from_utf8(content)
            .map_err(|_| Error::Tool("this storage keeps only text files".into()))?;
        self.write(path, text, replace, run).await
    }

    /// Where middleware keep what they move out of the conversation, such as
    /// `/conversation_history` and `/large_tool_results`, Python's
    /// `CompositeBackend.artifacts_root`. `/` except for a
    /// [`CompositeBackend`](super::CompositeBackend) given another.
    fn artifacts_root(&self) -> &str {
        "/"
    }

    /// The name `path` really has, through links, Python's
    /// `_resolve_real_path`; permissions are checked for both names. Fails
    /// when the path cannot be resolved. Backends without second names, the
    /// default, return `path`.
    fn real_path(&self, path: &VirtualPath) -> Result<VirtualPath> {
        Ok(path.clone())
    }

    /// This backend as a sandbox that can run commands, if it is one. Every
    /// [`SandboxBackend`] must return `Some(self)` here; the `execute` tool
    /// exists only then.
    fn as_sandbox(&self) -> Option<&dyn SandboxBackend> {
        None
    }

    /// Lists a directory with what is known of each entry, Python's
    /// `BackendProtocol.ls`. Directories end with `/`. By default built on
    /// [`list`](Self::list), without sizes and times.
    async fn ls(&self, path: &str, run: Run<'_>) -> Result<LsResult> {
        let dir = match VirtualPath::parse(path) {
            Ok(dir) => dir,
            Err(error) => {
                return tool_error(error)
                    .map(|error| LsResult { error: Some(error), entries: None });
            }
        };
        let entries = match self.list(&dir, run).await {
            Ok(entries) => entries,
            Err(error) => {
                return tool_error(error)
                    .map(|error| LsResult { error: Some(error), entries: None });
            }
        };
        let infos = entries
            .into_iter()
            .map(|entry| FileInfo {
                path: if entry.is_dir {
                    format!("{}/", entry.path)
                } else {
                    entry.path.to_string()
                },
                is_dir: Some(entry.is_dir),
                size: None,
                modified_at: None,
            })
            .collect();
        Ok(LsResult { error: None, entries: Some(infos) })
    }

    /// Reads lines `offset..offset + limit` of a text file, or a whole binary
    /// file as base64, Python's `BackendProtocol.read`. A negative `offset`
    /// reads from the start; a `limit` below one reads nothing.
    async fn read_file(
        &self,
        path: &str,
        offset: i64,
        limit: i64,
        run: Run<'_>,
    ) -> Result<ReadResult> {
        let file = match VirtualPath::parse(path) {
            Ok(file) => file,
            Err(error) => return tool_error(error).map(ReadResult::error),
        };
        if get_backend_read_file_type(path) != FileType::Text {
            return Ok(match self.read_bytes(&file, run).await {
                Ok(Some(bytes)) => ReadResult::data(FileData {
                    content: base64::engine::general_purpose::STANDARD.encode(bytes),
                    encoding: "base64".into(),
                    created_at: None,
                    modified_at: None,
                }),
                Ok(None) => ReadResult::error(format!("File '{path}' not found")),
                Err(error) => ReadResult::error(format!(
                    "Error reading file '{path}': {}",
                    tool_error(error)?
                )),
            });
        }
        Ok(match self.read(&file, run).await {
            Ok(Some(content)) => slice_read_response(
                &FileData {
                    content,
                    encoding: "utf-8".into(),
                    created_at: None,
                    modified_at: None,
                },
                offset,
                limit,
            ),
            Ok(None) => ReadResult::error(format!("File '{path}' not found")),
            Err(error) => {
                ReadResult::error(format!("Error reading file '{path}': {}", tool_error(error)?))
            }
        })
    }

    /// Creates or replaces a text file, Python's `BackendProtocol.write`.
    async fn write_file(&self, path: &str, content: String, run: Run<'_>) -> Result<WriteResult> {
        let file = match VirtualPath::parse(path) {
            Ok(file) => file,
            Err(error) => return tool_error(error).map(WriteResult::error),
        };
        Ok(match self.write(&file, content, true, run).await {
            Ok(update) => WriteResult::written(path, update),
            Err(error) => {
                WriteResult::error(format!("Error writing file '{path}': {}", tool_error(error)?))
            }
        })
    }

    /// Replaces exact text in a file, Python's `BackendProtocol.edit`.
    async fn edit(
        &self,
        path: &str,
        old: &str,
        new: &str,
        replace_all: bool,
        run: Run<'_>,
    ) -> Result<EditResult> {
        let file = match VirtualPath::parse(path) {
            Ok(file) => file,
            Err(error) => return tool_error(error).map(EditResult::error),
        };
        let content = match self.read(&file, run).await {
            Ok(Some(content)) => content,
            Ok(None) => return Ok(EditResult::error(format!("Error: File '{path}' not found"))),
            Err(error) => {
                return Ok(EditResult::error(format!(
                    "Error editing file '{path}': {}",
                    tool_error(error)?
                )));
            }
        };
        let (content, occurrences) =
            match perform_string_replacement(&content, old, new, replace_all) {
                Ok(done) => done,
                Err(error) => return Ok(EditResult::error(error)),
            };
        Ok(match self.write(&file, content, true, run).await {
            Ok(update) => EditResult {
                error: None,
                path: Some(path.to_owned()),
                occurrences: Some(occurrences),
                update,
            },
            Err(error) => {
                EditResult::error(format!("Error editing file '{path}': {}", tool_error(error)?))
            }
        })
    }

    /// Deletes a file, or a directory with everything in it, Python's
    /// `BackendProtocol.delete`.
    async fn delete_file(&self, path: &str, run: Run<'_>) -> Result<DeleteResult> {
        let file = match VirtualPath::parse(path) {
            Ok(file) => file,
            Err(error) => {
                return tool_error(error)
                    .map(|error| DeleteResult { error: Some(error), ..DeleteResult::default() });
            }
        };
        Ok(match self.delete(&file, run).await {
            Ok(update) => DeleteResult { error: None, path: Some(path.to_owned()), update },
            Err(error) => {
                let error = if FileOperationError::of(&error) == FileOperationError::FileNotFound {
                    format!("Error: File '{path}' not found")
                } else {
                    format!("Error deleting '{path}': {}", tool_error(error)?)
                };
                DeleteResult { error: Some(error), ..DeleteResult::default() }
            }
        })
    }

    /// Finds lines containing `pattern` literally, Python's
    /// `BackendProtocol.grep`. `glob` filters the files searched, as
    /// [`GlobMatcher`] does. By default every file is read.
    async fn grep(
        &self,
        pattern: &str,
        path: Option<&str>,
        glob: Option<&str>,
        options: GrepOptions,
        run: Run<'_>,
    ) -> Result<GrepResult> {
        search_files(self, pattern, path, glob, options, run).await
    }

    /// Finds files whose path below `path` matches `pattern`, Python's
    /// `BackendProtocol.glob`; see [`GlobMatcher`].
    async fn glob(&self, pattern: &str, path: Option<&str>, run: Run<'_>) -> Result<GlobResult> {
        glob_files(self, pattern, path, run).await
    }

    /// Writes files, replacing existing ones, Python's
    /// `BackendProtocol.upload_files`: one response per file, in order, and
    /// the change to the agent's state. Sandboxes use
    /// [`SandboxBackend::upload_files`].
    async fn upload(
        &self,
        files: Vec<(VirtualPath, Vec<u8>)>,
        run: Run<'_>,
    ) -> Result<(Vec<FileUploadResponse>, AgentUpdate)> {
        if let Some(sandbox) = self.as_sandbox() {
            return Ok((sandbox.upload_files(files).await?, AgentUpdate::default()));
        }
        let mut responses = Vec::with_capacity(files.len());
        let mut update = AgentUpdate::default();
        for (path, content) in files {
            let error = match self.write_bytes(&path, content, true, run).await {
                Ok(change) => {
                    update.merge(change);
                    None
                }
                Err(error) => Some(FileOperationError::of(&error)),
            };
            responses.push(FileUploadResponse { path, error });
        }
        Ok((responses, update))
    }

    /// Reads files, Python's `BackendProtocol.download_files`: one response
    /// per path, in order.
    async fn download(
        &self,
        paths: &[VirtualPath],
        run: Run<'_>,
    ) -> Result<Vec<FileDownloadResponse>> {
        if let Some(sandbox) = self.as_sandbox() {
            return sandbox.download_files(paths).await;
        }
        let mut responses = Vec::with_capacity(paths.len());
        for path in paths {
            let (content, error) = match self.read_bytes(path, run).await {
                Ok(Some(bytes)) => (Some(bytes), None),
                Ok(None) => (None, Some(FileOperationError::FileNotFound)),
                Err(error) => (None, Some(FileOperationError::of(&error))),
            };
            responses.push(FileDownloadResponse { path: path.clone(), content, error });
        }
        Ok(responses)
    }
}

/// [`Backend::grep`] by reading every file below `path`, as the default
/// does.
pub(crate) async fn search_files<B: Backend + ?Sized>(
    this: &B,
    pattern: &str,
    path: Option<&str>,
    glob: Option<&str>,
    options: GrepOptions,
    run: Run<'_>,
) -> Result<GrepResult> {
    let Ok(root) = normalize_path(path) else {
        return Ok(GrepResult { matches: Some(Vec::new()), ..GrepResult::default() });
    };
    let matcher = match glob.filter(|glob| !glob.is_empty()).map(GlobMatcher::new).transpose() {
        Ok(matcher) => matcher,
        Err(error) => return Ok(GrepResult { error: Some(error), ..GrepResult::default() }),
    };
    let Ok(dir) = VirtualPath::parse(&root) else {
        return Ok(GrepResult { matches: Some(Vec::new()), ..GrepResult::default() });
    };
    let needle = if options.ignore_case { casefold(pattern) } else { pattern.to_owned() };
    let mut matches = Vec::new();
    for file in this.files(&dir, MAX_SEARCHED_FILES, run).await? {
        if matcher.as_ref().is_some_and(|m| !m.is_match(relative_to_root(file.as_str(), &root))) {
            continue;
        }
        if get_backend_read_file_type(file.as_str()) != FileType::Text {
            continue;
        }
        let content = match this.read(&file, run).await {
            Ok(Some(content)) => content,
            Ok(None) | Err(Error::Tool(_)) => continue,
            Err(error) => return Err(error),
        };
        for (number, line) in content.split('\n').enumerate() {
            let line = line.strip_suffix('\r').unwrap_or(line);
            let found = if options.ignore_case {
                casefold(line).contains(&needle)
            } else {
                line.contains(&needle)
            };
            if !found {
                continue;
            }
            if options.max_count.is_some_and(|max| matches.len() >= max) {
                return Ok(GrepResult { error: None, matches: Some(matches), truncated: true });
            }
            matches.push(GrepMatch::new(file.as_str(), number + 1, line));
        }
    }
    Ok(GrepResult { error: None, matches: Some(matches), truncated: false })
}

/// [`Backend::glob`] over [`Backend::files`], as the default does.
pub(crate) async fn glob_files<B: Backend + ?Sized>(
    this: &B,
    pattern: &str,
    path: Option<&str>,
    run: Run<'_>,
) -> Result<GlobResult> {
    let matcher = match GlobMatcher::new(pattern) {
        Ok(matcher) => matcher,
        Err(error) => return Ok(GlobResult { error: Some(error), ..GlobResult::default() }),
    };
    let Ok(root) = normalize_path(path) else {
        return Ok(GlobResult { matches: Some(Vec::new()), ..GlobResult::default() });
    };
    let Ok(dir) = VirtualPath::parse(&root) else {
        return Ok(GlobResult { matches: Some(Vec::new()), ..GlobResult::default() });
    };
    let files = this.files(&dir, MAX_SEARCHED_FILES, run).await?;
    let truncated = files.len() >= MAX_SEARCHED_FILES;
    let matches = files
        .into_iter()
        .filter(|file| matcher.is_match(relative_to_root(file.as_str(), &root)))
        .map(|file| FileInfo {
            path: file.to_string(),
            is_dir: Some(false),
            size: None,
            modified_at: None,
        })
        .collect();
    Ok(GlobResult {
        error: None,
        matches: Some(matches),
        truncated,
        truncation_reason: truncated.then_some(super::protocol::GlobTruncationReason::Budget),
    })
}

/// The text of an error the model may see; other errors are passed on.
pub(crate) fn tool_error(error: Error) -> Result<String> {
    match error {
        Error::Tool(message) | Error::InvalidInput(message) => Ok(message),
        error => Err(error),
    }
}

/// Derives the entries of a directory from sorted file paths below it.
pub(super) fn entries(
    dir: &VirtualPath,
    files: impl IntoIterator<Item = VirtualPath>,
) -> Result<Vec<Entry>> {
    let mut entries = Vec::new();
    for file in files {
        let Some(rest) = file.within(dir) else { continue };
        let mut parts = rest.relative().splitn(2, '/');
        let Some(name) = parts.next().filter(|name| !name.is_empty()) else { continue };
        entries.push(Entry { path: dir.join(name)?, is_dir: parts.next().is_some() });
    }
    entries.sort();
    entries.dedup();
    Ok(entries)
}

/// A path below the artifacts root of a backend, Python's
/// `f"{artifacts_root.rstrip('/')}/{name}"`.
pub(crate) fn artifacts_path(backend: &dyn Backend, name: &str) -> String {
    format!("{}/{name}", backend.artifacts_root().trim_end_matches('/'))
}

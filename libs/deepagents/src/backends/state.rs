//! Files inside the conversation, Python's `StateBackend`.

use async_trait::async_trait;
use base64::Engine;
use langchain::agents::AgentUpdate;
use langchain::{Error, Result};
use serde_json::{Map, Value};

use super::base::{Backend, Entry, Run, entries};
use super::protocol::{
    DeleteResult, EditResult, FileData, FileInfo, GlobResult, GrepOptions, GrepResult, LsResult,
    ReadResult, WriteResult,
};
use super::sandbox::{FileDownloadResponse, FileOperationError, FileUploadResponse};
use super::utils::{
    FileType, copy_with_content, create_file_data, get_backend_read_file_type, glob_search_files,
    grep_matches_from_files, perform_string_replacement, slice_read_response, update_file_data,
};
use crate::VirtualPath;

pub(crate) const FILES: &str = "files";

/// Python's `_file_data_delta_reducer`, the reducer of the `DeltaChannel`
/// of `files`: each write maps paths to file data, `null` deleting a file.
fn reduce_files(state: Value, writes: Vec<Value>) -> langchain::Result<Value> {
    let mut files = match state {
        Value::Object(files) => files,
        _ => Map::new(),
    };
    for write in writes {
        let Value::Object(write) = write else { continue };
        for (path, data) in write {
            if data.is_null() {
                files.remove(&path);
            } else {
                files.insert(path, data);
            }
        }
    }
    Ok(Value::Object(files))
}

/// Two writes to `files` as one: the later wins for a path, deletions kept.
fn combine_files(earlier: Value, later: Value) -> Value {
    match (earlier, later) {
        (Value::Object(mut earlier), Value::Object(later)) => {
            earlier.extend(later);
            Value::Object(earlier)
        }
        (_, later) => later,
    }
}

/// Keeps `files` in a `DeltaChannel`, as Python's `FilesystemState`:
/// `Annotated[dict[str, FileData], DeltaChannel(_file_data_delta_reducer,
/// snapshot_frequency=50)]`.
pub(crate) fn register_files_channel() {
    langchain::agents::register_delta_reducer(
        FILES,
        langchain::agents::DeltaReducer {
            reduce: reduce_files,
            combine: combine_files,
            empty: Value::Object(Map::new()),
            snapshot_frequency: 50,
        },
    );
}

/// Keeps files in the agent's state, under `files`, as Python's
/// `StateBackend` does: each path maps to a [`FileData`] object
/// (`{"content", "encoding", "created_at", "modified_at"}`), so state written
/// by either library can be read by the other. They are saved with the
/// conversation, shared with subagents, and never touch the disk of the host.
#[derive(Debug, Clone, Copy, Default)]
pub struct StateBackend;

fn stored<'a>(run: Run<'a>) -> Option<&'a Map<String, Value>> {
    run.state.data.get(FILES)?.as_object()
}

/// The files, in the order they were added, as Python's dict.
fn all_files(run: Run<'_>) -> Vec<(String, FileData)> {
    stored(run)
        .into_iter()
        .flatten()
        .filter_map(|(path, value)| Some((path.clone(), FileData::from_value(value)?)))
        .collect()
}

fn get(path: &str, run: Run<'_>) -> Option<FileData> {
    FileData::from_value(stored(run)?.get(path)?)
}

fn paths(dir: &VirtualPath, run: Run<'_>) -> Vec<VirtualPath> {
    let all = stored(run).into_iter().flat_map(Map::keys);
    let mut paths: Vec<_> = all
        .filter_map(|path| VirtualPath::parse(path).ok())
        .filter(|path| path.within(dir).is_some())
        .collect();
    paths.sort();
    paths
}

/// Python's `_send_files_update`: a change merged into `files`, `null`
/// deleting a file.
fn change(files: impl IntoIterator<Item = (String, Value)>) -> AgentUpdate {
    let files: Map<_, _> = files.into_iter().collect();
    AgentUpdate::default().with_data(FILES, Value::Object(files))
}

/// Python's `StateBackend.write` for text.
fn write_text(path: &str, content: String, run: Run<'_>) -> FileData {
    let mut data = match get(path, run) {
        Some(existing) => update_file_data(&existing, content),
        None => create_file_data(content, None, "utf-8"),
    };
    data.encoding = "utf-8".into();
    data
}

#[async_trait]
impl Backend for StateBackend {
    async fn list(&self, dir: &VirtualPath, run: Run<'_>) -> Result<Vec<Entry>> {
        entries(dir, paths(dir, run))
    }

    async fn files(
        &self,
        dir: &VirtualPath,
        limit: usize,
        run: Run<'_>,
    ) -> Result<Vec<VirtualPath>> {
        let mut paths = paths(dir, run);
        paths.truncate(limit);
        Ok(paths)
    }

    async fn read(&self, path: &VirtualPath, run: Run<'_>) -> Result<Option<String>> {
        match get(path.as_str(), run) {
            Some(data) if data.is_binary() => {
                Err(Error::Tool("this is a binary file, not text".into()))
            }
            Some(data) => Ok(Some(data.content)),
            None => Ok(None),
        }
    }

    async fn read_bytes(&self, path: &VirtualPath, run: Run<'_>) -> Result<Option<Vec<u8>>> {
        let Some(data) = get(path.as_str(), run) else { return Ok(None) };
        if data.is_binary() {
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(data.content.as_bytes())
                .map_err(|_| Error::Tool("the stored file is not valid base64".into()))?;
            return Ok(Some(bytes));
        }
        Ok(Some(data.content.into_bytes()))
    }

    async fn write(
        &self,
        path: &VirtualPath,
        content: String,
        replace: bool,
        run: Run<'_>,
    ) -> Result<AgentUpdate> {
        if !replace && stored(run).is_some_and(|files| files.contains_key(path.as_str())) {
            return Err(Error::Tool("the file already exists".into()));
        }
        let data = write_text(path.as_str(), content, run);
        Ok(change([(path.as_str().to_owned(), data.to_value())]))
    }

    /// Text stays text; other content is kept as base64, as Python's
    /// `upload_files` does.
    async fn write_bytes(
        &self,
        path: &VirtualPath,
        content: Vec<u8>,
        replace: bool,
        run: Run<'_>,
    ) -> Result<AgentUpdate> {
        if !replace && stored(run).is_some_and(|files| files.contains_key(path.as_str())) {
            return Err(Error::Tool("the file already exists".into()));
        }
        let created_at = get(path.as_str(), run).and_then(|data| data.created_at);
        let data = match String::from_utf8(content) {
            Ok(text) => create_file_data(text, created_at, "utf-8"),
            Err(error) => create_file_data(
                base64::engine::general_purpose::STANDARD.encode(error.into_bytes()),
                created_at,
                "base64",
            ),
        };
        Ok(change([(path.as_str().to_owned(), data.to_value())]))
    }

    async fn delete(&self, path: &VirtualPath, run: Run<'_>) -> Result<AgentUpdate> {
        let paths = paths(path, run);
        if paths.is_empty() {
            return Err(Error::Tool("there is no such file".into()));
        }
        Ok(change(paths.into_iter().map(|path| (path.as_str().to_owned(), Value::Null))))
    }

    /// Python's `StateBackend.ls`: direct children with their sizes; a
    /// directory that does not exist is empty.
    async fn ls(&self, path: &str, run: Run<'_>) -> Result<LsResult> {
        let prefix = if path.ends_with('/') { path.to_owned() } else { format!("{path}/") };
        let mut infos = Vec::new();
        let mut dirs = std::collections::BTreeSet::new();
        for (file, data) in all_files(run) {
            let Some(relative) = file.strip_prefix(&prefix) else { continue };
            if let Some((dir, _)) = relative.split_once('/') {
                dirs.insert(format!("{prefix}{dir}/"));
                continue;
            }
            let size = data.content.len() as u64;
            infos.push(FileInfo::new(file, false, size, data.modified_at.unwrap_or_default()));
        }
        infos.extend(dirs.into_iter().map(|dir| FileInfo::new(dir, true, 0, String::new())));
        infos.sort_by(|a, b| a.path.cmp(&b.path));
        Ok(LsResult { error: None, entries: Some(infos) })
    }

    /// Python's `StateBackend.read`.
    async fn read_file(
        &self,
        path: &str,
        offset: i64,
        limit: i64,
        run: Run<'_>,
    ) -> Result<ReadResult> {
        let Some(data) = get(path, run) else {
            return Ok(ReadResult::error(format!("File '{path}' not found")));
        };
        if get_backend_read_file_type(path) != FileType::Text {
            let content = data.content.clone();
            return Ok(ReadResult::data(copy_with_content(&data, content)));
        }
        Ok(slice_read_response(&data, offset, limit))
    }

    /// Python's `StateBackend.write`: created or replaced, as UTF-8.
    async fn write_file(&self, path: &str, content: String, run: Run<'_>) -> Result<WriteResult> {
        let data = write_text(path, content, run);
        Ok(WriteResult::written(path, change([(path.to_owned(), data.to_value())])))
    }

    /// Python's `StateBackend.edit`.
    async fn edit(
        &self,
        path: &str,
        old: &str,
        new: &str,
        replace_all: bool,
        run: Run<'_>,
    ) -> Result<EditResult> {
        let Some(data) = get(path, run) else {
            return Ok(EditResult::error(format!("Error: File '{path}' not found")));
        };
        if data.is_binary() {
            return Ok(EditResult::error(
                "Error: Cannot edit binary files with text replacements.",
            ));
        }
        Ok(match perform_string_replacement(&data.content, old, new, replace_all) {
            Err(error) => EditResult::error(error),
            Ok((content, occurrences)) => {
                let data = update_file_data(&data, content);
                EditResult {
                    error: None,
                    path: Some(path.to_owned()),
                    occurrences: Some(occurrences),
                    update: change([(path.to_owned(), data.to_value())]),
                }
            }
        })
    }

    /// Python's `StateBackend.delete`: the path and everything below it.
    async fn delete_file(&self, path: &str, run: Run<'_>) -> Result<DeleteResult> {
        let base = path.trim_end_matches('/');
        let prefix = format!("{base}/");
        let doomed: Vec<String> = stored(run)
            .into_iter()
            .flat_map(Map::keys)
            .filter(|key| *key == base || key.starts_with(&prefix))
            .cloned()
            .collect();
        if doomed.is_empty() {
            return Ok(DeleteResult {
                error: Some(format!("Error: File '{path}' not found")),
                ..DeleteResult::default()
            });
        }
        Ok(DeleteResult {
            error: None,
            path: Some(path.to_owned()),
            update: change(doomed.into_iter().map(|key| (key, Value::Null))),
        })
    }

    /// Python's `StateBackend.grep`.
    async fn grep(
        &self,
        pattern: &str,
        path: Option<&str>,
        glob: Option<&str>,
        options: GrepOptions,
        run: Run<'_>,
    ) -> Result<GrepResult> {
        Ok(grep_matches_from_files(&all_files(run), pattern, path.or(Some("/")), glob, options))
    }

    /// Python's `StateBackend.glob`: the most recently changed first.
    async fn glob(&self, pattern: &str, path: Option<&str>, run: Run<'_>) -> Result<GlobResult> {
        Ok(match glob_search_files(&all_files(run), pattern, path) {
            Ok(matches) => GlobResult { matches: Some(matches), ..GlobResult::default() },
            Err(error) => GlobResult { error: Some(error), ..GlobResult::default() },
        })
    }

    /// Python's `StateBackend.upload_files`: UTF-8 content as text, other
    /// content as base64, keeping the creation time of a replaced file.
    async fn upload(
        &self,
        files: Vec<(VirtualPath, Vec<u8>)>,
        run: Run<'_>,
    ) -> Result<(Vec<FileUploadResponse>, AgentUpdate)> {
        let mut responses = Vec::with_capacity(files.len());
        let mut changed = Vec::new();
        for (path, content) in files {
            let created_at = get(path.as_str(), run).and_then(|data| data.created_at);
            let data = match String::from_utf8(content) {
                Ok(text) => create_file_data(text, created_at, "utf-8"),
                Err(error) => create_file_data(
                    base64::engine::general_purpose::STANDARD.encode(error.into_bytes()),
                    created_at,
                    "base64",
                ),
            };
            changed.push((path.as_str().to_owned(), data.to_value()));
            responses.push(FileUploadResponse { path, error: None });
        }
        let update = if changed.is_empty() { AgentUpdate::default() } else { change(changed) };
        Ok((responses, update))
    }

    /// Python's `StateBackend.download_files`.
    async fn download(
        &self,
        paths: &[VirtualPath],
        run: Run<'_>,
    ) -> Result<Vec<FileDownloadResponse>> {
        Ok(paths
            .iter()
            .map(|path| match get(path.as_str(), run) {
                None => FileDownloadResponse {
                    path: path.clone(),
                    content: None,
                    error: Some(FileOperationError::FileNotFound),
                },
                Some(data) => {
                    let content = if data.is_binary() {
                        base64::engine::general_purpose::STANDARD
                            .decode(data.content.as_bytes())
                            .ok()
                    } else {
                        Some(data.content.into_bytes())
                    };
                    let error = content.is_none().then_some(FileOperationError::Failed);
                    FileDownloadResponse { path: path.clone(), content, error }
                }
            })
            .collect())
    }
}

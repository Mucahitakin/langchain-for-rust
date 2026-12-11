//! Files in long-term memory, Python's `StoreBackend`.

use std::sync::Arc;

use async_trait::async_trait;
use base64::Engine;
use langchain::agents::AgentUpdate;
use langchain::{Error, Result};
use langgraph::{Context, Store};
use serde_json::{Map, Value};

use super::base::{Backend, Entry, Run, entries};
use super::protocol::{
    DeleteResult, EditResult, FileData, FileInfo, GlobResult, GrepOptions, GrepResult, LsResult,
    ReadResult, WriteResult,
};
use super::sandbox::{FileDownloadResponse, FileOperationError, FileUploadResponse};
use super::utils::{
    FileType, create_file_data, get_backend_read_file_type, glob_search_files,
    grep_matches_from_files, perform_string_replacement, slice_read_response, update_file_data,
};
use crate::VirtualPath;

type Namespace = dyn Fn(&Context) -> Result<Vec<String>> + Send + Sync;

/// Items fetched per page, Python's `_search_store_paginated(page_size=100)`.
const PAGE: usize = 100;

/// Keeps files in the agent's [`Store`], where other conversations find them.
///
/// Each file is an item keyed by its path whose value is Python's `FileData`
/// (`{"content", "encoding", "created_at", "modified_at"}`), as Python's
/// `StoreBackend` keeps it; content stored as a list of lines by earlier
/// versions is read too.
#[derive(Clone)]
pub struct StoreBackend(Arc<Namespace>);

impl StoreBackend {
    /// Creates a backend. `namespace` decides whose files a run sees; take the
    /// user from [`Context::context`], which the model cannot influence. Each
    /// part must be non-empty and use only letters, digits, and `-_.@+:~`.
    pub fn new(
        namespace: impl Fn(&Context) -> Result<Vec<String>> + Send + Sync + 'static,
    ) -> Self {
        Self(Arc::new(namespace))
    }

    fn open<'a>(&self, run: Run<'a>) -> Result<(&'a Arc<dyn Store>, Vec<String>)> {
        let missing = || {
            Error::Config(
                "StoreBackend must be used inside a LangGraph graph execution (e.g. via \
                 create_deep_agent), or initialized with an explicit store and namespace"
                    .into(),
            )
        };
        let namespace = validate_namespace((self.0)(run.context)?)?;
        Ok((run.context.store().ok_or_else(missing)?, namespace))
    }

    /// Every item of the namespace and those below it, as Python's
    /// `_search_store_paginated`, as files.
    async fn all_files(&self, run: Run<'_>) -> Result<Vec<(String, FileData)>> {
        let (store, namespace) = self.open(run)?;
        let mut found = Vec::new();
        for page in 0.. {
            let items = store.search(&namespace, PAGE, page * PAGE).await?;
            let last = items.len() < PAGE;
            found.extend(
                items
                    .into_iter()
                    .filter_map(|item| Some((item.key.clone(), file_data(&item.value)?))),
            );
            if last {
                break;
            }
        }
        Ok(found)
    }

    async fn get(&self, path: &str, run: Run<'_>) -> Result<Option<Result<FileData, String>>> {
        let (store, namespace) = self.open(run)?;
        let Some(item) = store.get(&namespace, path).await? else { return Ok(None) };
        Ok(Some(file_data(&item.value).ok_or_else(|| {
            let keys: Vec<&String> =
                item.value.as_object().into_iter().flat_map(Map::keys).collect();
            format!("Store item does not contain valid content field. Got: dict_keys({keys:?})")
        })))
    }

    async fn put(&self, path: &str, data: &FileData, run: Run<'_>) -> Result<()> {
        let (store, namespace) = self.open(run)?;
        store.put(&namespace, path, data.to_value()).await
    }
}

/// Python's `_validate_namespace`.
fn validate_namespace(namespace: Vec<String>) -> Result<Vec<String>> {
    if namespace.is_empty() {
        return Err(Error::Config("Namespace tuple must not be empty.".into()));
    }
    for (i, part) in namespace.iter().enumerate() {
        if part.is_empty() {
            return Err(Error::Config(format!(
                "Namespace component at index {i} must not be empty."
            )));
        }
        if !part.chars().all(|c| c.is_ascii_alphanumeric() || "-_.@+:~".contains(c)) {
            return Err(Error::Config(format!(
                "Namespace component at index {i} contains disallowed characters: {}. Only \
                 alphanumeric characters, hyphens, underscores, dots, @, +, colons, and tildes \
                 are allowed.",
                super::utils::py_str_repr(part)
            )));
        }
    }
    Ok(namespace)
}

/// Python's `_convert_store_item_to_file_data`.
fn file_data(value: &Value) -> Option<FileData> {
    match value.get("content")? {
        Value::String(_) | Value::Array(_) => serde_json::from_value(value.clone()).ok(),
        _ => None,
    }
}

/// Python's `_encode_upload`: text unless it is not UTF-8 or holds NUL.
fn encode_upload(content: Vec<u8>) -> (String, &'static str) {
    if !content.contains(&0) {
        match String::from_utf8(content) {
            Ok(text) => return (text, "utf-8"),
            Err(error) => {
                return (
                    base64::engine::general_purpose::STANDARD.encode(error.into_bytes()),
                    "base64",
                );
            }
        }
    }
    (base64::engine::general_purpose::STANDARD.encode(content), "base64")
}

fn decode(data: FileData) -> Result<Vec<u8>> {
    if data.is_binary() {
        return base64::engine::general_purpose::STANDARD
            .decode(data.content.as_bytes())
            .map_err(|_| Error::Tool("the stored file is not valid base64".into()));
    }
    Ok(data.content.into_bytes())
}

#[async_trait]
impl Backend for StoreBackend {
    async fn list(&self, dir: &VirtualPath, run: Run<'_>) -> Result<Vec<Entry>> {
        entries(dir, self.files(dir, usize::MAX, run).await?)
    }

    async fn files(
        &self,
        dir: &VirtualPath,
        limit: usize,
        run: Run<'_>,
    ) -> Result<Vec<VirtualPath>> {
        let mut found: Vec<VirtualPath> = self
            .all_files(run)
            .await?
            .into_iter()
            .filter_map(|(key, _)| VirtualPath::parse(&key).ok())
            .filter(|path| path.within(dir).is_some())
            .collect();
        found.sort();
        found.dedup();
        found.truncate(limit);
        Ok(found)
    }

    async fn read(&self, path: &VirtualPath, run: Run<'_>) -> Result<Option<String>> {
        match self.get(path.as_str(), run).await? {
            None => Ok(None),
            Some(Err(error)) => Err(Error::Tool(error)),
            Some(Ok(data)) if data.is_binary() => {
                Err(Error::Tool("this is a binary file, not text".into()))
            }
            Some(Ok(data)) => Ok(Some(data.content)),
        }
    }

    async fn read_bytes(&self, path: &VirtualPath, run: Run<'_>) -> Result<Option<Vec<u8>>> {
        match self.get(path.as_str(), run).await? {
            None => Ok(None),
            Some(Err(error)) => Err(Error::Tool(error)),
            Some(Ok(data)) => decode(data).map(Some),
        }
    }

    async fn write(
        &self,
        path: &VirtualPath,
        content: String,
        replace: bool,
        run: Run<'_>,
    ) -> Result<AgentUpdate> {
        let existing = self.get(path.as_str(), run).await?;
        if !replace && existing.is_some() {
            return Err(Error::Tool("the file already exists".into()));
        }
        let mut data = match existing {
            Some(Ok(existing)) => update_file_data(&existing, content),
            _ => create_file_data(content, None, "utf-8"),
        };
        data.encoding = "utf-8".into();
        self.put(path.as_str(), &data, run).await?;
        Ok(AgentUpdate::default())
    }

    async fn write_bytes(
        &self,
        path: &VirtualPath,
        content: Vec<u8>,
        replace: bool,
        run: Run<'_>,
    ) -> Result<AgentUpdate> {
        if !replace && self.get(path.as_str(), run).await?.is_some() {
            return Err(Error::Tool("the file already exists".into()));
        }
        let (content, encoding) = encode_upload(content);
        self.put(path.as_str(), &create_file_data(content, None, encoding), run).await?;
        Ok(AgentUpdate::default())
    }

    async fn delete(&self, path: &VirtualPath, run: Run<'_>) -> Result<AgentUpdate> {
        let result = self.delete_file(path.as_str(), run).await?;
        match result.error {
            Some(_) => Err(Error::Tool("there is no such file".into())),
            None => Ok(AgentUpdate::default()),
        }
    }

    /// Python's `StoreBackend.ls`.
    async fn ls(&self, path: &str, run: Run<'_>) -> Result<LsResult> {
        let prefix = if path.ends_with('/') { path.to_owned() } else { format!("{path}/") };
        let mut infos = Vec::new();
        let mut dirs = std::collections::BTreeSet::new();
        for (file, data) in self.all_files(run).await? {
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

    /// Python's `StoreBackend.read`.
    async fn read_file(
        &self,
        path: &str,
        offset: i64,
        limit: i64,
        run: Run<'_>,
    ) -> Result<ReadResult> {
        Ok(match self.get(path, run).await? {
            None => ReadResult::error(format!("File '{path}' not found")),
            Some(Err(error)) => ReadResult::error(error),
            Some(Ok(data)) if get_backend_read_file_type(path) != FileType::Text => {
                ReadResult::data(data)
            }
            Some(Ok(data)) => slice_read_response(&data, offset, limit),
        })
    }

    /// Python's `StoreBackend.write`.
    async fn write_file(&self, path: &str, content: String, run: Run<'_>) -> Result<WriteResult> {
        let mut data = match self.get(path, run).await? {
            Some(Ok(existing)) => update_file_data(&existing, content),
            Some(Err(error)) => return Err(Error::Tool(error)),
            None => create_file_data(content, None, "utf-8"),
        };
        data.encoding = "utf-8".into();
        self.put(path, &data, run).await?;
        Ok(WriteResult::written(path, AgentUpdate::default()))
    }

    /// Python's `StoreBackend.edit`.
    async fn edit(
        &self,
        path: &str,
        old: &str,
        new: &str,
        replace_all: bool,
        run: Run<'_>,
    ) -> Result<EditResult> {
        let data = match self.get(path, run).await? {
            None => return Ok(EditResult::error(format!("Error: File '{path}' not found"))),
            Some(Err(error)) => return Ok(EditResult::error(format!("Error: {error}"))),
            Some(Ok(data)) => data,
        };
        if data.is_binary() {
            return Ok(EditResult::error(
                "Error: Cannot edit binary files with text replacements.",
            ));
        }
        let (content, occurrences) =
            match perform_string_replacement(&data.content, old, new, replace_all) {
                Ok(done) => done,
                Err(error) => return Ok(EditResult::error(error)),
            };
        self.put(path, &update_file_data(&data, content), run).await?;
        Ok(EditResult {
            error: None,
            path: Some(path.to_owned()),
            occurrences: Some(occurrences),
            update: AgentUpdate::default(),
        })
    }

    /// Python's `StoreBackend.delete`: the key and every key below it.
    async fn delete_file(&self, path: &str, run: Run<'_>) -> Result<DeleteResult> {
        let base = path.trim_end_matches('/');
        let prefix = format!("{base}/");
        let doomed: Vec<String> = self
            .all_files(run)
            .await?
            .into_iter()
            .map(|(key, _)| key)
            .filter(|key| key == base || key.starts_with(&prefix))
            .collect();
        if doomed.is_empty() {
            return Ok(DeleteResult {
                error: Some(format!("Error: File '{path}' not found")),
                ..DeleteResult::default()
            });
        }
        let (store, namespace) = self.open(run)?;
        for key in doomed {
            store.delete(&namespace, &key).await?;
        }
        Ok(DeleteResult {
            error: None,
            path: Some(path.to_owned()),
            update: AgentUpdate::default(),
        })
    }

    /// Python's `StoreBackend.grep`.
    async fn grep(
        &self,
        pattern: &str,
        path: Option<&str>,
        glob: Option<&str>,
        options: GrepOptions,
        run: Run<'_>,
    ) -> Result<GrepResult> {
        Ok(grep_matches_from_files(&self.all_files(run).await?, pattern, path, glob, options))
    }

    /// Python's `StoreBackend.glob`.
    async fn glob(&self, pattern: &str, path: Option<&str>, run: Run<'_>) -> Result<GlobResult> {
        Ok(match glob_search_files(&self.all_files(run).await?, pattern, path) {
            Ok(matches) => GlobResult { matches: Some(matches), ..GlobResult::default() },
            Err(error) => GlobResult { error: Some(error), ..GlobResult::default() },
        })
    }

    /// Python's `StoreBackend.upload_files`.
    async fn upload(
        &self,
        files: Vec<(VirtualPath, Vec<u8>)>,
        run: Run<'_>,
    ) -> Result<(Vec<FileUploadResponse>, AgentUpdate)> {
        let mut responses = Vec::with_capacity(files.len());
        for (path, content) in files {
            let (content, encoding) = encode_upload(content);
            self.put(path.as_str(), &create_file_data(content, None, encoding), run).await?;
            responses.push(FileUploadResponse { path, error: None });
        }
        Ok((responses, AgentUpdate::default()))
    }

    /// Python's `StoreBackend.download_files`.
    async fn download(
        &self,
        paths: &[VirtualPath],
        run: Run<'_>,
    ) -> Result<Vec<FileDownloadResponse>> {
        let mut responses = Vec::with_capacity(paths.len());
        for path in paths {
            let (content, error) = match self.get(path.as_str(), run).await? {
                None => (None, Some(FileOperationError::FileNotFound)),
                Some(Err(_)) => (None, Some(FileOperationError::Failed)),
                Some(Ok(data)) => match decode(data) {
                    Ok(bytes) => (Some(bytes), None),
                    Err(_) => (None, Some(FileOperationError::Failed)),
                },
            };
            responses.push(FileDownloadResponse { path: path.clone(), content, error });
        }
        Ok(responses)
    }
}

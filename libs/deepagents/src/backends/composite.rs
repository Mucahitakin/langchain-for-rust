//! Several backends in one tree.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use langchain::agents::AgentUpdate;
use langchain::{Error, Result};

use super::base::{Backend, Entry, Run, glob_files, search_files};
use super::protocol::{
    DeleteResult, EditResult, FileInfo, GlobResult, GrepOptions, GrepResult, LsResult, ReadResult,
    WriteResult,
};
use super::sandbox::{
    FileDownloadResponse, FileOperationError, FileUploadResponse, SandboxBackend,
};
use crate::VirtualPath;
use crate::execute::ExecuteResponse;

/// Sends paths to different backends, for example `/memories` to a
/// [`StoreBackend`](super::StoreBackend) and the rest to the conversation.
///
/// Use at most one [`StateBackend`](super::StateBackend); two would share their
/// files.
#[derive(Clone)]
pub struct CompositeBackend {
    default: Arc<dyn Backend>,
    /// Longest first.
    routes: Vec<(VirtualPath, Arc<dyn Backend>)>,
    artifacts_root: String,
}

impl CompositeBackend {
    /// Creates a backend that sends everything to `default`.
    pub fn new(default: Arc<dyn Backend>) -> Self {
        Self { default, routes: Vec::new(), artifacts_root: "/".into() }
    }

    /// Puts what middleware move out of the conversation, such as
    /// `/conversation_history`, `/large_tool_results`, and `/blobs`, below
    /// this directory instead of `/`, Python's `artifacts_root`; for example
    /// a routed directory, to keep them in another backend.
    pub fn with_artifacts_root(mut self, root: &str) -> Result<Self> {
        self.artifacts_root = VirtualPath::parse(root)?.as_str().to_owned();
        Ok(self)
    }

    /// Sends a directory to another backend, which sees it as its `/`. The
    /// longest matching directory wins.
    pub fn route(mut self, dir: &str, backend: Arc<dyn Backend>) -> Result<Self> {
        let dir = VirtualPath::parse(dir)?;
        if dir == VirtualPath::root() || self.routes.iter().any(|(other, _)| *other == dir) {
            return Err(Error::Config(format!("`{dir}` is already routed")));
        }
        self.routes.push((dir, backend));
        self.routes.sort_by_key(|(dir, _)| std::cmp::Reverse(dir.as_str().len()));
        Ok(self)
    }

    /// Finds the backend, where it is mounted, and the path inside it.
    fn find(&self, path: &VirtualPath) -> (&Arc<dyn Backend>, VirtualPath, VirtualPath) {
        for (dir, backend) in &self.routes {
            if let Some(inner) = path.within(dir) {
                return (backend, dir.clone(), inner);
            }
        }
        (&self.default, VirtualPath::root(), path.clone())
    }

    /// Backends mounted strictly below a directory.
    fn below(&self, dir: &VirtualPath) -> impl Iterator<Item = &(VirtualPath, Arc<dyn Backend>)> {
        self.routes.iter().filter(move |(route, _)| route != dir && route.within(dir).is_some())
    }

    /// The one backend that holds everything below `path`, if no other is
    /// mounted below it: the backend, its mount, and the path inside it.
    fn single(&self, path: &str) -> Option<(&Arc<dyn Backend>, VirtualPath, String)> {
        let path = VirtualPath::parse(path).ok()?;
        if self.below(&path).next().is_some() {
            return None;
        }
        let (backend, mount, inner) = self.find(&path);
        Some((backend, mount, inner.as_str().to_owned()))
    }

    /// Whether a path reported by the backend at `mount` really belongs to it.
    fn visible(&self, path: &VirtualPath, mount: &VirtualPath) -> bool {
        self.find(path).1 == *mount
    }
}

#[async_trait]
impl Backend for CompositeBackend {
    async fn list(&self, dir: &VirtualPath, run: Run<'_>) -> Result<Vec<Entry>> {
        let (backend, mount, inner) = self.find(dir);
        let mut entries = Vec::new();
        for entry in backend.list(&inner, run).await? {
            let path = mount.join(entry.path.relative())?;
            if self.visible(&path, &mount) {
                entries.push(Entry { path, ..entry });
            }
        }
        for (route, _) in self.below(dir) {
            if let Some(rest) = route.within(dir) {
                let name = rest.relative().split('/').next().unwrap_or_default();
                entries.push(Entry { path: dir.join(name)?, is_dir: true });
            }
        }
        entries.sort();
        entries.dedup();
        Ok(entries)
    }

    async fn files(
        &self,
        dir: &VirtualPath,
        limit: usize,
        run: Run<'_>,
    ) -> Result<Vec<VirtualPath>> {
        let (backend, mount, inner) = self.find(dir);
        let mut found = Vec::new();
        for file in backend.files(&inner, limit, run).await? {
            let path = mount.join(file.relative())?;
            if self.visible(&path, &mount) {
                found.push(path);
            }
        }
        for (route, backend) in self.below(dir) {
            for file in backend.files(&VirtualPath::root(), limit, run).await? {
                let path = route.join(file.relative())?;
                if self.visible(&path, route) {
                    found.push(path);
                }
            }
        }
        found.sort();
        found.truncate(limit);
        Ok(found)
    }

    async fn read(&self, path: &VirtualPath, run: Run<'_>) -> Result<Option<String>> {
        let (backend, _, inner) = self.find(path);
        backend.read(&inner, run).await
    }

    async fn read_bytes(&self, path: &VirtualPath, run: Run<'_>) -> Result<Option<Vec<u8>>> {
        let (backend, _, inner) = self.find(path);
        backend.read_bytes(&inner, run).await
    }

    async fn write(
        &self,
        path: &VirtualPath,
        content: String,
        replace: bool,
        run: Run<'_>,
    ) -> Result<AgentUpdate> {
        let (backend, _, inner) = self.find(path);
        backend.write(&inner, content, replace, run).await
    }

    async fn delete(&self, path: &VirtualPath, run: Run<'_>) -> Result<AgentUpdate> {
        if self.below(path).next().is_some() {
            return Err(Error::Tool("this directory holds other storage; empty that first".into()));
        }
        let (backend, _, inner) = self.find(path);
        if inner == VirtualPath::root() {
            return Err(Error::Tool("this directory cannot be deleted as a whole".into()));
        }
        backend.delete(&inner, run).await
    }

    async fn write_bytes(
        &self,
        path: &VirtualPath,
        content: Vec<u8>,
        replace: bool,
        run: Run<'_>,
    ) -> Result<AgentUpdate> {
        let (backend, _, inner) = self.find(path);
        backend.write_bytes(&inner, content, replace, run).await
    }

    fn artifacts_root(&self) -> &str {
        &self.artifacts_root
    }

    /// Python's `CompositeBackend.ls`: the routed backend's entries, with
    /// the mounted directories below the path.
    async fn ls(&self, path: &str, run: Run<'_>) -> Result<LsResult> {
        let Ok(dir) = VirtualPath::parse(path) else {
            return Ok(LsResult {
                error: Some(format!("Path '{path}': invalid_path")),
                entries: None,
            });
        };
        let (backend, mount, inner) = self.find(&dir);
        let mut result = backend.ls(inner.as_str(), run).await?;
        if let Some(entries) = &mut result.entries {
            for entry in entries.iter_mut() {
                entry.path = remount(&mount, &entry.path);
            }
            entries.retain(|entry| {
                VirtualPath::parse(entry.path.trim_end_matches('/'))
                    .is_ok_and(|path| self.visible(&path, &mount))
            });
            for (route, _) in self.below(&dir) {
                if let Some(rest) = route.within(&dir) {
                    let name = rest.relative().split('/').next().unwrap_or_default();
                    let shown = format!("{}/", dir.join(name)?);
                    if !entries.iter().any(|entry| entry.path == shown) {
                        entries.push(FileInfo::new(shown, true, 0, String::new()));
                    }
                }
            }
            entries.sort_by(|a, b| a.path.cmp(&b.path));
        }
        Ok(result)
    }

    async fn read_file(
        &self,
        path: &str,
        offset: i64,
        limit: i64,
        run: Run<'_>,
    ) -> Result<ReadResult> {
        let Ok(file) = VirtualPath::parse(path) else {
            return Ok(ReadResult::error(format!("File '{path}' not found")));
        };
        let (backend, _, inner) = self.find(&file);
        backend.read_file(inner.as_str(), offset, limit, run).await
    }

    async fn write_file(&self, path: &str, content: String, run: Run<'_>) -> Result<WriteResult> {
        let Ok(file) = VirtualPath::parse(path) else {
            return Ok(WriteResult::error(format!("Error writing file '{path}': invalid path")));
        };
        let (backend, _, inner) = self.find(&file);
        let mut result = backend.write_file(inner.as_str(), content, run).await?;
        if result.error.is_none() {
            result.path = Some(path.to_owned());
        }
        Ok(result)
    }

    async fn edit(
        &self,
        path: &str,
        old: &str,
        new: &str,
        replace_all: bool,
        run: Run<'_>,
    ) -> Result<EditResult> {
        let Ok(file) = VirtualPath::parse(path) else {
            return Ok(EditResult::error(format!("Error: File '{path}' not found")));
        };
        let (backend, _, inner) = self.find(&file);
        let mut result = backend.edit(inner.as_str(), old, new, replace_all, run).await?;
        if result.error.is_none() {
            result.path = Some(path.to_owned());
        }
        Ok(result)
    }

    async fn delete_file(&self, path: &str, run: Run<'_>) -> Result<DeleteResult> {
        let Ok(file) = VirtualPath::parse(path) else {
            return Ok(DeleteResult {
                error: Some(format!("Error: File '{path}' not found")),
                ..DeleteResult::default()
            });
        };
        if self.below(&file).next().is_some() {
            return Ok(DeleteResult {
                error: Some(format!(
                    "Error deleting '{path}': this directory holds other storage; empty that first"
                )),
                ..DeleteResult::default()
            });
        }
        let (backend, _, inner) = self.find(&file);
        if inner == VirtualPath::root() {
            return Ok(DeleteResult {
                error: Some(format!(
                    "Error deleting '{path}': this directory cannot be deleted as a whole"
                )),
                ..DeleteResult::default()
            });
        }
        let mut result = backend.delete_file(inner.as_str(), run).await?;
        if result.error.is_none() {
            result.path = Some(path.to_owned());
        }
        Ok(result)
    }

    /// One backend searches what it holds; a search over several reads
    /// their files.
    async fn grep(
        &self,
        pattern: &str,
        path: Option<&str>,
        glob: Option<&str>,
        options: GrepOptions,
        run: Run<'_>,
    ) -> Result<GrepResult> {
        if let Some((backend, mount, inner)) = self.single(path.unwrap_or("/")) {
            let mut result = backend.grep(pattern, Some(&inner), glob, options, run).await?;
            if let Some(matches) = &mut result.matches {
                for found in matches.iter_mut() {
                    found.path = remount(&mount, &found.path);
                }
            }
            return Ok(result);
        }
        search_files(self, pattern, path, glob, options, run).await
    }

    async fn glob(&self, pattern: &str, path: Option<&str>, run: Run<'_>) -> Result<GlobResult> {
        if let Some((backend, mount, inner)) = self.single(path.unwrap_or("/")) {
            let mut result = backend.glob(pattern, Some(&inner), run).await?;
            if let Some(matches) = &mut result.matches {
                for found in matches.iter_mut() {
                    found.path = remount(&mount, &found.path);
                }
            }
            return Ok(result);
        }
        glob_files(self, pattern, path, run).await
    }

    /// Python's `CompositeBackend.upload_files`: each file to its backend,
    /// the responses in the order of the files.
    async fn upload(
        &self,
        files: Vec<(VirtualPath, Vec<u8>)>,
        run: Run<'_>,
    ) -> Result<(Vec<FileUploadResponse>, AgentUpdate)> {
        let mut responses = Vec::with_capacity(files.len());
        let mut update = AgentUpdate::default();
        for (path, content) in files {
            let (backend, _, inner) = self.find(&path);
            let (mut done, change) = backend.upload(vec![(inner, content)], run).await?;
            update.merge(change);
            let error = done.pop().and_then(|response| response.error);
            responses.push(FileUploadResponse { path, error });
        }
        Ok((responses, update))
    }

    /// Python's `CompositeBackend.download_files`.
    async fn download(
        &self,
        paths: &[VirtualPath],
        run: Run<'_>,
    ) -> Result<Vec<FileDownloadResponse>> {
        let mut responses = Vec::with_capacity(paths.len());
        for path in paths {
            let (backend, _, inner) = self.find(path);
            let mut done = backend.download(std::slice::from_ref(&inner), run).await?;
            let response = done.pop().unwrap_or(FileDownloadResponse {
                path: inner,
                content: None,
                error: Some(FileOperationError::Failed),
            });
            responses.push(FileDownloadResponse { path: path.clone(), ..response });
        }
        Ok(responses)
    }

    /// Resolved by the backend the path is routed to, below its mount.
    fn real_path(&self, path: &VirtualPath) -> Result<VirtualPath> {
        let (backend, mount, inner) = self.find(path);
        mount.join(backend.real_path(&inner)?.relative())
    }

    /// A sandbox if the default backend is one; commands run there.
    fn as_sandbox(&self) -> Option<&dyn SandboxBackend> {
        self.default.as_sandbox().map(|_| self as &dyn SandboxBackend)
    }
}

/// A path reported by the backend mounted at `mount`, as the composite
/// shows it.
fn remount(mount: &VirtualPath, path: &str) -> String {
    if *mount == VirtualPath::root() {
        path.to_owned()
    } else if path == "/" {
        format!("{mount}/")
    } else {
        format!("{mount}{path}")
    }
}

impl CompositeBackend {
    fn sandbox(&self) -> Result<&dyn SandboxBackend> {
        self.default
            .as_sandbox()
            .ok_or_else(|| Error::Tool("commands cannot run here: there is no sandbox".into()))
    }

    /// Whether a path belongs to the default backend, which is the sandbox.
    fn in_sandbox(&self, path: &VirtualPath) -> bool {
        self.find(path).1 == VirtualPath::root()
    }
}

/// Commands and transfers go to the default backend. Paths routed elsewhere
/// cannot be uploaded or downloaded.
#[async_trait]
impl SandboxBackend for CompositeBackend {
    fn id(&self) -> &str {
        self.default.as_sandbox().map_or("", |sandbox| sandbox.id())
    }

    async fn execute(&self, command: &str, timeout: Option<Duration>) -> Result<ExecuteResponse> {
        self.sandbox()?.execute(command, timeout).await
    }

    async fn upload_files(
        &self,
        files: Vec<(VirtualPath, Vec<u8>)>,
    ) -> Result<Vec<FileUploadResponse>> {
        let (inside, outside): (Vec<_>, Vec<_>) =
            files.into_iter().partition(|(path, _)| self.in_sandbox(path));
        let mut responses = self.sandbox()?.upload_files(inside).await?;
        responses.extend(outside.into_iter().map(|(path, _)| FileUploadResponse {
            path,
            error: Some(FileOperationError::InvalidPath),
        }));
        Ok(responses)
    }

    async fn download_files(&self, paths: &[VirtualPath]) -> Result<Vec<FileDownloadResponse>> {
        let (inside, outside): (Vec<_>, Vec<_>) =
            paths.iter().cloned().partition(|path| self.in_sandbox(path));
        let mut responses = self.sandbox()?.download_files(&inside).await?;
        responses.extend(outside.into_iter().map(|path| FileDownloadResponse {
            path,
            content: None,
            error: Some(FileOperationError::InvalidPath),
        }));
        Ok(responses)
    }

    fn commands_need_approval(&self) -> bool {
        self.default.as_sandbox().is_none_or(|sandbox| sandbox.commands_need_approval())
    }
}

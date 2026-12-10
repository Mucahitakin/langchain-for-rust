//! The interface.

use async_trait::async_trait;
use langchain::agents::{AgentState, AgentUpdate};
use langchain::{Error, Result};
use langgraph::Context;

use super::SandboxBackend;
use crate::VirtualPath;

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

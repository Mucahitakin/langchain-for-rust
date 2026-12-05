//! Files inside the conversation.

use async_trait::async_trait;
use langchain::agents::AgentUpdate;
use langchain::{Error, Result};
use serde_json::{Map, Value};

use super::base::{Backend, Entry, Run, entries};
use crate::VirtualPath;

pub(crate) const FILES: &str = "files";

/// Keeps files in the agent's state. They are saved with the conversation,
/// shared with subagents, and never touch the disk of the host by themselves.
#[derive(Debug, Clone, Copy, Default)]
pub struct StateBackend;

fn stored<'a>(run: Run<'a>) -> Option<&'a Map<String, Value>> {
    run.state.data.get(FILES)?.as_object()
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

fn change(files: impl IntoIterator<Item = (VirtualPath, Value)>) -> AgentUpdate {
    let files: Map<_, _> =
        files.into_iter().map(|(path, value)| (path.as_str().to_owned(), value)).collect();
    AgentUpdate::default().with_data(FILES, Value::Object(files))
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
        let file = stored(run).and_then(|files| files.get(path.as_str()));
        Ok(file.and_then(Value::as_str).map(str::to_owned))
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
        Ok(change([(path.clone(), content.into())]))
    }

    async fn delete(&self, path: &VirtualPath, run: Run<'_>) -> Result<AgentUpdate> {
        let paths = paths(path, run);
        if paths.is_empty() {
            return Err(Error::Tool("there is no such file".into()));
        }
        Ok(change(paths.into_iter().map(|path| (path, Value::Null))))
    }
}

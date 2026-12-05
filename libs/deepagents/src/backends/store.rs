//! Files in long-term memory.

use std::sync::Arc;

use async_trait::async_trait;
use langchain::agents::AgentUpdate;
use langchain::{Error, Result};
use langgraph::{Context, Store};
use serde_json::{Value, json};

use super::base::{Backend, Entry, Run, entries};
use crate::VirtualPath;

type Namespace = dyn Fn(&Context) -> Result<Vec<String>> + Send + Sync;

/// Keeps files in the agent's [`Store`], where other conversations find them.
#[derive(Clone)]
pub struct StoreBackend(Arc<Namespace>);

impl StoreBackend {
    /// Creates a backend. `namespace` decides whose files a run sees; take the
    /// user from [`Context::context`], which the model cannot influence.
    pub fn new(
        namespace: impl Fn(&Context) -> Result<Vec<String>> + Send + Sync + 'static,
    ) -> Self {
        Self(Arc::new(namespace))
    }

    fn open<'a>(&self, run: Run<'a>) -> Result<(&'a Arc<dyn Store>, Vec<String>)> {
        let missing = || Error::Config("StoreBackend needs an agent with a store".into());
        Ok((run.context.store().ok_or_else(missing)?, (self.0)(run.context)?))
    }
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
        const PAGE: usize = 500;
        let (store, namespace) = self.open(run)?;
        let mut found = Vec::new();
        for page in 0.. {
            let items = store.search(&namespace, PAGE, page * PAGE).await?;
            let last = items.len() < PAGE;
            // The search also returns namespaces below this one.
            let own = items.into_iter().filter(|item| item.namespace == namespace);
            let paths = own.filter_map(|item| VirtualPath::parse(&item.key).ok());
            found.extend(paths.filter(|path| path.within(dir).is_some()));
            if last {
                break;
            }
        }
        found.sort();
        found.truncate(limit);
        Ok(found)
    }

    async fn read(&self, path: &VirtualPath, run: Run<'_>) -> Result<Option<String>> {
        let (store, namespace) = self.open(run)?;
        let item = store.get(&namespace, path.as_str()).await?;
        Ok(item.and_then(|item| item.value.get("content")?.as_str().map(str::to_owned)))
    }

    async fn write(
        &self,
        path: &VirtualPath,
        content: String,
        replace: bool,
        run: Run<'_>,
    ) -> Result<AgentUpdate> {
        let (store, namespace) = self.open(run)?;
        if !replace && store.get(&namespace, path.as_str()).await?.is_some() {
            return Err(Error::Tool("the file already exists".into()));
        }
        let value: Value = json!({ "content": content });
        store.put(&namespace, path.as_str(), value).await?;
        Ok(AgentUpdate::default())
    }

    async fn delete(&self, path: &VirtualPath, run: Run<'_>) -> Result<AgentUpdate> {
        let (store, namespace) = self.open(run)?;
        let files = self.files(path, usize::MAX, run).await?;
        if files.is_empty() {
            return Err(Error::Tool("there is no such file".into()));
        }
        for file in files {
            store.delete(&namespace, file.as_str()).await?;
        }
        Ok(AgentUpdate::default())
    }
}

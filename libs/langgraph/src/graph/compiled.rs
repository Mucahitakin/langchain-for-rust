//! A graph that can run.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, PoisonError};
use std::task::Poll;

use futures::FutureExt;
use futures::stream::{self, BoxStream, StreamExt};
use langchain_core::{Error, Result};
use langgraph_checkpoint::{ThreadKey, now_ms};
use tokio::sync::mpsc;
use tracing::Instrument;

use super::{CompileOptions, Edge, Handlers, Join, Node, State};
use crate::pregel;
use crate::runtime::{
    Durability, Input, RunConfig, RunOutput, Scope, Sink, Snapshot, StreamItem, StreamMode, Writer,
};

pub(crate) struct Inner<S: State> {
    pub nodes: HashMap<String, Node<S>>,
    pub edges: HashMap<String, Vec<Edge<S>>>,
    pub joins: Vec<Join>,
    pub handlers: Handlers,
    pub cache: Mutex<NodeCache>,
    pub options: CompileOptions,
    pub running: Mutex<HashSet<ThreadKey>>,
}

/// Results of cached nodes, kept in memory.
#[derive(Default)]
pub(crate) struct NodeCache {
    entries: HashMap<String, (Option<tokio::time::Instant>, serde_json::Value)>,
}

impl NodeCache {
    /// Bounds memory; a full cache drops expired entries, then everything.
    const CAPACITY: usize = 1024;

    pub fn get(&mut self, key: &str) -> Option<serde_json::Value> {
        let now = tokio::time::Instant::now();
        match self.entries.get(key) {
            Some((Some(expiry), _)) if *expiry <= now => {
                self.entries.remove(key);
                None
            }
            Some((_, value)) => Some(value.clone()),
            None => None,
        }
    }

    pub fn put(&mut self, key: String, ttl: Option<std::time::Duration>, value: serde_json::Value) {
        let now = tokio::time::Instant::now();
        if self.entries.len() >= Self::CAPACITY {
            self.entries.retain(|_, (expiry, _)| expiry.is_none_or(|expiry| expiry > now));
            if self.entries.len() >= Self::CAPACITY {
                self.entries.clear();
            }
        }
        let expiry = ttl.and_then(|ttl| now.checked_add(ttl));
        self.entries.insert(key, (expiry, value));
    }
}

/// A validated graph. Cloning it is cheap.
pub struct Graph<S: State>(pub(crate) Arc<Inner<S>>);

impl<S: State> Clone for Graph<S> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

/// Keeps a second run off a thread. Runs in other processes are not seen.
struct Lease<'a> {
    running: &'a Mutex<HashSet<ThreadKey>>,
    key: ThreadKey,
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.running.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.key);
    }
}

impl<S: State> Graph<S> {
    /// Starts a run and waits for it to finish or to be interrupted.
    pub async fn invoke(&self, input: S::Update, config: &RunConfig) -> Result<RunOutput<S>> {
        self.run(Input::New(input), config).await
    }

    /// Starts or continues a run and waits.
    pub async fn run(&self, input: Input<S::Update>, config: &RunConfig) -> Result<RunOutput<S>> {
        self.execute(input, config, None).await
    }

    /// Starts or continues a run and reports events. Dropping the stream stops
    /// the run.
    pub fn stream(
        &self,
        input: Input<S::Update>,
        config: RunConfig,
        modes: &[StreamMode],
    ) -> BoxStream<'static, Result<StreamItem<S>>> {
        let (sender, mut events) = mpsc::unbounded_channel();
        let sink = Sink { sender, modes: modes.into() };
        let graph = self.clone();
        let mut run = async move { graph.execute(input, &config, Some(sink)).await }.boxed();
        let mut output = None;
        let mut ended = false;
        stream::poll_fn(move |cx| {
            if output.is_none()
                && !ended
                && let Poll::Ready(result) = run.poll_unpin(cx)
            {
                output = Some(result);
            }
            // Everything sent before the end comes before the output. Senders kept
            // by background work of a node do not hold the stream open.
            match events.poll_recv(cx) {
                Poll::Ready(Some(event)) => Poll::Ready(Some(Ok(StreamItem::Event(event)))),
                _ if ended => Poll::Ready(None),
                _ => match output.take() {
                    Some(result) => {
                        ended = true;
                        events.close();
                        Poll::Ready(Some(result.map(StreamItem::Output)))
                    }
                    None => Poll::Pending,
                },
            }
        })
        .boxed()
    }

    /// Returns the saved state of a thread.
    pub async fn get_state(&self, config: &RunConfig) -> Result<Option<Snapshot<S>>> {
        let scope = self.scope(config, None, Durability::Sync)?;
        let (saver, key) = persistence(&scope)?;
        let saved = saver.get(key, config.checkpoint_id.as_deref()).await?;
        saved.map(pregel::snapshot).transpose()
    }

    /// Whether runs are saved, so that they need a thread.
    pub fn is_persistent(&self) -> bool {
        self.0.options.checkpointer.is_some()
    }

    /// Returns saved states, newest first.
    pub async fn history(&self, config: &RunConfig, limit: usize) -> Result<Vec<Snapshot<S>>> {
        let scope = self.scope(config, None, Durability::Sync)?;
        let (saver, key) = persistence(&scope)?;
        saver.list(key, limit).await?.into_iter().map(pregel::snapshot).collect()
    }

    /// Changes the saved state by hand and returns the new checkpoint.
    ///
    /// With `as_node`, the change counts as output of that node, and whatever
    /// follows it runs next. Otherwise the scheduled nodes stay scheduled, but
    /// start over: open interrupts are asked again.
    pub async fn update_state(
        &self,
        config: &RunConfig,
        update: S::Update,
        as_node: Option<&str>,
    ) -> Result<String> {
        let scope = self.scope(config, None, Durability::Sync)?;
        let _lease = self.lease(&scope)?;
        pregel::update_state(&self.0, &scope, config.checkpoint_id.as_deref(), update, as_node)
            .await
    }

    async fn execute(
        &self,
        input: Input<S::Update>,
        config: &RunConfig,
        sink: Option<Sink>,
    ) -> Result<RunOutput<S>> {
        let thread = config.thread.as_ref().map(|key| key.thread_id.as_str()).unwrap_or("");
        let span = tracing::info_span!("langgraph.run", thread_id = %thread);
        self.execute_inner(input, config, sink).instrument(span).await
    }

    async fn execute_inner(
        &self,
        input: Input<S::Update>,
        config: &RunConfig,
        sink: Option<Sink>,
    ) -> Result<RunOutput<S>> {
        let scope = self.scope(config, sink, config.durability)?;
        let _lease = self.lease(&scope)?;
        let Some(writer) = scope.writer.clone() else {
            return self.begin(input, config, scope).await;
        };
        // Writes in the background are done next to the run, and finished
        // whichever way it ends.
        let run = async {
            let result = self.begin(input, config, scope).await;
            writer.close();
            result
        };
        let (result, written) = futures::join!(run, writer.drain());
        let output = result?;
        written?;
        Ok(output)
    }

    async fn begin(
        &self,
        input: Input<S::Update>,
        config: &RunConfig,
        mut scope: Scope,
    ) -> Result<RunOutput<S>> {
        let checkpoint_id = config.checkpoint_id.as_deref();
        let start = match input {
            Input::New(update) => pregel::start(&self.0, &scope, checkpoint_id, update).await?,
            Input::Continue => pregel::proceed(&scope, checkpoint_id).await?,
            Input::Resume(answers) => {
                let (start, answers) = pregel::resume(&scope, checkpoint_id, answers).await?;
                scope.answers = Arc::new(answers);
                start
            }
        };
        pregel::run(&self.0, start, Arc::new(scope)).await
    }

    /// Runs as part of a node: starts, continues, or returns the earlier result.
    pub(crate) async fn run_nested(
        &self,
        input: S::Update,
        scope: Arc<Scope>,
    ) -> Result<RunOutput<S>> {
        // A call of this graph earlier in the run may still be writing.
        scope.flush().await?;
        let saved = match scope.persistence() {
            Some((saver, key)) => saver.get(key, None).await?,
            None => None,
        };
        let start = match saved {
            Some(saved) => pregel::Start::from_saved(saved)?,
            None => pregel::start(&self.0, &scope, None, input).await?,
        };
        pregel::run(&self.0, start, scope).await
    }

    fn scope(
        &self,
        config: &RunConfig,
        sink: Option<Sink>,
        durability: Durability,
    ) -> Result<Scope> {
        let options = &self.0.options;
        if options.checkpointer.is_some() != config.thread.is_some() {
            return Err(Error::Config(match config.thread {
                Some(_) => "a thread was given, but the graph has no checkpointer".into(),
                None => "the graph has a checkpointer, so the run needs a thread".into(),
            }));
        }
        Ok(Scope {
            saver: options.checkpointer.clone(),
            store: options.store.clone(),
            key: config.thread.clone(),
            namespace: String::new(),
            nested: false,
            sink,
            answers: Arc::new(BTreeMap::new()),
            step_limit: config.step_limit,
            max_concurrency: config.max_concurrency,
            context: config.context.clone(),
            handoff: Arc::default(),
            writer: options
                .checkpointer
                .clone()
                .map(|saver| Arc::new(Writer::new(saver, durability))),
        })
    }

    fn lease(&self, scope: &Scope) -> Result<Option<Lease<'_>>> {
        let Some(key) = scope.key.clone() else { return Ok(None) };
        let running = &self.0.running;
        if !running.lock().unwrap_or_else(PoisonError::into_inner).insert(key.clone()) {
            return Err(Error::InvalidInput("this thread is already running".into()));
        }
        Ok(Some(Lease { running, key }))
    }
}

fn persistence(scope: &Scope) -> Result<(&dyn langgraph_checkpoint::CheckpointSaver, &ThreadKey)> {
    scope.persistence().ok_or_else(|| Error::Config("this needs a checkpointer".into()))
}

/// A fresh identifier; later ones sort after earlier ones.
pub(crate) fn new_id() -> String {
    format!("{:012x}-{:016x}", now_ms(), fastrand::u64(..))
}

impl<S: State> Inner<S> {
    pub fn cache(&self) -> std::sync::MutexGuard<'_, NodeCache> {
        self.cache.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn node(&self, name: &str) -> Result<&Node<S>> {
        self.nodes
            .get(name)
            .ok_or_else(|| Error::InvalidInput(format!("the graph has no node `{name}`")))
    }
}

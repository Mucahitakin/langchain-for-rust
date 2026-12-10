//! A graph that can run.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::Arc;
use std::task::Poll;

use futures::FutureExt;
use futures::stream::{self, BoxStream, StreamExt};
use langchain_core::callbacks::{EventData, EventFilter, EventType, StreamEvent};
use langchain_core::{Error, Result};
use langgraph_checkpoint::{Cache, CheckpointConfig, ListOptions, ThreadKey, now_ms};
use serde_json::Value;
use tokio::sync::mpsc;
use tracing::Instrument;

use super::{CompileOptions, Edge, Handlers, Join, Node, State};
use crate::pregel;
use crate::runtime::{
    Answers, Durability, Event, Hub, Input, Output, RunConfig, RunOutput, Scope, Sink, Snapshot,
    StreamItem, StreamMode, StreamTransformer, StreamTransformerFactory, Trace, Writer, json,
    mode_of, transform,
};

/// Name of a graph run in its events unless the config names it.
const DEFAULT_RUN_NAME: &str = "LangGraph";

pub(crate) struct Inner<S: State> {
    pub nodes: HashMap<String, Node<S>>,
    pub edges: HashMap<String, Vec<Edge<S>>>,
    pub joins: Vec<Join>,
    pub handlers: Handlers,
    /// Python `compile(cache=...)`; without it nothing is cached.
    pub cache: Option<Arc<dyn Cache>>,
    pub options: CompileOptions,
    /// Whether the state after the input step is streamed as values. Python
    /// streams values only when output channels changed: the input of a
    /// state graph writes the state, that of an entrypoint does not.
    pub input_values: bool,
}

/// Namespace label of cached node results. Python `CACHE_NS_WRITES`.
pub(crate) const CACHE_NS_WRITES: &str = "__pregel_ns_writes";

/// Where the results of `node` are cached. Python uses the node function's
/// identifier as the middle label, or `"__dynamic__"` without one; Rust
/// closures have none.
pub(crate) fn cache_namespace(node: &str) -> Vec<String> {
    vec![CACHE_NS_WRITES.to_owned(), "__dynamic__".to_owned(), node.to_owned()]
}

/// A validated graph. Cloning it is cheap.
pub struct Graph<S: State>(pub(crate) Arc<Inner<S>>);

impl<S: State> Graph<S> {
    /// Stops streaming the state after the input step, for entrypoints.
    pub(crate) fn without_input_values(mut self) -> Self {
        if let Some(inner) = Arc::get_mut(&mut self.0) {
            inner.input_values = false;
        }
        self
    }
}

impl<S: State> Clone for Graph<S> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<S: State> Graph<S> {
    /// Deletes the cached results of these nodes, or of every node when
    /// `nodes` is `None` or empty; names that are not nodes are skipped.
    /// Python `clear_cache` / `aclear_cache`: a graph compiled without a
    /// cache fails with [`Error::InvalidInput`], Python's `ValueError`
    /// `No cache is set for this graph. Cannot clear cache.`
    pub async fn clear_cache(&self, nodes: Option<&[&str]>) -> Result<()> {
        let Some(cache) = &self.0.cache else {
            return Err(Error::InvalidInput(
                "No cache is set for this graph. Cannot clear cache.".into(),
            ));
        };
        let namespaces: Vec<Vec<String>> = match nodes {
            // `nodes or self.nodes.keys()`
            Some(nodes) if !nodes.is_empty() => nodes
                .iter()
                .filter(|name| self.0.nodes.contains_key(**name))
                .map(|name| cache_namespace(name))
                .collect(),
            _ => self.0.nodes.keys().map(|name| cache_namespace(name)).collect(),
        };
        if namespaces.is_empty() {
            return Ok(());
        }
        cache.clear(Some(&namespaces)).await
    }

    /// Starts a run and waits for it to finish or to be interrupted.
    pub async fn invoke(&self, input: S::Update, config: &RunConfig) -> Result<RunOutput<S>> {
        self.run(Input::New(input), config).await
    }

    /// Starts or continues a run and waits.
    pub async fn run(&self, input: Input<S::Update>, config: &RunConfig) -> Result<RunOutput<S>> {
        self.execute(input, config, None, None).await
    }

    /// Starts or continues a run and reports events, Python's `stream` with
    /// `subgraphs=True`: events of nested graphs come with their
    /// [`namespace`](Event::namespace). Dropping the stream stops the run.
    ///
    /// As in Python, [stream transformers](StreamTransformer) do not apply
    /// here; they apply to [`stream_events_v3`](Self::stream_events_v3).
    pub fn stream(
        &self,
        input: Input<S::Update>,
        config: RunConfig,
        modes: &[StreamMode],
    ) -> BoxStream<'static, Result<StreamItem<S>>> {
        self.stream_with(input, config, modes.to_vec(), Vec::new(), None)
    }

    /// Starts or continues a run and reports its events through the stream
    /// transformers, Python's `stream_events(version="v3")`: those of
    /// [`CompileOptions::transformers`] and then `transformers`, each created
    /// fresh for the run. Dropping the stream stops the run.
    ///
    /// As in Python, the graph is asked for the modes the transformers
    /// require (see [`StreamTransformer::required_modes`]) plus
    /// [`StreamMode::Values`], [`StreamMode::Messages`], and
    /// [`StreamMode::Tasks`], which LangGraph's built-in transformers require,
    /// including the events of nested graphs. Every event the transformers
    /// pass on is yielded except those of [`StreamMode::Tasks`], which
    /// LangGraph folds into its lifecycle and subgraph projections. The last
    /// item, [`StreamItem::Output`], is the state as the run left it, Python's
    /// `run.output`, which the transformers do not change.
    pub fn stream_events_v3(
        &self,
        input: Input<S::Update>,
        config: RunConfig,
        transformers: &[StreamTransformerFactory],
    ) -> BoxStream<'static, Result<StreamItem<S>>> {
        let transformers: Vec<Box<dyn StreamTransformer>> = self
            .0
            .options
            .transformers
            .iter()
            .chain(transformers)
            .map(|factory| factory())
            .collect();
        let mut modes = vec![StreamMode::Values, StreamMode::Messages, StreamMode::Tasks];
        for mode in transformers.iter().flat_map(|transformer| transformer.required_modes()) {
            if !modes.contains(&mode) {
                modes.push(mode);
            }
        }
        self.stream_with(input, config, modes, transformers, Some(StreamMode::Tasks))
    }

    /// Streams a run, passing its events through `transformers` and then
    /// leaving out those of the mode `hidden`.
    fn stream_with(
        &self,
        input: Input<S::Update>,
        config: RunConfig,
        modes: Vec<StreamMode>,
        mut transformers: Vec<Box<dyn StreamTransformer>>,
        hidden: Option<StreamMode>,
    ) -> BoxStream<'static, Result<StreamItem<S>>> {
        let (sender, mut events) = mpsc::unbounded_channel();
        let sink = Sink { sender, modes: modes.into() };
        let graph = self.clone();
        let mut run =
            Some(async move { graph.execute(input, &config, Some(sink), None).await }.boxed());
        let mut output = None;
        let mut ready: VecDeque<Event> = VecDeque::new();
        let mut failed = false;
        stream::poll_fn(move |cx| {
            loop {
                if failed {
                    return Poll::Ready(None);
                }
                if let Some(event) = ready.pop_front() {
                    return Poll::Ready(Some(Ok(StreamItem::Event(event))));
                }
                if output.is_none()
                    && let Some(running) = run.as_mut()
                    && let Poll::Ready(result) = running.poll_unpin(cx)
                {
                    output = Some(result);
                }
                // Everything sent before the end comes before the output. Senders
                // kept by background work of a node do not hold the stream open.
                let event = match events.poll_recv(cx) {
                    Poll::Ready(Some(event)) => event,
                    _ if run.is_none() => return Poll::Ready(None),
                    _ => match output.take() {
                        // The receiver may hold events back to let other tasks
                        // run; they still come before the output.
                        Some(result) if let Ok(event) = events.try_recv() => {
                            output = Some(result);
                            event
                        }
                        Some(result) => {
                            run = None;
                            events.close();
                            return Poll::Ready(Some(result.map(StreamItem::Output)));
                        }
                        None => return Poll::Pending,
                    },
                };
                if transformers.is_empty() && hidden.is_none() {
                    return Poll::Ready(Some(Ok(StreamItem::Event(event))));
                }
                match transform(&mut transformers, event) {
                    Ok(changed) => ready.extend(
                        changed
                            .into_iter()
                            .filter(|event| hidden.is_none() || mode_of(&event.kind) != hidden),
                    ),
                    Err(error) => {
                        // Dropping the run stops it.
                        failed = true;
                        run = None;
                        output = None;
                        events.close();
                        return Poll::Ready(Some(Err(error)));
                    }
                }
            }
        })
        .boxed()
    }

    /// Starts or continues a run and yields its events in the format of
    /// LangChain's `streamEvents` v2: `on_chain_start`, `on_chain_stream`
    /// (the state after each step) and `on_chain_end` for the graph,
    /// `on_chain_start` and `on_chain_end` (or `on_chain_error`) for each node
    /// and subgraph, and the model, tool, retriever, and custom events that
    /// nodes report through their [`Context`](crate::Context). If the run
    /// fails, the last item is the error. Dropping the stream stops the run.
    ///
    /// This is Python's `astream_events(version="v2")`, which, unlike
    /// [`stream_events_v3`](Self::stream_events_v3), does not go through
    /// stream transformers.
    ///
    /// ```ignore
    /// let mut events = graph.stream_events(Input::New(update), RunConfig::default());
    /// while let Some(event) = events.next().await {
    ///     let event = event?;
    ///     if event.event == "on_chat_model_stream" { /* event.data.chunk */ }
    /// }
    /// ```
    pub fn stream_events(
        &self,
        input: Input<S::Update>,
        config: RunConfig,
    ) -> BoxStream<'static, Result<StreamEvent>> {
        self.stream_events_with(input, config, EventFilter::default())
    }

    /// Like [`stream_events`](Self::stream_events), yielding only the events
    /// that pass `filter`. Callback handlers of the config still see all.
    pub fn stream_events_with(
        &self,
        input: Input<S::Update>,
        config: RunConfig,
        filter: EventFilter,
    ) -> BoxStream<'static, Result<StreamEvent>> {
        let (sender, events) = mpsc::unbounded_channel();
        let graph = self.clone();
        let output: Output = (sender, filter);
        let run = async move { graph.execute(input, &config, None, Some(output)).await.map(drop) };
        event_stream(run.boxed(), events)
    }

    /// Returns the saved state of a thread: the latest checkpoint, or the
    /// one chosen with [`RunConfig::at_checkpoint`]. Python `get_state`; for
    /// the latest checkpoint only interrupts still waiting for an answer are
    /// shown.
    pub async fn get_state(&self, config: &RunConfig) -> Result<Option<Snapshot<S>>> {
        let scope = self.scope(config, None, Durability::Sync)?;
        let (saver, key) = persistence(&scope)?;
        let id = config.checkpoint_id.clone();
        let latest = id.is_none();
        let saved = saver.get_tuple(&CheckpointConfig::from_key(key, id)).await?;
        saved.map(|saved| pregel::snapshot(saved, latest)).transpose()
    }

    /// Whether runs are saved, so that they need a thread.
    pub fn is_persistent(&self) -> bool {
        self.0.options.checkpointer.is_some()
    }

    /// Returns up to `limit` saved states, newest first.
    pub async fn history(&self, config: &RunConfig, limit: usize) -> Result<Vec<Snapshot<S>>> {
        self.get_state_history(config, &ListOptions::limit(limit)).await
    }

    /// Returns saved states, newest first, whose metadata matches
    /// `options.filter`, older than `options.before`, at most
    /// `options.limit`. Python `get_state_history(config, filter=, before=,
    /// limit=)`.
    pub async fn get_state_history(
        &self,
        config: &RunConfig,
        options: &ListOptions,
    ) -> Result<Vec<Snapshot<S>>> {
        let scope = self.scope(config, None, Durability::Sync)?;
        pregel::history(&scope, options).await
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
        pregel::update_state(&self.0, &scope, config.checkpoint_id.as_deref(), update, as_node)
            .await
    }

    async fn execute(
        &self,
        input: Input<S::Update>,
        config: &RunConfig,
        sink: Option<Sink>,
        output: Option<Output>,
    ) -> Result<RunOutput<S>> {
        let thread = config.thread.as_ref().map(|key| key.thread_id.as_str()).unwrap_or("");
        let span = tracing::info_span!("langgraph.run", thread_id = %thread);
        let Some((hub, dispatcher)) = Hub::open(&config.callbacks, output, config.rewrite.clone())
        else {
            return self.execute_inner(input, config, sink, None).instrument(span).await;
        };
        let mut metadata = config.metadata.clone();
        if !thread.is_empty() {
            metadata.insert("thread_id".into(), thread.into());
        }
        let name = config.run_name.as_deref().unwrap_or(DEFAULT_RUN_NAME);
        let root = Trace::root(Arc::clone(&hub), name, &config.tags, metadata);
        let run = async {
            root.emit(EventType::OnChainStart, EventData::input(input_json(&input)));
            let result = self.execute_inner(input, config, sink, Some(root.clone())).await;
            match &result {
                Ok(output) => {
                    root.emit(EventType::OnChainEnd, EventData::output(json(&output.state)))
                }
                Err(error) => {
                    root.emit(EventType::OnChainError, EventData::error(error.to_string()))
                }
            }
            hub.close();
            result
        };
        let (result, dispatched) =
            async { futures::join!(run, dispatcher.drain()) }.instrument(span).await;
        let output = result?;
        dispatched?;
        Ok(output)
    }

    async fn execute_inner(
        &self,
        input: Input<S::Update>,
        config: &RunConfig,
        sink: Option<Sink>,
        trace: Option<Trace>,
    ) -> Result<RunOutput<S>> {
        // Python checks the limit before a run starts.
        config.checked_step_limit()?;
        let mut scope = self.scope(config, sink, config.durability())?;
        scope.trace = trace;
        // Like Python, runs of the same thread are not kept apart: they may
        // overlap, and the checkpoint written last is the latest.
        let Some(writer) = scope.writer.clone() else {
            return self.begin(input, config, scope).await;
        };
        // Writes in the background are done next to the run, and finished
        // whichever way it ends: if this future is dropped, in a task of
        // their own.
        let mut unfinished = Unfinished(Some(Arc::clone(&writer)));
        let run = async {
            let result = self.begin(input, config, scope).await;
            writer.close();
            result
        };
        let (result, written) = futures::join!(run, writer.drain());
        unfinished.0 = None;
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
            Input::New(update) => pregel::start(&scope, checkpoint_id, update).await?,
            Input::Continue => {
                let (start, answers) = pregel::proceed(&scope, checkpoint_id).await?;
                scope.answers = Arc::new(answers);
                start
            }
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
            Some((saver, key)) => saver.get_tuple(&CheckpointConfig::from_key(key, None)).await?,
            None => None,
        };
        let start = match saved {
            Some(saved) => pregel::Start::from_saved(saved)?,
            None => pregel::start(&scope, None, input).await?,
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
            checkpoint_ns: Arc::from(""),
            nested: false,
            sink,
            answers: Arc::new(BTreeMap::new()),
            step_limit: config.step_limit()?,
            max_concurrency: config.max_concurrency.unwrap_or(usize::MAX),
            cache: self.0.cache.clone(),
            context: config.context.clone(),
            handoff: Arc::default(),
            writer: options
                .checkpointer
                .clone()
                .map(|saver| Arc::new(Writer::new(saver, durability))),
            trace: None,
            parents: Arc::default(),
            metadata: Arc::new(config.metadata.clone()),
            tags: config.tags.clone().into(),
            run_id: config.run_id.as_deref().map(Arc::from),
        })
    }
}

/// The writer of a run that has not ended; dropping it writes what is left
/// in the background.
struct Unfinished(Option<Arc<Writer>>);

impl Drop for Unfinished {
    fn drop(&mut self) {
        if let Some(writer) = self.0.take() {
            writer.finish_in_background();
        }
    }
}

/// The input of a run as its start event shows it.
fn input_json<U: serde::Serialize>(input: &Input<U>) -> Value {
    match input {
        Input::New(update) => json(update),
        Input::Continue => Value::Null,
        Input::Resume(Answers::One(answer)) => serde_json::json!({ "resume": answer }),
        Input::Resume(Answers::ById(answers)) => serde_json::json!({ "resume": answers }),
    }
}

/// Yields events while `run` goes on, then its error if it failed.
fn event_stream(
    mut run: futures::future::BoxFuture<'static, Result<()>>,
    mut events: mpsc::UnboundedReceiver<StreamEvent>,
) -> BoxStream<'static, Result<StreamEvent>> {
    let mut result = None;
    let mut ended = false;
    stream::poll_fn(move |cx| {
        if result.is_none()
            && !ended
            && let Poll::Ready(done) = run.poll_unpin(cx)
        {
            result = Some(done);
        }
        // Every event is delivered before the run future completes.
        match events.poll_recv(cx) {
            Poll::Ready(Some(event)) => Poll::Ready(Some(Ok(event))),
            _ if ended => Poll::Ready(None),
            _ => match result.take() {
                // The receiver may hold events back to let other tasks run.
                Some(done) if let Ok(event) = events.try_recv() => {
                    result = Some(done);
                    Poll::Ready(Some(Ok(event)))
                }
                Some(done) => {
                    ended = true;
                    events.close();
                    match done {
                        Ok(()) => Poll::Ready(None),
                        Err(error) => Poll::Ready(Some(Err(error))),
                    }
                }
                None => Poll::Pending,
            },
        }
    })
    .boxed()
}

fn persistence(scope: &Scope) -> Result<(&dyn langgraph_checkpoint::CheckpointSaver, &ThreadKey)> {
    scope.persistence().ok_or_else(|| Error::Config("this needs a checkpointer".into()))
}

/// A fresh identifier; later ones sort after earlier ones.
pub(crate) fn new_id() -> String {
    format!("{:012x}-{:016x}", now_ms(), fastrand::u64(..))
}

impl<S: State> Inner<S> {
    pub fn node(&self, name: &str) -> Result<&Node<S>> {
        self.nodes
            .get(name)
            .ok_or_else(|| Error::InvalidInput(format!("the graph has no node `{name}`")))
    }
}

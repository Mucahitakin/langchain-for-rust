//! A graph that can run.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::task::Poll;

use futures::FutureExt;
use futures::stream::{self, BoxStream, StreamExt};
use langchain_core::callbacks::{EventData, EventFilter, EventType, StreamEvent};
use langchain_core::{Error, Result};
use langgraph_checkpoint::{Cache, CheckpointConfig, ListOptions, now_ms};
use serde_json::Value;
use tokio::sync::mpsc;
use tracing::Instrument;

use super::{CompileOptions, Edge, Handlers, Join, Node, State, select};
use crate::pregel;
use crate::runtime::{
    Answers, Durability, Event, GraphRunStream, Hub, Input, Output, RunConfig, RunOutput, Scope,
    Sink, Snapshot, StreamChunk, StreamItem, StreamMode, StreamMux, StreamOptions,
    StreamTransformerFactory, Trace, Writer, all_modes, builtin_factories, json, shape_stream,
};

/// Name of a graph run in its events unless the config names it.
const DEFAULT_RUN_NAME: &str = "LangGraph";

pub(crate) struct Inner<S: State> {
    pub nodes: HashMap<String, Node<S>>,
    /// Node names in the order they were added.
    #[allow(dead_code)]
    pub order: Vec<String>,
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
    /// Python's `input_schema`: the keys taken from the input of a run.
    pub input_keys: Option<Vec<String>>,
    /// Python's `output_schema`: the keys a run returns.
    pub output_keys: Option<Vec<String>>,
    /// Python's private channels: keys that only the input schema of a node
    /// declares.
    pub private: Arc<[String]>,
    /// The channels of the state's keys, private ones included, for a state
    /// with a schema or a graph that declares channels.
    pub schema: Option<Arc<super::Resolved>>,
    /// Types given for JSON schemas.
    pub schemas: super::jsonschema::Schemas,
    /// The metadata of each node that has some, Python's
    /// `PregelNode.metadata`.
    pub node_metadata: Arc<HashMap<String, serde_json::Map<String, Value>>>,
    /// Python's `name` of the compiled graph.
    pub name: String,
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
pub struct Graph<S: State>(pub(crate) Arc<Inner<S>>, pub(crate) Option<Arc<RunConfig>>);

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
        Self(Arc::clone(&self.0), self.1.clone())
    }
}

impl<S: State> Graph<S> {
    /// The same graph with `config` under the config of each run, Python's
    /// `with_config`: what a run's config sets wins, as `merge_configs`.
    #[must_use]
    pub fn with_config(&self, config: RunConfig) -> Self {
        let merged = match &self.1 {
            Some(base) => base.merge(&config),
            None => config,
        };
        Self(Arc::clone(&self.0), Some(Arc::new(merged)))
    }

    /// The config of a run: the one given, over that of
    /// [`with_config`](Self::with_config).
    fn config(&self, config: &RunConfig) -> RunConfig {
        match &self.1 {
            Some(base) => base.merge(config),
            None => config.clone(),
        }
    }

    /// Runs each input with its config, concurrently, Python's `batch` with
    /// `return_exceptions=True`: the result of each input, failures
    /// included, in the order of the inputs. One config (or none) is used
    /// for every input; otherwise there must be one per input, or the call
    /// fails with Python's `ValueError` message.
    pub async fn batch(
        &self,
        inputs: Vec<Input<S::Update>>,
        configs: &[RunConfig],
    ) -> Result<Vec<Result<RunOutput<S>>>> {
        if configs.len() > 1 && configs.len() != inputs.len() {
            return Err(Error::Value(format!(
                "config must be a list of the same length as inputs, but got {} configs for {} \
                 inputs",
                configs.len(),
                inputs.len()
            )));
        }
        let default = RunConfig::default();
        let runs = inputs.into_iter().enumerate().map(|(index, input)| {
            let config = match configs {
                [] => &default,
                [one] => one,
                many => &many[index],
            };
            self.run(input, config)
        });
        Ok(futures::future::join_all(runs).await)
    }
}

impl<S: State> Graph<S> {
    /// Deletes the cached results of these nodes, or of every node when
    /// `nodes` is `None` or empty; names that are not nodes are skipped.
    /// Python `clear_cache` / `aclear_cache`: a graph compiled without a
    /// cache fails with [`Error::Value`], Python's `ValueError`
    /// `No cache is set for this graph. Cannot clear cache.`
    pub async fn clear_cache(&self, nodes: Option<&[&str]>) -> Result<()> {
        let Some(cache) = &self.0.cache else {
            return Err(Error::Value("No cache is set for this graph. Cannot clear cache.".into()));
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

    /// The keys of the input schema of new input, Python's `START` node
    /// writing only the keys of `input_schema`.
    fn input(&self, update: S::Update) -> Result<S::Update> {
        let Some(keys) = &self.0.input_keys else { return Ok(update) };
        let json = select(crate::runtime::to_json(&update)?, keys);
        serde::Deserialize::deserialize(json)
            .map_err(|e| Error::InvalidInput(format!("the input does not fit the graph: {e}")))
    }

    /// The keys a [subgraph node](super::StateGraph::add_subgraph) gives
    /// this graph: those of its input schema, or of its state; `None` for
    /// a state that is not an object, which gets the whole state.
    pub(crate) fn input_keys(&self) -> Option<Vec<String>> {
        if let Some(keys) = &self.0.input_keys {
            return Some(keys.clone());
        }
        match crate::runtime::to_json(&S::default()) {
            Ok(Value::Object(fields)) => Some(fields.keys().cloned().collect()),
            _ => None,
        }
    }

    /// What a run returns of `state`, Python's `invoke` result: the keys of
    /// the [output schema](super::StateGraph::output_schema), or the whole
    /// state.
    pub fn output(&self, state: &S) -> Result<Value> {
        let state = crate::runtime::to_json(state)?;
        Ok(match &self.0.output_keys {
            Some(keys) => select(state, keys),
            None => state,
        })
    }

    /// [`output`](Self::output) read as `O`, typically the output schema.
    pub fn output_as<O: serde::de::DeserializeOwned>(&self, state: &S) -> Result<O> {
        O::deserialize(self.output(state)?)
            .map_err(|e| Error::InvalidInput(format!("the output does not fit: {e}")))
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
    /// For the items in the shapes Python yields them, see
    /// [`stream_with_options`](Self::stream_with_options). As in Python,
    /// [stream transformers](crate::runtime::StreamTransformer) do not apply here; they
    /// apply to [`stream_events_v3`](Self::stream_events_v3).
    pub fn stream(
        &self,
        input: Input<S::Update>,
        config: RunConfig,
        modes: &[StreamMode],
    ) -> BoxStream<'static, Result<StreamItem<S>>> {
        let (sender, events) = mpsc::unbounded_channel();
        self.stream_sink(input, config, Sink::new(sender, modes.to_vec()), events)
    }

    /// Starts or continues a run and yields its events as Python's `stream`
    /// does with these options: the data alone for one mode, `(mode, data)`
    /// for a list, with the namespace in front with
    /// [`subgraphs`](StreamOptions::subgraphs), or `StreamPart` dicts for
    /// [version 2](crate::runtime::StreamVersion::V2). Without
    /// `subgraphs`, only events of this graph are reported. The default mode
    /// is `values`. Dropping the stream stops the run.
    pub fn stream_with_options(
        &self,
        input: Input<S::Update>,
        config: RunConfig,
        options: StreamOptions,
    ) -> BoxStream<'static, Result<StreamChunk>> {
        // Python's `validate_keys(output_keys, self.channels)`.
        let keys: Vec<&String> = match &options.output_keys {
            Some(crate::runtime::OutputKeys::One(key)) => vec![key],
            Some(crate::runtime::OutputKeys::Many(keys)) => keys.iter().collect(),
            None => Vec::new(),
        };
        let channels = self.0.channel_names();
        if let Some(key) = keys.into_iter().find(|key| !channels.contains(key.as_str())) {
            let error = Error::Value(format!("Key {key} not in channels"));
            return stream::once(async move { Err(error) }).boxed();
        }
        let modes = all_modes(&options, StreamMode::Values);
        shape_stream(self.stream(input, config, &modes), options, StreamMode::Values)
    }

    /// Starts or continues a run with its v3 projections, Python's
    /// `stream_events(version="v3")`: a [`GraphRunStream`] whose
    /// projections come from LangGraph's transformers (values, messages,
    /// lifecycle, subgraphs), those of [`CompileOptions::transformers`], and
    /// `transformers`, each created fresh for the run. The graph is asked for
    /// the modes they require, with the events of nested graphs, and models
    /// stream through the message protocol. Nothing runs until the stream is
    /// read; dropping it stops the run.
    ///
    /// Fails if two transformers make projections of the same name.
    pub fn stream_events_v3(
        &self,
        input: Input<S::Update>,
        config: RunConfig,
        transformers: &[StreamTransformerFactory],
    ) -> Result<GraphRunStream<S>> {
        let mut factories = builtin_factories();
        factories.extend(self.0.options.transformers.iter().cloned());
        factories.extend(transformers.iter().cloned());
        let mux = StreamMux::new(Arc::new(factories), Vec::new(), true)?;
        let modes = mux.lock().map_or_else(|e| e.into_inner().stream_modes(), |m| m.stream_modes());
        let (sender, events) = mpsc::unbounded_channel();
        let mut sink = Sink::new(sender, modes);
        sink.messages_v2 = true;
        let source = self.stream_sink(input, config, sink, events);
        Ok(GraphRunStream::new(source, mux))
    }

    /// Streams a run that reports to `sink`.
    fn stream_sink(
        &self,
        input: Input<S::Update>,
        config: RunConfig,
        sink: Sink,
        mut events: mpsc::UnboundedReceiver<Event>,
    ) -> BoxStream<'static, Result<StreamItem<S>>> {
        let graph = self.clone();
        let mut run =
            Some(async move { graph.execute(input, &config, Some(sink), None).await }.boxed());
        let mut output = None;
        stream::poll_fn(move |cx| {
            if output.is_none()
                && let Some(running) = run.as_mut()
                && let Poll::Ready(result) = running.poll_unpin(cx)
            {
                output = Some(result);
            }
            // Everything sent before the end comes before the output. Senders
            // kept by background work of a node do not hold the stream open.
            match events.poll_recv(cx) {
                Poll::Ready(Some(event)) => Poll::Ready(Some(Ok(StreamItem::Event(event)))),
                _ if run.is_none() => Poll::Ready(None),
                _ => match output.take() {
                    // The receiver may hold events back to let other tasks
                    // run; they still come before the output.
                    Some(result) if let Ok(event) = events.try_recv() => {
                        output = Some(result);
                        Poll::Ready(Some(Ok(StreamItem::Event(event))))
                    }
                    Some(result) => {
                        run = None;
                        events.close();
                        Poll::Ready(Some(result.map(StreamItem::Output)))
                    }
                    None => Poll::Pending,
                },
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
        self.get_state_with(config, false).await
    }

    /// [`get_state`](Self::get_state), Python's `get_state(config,
    /// subgraphs=...)`: with `subgraphs`, the tasks of
    /// [subgraph nodes](super::StateGraph::add_subgraph) carry the
    /// subgraphs' own snapshots as their [`state`](crate::SnapshotTask::state),
    /// down to any depth; without, where their checkpoints are.
    ///
    /// For the latest checkpoint the snapshot is live, as Python's: the
    /// state includes what finished tasks of the step wrote, `next` lists
    /// the tasks still to run, and interrupts are those still waiting for an
    /// answer.
    pub async fn get_state_with(
        &self,
        config: &RunConfig,
        subgraphs: bool,
    ) -> Result<Option<Snapshot<S>>> {
        let config = &self.config(config);
        let scope = self.scope(config, None, Durability::Sync)?;
        let (Some(saver), Some(key)) = (&scope.saver, &scope.key) else {
            return Err(Error::Config("this needs a checkpointer".into()));
        };
        let id = config.checkpoint_id.clone();
        let latest = id.is_none();
        let saved = saver.get_tuple(&CheckpointConfig::from_key(key, id)).await?;
        let Some(saved) = saved else { return Ok(None) };
        let view = pregel::View { saver, recurse: subgraphs, checkpoint_ns: String::new() };
        pregel::snapshot(&self.0, saved, latest, Some(&view)).await.map(Some)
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
        let config = &self.config(config);
        let scope = self.scope(config, None, Durability::Sync)?;
        pregel::history(&self.0, &scope, options).await
    }

    /// Changes the saved state by hand and returns the new checkpoint,
    /// Python's `update_state(config, values, as_node)`. For a
    /// [`Command`](crate::Command) as Python's `values`, see
    /// [`update_state_command`](Self::update_state_command).
    ///
    /// The change counts as output of `as_node`: its conditional edges read
    /// the state with the change, and whatever follows it runs next. Without
    /// `as_node`, Python's inference picks the node that wrote last
    /// (`__start__` on a thread where nothing ran), and fails with
    /// [`Error::InvalidUpdate`] `Ambiguous update, specify as_node` when two
    /// wrote together; a node that does not exist fails with
    /// `Node {as_node} does not exist`. [`END`](crate::END) as `as_node`
    /// with [`StateUpdate::clear`](crate::StateUpdate::clear) (see
    /// [`bulk_update_state`](Self::bulk_update_state)) drops the
    /// unfinished tasks, and `"__copy__"` copies the checkpoint.
    pub async fn update_state(
        &self,
        config: &RunConfig,
        update: S::Update,
        as_node: Option<&str>,
    ) -> Result<String> {
        self.update_state_command(config, crate::runtime::Command::update(update), as_node).await
    }

    /// [`update_state`](Self::update_state) with a
    /// [`Command`](crate::Command) as the value, as Python's `update_state`
    /// takes one: its update is applied as output of `as_node`, and the
    /// nodes it goes to (`goto`, with `Send`s) run next, together with what
    /// follows `as_node`. A command to the parent graph fails with `There is
    /// no parent graph`; answers to interrupts are not used.
    pub async fn update_state_command(
        &self,
        config: &RunConfig,
        command: crate::runtime::Command<S::Update>,
        as_node: Option<&str>,
    ) -> Result<String> {
        let update = crate::StateUpdate {
            values: Some(command),
            as_node: as_node.map(str::to_owned),
            task_id: None,
            copy_updates: Vec::new(),
        };
        self.bulk_update_state(config, vec![vec![update]]).await
    }

    /// Applies several supersteps of updates, Python's
    /// `bulk_update_state`: each makes a checkpoint, the updates of one
    /// superstep together, as output of their nodes (each must name one
    /// when there are several). Returns the last checkpoint. Fails with
    /// Python's `No supersteps provided` and `No updates provided`.
    pub async fn bulk_update_state(
        &self,
        config: &RunConfig,
        supersteps: Vec<Vec<crate::StateUpdate<S::Update>>>,
    ) -> Result<String> {
        let config = &self.config(config);
        let scope = self.scope(config, None, Durability::Sync)?;
        pregel::bulk_update_state(&self.0, &scope, config.checkpoint_id.as_deref(), supersteps)
            .await
    }

    async fn execute(
        &self,
        input: Input<S::Update>,
        config: &RunConfig,
        sink: Option<Sink>,
        output: Option<Output>,
    ) -> Result<RunOutput<S>> {
        let config = &self.config(config);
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
            Input::New(update) => {
                let update = self.input(update)?;
                pregel::start(&scope, checkpoint_id, update).await?
            }
            Input::Continue => pregel::proceed(&scope, checkpoint_id).await?,
            Input::Resume(answers) => {
                let command = crate::runtime::Command::resume(answers);
                let (start, answers) =
                    pregel::command(&scope, checkpoint_id, command, config.strict_resume()).await?;
                scope.answers = Arc::new(answers);
                start
            }
            Input::Command(command) => {
                let (start, answers) =
                    pregel::command(&scope, checkpoint_id, command, config.strict_resume()).await?;
                scope.answers = Arc::new(answers);
                start
            }
        };
        // Python's answer that names no interrupt, for the first question
        // of the step without one.
        *scope.null_answer.lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
            start.null_answer.clone();
        pregel::run(&self.0, start, Arc::new(scope)).await
    }

    /// Runs as part of a node: starts, continues, or returns the earlier result.
    /// With `resume`, a saved call continues where it stopped; otherwise
    /// the input is applied to what is saved, as a new run.
    pub(crate) async fn run_nested(
        &self,
        input: S::Update,
        scope: Arc<Scope>,
        resume: bool,
    ) -> Result<RunOutput<S>> {
        // A call of this graph earlier in the run may still be writing.
        scope.flush().await?;
        let saved = match scope.persistence() {
            Some((saver, key)) => saver.get_tuple(&CheckpointConfig::from_key(key, None)).await?,
            None => None,
        };
        let start = match saved {
            Some(saved) if resume => pregel::restore(&scope, saved).await?,
            _ => pregel::start(&scope, None, self.input(input)?).await?,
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
        self.unchecked_scope(config, sink, durability)
    }

    /// [`scope`](Self::scope) without checking that a thread goes with the
    /// checkpointer.
    pub(crate) fn unchecked_scope(
        &self,
        config: &RunConfig,
        sink: Option<Sink>,
        durability: Durability,
    ) -> Result<Scope> {
        let options = &self.0.options;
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
            null_answer: Arc::default(),
            clocks: Arc::from([]),
            control: config.control.clone(),
            private: Arc::clone(&self.0.private),
            schema: self.0.schema.clone(),
            joins: Arc::new(pregel::join_triggers(&self.0.joins)),
            node_metadata: Arc::clone(&self.0.node_metadata),
            calls: Arc::default(),
            call_ns: None,
            pauses: match (&config.interrupt_before, &config.interrupt_after) {
                (None, None) => None,
                (before, after) => Some(Arc::new((before.clone(), after.clone()))),
            },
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
        Input::Command(command) => {
            let mut fields = serde_json::Map::new();
            if let Some(update) = &command.update {
                fields.insert("update".into(), json(update));
            }
            if !command.goto.0.is_empty() {
                fields.insert("goto".into(), json(&command.goto));
            }
            match &command.resume {
                Some(Answers::One(answer)) => {
                    fields.insert("resume".into(), answer.clone());
                }
                Some(Answers::ById(answers)) => {
                    fields.insert("resume".into(), json(answers));
                }
                None => {}
            }
            Value::Object(fields)
        }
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

/// A fresh identifier; later ones sort after earlier ones.
pub(crate) fn new_id() -> String {
    format!("{:012x}-{:016x}", now_ms(), fastrand::u64(..))
}

impl<S: State> Inner<S> {
    /// Python's `channels` of the compiled graph: the keys of the state
    /// (`__root__` for a state that is not an object), the input, the
    /// `branch:to:` channel of each node, and the joins.
    pub fn channel_names(&self) -> std::collections::BTreeSet<String> {
        use langgraph_checkpoint::checkpoint::progress::{BRANCH_PREFIX, ROOT, START as INPUT};
        let mut names = std::collections::BTreeSet::new();
        match crate::runtime::to_json(&S::default()) {
            Ok(Value::Object(fields)) => names.extend(fields.keys().cloned()),
            _ => {
                names.insert(ROOT.to_owned());
            }
        }
        if let Some(keys) = &self.input_keys {
            names.extend(keys.iter().cloned());
        }
        if let Some(keys) = &self.output_keys {
            names.extend(keys.iter().cloned());
        }
        names.insert(INPUT.to_owned());
        names.extend(self.nodes.keys().map(|node| format!("{BRANCH_PREFIX}{node}")));
        names.extend(self.joins.iter().map(|join| join.id.clone()));
        names
    }

    pub fn node(&self, name: &str) -> Result<&Node<S>> {
        self.nodes
            .get(name)
            .ok_or_else(|| Error::InvalidInput(format!("the graph has no node `{name}`")))
    }
}

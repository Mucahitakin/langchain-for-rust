//! Workflows from async functions.

use std::future::Future;
use std::marker::PhantomData;
use std::ops::Deref;
use std::sync::Arc;

use futures::future::BoxFuture;
use futures::stream::{self, BoxStream, StreamExt};
use langchain_core::callbacks::{EventFilter, StreamEvent};
use langchain_core::{Error, Result};
use langgraph_checkpoint::{Cache, CheckpointSaver, Store};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::graph::{CompileOptions, END, Graph, NodeOptions, START, State, StateGraph};
use crate::runtime::{
    Context, Event, EventKind, Input, RunConfig, RunOutput, Status, StreamItem, StreamMode, to_json,
};

/// What an entrypoint keeps between runs of a thread.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct EntryState {
    #[serde(default)]
    input: Value,
    /// Return value of the latest finished run.
    #[serde(default)]
    output: Value,
    /// Saved by the latest finished run for the next one.
    #[serde(default)]
    saved: Option<Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) enum EntryUpdate {
    Input(Value),
    Return { value: Value, save: Value },
}

impl State for EntryState {
    type Update = EntryUpdate;

    fn apply(&mut self, update: EntryUpdate) -> Result<()> {
        match update {
            EntryUpdate::Input(input) => {
                self.input = input;
                self.output = Value::Null;
            }
            EntryUpdate::Return { value, save } => {
                self.output = value;
                self.saved = Some(save);
            }
        }
        Ok(())
    }
}

/// A return value together with a different value to save for the next run
/// of the thread, like `entrypoint.final` in LangGraph.
#[derive(Debug, Clone, PartialEq)]
pub struct Final<O, S = O> {
    /// Returned to the caller.
    pub value: O,
    /// Read by the next run with [`EntryContext::previous_state`].
    pub save: S,
}

impl<O, S> Final<O, S> {
    /// Returns `value` and saves `save`.
    pub fn new(value: O, save: S) -> Self {
        Self { value, save }
    }
}

/// Handle given to each run of an entrypoint function. It dereferences to
/// [`Context`], for interrupts, custom events, model calls, the store, and
/// [`Task::call`](super::Task::call).
#[derive(Clone)]
pub struct EntryContext {
    context: Context,
    previous: Option<Value>,
}

impl EntryContext {
    /// The value saved by the previous finished run of this thread: its return
    /// value, or the `save` of a [`Final`]. `None` on the first run, without a
    /// checkpointer, or if `null` was saved.
    pub fn previous_state<T: DeserializeOwned>(&self) -> Result<Option<T>> {
        decode_saved(self.previous.as_ref())
    }

    /// The underlying node context.
    pub fn context(&self) -> &Context {
        &self.context
    }
}

impl Deref for EntryContext {
    type Target = Context;

    fn deref(&self) -> &Context {
        &self.context
    }
}

impl AsRef<Context> for EntryContext {
    fn as_ref(&self) -> &Context {
        &self.context
    }
}

fn decode_saved<T: DeserializeOwned>(saved: Option<&Value>) -> Result<Option<T>> {
    match saved {
        None | Some(Value::Null) => Ok(None),
        Some(value) => T::deserialize(value)
            .map(Some)
            .map_err(|e| Error::Parse(format!("saved state does not fit: {e}"))),
    }
}

type Body = dyn Fn(Value, EntryContext) -> BoxFuture<'static, Result<(Value, Value)>> + Send + Sync;

/// Settings of an [`Entrypoint`]; start with [`Entrypoint::builder`].
#[must_use]
pub struct EntrypointBuilder {
    name: String,
    options: CompileOptions,
    node: NodeOptions,
}

impl EntrypointBuilder {
    /// Saves progress. Required for interrupts, for continuing after a
    /// failure, and for [`EntryContext::previous_state`].
    pub fn checkpointer(mut self, checkpointer: Arc<dyn CheckpointSaver>) -> Self {
        self.options.checkpointer = Some(checkpointer);
        self
    }

    /// Long-term memory, read with [`Context::store`].
    pub fn store(mut self, store: Arc<dyn Store>) -> Self {
        self.options.store = Some(store);
        self
    }

    /// Keeps the results of [tasks](super::Task) that have a
    /// [`CachePolicy`](crate::CachePolicy), Python `@entrypoint(cache=...)`.
    pub fn cache(mut self, cache: Arc<dyn Cache>) -> Self {
        self.options.cache = Some(cache);
        self
    }

    /// Retries or a timeout for the whole function. With a checkpointer,
    /// tasks that finished before a retry are not run again.
    pub fn options(mut self, options: NodeOptions) -> Self {
        self.node = options;
        self
    }

    /// Makes a workflow of `body`. What it returns is also saved for the next
    /// run of the thread.
    pub fn build<I, O, F, Fut>(self, body: F) -> Result<Entrypoint<I, O>>
    where
        I: Serialize + DeserializeOwned + Send + 'static,
        O: Serialize + DeserializeOwned + Send + 'static,
        F: Fn(I, EntryContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<O>> + Send + 'static,
    {
        self.build_final(move |input: I, ctx: EntryContext| {
            let run = body(input, ctx);
            async move {
                let value = run.await?;
                // Serialized once here, saved as both.
                let value = to_json(&value)?;
                Ok(Final::new(value.clone(), value))
            }
        })
        .map(Entrypoint::retype)
    }

    /// Makes a workflow of `body`, which returns one value and saves another
    /// with [`Final`].
    pub fn build_final<I, O, S, F, Fut>(self, body: F) -> Result<Entrypoint<I, O>>
    where
        I: Serialize + DeserializeOwned + Send + 'static,
        O: Serialize + DeserializeOwned + Send + 'static,
        S: Serialize + Send + 'static,
        F: Fn(I, EntryContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Final<O, S>>> + Send + 'static,
    {
        let body: Arc<Body> = Arc::new(move |input: Value, ctx: EntryContext| {
            let input = I::deserialize(input)
                .map_err(|e| Error::InvalidInput(format!("unexpected entrypoint input: {e}")));
            let run = input.map(|input| body(input, ctx));
            Box::pin(async move {
                let done = run?.await?;
                Ok((to_json(&done.value)?, to_json(&done.save)?))
            })
        });
        let name = self.name;
        let graph = StateGraph::<EntryState>::new()
            .add_node_with(name.clone(), self.node, move |state: Arc<EntryState>, ctx: Context| {
                let body = Arc::clone(&body);
                let ctx = EntryContext { context: ctx, previous: state.saved.clone() };
                let run = body(state.input.clone(), ctx);
                async move {
                    let (value, save) = run.await?;
                    Ok(EntryUpdate::Return { value, save })
                }
            })
            .add_edge(START, &name)
            .add_edge(&name, END)
            .compile_with(self.options)?
            .without_input_values();
        Ok(Entrypoint { name, graph, types: PhantomData })
    }
}

/// A workflow made of an async function. Cloning it is cheap.
///
/// Runs take the same [`RunConfig`], [`Input`] and stream types as graphs.
/// The output of a run is `Some` return value when the function finished, or
/// `None` while it waits for answers ([`Status::Interrupted`]).
pub struct Entrypoint<I, O> {
    name: String,
    graph: Graph<EntryState>,
    types: PhantomData<fn(I) -> O>,
}

impl<I, O> Clone for Entrypoint<I, O> {
    fn clone(&self) -> Self {
        Self { name: self.name.clone(), graph: self.graph.clone(), types: PhantomData }
    }
}

impl<I, O> std::fmt::Debug for Entrypoint<I, O> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Entrypoint").field("name", &self.name).finish_non_exhaustive()
    }
}

impl Entrypoint<(), ()> {
    /// Starts an entrypoint called `name`; events of the function carry it
    /// as their node.
    pub fn builder(name: impl Into<String>) -> EntrypointBuilder {
        EntrypointBuilder {
            name: name.into(),
            options: CompileOptions::default(),
            node: NodeOptions::default(),
        }
    }
}

impl<I, O> Entrypoint<I, O>
where
    I: Serialize + DeserializeOwned + Send + 'static,
    O: Serialize + DeserializeOwned + Send + 'static,
{
    fn retype<P>(entry: Entrypoint<I, P>) -> Self {
        Self { name: entry.name, graph: entry.graph, types: PhantomData }
    }

    /// Name of the entrypoint.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Runs the function with new input and waits.
    pub async fn invoke(&self, input: I, config: &RunConfig) -> Result<RunOutput<Option<O>>> {
        self.run(Input::New(input), config).await
    }

    /// Starts the function, answers its questions with [`Input::Resume`], or
    /// carries on after a failure with [`Input::Continue`], and waits. A
    /// replay starts the function from its beginning; finished tasks return
    /// their saved results.
    pub async fn run(&self, input: Input<I>, config: &RunConfig) -> Result<RunOutput<Option<O>>> {
        let traced;
        let config = if config.has_callbacks() {
            traced = self.traced(config.clone());
            &traced
        } else {
            config
        };
        let output = self.graph.run(convert_input(input)?, config).await?;
        convert_output(output)
    }

    /// Like [`run`](Self::run), yielding events in the format of LangChain's
    /// `streamEvents` v2, as [`Graph::stream_events`] does. The run is named
    /// after the entrypoint; the events of the entrypoint and its node show
    /// its input and return value, and each task call is a run of its own
    /// inside the node.
    pub fn stream_events(
        &self,
        input: Input<I>,
        config: RunConfig,
    ) -> BoxStream<'static, Result<StreamEvent>> {
        self.stream_events_with(input, config, EventFilter::default())
    }

    /// Like [`stream_events`](Self::stream_events), yielding only the events
    /// that pass `filter`.
    pub fn stream_events_with(
        &self,
        input: Input<I>,
        config: RunConfig,
        filter: EventFilter,
    ) -> BoxStream<'static, Result<StreamEvent>> {
        match convert_input(input) {
            Ok(input) => self.graph.stream_events_with(input, self.traced(config), filter),
            Err(error) => stream::once(async { Err(error) }).boxed(),
        }
    }

    /// Names the run after the entrypoint and shows its values in events.
    fn traced(&self, mut config: RunConfig) -> RunConfig {
        config.run_name.get_or_insert_with(|| self.name.clone());
        let name = self.name.clone();
        config.rewrite = Some(Arc::new(move |event: &mut StreamEvent| {
            if event.name == name && event.parent_ids.len() <= 1 {
                present(&mut event.data.input, &["Input", "input"]);
                present(&mut event.data.output, &["Return", "output"]);
                present(&mut event.data.chunk, &["output"]);
            }
        }));
        config
    }

    /// Like [`run`](Self::run), reporting events as they happen.
    ///
    /// Events of the function itself have an empty namespace and the name of
    /// the entrypoint as their node. [`StreamMode::Values`] and
    /// [`StreamMode::Updates`] report the return value once the function
    /// finishes. Events of tasks carry the name of the task and the
    /// namespace of the call; the update of a task is its result.
    pub fn stream(
        &self,
        input: Input<I>,
        config: RunConfig,
        modes: &[StreamMode],
    ) -> BoxStream<'static, Result<StreamItem<Option<O>>>> {
        let input = match convert_input(input) {
            Ok(input) => input,
            Err(error) => return stream::once(async { Err(error) }).boxed(),
        };
        let name = self.name.clone();
        let config = if config.has_callbacks() { self.traced(config) } else { config };
        self.graph
            .stream(input, config, modes)
            .map(move |item| match item? {
                StreamItem::Event(event) => Ok(StreamItem::Event(convert_event(event, &name))),
                StreamItem::Output(output) => convert_output(output).map(StreamItem::Output),
            })
            .boxed()
    }

    /// The value the latest finished run of a thread saved, as
    /// [`EntryContext::previous_state`] would show it to the next run.
    pub async fn saved_state<T: DeserializeOwned>(&self, config: &RunConfig) -> Result<Option<T>> {
        let snapshot = self.graph.get_state(config).await?;
        decode_saved(snapshot.as_ref().and_then(|snapshot| snapshot.state.saved.as_ref()))
    }

    /// Open questions of a thread, if it waits for answers.
    pub async fn interrupts(
        &self,
        config: &RunConfig,
    ) -> Result<Vec<langgraph_checkpoint::Interrupt>> {
        Ok(self
            .graph
            .get_state(config)
            .await?
            .map(|snapshot| snapshot.interrupts)
            .unwrap_or_default())
    }
}

fn convert_input<I: Serialize>(input: Input<I>) -> Result<Input<EntryUpdate>> {
    Ok(match input {
        Input::New(input) => Input::New(EntryUpdate::Input(to_json(&input)?)),
        Input::Continue => Input::Continue,
        Input::Resume(answers) => Input::Resume(answers),
    })
}

fn convert_output<O: DeserializeOwned>(
    output: RunOutput<EntryState>,
) -> Result<RunOutput<Option<O>>> {
    let state = match output.status {
        Status::Done => Some(
            O::deserialize(output.state.output)
                .map_err(|e| Error::Parse(format!("saved return value does not fit: {e}")))?,
        ),
        Status::Interrupted(_) | Status::Paused => None,
    };
    Ok(RunOutput { state, status: output.status })
}

/// Replaces the internal state or update of an entrypoint in an event by the
/// value under the first of `keys` it has; the return value of an update.
fn present(value: &mut Option<Value>, keys: &[&str]) {
    let Some(Value::Object(map)) = value else { return };
    let Some(key) = keys.iter().find(|key| map.contains_key(**key)) else { return };
    let Some(mut found) = map.remove(*key) else { return };
    if let Value::Object(update) = &mut found
        && update.contains_key("save")
        && let Some(inner) = update.remove("value")
    {
        found = inner;
    }
    *value = Some(found);
}

/// Shows the return value instead of the internal state of the entrypoint.
fn convert_event(mut event: Event, name: &str) -> Event {
    if !event.namespace.is_empty() {
        return event;
    }
    event.kind = match event.kind {
        EventKind::State(state) => {
            EventKind::State(state.get("output").cloned().unwrap_or(Value::Null))
        }
        EventKind::Update(update) if event.node == name => {
            EventKind::Update(update.pointer("/Return/value").cloned().unwrap_or(Value::Null))
        }
        EventKind::CachedUpdate(update) if event.node == name => {
            EventKind::CachedUpdate(update.pointer("/Return/value").cloned().unwrap_or(Value::Null))
        }
        kind => kind,
    };
    event
}

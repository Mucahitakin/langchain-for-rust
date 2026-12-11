//! The handle of a v3 run, Python's `GraphRunStream` and
//! `SubgraphRunStream`.

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::ops::Deref;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use futures::FutureExt;
use futures::stream::{self, BoxStream, StreamExt};
use langchain_core::{Error, Result};
use serde_json::Value;

use super::channel::{AnyChannel, Pump};
use super::chat_stream::ChatModelStream;
use super::mux::{Projection, ProtocolEvent, SharedMux, lock_mux};
use super::transformers::{LifecyclePayload, SubgraphStatus, ToolCallStream};
use super::{RunOutput, StreamChannel, StreamItem};

/// An item of [`RunStreamView::interleave`]: the channel's name and its
/// item, boxed.
pub type Interleaved = (String, Box<dyn Any + Send>);

#[derive(Default)]
struct Observed {
    latest: Option<Value>,
    interrupted: bool,
    interrupts: Vec<Value>,
}

/// What a run and each graph nested in it show, whatever the state type:
/// the projections of its transformers and its main event log.
#[derive(Clone)]
pub struct RunStreamView {
    mux: SharedMux,
    scope: Vec<String>,
    observed: Arc<Mutex<Observed>>,
    pump: Pump,
    kind: &'static str,
}

impl fmt::Debug for RunStreamView {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct(self.kind).field("scope", &self.scope).finish()
    }
}

impl RunStreamView {
    fn observed(&self) -> MutexGuard<'_, Observed> {
        self.observed.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Takes in a `values` event of its own graph, Python's `_observe_event`.
    pub(crate) fn observe(&self, event: &ProtocolEvent) {
        if event.method != "values" || event.namespace != self.scope {
            return;
        }
        let mut observed = self.observed();
        observed.latest = Some(event.data.clone());
        if let Some(interrupts) = event.interrupts.as_ref().filter(|i| !i.is_empty()) {
            observed.interrupted = true;
            observed.interrupts.extend(interrupts.iter().cloned());
        }
    }

    pub(crate) fn mux(&self) -> &SharedMux {
        &self.mux
    }

    /// The namespace of the graph, empty for the root.
    pub fn scope(&self) -> &[String] {
        &self.scope
    }

    /// Every event the transformers kept, in order, Python's iteration of
    /// the run.
    pub fn events(&self) -> Result<BoxStream<'static, Result<ProtocolEvent>>> {
        lock_mux(&self.mux).events.subscribe()
    }

    /// All projections by name, Python's `extensions`.
    pub fn extensions(&self) -> HashMap<String, Projection> {
        lock_mux(&self.mux).extensions.clone()
    }

    /// A channel projection, as Python's attribute access: fails if no
    /// transformer made one of that name and type.
    pub fn projection<T: Send + 'static>(&self, name: &str) -> Result<StreamChannel<T>> {
        let mux = lock_mux(&self.mux);
        match mux.extensions.get(name).and_then(|p| p.get::<StreamChannel<T>>()) {
            Some(channel) => Ok(channel.clone()),
            None => {
                let registered: Vec<&str> = mux.native_keys.iter().map(String::as_str).collect();
                let registered =
                    if registered.is_empty() { "none".to_owned() } else { registered.join(", ") };
                Err(Error::InvalidInput(format!(
                    "'{}' object has no attribute '{name}' (registered projections: {registered})",
                    self.kind
                )))
            }
        }
    }

    /// The state after each step of the graph, Python's `values`.
    pub fn values(&self) -> Result<StreamChannel<Value>> {
        self.projection("values")
    }

    /// Each model reply of the graph, Python's `messages`.
    pub fn messages(&self) -> Result<StreamChannel<ChatModelStream>> {
        self.projection("messages")
    }

    /// Starts and ends of nested graphs, Python's `lifecycle`.
    pub fn lifecycle(&self) -> Result<StreamChannel<LifecyclePayload>> {
        self.projection("lifecycle")
    }

    /// Graphs nested directly in this one, Python's `subgraphs`.
    pub fn subgraphs(&self) -> Result<StreamChannel<SubgraphRunStream>> {
        self.projection("subgraphs")
    }

    /// Updates, with an updates transformer, Python's `updates`.
    pub fn updates(&self) -> Result<StreamChannel<Value>> {
        self.projection("updates")
    }

    /// Custom data, with a custom transformer, Python's `custom`.
    pub fn custom(&self) -> Result<StreamChannel<Value>> {
        self.projection("custom")
    }

    /// Checkpoints, with a checkpoints transformer, Python's `checkpoints`.
    pub fn checkpoints(&self) -> Result<StreamChannel<Value>> {
        self.projection("checkpoints")
    }

    /// Debug events, with a debug transformer, Python's `debug`.
    pub fn debug(&self) -> Result<StreamChannel<Value>> {
        self.projection("debug")
    }

    /// Task events, with a tasks transformer, Python's `tasks`.
    pub fn tasks(&self) -> Result<StreamChannel<Value>> {
        self.projection("tasks")
    }

    /// Tool calls, with [`ToolCallTransformer`](super::ToolCallTransformer),
    /// Python's `tool_calls`.
    pub fn tool_calls(&self) -> Result<StreamChannel<ToolCallStream>> {
        self.projection("tool_calls")
    }

    async fn drive(&self) -> Result<()> {
        while (self.pump)().await {}
        match lock_mux(&self.mux).events.error() {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// The last state of the graph, once it ended, Python's `output`.
    pub async fn output(&self) -> Result<Option<Value>> {
        self.drive().await?;
        Ok(self.observed().latest.clone())
    }

    /// Whether the graph stopped with a question, Python's `interrupted`.
    pub async fn interrupted(&self) -> Result<bool> {
        self.drive().await?;
        Ok(self.observed().interrupted)
    }

    /// Its questions, Python's `interrupts`.
    pub async fn interrupts(&self) -> Result<Vec<Value>> {
        self.drive().await?;
        Ok(self.observed().interrupts.clone())
    }

    /// Items of several channel projections in the order they were made,
    /// with the name of each, Python's `interleave`. Each item is the
    /// channel's type, boxed.
    pub fn interleave(&self, names: &[&str]) -> Result<BoxStream<'static, Result<Interleaved>>> {
        let mut channels = Subscriptions(Vec::new());
        {
            let mux = lock_mux(&self.mux);
            for name in names {
                let channel = mux
                    .extensions
                    .get(*name)
                    .and_then(|p| p.any_channel().cloned())
                    .ok_or_else(|| {
                        Error::InvalidInput(format!(
                            "interleave() requires StreamChannel projections, got none for '{name}'"
                        ))
                    })?;
                channel.take_subscription()?;
                channels.0.push(((*name).to_owned(), channel));
            }
        }
        let pump = Arc::clone(&self.pump);
        let state = (channels, HashSet::<String>::new(), pump, false);
        Ok(stream::unfold(state, |(channels, mut done, pump, ended)| async move {
            if ended {
                return None;
            }
            loop {
                if done.len() >= channels.0.len() {
                    return None;
                }
                let mut best: Option<(u64, usize)> = None;
                for (index, (name, channel)) in channels.0.iter().enumerate() {
                    if done.contains(name) {
                        continue;
                    }
                    match channel.front_stamp() {
                        Some(stamp) => {
                            if best.is_none_or(|(b, _)| stamp < b) {
                                best = Some((stamp, index));
                            }
                        }
                        None if channel.closed() => {
                            if let Some(error) = channel.error_copy() {
                                return Some((Err(error), (channels, done, pump, true)));
                            }
                            done.insert(name.clone());
                        }
                        None => {}
                    }
                }
                if let Some((_, index)) = best {
                    let (name, channel) = &channels.0[index];
                    if let Some(item) = channel.pop_any() {
                        let name = name.clone();
                        return Some((Ok((name, item)), (channels, done, pump, false)));
                    }
                    continue;
                }
                if done.len() >= channels.0.len() {
                    return None;
                }
                if !pump().await {
                    let before = done.len();
                    for (name, channel) in &channels.0 {
                        if !done.contains(name)
                            && channel.front_stamp().is_none()
                            && channel.closed()
                        {
                            if let Some(error) = channel.error_copy() {
                                return Some((Err(error), (channels, done, pump, true)));
                            }
                            done.insert(name.clone());
                        }
                    }
                    if done.len() == before {
                        return None;
                    }
                }
            }
        })
        .boxed())
    }
}

/// Gives subscriptions of [`RunStreamView::interleave`] back when it ends.
struct Subscriptions(Vec<(String, Arc<dyn AnyChannel>)>);

impl Drop for Subscriptions {
    fn drop(&mut self) {
        for (_, channel) in &self.0 {
            channel.release_subscription();
        }
    }
}

struct Driver<S> {
    source: Option<BoxStream<'static, Result<StreamItem<S>>>>,
    exhausted: bool,
}

/// A run of a graph with its v3 projections, Python's `GraphRunStream`
/// (`stream_events(version="v3")`).
///
/// Nothing runs until something is read: reading any projection, the
/// events, or the output pulls the run forward. Dropping it stops the run.
/// Projections of LangGraph's own transformers have methods
/// ([`values`](RunStreamView::values), [`messages`](RunStreamView::messages),
/// [`lifecycle`](RunStreamView::lifecycle),
/// [`subgraphs`](RunStreamView::subgraphs)); every projection is in
/// [`extensions`](RunStreamView::extensions).
pub struct GraphRunStream<S> {
    view: RunStreamView,
    driver: Arc<tokio::sync::Mutex<Driver<S>>>,
    result: Arc<Mutex<Option<RunOutput<S>>>>,
}

impl<S> fmt::Debug for GraphRunStream<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.view.fmt(f)
    }
}

impl<S> Deref for GraphRunStream<S> {
    type Target = RunStreamView;

    fn deref(&self) -> &RunStreamView {
        &self.view
    }
}

impl<S: Send + 'static> GraphRunStream<S> {
    pub(crate) fn new(source: BoxStream<'static, Result<StreamItem<S>>>, mux: SharedMux) -> Self {
        let driver =
            Arc::new(tokio::sync::Mutex::new(Driver { source: Some(source), exhausted: false }));
        let result = Arc::new(Mutex::new(None));
        let observed = Arc::new(Mutex::new(Observed::default()));
        let scope = lock_mux(&mux).scope.clone();
        let view_for_pump = RunStreamView {
            mux: Arc::clone(&mux),
            scope: scope.clone(),
            observed: Arc::clone(&observed),
            pump: Arc::new(|| async { false }.boxed()),
            kind: "GraphRunStream",
        };
        let pump: Pump = {
            let (driver, result) = (Arc::clone(&driver), Arc::clone(&result));
            Arc::new(move || {
                let (driver, result, view) =
                    (Arc::clone(&driver), Arc::clone(&result), view_for_pump.clone());
                async move { pump_next(&driver, &result, &view).await }.boxed()
            })
        };
        lock_mux(&mux).bind_pump(Arc::clone(&pump));
        Self {
            view: RunStreamView { mux, scope, observed, pump, kind: "GraphRunStream" },
            driver,
            result,
        }
    }

    /// Stops the run and closes the projections, Python's `abort`.
    pub async fn abort(&self) {
        let mut driver = self.driver.lock().await;
        if driver.exhausted {
            return;
        }
        driver.exhausted = true;
        driver.source = None;
        let _ = lock_mux(&self.view.mux).close();
    }

    /// Runs to the end and returns the result as the graph's state, or
    /// `None` if the run was aborted; the typed counterpart of
    /// [`output`](RunStreamView::output).
    pub async fn result(&self) -> Result<Option<RunOutput<S>>>
    where
        S: Clone,
    {
        self.view.drive().await?;
        Ok(self.result.lock().unwrap_or_else(PoisonError::into_inner).clone())
    }
}

/// Pulls one event of the run through the transformers, Python's
/// `_pump_next`.
async fn pump_next<S>(
    driver: &tokio::sync::Mutex<Driver<S>>,
    result: &Mutex<Option<RunOutput<S>>>,
    view: &RunStreamView,
) -> bool {
    let mut driver = driver.lock().await;
    if driver.exhausted {
        return false;
    }
    loop {
        let Some(source) = driver.source.as_mut() else { return false };
        match source.next().await {
            Some(Ok(StreamItem::Event(event))) => {
                let event = ProtocolEvent::from_part(event.to_part());
                view.observe(&event);
                let pushed = lock_mux(&view.mux).push(event);
                if let Err(error) = pushed {
                    driver.exhausted = true;
                    driver.source = None;
                    lock_mux(&view.mux).fail(&error);
                    return false;
                }
                return true;
            }
            Some(Ok(StreamItem::Output(output))) => {
                *result.lock().unwrap_or_else(PoisonError::into_inner) = Some(output);
            }
            Some(Err(error)) => {
                driver.exhausted = true;
                driver.source = None;
                lock_mux(&view.mux).fail(&error);
                return false;
            }
            None => {
                driver.exhausted = true;
                driver.source = None;
                let mut mux = lock_mux(&view.mux);
                if let Err(error) = mux.close() {
                    mux.events.fail(error);
                }
                return false;
            }
        }
    }
}

struct SubgraphState {
    status: SubgraphStatus,
    error: Option<String>,
    seen_terminal: bool,
}

/// A graph nested in a v3 run, with projections of its own, Python's
/// `SubgraphRunStream`.
#[derive(Clone)]
pub struct SubgraphRunStream {
    view: RunStreamView,
    path: Vec<String>,
    graph_name: Option<String>,
    trigger_call_id: Option<String>,
    state: Arc<Mutex<SubgraphState>>,
}

impl fmt::Debug for SubgraphRunStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SubgraphRunStream")
            .field("path", &self.path)
            .field("graph_name", &self.graph_name)
            .field("status", &self.status())
            .finish()
    }
}

impl Deref for SubgraphRunStream {
    type Target = RunStreamView;

    fn deref(&self) -> &RunStreamView {
        &self.view
    }
}

impl SubgraphRunStream {
    pub(crate) fn new(
        mux: SharedMux,
        path: Vec<String>,
        graph_name: Option<String>,
        trigger_call_id: Option<String>,
    ) -> Self {
        let state = Arc::new(Mutex::new(SubgraphState {
            status: SubgraphStatus::Started,
            error: None,
            seen_terminal: false,
        }));
        let parent = lock_mux(&mux).pump();
        let pump: Pump = {
            let (state, mux) = (Arc::clone(&state), Arc::clone(&mux));
            Arc::new(move || {
                let ended = state.lock().unwrap_or_else(PoisonError::into_inner).seen_terminal
                    || lock_mux(&mux).events.is_closed();
                match (&parent, ended) {
                    (Some(parent), false) => parent(),
                    _ => async { false }.boxed(),
                }
            })
        };
        let view = RunStreamView {
            mux,
            scope: path.clone(),
            observed: Arc::new(Mutex::new(Observed::default())),
            pump,
            kind: "SubgraphRunStream",
        };
        Self { view, path, graph_name, trigger_call_id, state }
    }

    fn lock(&self) -> MutexGuard<'_, SubgraphState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Its namespace.
    pub fn path(&self) -> &[String] {
        &self.path
    }

    /// Its name: the node that runs it, or the agent's name.
    pub fn graph_name(&self) -> Option<&str> {
        self.graph_name.as_deref()
    }

    /// The task that runs it.
    pub fn trigger_call_id(&self) -> Option<&str> {
        self.trigger_call_id.as_deref()
    }

    /// How far it got.
    pub fn status(&self) -> SubgraphStatus {
        self.lock().status
    }

    /// Why it failed.
    pub fn error(&self) -> Option<String> {
        self.lock().error.clone()
    }

    /// Records how it ended; whether it had not ended before, Python's
    /// `_mark_terminal`.
    pub(crate) fn mark_terminal(&self, status: SubgraphStatus, error: Option<String>) -> bool {
        let mut state = self.lock();
        if state.seen_terminal {
            return false;
        }
        state.status = status;
        if state.error.is_none() {
            state.error = error;
        }
        state.seen_terminal = true;
        true
    }
}

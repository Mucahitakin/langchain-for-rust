//! Units of work whose results are saved.

use std::future::Future;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, PoisonError};

use langchain_core::{Error, Result};
use langgraph_checkpoint::ThreadKey;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::graph::{END, Graph, NodeOptions, START, State, StateGraph};
use crate::runtime::{Context, Scope, Sink, Status, StreamMode, Trace, to_json};

/// Marks the names of task calls among the calls of a node. Names of graph
/// calls never contain it, because [`Context::invoke`] escapes `%`.
const MARK: &str = "%#";

/// Whether a call of a node, as [`Context`] records it, is a task call.
pub(crate) fn is_task_call(name: &str) -> bool {
    name.contains(MARK)
}

/// Input and result of one task call.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct TaskState {
    started: bool,
    input: Value,
    #[serde(default)]
    output: Value,
}

impl State for TaskState {
    /// The first update is the input, the second one the result.
    type Update = Value;

    fn apply(&mut self, update: Value) -> Result<()> {
        if self.started {
            self.output = update;
        } else {
            self.started = true;
            self.input = update;
        }
        Ok(())
    }
}

/// A unit of work called from an [`Entrypoint`](super::Entrypoint), from
/// another task, or from a graph node. Cloning it is cheap.
///
/// With a checkpointer, the result of every finished call is saved. When the
/// caller runs again after an interrupt or a failure, the call with the same
/// position in the order of calls returns that result instead of running. A
/// call that started but did not finish runs again, so make its side effects
/// safe to repeat.
pub struct Task<I, O> {
    name: String,
    graph: Graph<TaskState>,
    types: PhantomData<fn(I) -> O>,
}

impl<I, O> Clone for Task<I, O> {
    fn clone(&self) -> Self {
        Self { name: self.name.clone(), graph: self.graph.clone(), types: PhantomData }
    }
}

impl<I, O> std::fmt::Debug for Task<I, O> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Task").field("name", &self.name).finish_non_exhaustive()
    }
}

impl<I, O> Task<I, O>
where
    I: Serialize + DeserializeOwned + Send + 'static,
    O: Serialize + DeserializeOwned + Send + 'static,
{
    /// Creates a task that runs `work` once per call, without retries.
    ///
    /// `work` gets the input and a [`Context`] of its own, with which it can
    /// emit custom events, call models, ask questions, or call other tasks.
    pub fn new<F, Fut>(name: impl Into<String>, work: F) -> Result<Self>
    where
        F: Fn(I, Context) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<O>> + Send + 'static,
    {
        Self::with_options(name, NodeOptions::default(), work)
    }

    /// Creates a task with retries, a timeout, or a cache.
    ///
    /// With [`NodeOptions::cache`], results are kept, keyed by the input, in
    /// the cache of the entrypoint or graph that calls the task
    /// ([`EntrypointBuilder::cache`](super::EntrypointBuilder::cache),
    /// [`CompileOptions::cache`](crate::CompileOptions)), as in Python; without
    /// one nothing is cached.
    pub fn with_options<F, Fut>(
        name: impl Into<String>,
        options: NodeOptions,
        work: F,
    ) -> Result<Self>
    where
        F: Fn(I, Context) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<O>> + Send + 'static,
    {
        let name = name.into();
        let work = Arc::new(work);
        let graph = StateGraph::<TaskState>::new()
            .add_node_with(name.clone(), options, move |state: Arc<TaskState>, ctx: Context| {
                let work = Arc::clone(&work);
                async move {
                    let input = I::deserialize(&state.input)
                        .map_err(|e| Error::InvalidInput(format!("unexpected task input: {e}")))?;
                    to_json(&work(input, ctx).await?)
                }
            })
            .add_edge(START, &name)
            .add_edge(&name, END)
            .compile()?;
        Ok(Self { name, graph, types: PhantomData })
    }

    /// Name of the task.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Calls the task as part of the node or task that `ctx` belongs to.
    ///
    /// The position of the call is taken now, not when the future is first
    /// polled, so start calls in the same order on every run. Futures of
    /// several calls can be joined to run them at the same time. If the task
    /// asks a question, the call fails with [`Error::Interrupted`]; pass it on
    /// with `?`.
    pub fn call(
        &self,
        ctx: &Context,
        input: I,
    ) -> impl Future<Output = Result<O>> + Send + 'static + use<I, O> {
        let prepared = self.prepare(ctx, &input);
        let graph = self.graph.clone();
        let ctx = ctx.clone();
        async move {
            let (scope, input) = prepared?;
            let handoff = Arc::clone(&scope.handoff);
            // Boxed because tasks can call tasks to any depth.
            let output = Box::pin(graph.run_nested(input, scope)).await?;
            if handoff.lock().unwrap_or_else(PoisonError::into_inner).is_some() {
                return Err(Error::InvalidInput(
                    "a task cannot hand over to a parent graph".into(),
                ));
            }
            match output.status {
                Status::Done => O::deserialize(&output.state.output)
                    .map_err(|e| Error::Parse(format!("saved task result does not fit: {e}"))),
                Status::Interrupted(open) => {
                    ctx.cell().pending.extend(open);
                    Err(Error::Interrupted)
                }
                Status::Paused => Err(Error::Interrupted),
            }
        }
    }

    /// Takes the next position among the calls of `ctx` and sets up the run.
    fn prepare(&self, ctx: &Context, input: &I) -> Result<(Arc<Scope>, Value)> {
        let input = to_json(input)?;
        let escaped = self.name.replace('%', "%25").replace('|', "%7C");
        let name = {
            let mut cell = ctx.cell();
            let index = cell.children.iter().filter(|name| name.contains(MARK)).count();
            let name = format!("{escaped}{MARK}{index}");
            cell.children.insert(name.clone());
            name
        };
        let scope = &ctx.scope;
        let namespace = format!("{}|{}:{name}", scope.namespace, ctx.task.id);
        let key =
            scope.key.as_ref().map(|key| ThreadKey { namespace: namespace.clone(), ..key.clone() });
        // The state of a task is internal; its result is reported as an update.
        let sink = scope.sink.as_ref().map(|sink| Sink {
            sender: sink.sender.clone(),
            modes: sink.modes.iter().copied().filter(|mode| *mode != StreamMode::Values).collect(),
        });
        let child = Scope {
            key,
            namespace,
            nested: true,
            sink,
            handoff: Arc::new(Mutex::new(None)),
            // The task is reported as a run of its node, not of its graph.
            trace: ctx.trace.as_ref().map(Trace::quiet),
            ..Scope::clone(scope)
        };
        Ok((Arc::new(child), input))
    }
}

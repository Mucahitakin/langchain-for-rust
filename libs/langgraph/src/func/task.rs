//! Units of work whose results are saved.

use std::future::Future;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, PoisonError};

use langchain_core::{Error, Result};
use langgraph_checkpoint::checkpoint::progress::{PUSH, task_namespace, task_path_str};
use langgraph_checkpoint::checkpoint::task_id;
use langgraph_checkpoint::{CHECKPOINT_VERSION, RETURN, Task as Scheduled, TaskProgress};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::graph::{END, Graph, NodeOptions, START, State, StateGraph};
use crate::pregel::{CallOutcome, Start};
use crate::runtime::{Context, Scope, Sink, StreamMode, Trace, to_json};

/// Marks the names of task calls among the calls of a node. Names of graph
/// calls never contain it, because [`Context::invoke`] escapes `%`.
const MARK: &str = "%#";

/// Whether a call of a node, as [`Context`] records it, is a task call.
pub(crate) fn is_task_call(name: &str) -> bool {
    name.contains(MARK)
}

/// Input and result of one task call: the argument of the call, and its
/// `RETURN` write.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct TaskState {
    #[serde(default)]
    input: Value,
    #[serde(default, rename = "__return__")]
    output: Value,
}

/// The result of a task call, written to Python's `RETURN` channel.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct TaskReturn {
    #[serde(rename = "__return__")]
    value: Value,
}

impl State for TaskState {
    type Update = TaskReturn;

    fn apply(&mut self, update: TaskReturn) -> Result<()> {
        self.output = update.value;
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
                    Ok(TaskReturn { value: to_json(&work(input, ctx).await?)? })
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
    /// As in Python, the call is a task of the graph that runs `ctx`, with
    /// Python's identifier: its writes (`__return__` with the result, or
    /// its questions and their answers) are saved with the checkpoint the
    /// caller runs at, and a caller that runs again gets the saved result.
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
            let (scope, start) = prepared?;
            let id = start.tasks.first().map(|task| task.id.clone()).unwrap_or_default();
            // Boxed because tasks can call tasks to any depth.
            let outcome =
                Box::pin(crate::pregel::run_call(&graph.0, &start, &scope, ctx.remaining_steps))
                    .await?;
            match outcome {
                CallOutcome::Finished(update) => {
                    let value = update.map(|update| update.value).unwrap_or(Value::Null);
                    // Kept for the caller if it runs again in this step.
                    if scope.saver.is_some() {
                        let result = serde_json::json!({
                            "update": { RETURN: value },
                            "goto": [],
                        });
                        let done = TaskProgress { result: Some(result), ..TaskProgress::default() };
                        scope.calls.lock().unwrap_or_else(PoisonError::into_inner).insert(id, done);
                    }
                    O::deserialize(&value)
                        .map_err(|e| Error::Parse(format!("saved task result does not fit: {e}")))
                }
                CallOutcome::Interrupted(open) => {
                    ctx.cell().pending.extend(open);
                    Err(Error::Interrupted)
                }
            }
        }
    }

    /// Takes the next position among the calls of `ctx` and sets up the
    /// call: Python's `prepare_push_task_functional`.
    fn prepare(&self, ctx: &Context, input: &I) -> Result<(Arc<Scope>, Start<TaskState>)> {
        let input = to_json(input)?;
        let escaped = self.name.replace('%', "%25").replace('|', "%7C");
        let index = {
            let mut cell = ctx.cell();
            let index = cell.children.iter().filter(|name| name.contains(MARK)).count();
            cell.children.insert(format!("{escaped}{MARK}{index}"));
            index
        };
        let scope = &ctx.scope;
        // Python's `checkpoint_ns` of the call, `caller|name`, and its
        // identifier.
        let caller_ns = ctx.checkpoint_ns();
        let call_ns = task_namespace(&caller_ns, &self.name);
        let step = ctx.step.to_string();
        let caller_path = task_path_str(&ctx.path);
        let index_text = index.to_string();
        let id = task_id(
            CHECKPOINT_VERSION,
            &ctx.checkpoint_id,
            &[&call_ns, &step, &self.name, PUSH, &caller_path, &index_text],
        );
        let path = Arc::new(serde_json::json!([PUSH, *ctx.path, index, true]));
        let saved = scope
            .calls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&id)
            .cloned()
            .unwrap_or_default();
        // The events of a call are those of the caller's graph; its state
        // and checkpoints are not shown.
        let sink = scope.sink.as_ref().map(|sink| Sink {
            modes: sink
                .modes
                .iter()
                .copied()
                .filter(|mode| !matches!(mode, StreamMode::Values | StreamMode::Checkpoints))
                .collect(),
            functional_task: true,
            ..sink.clone()
        });
        let child = Scope {
            private: Arc::clone(&self.graph.0.private),
            schema: self.graph.0.schema.clone(),
            joins: Arc::new(crate::pregel::join_triggers(&self.graph.0.joins)),
            node_metadata: Arc::clone(&self.graph.0.node_metadata),
            nested: true,
            sink,
            handoff: Arc::new(Mutex::new(None)),
            call_ns: Some(Arc::from(caller_ns.as_str())),
            // The task is reported as a run of its node, not of its graph.
            trace: ctx.trace.as_ref().map(Trace::quiet),
            ..Scope::clone(scope)
        };
        let layout = crate::pregel::Layout::of(&child);
        let mut task =
            Scheduled::new(self.name.clone(), Some(serde_json::json!({ "input": input })));
        task.id = id;
        let start = Start::for_call(
            &layout,
            &ctx.checkpoint_id,
            ctx.step,
            task,
            saved,
            path,
            ctx.resuming,
        )?;
        Ok((Arc::new(child), start))
    }
}

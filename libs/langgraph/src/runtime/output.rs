//! Results of runs.

use langgraph_checkpoint::{CheckpointConfig, CheckpointMetadata, Interrupt, Source};
use serde_json::Value;

/// How a run ended.
#[derive(Debug, Clone, PartialEq)]
pub enum Status {
    /// Nothing is left to run.
    Done,
    /// Nodes wait for answers; continue with [`Input::Resume`](super::Input::Resume).
    Interrupted(Vec<Interrupt>),
    /// A configured pause; continue with [`Input::Continue`](super::Input::Continue).
    Paused,
}

/// State at the end of a run.
#[derive(Debug, Clone)]
#[must_use = "check `status` before using the state"]
pub struct RunOutput<S> {
    /// The state after the last finished step.
    pub state: S,
    /// How the run ended.
    pub status: Status,
}

/// A saved point in a thread. Python `StateSnapshot`.
#[derive(Debug, Clone, PartialEq)]
pub struct Snapshot<S> {
    /// The state. Python `values`.
    pub state: S,
    /// Pass to [`RunConfig::at_checkpoint`](super::RunConfig::at_checkpoint).
    pub checkpoint_id: String,
    /// Where it came from.
    pub parent_id: Option<String>,
    /// Python's step: `-1` for the first input, `0` for the step that
    /// applies it, then one more per step. Same as `metadata.step`.
    pub step: i64,
    /// What created it. Same as `metadata.source`.
    pub source: Source,
    /// Nodes that run next, `__start__` for input not applied yet.
    pub next: Vec<String>,
    /// Interrupts: for the latest checkpoint those still waiting for an
    /// answer, otherwise the latest each task raised.
    pub interrupts: Vec<Interrupt>,
    /// Failed nodes and their errors.
    pub errors: Vec<(String, String)>,
    /// Creation time, milliseconds since 1970; `None` for the snapshot of a
    /// subgraph that has no checkpoint yet.
    pub created_at_ms: Option<u64>,
    /// Creation time in ISO 8601. Python `created_at`, `None` for the
    /// snapshot of a subgraph that has no checkpoint yet.
    pub created_at: Option<String>,
    /// Where it is. Python `config`.
    pub config: CheckpointConfig,
    /// Where its parent is. Python `parent_config`.
    pub parent_config: Option<CheckpointConfig>,
    /// Its metadata: source, step, parents, run id and the run's metadata.
    /// `None` for the snapshot of a subgraph that has no checkpoint yet, as
    /// Python's `metadata=None`.
    pub metadata: Option<CheckpointMetadata>,
    /// The tasks of the next step, with what is known of them. Python
    /// `tasks`.
    pub tasks: Vec<SnapshotTask>,
}

/// A task of a [`Snapshot`]. Python `PregelTask`.
#[derive(Debug, Clone, PartialEq)]
pub struct SnapshotTask {
    /// Identifier, as [`Context::task_id`](super::Context::task_id).
    pub id: String,
    /// Node name.
    pub name: String,
    /// Python's task path, e.g. `~__pregel_pull, node`.
    pub path: String,
    /// Why it failed, if it did.
    pub error: Option<String>,
    /// Its interrupts.
    pub interrupts: Vec<Interrupt>,
    /// Its result, `{"update": ..., "goto": [...]}`, if it finished.
    pub result: Option<Value>,
    /// For a task of a [subgraph node](crate::StateGraph::add_subgraph),
    /// Python's `state`: where the subgraph's state is, or with
    /// [`Graph::get_state_with`](crate::Graph::get_state_with) and subgraphs
    /// the state itself; `None` for other tasks.
    pub state: Option<TaskState>,
}

/// The `state` of a [`SnapshotTask`] of a subgraph node.
#[derive(Debug, Clone, PartialEq)]
pub enum TaskState {
    /// Python's `{"configurable": {"thread_id": ..., "checkpoint_ns": ...}}`:
    /// the thread and the namespace of the subgraph's checkpoints.
    Config {
        /// The thread.
        thread_id: String,
        /// Python's `checkpoint_ns` of the task, `{node}:{task id}`, after
        /// those of the graphs around it.
        checkpoint_ns: String,
    },
    /// The subgraph's own snapshot, its state as JSON.
    Snapshot(Box<Snapshot<Value>>),
}

impl TaskState {
    /// Python's form: the config, or the snapshot's state as JSON (as
    /// streamed with checkpoints).
    pub fn to_json(&self) -> Value {
        match self {
            Self::Config { thread_id, checkpoint_ns } => serde_json::json!({
                "configurable": { "thread_id": thread_id, "checkpoint_ns": checkpoint_ns }
            }),
            Self::Snapshot(snapshot) => serde_json::json!({
                "values": snapshot.state,
                "next": snapshot.next,
                "config": { "configurable": snapshot.config },
                "metadata": snapshot.metadata.as_ref().map(CheckpointMetadata::to_value),
                "created_at": snapshot.created_at,
                "parent_config": snapshot.parent_config.as_ref().map(|config| serde_json::json!({ "configurable": config })),
                "tasks": snapshot.tasks.iter().map(|task| serde_json::json!({
                    "id": task.id,
                    "name": task.name,
                    "path": task.path,
                    "error": task.error,
                    "interrupts": task.interrupts.iter().map(super::interrupt_json).collect::<Vec<_>>(),
                    "state": task.state.as_ref().map(Self::to_json),
                    "result": task.result,
                })).collect::<Vec<_>>(),
                "interrupts": snapshot.interrupts.iter().map(super::interrupt_json).collect::<Vec<_>>(),
            }),
        }
    }
}

/// The modes a stream reports, as Python's `stream_mode`: one mode yields
/// its data alone, a list yields `(mode, data)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamModes {
    /// One mode, Python's `stream_mode="values"`.
    Single(super::StreamMode),
    /// Several, Python's `stream_mode=["values", ...]`.
    List(Vec<super::StreamMode>),
}

impl StreamModes {
    pub(crate) fn modes(&self) -> Vec<super::StreamMode> {
        match self {
            Self::Single(mode) => vec![*mode],
            Self::List(modes) => modes.clone(),
        }
    }
}

/// The shape of streamed items, Python's `version`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StreamVersion {
    /// Python's default: the data alone, or a tuple with the mode and the
    /// namespace (see [`StreamChunk`]).
    #[default]
    V1,
    /// Python's `StreamPart` dicts: `{"type", "ns", "data"}`, with
    /// `"interrupts"` for values.
    V2,
}

/// The options of [`Graph::stream_with_options`](crate::Graph::stream_with_options),
/// Python's keyword arguments of `stream`.
#[derive(Debug, Clone, Default)]
pub struct StreamOptions {
    /// The modes; `None` is the graph's default, `values` for graphs and
    /// `updates` for entrypoints.
    pub stream_mode: Option<StreamModes>,
    /// Modes whose events are printed to standard output as they come,
    /// Python's `print_mode`; they are reported only if also in
    /// `stream_mode`.
    pub print_mode: Vec<super::StreamMode>,
    /// The state keys that values and updates show, Python's
    /// `output_keys`.
    pub output_keys: Option<super::OutputKeys>,
    /// Whether events of nested graphs are reported too, with their
    /// namespace, Python's `subgraphs`.
    pub subgraphs: bool,
    /// The shape of items.
    pub version: StreamVersion,
    /// Prints updates and values, Python's `debug=True`.
    pub debug: bool,
}

/// An item of [`Graph::stream_with_options`](crate::Graph::stream_with_options),
/// in the shape Python's `stream` yields it.
#[derive(Debug, Clone, PartialEq)]
pub enum StreamChunk {
    /// One mode, without subgraphs: the data.
    Data(Value),
    /// A list of modes: `(mode, data)`.
    Mode(super::StreamMode, Value),
    /// One mode with subgraphs: `(namespace, data)`.
    Namespaced(Vec<String>, Value),
    /// A list of modes with subgraphs: `(namespace, mode, data)`.
    NamespacedMode(Vec<String>, super::StreamMode, Value),
    /// Version 2: a `StreamPart`.
    Part(super::StreamPart),
}

impl StreamChunk {
    /// The item as Python's value, with tuples as arrays.
    pub fn to_json(&self) -> Value {
        match self {
            Self::Data(data) => data.clone(),
            Self::Mode(mode, data) => serde_json::json!([mode.as_str(), data]),
            Self::Namespaced(ns, data) => serde_json::json!([ns, data]),
            Self::NamespacedMode(ns, mode, data) => serde_json::json!([ns, mode.as_str(), data]),
            Self::Part(part) => part.to_json(),
        }
    }
}

/// A namespace as Python's `repr` of a tuple.
pub(crate) fn tuple_repr(ns: &[String]) -> String {
    let items: Vec<String> = ns.iter().map(|segment| format!("'{segment}'")).collect();
    match items.len() {
        1 => format!("({},)", items[0]),
        _ => format!("({})", items.join(", ")),
    }
}

/// Python's `_output`: what one event becomes, after printing it for
/// `print_mode`.
pub(crate) fn shape_event(
    event: &super::Event,
    options: &StreamOptions,
    stream_modes: &[super::StreamMode],
    print_modes: &[super::StreamMode],
) -> Option<StreamChunk> {
    let mode = event.mode();
    let ns = event.namespace.clone();
    let wanted = stream_modes.contains(&mode);
    if !print_modes.contains(&mode) && !wanted {
        return None;
    }
    let data = event.payload_with(options.output_keys.as_ref());
    if print_modes.contains(&mode) {
        let bold = format!("\x1b[1m[{}]\x1b[0m", mode.as_str());
        if options.subgraphs && !ns.is_empty() {
            let graph = format!("\x1b[1;30;33m[graph={}]\x1b[0m", tuple_repr(&ns));
            println!("{bold} {graph} {data}");
        } else {
            println!("{bold} {data}");
        }
    }
    if !wanted {
        return None;
    }
    let list = matches!(options.stream_mode, Some(StreamModes::List(_)));
    Some(match (options.version, options.subgraphs, list) {
        (StreamVersion::V2, ..) => StreamChunk::Part(event.part_with(options.output_keys.as_ref())),
        (StreamVersion::V1, true, true) => StreamChunk::NamespacedMode(ns, mode, data),
        (StreamVersion::V1, false, true) => StreamChunk::Mode(mode, data),
        (StreamVersion::V1, true, false) => StreamChunk::Namespaced(ns, data),
        (StreamVersion::V1, false, false) => StreamChunk::Data(data),
    })
}

/// The modes to ask a run for: those to report and those to print.
pub(crate) fn requested_modes(
    options: &StreamOptions,
    default: super::StreamMode,
) -> (Vec<super::StreamMode>, Vec<super::StreamMode>) {
    let requested = options.stream_mode.as_ref().map_or_else(|| vec![default], StreamModes::modes);
    let printed = if options.debug {
        vec![super::StreamMode::Updates, super::StreamMode::Values]
    } else {
        options.print_mode.clone()
    };
    (requested, printed)
}

/// Python's `_output` over a typed stream of all the modes asked for.
pub(crate) fn shape_stream<S: Send + 'static>(
    source: futures::stream::BoxStream<'static, langchain_core::Result<super::StreamItem<S>>>,
    options: StreamOptions,
    default: super::StreamMode,
) -> futures::stream::BoxStream<'static, langchain_core::Result<StreamChunk>> {
    use futures::StreamExt;
    let (requested, printed) = requested_modes(&options, default);
    let options = StreamOptions {
        stream_mode: Some(options.stream_mode.clone().unwrap_or(StreamModes::Single(default))),
        ..options
    };
    source
        .filter_map(move |item| {
            let chunk = match item {
                Ok(super::StreamItem::Event(event))
                    if options.subgraphs || event.namespace.is_empty() =>
                {
                    shape_event(&event, &options, &requested, &printed).map(Ok)
                }
                Ok(_) => None,
                Err(error) => Some(Err(error)),
            };
            async move { chunk }
        })
        .boxed()
}

/// All the modes a run is asked for.
pub(crate) fn all_modes(
    options: &StreamOptions,
    default: super::StreamMode,
) -> Vec<super::StreamMode> {
    let (mut all, printed) = requested_modes(options, default);
    for mode in printed {
        if !all.contains(&mode) {
            all.push(mode);
        }
    }
    all
}

//! Finding out where to begin, and saving where a run is.
//!
//! The layout of checkpoints follows Python LangGraph (see
//! [`langgraph_checkpoint::checkpoint::progress`]): each field of the state
//! is a channel, the next nodes are `branch:to:` channels and `Send`
//! packets, new input is the `__start__` channel, which a `__start__` task
//! applies in a step of its own, and the progress of tasks is kept as
//! pending writes.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use langchain_core::{Error, Result};
use langgraph_checkpoint::checkpoint::progress::{
    BRANCH_PREFIX, JOIN_PREFIX, ROOT, START as START_TASK, assign_task_ids_with, default_triggers,
    null_results, schedule_channels, scheduled_tasks, state_channels, state_from_channels,
    task_paths, update_task_id, update_task_path,
};
use langgraph_checkpoint::{
    CHECKPOINT_VERSION, ChannelVersions, Checkpoint, CheckpointConfig, CheckpointMetadata,
    CheckpointSaver, CheckpointTuple, ListOptions, NULL_TASK_ID, RESUME, Source, TASKS, Task,
    TaskProgress, get_checkpoint_metadata, iso_now, next_version, uuid6,
};
use serde_json::{Map, Value};

use super::delta;
use super::plan::{Joins, Planner};
use crate::graph::{Channels, END, Inner, Join, Resolved, START, State, child_namespace};
use crate::runtime::{
    Answers, CheckpointPayload, Command, DebugPayload, Durability, EventKind, Goto, Scope,
    Snapshot, SnapshotTask, StreamMode, TaskState, Write, interrupt_json, to_json,
};

/// Python's message for a `Command(resume=...)` with one answer when
/// several interrupts wait for one.
pub(crate) const MULTIPLE_INTERRUPTS: &str = concat!(
    "When there are multiple pending interrupts, you must specify the interrupt id when ",
    "resuming. Docs: ",
    "https://docs.langchain.com/oss/python/langgraph/interrupts#handling-multiple-interrupts."
);

/// Python's `EmptyInputError` of a run without input on a thread without
/// checkpoints.
fn no_input() -> Error {
    Error::Value(format!("Received no input for {START_TASK}"))
}

/// For each node, the join channels into it: Python's triggers of a node
/// besides its `branch:to:` channel.
pub(crate) fn join_triggers(joins: &[Join]) -> BTreeMap<String, Vec<String>> {
    let mut triggers: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for join in joins {
        triggers.entry(join.to.clone()).or_default().push(join.id.clone());
    }
    triggers
}

/// Python's `checkpoint_ns` of a graph, which task identifiers derive from:
/// the namespace its checkpoints are stored under (for a subgraph that
/// keeps one history per thread, without task identifiers, Python's
/// `_own_checkpoint_config`), or without checkpoints `checkpoint_ns`.
pub(crate) fn id_namespace(checkpoint_ns: &str, storage_ns: &str) -> String {
    if storage_ns.is_empty() { checkpoint_ns.to_owned() } else { storage_ns.to_owned() }
}

/// What loading and saving the checkpoints of a graph needs to know of it.
#[derive(Clone, Default)]
pub(crate) struct Layout {
    /// The channels of the graph's state keys, if it has any.
    pub schema: Option<Arc<Resolved>>,
    /// [`join_triggers`] of the graph.
    pub joins: Arc<BTreeMap<String, Vec<String>>>,
    /// [`id_namespace`] of the graph.
    pub checkpoint_ns: String,
}

impl Layout {
    /// The layout of the graph a scope runs.
    pub fn of(scope: &Scope) -> Self {
        let storage = scope.key.as_ref().map_or("", |key| key.namespace.as_str());
        Self {
            schema: scope.schema.clone(),
            joins: Arc::clone(&scope.joins),
            checkpoint_ns: id_namespace(&scope.checkpoint_ns, storage),
        }
    }

    /// The layout of `graph`, whose checkpoints are stored under
    /// `storage_ns`, with Python's `checkpoint_ns`.
    pub fn of_graph<S: State>(graph: &Inner<S>, checkpoint_ns: &str, storage_ns: &str) -> Self {
        Self {
            schema: graph.schema.clone(),
            joins: Arc::new(join_triggers(&graph.joins)),
            checkpoint_ns: id_namespace(checkpoint_ns, storage_ns),
        }
    }

    /// Python's triggers of `node`, sorted.
    fn triggers(&self, node: &str) -> Vec<String> {
        let mut triggers = default_triggers(node);
        triggers.extend(self.joins.get(node).into_iter().flatten().cloned());
        triggers.sort();
        triggers
    }
}

/// How [`Start::advance_with`] treats delta channels, Python's ways of
/// making a checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Plan {
    /// A step of a run, and `update_state` on a thread with checkpoints:
    /// counters move on, and channels due or forced snapshot.
    Step,
    /// `update_state` on a thread without checkpoints: every written delta
    /// channel snapshots, and no counters are kept.
    Fresh,
    /// `update_state` with `__copy__`: the same values and counters.
    Copy,
}

/// A point between two steps.
pub(crate) struct Start<S> {
    /// The current checkpoint; empty before the first one.
    pub id: String,
    pub parent_id: Option<String>,
    /// Python's step: `-1` for the first input, then one more per step.
    pub step: i64,
    pub state: Arc<S>,
    pub tasks: Vec<Task>,
    pub joins: Joins,
    pub progress: BTreeMap<String, TaskProgress>,
    /// The answer of an earlier `Command(resume=...)` to this step that
    /// named no interrupt, Python's `RESUME` write of `NULL_TASK_ID`.
    pub null_answer: Option<Value>,
    /// Whether this is a continuation, which moves past a configured pause.
    pub continued: bool,
    /// Whether the step that runs now is the first of a run that continues
    /// the thread, Python's `CONFIG_KEY_RESUMING` given to subgraphs.
    pub resuming: bool,
    /// The writes of `NULL_TASK_ID` of the current checkpoint not applied
    /// yet, Python's input writes of a `Command`, as results.
    pub null_writes: Vec<Value>,
    /// What task identifiers and channels need of the graph.
    layout: Layout,
    /// Format version of the current checkpoint, which task identifiers
    /// derive from.
    version: u32,
    /// Metadata of the current checkpoint, for streams.
    metadata: CheckpointMetadata,
    /// The channels of the state's keys, for a state with a schema; the
    /// state is then what they show.
    pub state_channels: Option<(Arc<Resolved>, Channels)>,
    /// Channel values of the current checkpoint, delta channels as
    /// snapshots whether stored or not: compared with the next ones to tell
    /// which changed.
    channels: Map<String, Value>,
    /// Channel values the current checkpoint stores.
    stored: Map<String, Value>,
    versions: ChannelVersions,
    versions_seen: BTreeMap<String, ChannelVersions>,
    /// Keys updated since the current checkpoint.
    updated: BTreeSet<String>,
    /// Delta channels the next checkpoint snapshots whatever their counters
    /// say, Python's `_delta_channels_forced_snapshot`.
    forced: BTreeSet<String>,
    /// Delta channels written to by the pending writes of the checkpoint as
    /// loaded, which a new branch from it snapshots.
    pending_deltas: BTreeSet<String>,
    /// With [`Durability::Exit`], what the run keeps until its checkpoint
    /// is stored at the end, Python's exit-mode accumulators.
    exit: Option<Box<ExitRun>>,
    /// Whether the run started at a checkpoint a `checkpoint_id` named,
    /// rather than the thread's latest (Python's `not _loaded_latest`).
    pub addressed: bool,
    /// For the call of a task of the functional API, its path, Python's
    /// `(PUSH, parent path, index, True)`, as JSON and as stored.
    pub call_path: Option<(Arc<Value>, String)>,
}

/// A delta channel's write of a run with [`Durability::Exit`]: its step,
/// task, task path, channel and value.
type ExitWrite = (i64, String, String, String, Value);

/// What a run with [`Durability::Exit`] keeps until it ends, Python's
/// `_exit_delta_writes` and the checkpoint it anchors them on.
struct ExitRun {
    /// The versions and stored values of the checkpoint the run started
    /// from, the last one stored.
    base_versions: ChannelVersions,
    base_stored: Map<String, Value>,
    /// The counters since the last stored snapshot, which no checkpoint the
    /// run makes before the last resets.
    counters: Option<delta::Counters>,
    /// The checkpoint the run started from, if stored, which the writes
    /// are anchored on; otherwise the identifier of the empty checkpoint
    /// made for them (Python's lazy stub).
    anchor: Option<String>,
    stub: Option<String>,
    /// The writes to delta channels, in order.
    writes: Vec<ExitWrite>,
    /// The step of the first task writes, whose task paths are kept.
    first_step: Option<i64>,
}

impl<S: State> Start<S> {
    fn empty(layout: &Layout) -> Result<Self> {
        let state_channels = match layout.schema.clone() {
            Some(schema) => {
                let channels = schema.empty()?;
                Some((schema, channels))
            }
            None => None,
        };
        Ok(Self {
            state_channels,
            id: String::new(),
            parent_id: None,
            step: -2,
            state: Arc::new(S::default()),
            tasks: Vec::new(),
            joins: Joins::new(),
            progress: BTreeMap::new(),
            null_answer: None,
            continued: false,
            resuming: false,
            null_writes: Vec::new(),
            layout: layout.clone(),
            version: CHECKPOINT_VERSION,
            metadata: CheckpointMetadata::default(),
            channels: Map::new(),
            stored: Map::new(),
            versions: ChannelVersions::new(),
            versions_seen: BTreeMap::new(),
            updated: BTreeSet::new(),
            forced: BTreeSet::new(),
            pending_deltas: BTreeSet::new(),
            exit: None,
            addressed: false,
            call_path: None,
        })
    }

    /// The step of the call of a task of the functional API: the call as
    /// the only task, run at `checkpoint_id` of the calling graph in step
    /// `step`, with what was saved for it. Python's
    /// `prepare_push_task_functional`.
    pub(crate) fn for_call(
        layout: &Layout,
        checkpoint_id: &str,
        step: u64,
        task: Task,
        saved: TaskProgress,
        path: Arc<Value>,
        resuming: bool,
    ) -> Result<Self> {
        let mut start = Self::empty(layout)?;
        start.id = checkpoint_id.to_owned();
        start.step = i64::try_from(step).unwrap_or(i64::MAX) - 1;
        start.progress.insert(task.id.clone(), saved);
        start.tasks = vec![task];
        start.resuming = resuming;
        let stored = langgraph_checkpoint::checkpoint::progress::task_path_str(&path);
        start.call_path = Some((path, stored));
        Ok(start)
    }

    /// The state at a saved checkpoint. Delta channels it does not store
    /// are rebuilt from the writes saved on its ancestors, read with
    /// `saver`, Python's `channels_from_checkpoint`.
    pub async fn from_saved(
        saved: CheckpointTuple,
        layout: &Layout,
        saver: Option<&dyn CheckpointSaver>,
    ) -> Result<Self> {
        let progress = saved.progress();
        let null_answer = saved.null_resume();
        let null_writes = null_results(&saved.pending_writes);
        let CheckpointTuple { config, checkpoint, metadata, parent_config, pending_writes } = saved;
        let step = metadata.step.unwrap_or(0);
        let metadata = metadata.clone();
        let values = checkpoint.channel_values;
        let versions = checkpoint.channel_versions;
        let tasks = scheduled_tasks(&values, &checkpoint.id, &layout.checkpoint_ns, step + 1);
        let joins = values
            .iter()
            .filter(|(channel, _)| channel.starts_with(JOIN_PREFIX))
            .map(|(channel, arrived)| {
                let arrived: BTreeSet<String> =
                    langchain_core::utils::python::from_value(arrived.clone())
                        .map_err(|e| Error::Parse(format!("saved join is not readable: {e}")))?;
                Ok((channel.clone(), arrived))
            })
            .collect::<Result<Joins>>()?;
        let mut live = values.clone();
        let mut pending_deltas = BTreeSet::new();
        let (state, state_channels) = match &layout.schema {
            Some(schema) => {
                // Keys the schema does not declare get their channels too.
                let schema = schema.with_saved(values.keys().chain(versions.keys()));
                let replay = delta::to_replay(&schema.channels, &values, &versions);
                let histories = delta::histories(saver, &config, &replay).await?;
                let channels = delta::restore(&schema.channels, &values, &histories)?;
                for (key, channel) in &channels {
                    if channel.snapshot_frequency().is_none() {
                        continue;
                    }
                    if let (true, Some(saved)) = (versions.contains_key(key), channel.saved()) {
                        live.insert(key.clone(), saved);
                    }
                }
                let is_delta = |key: &str| {
                    schema.channels.get(key).is_some_and(|c| c.snapshot_frequency().is_some())
                };
                pending_deltas = delta::with_pending_writes(&is_delta, &pending_writes);
                (schema.view(&channels, None)?, Some((schema, channels)))
            }
            None => (decode(&state_from_channels(&values))?, None),
        };
        let mut start = Self {
            state: Arc::new(state),
            state_channels,
            id: checkpoint.id,
            parent_id: parent_config.and_then(|parent| parent.checkpoint_id),
            step,
            tasks,
            joins,
            progress,
            null_answer,
            continued: true,
            resuming: false,
            null_writes,
            layout: layout.clone(),
            version: checkpoint.v,
            metadata,
            channels: live,
            stored: values,
            versions,
            versions_seen: checkpoint.versions_seen,
            updated: BTreeSet::new(),
            forced: BTreeSet::new(),
            pending_deltas,
            exit: None,
            addressed: false,
            call_path: None,
        };
        start.assign_ids()?;
        Ok(start)
    }

    /// Gives the tasks their identifiers, Python's `prepare_next_tasks`:
    /// derived from the checkpoint, the graph's namespace and the step they
    /// run in. As in Python, a checkpoint identifier that is not a UUID
    /// fails, with Python's `UUID()` message.
    pub fn assign_ids(&mut self) -> Result<()> {
        if !self.tasks.is_empty() && !self.id.is_empty() {
            langgraph_checkpoint::checkpoint::checked_checkpoint_id_bytes(&self.id)?;
        }
        let layout = &self.layout;
        assign_task_ids_with(
            &mut self.tasks,
            self.version,
            &self.id,
            &layout.checkpoint_ns,
            self.step + 1,
            &|node| layout.triggers(node),
        );
        // Interrupts stored by Python do not name their node.
        for task in &self.tasks {
            if let Some(progress) = self.progress.get_mut(&task.id) {
                for open in progress.interrupts.iter_mut().filter(|open| open.node.is_empty()) {
                    open.node.clone_from(&task.node);
                }
            }
        }
        Ok(())
    }

    /// Python's `checkpoint_ns` of the graph, which task identifiers derive
    /// from.
    pub fn id_namespace(&self) -> &str {
        &self.layout.checkpoint_ns
    }

    /// Format version of the current checkpoint.
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Whether `key` is a channel of the state that checkpoints leave out
    /// (`UntrackedValue`): Python saves neither its value nor its writes.
    pub fn is_untracked(&self, key: &str) -> bool {
        self.state_channels.as_ref().is_some_and(|(_, channels)| {
            channels.get(key).is_some_and(|channel| channel.is_untracked())
        })
    }

    /// Whether `key` is a [hidden](crate::channels::Channel::is_hidden)
    /// channel of the state.
    pub fn is_hidden(&self, key: &str) -> bool {
        self.state_channels.as_ref().is_some_and(|(_, channels)| {
            channels.get(key).is_some_and(|channel| channel.is_hidden())
        })
    }

    /// Whether `key` is a channel of a state with a schema.
    fn is_state_channel(&self, key: &str) -> bool {
        self.state_channels.as_ref().is_some_and(|(_, channels)| channels.contains_key(key))
    }

    /// Whether `key` is a delta channel of the state.
    fn is_delta(&self, key: &str) -> bool {
        self.state_channels.as_ref().is_some_and(|(_, channels)| {
            channels.get(key).is_some_and(|channel| channel.snapshot_frequency().is_some())
        })
    }

    /// A new branch starts at the current checkpoint: the delta channels its
    /// pending writes wrote to snapshot at the next checkpoint, as those
    /// writes belong to the branch that consumed them.
    pub fn fork_deltas(&mut self) {
        self.forced.extend(self.pending_deltas.iter().cloned());
    }

    /// Applies the input writes of a `Command` saved on this checkpoint,
    /// Python's `NULL_TASK_ID` writes applied when a checkpoint is loaded:
    /// updates go to the state, and the nodes they go to join the tasks of
    /// the step.
    pub fn apply_null_writes(&mut self, graph: &Inner<S>) -> Result<()> {
        let writes = std::mem::take(&mut self.null_writes);
        if writes.is_empty() {
            return Ok(());
        }
        let mut updates = Vec::new();
        let mut planner = Planner::new(graph);
        planner.keep(std::mem::take(&mut self.tasks));
        for write in writes {
            let command: Command<S::Update> = langchain_core::utils::python::from_value(write)
                .map_err(|e| Error::Parse(format!("saved input does not fit this graph: {e}")))?;
            updates.extend(command.update);
            planner.follow(command.goto)?;
        }
        self.apply(updates)?;
        self.tasks = planner.finish();
        self.assign_ids()
    }

    /// The values of the private channels among `keys`, for nodes that
    /// read them.
    pub fn private_values(&self, keys: &[String]) -> Map<String, Value> {
        let Some((schema, channels)) = &self.state_channels else { return Map::new() };
        keys.iter()
            .filter(|key| !schema.defaults.contains_key(*key))
            .filter_map(|key| Some((key.clone(), channels.get(key)?.get()?)))
            .collect()
    }

    /// Records that these nodes ran on the current versions of their
    /// trigger channels: Python's `apply_writes`, which does
    /// `versions_seen.setdefault(task.name, {}).update(...)` over the
    /// channels among `task.triggers` that have a version.
    pub fn seen<'a>(&mut self, nodes: impl IntoIterator<Item = &'a str>) {
        for node in nodes {
            let triggers = self.layout.triggers(node);
            let seen = self.versions_seen.entry(node.to_owned()).or_default();
            for channel in triggers {
                if let Some(version) = self.versions.get(&channel) {
                    seen.insert(channel, version.clone());
                }
            }
        }
    }

    /// Records tasks whose triggers have no version (Python's
    /// `update_state` tasks, triggered by `__interrupt__`, and the input's
    /// `__input__` task, triggered by nothing): only
    /// `versions_seen.setdefault(task.name, {})`.
    pub fn seen_untriggered<'a>(&mut self, nodes: impl IntoIterator<Item = &'a str>) {
        for node in nodes {
            self.versions_seen.entry(node.to_owned()).or_default();
        }
    }

    /// The path of `task`, as stored with its writes.
    pub fn task_path(&self, task: &Task) -> String {
        if let Some((_, path)) = &self.call_path {
            return path.clone();
        }
        let index = self.tasks.iter().position(|t| t.id == task.id);
        index.and_then(|index| task_paths(&self.tasks).into_iter().nth(index)).unwrap_or_default()
    }

    fn values(&self) -> Result<Map<String, Value>> {
        let mut values = match &self.state_channels {
            Some((_, channels)) => Resolved::checkpoint(channels),
            None => state_channels(to_json(&*self.state)?),
        };
        schedule_channels(&mut values, &self.tasks);
        for (join, arrived) in &self.joins {
            values.insert(join.clone(), to_json(arrived)?);
        }
        Ok(values)
    }

    /// Applies the updates of a step, in order: through the channels of the
    /// state's keys, as Python's `apply_writes`, or with [`State::apply`].
    pub fn apply(&mut self, updates: Vec<S::Update>) -> Result<()> {
        if self.state_channels.is_none() {
            // No copy is made unless a node kept the state.
            let state = Arc::make_mut(&mut self.state);
            for update in updates {
                state.apply(update)?;
            }
            return Ok(());
        }
        let updates = updates.iter().map(to_json).collect::<Result<Vec<_>>>()?;
        // Python snapshots a delta channel at the step an overwrite of it
        // was written (`after_tick`).
        let overwritten: Vec<String> = updates
            .iter()
            .flat_map(|update| delta::overwritten(&|key| self.is_delta(key), update))
            .collect();
        self.forced.extend(overwritten);
        if let Some((schema, channels)) = &mut self.state_channels {
            let changed = schema.apply(channels, updates, None)?;
            self.updated.extend(changed);
            self.state = Arc::new(schema.view(channels, None)?);
        }
        Ok(())
    }

    /// Python's `finish` of the state's channels, when no node is left to
    /// run but deferred ones and sends.
    pub fn finish(&mut self) -> Result<()> {
        if let Some((schema, channels)) = &mut self.state_channels
            && Resolved::finish(channels)
        {
            self.state = Arc::new(schema.view(channels, None)?);
        }
        Ok(())
    }

    /// The state a task reads: the state with the managed values of a task
    /// with `remaining` steps, if the state has any.
    pub fn task_state(&self, remaining: usize) -> Result<Arc<S>> {
        match &self.state_channels {
            Some((schema, channels)) if !schema.managed.is_empty() => {
                Ok(Arc::new(schema.view(channels, Some(remaining))?))
            }
            _ => Ok(Arc::clone(&self.state)),
        }
    }

    /// Python's fresh read of a route: the state with only `update`
    /// applied, managed values included.
    pub fn fresh(&self, update: Option<&S::Update>, remaining: usize) -> Result<S> {
        match &self.state_channels {
            Some((schema, channels)) => {
                let update = update.map(to_json).transpose()?;
                let fresh = schema.fresh(channels, update)?;
                schema.view(&fresh, Some(remaining))
            }
            None => {
                let mut state = (*self.state).clone();
                if let Some(update) = update {
                    // A copy of the update, which is not `Clone`.
                    let copy: S::Update =
                        langchain_core::utils::python::from_value(to_json(update)?)
                            .map_err(|e| Error::Parse(format!("an update is not readable: {e}")))?;
                    state.apply(copy)?;
                }
                Ok(state)
            }
        }
    }

    /// Makes this a new checkpoint that follows the current one.
    pub async fn advance(&mut self, scope: &Scope, source: Source) -> Result<()> {
        let step = self.step;
        self.advance_with(scope, source, Plan::Step, step).await
    }

    /// The delta channels of the state with their snapshot frequencies.
    fn deltas(&self) -> Vec<(String, usize)> {
        let Some((_, channels)) = &self.state_channels else { return Vec::new() };
        channels
            .iter()
            .filter_map(|(key, channel)| Some((key.clone(), channel.snapshot_frequency()?)))
            .collect()
    }

    /// Makes this a new checkpoint that follows the current one, its
    /// identifier made with `clock_seq` (Python's `uuid6(clock_seq=...)`),
    /// its delta channels stored as `plan` says, as Python's
    /// `create_checkpoint` and the counters of `_put_checkpoint`.
    pub async fn advance_with(
        &mut self,
        scope: &Scope,
        source: Source,
        plan: Plan,
        clock_seq: i64,
    ) -> Result<()> {
        // The empty checkpoint exit mode may anchor writes on comes first.
        let stub_id = (self.id.is_empty()
            && self.exit.is_none()
            && plan == Plan::Step
            && scope.writer().is_some_and(|(writer, _)| writer.mode() == Durability::Exit))
        .then(|| uuid6(clock_seq));
        self.parent_id =
            Some(std::mem::replace(&mut self.id, uuid6(clock_seq))).filter(|id| !id.is_empty());
        self.version = CHECKPOINT_VERSION;
        self.assign_ids()?;
        self.progress.clear();
        self.null_answer = None;
        self.null_writes.clear();
        let updated = std::mem::take(&mut self.updated);
        let Some((writer, key)) = scope.writer() else { return Ok(()) };
        let next = |current: Option<&str>| match scope.saver.as_deref() {
            Some(saver) => saver.get_next_version(current),
            None => next_version(current),
        };
        let deltas = self.deltas();
        // Python gives a delta channel a version when it is written; until
        // then it has none and is not stored.
        let mut values = self.values()?;
        for (key, _) in &deltas {
            if !self.versions.contains_key(key) && !updated.contains(key) {
                values.remove(key);
            }
        }
        // A channel gets a new version when its value changes, appears or
        // goes away. A channel of the state gets one whenever it was
        // updated, as Python's `apply_writes` gives one to every channel
        // whose `update` reports a change (an untracked one too, which saves
        // no value), and not for the value it starts with (Python's `typ()`
        // of a reducer's channel), which only a write makes part of a
        // checkpoint.
        let stored_versions = self.versions.clone();
        // Python's `apply_writes`: every channel the step changes gets the
        // same version, the one after the highest of all channels.
        let step_version = next(self.versions.values().max().map(String::as_str));
        let mut new_versions = ChannelVersions::new();
        let names: BTreeSet<&String> =
            values.keys().chain(self.channels.keys()).chain(updated.iter()).collect();
        for name in names {
            if self.is_hidden(name) {
                continue;
            }
            let changed = values.get(name) != self.channels.get(name);
            let bumps = if self.is_state_channel(name) {
                updated.contains(name) || (changed && self.channels.contains_key(name))
            } else {
                changed
            };
            if bumps {
                new_versions.insert(name.clone(), step_version.clone());
            }
        }
        self.versions.extend(new_versions.clone());
        let updated_channels: Vec<String> = new_versions.keys().cloned().collect();
        // Which delta channels store a snapshot, and the counters after.
        // Python's exit mode: checkpoints before the last are not stored, so
        // they neither snapshot nor reset counters; the stored one snapshots
        // what is due, and the other writes of the run are anchored on the
        // checkpoint it started from.
        let exit = writer.mode() == Durability::Exit && plan == Plan::Step;
        if exit && self.exit.is_none() {
            self.exit = Some(Box::new(ExitRun {
                base_versions: stored_versions.clone(),
                base_stored: self.stored.clone(),
                counters: None,
                anchor: self.parent_id.clone(),
                stub: stub_id,
                writes: Vec::new(),
                first_step: None,
            }));
        }
        let previous = match self.exit.as_ref().and_then(|run| run.counters.clone()) {
            Some(running) if exit => running,
            _ => delta::counters(&self.metadata),
        };
        let (snapshots, counters) = match plan {
            Plan::Copy => (BTreeSet::new(), previous),
            Plan::Fresh => {
                let all = deltas
                    .iter()
                    .filter(|(key, _)| self.versions.contains_key(key))
                    .map(|(key, _)| key.clone())
                    .collect();
                (all, delta::Counters::new())
            }
            Plan::Step => {
                let mut counters =
                    delta::next_counters(&previous, deltas.iter().map(|(key, _)| key), &updated);
                let mut snapshots = delta::due(
                    deltas.iter().map(|(key, frequency)| (key, *frequency)),
                    &counters,
                    &self.versions,
                );
                snapshots.extend(self.forced.iter().cloned());
                if let (true, Some(run)) = (exit, self.exit.as_mut()) {
                    run.counters = Some(counters.clone());
                    // A checkpoint that may have children snapshots what
                    // the run wrote instead (Python's `not _loaded_latest`).
                    if self.addressed && run.anchor.is_some() {
                        snapshots.extend(run.writes.iter().map(|write| write.3.clone()));
                    }
                }
                for key in &snapshots {
                    counters.insert(key.clone(), (0, 0));
                }
                (snapshots, counters)
            }
        };
        // `put` stores the value of a channel only with a new version, so a
        // snapshot of a channel whose version did not move bumps it.
        let mut bumped = BTreeMap::new();
        let last_stored = match &self.exit {
            Some(run) if exit => &run.base_versions,
            _ => &stored_versions,
        };
        for key in &snapshots {
            let old = self.versions.get(key).cloned();
            if old.is_some() && old.as_ref() != last_stored.get(key) {
                continue;
            }
            let version = next(old.as_deref());
            bumped.insert(key.clone(), (old, version.clone()));
            new_versions.insert(key.clone(), version.clone());
            self.versions.insert(key.clone(), version);
            if let Some(saved) = self.channel_saved(key) {
                values.insert(key.clone(), saved);
            }
        }
        self.versions_seen = delta::mark_bumps_seen(&self.versions_seen, &bumped, &BTreeMap::new());
        // Nothing is stored before the run ends in exit mode.
        if !exit {
            self.forced.retain(|key| !snapshots.contains(key));
        }
        // Delta channels are stored as snapshots where they snapshot, and
        // otherwise as the value stored with their current version, if any.
        let mut stored = values.clone();
        for (key, _) in &deltas {
            if snapshots.contains(key) {
                continue;
            }
            let kept = match &self.exit {
                // What is stored is what the run started from.
                Some(run) if exit => run
                    .base_stored
                    .get(key)
                    .filter(|_| self.versions.get(key) == run.base_versions.get(key)),
                _ => self.stored.get(key).filter(|_| !new_versions.contains_key(key)),
            };
            match kept {
                Some(kept) => {
                    stored.insert(key.clone(), kept.clone());
                }
                None => {
                    stored.remove(key);
                }
            }
        }
        // Python's `create_checkpoint` stores only channels with a version.
        stored.retain(|key, _| !self.is_state_channel(key) || self.versions.contains_key(key));
        self.channels = values;
        self.stored = stored.clone();
        let checkpoint = Checkpoint {
            v: CHECKPOINT_VERSION,
            id: self.id.clone(),
            ts: iso_now(),
            channel_values: stored,
            channel_versions: self.versions.clone(),
            versions_seen: self.versions_seen.clone(),
            updated_channels: Some(updated_channels),
        };
        let mut metadata = CheckpointMetadata {
            source: Some(source),
            step: Some(self.step),
            parents: Some((*scope.parents).clone()),
            ..CheckpointMetadata::default()
        };
        if plan != Plan::Fresh {
            delta::set_counters(&mut metadata, &counters);
        }
        let metadata = get_checkpoint_metadata(&scope.metadata, &metadata);
        self.metadata = metadata.clone();
        if let (true, Some(run)) = (exit, &self.exit) {
            writer.write(exit_anchor(run, key, &snapshots)).await?;
        }
        let config = CheckpointConfig::from_key(key, self.parent_id.clone());
        let checkpoint = Box::new(checkpoint);
        writer.write(Write::Checkpoint { config, checkpoint, metadata, new_versions }).await
    }

    /// The saved form of the state's channel `key`.
    fn channel_saved(&self, key: &str) -> Option<Value> {
        self.state_channels.as_ref()?.1.get(key)?.saved()
    }
}

impl<S: State> Start<S> {
    /// Keeps the writes of a finished task (or of the error handler that ran
    /// for one, at `path`) to delta channels for the end of a run with
    /// [`Durability::Exit`], Python's `after_tick` capture; on the first
    /// step not the results the checkpoint already stores.
    pub fn keep_exit_writes(
        &mut self,
        task: &Task,
        path: Option<String>,
        command: &Command<S::Update>,
    ) -> Result<()> {
        if self.exit.is_none() {
            return Ok(());
        }
        let result = to_json(command)?;
        let writes: Vec<(String, Value)> =
            langgraph_checkpoint::checkpoint::progress::result_writes(&result)
                .into_iter()
                .filter(|(channel, _)| self.is_delta(channel))
                .collect();
        let step = self.step + 1;
        let loaded = self.progress.get(&task.id).is_some_and(|done| done.result.is_some());
        let path = path.unwrap_or_else(|| self.task_path(task));
        let Some(run) = self.exit.as_mut() else { return Ok(()) };
        let first = *run.first_step.get_or_insert(step) == step;
        if first && loaded {
            return Ok(());
        }
        run.writes.extend(
            writes
                .into_iter()
                .map(|(channel, value)| (step, task.id.clone(), path.clone(), channel, value)),
        );
        Ok(())
    }
}

/// Python's `exit_delta_task_id`: the task identifier with the step in its
/// first group, never [`NULL_TASK_ID`].
fn exit_delta_task_id(step: i64, task_id: &str) -> String {
    let parts: Vec<&str> = task_id.split('-').collect();
    let rest = parts.get(1..).map(|rest| rest.join("-")).unwrap_or_default();
    let synthetic = format!("{}-{rest}", python_padded(step, 8));
    if synthetic == NULL_TASK_ID {
        format!("{}-0000-0000-0000-000000000001", python_padded(step, 8))
    } else {
        synthetic
    }
}

/// Python's `exit_delta_late_task_id`: sorts after every task identifier,
/// in step order.
fn exit_delta_late_task_id(step: i64, task_id: &str) -> String {
    let parts: Vec<&str> = task_id.split('-').collect();
    let tail = parts.get(3..).map(|rest| rest.join("-")).unwrap_or_default();
    let step = u64::try_from(step).unwrap_or(0);
    format!("ffffffff-{:04x}-{:04x}-{tail}", step >> 16, step & 0xFFFF)
}

/// Python's `f"{n:0{width}d}"`.
fn python_padded(n: i64, width: usize) -> String {
    if n < 0 {
        format!("-{:0w$}", n.unsigned_abs(), w = width.saturating_sub(1))
    } else {
        format!("{n:0width$}")
    }
}

/// Python's `_put_exit_delta_writes`: the writes of the run to delta
/// channels the stored checkpoint does not snapshot, anchored on the
/// checkpoint the run started from, or on an empty one made for them.
fn exit_anchor(
    run: &ExitRun,
    key: &langgraph_checkpoint::ThreadKey,
    snapshots: &BTreeSet<String>,
) -> Write {
    let pending: Vec<&ExitWrite> =
        run.writes.iter().filter(|write| !snapshots.contains(&write.3)).collect();
    let anchor_id = run.anchor.clone().or_else(|| run.stub.clone());
    let stub = match (&run.anchor, &run.stub, pending.is_empty()) {
        (None, Some(stub), false) => {
            let checkpoint = Checkpoint {
                v: CHECKPOINT_VERSION,
                id: stub.clone(),
                ts: iso_now(),
                channel_values: Map::new(),
                channel_versions: ChannelVersions::new(),
                versions_seen: BTreeMap::new(),
                updated_channels: None,
            };
            let metadata = CheckpointMetadata { step: Some(-2), ..CheckpointMetadata::default() };
            Some((CheckpointConfig::from_key(key, None), Box::new(checkpoint), metadata))
        }
        _ => None,
    };
    let mut groups: Vec<crate::runtime::WriteGroup> = Vec::new();
    for (step, task_id, path, channel, value) in pending {
        let (id, path) = if task_id == NULL_TASK_ID {
            (exit_delta_task_id(*step, task_id), String::new())
        } else if Some(*step) == run.first_step {
            (exit_delta_task_id(*step, task_id), path.clone())
        } else {
            (
                exit_delta_late_task_id(*step, task_id),
                format!("~~{}{path}", python_padded(*step, 10)),
            )
        };
        match groups.iter_mut().find(|(other, other_path, _)| *other == id && *other_path == path) {
            Some((.., entries)) => entries.push((channel.clone(), value.clone())),
            None => groups.push((id, path, vec![(channel.clone(), value.clone())])),
        }
    }
    if anchor_id.is_none() {
        groups.clear();
    }
    Write::Exit { stub, anchor: CheckpointConfig::from_key(key, anchor_id), groups }
}

impl<S: State> Start<S> {
    /// Reports the current checkpoint for [`StreamMode::Checkpoints`] and
    /// [`StreamMode::Debug`], as Python does at the start of each step
    /// (`_prepare_tasks_and_emit_checkpoint`): only graphs with a
    /// checkpointer make checkpoints.
    pub fn emit_checkpoint(&self, graph: &Inner<S>, scope: &Scope) -> Result<()> {
        let (checkpoints, debug) =
            (scope.wants(StreamMode::Checkpoints), scope.wants(StreamMode::Debug));
        if !(checkpoints || debug)
            || self.id.is_empty()
            || scope.sink.as_ref().is_some_and(|sink| sink.functional_task)
        {
            return Ok(());
        }
        let Some((_, key)) = scope.writer() else { return Ok(()) };
        let payload = self.checkpoint_payload(graph, scope, &key.thread_id)?;
        if checkpoints {
            let payload = Box::new(payload.clone());
            scope.emit(StreamMode::Checkpoints, "", || Ok(EventKind::Checkpoint(payload)))?;
        }
        if debug {
            let debug = DebugPayload {
                step: self.step,
                timestamp: iso_now(),
                kind: "checkpoint".to_owned(),
                payload: to_json(&payload)?,
            };
            scope.emit(StreamMode::Debug, "", || Ok(EventKind::Debug(Box::new(debug))))?;
        }
        Ok(())
    }

    /// Python `map_debug_checkpoint`.
    fn checkpoint_payload(
        &self,
        graph: &Inner<S>,
        scope: &Scope,
        thread_id: &str,
    ) -> Result<CheckpointPayload> {
        let parents = self.metadata.parents.clone().unwrap_or_default();
        let config = |id: &str| {
            let mut configurable = Map::new();
            configurable.insert("thread_id".into(), thread_id.into());
            configurable.insert("checkpoint_ns".into(), (*scope.checkpoint_ns).into());
            configurable.insert("checkpoint_id".into(), id.into());
            if !parents.is_empty() {
                let mut map: Map<String, Value> =
                    parents.iter().map(|(ns, id)| (ns.clone(), id.clone().into())).collect();
                map.insert(scope.checkpoint_ns.to_string(), id.into());
                configurable.insert("checkpoint_map".into(), Value::Object(map));
            }
            serde_json::json!({ "configurable": configurable })
        };
        let tasks = self
            .tasks
            .iter()
            .map(|task| {
                let done = self.progress.get(&task.id).cloned().unwrap_or_default();
                let interrupts: Vec<Value> = done.interrupts.iter().map(interrupt_json).collect();
                let result = done
                    .result
                    .as_ref()
                    .and_then(|result| result.get("update"))
                    .filter(|update| match update {
                        Value::Object(fields) => !fields.is_empty(),
                        Value::Null => false,
                        _ => true,
                    })
                    .cloned();
                // Python's `task_states`: where the checkpoints of a
                // subgraph task are.
                let state = match graph.nodes.get(&task.node) {
                    Some(node) if node.subgraph.is_some() => TaskState::Config {
                        thread_id: thread_id.to_owned(),
                        checkpoint_ns: scope.task_checkpoint_ns(&task.node, &task.id),
                    }
                    .to_json(),
                    _ => Value::Null,
                };
                match (&done.error, result) {
                    (Some(error), _) => serde_json::json!({
                        "id": task.id, "name": task.node, "error": error, "state": state,
                    }),
                    (None, Some(result)) => serde_json::json!({
                        "id": task.id, "name": task.node, "result": result,
                        "interrupts": interrupts, "state": state,
                    }),
                    (None, None) => serde_json::json!({
                        "id": task.id, "name": task.node, "interrupts": interrupts, "state": state,
                    }),
                }
            })
            .collect();
        Ok(CheckpointPayload {
            config: config(&self.id),
            metadata: self.metadata.to_value(),
            values: to_json(&*self.state)?,
            next: self.tasks.iter().map(|task| task.node.clone()).collect(),
            parent_config: self.parent_id.as_deref().map_or(Value::Null, config),
            tasks,
        })
    }
}

fn decode<S: State>(state: &Value) -> Result<S> {
    S::deserialize(state)
        .map_err(|e| Error::Parse(format!("saved state does not fit this graph: {e}")))
}

async fn load(scope: &Scope, id: Option<&str>) -> Result<Option<CheckpointTuple>> {
    let Some((saver, key)) = scope.persistence() else { return Ok(None) };
    let saved = saver.get_tuple(&CheckpointConfig::from_key(key, id.map(str::to_owned))).await?;
    if saved.is_none() && id.is_some() {
        return Err(Error::InvalidInput("this thread has no such checkpoint".into()));
    }
    Ok(saved)
}

async fn load_existing(scope: &Scope, id: Option<&str>) -> Result<CheckpointTuple> {
    load(scope, id).await?.ok_or_else(no_input)
}

/// Loads a saved checkpoint for the graph `scope` runs, rebuilding its
/// delta channels with the scope's saver.
pub(crate) async fn restore<S: State>(scope: &Scope, saved: CheckpointTuple) -> Result<Start<S>> {
    Start::from_saved(saved, &Layout::of(scope), scope.saver.as_deref()).await
}

/// Saves new input as a checkpoint whose only task, `__start__`, applies it.
pub(crate) async fn start<S: State>(
    scope: &Scope,
    checkpoint_id: Option<&str>,
    update: S::Update,
) -> Result<Start<S>> {
    let mut start = match load(scope, checkpoint_id).await? {
        Some(saved) => restore(scope, saved).await?,
        None => Start::empty(&Layout::of(scope))?,
    };
    start.addressed = checkpoint_id.is_some();
    // New input drops the unfinished tasks, whose writes are then not part
    // of this branch (Python's `_first` without a resume).
    start.fork_deltas();
    start.continued = false;
    start.joins.clear();
    start.step += 1;
    start.tasks = vec![Task::new(START_TASK, Some(to_json(&update)?))];
    // Python's input task `__input__`, triggered by nothing.
    start.seen_untriggered(["__input__"]);
    start.advance(scope, Source::Input).await?;
    Ok(start)
}

/// Loads unfinished work, Python's run with `None` as input. An older
/// checkpoint is copied (Python's fork), so that its nodes run again
/// instead of reusing results.
///
/// Like Python, which keeps the answer of a `Command(resume=...)` that named
/// no interrupt until its step is done, a step that failed after such an
/// answer gives it again to the first question without an answer.
pub(crate) async fn proceed<S: State>(
    scope: &Scope,
    checkpoint_id: Option<&str>,
) -> Result<Start<S>> {
    let mut start = restore(scope, load_existing(scope, checkpoint_id).await?).await?;
    start.addressed = checkpoint_id.is_some();
    if checkpoint_id.is_some() {
        start.time_travel(scope).await?;
    }
    Ok(start)
}

impl<S: State> Start<S> {
    /// Python's replay from a chosen checkpoint: answers saved for the step
    /// are not reused, and unless the checkpoint is itself a fork or an
    /// update, a fork checkpoint starts the new branch, carrying the input
    /// writes.
    async fn time_travel(&mut self, scope: &Scope) -> Result<()> {
        self.null_answer = None;
        // The tasks run again, so the writes saved on the checkpoint belong
        // to another branch (Python's `is_replaying`).
        self.fork_deltas();
        // Python's `forks` needs `is_resuming`: a checkpoint with channel
        // versions. An empty one is not forked.
        let resuming = !self.versions.is_empty();
        if !resuming || matches!(self.metadata.source, Some(Source::Update | Source::Fork)) {
            // Finished tasks run again (Python's `is_replaying`).
            self.progress.clear();
            return Ok(());
        }
        self.step += 1;
        let carried = std::mem::take(&mut self.null_writes);
        self.advance(scope, Source::Fork).await?;
        self.null_writes = carried;
        Ok(())
    }
}

/// Python's `is_xxh3_128_hexdigest`: an interrupt identifier.
fn is_interrupt_id(key: &str) -> bool {
    key.len() == 32 && key.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Python's `UnknownInterruptError`.
fn unknown_interrupt(
    message: impl Into<String>,
    reason: &str,
    interrupt_ids: Vec<String>,
    pending_ids: Vec<String>,
) -> Error {
    Error::UnknownInterrupt {
        message: message.into(),
        reason: reason.into(),
        interrupt_ids,
        pending_ids,
    }
}

/// The interrupts of tasks that have not finished, once each: those of
/// a call of a task of the functional API are those of its caller too.
fn open_interrupts(progress: &BTreeMap<String, TaskProgress>) -> impl Iterator<Item = &str> {
    progress
        .values()
        .filter(|progress| progress.result.is_none())
        .flat_map(|progress| progress.interrupts.iter().map(|open| open.id.as_str()))
        .collect::<BTreeSet<_>>()
        .into_iter()
}

/// The writes of a `Command` given as the input of a run, Python's
/// `map_command`: each key of the update, `branch:to:` channels for the
/// nodes it goes to, and `Send` packets.
fn command_writes<U: serde::Serialize>(command: &Command<U>) -> Result<Vec<(String, Value)>> {
    let mut writes = Vec::new();
    match command.update.as_ref().map(to_json).transpose()? {
        None | Some(Value::Null) => {}
        Some(Value::Object(fields)) => writes.extend(fields),
        Some(other) => writes.push((ROOT.to_owned(), other)),
    }
    for goto in &command.goto.0 {
        match goto {
            Goto::Node(node) => writes.push((format!("{BRANCH_PREFIX}{node}"), Value::Null)),
            Goto::Send { .. } => {
                let send = to_json(goto)?;
                writes.push((TASKS.to_owned(), send.get("Send").cloned().unwrap_or(Value::Null)));
            }
        }
    }
    Ok(writes)
}

/// Continues a thread with a `Command` as input, Python's `_first` with a
/// `Command`: its answers go to the open interrupts, its update and the
/// nodes it goes to are saved as input writes of the checkpoint
/// (`NULL_TASK_ID`) and applied before the step runs.
///
/// Fails as Python does: `There is no parent graph` for a command to the
/// parent; `Cannot use Command(resume=...) without checkpointer`; one
/// answer for several open interrupts; `Received empty Command input`.
/// Answers by identifier that name no open interrupt are ignored, unless
/// `strict` (Python's `CONFIG_KEY_STRICT_RESUME`), which also rejects an
/// empty map and one answer for several open interrupts with
/// `UnknownInterruptError`. As in Python, an answer that is an object whose
/// keys are all interrupt identifiers is a map of answers.
pub(crate) async fn command<S: State>(
    scope: &Scope,
    checkpoint_id: Option<&str>,
    mut command: Command<S::Update>,
    strict: bool,
) -> Result<(Start<S>, BTreeMap<String, Value>)> {
    if command.graph.as_deref() == Some(Command::<S::Update>::PARENT) {
        return Err(Error::InvalidUpdate("There is no parent graph".into()));
    }
    if command.resume.is_some() && scope.saver.is_none() {
        return Err(Error::Value("Cannot use Command(resume=...) without checkpointer".into()));
    }
    let saved = load(scope, checkpoint_id).await?;
    // Python's `resume_is_map`.
    if let Some(Answers::One(Value::Object(map))) = &command.resume
        && map.keys().all(|key| is_interrupt_id(key))
    {
        let map = map.clone().into_iter().collect();
        command.resume = Some(Answers::ById(map));
    }
    // Nested graphs inherit the setting; a finished task of a checkpoint
    // the thread moved past can interrupt again.
    let strict = strict
        && !scope.nested
        && command.resume.is_some()
        && match &saved {
            Some(saved) => !superseded(scope, checkpoint_id, &saved.checkpoint.id).await?,
            None => true,
        };
    let pending_ids = || -> Vec<String> {
        let progress = saved.as_ref().map(CheckpointTuple::progress).unwrap_or_default();
        open_interrupts(&progress).map(str::to_owned).collect()
    };
    if strict && let Some(Answers::ById(map)) = &command.resume {
        let pending = pending_ids();
        if map.is_empty() {
            return Err(unknown_interrupt(
                "The resume map names no interrupt",
                "empty_map",
                Vec::new(),
                pending,
            ));
        }
        let unknown: Vec<String> = map.keys().filter(|id| !pending.contains(id)).cloned().collect();
        if let Some(first) = unknown.first() {
            return Err(unknown_interrupt(
                format!("Unknown or already-consumed interrupt: {first}"),
                "not_pending",
                unknown.clone(),
                pending,
            ));
        }
    }
    let mut writes = command_writes(&command)?;
    let mut answers = BTreeMap::new();
    let mut null_answer = None;
    let by_id = matches!(command.resume, Some(Answers::ById(_)));
    match (command.resume, &saved) {
        (Some(Answers::ById(by_id)), _) => answers = by_id,
        (Some(Answers::One(answer)), _) => {
            let pending = pending_ids();
            if pending.len() > 1 {
                if strict {
                    return Err(unknown_interrupt(
                        MULTIPLE_INTERRUPTS,
                        "ambiguous",
                        Vec::new(),
                        pending,
                    ));
                }
                return Err(Error::Value(MULTIPLE_INTERRUPTS.into()));
            }
            writes.push((RESUME.to_owned(), answer.clone()));
            null_answer = Some(answer);
        }
        (None, _) => {}
    }
    if writes.is_empty() && !by_id {
        return Err(Error::Value("Received empty Command input".into()));
    }
    let Some(saved) = saved else { return Err(no_input()) };
    let mut start: Start<S> = restore(scope, saved).await?;
    start.addressed = checkpoint_id.is_some();
    // A resume at a chosen checkpoint answers it; anything else replays it.
    if checkpoint_id.is_some() && null_answer.is_none() && !by_id {
        start.time_travel(scope).await?;
        // Python carries the writes of the command into the fork without
        // saving them, and snapshots their delta channels.
        let carried: Vec<langgraph_checkpoint::PendingWrite> = writes
            .iter()
            .map(|(channel, value)| (NULL_TASK_ID.to_owned(), channel.clone(), value.clone()))
            .collect();
        let forced = delta::with_pending_writes(&|key| start.is_delta(key), &carried);
        start.forced.extend(forced);
    }
    if let Some((writer, key)) = scope.writer()
        && !writes.is_empty()
    {
        let write = Write::Writes {
            config: CheckpointConfig::from_key(key, Some(start.id.clone())),
            task_id: NULL_TASK_ID.to_owned(),
            task_path: String::new(),
            writes: writes.clone(),
        };
        writer.write(write).await?;
    }
    let pending: Vec<(String, Value)> =
        writes.into_iter().filter(|(channel, _)| channel != RESUME).collect();
    start.null_writes.extend(pending.iter().filter_map(|(channel, value)| {
        langgraph_checkpoint::checkpoint::progress::result_from_writes([(channel.as_str(), value)])
    }));
    if null_answer.is_some() {
        start.null_answer = null_answer;
    }
    Ok((start, answers))
}

/// Python's `_infer_as_node`: the node that read the newest channel
/// version, or `__start__` on a thread where no node ran; `None` when two
/// entries are equally new.
fn infer_as_node(
    versions_seen: &BTreeMap<String, ChannelVersions>,
    is_node: impl Fn(&str) -> bool,
) -> Option<String> {
    let versions_seen = &delta::versions_seen_without_bumps(versions_seen);
    if !versions_seen.values().any(|seen| !seen.is_empty()) {
        return Some(START.to_owned());
    }
    let mut last: Vec<(&String, &String)> = versions_seen
        .iter()
        .filter(|(node, _)| is_node(node))
        .flat_map(|(node, seen)| seen.values().map(move |version| (version, node)))
        .collect();
    last.sort();
    match &last[..] {
        [.., (version, node)] if last.len() == 1 => {
            let _ = version;
            Some((*node).clone())
        }
        [.., (before, _), (version, node)] if before != version => Some((*node).clone()),
        _ => None,
    }
}

/// Python `bulk_update_state`: each superstep makes a new checkpoint
/// (source `update`, one step on) with its updates applied, as output of
/// their nodes; what follows those nodes runs next. Returns the last
/// checkpoint.
pub(crate) async fn bulk_update_state<S: State>(
    graph: &Inner<S>,
    scope: &Scope,
    checkpoint_id: Option<&str>,
    supersteps: Vec<Vec<crate::runtime::StateUpdate<S::Update>>>,
) -> Result<String> {
    if supersteps.is_empty() {
        return Err(Error::Value("No supersteps provided".into()));
    }
    if supersteps.iter().any(Vec::is_empty) {
        return Err(Error::Value("No updates provided".into()));
    }
    let mut checkpoint_id = checkpoint_id.map(str::to_owned);
    for (index, updates) in supersteps.into_iter().enumerate() {
        let id = superstep(graph, scope, checkpoint_id.as_deref(), updates, index == 0).await?;
        checkpoint_id = Some(id);
    }
    checkpoint_id.ok_or_else(|| Error::Value("No supersteps provided".into()))
}

/// Python's `checkpoint_superseded`: whether the thread moved past `saved`,
/// the checkpoint `checkpoint_id` chose.
async fn superseded(scope: &Scope, checkpoint_id: Option<&str>, saved: &str) -> Result<bool> {
    if checkpoint_id.is_none() {
        return Ok(false);
    }
    let latest = load(scope, None).await?;
    Ok(latest.is_some_and(|latest| latest.checkpoint.id != saved))
}

/// The updates of one node, in [`superstep`]'s copy with updates.
type NodeUpdates<U> = (Option<String>, Vec<crate::runtime::StateUpdate<U>>);

/// The writes [`superstep`] saves for a task: its id, path and writes.
type TaskWrites = (String, String, Vec<(String, Value)>);

/// One superstep of [`bulk_update_state`]; `first` for the first one,
/// which starts a new branch at the checkpoint it updates.
async fn superstep<S: State>(
    graph: &Inner<S>,
    scope: &Scope,
    checkpoint_id: Option<&str>,
    mut updates: Vec<crate::runtime::StateUpdate<S::Update>>,
    first: bool,
) -> Result<String> {
    use crate::runtime::{COPY, INPUT};
    // Python updates a thread without checkpoints too.
    let saved = load(scope, checkpoint_id).await?;
    let fresh = saved.is_none();
    let mut start: Start<S> = match saved {
        Some(saved) => restore(scope, saved).await?,
        None => Start::empty(&Layout::of(scope))?,
    };
    // Later supersteps, including the one after a `__copy__`, never walk
    // through the writes of the checkpoint the first one updates.
    if first {
        start.fork_deltas();
    }
    let plan = if fresh { Plan::Fresh } else { Plan::Step };
    let first_update =
        updates.first().map(|update| (update.values.is_none(), update.as_node.clone()));
    match first_update {
        // Python's `(None, END)`: the unfinished tasks are dropped, those
        // that finished are applied.
        Some((true, Some(node))) if node == END => {
            if updates.len() > 1 {
                return Err(Error::InvalidUpdate(
                    "Cannot apply multiple updates when clearing state".into(),
                ));
            }
            start.apply_null_writes(graph)?;
            let mut planner = Planner::new(graph);
            let mut applied = Vec::new();
            let mut routes = Vec::new();
            for task in &start.tasks {
                let Some(result) = start.progress.get(&task.id).and_then(|p| p.result.clone())
                else {
                    continue;
                };
                let command: Command<S::Update> = langchain_core::utils::python::from_value(result)
                    .map_err(|e| Error::Parse(format!("saved result does not fit: {e}")))?;
                applied.extend(command.update);
                routes.push((task.node.clone(), command.goto));
            }
            start.apply(applied)?;
            for (node, route) in routes {
                planner.follow(route)?;
                planner.leave(&node, &mut start.joins)?;
            }
            start.tasks = planner.finish();
            // Python makes the checkpoint with the step it updates.
            let clock_seq = start.step;
            start.step += 1;
            start.advance_with(scope, Source::Update, plan, clock_seq).await?;
            return Ok(start.id);
        }
        Some((_, Some(node))) if node == INPUT => {
            if updates.len() > 1 {
                return Err(Error::InvalidUpdate(
                    "Cannot apply multiple updates when updating as input".into(),
                ));
            }
            let update = updates.pop().and_then(|update| update.values).and_then(|c| c.update);
            let Some(update) = update else {
                return Err(Error::InvalidUpdate(format!(
                    "Received no input writes for {START_TASK}"
                )));
            };
            start.continued = false;
            start.joins.clear();
            start.step += 1;
            start.tasks = vec![Task::new(START_TASK, Some(to_json(&update)?))];
            let clock_seq = start.step;
            // Python's input task `__input__`, triggered by nothing.
            start.seen_untriggered(["__input__"]);
            start.advance_with(scope, Source::Input, plan, clock_seq).await?;
            return Ok(start.id);
        }
        Some((_, Some(node))) if node == COPY => {
            if updates.len() > 1 {
                return Err(Error::InvalidUpdate(
                    "Cannot copy checkpoint with multiple updates".into(),
                ));
            }
            if fresh {
                return Err(Error::InvalidUpdate("Cannot copy a non-existent checkpoint".into()));
            }
            let follow = updates.pop().map(|update| update.copy_updates).unwrap_or_default();
            // A sibling of the checkpoint: the same channels, under its parent.
            start.id = start.parent_id.clone().unwrap_or_default();
            let clock_seq = start.step;
            start.step += 1;
            start.advance_with(scope, Source::Fork, Plan::Copy, clock_seq).await?;
            if follow.is_empty() {
                return Ok(start.id);
            }
            // Python's copy and update in one go: the updates of each node
            // go to the tasks of that node scheduled at the copy, in order,
            // grouped by node in the order the nodes first appear.
            let mut scheduled: BTreeMap<String, Vec<String>> = BTreeMap::new();
            for task in &start.tasks {
                scheduled.entry(task.node.clone()).or_default().push(task.id.clone());
            }
            let mut groups: Vec<NodeUpdates<S::Update>> = Vec::new();
            for item in follow {
                let index = match groups.iter().position(|(node, _)| *node == item.as_node) {
                    Some(index) => index,
                    None => {
                        groups.push((item.as_node.clone(), Vec::new()));
                        groups.len() - 1
                    }
                };
                let group = &mut groups[index].1;
                let task_id = item
                    .as_node
                    .as_ref()
                    .and_then(|node| scheduled.get(node)?.get(group.len()).cloned());
                group.push(crate::runtime::StateUpdate {
                    values: item.values,
                    as_node: item.as_node,
                    task_id,
                    copy_updates: Vec::new(),
                });
            }
            let updates = groups.into_iter().flat_map(|(_, group)| group).collect();
            let copy = start.id.clone();
            return Box::pin(superstep(graph, scope, Some(&copy), updates, false)).await;
        }
        _ => {}
    }
    // Python's `_infer_as_node` and its errors.
    if updates.len() == 1 {
        if let Some(update) = updates.first_mut()
            && update.as_node.is_none()
        {
            update.as_node = infer_as_node(&start.versions_seen, |node| {
                node == START || graph.nodes.contains_key(node)
            });
        }
        if updates.first().is_some_and(|update| update.as_node.is_none()) {
            return Err(Error::InvalidUpdate("Ambiguous update, specify as_node".into()));
        }
    } else if updates.iter().any(|update| update.as_node.is_none()) {
        return Err(Error::InvalidUpdate(
            "as_node is required when applying multiple updates".into(),
        ));
    }
    for update in &updates {
        let node = update.as_node.as_deref().unwrap_or_default();
        if node != START && !graph.nodes.contains_key(node) {
            return Err(Error::InvalidUpdate(format!("Node {node} does not exist")));
        }
    }
    // Writes are saved for the tasks of the nodes scheduled at the
    // checkpoint, in order, or for tasks of their own.
    let mut scheduled: BTreeMap<String, std::collections::VecDeque<String>> = BTreeMap::new();
    if !fresh {
        for task in &start.tasks {
            scheduled.entry(task.node.clone()).or_default().push_back(task.id.clone());
        }
    }
    start.apply_null_writes(graph)?;
    let mut applied = Vec::new();
    let mut routes = Vec::new();
    let mut saved_writes = Vec::new();
    for (index, update) in updates.into_iter().enumerate() {
        let node = update.as_node.unwrap_or_default();
        let command = update.values.unwrap_or_else(Command::none);
        if command.graph.is_some() {
            return Err(Error::InvalidUpdate("There is no parent graph".into()));
        }
        // As in Python, the node's routes read the state with the update.
        let route =
            super::task::branches(graph, &start, scope, &node, command.update.as_ref()).await?;
        let task_id = update.task_id.or_else(|| scheduled.get_mut(&node)?.pop_front());
        let task_id = task_id.unwrap_or_else(|| update_task_id(&start.id, index));
        let mut goto = command.goto;
        goto.0.extend(route.0);
        let result = to_json(&Command::<&S::Update> {
            update: command.update.as_ref(),
            goto: goto.clone(),
            ..Command::none()
        })?;
        saved_writes.push((task_id, update_task_path(index), result));
        applied.extend(command.update);
        routes.push((node, goto));
    }
    // Python's `_store_or_fork_delta_writes`: the writes go on the
    // checkpoint the update builds on, where its delta channels read them,
    // unless the thread moved past it; then they snapshot instead.
    let moved_on = first && !fresh && superseded(scope, checkpoint_id, &start.id).await?;
    let writes: Vec<TaskWrites> = saved_writes
        .into_iter()
        .map(|(task_id, path, result)| {
            let progress = TaskProgress { result: Some(result), ..TaskProgress::default() };
            let mut writes = langgraph_checkpoint::checkpoint::progress::progress_writes(
                &TaskProgress::default(),
                &progress,
            );
            writes.retain(|(channel, _)| !start.is_untracked(channel));
            (task_id, path, writes)
        })
        .collect();
    if moved_on {
        let pending: Vec<langgraph_checkpoint::PendingWrite> = writes
            .iter()
            .flat_map(|(task_id, _, writes)| {
                writes.iter().map(|(c, v)| (task_id.clone(), c.clone(), v.clone()))
            })
            .collect();
        let forced = delta::with_pending_writes(&|key| start.is_delta(key), &pending);
        start.forced.extend(forced);
    } else if let (Some((writer, key)), false) = (scope.writer(), fresh) {
        for (task_id, task_path, writes) in writes {
            let write = Write::Writes {
                config: CheckpointConfig::from_key(key, Some(start.id.clone())),
                task_id,
                task_path,
                writes,
            };
            writer.write(write).await?;
        }
    }
    start.apply(applied)?;
    let mut planner = Planner::new(graph);
    let mut nodes = Vec::new();
    for (node, route) in routes {
        planner.follow(route)?;
        planner.leave(&node, &mut start.joins)?;
        nodes.push(node);
    }
    start.tasks = planner.finish();
    start.seen_untriggered(nodes.iter().map(String::as_str));
    start.step += 1;
    let clock_seq = start.step;
    start.advance_with(scope, Source::Update, plan, clock_seq).await?;
    Ok(start.id)
}

/// Python `get_state_history`: snapshots, newest first.
pub(crate) async fn history<S: State>(
    graph: &Inner<S>,
    scope: &Scope,
    options: &ListOptions,
) -> Result<Vec<Snapshot<S>>> {
    let (Some(saver), Some(key)) = (&scope.saver, &scope.key) else {
        return Err(Error::Config("this needs a checkpointer".into()));
    };
    let config = CheckpointConfig::from_key(key, None);
    let view = View { saver, recurse: false, checkpoint_ns: scope.checkpoint_ns.to_string() };
    let mut snapshots = Vec::new();
    for saved in saver.list(Some(&config), options).await? {
        snapshots.push(snapshot(graph, saved, false, Some(&view)).await?);
    }
    Ok(snapshots)
}

/// How [`snapshot`] shows the subgraphs of tasks: with their states, read
/// from `saver`, if `recurse`.
pub(crate) struct View<'a> {
    pub saver: &'a std::sync::Arc<dyn CheckpointSaver>,
    pub recurse: bool,
    /// Python's `checkpoint_ns` of the graph, `""` for the top one.
    pub checkpoint_ns: String,
}

/// Python `StateSnapshot` of a saved checkpoint (`_prepare_state_snapshot`).
/// With `live`, as Python's `get_state` of the latest checkpoint: the
/// values include what finished tasks wrote, `next` lists the tasks that
/// still have to run, and interrupts are those still waiting for an
/// answer. Otherwise a record of the step. The input writes of a `Command`
/// are applied either way.
pub(crate) async fn snapshot<S: State>(
    graph: &Inner<S>,
    saved: CheckpointTuple,
    live: bool,
    view: Option<&View<'_>>,
) -> Result<Snapshot<S>> {
    let metadata = saved.metadata.clone();
    let layout = Layout::of_graph(
        graph,
        view.map_or("", |view| view.checkpoint_ns.as_str()),
        saved.config.ns(),
    );
    let saver = view.map(|view| &**view.saver);
    let mut start: Start<S> = Start::from_saved(saved.clone(), &layout, saver).await?;
    let progress = start.progress.clone();
    let paths = task_paths(&start.tasks);
    // Python applies the input writes to the channels only: the tasks are
    // those of the checkpoint.
    let null_writes = std::mem::take(&mut start.null_writes);
    let mut updates = Vec::new();
    for write in null_writes {
        let command: Command<S::Update> = langchain_core::utils::python::from_value(write)
            .map_err(|e| Error::Parse(format!("saved input does not fit this graph: {e}")))?;
        updates.extend(command.update);
    }
    if live {
        for task in &start.tasks {
            let done = progress.get(&task.id);
            if let Some(result) =
                done.filter(|done| done.error.is_none()).and_then(|d| d.result.clone())
            {
                let command: Command<S::Update> = langchain_core::utils::python::from_value(result)
                    .map_err(|e| Error::Parse(format!("saved result does not fit: {e}")))?;
                updates.extend(command.update);
            }
        }
    }
    start.apply(updates)?;
    let thread_id = saved.config.thread_id.clone();
    let parent_ns = view.map_or(String::new(), |view| view.checkpoint_ns.clone());
    let mut tasks = Vec::with_capacity(start.tasks.len());
    for (task, path) in start.tasks.iter().zip(paths) {
        let done = progress.get(&task.id).cloned().unwrap_or_default();
        let finished = done.result.is_some();
        let state = match graph.nodes.get(&task.node).and_then(|node| node.subgraph.as_ref()) {
            Some(subgraph) => {
                let task_ns = match parent_ns.as_str() {
                    "" => format!("{}:{}", task.node, task.id),
                    outer => format!("{outer}|{}:{}", task.node, task.id),
                };
                match view.filter(|view| view.recurse) {
                    Some(view) => {
                        let key = langgraph_checkpoint::ThreadKey {
                            thread_id: thread_id.clone(),
                            namespace: child_namespace(&task_ns, subgraph.persistence()),
                        };
                        let saver = std::sync::Arc::clone(view.saver);
                        let state = subgraph.state(saver, key, task_ns).await?;
                        Some(TaskState::Snapshot(Box::new(state)))
                    }
                    None => Some(TaskState::Config {
                        thread_id: thread_id.clone(),
                        checkpoint_ns: task_ns,
                    }),
                }
            }
            None => None,
        };
        tasks.push(SnapshotTask {
            id: task.id.clone(),
            name: task.node.clone(),
            path,
            error: done.error.clone(),
            interrupts: if live && finished { Vec::new() } else { done.interrupts.clone() },
            result: done.result.clone(),
            state,
        });
    }
    let errors =
        tasks.iter().filter_map(|task| Some((task.name.clone(), task.error.clone()?))).collect();
    let interrupts = tasks.iter().flat_map(|task| task.interrupts.clone()).collect();
    let next = start
        .tasks
        .iter()
        .filter(|task| !(live && progress.get(&task.id).is_some_and(|done| done.result.is_some())))
        .map(|task| task.node.clone())
        .collect();
    let created_at = saved.checkpoint.ts.clone();
    Ok(Snapshot {
        state: Arc::unwrap_or_clone(start.state),
        interrupts,
        errors,
        next,
        checkpoint_id: saved.checkpoint.id.clone(),
        parent_id: start.parent_id,
        step: start.step,
        source: metadata.source.unwrap_or(Source::Loop),
        created_at_ms: Some(
            langgraph_checkpoint::checkpoint::millis_from_iso(&created_at).unwrap_or(0),
        ),
        created_at: Some(created_at),
        config: saved.config,
        parent_config: saved.parent_config,
        metadata: Some(metadata),
        tasks,
    })
}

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
    JOIN_PREFIX, START as START_TASK, assign_task_ids, schedule_channels, scheduled_tasks,
    state_channels, state_from_channels, task_paths,
};
use langgraph_checkpoint::{
    CHECKPOINT_VERSION, ChannelVersions, Checkpoint, CheckpointConfig, CheckpointMetadata,
    CheckpointTuple, ListOptions, NULL_TASK_ID, RESUME, Source, Task, TaskProgress,
    get_checkpoint_metadata, iso_now, next_version, uuid6,
};
use serde_json::{Map, Value};

use super::plan::{Joins, Planner};
use crate::graph::{Inner, State};
use crate::runtime::{
    Answers, DebugCheckpoint, EventKind, Scope, Snapshot, SnapshotTask, StreamMode, Write, to_json,
};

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
    /// Channel values as last saved.
    channels: Map<String, Value>,
    versions: ChannelVersions,
    versions_seen: BTreeMap<String, ChannelVersions>,
}

impl<S: State> Start<S> {
    fn empty() -> Self {
        Self {
            id: String::new(),
            parent_id: None,
            step: -2,
            state: Arc::new(S::default()),
            tasks: Vec::new(),
            joins: Joins::new(),
            progress: BTreeMap::new(),
            null_answer: None,
            continued: false,
            channels: Map::new(),
            versions: ChannelVersions::new(),
            versions_seen: BTreeMap::new(),
        }
    }

    pub fn from_saved(saved: CheckpointTuple) -> Result<Self> {
        let progress = saved.progress();
        let null_answer = saved.null_resume();
        let CheckpointTuple { config, checkpoint, metadata, parent_config, .. } = saved;
        let step = metadata.step.unwrap_or(0);
        let values = checkpoint.channel_values;
        let tasks = scheduled_tasks(&values, &checkpoint.id, config.ns(), step);
        let joins = values
            .iter()
            .filter(|(channel, _)| channel.starts_with(JOIN_PREFIX))
            .map(|(channel, arrived)| {
                let arrived: BTreeSet<String> = serde_json::from_value(arrived.clone())
                    .map_err(|e| Error::Parse(format!("saved join is not readable: {e}")))?;
                Ok((channel.clone(), arrived))
            })
            .collect::<Result<Joins>>()?;
        Ok(Self {
            state: Arc::new(decode(&state_from_channels(&values))?),
            id: checkpoint.id,
            parent_id: parent_config.and_then(|parent| parent.checkpoint_id),
            step,
            tasks,
            joins,
            progress,
            null_answer,
            continued: true,
            channels: values,
            versions: checkpoint.channel_versions,
            versions_seen: checkpoint.versions_seen,
        })
    }

    /// Records that these nodes ran on the current channel versions.
    pub fn seen<'a>(&mut self, nodes: impl IntoIterator<Item = &'a str>) {
        for node in nodes {
            self.versions_seen.insert(node.to_owned(), self.versions.clone());
        }
    }

    /// The path of `task`, as stored with its writes.
    pub fn task_path(&self, task: &Task) -> String {
        let index = self.tasks.iter().position(|t| t.id == task.id);
        index.and_then(|index| task_paths(&self.tasks).into_iter().nth(index)).unwrap_or_default()
    }

    fn values(&self) -> Result<Map<String, Value>> {
        let mut values = state_channels(to_json(&*self.state)?);
        schedule_channels(&mut values, &self.tasks);
        for (join, arrived) in &self.joins {
            values.insert(join.clone(), to_json(arrived)?);
        }
        Ok(values)
    }

    /// Makes this a new checkpoint that follows the current one.
    pub async fn advance(&mut self, scope: &Scope, source: Source) -> Result<()> {
        self.parent_id =
            Some(std::mem::replace(&mut self.id, uuid6(self.step))).filter(|id| !id.is_empty());
        let namespace = scope.key.as_ref().map_or("", |key| key.namespace.as_str());
        assign_task_ids(&mut self.tasks, &self.id, namespace, self.step);
        self.progress.clear();
        self.null_answer = None;
        let writer = scope.writer();
        if writer.is_none() && !scope.wants(StreamMode::Debug) {
            return Ok(());
        }
        // A channel gets a new version when its value changes, appears or
        // goes away.
        let values = self.values()?;
        let mut new_versions = ChannelVersions::new();
        let names: BTreeSet<&String> = values.keys().chain(self.channels.keys()).collect();
        for name in names {
            if values.get(name) != self.channels.get(name) {
                let current = self.versions.get(name).map(String::as_str);
                let next = match scope.saver.as_deref() {
                    Some(saver) => saver.get_next_version(current),
                    None => next_version(current),
                };
                new_versions.insert(name.clone(), next);
            }
        }
        self.versions.extend(new_versions.clone());
        self.channels = values.clone();
        let checkpoint = Checkpoint {
            v: CHECKPOINT_VERSION,
            id: self.id.clone(),
            ts: iso_now(),
            channel_values: values,
            channel_versions: self.versions.clone(),
            versions_seen: self.versions_seen.clone(),
            updated_channels: Some(new_versions.keys().cloned().collect()),
        };
        let metadata = CheckpointMetadata {
            source: Some(source),
            step: Some(self.step),
            parents: Some((*scope.parents).clone()),
            ..CheckpointMetadata::default()
        };
        let metadata = get_checkpoint_metadata(&scope.metadata, &metadata);
        scope.emit(StreamMode::Debug, "", || {
            Ok(EventKind::Checkpoint(DebugCheckpoint {
                checkpoint_id: checkpoint.id.clone(),
                parent_id: self.parent_id.clone(),
                step: self.step,
                source,
                state: to_json(&*self.state)?,
                next: self.tasks.clone(),
            }))
        })?;
        match writer {
            Some((writer, key)) => {
                let config = CheckpointConfig::from_key(key, self.parent_id.clone());
                let checkpoint = Box::new(checkpoint);
                writer.write(Write::Checkpoint { config, checkpoint, metadata, new_versions }).await
            }
            None => Ok(()),
        }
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
    load(scope, id).await?.ok_or_else(|| Error::InvalidInput("nothing to continue".into()))
}

/// Saves new input as a checkpoint whose only task, `__start__`, applies it.
pub(crate) async fn start<S: State>(
    scope: &Scope,
    checkpoint_id: Option<&str>,
    update: S::Update,
) -> Result<Start<S>> {
    let mut start = match load(scope, checkpoint_id).await? {
        Some(saved) => Start::from_saved(saved)?,
        None => Start::empty(),
    };
    start.continued = false;
    start.joins.clear();
    start.step += 1;
    start.tasks =
        vec![Task { id: String::new(), node: START_TASK.into(), arg: Some(to_json(&update)?) }];
    start.advance(scope, Source::Input).await?;
    Ok(start)
}

/// Loads unfinished work. An older checkpoint is copied, so that its nodes run
/// again instead of reusing results.
///
/// Like Python, which keeps the answer of a `Command(resume=...)` that named
/// no interrupt until its step is done, a step that failed after such an
/// answer gives it again to the open question, if there is one.
pub(crate) async fn proceed<S: State>(
    scope: &Scope,
    checkpoint_id: Option<&str>,
) -> Result<(Start<S>, BTreeMap<String, Value>)> {
    let mut start = Start::from_saved(load_existing(scope, checkpoint_id).await?)?;
    if checkpoint_id.is_some() {
        // Time travel: answers saved for the step are not reused.
        start.step += 1;
        start.advance(scope, Source::Fork).await?;
    }
    let open: Vec<&str> = open_interrupts(&start.progress).collect();
    let answers = match (&start.null_answer, &open[..]) {
        (Some(answer), [id]) => BTreeMap::from([((*id).to_owned(), answer.clone())]),
        _ => BTreeMap::new(),
    };
    Ok((start, answers))
}

/// The interrupts of tasks that have not finished.
fn open_interrupts(progress: &BTreeMap<String, TaskProgress>) -> impl Iterator<Item = &str> {
    progress
        .values()
        .filter(|progress| progress.result.is_none())
        .flat_map(|progress| progress.interrupts.iter().map(|open| open.id.as_str()))
}

/// Loads an interrupted run and checks that the answers belong to it.
pub(crate) async fn resume<S: State>(
    scope: &Scope,
    checkpoint_id: Option<&str>,
    answers: Answers,
) -> Result<(Start<S>, BTreeMap<String, Value>)> {
    let latest = load_existing(scope, None).await?;
    if checkpoint_id.is_some_and(|id| Some(id) != latest.config.checkpoint_id.as_deref()) {
        return Err(Error::InvalidInput("only the latest checkpoint can be answered".into()));
    }
    let start = Start::from_saved(latest)?;
    let open: Vec<&str> = open_interrupts(&start.progress).collect();
    let answers = match (answers, &open[..]) {
        (_, []) => return Err(Error::InvalidInput("no interrupt is open".into())),
        (Answers::One(answer), [id]) => {
            // Python saves an answer that names no interrupt as a write of
            // the step (`NULL_TASK_ID`), so that it is not lost if the step
            // fails; see `proceed`.
            if let Some((writer, key)) = scope.writer() {
                let write = Write::Writes {
                    config: CheckpointConfig::from_key(key, Some(start.id.clone())),
                    task_id: NULL_TASK_ID.to_owned(),
                    task_path: String::new(),
                    writes: vec![(RESUME.to_owned(), answer.clone())],
                };
                writer.write(write).await?;
            }
            BTreeMap::from([((*id).to_owned(), answer)])
        }
        (Answers::One(_), _) => {
            return Err(Error::InvalidInput("several interrupts are open; answer by id".into()));
        }
        (Answers::ById(answers), _) => answers,
    };
    if answers.is_empty() || answers.keys().any(|id| !open.contains(&id.as_str())) {
        return Err(Error::InvalidInput("an answer does not belong to an open interrupt".into()));
    }
    Ok((start, answers))
}

/// Python `update_state`: a new checkpoint (source `update`, one step on)
/// with the update applied. With `as_node`, what follows that node runs
/// next; otherwise the scheduled nodes stay scheduled and start over.
pub(crate) async fn update_state<S: State>(
    graph: &Inner<S>,
    scope: &Scope,
    checkpoint_id: Option<&str>,
    update: S::Update,
    as_node: Option<&str>,
) -> Result<String> {
    let mut start: Start<S> = Start::from_saved(load_existing(scope, checkpoint_id).await?)?;
    Arc::make_mut(&mut start.state).apply(update)?;
    if let Some(node) = as_node {
        graph.node(node)?;
        let mut planner = Planner::new(graph, &start.state);
        planner.leave(node, &mut start.joins)?;
        start.tasks = planner.finish();
        start.seen([node]);
    }
    start.step += 1;
    start.advance(scope, Source::Update).await?;
    Ok(start.id)
}

/// Python `get_state_history`: snapshots, newest first.
pub(crate) async fn history<S: State>(
    scope: &Scope,
    options: &ListOptions,
) -> Result<Vec<Snapshot<S>>> {
    let Some((saver, key)) = scope.persistence() else {
        return Err(Error::Config("this needs a checkpointer".into()));
    };
    let config = CheckpointConfig::from_key(key, None);
    saver.list(Some(&config), options).await?.into_iter().map(|t| snapshot(t, false)).collect()
}

/// Python `StateSnapshot` of a saved checkpoint. `latest` shows only the
/// interrupts still waiting for an answer, as Python's `get_state` does for
/// the latest checkpoint.
pub(crate) fn snapshot<S: State>(saved: CheckpointTuple, latest: bool) -> Result<Snapshot<S>> {
    let progress = saved.progress();
    let metadata = saved.metadata.clone();
    let start: Start<S> = Start::from_saved(saved.clone())?;
    let paths = task_paths(&start.tasks);
    let tasks: Vec<SnapshotTask> = start
        .tasks
        .iter()
        .zip(paths)
        .map(|(task, path)| {
            let done = progress.get(&task.id).cloned().unwrap_or_default();
            let finished = done.result.is_some();
            SnapshotTask {
                id: task.id.clone(),
                name: task.node.clone(),
                path,
                error: done.error.clone(),
                interrupts: if latest && finished { Vec::new() } else { done.interrupts.clone() },
                result: done.result.clone(),
            }
        })
        .collect();
    let errors =
        tasks.iter().filter_map(|task| Some((task.name.clone(), task.error.clone()?))).collect();
    let interrupts = tasks.iter().flat_map(|task| task.interrupts.clone()).collect();
    let created_at = saved.checkpoint.ts.clone();
    Ok(Snapshot {
        state: Arc::unwrap_or_clone(start.state),
        interrupts,
        errors,
        next: start.tasks.iter().map(|task| task.node.clone()).collect(),
        checkpoint_id: saved.checkpoint.id.clone(),
        parent_id: start.parent_id,
        step: start.step,
        source: metadata.source.unwrap_or(Source::Loop),
        created_at_ms: langgraph_checkpoint::checkpoint::millis_from_iso(&created_at).unwrap_or(0),
        created_at,
        config: saved.config,
        parent_config: saved.parent_config,
        metadata,
        tasks,
    })
}

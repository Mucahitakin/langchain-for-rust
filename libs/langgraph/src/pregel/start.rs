//! Finding out where to begin.

use std::collections::BTreeMap;
use std::sync::Arc;

use langchain_core::{Error, Result};
use langgraph_checkpoint::{Checkpoint, SavedCheckpoint, Source, Task, TaskProgress, now_ms};
use serde_json::Value;

use super::plan::{Joins, Planner};
use crate::graph::{Inner, START, State, new_id};
use crate::runtime::{
    Answers, DebugCheckpoint, EventKind, Scope, Snapshot, StreamMode, Write, to_json,
};

/// A point between two steps.
pub(crate) struct Start<S> {
    pub id: String,
    pub parent_id: Option<String>,
    pub step: u64,
    pub state: Arc<S>,
    pub tasks: Vec<Task>,
    pub joins: Joins,
    pub progress: BTreeMap<String, TaskProgress>,
    /// Whether this is a continuation, which moves past a configured pause.
    pub continued: bool,
}

impl<S: State> Start<S> {
    pub fn from_saved(saved: SavedCheckpoint) -> Result<Self> {
        let SavedCheckpoint { checkpoint, progress } = saved;
        Ok(Self {
            state: Arc::new(decode(&checkpoint.state)?),
            id: checkpoint.id,
            parent_id: checkpoint.parent_id,
            step: checkpoint.step,
            tasks: checkpoint.tasks,
            joins: checkpoint.joins,
            progress,
            continued: true,
        })
    }

    /// Makes this a new checkpoint that follows the current one.
    pub async fn advance(&mut self, scope: &Scope, source: Source) -> Result<()> {
        self.parent_id =
            Some(std::mem::replace(&mut self.id, new_id())).filter(|id| !id.is_empty());
        self.progress.clear();
        let writer = scope.writer();
        if writer.is_none() && !scope.wants(StreamMode::Debug) {
            return Ok(());
        }
        let checkpoint = Checkpoint {
            id: self.id.clone(),
            parent_id: self.parent_id.clone(),
            step: self.step,
            source,
            state: to_json(&*self.state)?,
            tasks: self.tasks.clone(),
            joins: self.joins.clone(),
            created_at_ms: now_ms(),
        };
        scope.emit(StreamMode::Debug, "", || {
            Ok(EventKind::Checkpoint(DebugCheckpoint {
                checkpoint_id: checkpoint.id.clone(),
                parent_id: checkpoint.parent_id.clone(),
                step: checkpoint.step,
                source: checkpoint.source,
                state: checkpoint.state.clone(),
                next: checkpoint.tasks.clone(),
            }))
        })?;
        match writer {
            Some((writer, key)) => {
                writer.write(Write::Checkpoint { key: key.clone(), checkpoint }).await
            }
            None => Ok(()),
        }
    }
}

fn decode<S: State>(state: &Value) -> Result<S> {
    S::deserialize(state)
        .map_err(|e| Error::Parse(format!("saved state does not fit this graph: {e}")))
}

async fn load(scope: &Scope, id: Option<&str>) -> Result<Option<SavedCheckpoint>> {
    let Some((saver, key)) = scope.persistence() else { return Ok(None) };
    let saved = saver.get(key, id).await?;
    if saved.is_none() && id.is_some() {
        return Err(Error::InvalidInput("this thread has no such checkpoint".into()));
    }
    Ok(saved)
}

async fn load_existing(scope: &Scope, id: Option<&str>) -> Result<SavedCheckpoint> {
    load(scope, id).await?.ok_or_else(|| Error::InvalidInput("nothing to continue".into()))
}

/// Applies new input and starts from the beginning.
pub(crate) async fn start<S: State>(
    graph: &Inner<S>,
    scope: &Scope,
    checkpoint_id: Option<&str>,
    update: S::Update,
) -> Result<Start<S>> {
    let mut start = match load(scope, checkpoint_id).await? {
        Some(saved) => Start::from_saved(saved)?,
        None => Start {
            id: String::new(),
            parent_id: None,
            step: 0,
            state: Arc::new(S::default()),
            tasks: Vec::new(),
            joins: Joins::new(),
            progress: BTreeMap::new(),
            continued: false,
        },
    };
    start.continued = false;
    start.joins.clear();
    Arc::make_mut(&mut start.state).apply(update)?;
    let mut planner = Planner::new(graph, &start.state);
    planner.leave(START, &mut start.joins)?;
    start.tasks = planner.finish();
    start.advance(scope, Source::Input).await?;
    Ok(start)
}

/// Loads unfinished work. An older checkpoint is copied, so that its nodes run
/// again instead of reusing results.
pub(crate) async fn proceed<S: State>(
    scope: &Scope,
    checkpoint_id: Option<&str>,
) -> Result<Start<S>> {
    let mut start = Start::from_saved(load_existing(scope, checkpoint_id).await?)?;
    if checkpoint_id.is_some() {
        restart_tasks(&mut start.tasks);
        start.advance(scope, Source::Fork).await?;
    }
    Ok(start)
}

/// Loads an interrupted run and checks that the answers belong to it.
pub(crate) async fn resume<S: State>(
    scope: &Scope,
    checkpoint_id: Option<&str>,
    answers: Answers,
) -> Result<(Start<S>, BTreeMap<String, Value>)> {
    let latest = load_existing(scope, None).await?;
    if checkpoint_id.is_some_and(|id| id != latest.checkpoint.id) {
        return Err(Error::InvalidInput("only the latest checkpoint can be answered".into()));
    }
    let open: Vec<&str> = latest
        .progress
        .values()
        .flat_map(|progress| progress.interrupts.iter().map(|open| open.id.as_str()))
        .collect();
    let answers = match (answers, &open[..]) {
        (_, []) => return Err(Error::InvalidInput("no interrupt is open".into())),
        (Answers::One(answer), [id]) => BTreeMap::from([((*id).to_owned(), answer)]),
        (Answers::One(_), _) => {
            return Err(Error::InvalidInput("several interrupts are open; answer by id".into()));
        }
        (Answers::ById(answers), _) => answers,
    };
    if answers.is_empty() || answers.keys().any(|id| !open.contains(&id.as_str())) {
        return Err(Error::InvalidInput("an answer does not belong to an open interrupt".into()));
    }
    Ok((Start::from_saved(latest)?, answers))
}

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
    } else {
        restart_tasks(&mut start.tasks);
    }
    start.advance(scope, Source::Update).await?;
    Ok(start.id)
}

/// New identifiers cut the tasks off from earlier answers and subgraph results.
fn restart_tasks(tasks: &mut [Task]) {
    for task in tasks {
        task.id = new_id();
    }
}

pub(crate) fn snapshot<S: State>(saved: SavedCheckpoint) -> Result<Snapshot<S>> {
    let SavedCheckpoint { checkpoint, progress } = saved;
    let errors = checkpoint
        .tasks
        .iter()
        .filter_map(|task| Some((task.node.clone(), progress.get(&task.id)?.error.clone()?)))
        .collect();
    let open = checkpoint.tasks.iter().filter_map(|task| progress.get(&task.id));
    Ok(Snapshot {
        state: decode(&checkpoint.state)?,
        interrupts: open.flat_map(|progress| progress.interrupts.clone()).collect(),
        errors,
        next: checkpoint.tasks.into_iter().map(|task| task.node).collect(),
        checkpoint_id: checkpoint.id,
        parent_id: checkpoint.parent_id,
        step: checkpoint.step,
        source: checkpoint.source,
        created_at_ms: checkpoint.created_at_ms,
    })
}

//! When checkpoints are written.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use langchain_core::{Error, Result};
use langgraph_checkpoint::{
    ChannelVersions, Checkpoint, CheckpointConfig, CheckpointMetadata, CheckpointSaver,
};
use serde_json::Value;
use tokio::sync::{Notify, watch};

/// When the progress of a run is written to the checkpointer, set with
/// [`RunConfig::with_durability`](super::RunConfig::with_durability).
///
/// Interrupts, pauses, and failures can be continued in every mode, because
/// whatever is still unwritten is written before the run returns. Modes
/// differ in what a crash of the process loses and in how much writing slows
/// a run down.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Durability {
    /// Each write finishes before the run goes on. A crash loses at most the
    /// step that was running.
    Sync,
    /// Writes happen in the background, in order, while the next step runs.
    /// The run waits for them before it returns, and fails if one fails. A
    /// crash can lose the last few steps. The default, as in Python
    /// (`durability="async"`).
    #[default]
    Async,
    /// Only the last checkpoint of the run is written, together with the
    /// progress of its tasks, when the run ends: finished, interrupted,
    /// paused, or failed. Fastest, but a crash loses the whole run, and the
    /// history keeps one checkpoint per run.
    Exit,
}

/// A task identifier and path with the writes stored under them.
pub(crate) type WriteGroup = (String, String, Vec<(String, Value)>);

/// One write to the checkpointer: Python's `put` or `put_writes`.
pub(crate) enum Write {
    /// `config.checkpoint_id` is the parent.
    Checkpoint {
        config: CheckpointConfig,
        checkpoint: Box<Checkpoint>,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    },
    /// `config.checkpoint_id` is the checkpoint the writes belong to.
    Writes {
        config: CheckpointConfig,
        task_id: String,
        task_path: String,
        writes: Vec<(String, Value)>,
    },
    /// The writes of a run with [`Durability::Exit`] to delta channels its
    /// last checkpoint does not snapshot, Python's `_put_exit_delta_writes`:
    /// stored on `anchor`, by task identifier and path, after `stub`, an
    /// empty checkpoint made for them when the run started none.
    Exit {
        stub: Option<(CheckpointConfig, Box<Checkpoint>, CheckpointMetadata)>,
        anchor: CheckpointConfig,
        groups: Vec<WriteGroup>,
    },
}

impl Write {
    async fn apply(&self, saver: &dyn CheckpointSaver) -> Result<()> {
        match self {
            Self::Checkpoint { config, checkpoint, metadata, new_versions } => {
                saver.put(config, checkpoint, metadata, new_versions).await.map(drop)
            }
            Self::Writes { config, task_id, task_path, writes } => {
                saver.put_writes(config, writes, task_id, task_path).await
            }
            Self::Exit { stub, anchor, groups } => {
                if let Some((config, checkpoint, metadata)) = stub {
                    saver.put(config, checkpoint, metadata, &ChannelVersions::new()).await?;
                }
                for (task_id, task_path, writes) in groups {
                    saver.put_writes(anchor, writes, task_id, task_path).await?;
                }
                Ok(())
            }
        }
    }
}

/// The same graph, at whatever checkpoint.
fn same_graph(a: &CheckpointConfig, b: &CheckpointConfig) -> bool {
    a.thread_id == b.thread_id && a.ns() == b.ns()
}

#[derive(Default)]
struct Queue {
    writes: VecDeque<Write>,
    /// Taken from `writes` and being written. Kept here so that a drain
    /// that was dropped halfway leaves it to the next one.
    in_flight: Option<Arc<Write>>,
    /// Writes ever queued, compared with those done when flushing.
    queued: u64,
    closed: bool,
    failed: bool,
    /// The first failure, until somebody reports it.
    error: Option<Error>,
}

impl Queue {
    fn take_error(&mut self) -> Error {
        self.error
            .take()
            .unwrap_or_else(|| Error::Config("an earlier checkpoint write failed".into()))
    }

    /// Keeps only the newest checkpoint of each graph: the older one was
    /// never written, so the newer one takes its place in the history.
    fn buffer(&mut self, mut write: Write) {
        // Only the anchored writes of the last checkpoint are stored.
        if let Write::Exit { anchor, .. } = &write {
            self.writes.retain(
                |queued| !matches!(queued, Write::Exit { anchor: other, .. } if same_graph(other, anchor)),
            );
            self.writes.push_back(write);
            return;
        }
        if let Write::Checkpoint { config, checkpoint, new_versions, .. } = &mut write {
            let older = self.writes.iter().position(|queued| {
                matches!(queued, Write::Checkpoint { config: other, .. } if same_graph(other, config))
            });
            if let Some(Write::Checkpoint {
                config: older_config,
                checkpoint: older,
                new_versions: older_versions,
                ..
            }) = older.and_then(|index| self.writes.remove(index))
            {
                config.checkpoint_id = older_config.checkpoint_id;
                // Values new in the older checkpoint were never stored either.
                for channel in older_versions.into_keys() {
                    if let Some(version) = checkpoint.channel_versions.get(&channel) {
                        new_versions.insert(channel, version.clone());
                    }
                }
                let config = config.clone();
                self.writes.retain(|queued| {
                    !matches!(queued, Write::Writes { config: other, .. }
                        if same_graph(other, &config)
                            && other.checkpoint_id.as_deref() == Some(older.id.as_str()))
                });
            }
        }
        // The last checkpoint follows the empty one its writes are anchored on.
        if let Write::Checkpoint { config, .. } = &mut write {
            let stub = self.writes.iter().find_map(|queued| match queued {
                Write::Exit { stub: Some((_, stub, _)), anchor, .. }
                    if same_graph(anchor, config) =>
                {
                    Some(stub.id.clone())
                }
                _ => None,
            });
            if stub.is_some() {
                config.checkpoint_id = stub;
            }
        }
        self.writes.push_back(write);
    }
}

/// Writes checkpoints of one run, at the time its [`Durability`] asks for.
pub(crate) struct Writer {
    saver: Arc<dyn CheckpointSaver>,
    mode: Durability,
    queue: Mutex<Queue>,
    wake: Notify,
    /// Writes done or dropped after a failure.
    written: watch::Sender<u64>,
}

impl Writer {
    pub fn new(saver: Arc<dyn CheckpointSaver>, mode: Durability) -> Self {
        Self {
            saver,
            mode,
            queue: Mutex::default(),
            wake: Notify::new(),
            written: watch::Sender::new(0),
        }
    }

    /// When it writes.
    pub fn mode(&self) -> Durability {
        self.mode
    }

    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Writes now, queues, or keeps for the end of the run.
    pub async fn write(&self, write: Write) -> Result<()> {
        match self.mode {
            Durability::Sync => write.apply(&*self.saver).await,
            Durability::Async => {
                let mut queue = self.lock();
                if queue.failed {
                    return Err(queue.take_error());
                }
                queue.writes.push_back(write);
                queue.queued += 1;
                drop(queue);
                self.wake.notify_one();
                Ok(())
            }
            Durability::Exit => {
                self.lock().buffer(write);
                Ok(())
            }
        }
    }

    /// Fails if a background write failed.
    pub fn check(&self) -> Result<()> {
        let mut queue = self.lock();
        if queue.failed { Err(queue.take_error()) } else { Ok(()) }
    }

    /// Waits until everything queued so far is written, so that it can be read.
    pub async fn flush(&self) -> Result<()> {
        if self.mode != Durability::Async {
            return Ok(());
        }
        let target = self.lock().queued;
        let mut written = self.written.subscribe();
        // The sender lives as long as `self`, so this cannot fail.
        let _ = written.wait_for(|written| *written >= target).await;
        self.check()
    }

    /// Ends the run: what is left gets written, then [`drain`](Self::drain) returns.
    pub fn close(&self) {
        self.lock().closed = true;
        self.wake.notify_one();
    }

    /// Does the writes until the run is closed. Runs next to the run itself.
    ///
    /// Dropping it halfway loses nothing: a write it had started is done
    /// again by the next drain, as are the ones still queued.
    pub async fn drain(&self) -> Result<()> {
        loop {
            let (next, closed) = {
                let mut queue = self.lock();
                let ready = queue.closed || self.mode == Durability::Async;
                let next = match queue.in_flight.clone() {
                    Some(write) => Some(write),
                    None if ready => queue.writes.pop_front().map(Arc::new),
                    None => None,
                };
                queue.in_flight.clone_from(&next);
                (next, queue.closed)
            };
            match next {
                Some(write) => {
                    let mut done = 1;
                    let result = write.apply(&*self.saver).await;
                    let mut queue = self.lock();
                    queue.in_flight = None;
                    if let Err(error) = result {
                        queue.failed = true;
                        queue.error.get_or_insert(error);
                        // Later writes may depend on this one; drop them.
                        done += queue.writes.len() as u64;
                        queue.writes.clear();
                    }
                    drop(queue);
                    self.written.send_modify(|written| *written += done);
                }
                None if closed => return self.check(),
                None => self.wake.notified().await,
            }
        }
    }

    /// Writes what is left in the background, for a run that was dropped
    /// before it ended: Python's loop waits for its checkpointer writes on
    /// exit, also when the run is cancelled. Needs a Tokio runtime; without
    /// one the writes are lost.
    pub fn finish_in_background(self: &Arc<Self>) {
        self.close();
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            tracing::warn!(
                "a dropped run could not finish its checkpoint writes: no Tokio runtime"
            );
            return;
        };
        let writer = Arc::clone(self);
        runtime.spawn(async move {
            if let Err(error) = writer.drain().await {
                tracing::warn!(%error, "a dropped run failed to finish its checkpoint writes");
            }
        });
    }
}

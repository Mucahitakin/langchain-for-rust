//! When checkpoints are written.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use langchain_core::{Error, Result};
use langgraph_checkpoint::{Checkpoint, CheckpointSaver, TaskProgress, ThreadKey};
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
    #[default]
    Sync,
    /// Writes happen in the background, in order, while the next step runs.
    /// The run waits for them before it returns, and fails if one fails. A
    /// crash can lose the last few steps.
    Async,
    /// Only the last checkpoint of the run is written, together with the
    /// progress of its tasks, when the run ends: finished, interrupted,
    /// paused, or failed. Fastest, but a crash loses the whole run, and the
    /// history keeps one checkpoint per run.
    Exit,
}

/// One write to the checkpointer.
pub(crate) enum Write {
    Checkpoint { key: ThreadKey, checkpoint: Checkpoint },
    Progress { key: ThreadKey, checkpoint_id: String, task_id: String, progress: TaskProgress },
}

impl Write {
    async fn apply(&self, saver: &dyn CheckpointSaver) -> Result<()> {
        match self {
            Self::Checkpoint { key, checkpoint } => saver.put(key, checkpoint).await,
            Self::Progress { key, checkpoint_id, task_id, progress } => {
                saver.put_progress(key, checkpoint_id, task_id, progress).await
            }
        }
    }
}

#[derive(Default)]
struct Queue {
    writes: VecDeque<Write>,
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
        if let Write::Checkpoint { key, checkpoint } = &mut write {
            let older = self.writes.iter().position(
                |queued| matches!(queued, Write::Checkpoint { key: other, .. } if other == key),
            );
            if let Some(Write::Checkpoint { checkpoint: older, .. }) =
                older.and_then(|index| self.writes.remove(index))
            {
                checkpoint.parent_id = older.parent_id;
                self.writes.retain(|queued| {
                    !matches!(queued, Write::Progress { key: other, checkpoint_id, .. }
                        if other == key && *checkpoint_id == older.id)
                });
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
    pub async fn drain(&self) -> Result<()> {
        loop {
            let (next, closed) = {
                let mut queue = self.lock();
                let ready = queue.closed || self.mode == Durability::Async;
                (if ready { queue.writes.pop_front() } else { None }, queue.closed)
            };
            match next {
                Some(write) => {
                    let mut done = 1;
                    if let Err(error) = write.apply(&*self.saver).await {
                        let mut queue = self.lock();
                        queue.failed = true;
                        queue.error.get_or_insert(error);
                        // Later writes may depend on this one; drop them.
                        done += queue.writes.len() as u64;
                        queue.writes.clear();
                    }
                    self.written.send_modify(|written| *written += done);
                }
                None if closed => return self.check(),
                None => self.wake.notified().await,
            }
        }
    }
}

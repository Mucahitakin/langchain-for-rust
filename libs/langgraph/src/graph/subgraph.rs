//! Compiled graphs as nodes of other graphs.

use std::sync::Arc;

use futures::FutureExt;
use futures::future::BoxFuture;
use langchain_core::Result;
use langgraph_checkpoint::{CheckpointConfig, CheckpointSaver, ThreadKey};
use serde_json::Value;

use super::{Graph, State};
use crate::runtime::Snapshot;

/// How a graph that runs inside another keeps its checkpoints, Python's
/// `checkpointer=` argument of `compile` for a subgraph.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Persistence {
    /// Python's `checkpointer=None`: the checkpointer of the graph around
    /// it, one history per call; a call that was interrupted continues
    /// where it stopped, a new call starts from new input.
    #[default]
    Inherit,
    /// Python's `checkpointer=True`: one history per thread, kept from one
    /// call to the next, so the subgraph remembers its state the next time
    /// its node runs.
    PerThread,
    /// Python's `checkpointer=False`: no checkpoints, even under a graph
    /// that has a checkpointer. An interrupt inside it starts the subgraph
    /// over when its node runs again.
    Disabled,
}

/// The namespace the checkpoints of a call of a subgraph are stored under,
/// as in Python: the call's `checkpoint_ns` (`outer|node:task_id`, with
/// `|1`, `|2`, ... for the second, third, ... subgraph a task runs), or for
/// [`Persistence::PerThread`] the same without task identifiers and
/// counters, Python's `recast_checkpoint_ns`.
pub(crate) fn child_namespace(checkpoint_ns: &str, persistence: Persistence) -> String {
    match persistence {
        Persistence::PerThread => recast_checkpoint_ns(checkpoint_ns),
        _ => checkpoint_ns.to_owned(),
    }
}

/// Python's `recast_checkpoint_ns`: the namespace without task identifiers
/// and without the counters of later subgraph calls.
pub(crate) fn recast_checkpoint_ns(checkpoint_ns: &str) -> String {
    checkpoint_ns
        .split('|')
        .filter(|part| part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()))
        .map(|part| part.split(':').next().unwrap_or(part))
        .collect::<Vec<_>>()
        .join("|")
}

/// What a graph needs of the subgraphs that are its nodes, whatever their
/// state type.
pub(crate) trait Subgraph: Send + Sync {
    /// How the subgraph keeps its checkpoints.
    fn persistence(&self) -> Persistence;

    /// The saver the subgraph uses instead of its parent's, if it was
    /// compiled with one.
    fn own_saver(&self) -> Option<Arc<dyn CheckpointSaver>>;

    /// Python's `get_graph(xray=...)` of the subgraph.
    fn drawable(&self, xray: crate::drawing::Xray) -> crate::drawing::DrawableGraph;

    /// Python's `get_state(config, subgraphs=True)` of the subgraph at
    /// `key`: its latest snapshot, its state as JSON, with those of its
    /// own subgraphs.
    fn state(
        &self,
        saver: Arc<dyn CheckpointSaver>,
        key: ThreadKey,
        checkpoint_ns: String,
    ) -> BoxFuture<'_, Result<Snapshot<Value>>>;
}

impl<T: State> Subgraph for Graph<T> {
    fn persistence(&self) -> Persistence {
        self.0.options.persistence
    }

    fn own_saver(&self) -> Option<Arc<dyn CheckpointSaver>> {
        self.0.options.checkpointer.clone()
    }

    fn drawable(&self, xray: crate::drawing::Xray) -> crate::drawing::DrawableGraph {
        self.get_graph(xray)
    }

    fn state(
        &self,
        saver: Arc<dyn CheckpointSaver>,
        key: ThreadKey,
        checkpoint_ns: String,
    ) -> BoxFuture<'_, Result<Snapshot<Value>>> {
        async move {
            let saver = self.own_saver().unwrap_or(saver);
            let saved = saver.get_tuple(&CheckpointConfig::from_key(&key, None)).await?;
            let Some(saved) = saved else {
                // Python's empty `StateSnapshot` of a subgraph without
                // checkpoints: no metadata, creation time or parent, and the
                // config it was asked with.
                return Ok(Snapshot {
                    state: Value::Object(serde_json::Map::new()),
                    checkpoint_id: String::new(),
                    parent_id: None,
                    step: -1,
                    source: langgraph_checkpoint::Source::Loop,
                    next: Vec::new(),
                    interrupts: Vec::new(),
                    errors: Vec::new(),
                    created_at_ms: None,
                    created_at: None,
                    config: CheckpointConfig {
                        thread_id: key.thread_id.clone(),
                        checkpoint_ns: Some(checkpoint_ns),
                        checkpoint_id: None,
                    },
                    parent_config: None,
                    metadata: None,
                    tasks: Vec::new(),
                });
            };
            let view = crate::pregel::View { saver: &saver, recurse: true, checkpoint_ns };
            let snapshot = crate::pregel::snapshot(&self.0, saved, true, Some(&view)).await?;
            let Snapshot {
                state,
                checkpoint_id,
                parent_id,
                step,
                source,
                next,
                interrupts,
                errors,
                created_at_ms,
                created_at,
                config,
                parent_config,
                metadata,
                tasks,
            } = snapshot;
            Ok(Snapshot {
                state: crate::runtime::to_json(&state)?,
                checkpoint_id,
                parent_id,
                step,
                source,
                next,
                interrupts,
                errors,
                created_at_ms,
                created_at,
                config,
                parent_config,
                metadata,
                tasks,
            })
        }
        .boxed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn namespaces_are_pythons() {
        assert_eq!(child_namespace("child:t1", Persistence::PerThread), "child");
        assert_eq!(child_namespace("child:t1|grand:t2|1", Persistence::PerThread), "child|grand");
        assert_eq!(child_namespace("child:t1|1", Persistence::Inherit), "child:t1|1");
        assert_eq!(recast_checkpoint_ns(""), "");
    }
}

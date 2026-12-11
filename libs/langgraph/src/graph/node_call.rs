//! One node of a compiled graph, called on its own: Python's
//! `graph.nodes[name].invoke(input, config)`.

use std::sync::Arc;

use langchain_core::{Error, Result};
use langgraph_checkpoint::Task;
use serde_json::{Map, Value};

use super::{Graph, START, State, new_id};
use crate::runtime::{Command, Context, Durability, RunConfig};

/// A node of a compiled graph, Python's `PregelNode` as
/// `graph.nodes[name]` gives it. Got from [`Graph::node`].
pub struct GraphNode<'a, S: State> {
    graph: &'a Graph<S>,
    name: String,
}

impl<S: State> std::fmt::Debug for GraphNode<'_, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GraphNode").field("name", &self.name).finish_non_exhaustive()
    }
}

impl<S: State> Graph<S> {
    /// The node `name`, Python's `graph.nodes[name]`, to call on its own.
    /// Python's `__start__` node, which only writes the input, cannot be
    /// called: it has no function in Rust.
    pub fn node(&self, name: &str) -> Result<GraphNode<'_, S>> {
        if name != START && self.0.nodes.contains_key(name) {
            return Ok(GraphNode { graph: self, name: name.to_owned() });
        }
        // Python's `KeyError` of the `nodes` dict.
        Err(Error::InvalidInput(format!("the graph has no node `{name}`")))
    }

    /// The names of the nodes, Python's `graph.nodes.keys()`: `__start__`,
    /// then the nodes in the order they were added.
    pub fn node_names(&self) -> Vec<String> {
        std::iter::once(START.to_owned())
            .chain(self.0.order.iter().filter(|name| self.0.nodes.contains_key(*name)).cloned())
            .collect()
    }
}

impl<S: State> GraphNode<'_, S> {
    /// Name of the node.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The node's metadata, Python's `PregelNode.metadata`.
    pub fn metadata(&self) -> Option<&Map<String, Value>> {
        self.graph.0.nodes.get(&self.name)?.options.metadata.as_ref()
    }

    /// Runs the node's function on `state`, Python's
    /// `PregelNode.invoke(input, config)`: only the function, without the
    /// writes, routes, retries, cache, or checkpoints of a run, with the
    /// node's metadata under `config`'s. What the node returns is returned
    /// as it is, not applied to anything.
    pub async fn invoke(&self, state: S, config: &RunConfig) -> Result<Command<S::Update>> {
        let node = self.graph.0.node(&self.name)?;
        let mut metadata = node.options.metadata.clone().unwrap_or_default();
        metadata.extend(config.metadata.clone());
        let mut config = config.clone();
        config.metadata = metadata;
        let mut scope = self.graph.unchecked_scope(&config, None, Durability::default())?;
        // Python's node runs without the checkpointer of a run.
        scope.saver = None;
        scope.writer = None;
        scope.key = None;
        // The node's metadata is already in the config, under its own.
        scope.node_metadata = Arc::default();
        let scope = Arc::new(scope);
        let mut task = Task::new(self.name.clone(), None);
        task.id = new_id();
        let context = Context {
            remaining_steps: scope.step_limit,
            scope,
            task: Arc::new(task),
            step: 0,
            checkpoint_id: Arc::from(""),
            attempt: 1,
            first_attempt_time: None,
            triggers: Arc::from([]),
            // No path: the node runs outside a run, so its config has no
            // `langgraph_*` keys (see `Context::config`).
            path: Arc::new(Value::Null),
            cell: Arc::default(),
            trace: None,
            node_error: None,
            resuming: false,
            clock: None,
            private: None,
        };
        (node.run)(Arc::new(state), context).await
    }
}

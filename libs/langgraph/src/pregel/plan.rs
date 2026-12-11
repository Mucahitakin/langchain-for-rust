//! What runs after a step.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use langchain_core::Result;
use langgraph_checkpoint::Task;
use langgraph_checkpoint::checkpoint::progress::sort_tasks;

use crate::graph::{END, Edge, Inner, State, new_id};
use crate::runtime::{Goto, Route};

pub(super) type Joins = BTreeMap<String, BTreeSet<String>>;

/// Collects the tasks of the next step in a fixed order.
pub(super) struct Planner<'a, S: State> {
    graph: &'a Inner<S>,
    tasks: Vec<Task>,
    scheduled: HashSet<String>,
}

impl<'a, S: State> Planner<'a, S> {
    pub fn new(graph: &'a Inner<S>) -> Self {
        Self { graph, tasks: Vec::new(), scheduled: HashSet::new() }
    }

    /// Follows the fixed edges and joins of a node that has run. Its
    /// conditional edges ran with its task (see `branches`) and are part of
    /// its command.
    pub fn leave(&mut self, node: &str, joins: &mut Joins) -> Result<()> {
        for edge in self.graph.edges.get(node).into_iter().flatten() {
            if let Edge::Direct(to) = edge {
                self.schedule(Goto::Node(to.clone()))?;
            }
        }
        for join in self.graph.joins.iter().filter(|join| join.from.contains(node)) {
            let arrived = joins.entry(join.id.clone()).or_default();
            arrived.insert(node.to_owned());
            if *arrived == join.from {
                joins.remove(&join.id);
                self.schedule(Goto::Node(join.to.clone()))?;
            }
        }
        Ok(())
    }

    pub fn follow(&mut self, route: Route) -> Result<()> {
        route.0.into_iter().try_for_each(|goto| self.schedule(goto))
    }

    fn schedule(&mut self, goto: Goto) -> Result<()> {
        let (node, arg, timeout) = match goto {
            Goto::Node(node) => (node, None, None),
            Goto::Send { node, arg, timeout } => (node, Some(arg), timeout),
        };
        if node == END {
            return Ok(());
        }
        if !self.graph.nodes.contains_key(&node) {
            // Python writes to the channel of an unknown node, or sends to
            // it, with a warning and no effect.
            tracing::warn!(node = %node, "ignoring a route to unknown node");
            return Ok(());
        }
        if arg.is_some() || self.scheduled.insert(node.clone()) {
            let mut task = Task::new(node, arg);
            task.id = new_id();
            task.timeout = timeout.and_then(|timeout| serde_json::to_value(timeout).ok());
            self.tasks.push(task);
        }
        Ok(())
    }

    /// Carries tasks over unchanged, unless the same plain node is already
    /// scheduled, which then stands for both.
    pub fn keep(&mut self, tasks: Vec<Task>) {
        for task in tasks {
            if task.arg.is_some() || self.scheduled.insert(task.node.clone()) {
                self.tasks.push(task);
            }
        }
    }

    /// The tasks in the order Python runs them: nodes without an argument
    /// by name, then runs with an argument in the order they were sent.
    pub fn finish(mut self) -> Vec<Task> {
        sort_tasks(&mut self.tasks);
        self.tasks
    }
}

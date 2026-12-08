//! What runs after a step.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use langchain_core::{Error, Result};
use langgraph_checkpoint::Task;
use langgraph_checkpoint::checkpoint::progress::sort_tasks;

use crate::graph::{END, Edge, Inner, State, new_id};
use crate::runtime::{Goto, Route};

pub(super) type Joins = BTreeMap<String, BTreeSet<String>>;

/// Collects the tasks of the next step in a fixed order.
pub(super) struct Planner<'a, S: State> {
    graph: &'a Inner<S>,
    state: &'a S,
    tasks: Vec<Task>,
    scheduled: HashSet<String>,
}

impl<'a, S: State> Planner<'a, S> {
    pub fn new(graph: &'a Inner<S>, state: &'a S) -> Self {
        Self { graph, state, tasks: Vec::new(), scheduled: HashSet::new() }
    }

    /// Follows the edges of a node that has run.
    pub fn leave(&mut self, node: &str, joins: &mut Joins) -> Result<()> {
        for edge in self.graph.edges.get(node).into_iter().flatten() {
            match edge {
                Edge::Direct(to) => self.schedule(Goto::Node(to.clone()))?,
                Edge::Conditional { route, targets } => {
                    for goto in route(self.state).0 {
                        let (Goto::Node(to) | Goto::Send { node: to, .. }) = &goto;
                        if !targets.contains(to) {
                            return Err(Error::InvalidInput(format!(
                                "the route after `{node}` chose undeclared target `{to}`"
                            )));
                        }
                        self.schedule(goto)?;
                    }
                }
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
        let (node, arg) = match goto {
            Goto::Node(node) => (node, None),
            Goto::Send { node, arg } => (node, Some(arg)),
        };
        if node == END {
            return Ok(());
        }
        self.graph.node(&node)?;
        if arg.is_some() || self.scheduled.insert(node.clone()) {
            self.tasks.push(Task { id: new_id(), node, arg });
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

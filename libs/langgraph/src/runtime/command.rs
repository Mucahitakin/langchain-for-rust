//! Results of nodes.

use langchain_core::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::Answers;
use crate::graph::TimeoutPolicy;

/// A node to run next.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Goto {
    /// Run once, however many nodes ask for it in the same step.
    Node(String),
    /// Run with an argument of its own; each one is a separate run.
    Send {
        /// Node name.
        node: String,
        /// Read by the node with [`Context::arg`](super::Context::arg).
        arg: Value,
        /// The time limits of this run, Python's `Send(timeout=...)`;
        /// `None` for those of the node.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        timeout: Option<TimeoutPolicy>,
    },
}

impl Goto {
    /// Creates a separate run with an argument, Python's `Send(node, arg)`.
    pub fn send(node: impl Into<String>, arg: impl Serialize) -> Result<Self> {
        let arg = langchain_core::utils::python::to_value(arg)
            .map_err(|e| Error::InvalidInput(format!("argument is not JSON: {e}")))?;
        Ok(Self::Send { node: node.into(), arg, timeout: None })
    }

    /// Creates a separate run with an argument and its own time limits,
    /// Python's `Send(node, arg, timeout=...)`: they replace those of the
    /// node for this run.
    pub fn send_with_timeout(
        node: impl Into<String>,
        arg: impl Serialize,
        timeout: impl Into<TimeoutPolicy>,
    ) -> Result<Self> {
        let timeout = timeout.into().coerce()?;
        match Self::send(node, arg)? {
            Self::Send { node, arg, .. } => Ok(Self::Send { node, arg, timeout }),
            other => Ok(other),
        }
    }
}

/// Zero or more nodes to run next.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Route(pub Vec<Goto>);

impl From<&str> for Route {
    fn from(node: &str) -> Self {
        Self(vec![Goto::Node(node.into())])
    }
}

impl From<String> for Route {
    fn from(node: String) -> Self {
        Self(vec![Goto::Node(node)])
    }
}

impl From<Goto> for Route {
    fn from(goto: Goto) -> Self {
        Self(vec![goto])
    }
}

impl From<Vec<Goto>> for Route {
    fn from(gotos: Vec<Goto>) -> Self {
        Self(gotos)
    }
}

impl From<Vec<&str>> for Route {
    fn from(nodes: Vec<&str>) -> Self {
        Self(nodes.into_iter().map(|node| Goto::Node(node.into())).collect())
    }
}

/// A state update together with what to run next, Python's `Command`.
///
/// Returned by a node, it updates the state of its graph and picks the next
/// nodes, or, with [`graph`](Self::graph) set to [`Command::PARENT`], those
/// of the graph around it. Given as the input of a run
/// ([`Input::Command`](super::Input::Command)), it continues the thread:
/// [`resume`](Self::resume) answers interrupts, `update` is applied to the
/// saved state, and `goto` schedules nodes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Command<U> {
    /// Change to the state.
    pub update: Option<U>,
    /// Runs in addition to the edges of the node.
    pub goto: Route,
    /// The graph the command is for: `None` for the current one,
    /// [`Command::PARENT`] for the graph around it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graph: Option<String>,
    /// Answers to interrupts, for a command given as the input of a run;
    /// ignored in a command a node returns.
    #[serde(skip)]
    pub resume: Option<Answers>,
}

impl<U> Command<U> {
    /// Python's `Command.PARENT`: the closest graph around this one.
    pub const PARENT: &'static str = "__parent__";

    /// Changes nothing.
    pub fn none() -> Self {
        Self { update: None, goto: Route::default(), graph: None, resume: None }
    }

    /// Changes the state.
    pub fn update(update: U) -> Self {
        Self { update: Some(update), ..Self::none() }
    }

    /// Only picks what runs next.
    pub fn goto(route: impl Into<Route>) -> Self {
        Self { goto: route.into(), ..Self::none() }
    }

    /// Answers interrupts, Python's `Command(resume=...)`: as the input of a
    /// run with [`Input::Command`](super::Input::Command).
    pub fn resume(answers: impl Into<Answers>) -> Self {
        Self { resume: Some(answers.into()), ..Self::none() }
    }

    /// Also picks what runs next.
    #[must_use]
    pub fn then(mut self, route: impl Into<Route>) -> Self {
        self.goto = route.into();
        self
    }

    /// Also changes the state.
    #[must_use]
    pub fn with_update(mut self, update: U) -> Self {
        self.update = Some(update);
        self
    }

    /// Also answers interrupts.
    #[must_use]
    pub fn with_resume(mut self, answers: impl Into<Answers>) -> Self {
        self.resume = Some(answers.into());
        self
    }

    /// Sends the command to the graph around this one, Python's
    /// `Command(graph=Command.PARENT, ...)`: this graph stops, `update` is
    /// applied to the parent's state as if the node that runs this graph had
    /// returned it, and `goto` picks the parent's next nodes.
    #[must_use]
    pub fn to_parent(mut self) -> Self {
        self.graph = Some(Self::PARENT.to_owned());
        self
    }
}

impl<U> From<U> for Command<U> {
    fn from(update: U) -> Self {
        Self::update(update)
    }
}

/// One change of [`Graph::bulk_update_state`](crate::Graph::bulk_update_state),
/// Python's `StateUpdate(values, as_node, task_id)`.
#[derive(Debug, Clone)]
pub struct StateUpdate<U> {
    /// The update and where to go next, as a node returns them; `None`
    /// with [`as_node`](Self::as_node) [`END`](crate::END) clears the
    /// tasks of the step, and with `"__copy__"` copies the checkpoint.
    pub values: Option<Command<U>>,
    /// The node the change counts as output of; `None` lets the graph
    /// infer it, as Python does, from the node that wrote last.
    pub as_node: Option<String>,
    /// The task the writes are saved for; by default the task of
    /// `as_node` scheduled at the checkpoint, if any.
    pub task_id: Option<String>,
    /// With `as_node` `"__copy__"`, Python's list of `(values, as_node)`
    /// given as the values of a copy: updates applied to the copy in a
    /// superstep of their own, each saved for the task of its node
    /// scheduled at the copy (their own `task_id` is not used).
    pub copy_updates: Vec<StateUpdate<U>>,
}

impl<U> StateUpdate<U> {
    /// An update; the node is inferred.
    pub fn new(values: impl Into<Command<U>>) -> Self {
        Self { values: Some(values.into()), as_node: None, task_id: None, copy_updates: Vec::new() }
    }

    /// An update as output of `node`.
    pub fn as_node(values: impl Into<Command<U>>, node: impl Into<String>) -> Self {
        Self {
            values: Some(values.into()),
            as_node: Some(node.into()),
            task_id: None,
            copy_updates: Vec::new(),
        }
    }

    /// Python's `(None, END)`: drops the unfinished tasks of the step.
    pub fn clear() -> Self {
        Self {
            values: None,
            as_node: Some(crate::END.to_owned()),
            task_id: None,
            copy_updates: Vec::new(),
        }
    }

    /// Python's `(None, "__copy__")`: a copy of the checkpoint, as a
    /// sibling of it (source `fork`).
    pub fn copy() -> Self {
        Self::copy_with(Vec::new())
    }

    /// Python's `(updates, "__copy__")`: a copy of the checkpoint, then
    /// `updates` applied to the copy as the next superstep (see
    /// [`copy_updates`](Self::copy_updates)).
    pub fn copy_with(updates: Vec<StateUpdate<U>>) -> Self {
        Self { values: None, as_node: Some(COPY.to_owned()), task_id: None, copy_updates: updates }
    }

    /// Saves the writes for this task.
    #[must_use]
    pub fn with_task_id(mut self, task_id: impl Into<String>) -> Self {
        self.task_id = Some(task_id.into());
        self
    }
}

/// Python's `as_node="__copy__"`.
pub(crate) const COPY: &str = "__copy__";
/// Python's `as_node="__input__"`.
pub(crate) const INPUT: &str = "__input__";

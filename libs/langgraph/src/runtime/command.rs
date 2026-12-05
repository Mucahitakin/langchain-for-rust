//! Results of nodes.

use langchain_core::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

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
    },
}

impl Goto {
    /// Creates a separate run with an argument.
    pub fn send(node: impl Into<String>, arg: impl Serialize) -> Result<Self> {
        let arg = serde_json::to_value(arg)
            .map_err(|e| Error::InvalidInput(format!("argument is not JSON: {e}")))?;
        Ok(Self::Send { node: node.into(), arg })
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

/// A state update together with what to run next.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Command<U> {
    /// Change to the state.
    pub update: Option<U>,
    /// Runs in addition to the edges of the node.
    pub goto: Route,
}

impl<U> Command<U> {
    /// Changes nothing.
    pub fn none() -> Self {
        Self { update: None, goto: Route::default() }
    }

    /// Changes the state.
    pub fn update(update: U) -> Self {
        Self { update: Some(update), goto: Route::default() }
    }

    /// Only picks what runs next.
    pub fn goto(route: impl Into<Route>) -> Self {
        Self { update: None, goto: route.into() }
    }

    /// Also picks what runs next.
    #[must_use]
    pub fn then(mut self, route: impl Into<Route>) -> Self {
        self.goto = route.into();
        self
    }
}

impl<U> From<U> for Command<U> {
    fn from(update: U) -> Self {
        Self::update(update)
    }
}

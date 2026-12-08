//! Defining graphs.

mod builder;
mod compiled;
mod mermaid;
mod state;

pub use builder::{CacheKeyFunc, CachePolicy, CompileOptions, NodeOptions, StateGraph};
pub use compiled::Graph;
pub use state::{Change, State, Untracked};

pub(crate) use builder::{Edge, Handlers, Join, Node};
pub(crate) use compiled::{Inner, cache_namespace, memory_cache, new_id};

/// Where a graph begins.
pub const START: &str = "__start__";
/// Where a path through the graph stops.
pub const END: &str = "__end__";

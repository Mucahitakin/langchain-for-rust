//! Defining graphs.

mod builder;
mod compiled;
mod mermaid;
mod message;
mod retry;
mod state;

pub use builder::{CacheKeyFunc, CachePolicy, CompileOptions, NodeOptions, StateGraph};
pub use compiled::Graph;
pub use message::{REMOVE_ALL_MESSAGES, add_messages, add_messages_into, remove_all_messages};
pub use retry::{RetryOn, RetryPolicy, default_retry_on};
pub use state::{Change, State, Untracked};

pub(crate) use builder::{Edge, Handlers, Join, Node};
pub(crate) use compiled::{Inner, cache_namespace, new_id};
pub(crate) use retry::run_with_retry;

/// Where a graph begins.
pub const START: &str = "__start__";
/// Where a path through the graph stops.
pub const END: &str = "__end__";

//! Defining graphs.

mod builder;
mod compiled;
mod draw;
mod jsonschema;
mod message;
mod node_call;
mod retry;
mod schema;
mod state;
mod subgraph;
mod timeout;

pub use builder::{
    CacheKeyFunc, CachePolicy, CompileOptions, NodeDefaults, NodeOptions, PathMap, SequenceNode,
    StateGraph,
};
pub use compiled::Graph;
pub use message::{
    REMOVE_ALL_MESSAGES, add_messages, add_messages_into, add_messages_with_format,
    messages_delta_reducer, messages_delta_reducer_json, remove_all_messages,
};
pub use node_call::GraphNode;
pub use retry::{RetryOn, RetryPolicy, default_retry_on};
pub use schema::{ManagedValue, StateSchema};
pub use state::{Change, State, Untracked};
pub use subgraph::Persistence;
pub use timeout::{RefreshOn, TimeoutPolicy};

#[allow(unused_imports)]
pub(crate) use builder::{DEFAULT_ERROR_HANDLER, error_handler_name};
pub(crate) use builder::{Edge, Handlers, Join, Node, NodeInput};
pub(crate) use compiled::{Inner, cache_namespace, new_id};
pub(crate) use jsonschema::root_model;
pub(crate) use retry::run_with_retry;
pub(crate) use schema::{Channels, Resolved, select};
pub(crate) use subgraph::child_namespace;
pub(crate) use timeout::{IdleClock, guard};

/// Where a graph begins.
pub const START: &str = "__start__";
/// Where a path through the graph stops.
pub const END: &str = "__end__";

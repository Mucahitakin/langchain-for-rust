//! Execution in steps, and the low-level graph API.
//!
//! [`Pregel`] and [`NodeBuilder`] are Python's `langgraph.pregel.Pregel` and
//! `NodeBuilder`: nodes subscribe to channels, read channels, and write to
//! channels; a step runs every node whose subscribed channels changed.
//! [`StateGraph`](crate::StateGraph) builds on the same model.

mod api;
mod delta;
mod plan;
mod run;
mod start;
mod task;

pub use api::{NodeBuilder, Pregel, PregelNode, PregelOutput, Send, Write, WriteValue};
pub(crate) use run::run;
pub(crate) use start::{Layout, Start};
pub(crate) use start::{
    View, bulk_update_state, command, history, join_triggers, proceed, restore, snapshot, start,
};
pub(crate) use task::{CallOutcome, run_call};

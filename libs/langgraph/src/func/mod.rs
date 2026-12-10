//! Workflows written as plain async functions, like the Functional API of
//! LangGraph.
//!
//! An [`Entrypoint`] wraps an async function into a runnable workflow with
//! checkpoints, interrupts and streaming. Inside it, a [`Task`] is a unit of
//! work whose result is saved: when the workflow runs again after an
//! interrupt or a failure, the function starts over from its beginning, and
//! every task that already finished returns its saved result instead of
//! running again.
//!
//! ```ignore
//! use langgraph::func::{Entrypoint, EntryContext, Task};
//!
//! let double = Task::new("double", |x: i64, _ctx| async move { Ok(x * 2) })?;
//! let workflow = Entrypoint::builder("workflow")
//!     .checkpointer(Arc::new(InMemorySaver::new()))
//!     .build(move |x: i64, ctx: EntryContext| {
//!         let double = double.clone();
//!         async move {
//!             // Both tasks run at the same time.
//!             let (a, b) = futures::try_join!(double.call(&ctx, x), double.call(&ctx, x + 1))?;
//!             let approved: bool = ctx.interrupt(serde_json::json!({ "sum": a + b }))?;
//!             Ok(if approved { a + b } else { 0 })
//!         }
//!     })?;
//! ```
//!
//! # How it maps onto graphs
//!
//! An entrypoint is a graph with a single node named after the entrypoint;
//! each task call is a small nested graph run from that node, keyed by the
//! order of the calls. So the rules of graphs apply: answers to interrupts are
//! matched by order, finished work is kept, and code outside tasks runs again
//! on every replay, so keep side effects and anything random inside tasks and
//! call tasks in the same order every time.

mod entrypoint;
mod task;

pub use entrypoint::{EntryContext, Entrypoint, EntrypointBuilder, Final};
pub use task::Task;
pub(crate) use task::is_task_call;

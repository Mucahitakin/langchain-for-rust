//! Composable units of work.
//!
//! Composition is static: `a.pipe(b)` is a concrete type, so chaining adds no
//! allocation or virtual call. Use [`RunnableExt::boxed`] to erase the type.

mod base;
mod boxed;
mod function;
mod parallel;
mod resilience;
mod sequence;

pub use base::{Runnable, RunnableExt, StreamRunnable};
pub use boxed::BoxRunnable;
pub use function::{RunnableFn, runnable_fn};
pub use parallel::{Join, ParallelMap};
pub use resilience::{WithFallback, WithRetry, WithTimeout};
pub use sequence::Pipe;

#[cfg(test)]
mod tests;

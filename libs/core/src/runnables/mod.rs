//! Composable units of work, LangChain's runnables.
//!
//! Composition is static: `a.pipe(b)` is a concrete type, so chaining adds no
//! allocation or virtual call. Use [`RunnableExt::boxed`] to erase the type.
//!
//! Python names map as follows: `RunnableSequence` is [`Pipe`],
//! `RunnableParallel`/`RunnableMap` is [`ParallelMap`], `RunnableLambda` is
//! [`RunnableLambda`] (sync) or [`runnable_fn`] (async), and dictionaries are
//! [`Dict`]. Python's `with_config` and `bind` have no equivalent on this
//! trait, which carries no config; model settings are bound with
//! [`ModelRunnable::bind`](crate::language_models::ModelRunnable::bind).

mod base;
mod boxed;
mod branch;
mod fallbacks;
mod function;
mod generator;
mod lambda;
mod listeners;
mod parallel;
mod passthrough;
mod resilience;
mod sequence;

pub use base::{Runnable, RunnableExt, StreamRunnable};
pub use boxed::BoxRunnable;
pub use branch::{RouterInput, RouterRunnable, RunnableBranch};
pub use fallbacks::{RunnableRetry, RunnableWithFallbacks};
pub use function::{RunnableFn, runnable_fn};
pub use generator::{Addable, RunnableGenerator};
pub use lambda::RunnableLambda;
pub use listeners::RunnableWithListeners;
pub use parallel::{Join, ParallelMap, RunnableMap, RunnableParallel};
pub use passthrough::{Dict, PickKeys, RunnableAssign, RunnablePassthrough, RunnablePick};
pub use resilience::{WithFallback, WithRetry, WithTimeout};
pub use sequence::Pipe;

/// Python's name for [`Pipe`].
pub type RunnableSequence<A, B> = Pipe<A, B>;

#[cfg(test)]
mod tests;

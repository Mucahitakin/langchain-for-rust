//! Python's `RunnableGenerator` and the chunk addition it relies on.

use std::marker::PhantomData;
use std::sync::Arc;

use futures::StreamExt;
use futures::stream::{self, BoxStream};
use serde_json::{Map, Value};

use super::{Runnable, StreamRunnable};
use crate::Result;

/// Values that streamed chunks can be added up into, as Python adds chunks
/// with `+`.
pub trait Addable: Sized {
    /// `self + other`.
    fn add(self, other: Self) -> Self;
}

impl Addable for String {
    fn add(mut self, other: Self) -> Self {
        self.push_str(&other);
        self
    }
}

impl<T> Addable for Vec<T> {
    fn add(mut self, mut other: Self) -> Self {
        self.append(&mut other);
        self
    }
}

/// Python's `AddableDict.__add__`: a key missing or `null` on the left takes
/// the right value, otherwise the values are added, and where they cannot be
/// the right value wins.
impl Addable for Map<String, Value> {
    fn add(mut self, other: Self) -> Self {
        for (key, right) in other {
            let merged = match self.remove(&key) {
                None | Some(Value::Null) => right,
                Some(left) if right.is_null() => left,
                Some(left) => left.add(right),
            };
            self.insert(key, merged);
        }
        self
    }
}

/// Python's `+` on decoded JSON: strings and arrays concatenate, numbers add,
/// objects merge as `AddableDict`; anything else takes the right value.
impl Addable for Value {
    fn add(self, other: Self) -> Self {
        match (self, other) {
            (Value::String(a), Value::String(b)) => Value::String(a.add(b)),
            (Value::Array(a), Value::Array(b)) => Value::Array(a.add(b)),
            (Value::Object(a), Value::Object(b)) => Value::Object(a.add(b)),
            (Value::Number(a), Value::Number(b)) => match (a.as_i64(), b.as_i64()) {
                (Some(x), Some(y)) if !a.is_f64() && !b.is_f64() => {
                    x.checked_add(y).map_or_else(|| Value::from(x as f64 + y as f64), Value::from)
                }
                _ => serde_json::Number::from_f64(
                    a.as_f64().unwrap_or_default() + b.as_f64().unwrap_or_default(),
                )
                .map_or(Value::Null, Value::Number),
            },
            (_, right) => right,
        }
    }
}

type Transform<I, O> =
    Arc<dyn Fn(BoxStream<'static, I>) -> BoxStream<'static, Result<O>> + Send + Sync>;

/// A runnable made from a function that turns a stream of inputs into a
/// stream of outputs. Python's `RunnableGenerator`.
///
/// [`stream`](StreamRunnable::stream) feeds the single input and yields the
/// function's outputs; [`invoke`](Runnable::invoke) adds them up with
/// [`Addable`] (an empty stream gives `O::default()`, where Python returns
/// `None`).
pub struct RunnableGenerator<I, O> {
    transform: Transform<I, O>,
    output: PhantomData<fn() -> O>,
}

impl<I, O> Clone for RunnableGenerator<I, O> {
    fn clone(&self) -> Self {
        Self { transform: Arc::clone(&self.transform), output: PhantomData }
    }
}

impl<I, O> std::fmt::Debug for RunnableGenerator<I, O> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RunnableGenerator")
    }
}

impl<I: Send + 'static, O: Send + 'static> RunnableGenerator<I, O> {
    /// Wraps a stream transformation.
    pub fn new(
        transform: impl Fn(BoxStream<'static, I>) -> BoxStream<'static, Result<O>>
        + Send
        + Sync
        + 'static,
    ) -> Self {
        Self { transform: Arc::new(transform), output: PhantomData }
    }

    /// Runs the transformation on a stream of inputs. Python's `transform`.
    pub fn transform(&self, input: BoxStream<'static, I>) -> BoxStream<'static, Result<O>> {
        (self.transform)(input)
    }
}

impl<I, O> Runnable for RunnableGenerator<I, O>
where
    I: Send + 'static,
    O: Addable + Default + Send + 'static,
{
    type Input = I;
    type Output = O;

    async fn invoke(&self, input: I) -> Result<O> {
        let mut outputs = (self.transform)(stream::iter([input]).boxed());
        let mut total: Option<O> = None;
        while let Some(chunk) = outputs.next().await {
            let chunk = chunk?;
            total = Some(match total {
                None => chunk,
                Some(sum) => sum.add(chunk),
            });
        }
        Ok(total.unwrap_or_default())
    }
}

impl<I, O> StreamRunnable for RunnableGenerator<I, O>
where
    I: Send + 'static,
    O: Addable + Default + Send + 'static,
{
    type Chunk = O;

    async fn stream(&self, input: I) -> Result<BoxStream<'static, Result<O>>> {
        Ok((self.transform)(stream::iter([input]).boxed()))
    }
}

//! Python's `RunnablePassthrough`, `RunnableAssign`, and `RunnablePick`.

use std::marker::PhantomData;
use std::sync::Arc;

use futures::StreamExt;
use futures::stream::{self, BoxStream, FuturesUnordered};
use serde_json::{Map, Value};

use super::{ParallelMap, Runnable, StreamRunnable};
use crate::Result;

/// A JSON object, Python's `dict` in chains that pass dictionaries along.
pub type Dict = Map<String, Value>;

type SideEffect<T> = Arc<dyn Fn(&T) + Send + Sync>;

/// Returns its input unchanged, optionally calling a function on it first.
/// Python's `RunnablePassthrough`.
pub struct RunnablePassthrough<T> {
    func: Option<SideEffect<T>>,
    input: PhantomData<fn(T) -> T>,
}

impl<T> Clone for RunnablePassthrough<T> {
    fn clone(&self) -> Self {
        Self { func: self.func.clone(), input: PhantomData }
    }
}

impl<T> std::fmt::Debug for RunnablePassthrough<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunnablePassthrough").field("func", &self.func.is_some()).finish()
    }
}

impl<T> Default for RunnablePassthrough<T> {
    fn default() -> Self {
        Self { func: None, input: PhantomData }
    }
}

impl<T> RunnablePassthrough<T> {
    /// Creates a passthrough.
    pub fn new() -> Self {
        Self::default()
    }

    /// Calls `func` with each input before passing it on. Python's `func`.
    pub fn with_func(func: impl Fn(&T) + Send + Sync + 'static) -> Self {
        Self { func: Some(Arc::new(func)), input: PhantomData }
    }
}

impl RunnablePassthrough<Dict> {
    /// Adds the outputs of `mapper`'s steps to the input object. Python's
    /// `RunnablePassthrough.assign(**kwargs)`.
    pub fn assign(mapper: ParallelMap<Dict, Value>) -> RunnableAssign {
        RunnableAssign::new(mapper)
    }
}

impl<T: Send> Runnable for RunnablePassthrough<T> {
    type Input = T;
    type Output = T;

    async fn invoke(&self, input: T) -> Result<T> {
        if let Some(func) = &self.func {
            func(&input);
        }
        Ok(input)
    }
}

impl<T: Send + 'static> StreamRunnable for RunnablePassthrough<T> {
    type Chunk = T;

    async fn stream(&self, input: T) -> Result<BoxStream<'static, Result<T>>> {
        Ok(stream::iter([self.invoke(input).await]).boxed())
    }
}

/// Runs named steps on an object and adds their outputs to it, replacing
/// keys with the same name. Python's `RunnableAssign`.
pub struct RunnableAssign {
    mapper: ParallelMap<Dict, Value>,
}

impl std::fmt::Debug for RunnableAssign {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunnableAssign").field("keys", &self.mapper.names()).finish()
    }
}

impl RunnableAssign {
    /// Creates the step.
    pub fn new(mapper: ParallelMap<Dict, Value>) -> Self {
        Self { mapper }
    }
}

impl Runnable for RunnableAssign {
    type Input = Dict;
    type Output = Dict;

    async fn invoke(&self, input: Dict) -> Result<Dict> {
        let outputs = self.mapper.invoke(input.clone()).await?;
        let mut merged = input;
        merged.extend(outputs);
        Ok(merged)
    }
}

impl StreamRunnable for RunnableAssign {
    /// First the input without the assigned keys, then one
    /// `{key: value}` per step as it finishes, as Python streams.
    type Chunk = Dict;

    async fn stream(&self, input: Dict) -> Result<BoxStream<'static, Result<Dict>>> {
        let names = self.mapper.names();
        let passed: Dict = input
            .iter()
            .filter(|(k, _)| !names.contains(k))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let pending: FuturesUnordered<_> = self
            .mapper
            .steps()
            .map(|(name, step)| {
                let (name, step, input) = (name.clone(), step.clone(), input.clone());
                async move {
                    let value = step.invoke(input).await?;
                    Ok(Dict::from_iter([(name, value)]))
                }
            })
            .collect();
        let first = (!passed.is_empty()).then_some(Ok(passed));
        Ok(stream::iter(first).chain(pending).boxed())
    }
}

/// Which keys [`RunnablePick`] takes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PickKeys {
    /// One key: the output is its value, or `null`.
    One(String),
    /// Several keys: the output is an object of those present, or `null`
    /// when none is.
    Many(Vec<String>),
}

impl From<&str> for PickKeys {
    fn from(key: &str) -> Self {
        Self::One(key.to_owned())
    }
}

impl From<String> for PickKeys {
    fn from(key: String) -> Self {
        Self::One(key)
    }
}

impl<S: Into<String>> From<Vec<S>> for PickKeys {
    fn from(keys: Vec<S>) -> Self {
        Self::Many(keys.into_iter().map(Into::into).collect())
    }
}

impl<S: Into<String>, const N: usize> From<[S; N]> for PickKeys {
    fn from(keys: [S; N]) -> Self {
        Self::Many(keys.into_iter().map(Into::into).collect())
    }
}

/// Takes keys out of an object. Python's `RunnablePick`.
#[derive(Debug, Clone)]
pub struct RunnablePick {
    keys: PickKeys,
}

impl RunnablePick {
    /// Creates the step.
    pub fn new(keys: impl Into<PickKeys>) -> Self {
        Self { keys: keys.into() }
    }

    fn pick(&self, input: &Dict) -> Value {
        match &self.keys {
            PickKeys::One(key) => input.get(key).cloned().unwrap_or(Value::Null),
            PickKeys::Many(keys) => {
                let picked: Dict = keys
                    .iter()
                    .filter_map(|k| input.get(k).map(|v| (k.clone(), v.clone())))
                    .collect();
                if picked.is_empty() { Value::Null } else { Value::Object(picked) }
            }
        }
    }
}

impl Runnable for RunnablePick {
    type Input = Dict;
    type Output = Value;

    async fn invoke(&self, input: Dict) -> Result<Value> {
        Ok(self.pick(&input))
    }
}

impl StreamRunnable for RunnablePick {
    type Chunk = Value;

    async fn stream(&self, input: Dict) -> Result<BoxStream<'static, Result<Value>>> {
        let picked = self.pick(&input);
        Ok(stream::iter((!picked.is_null()).then_some(Ok(picked))).boxed())
    }
}

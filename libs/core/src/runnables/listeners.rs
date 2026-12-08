//! Python's `with_listeners`.

use std::sync::Arc;

use super::Runnable;
use crate::{Error, Result};

type Listener<T> = Arc<dyn Fn(&T) + Send + Sync>;

/// Calls listeners when the inner runnable starts, ends, or fails. Python's
/// `Runnable.with_listeners(on_start=..., on_end=..., on_error=...)`.
///
/// Python passes each listener the run record; here `on_start` gets the
/// input, `on_end` the output, and `on_error` the error.
pub struct RunnableWithListeners<R: Runnable> {
    inner: R,
    on_start: Option<Listener<R::Input>>,
    on_end: Option<Listener<R::Output>>,
    on_error: Option<Listener<Error>>,
}

impl<R: Runnable + Clone> Clone for RunnableWithListeners<R> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            on_start: self.on_start.clone(),
            on_end: self.on_end.clone(),
            on_error: self.on_error.clone(),
        }
    }
}

impl<R: Runnable> std::fmt::Debug for RunnableWithListeners<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunnableWithListeners")
            .field("on_start", &self.on_start.is_some())
            .field("on_end", &self.on_end.is_some())
            .field("on_error", &self.on_error.is_some())
            .finish_non_exhaustive()
    }
}

impl<R: Runnable> RunnableWithListeners<R> {
    /// Wraps a runnable without listeners.
    pub fn new(inner: R) -> Self {
        Self { inner, on_start: None, on_end: None, on_error: None }
    }

    /// Called with each input before the runnable starts.
    #[must_use]
    pub fn on_start(mut self, listener: impl Fn(&R::Input) + Send + Sync + 'static) -> Self {
        self.on_start = Some(Arc::new(listener));
        self
    }

    /// Called with each output.
    #[must_use]
    pub fn on_end(mut self, listener: impl Fn(&R::Output) + Send + Sync + 'static) -> Self {
        self.on_end = Some(Arc::new(listener));
        self
    }

    /// Called with each error.
    #[must_use]
    pub fn on_error(mut self, listener: impl Fn(&Error) + Send + Sync + 'static) -> Self {
        self.on_error = Some(Arc::new(listener));
        self
    }
}

impl<R: Runnable> Runnable for RunnableWithListeners<R> {
    type Input = R::Input;
    type Output = R::Output;

    async fn invoke(&self, input: R::Input) -> Result<R::Output> {
        if let Some(listener) = &self.on_start {
            listener(&input);
        }
        let result = self.inner.invoke(input).await;
        match &result {
            Ok(output) => {
                if let Some(listener) = &self.on_end {
                    listener(output);
                }
            }
            Err(error) => {
                if let Some(listener) = &self.on_error {
                    listener(error);
                }
            }
        }
        result
    }
}

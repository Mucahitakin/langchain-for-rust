//! Projections of v3 streams, Python's `StreamChannel`.

use std::any::Any;
use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use futures::future::BoxFuture;
use futures::stream::{self, BoxStream, StreamExt};
use langchain_core::{AiMessage, Error, Result};
use serde::Serialize;
use serde_json::Value;

/// Pulls one more event of the run through the transformers; whether one
/// came. The run stream drives itself through it, Python's pump.
pub type Pump = Arc<dyn Fn() -> BoxFuture<'static, bool> + Send + Sync>;

/// Orders pushes across the channels of one run, Python's push stamp.
pub(crate) type Stamps = Arc<AtomicU64>;

/// A copy of an error for a second reader; errors are not `Clone`.
pub(crate) fn copy_error(error: &Error) -> Error {
    match error {
        Error::InvalidInput(text) => Error::InvalidInput(text.clone()),
        Error::Config(text) => Error::Config(text.clone()),
        Error::Template(text) => Error::Template(text.clone()),
        Error::Parse(text) => Error::Parse(text.clone()),
        Error::StructuredOutputValidation { message, ai_message } => {
            Error::structured_output_validation(message.clone(), AiMessage::clone(ai_message))
        }
        Error::Timeout(limit) => Error::Timeout(*limit),
        Error::LimitExceeded(text) => Error::LimitExceeded(text.clone()),
        Error::Tool(text) => Error::Tool(text.clone()),
        Error::Interrupted => Error::Interrupted,
        Error::Handoff => Error::Handoff,
        other => Error::Config(other.to_string()),
    }
}

type Forward = Arc<dyn Fn(Value) + Send + Sync>;

struct Inner<T> {
    items: VecDeque<(u64, T)>,
    closed: bool,
    error: Option<Arc<Error>>,
    subscribed: bool,
    pump: Option<Pump>,
    stamps: Option<Stamps>,
    forward: Option<Forward>,
}

/// A queue of projected items that one reader drains as the run goes on,
/// Python's `StreamChannel`.
///
/// Reading drives the run: when the queue is empty, the reader pulls the
/// next event of the graph through the transformers. Items are kept only
/// once someone subscribed, and only until read; a channel has one reader
/// (Python's `tee` is [`tee`](Self::tee)). A channel created with a
/// [`name`](Self::named) also puts every item into the main event log of
/// the run, as `custom:<name>`, or as `<name>` for channels of
/// [native](super::StreamTransformer::native) transformers. Closing and
/// failing is done by the run.
pub struct StreamChannel<T> {
    name: Option<String>,
    to_json: Option<fn(&T) -> Value>,
    inner: Arc<Mutex<Inner<T>>>,
}

impl<T> Clone for StreamChannel<T> {
    fn clone(&self) -> Self {
        Self { name: self.name.clone(), to_json: self.to_json, inner: Arc::clone(&self.inner) }
    }
}

impl<T> fmt::Debug for StreamChannel<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let inner = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        f.debug_struct("StreamChannel")
            .field("name", &self.name)
            .field("queued", &inner.items.len())
            .field("closed", &inner.closed)
            .finish()
    }
}

impl<T: Send + 'static> Default for StreamChannel<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Send + 'static> StreamChannel<T> {
    /// A channel only for readers in this process.
    pub fn new() -> Self {
        Self {
            name: None,
            to_json: None,
            inner: Arc::new(Mutex::new(Inner {
                items: VecDeque::new(),
                closed: false,
                error: None,
                subscribed: false,
                pump: None,
                stamps: None,
                forward: None,
            })),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner<T>> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The protocol name, if items also go to the main event log.
    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    /// Adds an item: kept for the reader if there is one, and put into the
    /// main event log if the channel has a name. Fails for a closed channel
    /// that has a reader.
    pub fn push(&self, item: T) -> Result<()> {
        let forward = {
            let mut inner = self.lock();
            let forward = inner.forward.clone();
            if inner.subscribed {
                if inner.closed {
                    return Err(Error::Value("Cannot push to a closed StreamChannel".into()));
                }
                let stamp =
                    inner.stamps.as_ref().map_or(0, |s| s.fetch_add(1, Ordering::SeqCst) + 1);
                match forward {
                    // Kept, then forwarded, as in Python; the main event log
                    // is written outside the lock.
                    Some(forward) => {
                        let json = self.to_json.map(|to_json| to_json(&item));
                        inner.items.push_back((stamp, item));
                        drop(inner);
                        if let Some(json) = json {
                            forward(json);
                        }
                        return Ok(());
                    }
                    None => {
                        inner.items.push_back((stamp, item));
                        return Ok(());
                    }
                }
            }
            forward
        };
        if let (Some(forward), Some(to_json)) = (forward, self.to_json) {
            forward(to_json(&item));
        }
        Ok(())
    }

    /// Marks the channel as complete.
    pub fn close(&self) {
        self.lock().closed = true;
    }

    /// Marks the channel as failed; its reader gets the error after the
    /// items queued before it.
    pub fn fail(&self, error: Error) {
        let mut inner = self.lock();
        inner.error = Some(Arc::new(error));
        inner.closed = true;
    }

    /// Whether the channel is closed.
    pub fn is_closed(&self) -> bool {
        self.lock().closed
    }

    /// The error the channel failed with.
    pub fn error(&self) -> Option<Error> {
        self.lock().error.as_deref().map(copy_error)
    }

    /// Subscribes and returns the items as they come; fails if the channel
    /// already has a reader, Python's `__aiter__`. An error the channel
    /// failed with is the last item.
    pub fn subscribe(&self) -> Result<BoxStream<'static, Result<T>>> {
        {
            let mut inner = self.lock();
            if inner.subscribed {
                return Err(Error::Value(
                    "StreamChannel already has a subscriber; use .tee(n) for fan-out.".into(),
                ));
            }
            inner.subscribed = true;
        }
        let channel = self.clone();
        Ok(stream::unfold(Some(channel), |channel| async move {
            let channel = channel?;
            match channel.next().await {
                Some(item) => {
                    let done = item.is_err();
                    Some((item, (!done).then_some(channel)))
                }
                None => None,
            }
        })
        .boxed())
    }

    /// The next item for the subscribed reader, driving the run when none
    /// is queued.
    async fn next(&self) -> Option<Result<T>> {
        loop {
            let pump = {
                let mut inner = self.lock();
                if let Some((_, item)) = inner.items.pop_front() {
                    return Some(Ok(item));
                }
                if inner.closed {
                    return inner.error.as_deref().map(|error| Err(copy_error(error)));
                }
                inner.pump.clone()
            };
            let pump = pump?;
            if !pump().await {
                let inner = self.lock();
                if inner.items.is_empty() && !inner.closed {
                    return None;
                }
            }
        }
    }

    /// Subscribes and splits the items among `n` readers that each get all
    /// of them, Python's `tee`.
    pub fn tee(&self, n: usize) -> Result<Vec<BoxStream<'static, Result<T>>>>
    where
        T: Clone,
    {
        if n < 1 {
            return Err(Error::Value("tee() requires n >= 1".into()));
        }
        let source = Arc::new(tokio::sync::Mutex::new(self.subscribe()?));
        let buffers: Arc<Mutex<Vec<VecDeque<Result<T>>>>> =
            Arc::new(Mutex::new((0..n).map(|_| VecDeque::new()).collect()));
        let exhausted = Arc::new(std::sync::atomic::AtomicBool::new(false));
        Ok((0..n)
            .map(|index| {
                let (source, buffers, exhausted) =
                    (Arc::clone(&source), Arc::clone(&buffers), Arc::clone(&exhausted));
                stream::unfold((), move |()| {
                    let (source, buffers, exhausted) =
                        (Arc::clone(&source), Arc::clone(&buffers), Arc::clone(&exhausted));
                    async move {
                        loop {
                            if let Some(item) = buffers
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .get_mut(index)
                                .and_then(VecDeque::pop_front)
                            {
                                return Some((item, ()));
                            }
                            if exhausted.load(Ordering::SeqCst) {
                                return None;
                            }
                            let mut source = source.lock().await;
                            let ready = buffers
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .get(index)
                                .is_some_and(|buffer| !buffer.is_empty());
                            if ready || exhausted.load(Ordering::SeqCst) {
                                continue;
                            }
                            match source.next().await {
                                Some(item) => {
                                    let mut all =
                                        buffers.lock().unwrap_or_else(PoisonError::into_inner);
                                    for buffer in all.iter_mut() {
                                        buffer.push_back(match &item {
                                            Ok(item) => Ok(item.clone()),
                                            Err(error) => Err(copy_error(error)),
                                        });
                                    }
                                }
                                None => exhausted.store(true, Ordering::SeqCst),
                            }
                        }
                    }
                })
                .boxed()
            })
            .collect())
    }
}

impl<T: Serialize + Send + 'static> StreamChannel<T> {
    /// A channel whose items also go to the main event log of the run, as
    /// `custom:<name>` events, or `<name>` for a native transformer.
    pub fn named(name: impl Into<String>) -> Self {
        Self {
            name: Some(name.into()),
            to_json: Some(|item: &T| {
                langchain_core::utils::python::to_value(item).unwrap_or(Value::Null)
            }),
            ..Self::new()
        }
    }
}

/// What the run needs of a channel whatever its items: wiring, closing,
/// failing, and reading for [`interleave`](super::GraphRunStream::interleave).
pub(crate) trait AnyChannel: Send + Sync {
    fn channel_name(&self) -> Option<&str>;
    fn bind(&self, pump: Option<Pump>, stamps: Stamps);
    fn set_pump(&self, pump: Pump);
    fn wire(&self, forward: Arc<dyn Fn(Value) + Send + Sync>);
    fn close_channel(&self);
    fn fail_channel(&self, error: &Error);
    fn closed(&self) -> bool;
    fn take_subscription(&self) -> Result<()>;
    fn release_subscription(&self);
    fn front_stamp(&self) -> Option<u64>;
    fn pop_any(&self) -> Option<Box<dyn Any + Send>>;
    fn error_copy(&self) -> Option<Error>;
}

impl<T: Send + 'static> AnyChannel for StreamChannel<T> {
    fn channel_name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    fn bind(&self, pump: Option<Pump>, stamps: Stamps) {
        let mut inner = self.lock();
        inner.pump = pump;
        inner.stamps = Some(stamps);
    }

    fn set_pump(&self, pump: Pump) {
        self.lock().pump = Some(pump);
    }

    fn wire(&self, forward: Arc<dyn Fn(Value) + Send + Sync>) {
        if self.to_json.is_some() {
            self.lock().forward = Some(forward);
        }
    }

    fn close_channel(&self) {
        self.close();
    }

    fn fail_channel(&self, error: &Error) {
        self.fail(copy_error(error));
    }

    fn closed(&self) -> bool {
        self.is_closed()
    }

    fn take_subscription(&self) -> Result<()> {
        let mut inner = self.lock();
        if inner.subscribed {
            return Err(Error::InvalidInput(
                "StreamChannel already has a subscriber; use .tee(n) for fan-out.".into(),
            ));
        }
        inner.subscribed = true;
        Ok(())
    }

    fn release_subscription(&self) {
        self.lock().subscribed = false;
    }

    fn front_stamp(&self) -> Option<u64> {
        self.lock().items.front().map(|(stamp, _)| *stamp)
    }

    fn pop_any(&self) -> Option<Box<dyn Any + Send>> {
        self.lock().items.pop_front().map(|(_, item)| Box::new(item) as Box<dyn Any + Send>)
    }

    fn error_copy(&self) -> Option<Error> {
        self.error()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn items_are_kept_only_for_a_reader() {
        let channel: StreamChannel<u32> = StreamChannel::new();
        channel.push(1).unwrap();
        let mut reader = channel.subscribe().unwrap();
        channel.push(2).unwrap();
        channel.close();
        assert_eq!(reader.next().await.unwrap().unwrap(), 2);
        assert!(reader.next().await.is_none());
        assert!(channel.subscribe().is_err());
    }

    #[tokio::test]
    async fn failures_end_the_reader() {
        let channel: StreamChannel<u32> = StreamChannel::new();
        let mut reader = channel.subscribe().unwrap();
        channel.push(1).unwrap();
        channel.fail(Error::Tool("boom".into()));
        assert_eq!(reader.next().await.unwrap().unwrap(), 1);
        assert!(reader.next().await.unwrap().is_err());
        assert!(reader.next().await.is_none());
        assert!(channel.push(2).is_err());
    }

    #[tokio::test]
    async fn tee_gives_every_reader_every_item() {
        let channel: StreamChannel<u32> = StreamChannel::new();
        let mut readers = channel.tee(2).unwrap();
        channel.push(1).unwrap();
        channel.push(2).unwrap();
        channel.close();
        let second = readers.pop().unwrap();
        let first = readers.pop().unwrap();
        let first: Vec<u32> = first.map(|item| item.unwrap()).collect().await;
        let second: Vec<u32> = second.map(|item| item.unwrap()).collect().await;
        assert_eq!(first, [1, 2]);
        assert_eq!(second, [1, 2]);
    }
}

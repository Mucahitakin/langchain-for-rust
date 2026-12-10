//! Run events for `stream_events` and callback handlers.
//!
//! Events are produced where the stream modes produce theirs (node starts and
//! ends, state after a step, model chunks, tool calls) and go through one
//! unbounded channel to a dispatcher that runs next to the graph run: it
//! calls the handlers in order and forwards events to `stream_events`. Nothing
//! here exists unless a run has a handler or an event stream.

use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Mutex, PoisonError};

use futures::FutureExt;
use langchain_core::callbacks::{CallbackHandler, EventData, EventFilter, EventType, StreamEvent};
use langchain_core::{Error, Result};
use serde_json::{Map, Value};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

/// Changes events before anyone sees them, such as the internal state of an
/// entrypoint into its return value.
pub(crate) type Rewrite = Arc<dyn Fn(&mut StreamEvent) + Send + Sync>;

/// Where `stream_events` gets its events.
pub(crate) type Output = (UnboundedSender<StreamEvent>, EventFilter);

enum Signal {
    Event(Box<StreamEvent>),
    /// The run ended; what is queued is still delivered.
    Close,
}

/// Shared by all traces of a run.
pub(crate) struct Hub {
    sender: UnboundedSender<Signal>,
    /// The first error of a handler that may fail the run.
    failed: Mutex<Option<Error>>,
}

impl Hub {
    /// Sets up the events of a run, unless nobody listens.
    pub fn open(
        callbacks: &[Arc<dyn CallbackHandler>],
        output: Option<Output>,
        rewrite: Option<Rewrite>,
    ) -> Option<(Arc<Self>, Dispatcher)> {
        if callbacks.is_empty() && output.is_none() {
            return None;
        }
        let (sender, receiver) = unbounded_channel();
        let hub = Arc::new(Self { sender, failed: Mutex::new(None) });
        let dispatcher = Dispatcher {
            hub: Arc::clone(&hub),
            receiver,
            callbacks: callbacks.to_vec(),
            output,
            rewrite,
        };
        Some((hub, dispatcher))
    }

    /// Lets the dispatcher finish once it has delivered what is queued.
    pub fn close(&self) {
        // The receiver only disappears together with the run.
        let _ = self.sender.send(Signal::Close);
    }

    /// Fails if a handler with `raise_error` failed.
    pub fn check(&self) -> Result<()> {
        let mut failed = self.failed.lock().unwrap_or_else(PoisonError::into_inner);
        match failed.take() {
            Some(error) => {
                // Later checks fail too.
                *failed = Some(Error::Config("a callback handler failed".into()));
                Err(error)
            }
            None => Ok(()),
        }
    }

    fn fail(&self, error: Error) {
        self.failed.lock().unwrap_or_else(PoisonError::into_inner).get_or_insert(error);
    }
}

/// Delivers events to handlers and to the event stream, in order.
pub(crate) struct Dispatcher {
    hub: Arc<Hub>,
    receiver: UnboundedReceiver<Signal>,
    callbacks: Vec<Arc<dyn CallbackHandler>>,
    output: Option<Output>,
    rewrite: Option<Rewrite>,
}

impl Dispatcher {
    /// Runs next to the run until it is closed.
    pub async fn drain(mut self) -> Result<()> {
        while let Some(signal) = self.receiver.recv().await {
            let mut event = match signal {
                Signal::Event(event) => event,
                Signal::Close => {
                    // Events queued before stay; background work cannot add more.
                    self.receiver.close();
                    continue;
                }
            };
            if let Some(rewrite) = &self.rewrite {
                rewrite(&mut event);
            }
            for handler in &self.callbacks {
                let called = AssertUnwindSafe(handler.on_event(&event)).catch_unwind().await;
                let error = match called {
                    Ok(Ok(())) => continue,
                    Ok(Err(error)) => error,
                    Err(_) => Error::Config("a callback handler panicked".into()),
                };
                if handler.raise_error() {
                    self.hub.fail(error);
                } else {
                    tracing::warn!(event = %event.event, %error, "callback handler failed");
                }
            }
            if let Some((sender, filter)) = &self.output
                && filter.matches(&event)
            {
                // Nobody reads any more once the stream is dropped.
                let _ = sender.send(*event);
            }
        }
        self.hub.check()
    }
}

/// A position in the tree of runs: the run that events of this level belong
/// to. Cloning it is cheap.
#[derive(Clone)]
pub(crate) struct Trace {
    hub: Arc<Hub>,
    /// Identifiers from the outermost run down to this one.
    path: Arc<[String]>,
    name: Arc<str>,
    tags: Arc<[String]>,
    metadata: Arc<Map<String, Value>>,
    /// Set for the internal graph of a task, whose own events are not shown.
    pub quiet: bool,
}

impl Trace {
    /// The run of a whole graph.
    pub fn root(hub: Arc<Hub>, name: &str, tags: &[String], metadata: Map<String, Value>) -> Self {
        Self {
            hub,
            path: Arc::new([run_id()]),
            name: name.into(),
            tags: tags.into(),
            metadata: Arc::new(metadata),
            quiet: false,
        }
    }

    /// A run inside this one, with more metadata.
    pub fn child<'a>(
        &self,
        name: &str,
        metadata: impl IntoIterator<Item = (&'a str, Value)>,
    ) -> Self {
        let mut path = Vec::with_capacity(self.path.len() + 1);
        path.extend(self.path.iter().cloned());
        path.push(run_id());
        let mut metadata = metadata.into_iter().peekable();
        let metadata = if metadata.peek().is_none() {
            Arc::clone(&self.metadata)
        } else {
            let mut merged = Map::clone(&self.metadata);
            merged.extend(metadata.map(|(key, value)| (key.to_owned(), value)));
            Arc::new(merged)
        };
        Self {
            hub: Arc::clone(&self.hub),
            path: path.into(),
            name: name.into(),
            tags: Arc::clone(&self.tags),
            metadata,
            quiet: false,
        }
    }

    /// The same run with more tags and metadata, which its own events carry,
    /// like the local tags and metadata of a LangChain tool.
    pub fn tagged(mut self, tags: &[String], metadata: Option<&Map<String, Value>>) -> Self {
        if !tags.is_empty() {
            let mut all = self.tags.to_vec();
            all.extend(tags.iter().filter(|tag| !self.tags.contains(tag)).cloned());
            self.tags = all.into();
        }
        if let Some(metadata) = metadata.filter(|m| !m.is_empty()) {
            let mut merged = Map::clone(&self.metadata);
            merged.extend(metadata.iter().map(|(key, value)| (key.clone(), value.clone())));
            self.metadata = Arc::new(merged);
        }
        self
    }

    /// The identifier of this run, as its events carry it.
    pub fn run_id(&self) -> &str {
        self.path.last().map_or("", String::as_str)
    }

    /// The same run, for a graph whose own events are not shown.
    pub fn quiet(&self) -> Self {
        Self { quiet: true, ..self.clone() }
    }

    /// Fails if a handler with `raise_error` failed.
    pub fn check(&self) -> Result<()> {
        self.hub.check()
    }

    /// Reports an event of this run.
    pub fn emit(&self, event: EventType, data: EventData) {
        self.emit_as(event, &self.name, data);
    }

    /// Reports an event of this run under another name.
    pub fn emit_as(&self, event: EventType, name: &str, data: EventData) {
        let (run_id, parents) = match self.path.split_last() {
            Some((run_id, parents)) => (run_id.clone(), parents.to_vec()),
            None => (String::new(), Vec::new()),
        };
        let event = StreamEvent {
            event,
            name: name.to_owned(),
            run_id,
            parent_ids: parents,
            tags: self.tags.to_vec(),
            metadata: Map::clone(&self.metadata),
            data,
        };
        // The receiver only disappears together with the run.
        let _ = self.hub.sender.send(Signal::Event(Box::new(event)));
    }
}

/// A random identifier in the format of a UUID version 4.
fn run_id() -> String {
    let bits = fastrand::u128(..) & !(0xf000 << 64) & !(0xc << 60) | (0x4000 << 64) | (0x8 << 60);
    let hex = format!("{bits:032x}");
    format!("{}-{}-{}-{}-{}", &hex[..8], &hex[8..12], &hex[12..16], &hex[16..20], &hex[20..])
}

/// The value of an event, or `null` if it is not JSON.
pub(crate) fn json(value: &impl serde::Serialize) -> Value {
    serde_json::to_value(value).unwrap_or(Value::Null)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_ids_look_like_uuids() {
        let id = run_id();
        assert_eq!(id.len(), 36);
        assert_eq!(&id[14..15], "4");
        assert!(matches!(&id[19..20], "8" | "9" | "a" | "b"), "{id}");
    }
}

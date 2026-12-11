//! The protocol events of v3 streams and what routes them, Python's
//! `langgraph.stream._mux` and `_types`.

use std::any::Any;
use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use langchain_core::{Error, Result};
use serde_json::{Map, Value};

use super::channel::{AnyChannel, Pump, Stamps, copy_error};
use super::{StreamChannel, StreamMode, StreamPart};

/// One event of a v3 stream, Python's `ProtocolEvent`:
/// `{"type": "event", "method", "params": {"namespace", "timestamp",
/// "data", "interrupts"?}, "seq"?}`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProtocolEvent {
    /// The stream mode, or the name of a channel (`custom:<name>`).
    pub method: String,
    /// Where it comes from, Python's `params.namespace`.
    pub namespace: Vec<String>,
    /// Milliseconds since the epoch.
    pub timestamp: i64,
    /// What the mode reports, as Python's v2 `StreamPart.data`.
    pub data: Value,
    /// Questions of a `values` event, Python's `params.interrupts`.
    pub interrupts: Option<Vec<Value>>,
    /// Position in the main event log of the run, from 1.
    pub seq: Option<u64>,
}

impl ProtocolEvent {
    /// Python's `convert_to_protocol_event` of a v2 stream part.
    pub fn from_part(part: StreamPart) -> Self {
        Self {
            method: part.mode.as_str().to_owned(),
            namespace: part.ns,
            timestamp: now_ms(),
            data: part.data,
            interrupts: part.interrupts,
            seq: None,
        }
    }

    /// The event as Python's dict.
    pub fn to_json(&self) -> Value {
        let mut params = Map::new();
        params.insert("namespace".into(), self.namespace.clone().into());
        params.insert("timestamp".into(), self.timestamp.into());
        params.insert("data".into(), self.data.clone());
        if let Some(interrupts) = &self.interrupts {
            params.insert("interrupts".into(), interrupts.clone().into());
        }
        let mut event = Map::new();
        event.insert("type".into(), "event".into());
        if let Some(seq) = self.seq {
            event.insert("seq".into(), seq.into());
        }
        event.insert("method".into(), self.method.clone().into());
        event.insert("params".into(), Value::Object(params));
        Value::Object(event)
    }
}

pub(crate) fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| i64::try_from(elapsed.as_millis()).unwrap_or(i64::MAX))
}

/// What a transformer shows on a run, Python's projection values: a
/// [`StreamChannel`], or any other value.
#[derive(Clone)]
pub struct Projection {
    value: Arc<dyn Any + Send + Sync>,
    channel: Option<Arc<dyn AnyChannel>>,
}

impl fmt::Debug for Projection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Projection").field("channel", &self.channel.is_some()).finish()
    }
}

impl Projection {
    /// A channel: the run closes or fails it at the end, and a named one
    /// also writes to the main event log.
    pub fn channel<T: Send + 'static>(channel: StreamChannel<T>) -> Self {
        let any: Arc<dyn AnyChannel> = Arc::new(channel.clone());
        Self { value: Arc::new(channel), channel: Some(any) }
    }

    /// Any other value.
    pub fn value<T: Any + Send + Sync>(value: T) -> Self {
        Self { value: Arc::new(value), channel: None }
    }

    /// The value, if it is a `T`; a channel is a [`StreamChannel`].
    pub fn get<T: Any>(&self) -> Option<&T> {
        self.value.downcast_ref()
    }

    pub(crate) fn any_channel(&self) -> Option<&Arc<dyn AnyChannel>> {
        self.channel.as_ref()
    }
}

/// Builds the projections of one v3 run from its events, Python's
/// `StreamTransformer`, for example to redact personal data in flight or
/// to add a projection of its own.
///
/// A run creates a fresh transformer for every graph it shows (the root and
/// each [subgraph](super::SubgraphRunStream)), from the factories of
/// [`CompileOptions::transformers`](crate::CompileOptions::transformers) and
/// those given with the call, after LangGraph's own (values, messages,
/// lifecycle, subgraphs); transformers with
/// [`before_builtins`](Self::before_builtins) go first. Each one sees every
/// event in order and may change it before the next; an event is kept in
/// the main log unless one of them drops it.
pub trait StreamTransformer: Send {
    /// Modes the transformer needs, Python's `required_stream_modes`: a
    /// run asks the graph for the union of those of all its transformers.
    fn required_stream_modes(&self) -> Vec<StreamMode> {
        Vec::new()
    }

    /// Whether it sees events before LangGraph's own transformers, Python's
    /// `before_builtins`, for example to redact what they project.
    fn before_builtins(&self) -> bool {
        false
    }

    /// Whether its projections are LangGraph's own, Python's `_native`:
    /// they show on the run directly, and its named channels write to the
    /// main log as `<name>` rather than `custom:<name>`.
    fn native(&self) -> bool {
        false
    }

    /// Its projections by name, Python's `init`.
    fn init(&mut self) -> Vec<(String, Projection)>;

    /// Called once registered, Python's `_on_register`.
    fn on_register(&mut self, mux: &MuxHandle) {
        let _ = mux;
    }

    /// How projections it makes later read more of the run, Python's
    /// `_bind_pump`.
    fn bind_pump(&mut self, pump: Pump) {
        let _ = pump;
    }

    /// Sees an event, and may change it; returns whether to keep it in the
    /// main log. An error fails the run.
    fn process(&mut self, event: &mut ProtocolEvent) -> Result<bool>;

    /// The run ended; its channels are closed after this.
    fn finalize(&mut self) -> Result<()> {
        Ok(())
    }

    /// The run failed; its channels fail after this.
    fn fail(&mut self, error: &Error) {
        let _ = error;
    }
}

/// Creates a fresh [`StreamTransformer`] for the graph at a namespace
/// (empty for the root), Python's transformer factory.
pub type StreamTransformerFactory =
    Arc<dyn Fn(&[String]) -> Box<dyn StreamTransformer> + Send + Sync>;

/// A mux as a transformer sees it when registered.
#[derive(Clone)]
pub struct MuxHandle {
    factories: Arc<Vec<StreamTransformerFactory>>,
    pump: Arc<Mutex<Option<Pump>>>,
}

impl fmt::Debug for MuxHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MuxHandle").field("factories", &self.factories.len()).finish()
    }
}

impl MuxHandle {
    /// A mux for a graph nested at `scope`, with fresh transformers from the
    /// same factories, Python's `_make_child`.
    pub(crate) fn make_child(&self, scope: Vec<String>) -> Result<SharedMux> {
        let pump = self.pump.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let child = StreamMux::new(Arc::clone(&self.factories), scope, false)?;
        if let Some(pump) = pump {
            child.lock().unwrap_or_else(PoisonError::into_inner).bind_pump(pump);
        }
        Ok(child)
    }
}

/// A mux shared by a run and the handles of its subgraphs.
pub(crate) type SharedMux = Arc<Mutex<StreamMux>>;

pub(crate) fn lock_mux(mux: &SharedMux) -> MutexGuard<'_, StreamMux> {
    mux.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Routes the events of a run through its transformers into its main log,
/// Python's `StreamMux`.
pub(crate) struct StreamMux {
    pub scope: Vec<String>,
    assign_seq: bool,
    pub events: StreamChannel<ProtocolEvent>,
    transformers: Vec<Box<dyn StreamTransformer>>,
    channels: Vec<Arc<dyn AnyChannel>>,
    seq: Arc<AtomicU64>,
    stamps: Stamps,
    pub extensions: HashMap<String, Projection>,
    pub native_keys: BTreeSet<String>,
    handle: MuxHandle,
}

impl StreamMux {
    pub fn new(
        factories: Arc<Vec<StreamTransformerFactory>>,
        scope: Vec<String>,
        assign_seq: bool,
    ) -> Result<SharedMux> {
        let stamps: Stamps = Arc::new(AtomicU64::new(0));
        let events = StreamChannel::new();
        events.bind(None, Arc::clone(&stamps));
        let handle =
            MuxHandle { factories: Arc::clone(&factories), pump: Arc::new(Mutex::new(None)) };
        let mut mux = Self {
            scope: scope.clone(),
            assign_seq,
            events,
            transformers: Vec::new(),
            channels: Vec::new(),
            seq: Arc::new(AtomicU64::new(0)),
            stamps,
            extensions: HashMap::new(),
            native_keys: BTreeSet::new(),
            handle,
        };
        let (mut first, mut rest) = (Vec::new(), Vec::new());
        for factory in factories.iter() {
            let transformer = factory(&scope);
            if transformer.before_builtins() {
                first.push(transformer);
            } else {
                rest.push(transformer);
            }
        }
        for transformer in first.into_iter().chain(rest) {
            mux.register(transformer)?;
        }
        Ok(Arc::new(Mutex::new(mux)))
    }

    /// The modes the transformers need, Python's `_collect_stream_modes`.
    pub fn stream_modes(&self) -> Vec<StreamMode> {
        let modes: BTreeSet<StreamMode> =
            self.transformers.iter().flat_map(|t| t.required_stream_modes()).collect();
        modes.into_iter().collect()
    }

    fn register(&mut self, mut transformer: Box<dyn StreamTransformer>) -> Result<()> {
        let projection = transformer.init();
        let mut conflicts: Vec<&str> = projection
            .iter()
            .map(|(key, _)| key.as_str())
            .filter(|key| self.extensions.contains_key(*key))
            .collect();
        if !conflicts.is_empty() {
            conflicts.sort_unstable();
            return Err(Error::InvalidInput(format!(
                "Transformer returned projection keys that conflict with already-registered keys: {}",
                conflicts.join(", ")
            )));
        }
        let native = transformer.native();
        for (key, value) in projection {
            if let Some(channel) = value.any_channel() {
                channel.bind(None, Arc::clone(&self.stamps));
                if let Some(name) = channel.channel_name() {
                    let method = if native { name.to_owned() } else { format!("custom:{name}") };
                    channel.wire(self.forward(method));
                }
                self.channels.push(Arc::clone(channel));
            }
            if native {
                self.native_keys.insert(key.clone());
            }
            self.extensions.insert(key, value);
        }
        transformer.on_register(&self.handle);
        self.transformers.push(transformer);
        Ok(())
    }

    /// Writes an item of a named channel to the main log, Python's
    /// `_forward`.
    fn forward(&self, method: String) -> Arc<dyn Fn(Value) + Send + Sync> {
        let (events, seq, assign) = (self.events.clone(), Arc::clone(&self.seq), self.assign_seq);
        Arc::new(move |data| {
            let event = ProtocolEvent {
                method: method.clone(),
                namespace: Vec::new(),
                timestamp: now_ms(),
                data,
                interrupts: None,
                seq: assign.then(|| seq.fetch_add(1, Ordering::SeqCst) + 1),
            };
            let _ = events.push(event);
        })
    }

    /// The pump bound to it.
    pub fn pump(&self) -> Option<Pump> {
        self.handle.pump.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    pub fn bind_pump(&mut self, pump: Pump) {
        *self.handle.pump.lock().unwrap_or_else(PoisonError::into_inner) = Some(Arc::clone(&pump));
        self.events.set_pump(Arc::clone(&pump));
        for channel in &self.channels {
            channel.set_pump(Arc::clone(&pump));
        }
        for transformer in &mut self.transformers {
            transformer.bind_pump(Arc::clone(&pump));
        }
    }

    /// Passes an event through every transformer, and keeps it unless one
    /// dropped it, Python's `push`.
    pub fn push(&mut self, mut event: ProtocolEvent) -> Result<()> {
        let mut keep = true;
        for transformer in &mut self.transformers {
            if !transformer.process(&mut event)? {
                keep = false;
            }
        }
        if keep {
            if self.assign_seq {
                event.seq = Some(self.seq.fetch_add(1, Ordering::SeqCst) + 1);
            }
            let _ = self.events.push(event);
        }
        Ok(())
    }

    /// Ends the run: finalizes the transformers, then closes the channels;
    /// the first error of a transformer is returned.
    pub fn close(&mut self) -> Result<()> {
        let mut first = None;
        for transformer in &mut self.transformers {
            if let Err(error) = transformer.finalize() {
                first.get_or_insert(error);
            }
        }
        for channel in &self.channels {
            if !channel.closed() {
                channel.close_channel();
            }
        }
        self.events.close();
        first.map_or(Ok(()), Err)
    }

    /// Fails the run, Python's `fail`.
    pub fn fail(&mut self, error: &Error) {
        for transformer in &mut self.transformers {
            transformer.fail(error);
        }
        for channel in &self.channels {
            if !channel.closed() {
                channel.fail_channel(error);
            }
        }
        if !self.events.is_closed() {
            self.events.fail(copy_error(error));
        }
    }
}

//! Channels: where a graph keeps its state between steps, Python
//! `langgraph.channels`.
//!
//! Every key of a graph's state is a channel. At the end of each step the
//! values written to a channel in that step are handed to it together, and
//! the channel decides what they become: [`LastValue`] keeps one value and
//! refuses two in the same step, [`BinaryOperatorAggregate`] folds them into
//! its value with a reducer, [`Topic`] collects them, and so on. Values are
//! JSON, as the values of Python's channels are whatever the nodes wrote.
//!
//! A channel may be empty, Python's `EmptyChannelError`: [`Channel::get`]
//! returns `None` then. [`Channel::checkpoint`] is what a checkpoint saves of
//! it, `None` for nothing (Python's `MISSING`), and
//! [`Channel::from_checkpoint`] makes a channel of the same kind from that.

use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;

use langchain_core::Result;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::errors::{ErrorCode, invalid_update, invalid_update_with};

/// A channel. Python `BaseChannel`.
pub trait Channel: Send + Sync + fmt::Debug {
    /// The state key this channel holds, used in error messages.
    fn key(&self) -> &str;

    /// Sets the key, as a graph does when it creates the channel of a key.
    fn set_key(&mut self, key: &str);

    /// The current value; `None` while the channel is empty.
    fn get(&self) -> Option<Value>;

    /// Whether the channel has a value.
    fn is_available(&self) -> bool {
        self.get().is_some()
    }

    /// Takes the values written in one step, in a fixed order; called at the
    /// end of each step with no values for the channels nobody wrote to.
    /// Returns whether the channel changed; fails with
    /// [`Error::InvalidUpdate`](langchain_core::Error::InvalidUpdate) for
    /// values it cannot take together.
    fn update(&mut self, values: Vec<Value>) -> Result<bool>;

    /// Told that a node subscribed to this channel ran. Returns whether the
    /// channel changed.
    fn consume(&mut self) -> bool {
        false
    }

    /// Told that the run is about to finish. Returns whether the channel
    /// changed, which keeps the run going.
    fn finish(&mut self) -> bool {
        false
    }

    /// What a checkpoint saves: by default the value; `None` for nothing.
    fn checkpoint(&self) -> Option<Value> {
        self.get()
    }

    /// The whole value in its saved form: [`checkpoint`](Self::checkpoint),
    /// except for a [`DeltaChannel`], whose saved form is a
    /// [`snapshot`](DeltaChannel::snapshot). The loop compares it between
    /// steps to tell which channels changed, and stores it for a delta
    /// channel only at the steps where it snapshots, as Python does.
    fn saved(&self) -> Option<Value> {
        self.checkpoint()
    }

    /// For a [`DeltaChannel`], how many updates pass between snapshots of
    /// its value; `None` for other channels.
    fn snapshot_frequency(&self) -> Option<usize> {
        None
    }

    /// Whether a value missing from a checkpoint that has a version for the
    /// channel is rebuilt from the writes saved on earlier checkpoints,
    /// Python's `_delta_channels_to_replay`: a [`DeltaChannel`], and a
    /// [`BinaryOperatorAggregate`] whose key was a delta channel before.
    fn replays_writes(&self) -> bool {
        false
    }

    /// A channel of the same kind holding `seed` (what the nearest earlier
    /// checkpoint stored, `None` for nothing) with `writes` applied, oldest
    /// first. Python's `_replay`: by default one update per write, as the
    /// writes span many steps.
    fn replay(&self, seed: Option<Value>, writes: Vec<Value>) -> Result<Box<dyn Channel>> {
        let mut channel = self.from_checkpoint(seed)?;
        for write in writes {
            channel.update(vec![write])?;
        }
        Ok(channel)
    }

    /// A channel of the same kind and key, holding what a checkpoint saved.
    /// Python's name, a method of the channel that serves as the spec.
    #[allow(clippy::wrong_self_convention)]
    fn from_checkpoint(&self, checkpoint: Option<Value>) -> Result<Box<dyn Channel>>;

    /// An identical channel.
    fn copy(&self) -> Box<dyn Channel>;

    /// Whether checkpoints leave this channel out, as `UntrackedValue`.
    fn is_untracked(&self) -> bool {
        false
    }

    /// Whether the channel is bookkeeping of the run kept with the state,
    /// which Python's graphs do not have: an [untracked](Self::is_untracked)
    /// channel that, unlike Python's `UntrackedValue`, gets no version and is
    /// left out of streamed updates, so that checkpoints and streams look as
    /// they would without it.
    fn is_hidden(&self) -> bool {
        false
    }
}

impl Clone for Box<dyn Channel> {
    fn clone(&self) -> Self {
        self.copy()
    }
}

/// Python's `_get_overwrite`: the value of `{"__overwrite__": value}` (how
/// [`Change::Overwrite`](crate::Change::Overwrite) and Python's `Overwrite`
/// travel as JSON) or of `{"type": "__overwrite__", "value": value}`.
pub fn overwrite_value(value: &Value) -> Option<&Value> {
    let Value::Object(map) = value else { return None };
    if map.len() == 1
        && let Some(inner) = map.get(OVERWRITE)
    {
        return Some(inner);
    }
    match (map.get("type"), map.get("value")) {
        (Some(Value::String(kind)), Some(inner)) if kind == OVERWRITE => Some(inner),
        _ => None,
    }
}

/// Python's `OVERWRITE` key.
pub const OVERWRITE: &str = "__overwrite__";

fn concurrent_overwrite() -> langchain_core::Error {
    invalid_update_with(
        "Can receive only one Overwrite value per super-step.",
        ErrorCode::InvalidConcurrentGraphUpdate,
    )
}

macro_rules! keyed {
    () => {
        fn key(&self) -> &str {
            &self.key
        }

        fn set_key(&mut self, key: &str) {
            key.clone_into(&mut self.key);
        }

        fn copy(&self) -> Box<dyn Channel> {
            Box::new(self.clone())
        }
    };
}

/// Keeps the last value; takes at most one value per step. Python
/// `LastValue`, the channel of every state key without a reducer.
#[derive(Debug, Clone, Default)]
pub struct LastValue {
    key: String,
    value: Option<Value>,
}

impl LastValue {
    /// An empty channel.
    pub fn new() -> Self {
        Self::default()
    }
}

impl Channel for LastValue {
    keyed!();

    fn get(&self) -> Option<Value> {
        self.value.clone()
    }

    fn update(&mut self, mut values: Vec<Value>) -> Result<bool> {
        match values.len() {
            0 => Ok(false),
            1 => {
                self.value = values.pop();
                Ok(true)
            }
            _ => Err(invalid_update_with(
                &format!(
                    "At key '{}': Can receive only one value per step. Use an Annotated key \
                     to handle multiple values.",
                    self.key
                ),
                ErrorCode::InvalidConcurrentGraphUpdate,
            )),
        }
    }

    fn from_checkpoint(&self, checkpoint: Option<Value>) -> Result<Box<dyn Channel>> {
        Ok(Box::new(Self { key: self.key.clone(), value: checkpoint }))
    }
}

/// Keeps the last value, but shows it only after the run would finish, and
/// clears it once a subscriber ran. Python `LastValueAfterFinish`, the
/// channel of a deferred node.
#[derive(Debug, Clone, Default)]
pub struct LastValueAfterFinish {
    key: String,
    value: Option<Value>,
    finished: bool,
}

impl LastValueAfterFinish {
    /// An empty channel.
    pub fn new() -> Self {
        Self::default()
    }
}

impl Channel for LastValueAfterFinish {
    keyed!();

    fn get(&self) -> Option<Value> {
        self.value.clone().filter(|_| self.finished)
    }

    fn update(&mut self, mut values: Vec<Value>) -> Result<bool> {
        if values.is_empty() {
            return Ok(false);
        }
        self.finished = false;
        self.value = values.pop();
        Ok(true)
    }

    fn consume(&mut self) -> bool {
        if self.finished {
            self.finished = false;
            self.value = None;
            return true;
        }
        false
    }

    fn finish(&mut self) -> bool {
        if !self.finished && self.value.is_some() {
            self.finished = true;
            return true;
        }
        false
    }

    /// `[value, finished]`, Python's tuple.
    fn checkpoint(&self) -> Option<Value> {
        let value = self.value.clone()?;
        Some(Value::Array(vec![value, Value::Bool(self.finished)]))
    }

    fn from_checkpoint(&self, checkpoint: Option<Value>) -> Result<Box<dyn Channel>> {
        let mut channel = Self { key: self.key.clone(), ..Self::default() };
        if let Some(checkpoint) = checkpoint {
            let (value, finished): (Value, bool) = decode(&self.key, checkpoint)?;
            channel.value = Some(value);
            channel.finished = finished;
        }
        Ok(Box::new(channel))
    }
}

/// Keeps the last value and assumes that values written in the same step
/// are equal; clears after a step without writes. Python `AnyValue`.
#[derive(Debug, Clone, Default)]
pub struct AnyValue {
    key: String,
    value: Option<Value>,
}

impl AnyValue {
    /// An empty channel.
    pub fn new() -> Self {
        Self::default()
    }
}

impl Channel for AnyValue {
    keyed!();

    fn get(&self) -> Option<Value> {
        self.value.clone()
    }

    fn update(&mut self, mut values: Vec<Value>) -> Result<bool> {
        if values.is_empty() {
            return Ok(self.value.take().is_some());
        }
        self.value = values.pop();
        Ok(true)
    }

    fn from_checkpoint(&self, checkpoint: Option<Value>) -> Result<Box<dyn Channel>> {
        Ok(Box::new(Self { key: self.key.clone(), value: checkpoint }))
    }
}

/// Keeps the value written in the step just before, and clears after a
/// step without writes. Python `EphemeralValue`; with `guard`, two values
/// in one step are an error.
#[derive(Debug, Clone)]
pub struct EphemeralValue {
    key: String,
    value: Option<Value>,
    guard: bool,
}

impl Default for EphemeralValue {
    fn default() -> Self {
        Self::new()
    }
}

impl EphemeralValue {
    /// An empty channel that takes one value per step, Python's default
    /// `guard=True`.
    pub fn new() -> Self {
        Self::with_guard(true)
    }

    /// An empty channel; without `guard` it keeps the last of several values.
    pub fn with_guard(guard: bool) -> Self {
        Self { key: String::new(), value: None, guard }
    }
}

impl Channel for EphemeralValue {
    keyed!();

    fn get(&self) -> Option<Value> {
        self.value.clone()
    }

    fn update(&mut self, mut values: Vec<Value>) -> Result<bool> {
        if values.is_empty() {
            return Ok(self.value.take().is_some());
        }
        if values.len() != 1 && self.guard {
            return Err(invalid_update(format!(
                "At key '{}': EphemeralValue(guard=True) can receive only one value per step. \
                 Use guard=False if you want to store any one of multiple values.",
                self.key
            )));
        }
        self.value = values.pop();
        Ok(true)
    }

    fn from_checkpoint(&self, checkpoint: Option<Value>) -> Result<Box<dyn Channel>> {
        Ok(Box::new(Self { key: self.key.clone(), value: checkpoint, guard: self.guard }))
    }
}

/// Keeps the last value and is never saved. Python `UntrackedValue`; with
/// `guard`, two values in one step are an error.
#[derive(Debug, Clone)]
pub struct UntrackedValue {
    key: String,
    value: Option<Value>,
    guard: bool,
}

impl Default for UntrackedValue {
    fn default() -> Self {
        Self::new()
    }
}

impl UntrackedValue {
    /// An empty channel that takes one value per step, Python's default
    /// `guard=True`.
    pub fn new() -> Self {
        Self::with_guard(true)
    }

    /// An empty channel; without `guard` it keeps the last of several values.
    pub fn with_guard(guard: bool) -> Self {
        Self { key: String::new(), value: None, guard }
    }
}

impl Channel for UntrackedValue {
    keyed!();

    fn get(&self) -> Option<Value> {
        self.value.clone()
    }

    fn update(&mut self, mut values: Vec<Value>) -> Result<bool> {
        if values.is_empty() {
            return Ok(false);
        }
        if values.len() != 1 && self.guard {
            return Err(invalid_update(format!(
                "At key '{}': UntrackedValue(guard=True) can receive only one value per step. \
                 Use guard=False if you want to store any one of multiple values.",
                self.key
            )));
        }
        self.value = values.pop();
        Ok(true)
    }

    fn checkpoint(&self) -> Option<Value> {
        None
    }

    fn from_checkpoint(&self, _checkpoint: Option<Value>) -> Result<Box<dyn Channel>> {
        Ok(Box::new(Self { key: self.key.clone(), value: None, guard: self.guard }))
    }

    fn is_untracked(&self) -> bool {
        true
    }
}

/// A reducer of [`BinaryOperatorAggregate`]: the current value and a new
/// one give the next value.
pub type BinaryOperator = Arc<dyn Fn(Value, Value) -> Result<Value> + Send + Sync>;

/// Folds each value written into the current one with a reducer. Python
/// `BinaryOperatorAggregate`, the channel of `Annotated[T, reducer]`.
///
/// It starts with the initial value, Python's `typ()` (an empty list for a
/// list, and so on), or empty, when the first value written becomes the
/// value. An overwrite (see [`overwrite_value`]) replaces the value instead
/// of being reduced, and the values after it in the same step are dropped;
/// two overwrites in one step are an error.
#[derive(Clone)]
pub struct BinaryOperatorAggregate {
    key: String,
    value: Option<Value>,
    initial: Option<Value>,
    operator: BinaryOperator,
}

impl fmt::Debug for BinaryOperatorAggregate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BinaryOperatorAggregate")
            .field("key", &self.key)
            .field("value", &self.value)
            .finish_non_exhaustive()
    }
}

impl BinaryOperatorAggregate {
    /// A channel reducing JSON values with `operator`, empty until written,
    /// as Python's for a type that cannot be built without arguments.
    pub fn new(operator: impl Fn(Value, Value) -> Result<Value> + Send + Sync + 'static) -> Self {
        Self { key: String::new(), value: None, initial: None, operator: Arc::new(operator) }
    }

    /// Starts with `initial`, Python's `typ()`.
    #[must_use]
    pub fn with_initial(mut self, initial: Value) -> Self {
        self.value = Some(initial.clone());
        self.initial = Some(initial);
        self
    }

    /// A channel of values of `T` reduced with `operator`, starting with
    /// `T::default()`, Python's `Annotated[T, operator]`.
    pub fn typed<T>(operator: impl Fn(T, T) -> T + Send + Sync + 'static) -> Result<Self>
    where
        T: Default + Serialize + DeserializeOwned + 'static,
    {
        let initial = to_value(&T::default())?;
        let channel = Self::new(move |current, value| {
            let current: T = from_value(current)?;
            let value: T = from_value(value)?;
            to_value(&operator(current, value))
        });
        Ok(channel.with_initial(initial))
    }
}

impl Channel for BinaryOperatorAggregate {
    keyed!();

    fn get(&self) -> Option<Value> {
        self.value.clone()
    }

    fn update(&mut self, values: Vec<Value>) -> Result<bool> {
        if values.is_empty() {
            return Ok(false);
        }
        let mut values = values.into_iter();
        if self.value.is_none() {
            self.value = values.next();
        }
        let mut seen_overwrite = false;
        for value in values {
            if let Some(overwrite) = overwrite_value(&value) {
                if seen_overwrite {
                    return Err(concurrent_overwrite());
                }
                self.value = Some(overwrite.clone());
                seen_overwrite = true;
                continue;
            }
            if !seen_overwrite {
                let current = self.value.take().unwrap_or(Value::Null);
                self.value = Some((self.operator)(current, value)?);
            }
        }
        Ok(true)
    }

    fn from_checkpoint(&self, checkpoint: Option<Value>) -> Result<Box<dyn Channel>> {
        let mut channel = self.clone();
        // A thread written while this key was a `DeltaChannel` keeps snapshots.
        let checkpoint = checkpoint.map(|value| match DeltaChannel::snapshot_value(&value) {
            Some(inner) => inner.clone(),
            None => value,
        });
        channel.value = checkpoint.or_else(|| self.initial.clone());
        Ok(Box::new(channel))
    }

    fn replays_writes(&self) -> bool {
        true
    }
}

/// A publish-subscribe topic. Python `Topic`: values written in a step are
/// collected (a list written counts as its items); without `accumulate` the
/// topic is emptied at the start of each step's update.
#[derive(Debug, Clone, Default)]
pub struct Topic {
    key: String,
    values: Vec<Value>,
    accumulate: bool,
}

impl Topic {
    /// A topic that keeps only the values of the last step.
    pub fn new() -> Self {
        Self::default()
    }

    /// A topic that keeps values across steps.
    pub fn accumulating() -> Self {
        Self { accumulate: true, ..Self::default() }
    }
}

impl Channel for Topic {
    keyed!();

    fn get(&self) -> Option<Value> {
        (!self.values.is_empty()).then(|| Value::Array(self.values.clone()))
    }

    fn update(&mut self, values: Vec<Value>) -> Result<bool> {
        let mut updated = false;
        if !self.accumulate {
            updated = !self.values.is_empty();
            self.values.clear();
        }
        let mut flat = Vec::new();
        for value in values {
            match value {
                Value::Array(items) => flat.extend(items),
                value => flat.push(value),
            }
        }
        if !flat.is_empty() {
            updated = true;
            self.values.extend(flat);
        }
        Ok(updated)
    }

    fn checkpoint(&self) -> Option<Value> {
        Some(Value::Array(self.values.clone()))
    }

    fn from_checkpoint(&self, checkpoint: Option<Value>) -> Result<Box<dyn Channel>> {
        let mut channel = Self { key: self.key.clone(), values: Vec::new(), ..*self };
        match checkpoint {
            Some(Value::Array(values)) => channel.values = values,
            Some(Value::Null) | None => {}
            Some(other) => channel.values = decode(&self.key, other)?,
        }
        Ok(Box::new(channel))
    }
}

/// Waits until each of a set of names was written, then is available (with
/// no value, Python's `None`) until a subscriber ran. Python
/// `NamedBarrierValue`, the channel of an edge that waits for several nodes.
#[derive(Debug, Clone, Default)]
pub struct NamedBarrierValue {
    key: String,
    names: BTreeSet<String>,
    seen: BTreeSet<String>,
}

impl NamedBarrierValue {
    /// A barrier waiting for `names`.
    pub fn new<S: Into<String>>(names: impl IntoIterator<Item = S>) -> Self {
        Self { names: names.into_iter().map(Into::into).collect(), ..Self::default() }
    }
}

fn barrier_update(
    key: &str,
    names: &BTreeSet<String>,
    seen: &mut BTreeSet<String>,
    values: Vec<Value>,
) -> Result<bool> {
    let mut updated = false;
    for value in values {
        match value.as_str().filter(|name| names.contains(*name)) {
            Some(name) => updated |= seen.insert(name.to_owned()),
            None => {
                return Err(invalid_update(format!(
                    "At key '{key}': Value {} not in {}",
                    python_str(&value),
                    python_set(names)
                )));
            }
        }
    }
    Ok(updated)
}

impl Channel for NamedBarrierValue {
    keyed!();

    fn get(&self) -> Option<Value> {
        (self.seen == self.names).then_some(Value::Null)
    }

    fn update(&mut self, values: Vec<Value>) -> Result<bool> {
        barrier_update(&self.key, &self.names, &mut self.seen, values)
    }

    fn consume(&mut self) -> bool {
        if self.seen == self.names {
            self.seen.clear();
            return true;
        }
        false
    }

    /// The names seen, Python's set.
    fn checkpoint(&self) -> Option<Value> {
        Some(Value::Array(self.seen.iter().cloned().map(Value::String).collect()))
    }

    fn from_checkpoint(&self, checkpoint: Option<Value>) -> Result<Box<dyn Channel>> {
        let mut channel = Self { seen: BTreeSet::new(), ..self.clone() };
        if let Some(checkpoint) = checkpoint.filter(|value| !value.is_null()) {
            channel.seen = decode(&self.key, checkpoint)?;
        }
        Ok(Box::new(channel))
    }
}

/// Like [`NamedBarrierValue`], available only after the run would finish.
/// Python `NamedBarrierValueAfterFinish`, the channel of an edge that waits
/// for several nodes into a deferred node.
#[derive(Debug, Clone, Default)]
pub struct NamedBarrierValueAfterFinish {
    key: String,
    names: BTreeSet<String>,
    seen: BTreeSet<String>,
    finished: bool,
}

impl NamedBarrierValueAfterFinish {
    /// A barrier waiting for `names`.
    pub fn new<S: Into<String>>(names: impl IntoIterator<Item = S>) -> Self {
        Self { names: names.into_iter().map(Into::into).collect(), ..Self::default() }
    }
}

impl Channel for NamedBarrierValueAfterFinish {
    keyed!();

    fn get(&self) -> Option<Value> {
        (self.finished && self.seen == self.names).then_some(Value::Null)
    }

    fn update(&mut self, values: Vec<Value>) -> Result<bool> {
        barrier_update(&self.key, &self.names, &mut self.seen, values)
    }

    fn consume(&mut self) -> bool {
        if self.finished && self.seen == self.names {
            self.finished = false;
            self.seen.clear();
            return true;
        }
        false
    }

    fn finish(&mut self) -> bool {
        if !self.finished && self.seen == self.names {
            self.finished = true;
            return true;
        }
        false
    }

    /// `[names seen, finished]`, Python's tuple.
    fn checkpoint(&self) -> Option<Value> {
        let seen = Value::Array(self.seen.iter().cloned().map(Value::String).collect());
        Some(Value::Array(vec![seen, Value::Bool(self.finished)]))
    }

    fn from_checkpoint(&self, checkpoint: Option<Value>) -> Result<Box<dyn Channel>> {
        let mut channel = Self { seen: BTreeSet::new(), finished: false, ..self.clone() };
        if let Some(checkpoint) = checkpoint.filter(|value| !value.is_null()) {
            (channel.seen, channel.finished) = decode(&self.key, checkpoint)?;
        }
        Ok(Box::new(channel))
    }
}

/// A reducer of [`DeltaChannel`]: the current value and the values written
/// in one step give the next value.
pub type DeltaReducer = Arc<dyn Fn(Value, Vec<Value>) -> Result<Value> + Send + Sync>;

/// Python `DeltaChannel` (beta there): a reducer that takes all values of a
/// step in one call, `reducer(state, [write1, write2, ...])`, and must give
/// the same result however the writes are batched.
///
/// Checkpoints store its whole value, [`snapshot`](Self::snapshot)
/// (`{"__delta_snapshot__": value}`), only every `snapshot_frequency`
/// updates (or after 5000 steps without one, Python's
/// `LANGGRAPH_DELTA_MAX_SUPERSTEPS_SINCE_SNAPSHOT`), and in a few cases
/// where the writes saved since could not rebuild it: the step an
/// overwrite was written, the first checkpoint of a fork, and so on. Other
/// checkpoints leave it out, and loading one rebuilds the value from the
/// nearest snapshot and the writes saved on the checkpoints since
/// ([`CheckpointSaver::get_delta_channel_history`](langgraph_checkpoint::CheckpointSaver::get_delta_channel_history),
/// [`replay_writes`](Self::replay_writes)). Checkpoint metadata counts the
/// updates and steps since each delta channel's last snapshot under
/// `counters_since_delta_snapshot`, as `[updates, steps]`.
#[derive(Clone)]
pub struct DeltaChannel {
    key: String,
    value: Option<Value>,
    empty: Value,
    reducer: DeltaReducer,
    snapshot_frequency: usize,
}

impl fmt::Debug for DeltaChannel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeltaChannel")
            .field("key", &self.key)
            .field("value", &self.value)
            .field("snapshot_frequency", &self.snapshot_frequency)
            .finish_non_exhaustive()
    }
}

/// Key of a [`DeltaChannel`] snapshot.
const DELTA_SNAPSHOT: &str = "__delta_snapshot__";

impl DeltaChannel {
    /// A channel with `reducer`, whose value starts as `empty`, Python's
    /// `typ()` (an empty list for `list`, the default), with Python's default
    /// `snapshot_frequency` of 100.
    pub fn new(
        reducer: impl Fn(Value, Vec<Value>) -> Result<Value> + Send + Sync + 'static,
        empty: Value,
    ) -> Self {
        Self {
            key: String::new(),
            value: None,
            empty,
            reducer: Arc::new(reducer),
            snapshot_frequency: 100,
        }
    }

    /// Saves the whole value every `frequency` updates. Fails for `0`, as
    /// Python's `ValueError`.
    pub fn with_snapshot_frequency(mut self, frequency: usize) -> Result<Self> {
        if frequency == 0 {
            return Err(langchain_core::Error::Value(format!(
                "snapshot_frequency must be a positive int, got {frequency}"
            )));
        }
        self.snapshot_frequency = frequency;
        Ok(self)
    }

    /// How many updates pass between saves of the whole value.
    pub fn snapshot_frequency(&self) -> usize {
        self.snapshot_frequency
    }

    /// The saved form of the whole value, Python's `_DeltaSnapshot`.
    pub fn snapshot(&self) -> Option<Value> {
        let value = self.value.clone()?;
        Some(Value::Object(serde_json::Map::from_iter([(DELTA_SNAPSHOT.to_owned(), value)])))
    }

    /// The value inside a saved snapshot.
    pub fn snapshot_value(saved: &Value) -> Option<&Value> {
        match saved {
            Value::Object(map) if map.len() == 1 => map.get(DELTA_SNAPSHOT),
            _ => None,
        }
    }

    /// The value a saved form gives: nothing (or `null`) the empty value, a
    /// snapshot its value, anything else itself.
    fn restored(&self, checkpoint: Option<Value>) -> Value {
        match checkpoint {
            None | Some(Value::Null) => self.empty.clone(),
            Some(saved) => match Self::snapshot_value(&saved) {
                Some(inner) => inner.clone(),
                None => saved,
            },
        }
    }

    /// Python `replay_writes`: applies writes saved since the last snapshot,
    /// oldest first, in one call of the reducer. The last overwrite among
    /// them becomes the base, and only the writes after it are reduced.
    pub fn replay_writes(&mut self, writes: Vec<Value>) -> Result<()> {
        if writes.is_empty() {
            return Ok(());
        }
        let mut base = self.value.clone().unwrap_or_else(|| self.empty.clone());
        let mut start = 0;
        for (index, value) in writes.iter().enumerate() {
            if let Some(overwrite) = overwrite_value(value) {
                base = if overwrite.is_null() { self.empty.clone() } else { overwrite.clone() };
                start = index + 1;
            }
        }
        let remaining: Vec<Value> = writes.into_iter().skip(start).collect();
        self.value =
            Some(if remaining.is_empty() { base } else { (self.reducer)(base, remaining)? });
        Ok(())
    }
}

impl Channel for DeltaChannel {
    keyed!();

    fn get(&self) -> Option<Value> {
        self.value.clone()
    }

    fn update(&mut self, values: Vec<Value>) -> Result<bool> {
        if values.is_empty() {
            return Ok(false);
        }
        let mut overwrite = None;
        for value in &values {
            if let Some(inner) = overwrite_value(value) {
                if overwrite.is_some() {
                    return Err(concurrent_overwrite());
                }
                overwrite = Some(inner.clone());
            }
        }
        if let Some(overwrite) = overwrite {
            self.value = Some(if overwrite.is_null() { self.empty.clone() } else { overwrite });
            return Ok(true);
        }
        let base = self.value.take().unwrap_or_else(|| self.empty.clone());
        self.value = Some((self.reducer)(base, values)?);
        Ok(true)
    }

    /// Always nothing, as in Python: the loop that saves checkpoints decides
    /// when to save a [`snapshot`](DeltaChannel::snapshot).
    fn checkpoint(&self) -> Option<Value> {
        None
    }

    fn saved(&self) -> Option<Value> {
        self.snapshot()
    }

    fn snapshot_frequency(&self) -> Option<usize> {
        Some(self.snapshot_frequency)
    }

    fn replays_writes(&self) -> bool {
        true
    }

    /// Python's `from_checkpoint(seed)` and `replay_writes(writes)`: all
    /// writes in one call of the reducer.
    fn replay(&self, seed: Option<Value>, writes: Vec<Value>) -> Result<Box<dyn Channel>> {
        let mut channel = self.clone();
        channel.value = Some(self.restored(seed));
        channel.replay_writes(writes)?;
        Ok(Box::new(channel))
    }

    /// Nothing (or `null`) starts from the empty value, a snapshot restores
    /// its value, and any other value (saved by a
    /// [`BinaryOperatorAggregate`] before) is taken as it is.
    fn from_checkpoint(&self, checkpoint: Option<Value>) -> Result<Box<dyn Channel>> {
        let mut channel = self.clone();
        channel.value = Some(self.restored(checkpoint));
        Ok(Box::new(channel))
    }
}

fn decode<T: DeserializeOwned>(key: &str, value: Value) -> Result<T> {
    langchain_core::utils::python::from_value(value).map_err(|e| {
        langchain_core::Error::Parse(format!("saved channel `{key}` is not readable: {e}"))
    })
}

fn to_value<T: Serialize>(value: &T) -> Result<Value> {
    langchain_core::utils::python::to_value(value)
        .map_err(|e| langchain_core::Error::InvalidInput(e.to_string()))
}

fn from_value<T: DeserializeOwned>(value: Value) -> Result<T> {
    langchain_core::utils::python::from_value(value)
        .map_err(|e| langchain_core::Error::InvalidInput(e.to_string()))
}

/// Python's `str()` of a value: strings without quotes.
fn python_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => crate::channels::python_repr(other),
    }
}

/// Python's `repr()` of a JSON value.
pub(crate) fn python_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => format!("'{text}'"),
        Value::Array(items) => {
            format!("[{}]", items.iter().map(python_repr).collect::<Vec<_>>().join(", "))
        }
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(key, value)| format!("'{key}': {}", python_repr(value)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Python's `repr()` of a set of strings, in sorted order.
fn python_set(names: &BTreeSet<String>) -> String {
    if names.is_empty() {
        return "set()".into();
    }
    format!("{{{}}}", names.iter().map(|name| format!("'{name}'")).collect::<Vec<_>>().join(", "))
}

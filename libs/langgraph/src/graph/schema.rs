//! The channels of a state's keys, Python's `Annotated` state schemas.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use langchain_core::{Error, Result};
use serde::Serialize;
use serde::de::{self, DeserializeOwned, Visitor};
use serde_json::{Map, Value};

use super::State;
use crate::channels::{BinaryOperatorAggregate, Channel, LastValue, python_repr};
use crate::errors::{ErrorCode, invalid_update_with};

/// A value a graph computes for each task instead of storing it. Python's
/// managed values, declared as `Annotated` keys of a state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ManagedValue {
    /// `true` in the last step the run may take, Python `IsLastStep`.
    IsLastStep,
    /// Steps the run may still take, counting the current one, Python
    /// `RemainingSteps`.
    RemainingSteps,
}

impl ManagedValue {
    /// The value for a task with `remaining` steps left.
    pub(crate) fn value(self, remaining: usize) -> Value {
        match self {
            Self::IsLastStep => Value::Bool(remaining == 1),
            Self::RemainingSteps => Value::from(remaining),
        }
    }
}

#[derive(Debug, Clone)]
enum Key {
    Channel(Box<dyn Channel>),
    Managed(ManagedValue),
}

/// How the keys of a state take updates: the channel of each key, like the
/// annotations of a Python state schema. Return it from
/// [`State::schema`].
///
/// Keys of the state not declared here get a [`LastValue`] channel, as
/// unannotated keys do in Python: one value per step, and two values in the
/// same step fail the run with Python's `InvalidUpdateError`
/// (`INVALID_CONCURRENT_GRAPH_UPDATE`).
///
/// ```
/// use langgraph::channels::Topic;
/// use langgraph::{ManagedValue, State, StateSchema};
/// # use serde::{Deserialize, Serialize};
/// #[derive(Clone, Default, Serialize, Deserialize)]
/// struct Research {
///     topic: String,
///     notes: Vec<String>,
///     sources: Vec<String>,
///     remaining_steps: usize,
/// }
///
/// #[derive(Default, Serialize, Deserialize)]
/// struct ResearchUpdate {
///     #[serde(skip_serializing_if = "Option::is_none")]
///     topic: Option<String>,
///     #[serde(skip_serializing_if = "Option::is_none")]
///     notes: Option<Vec<String>>,
///     #[serde(skip_serializing_if = "Option::is_none")]
///     sources: Option<Vec<String>>,
/// }
///
/// impl State for Research {
///     type Update = ResearchUpdate;
///
///     fn schema() -> Option<StateSchema> {
///         Some(
///             StateSchema::new()
///                 // Python: `notes: Annotated[list[str], operator.add]`
///                 .reducer("notes", |mut a: Vec<String>, b: Vec<String>| {
///                     a.extend(b);
///                     a
///                 })
///                 .channel("sources", Topic::accumulating())
///                 .managed("remaining_steps", ManagedValue::RemainingSteps),
///         )
///     }
/// }
/// ```
///
/// An update is read as a JSON object: each key it has is a write to that
/// key, so leave out the keys a node does not write (e.g. with
/// `#[serde(skip_serializing_if = "Option::is_none")]`); `null` is a write of
/// `null`, as `None` in Python. Keys that are not keys of the state, and
/// managed values, are ignored, as in Python.
#[derive(Clone, Default)]
pub struct StateSchema {
    keys: Vec<(String, Key)>,
    fallback: Option<Fallback>,
    problem: Option<String>,
}

/// Makes the channel of a key the schema does not declare, see
/// [`StateSchema::fallback`].
pub type Fallback = Arc<dyn Fn(&str) -> Option<Box<dyn Channel>> + Send + Sync>;

impl fmt::Debug for StateSchema {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StateSchema")
            .field("keys", &self.keys)
            .field("fallback", &self.fallback.is_some())
            .field("problem", &self.problem)
            .finish()
    }
}

impl StateSchema {
    /// No declared keys: every key is a [`LastValue`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Gives `key` this channel, Python's `Annotated[T, channel]`.
    #[must_use]
    pub fn channel(mut self, key: impl Into<String>, mut channel: impl Channel + 'static) -> Self {
        let key = key.into();
        channel.set_key(&key);
        self.declare(key, Key::Channel(Box::new(channel)));
        self
    }

    /// Reduces the values written to `key` with `reducer`, starting with
    /// `T::default()`: Python's `Annotated[T, reducer]`, a
    /// [`BinaryOperatorAggregate`]. An overwrite
    /// ([`Change::Overwrite`](crate::Change::Overwrite)) replaces the value.
    #[must_use]
    pub fn reducer<T>(
        self,
        key: impl Into<String>,
        reducer: impl Fn(T, T) -> T + Send + Sync + 'static,
    ) -> Self
    where
        T: Default + Serialize + DeserializeOwned + 'static,
    {
        let key = key.into();
        match BinaryOperatorAggregate::typed(reducer) {
            Ok(channel) => self.channel(key, channel),
            Err(error) => {
                let mut schema = self;
                schema.problem.get_or_insert(format!("the reducer of `{key}`: {error}"));
                schema
            }
        }
    }

    /// Computes `key` for each task instead of storing it, Python's
    /// `Annotated[int, RemainingSteps]` and `Annotated[bool, IsLastStep]`.
    /// Nodes and routes read it in their state; writes to it are ignored,
    /// and it is never saved.
    #[must_use]
    pub fn managed(mut self, key: impl Into<String>, value: ManagedValue) -> Self {
        self.declare(key.into(), Key::Managed(value));
        self
    }

    /// Gives keys that are neither declared nor keys of the state the
    /// channel `make` returns for them, made when the key is first written
    /// or found in a checkpoint; `None` drops the writes, as Python drops
    /// writes to keys that are not channels (the default). For states whose
    /// keys are not all known when the schema is made.
    #[must_use]
    pub fn fallback(
        mut self,
        make: impl Fn(&str) -> Option<Box<dyn Channel>> + Send + Sync + 'static,
    ) -> Self {
        self.fallback = Some(Arc::new(make));
        self
    }

    /// The keys this schema declares.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.keys.iter().map(|(key, _)| key.as_str())
    }

    /// This schema with the keys of `other` laid over it: keys both declare
    /// take the channel of `other`, as does the [`fallback`](Self::fallback)
    /// if `other` has one.
    #[must_use]
    pub fn extended(mut self, other: &Self) -> Self {
        for (key, spec) in &other.keys {
            self.declare(key.clone(), spec.clone());
        }
        if other.fallback.is_some() {
            self.fallback.clone_from(&other.fallback);
        }
        if self.problem.is_none() {
            self.problem.clone_from(&other.problem);
        }
        self
    }

    fn declare(&mut self, key: String, spec: Key) {
        match self.keys.iter_mut().find(|(name, _)| *name == key) {
            Some(slot) => slot.1 = spec,
            None => self.keys.push((key, spec)),
        }
    }
}

/// A [`StateSchema`] completed with the keys of the state, ready to use.
#[derive(Clone)]
pub(crate) struct Resolved {
    /// Channels by key; every key of the state that is not managed.
    pub channels: BTreeMap<String, Box<dyn Channel>>,
    pub managed: BTreeMap<String, ManagedValue>,
    /// The state's default value as JSON, for keys whose channel is empty.
    pub defaults: Map<String, Value>,
    /// Channels of keys the schema does not declare.
    pub fallback: Option<Fallback>,
}

impl fmt::Debug for Resolved {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Resolved")
            .field("channels", &self.channels)
            .field("managed", &self.managed)
            .field("fallback", &self.fallback.is_some())
            .finish_non_exhaustive()
    }
}

/// The channels of a state, live during a run.
pub(crate) type Channels = BTreeMap<String, Box<dyn Channel>>;

impl Resolved {
    /// The schema of `S`, or `None` for a state that merges updates itself.
    pub fn of<S: State>() -> Result<Option<Arc<Self>>> {
        Self::of_graph::<S>(None)
    }

    /// The schema of `S` with the channels a graph declares laid over it
    /// (see [`StateGraph::channels`](super::StateGraph::channels)); `None`
    /// for a state that merges updates itself and a graph that declares
    /// none.
    pub fn of_graph<S: State>(declared: Option<&StateSchema>) -> Result<Option<Arc<Self>>> {
        let schema = match (S::schema(), declared) {
            (None, None) => return Ok(None),
            (Some(schema), None) => schema,
            (None, Some(declared)) => declared.clone(),
            (Some(schema), Some(declared)) => schema.extended(declared),
        };
        if let Some(problem) = schema.problem {
            return Err(Error::Config(problem));
        }
        let defaults = match to_json(&S::default())? {
            Value::Object(map) => map,
            other => {
                return Err(Error::Config(format!(
                    "a state with a schema must be an object, not {}",
                    python_repr(&other)
                )));
            }
        };
        let mut channels = Channels::new();
        let mut managed = BTreeMap::new();
        for (key, spec) in schema.keys {
            match spec {
                Key::Channel(channel) => {
                    channels.insert(key, channel);
                }
                Key::Managed(value) => {
                    managed.insert(key, value);
                }
            }
        }
        for key in defaults.keys() {
            if !channels.contains_key(key) && !managed.contains_key(key) {
                let mut channel = LastValue::new();
                channel.set_key(key);
                channels.insert(key.clone(), Box::new(channel));
            }
        }
        Ok(Some(Arc::new(Self { channels, managed, defaults, fallback: schema.fallback })))
    }

    /// The channel the fallback gives `key`, keyed.
    fn made(&self, key: &str) -> Option<Box<dyn Channel>> {
        if crate::checkpoint::checkpoint::progress::is_reserved(key)
            || self.managed.contains_key(key)
        {
            return None;
        }
        let mut channel = (self.fallback.as_ref()?)(key)?;
        channel.set_key(key);
        Some(channel)
    }

    /// This schema with the channels the fallback gives the keys of a
    /// checkpoint that it does not declare, so that they are restored.
    pub fn with_saved<'a>(
        self: &Arc<Self>,
        keys: impl IntoIterator<Item = &'a String>,
    ) -> Arc<Self> {
        if self.fallback.is_none() {
            return Arc::clone(self);
        }
        let extra: Vec<(String, Box<dyn Channel>)> = keys
            .into_iter()
            .filter(|key| !self.channels.contains_key(*key))
            .filter_map(|key| Some((key.clone(), self.made(key)?)))
            .collect();
        if extra.is_empty() {
            return Arc::clone(self);
        }
        let mut schema = (**self).clone();
        schema.channels.extend(extra);
        Arc::new(schema)
    }

    /// This schema with a [`LastValue`] channel for each of `private`
    /// that is not a key of the state: Python's channels of keys that only
    /// the input schema of a node declares.
    pub fn with_private(self: Arc<Self>, private: &[String]) -> Result<Arc<Self>> {
        let missing: Vec<&String> = private
            .iter()
            .filter(|key| !self.channels.contains_key(*key) && !self.managed.contains_key(*key))
            .collect();
        if missing.is_empty() {
            return Ok(self);
        }
        let mut channels = Channels::new();
        for (key, channel) in &self.channels {
            channels.insert(key.clone(), channel.from_checkpoint(None)?);
        }
        for key in missing {
            let mut channel = LastValue::new();
            channel.set_key(key);
            channels.insert(key.clone(), Box::new(channel));
        }
        Ok(Arc::new(Self {
            channels,
            managed: self.managed.clone(),
            defaults: self.defaults.clone(),
            fallback: self.fallback.clone(),
        }))
    }

    /// Empty channels, as at the start of a thread.
    pub fn empty(&self) -> Result<Channels> {
        self.channels
            .iter()
            .map(|(key, channel)| Ok((key.clone(), channel.from_checkpoint(None)?)))
            .collect()
    }

    /// Channels restored from saved values.
    pub fn restore(&self, saved: &Map<String, Value>) -> Result<Channels> {
        self.channels
            .iter()
            .map(|(key, channel)| {
                Ok((key.clone(), channel.from_checkpoint(saved.get(key).cloned())?))
            })
            .collect()
    }

    /// The state the channels show: the value of each available channel,
    /// the default for the others, plus the managed values if a task's
    /// remaining steps are given. Python's `read_channels`.
    pub fn view_json(&self, channels: &Channels, remaining: Option<usize>) -> Value {
        let mut values = self.defaults.clone();
        for (key, channel) in channels {
            if let Some(value) = channel.get() {
                values.insert(key.clone(), value);
            }
        }
        if let Some(remaining) = remaining {
            for (key, managed) in &self.managed {
                values.insert(key.clone(), managed.value(remaining));
            }
        }
        Value::Object(values)
    }

    /// The state the channels show, read as `S`.
    pub fn view<S: State>(&self, channels: &Channels, remaining: Option<usize>) -> Result<S> {
        S::deserialize(self.view_json(channels, remaining))
            .map_err(|e| Error::Parse(format!("the channels do not fit the state: {e}")))
    }

    /// Python's `apply_writes` for the state keys: groups the writes of each
    /// update (in order) by key, gives every written channel its values, and
    /// tells every other available channel that a step passed. Writes to
    /// keys that are not channels are dropped; `allowed` limits the keys
    /// taken (the input schema, for new input). Returns the keys that changed.
    pub fn apply(
        &self,
        channels: &mut Channels,
        updates: Vec<Value>,
        allowed: Option<&[String]>,
    ) -> Result<Vec<String>> {
        let mut writes: BTreeMap<String, Vec<Value>> = BTreeMap::new();
        for update in updates {
            for (key, value) in update_entries(update)? {
                if !allowed.is_none_or(|keys| keys.contains(&key)) {
                    continue;
                }
                if !channels.contains_key(&key) {
                    let Some(channel) = self.made(&key) else { continue };
                    channels.insert(key.clone(), channel);
                }
                writes.entry(key).or_default().push(value);
            }
        }
        let mut changed = Vec::new();
        for (key, channel) in channels.iter_mut() {
            let updated = match writes.remove(key) {
                Some(values) => channel.update(values)?,
                None if channel.is_available() => channel.update(Vec::new())?,
                None => false,
            };
            if updated {
                changed.push(key.clone());
            }
        }
        Ok(changed)
    }

    /// Python's `local_read(fresh=True)`: copies of the channels with only
    /// these writes applied (and every other channel told of a step).
    pub fn fresh(&self, channels: &Channels, update: Option<Value>) -> Result<Channels> {
        let mut copy: Channels =
            channels.iter().map(|(key, channel)| (key.clone(), channel.copy())).collect();
        let mut writes: BTreeMap<String, Vec<Value>> = BTreeMap::new();
        if let Some(update) = update {
            for (key, value) in update_entries(update)? {
                if !copy.contains_key(&key) {
                    let Some(channel) = self.made(&key) else { continue };
                    copy.insert(key.clone(), channel);
                }
                writes.entry(key).or_default().push(value);
            }
        }
        for (key, channel) in &mut copy {
            channel.update(writes.remove(key).unwrap_or_default())?;
        }
        Ok(copy)
    }

    /// Python's `finish` of every channel, before the run would end.
    pub fn finish(channels: &mut Channels) -> bool {
        let mut changed = false;
        for channel in channels.values_mut() {
            changed |= channel.finish();
        }
        changed
    }

    /// What a checkpoint saves of the channels.
    pub fn checkpoint(channels: &Channels) -> Map<String, Value> {
        channels.iter().filter_map(|(key, channel)| Some((key.clone(), channel.saved()?))).collect()
    }
}

/// The writes of an update: the entries of its JSON object. Python's
/// `_get_updates`, which refuses anything but a dict.
fn update_entries(update: Value) -> Result<Map<String, Value>> {
    match update {
        Value::Object(map) => Ok(map),
        other => Err(invalid_update_with(
            &format!("Expected dict, got {}", python_repr(&other)),
            ErrorCode::InvalidGraphNodeReturnValue,
        )),
    }
}

fn to_json(value: &impl Serialize) -> Result<Value> {
    langchain_core::utils::python::to_value(value)
        .map_err(|e| Error::InvalidInput(format!("not JSON: {e}")))
}

/// The field names of a struct, as serde sees them, without a value of it:
/// the keys of a Python `TypedDict`. `None` for types that are not structs.
pub(crate) fn field_names<T: DeserializeOwned>() -> Option<Vec<String>> {
    let mut fields = None;
    let _ = T::deserialize(FieldNames { fields: &mut fields });
    fields.map(|fields| fields.iter().map(|field| (*field).to_owned()).collect())
}

/// A deserializer that only records the fields a struct asks for.
struct FieldNames<'a> {
    fields: &'a mut Option<&'static [&'static str]>,
}

#[derive(Debug)]
struct Stop;

impl fmt::Display for Stop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("stop")
    }
}

impl std::error::Error for Stop {}

impl de::Error for Stop {
    fn custom<T: fmt::Display>(_: T) -> Self {
        Self
    }
}

impl<'de> de::Deserializer<'de> for FieldNames<'_> {
    type Error = Stop;

    fn deserialize_any<V: Visitor<'de>>(self, _: V) -> std::result::Result<V::Value, Stop> {
        Err(Stop)
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        fields: &'static [&'static str],
        _: V,
    ) -> std::result::Result<V::Value, Stop> {
        *self.fields = Some(fields);
        Err(Stop)
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf option unit unit_struct newtype_struct seq tuple
        tuple_struct map enum identifier ignored_any
    }
}

/// Keeps the keys of an object that are in `keys`.
pub(crate) fn select(value: Value, keys: &[String]) -> Value {
    match value {
        Value::Object(map) => {
            Value::Object(map.into_iter().filter(|(key, _)| keys.contains(key)).collect())
        }
        other => other,
    }
}

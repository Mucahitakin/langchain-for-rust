//! What an agent remembers.
//!
//! As in Python's `create_agent`, every key of the state is a channel of
//! the agent's graph: `messages` merges writes with `add_messages`, keys
//! with a [reducer](register_reducer) fold them with it, keys kept in a
//! [`DeltaChannel`] (see [`register_delta_reducer`]) save only their
//! writes in most checkpoints, `jump_to` holds a jump for one step
//! (Python's `EphemeralValue`), untracked keys are never saved
//! (`UntrackedValue`), and every other key keeps the last value written to
//! it (`LastValue`). A checkpoint of an agent thus stores one channel value
//! and one version per key, as Python's does.
//!
//! [`AgentState::run`], [`AgentState::finish`] and the name of the
//! structured answer, which Python's agents do not have, are bookkeeping of
//! the run in one more channel, [`PROGRESS_KEY`], that is
//! [hidden](langgraph::channels::Channel::is_hidden): like an
//! `UntrackedValue` it is never saved, and it gets no version and is left
//! out of what streams show, so checkpoints and streams look as Python's.
//! [`AgentState::thread`] is counted from the conversation, where Python
//! keeps a reply's usage (`usage_metadata`).

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::{LazyLock, PoisonError, RwLock};

use langchain_core::{AiMessage, Error, Message, Result, Usage};
use langgraph::channels::{
    BinaryOperatorAggregate, Channel, DeltaChannel, EphemeralValue, LastValue, OVERWRITE,
    UntrackedValue, overwrite_value,
};
use langgraph::{State, add_messages_into, messages_delta_reducer_json, remove_all_messages};
use schemars::JsonSchema;
use serde::de::{DeserializeOwned, Error as _};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use super::{Finish, typed_state};

/// Channel of the conversation, Python's `messages`.
pub(crate) const MESSAGES_KEY: &str = "messages";

/// Channel of the bookkeeping of the run ([`AgentState::run`],
/// [`AgentState::finish`], the name of the structured answer), which
/// Python's agents do not have. It is
/// [hidden](langgraph::channels::Channel::is_hidden): never saved,
/// versioned or streamed, so a run that loads a checkpoint (such as after
/// an interrupt) starts it again. Its value is `{"run": ..., "finish": ...,
/// "response": ...}`; a write to it is `{"work": ..., "finish": ...,
/// "response": ..., "begin": ...}` (see [`AgentUpdate`]).
pub const PROGRESS_KEY: &str = "__agent_progress__";

/// Work done so far.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Counters {
    /// Model calls.
    #[serde(default)]
    pub model_calls: u64,
    /// Tool calls that were run, by tool.
    #[serde(default)]
    pub tool_calls: BTreeMap<String, u64>,
    /// Tokens.
    #[serde(default)]
    pub usage: Usage,
}

impl Counters {
    /// Whether nothing was counted.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    pub(super) fn add(&mut self, other: &Self) {
        self.model_calls += other.model_calls;
        self.usage.accumulate(&other.usage);
        for (tool, count) in &other.tool_calls {
            *self.tool_calls.entry(tool.clone()).or_default() += count;
        }
    }
}

/// State of an agent.
///
/// Its JSON form is that of Python's agent state, one entry per channel:
/// `messages`, every entry of [`data`](Self::data) at the top level, and
/// [`PROGRESS_KEY`] with the run's counters, its finish and the name of its
/// structured answer. Entries that are `null` are not part of the data.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AgentState {
    /// The conversation, without the agent's own system prompt.
    pub messages: Vec<Message>,
    /// The other keys of the state: those of the agent's
    /// [state schema](super::AgentBuilder::state_schema), of its middleware,
    /// and of its own (`structured_response`, `jump_to`). Untracked keys
    /// (Python's `UntrackedValue`, such as
    /// [`RUN_COUNT_KEY`](super::middleware::RUN_COUNT_KEY)) are kept from step
    /// to step but never saved, so they are empty again whenever a run loads
    /// a checkpoint, as after an interrupt or with the next input.
    pub data: BTreeMap<String, Value>,
    /// Work since the last user input. Like Python's untracked values it is
    /// not saved, so it counts again from zero when a run loads a checkpoint.
    pub run: Counters,
    /// Work in the whole conversation, counted from [`messages`](Self::messages)
    /// as Python keeps it: one model call per model reply, the usage of the
    /// replies (`usage_metadata`), and the tool results by tool. Work that
    /// left no message, such as a subagent's or a summary's, is not in it.
    pub thread: Counters,
    /// How the run ended, if it has.
    pub finish: Option<Finish>,
    /// The name of the schema the structured answer of the run follows.
    pub response_name: Option<String>,
}

/// The work a conversation shows: [`AgentState::thread`].
fn thread_of(messages: &[Message]) -> Counters {
    let mut counters = Counters::default();
    for message in messages {
        match message {
            Message::Ai(reply) => {
                counters.model_calls += 1;
                if let Some(usage) = &reply.usage {
                    counters.usage.accumulate(usage);
                }
            }
            Message::Tool(result) => {
                *counters.tool_calls.entry(result.name.clone()).or_default() += 1;
            }
            _ => {}
        }
    }
    counters
}

/// The value of the [`PROGRESS_KEY`] channel.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Progress {
    #[serde(default)]
    run: Counters,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    finish: Option<Finish>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    response: Option<String>,
}

/// A write to the [`PROGRESS_KEY`] channel.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct ProgressWrite {
    #[serde(default, skip_serializing_if = "Counters::is_empty")]
    work: Counters,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    finish: Option<Finish>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    response: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    begin: bool,
}

impl Progress {
    fn apply(&mut self, write: &ProgressWrite) {
        if write.begin {
            *self = Self::default();
        }
        self.run.add(&write.work);
        self.finish = write.finish.or(self.finish);
        if write.response.is_some() {
            self.response.clone_from(&write.response);
        }
    }
}

impl Serialize for AgentState {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry(MESSAGES_KEY, &self.messages)?;
        for (key, value) in &self.data {
            if key != MESSAGES_KEY && key != PROGRESS_KEY {
                map.serialize_entry(key, value)?;
            }
        }
        let progress = Progress {
            run: self.run.clone(),
            finish: self.finish,
            response: self.response_name.clone(),
        };
        map.serialize_entry(PROGRESS_KEY, &progress)?;
        map.end()
    }
}

impl<'de> Deserialize<'de> for AgentState {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let mut fields = Map::<String, Value>::deserialize(deserializer)?;
        let messages = match fields.remove(MESSAGES_KEY) {
            None | Some(Value::Null) => Vec::new(),
            Some(messages) => serde_json::from_value(messages).map_err(D::Error::custom)?,
        };
        let progress: Progress = match fields.remove(PROGRESS_KEY) {
            None | Some(Value::Null) => Progress::default(),
            Some(progress) => serde_json::from_value(progress).map_err(D::Error::custom)?,
        };
        let data = fields.into_iter().filter(|(_, value)| !value.is_null()).collect();
        Ok(Self {
            thread: thread_of(&messages),
            messages,
            data,
            run: progress.run,
            finish: progress.finish,
            response_name: progress.response,
        })
    }
}

impl AgentState {
    /// The last model reply.
    pub fn last_reply(&self) -> Option<&AiMessage> {
        self.messages.iter().rev().find_map(|message| match message {
            Message::Ai(reply) => Some(reply),
            _ => None,
        })
    }

    /// How the run of this state ended: [`finish`](Self::finish), or, for a
    /// state read back from a checkpoint (which does not keep it), what its
    /// conversation shows: completed with a structured answer or a last
    /// model reply without calls (truncated or refused as its stop reason
    /// says), else stopped.
    pub fn finished(&self) -> Finish {
        self.finish.unwrap_or_else(|| super::nodes::finish_shown(self))
    }

    /// The structured answer of the current run, if it gave one: the value
    /// of `structured_response`, as Python stores it.
    pub fn structured_response(&self) -> Option<&Value> {
        self.data.get(super::structured::RESPONSE_KEY).filter(|value| !value.is_null())
    }

    /// Name of the schema the structured answer of this run follows (see
    /// [`response_name`](Self::response_name)).
    pub fn structured_response_name(&self) -> Option<&str> {
        self.structured_response()?;
        self.response_name.as_deref()
    }

    /// Reads the typed extra state, whose fields are top-level entries of
    /// [`data`](Self::data) (see
    /// [`AgentBuilder::state_schema`](super::AgentBuilder::state_schema)).
    ///
    /// Fields that are missing or `null` take their value from
    /// `S::default()`; other entries of the data are ignored. A field whose
    /// value does not fit its type is an
    /// [`Error::InvalidInput`](langchain_core::Error::InvalidInput) that names
    /// it.
    pub fn extra<S>(&self) -> Result<S>
    where
        S: DeserializeOwned + Serialize + JsonSchema + Default,
    {
        typed_state::read(&self.data)
    }
}

/// A change to [`AgentState`].
///
/// [`messages`](Self::messages) are merged into the conversation with
/// LangGraph's `add_messages` ([`langgraph::add_messages`]), as Python's
/// `AgentState.messages` is: a message whose id is already in the
/// conversation replaces it, a [`Message::Remove`] removes the message with
/// its id (an error if there is none), one with the id
/// [`REMOVE_ALL_MESSAGES`](langgraph::REMOVE_ALL_MESSAGES) removes every
/// earlier message, and other messages are appended. Every message gets an
/// id when it is added.
///
/// Its JSON form is the writes to the channels of the state, Python's
/// update dictionary: `messages` (after a `RemoveMessage` with the id
/// `REMOVE_ALL_MESSAGES` if it [replaces](Self::replace_messages) them), the
/// value written to each other key, `{"__overwrite__": value}` for an
/// [overwrite](Self::overwrite) of a key with a reducer, and the
/// [`PROGRESS_KEY`] write of the run's bookkeeping. Read back, the value of
/// a key is a write to it, as [`replace_data`](Self::replace_data) holds
/// them.
///
/// As in Python, a write goes to the key's channel as it is: a key without
/// a [reducer](register_reducer) takes the value written (one per step;
/// two parallel writes fail the step), a key with one folds the value in.
/// A key that neither the agent, its state schema, its middleware nor a
/// reducer declares has no channel, and writes to it are dropped, as
/// Python's `StateGraph` drops them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AgentUpdate {
    /// Replaces the conversation, before `messages` are added; the same as
    /// starting `messages` with
    /// [`remove_all_messages`](langgraph::remove_all_messages)`()`.
    pub replace_messages: Option<Vec<Message>>,
    /// Added to the conversation with `add_messages` semantics (see above).
    pub messages: Vec<Message>,
    /// Written to entries of the data: the new value of a key without a
    /// [reducer](register_reducer) (`null` removes it), the write a key with
    /// one folds in.
    pub data: BTreeMap<String, Value>,
    /// Written to entries of the data after `data`, the same way. Typed
    /// state is written this way (see [`set`](Self::set)).
    pub replace_data: BTreeMap<String, Value>,
    /// Replaces entries of the data whole, bypassing their
    /// [reducers](register_reducer), after `data` and `replace_data`;
    /// `null` removes one: Python's `Overwrite(value)`.
    pub overwrite: BTreeMap<String, Value>,
    /// Added to the [run](AgentState::run) counters.
    pub work: Counters,
    /// Marks the run as ended.
    pub finish: Option<Finish>,
    /// The name of the schema of the structured answer this update writes
    /// (see [`AgentState::response_name`]).
    pub response_name: Option<String>,
    /// Marks new user input, which starts a run: the run's counters and
    /// finish start again.
    pub begin: bool,
}

impl Serialize for AgentUpdate {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        if let Some(messages) = self.message_writes() {
            map.serialize_entry(MESSAGES_KEY, &messages)?;
        }
        for (key, value) in self.key_writes() {
            map.serialize_entry(&key, &value)?;
        }
        let progress = ProgressWrite {
            work: self.work.clone(),
            finish: self.finish,
            response: self.response_name.clone(),
            begin: self.begin,
        };
        if progress != ProgressWrite::default() {
            map.serialize_entry(PROGRESS_KEY, &progress)?;
        }
        map.end()
    }
}

impl<'de> Deserialize<'de> for AgentUpdate {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        let fields = Map::<String, Value>::deserialize(deserializer)?;
        let mut update = Self::default();
        for (key, value) in fields {
            match key.as_str() {
                MESSAGES_KEY => {
                    update.messages = match value {
                        Value::Null => Vec::new(),
                        Value::Array(_) => {
                            serde_json::from_value(value).map_err(D::Error::custom)?
                        }
                        one => vec![serde_json::from_value(one).map_err(D::Error::custom)?],
                    };
                }
                PROGRESS_KEY => {
                    let write: ProgressWrite =
                        serde_json::from_value(value).map_err(D::Error::custom)?;
                    update.work = write.work;
                    update.finish = write.finish;
                    update.response_name = write.response;
                    update.begin = write.begin;
                }
                _ => match overwrite_value(&value) {
                    Some(inner) => {
                        update.overwrite.insert(key, inner.clone());
                    }
                    None => {
                        update.replace_data.insert(key, value);
                    }
                },
            }
        }
        Ok(update)
    }
}

impl AgentUpdate {
    /// Adds messages.
    pub fn messages(messages: Vec<Message>) -> Self {
        Self { messages, ..Self::default() }
    }

    /// Writes one entry of the data (see [`data`](Self::data)).
    #[must_use]
    pub fn with_data(mut self, key: impl Into<String>, value: Value) -> Self {
        self.data.insert(key.into(), value);
        self
    }

    /// Replaces one field of the typed state, a top-level entry of the data,
    /// with `value`; `None` removes it, so that reading it gives the default.
    pub fn set(mut self, key: impl Into<String>, value: impl Serialize) -> Result<Self> {
        let key = key.into();
        self.data.remove(&key);
        self.replace_data.insert(key, typed_state::to_value(&value)?);
        Ok(self)
    }

    /// Replaces one entry of the data, also one with a
    /// [reducer](register_reducer): Python's `Overwrite(value)`.
    pub fn overwrite(mut self, key: impl Into<String>, value: impl Serialize) -> Result<Self> {
        let key = key.into();
        self.data.remove(&key);
        self.replace_data.remove(&key);
        self.overwrite.insert(key, typed_state::to_value(&value)?);
        Ok(self)
    }

    /// Replaces every field of a typed state, such as the type given to
    /// [`AgentBuilder::state_schema`](super::AgentBuilder::state_schema) or
    /// one middleware declares. Other entries of the data stay.
    pub fn set_state<S: Serialize>(self, state: &S) -> Result<Self> {
        typed_state::fields(state)?
            .into_iter()
            .try_fold(self, |update, (key, value)| update.set(key, value))
    }

    /// The write to `messages`, if any.
    fn message_writes(&self) -> Option<Vec<Message>> {
        match &self.replace_messages {
            // Python: `[RemoveMessage(id=REMOVE_ALL_MESSAGES), *messages]`.
            Some(replaced) => {
                let mut all = Vec::with_capacity(replaced.len() + self.messages.len() + 1);
                all.push(remove_all_messages());
                all.extend(replaced.iter().cloned());
                all.extend(self.messages.iter().cloned());
                Some(all)
            }
            None if self.messages.is_empty() => None,
            None => Some(self.messages.clone()),
        }
    }

    /// The write to each other key: what `data`, `replace_data` and
    /// `overwrite` hold for it, the later replacing the earlier or, for a
    /// key with a reducer, combined with it.
    fn key_writes(&self) -> BTreeMap<String, Value> {
        let mut writes = BTreeMap::new();
        let reserved = |key: &str| key == MESSAGES_KEY || key == PROGRESS_KEY;
        for (key, value) in self.data.iter().chain(&self.replace_data) {
            if reserved(key) {
                continue;
            }
            let kind = Kind::of(key);
            let write = match writes.remove(key) {
                Some(earlier) if kind.reduces() => kind.combine(earlier, value.clone()),
                _ => value.clone(),
            };
            writes.insert(key.clone(), write);
        }
        for (key, value) in &self.overwrite {
            if reserved(key) {
                continue;
            }
            let write = if Kind::of(key).reduces() {
                Value::Object(Map::from_iter([(OVERWRITE.to_owned(), value.clone())]))
            } else {
                value.clone()
            };
            writes.insert(key.clone(), write);
        }
        writes
    }

    /// This update as an agent step writes it: no `null` written to the
    /// keys held for one step (which their channels clear by themselves),
    /// and every message with an id, which Python gives writes before they
    /// are saved.
    pub(crate) fn resolved(mut self) -> Self {
        for key in EPHEMERAL_KEYS {
            for writes in [&mut self.data, &mut self.replace_data] {
                if writes.get(key).is_some_and(Value::is_null) {
                    writes.remove(key);
                }
            }
        }
        ensure_ids(self.messages.iter_mut().chain(self.replace_messages.iter_mut().flatten()));
        self
    }

    /// Combines two updates into one with the same effect as applying this
    /// one and then `next`.
    pub fn merge(&mut self, next: Self) {
        if next.begin {
            // What `begin` resets: the run's bookkeeping and the data that
            // belongs to a run.
            self.work = Counters::default();
            self.finish = None;
            self.response_name = None;
            for key in RUN_KEYS {
                self.data.remove(key);
                self.replace_data.remove(key);
                self.overwrite.remove(key);
            }
            self.begin = true;
        }
        if next.replace_messages.is_some() {
            self.replace_messages = next.replace_messages;
            self.messages.clear();
        }
        self.messages.extend(next.messages);
        let writes = next.data.into_iter().map(|w| (w, false));
        for ((key, value), replaces) in
            writes.chain(next.replace_data.into_iter().map(|w| (w, true)))
        {
            let kind = Kind::of(&key);
            if let Some(slot) = self.overwrite.get_mut(&key) {
                // Reducers are associative: the write folds into the value
                // this update overwrites with.
                let earlier = std::mem::take(slot);
                *slot = match &kind {
                    // A write that cannot be applied stays a write, so that
                    // applying the merged update fails as applying it would.
                    Kind::Delta(_) => kind
                        .apply(Some(earlier.clone()), value.clone())
                        .unwrap_or_else(|_| kind.combine(earlier, value)),
                    // Only a delta reducer can fail.
                    Kind::Reducer(reducer) => reducer(Some(earlier), value),
                    Kind::Plain => value,
                };
            } else if kind.reduces() {
                let earlier = self.replace_data.remove(&key).or_else(|| self.data.remove(&key));
                let combined = match earlier {
                    Some(earlier) => kind.combine(earlier, value),
                    None => value,
                };
                self.replace_data.insert(key, combined);
            } else if replaces {
                self.data.remove(&key);
                self.replace_data.insert(key, value);
            } else {
                self.replace_data.remove(&key);
                self.data.insert(key, value);
            }
        }
        for (key, value) in next.overwrite {
            self.data.remove(&key);
            self.replace_data.remove(&key);
            self.overwrite.insert(key, value);
        }
        self.work.add(&next.work);
        self.finish = next.finish.or(self.finish);
        if next.response_name.is_some() {
            self.response_name = next.response_name;
        }
    }
}

/// Gives messages without an id one, as Python's `ensure_message_ids`
/// does to writes before they are saved.
pub(crate) fn ensure_ids<'a>(messages: impl IntoIterator<Item = &'a mut Message>) {
    for message in messages {
        if message.id().is_none() {
            message.set_id(Some(langchain_core::utils::uuid4()));
        }
    }
}

/// Data that belongs to one step or one run: Python's ephemeral `jump_to`
/// and the untracked keys, which a run starts without since checkpoints do
/// not keep them.
const RUN_KEYS: [&str; 3] = [
    super::nodes::JUMP_KEY,
    super::middleware::RUN_COUNT_KEY,
    super::middleware::RUN_MODEL_CALL_COUNT_KEY,
];

/// Keys held for one step only, Python's `EphemeralValue`.
const EPHEMERAL_KEYS: [&str; 1] = [super::nodes::JUMP_KEY];

/// Keys of the built-in middleware that are never saved, Python's
/// `UntrackedValue`s.
const UNTRACKED_KEYS: [&str; 2] =
    [super::middleware::RUN_COUNT_KEY, super::middleware::RUN_MODEL_CALL_COUNT_KEY];

impl State for AgentState {
    type Update = AgentUpdate;

    /// Applies an update in place, as the agent's steps do to see what their
    /// own writes give; a run merges updates through the channels of the
    /// state's keys (see [`schema`](Self::schema)), with the same result.
    fn apply(&mut self, update: AgentUpdate) -> Result<()> {
        if update.begin {
            self.run = Counters::default();
            self.finish = None;
            self.response_name = None;
            // As in Python, calls left without a result (such as when a user
            // writes something else instead of deciding on them) stay so.
            for key in RUN_KEYS {
                self.data.remove(key);
            }
        }
        if let Some(messages) = update.replace_messages {
            // Python: `[RemoveMessage(id=REMOVE_ALL_MESSAGES), *messages]`.
            let mut all = Vec::with_capacity(messages.len() + 1);
            all.push(remove_all_messages());
            all.extend(messages);
            add_messages_into(&mut self.messages, all)?;
        }
        add_messages_into(&mut self.messages, update.messages)?;
        for (key, value) in update.data.into_iter().chain(update.replace_data) {
            let kind = Kind::of(&key);
            let value =
                if kind.reduces() { kind.apply(self.data.remove(&key), value)? } else { value };
            set_entry(&mut self.data, key, value);
        }
        for (key, value) in update.overwrite {
            let value = match Kind::of(&key) {
                Kind::Delta(delta) if value.is_null() => delta.empty,
                _ => value,
            };
            set_entry(&mut self.data, key, value);
        }
        self.run.add(&update.work);
        self.thread = thread_of(&self.messages);
        self.finish = update.finish.or(self.finish);
        if update.response_name.is_some() {
            self.response_name = update.response_name;
        }
        Ok(())
    }

    /// The channels of the agent's own keys; an agent adds those of the keys
    /// its state schema and middleware declare, and any other key written
    /// gets the channel [`channel_of`] gives it.
    fn schema() -> Option<langgraph::StateSchema> {
        Some(agent_channels(&typed_state::StateSchema::default(), None))
    }
}

/// Sets an entry of the data; `null` removes it.
fn set_entry(data: &mut BTreeMap<String, Value>, key: String, value: Value) {
    if value.is_null() {
        data.remove(&key);
    } else {
        data.insert(key, value);
    }
}

/// Combines the value of a data entry, if it has one, with a value written
/// to it: Python's reducer of an `Annotated` state key.
pub type Reducer = fn(Option<Value>, Value) -> Value;

/// A key kept in a [`DeltaChannel`], Python's
/// `Annotated[T, DeltaChannel(reducer, snapshot_frequency=...)]`:
/// checkpoints store its whole value only every `snapshot_frequency`
/// updates, and otherwise only its writes, from which loading a checkpoint
/// rebuilds the value.
#[derive(Clone)]
pub struct DeltaReducer {
    /// Folds the writes of one step, in order, onto the value: Python's
    /// `reducer(state, writes)`. It must give the same result however the
    /// writes are batched. An error (Python's reducer raising) fails the
    /// step that wrote.
    pub reduce: fn(Value, Vec<Value>) -> Result<Value>,
    /// One write with the effect of two, the first applied first: used
    /// when [updates are merged](AgentUpdate::merge).
    pub combine: fn(Value, Value) -> Value,
    /// The value before anything was written, Python's `typ()` (an empty
    /// object for a `dict`, and so on).
    pub empty: Value,
    /// Updates between snapshots of the whole value, Python's
    /// `snapshot_frequency` (100 by default there).
    pub snapshot_frequency: usize,
}

impl fmt::Debug for DeltaReducer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeltaReducer")
            .field("empty", &self.empty)
            .field("snapshot_frequency", &self.snapshot_frequency)
            .finish_non_exhaustive()
    }
}

static REDUCERS: LazyLock<RwLock<HashMap<String, Reducer>>> = LazyLock::new(RwLock::default);
static DELTAS: LazyLock<RwLock<HashMap<String, DeltaReducer>>> = LazyLock::new(RwLock::default);

/// Gives the data entry `key` a reducer, Python's `Annotated[T, reducer]` on
/// a state key, whose channel is then a [`BinaryOperatorAggregate`]: every
/// write to it, through [`AgentUpdate::data`] or
/// [`AgentUpdate::replace_data`] (such as [`AgentUpdate::set`] and the input
/// of a run), is combined with its value, so that parallel tools can each
/// add to it; [`AgentUpdate::overwrite`] replaces it. Reducers must be
/// associative. Keys are shared by all agents, as the middleware that
/// declare them name them; registering a key again replaces its reducer.
/// Register a key before the agents that use it run.
pub fn register_reducer(key: impl Into<String>, reducer: Reducer) {
    let key = key.into();
    DELTAS.write().unwrap_or_else(PoisonError::into_inner).remove(&key);
    REDUCERS.write().unwrap_or_else(PoisonError::into_inner).insert(key, reducer);
}

/// Keeps the data entry `key` in a [`DeltaChannel`] with this reducer,
/// Python's `Annotated[T, DeltaChannel(...)]`; otherwise like
/// [`register_reducer`].
pub fn register_delta_reducer(key: impl Into<String>, reducer: DeltaReducer) {
    let key = key.into();
    REDUCERS.write().unwrap_or_else(PoisonError::into_inner).remove(&key);
    DELTAS.write().unwrap_or_else(PoisonError::into_inner).insert(key, reducer);
}

/// How the writes to a key are combined.
enum Kind {
    /// The last one wins.
    Plain,
    Reducer(Reducer),
    Delta(DeltaReducer),
}

impl Kind {
    fn of(key: &str) -> Self {
        if let Some(delta) = DELTAS.read().unwrap_or_else(PoisonError::into_inner).get(key) {
            return Self::Delta(delta.clone());
        }
        match REDUCERS.read().unwrap_or_else(PoisonError::into_inner).get(key) {
            Some(reducer) => Self::Reducer(*reducer),
            None => Self::Plain,
        }
    }

    fn reduces(&self) -> bool {
        !matches!(self, Self::Plain)
    }

    /// The value after `write` was applied to `old`.
    fn apply(&self, old: Option<Value>, write: Value) -> Result<Value> {
        match self {
            Self::Plain => Ok(write),
            Self::Reducer(reducer) => Ok(reducer(old, write)),
            Self::Delta(delta) => {
                let base = old.filter(|old| !old.is_null()).unwrap_or_else(|| delta.empty.clone());
                (delta.reduce)(base, vec![write])
            }
        }
    }

    /// One write with the effect of `earlier` and then `later`.
    fn combine(&self, earlier: Value, later: Value) -> Value {
        match self {
            Self::Plain => later,
            Self::Reducer(reducer) => reducer(Some(earlier), later),
            Self::Delta(delta) => (delta.combine)(earlier, later),
        }
    }
}

/// The channel of a key of an agent's state, unless the agent's state
/// schema or middleware say otherwise: `messages` merges writes with
/// `add_messages`, `jump_to` holds a jump for one step (Python's
/// `EphemeralValue`), the untracked keys of the built-in middleware are
/// never saved (`UntrackedValue`), [`PROGRESS_KEY`] is the run's hidden
/// bookkeeping, keys with a [delta reducer](register_delta_reducer) or a
/// [reducer](register_reducer) use it (a reducer's channel starting empty:
/// see `agent_channels` for one that starts with the type's value), and
/// every other key keeps the last value written (`LastValue`).
pub fn channel_of(key: &str) -> Box<dyn Channel> {
    typed_channel(key, None)
}

/// [`channel_of`] for a key whose declared JSON Schema is `field`: the
/// channel of a key with a reducer starts with Python's `typ()` of it.
fn typed_channel(key: &str, field: Option<&Value>) -> Box<dyn Channel> {
    if key == MESSAGES_KEY {
        return Box::new(messages_channel());
    }
    if key == super::nodes::JUMP_KEY {
        return Box::new(EphemeralValue::new());
    }
    if key == PROGRESS_KEY {
        return Box::new(ProgressChannel::default());
    }
    if UNTRACKED_KEYS.contains(&key) {
        return Box::new(UntrackedValue::new());
    }
    match Kind::of(key) {
        Kind::Delta(delta) => {
            let channel = DeltaChannel::new(delta.reduce, delta.empty);
            match channel.clone().with_snapshot_frequency(delta.snapshot_frequency) {
                Ok(channel) => Box::new(channel),
                Err(_) => Box::new(channel),
            }
        }
        Kind::Reducer(reducer) => Box::new(
            BinaryOperatorAggregate::new(move |value: Value, write| {
                Ok(reducer((!value.is_null()).then_some(value), write))
            })
            .with_initial(field.and_then(type_default).unwrap_or(Value::Null)),
        ),
        Kind::Plain => Box::new(LastValue::new()),
    }
}

/// Python's `typ()` of a field with this JSON Schema, which a reducer's
/// channel starts with: `0` for a number, `""`, `false`, `[]` and `{}`;
/// nothing for a type that may be `null` or is not one of these (where
/// Python's `typ()` fails too and the channel starts empty).
fn type_default(field: &Value) -> Option<Value> {
    match field.get("type")?.as_str()? {
        "integer" => Some(Value::from(0)),
        "number" => Some(Value::from(0.0)),
        "string" => Some(Value::String(String::new())),
        "boolean" => Some(Value::Bool(false)),
        "array" => Some(Value::Array(Vec::new())),
        "object" => Some(Value::Object(Map::new())),
        _ => None,
    }
}

/// Whether a key has a [reducer](register_reducer) or a
/// [delta reducer](register_delta_reducer), Python's `Annotated` key.
fn is_annotated(key: &str) -> bool {
    Kind::of(key).reduces()
}

fn not_messages(error: serde_json::Error) -> Error {
    Error::InvalidInput(format!("not messages: {error}"))
}

/// Python's `messages: Annotated[list[AnyMessage], add_messages]`.
fn messages_channel() -> BinaryOperatorAggregate {
    BinaryOperatorAggregate::new(|value: Value, write: Value| {
        let mut messages: Vec<Message> = match value {
            Value::Null => Vec::new(),
            value => serde_json::from_value(value).map_err(not_messages)?,
        };
        let written: Vec<Message> = match write {
            Value::Null => Vec::new(),
            Value::Array(_) => serde_json::from_value(write).map_err(not_messages)?,
            one => vec![serde_json::from_value(one).map_err(not_messages)?],
        };
        add_messages_into(&mut messages, written)?;
        serde_json::to_value(messages).map_err(not_messages)
    })
    .with_initial(Value::Array(Vec::new()))
}

/// The channel of [`PROGRESS_KEY`]: folds the writes of the run's
/// bookkeeping, and is [hidden](Channel::is_hidden).
#[derive(Debug, Clone, Default)]
struct ProgressChannel {
    key: String,
    value: Progress,
}

impl Channel for ProgressChannel {
    fn key(&self) -> &str {
        &self.key
    }
    fn set_key(&mut self, key: &str) {
        key.clone_into(&mut self.key);
    }
    fn get(&self) -> Option<Value> {
        serde_json::to_value(&self.value).ok()
    }
    fn update(&mut self, values: Vec<Value>) -> Result<bool> {
        let changed = !values.is_empty();
        for value in values {
            let write: ProgressWrite = serde_json::from_value(value).map_err(|e| {
                Error::InvalidInput(format!("not a write of `{PROGRESS_KEY}`: {e}"))
            })?;
            self.value.apply(&write);
        }
        Ok(changed)
    }
    fn checkpoint(&self) -> Option<Value> {
        None
    }
    fn from_checkpoint(&self, _checkpoint: Option<Value>) -> Result<Box<dyn Channel>> {
        Ok(Box::new(Self { key: self.key.clone(), value: Progress::default() }))
    }
    fn copy(&self) -> Box<dyn Channel> {
        Box::new(self.clone())
    }
    fn is_untracked(&self) -> bool {
        true
    }
    fn is_hidden(&self) -> bool {
        true
    }
}

/// The channels of an agent's state, Python's channels of the state schema
/// `create_agent` resolves: the agent's own keys, those `declared` by its
/// state schema and middleware (untracked ones never saved, those with a
/// reducer starting with their type's value), `messages` in a
/// [`DeltaChannel`] with `_messages_delta_reducer` if `delta_messages`
/// gives its snapshot frequency (Python's `DeepAgentState`), and
/// [`channel_of`] for a key with a reducer that nothing declares (whose
/// reducer stands for its `Annotated` declaration). Writes to other keys
/// are dropped, as Python's `StateGraph` drops writes to keys it has no
/// channel for.
pub(crate) fn agent_channels(
    declared: &typed_state::StateSchema,
    delta_messages: Option<usize>,
) -> langgraph::StateSchema {
    let mut schema = langgraph::StateSchema::new();
    // The agent's own keys, and those of its Rust parts (a team's handoffs,
    // a router's classifications, a model route), which get a version only
    // once written.
    let own = [
        MESSAGES_KEY,
        super::nodes::JUMP_KEY,
        super::structured::RESPONSE_KEY,
        PROGRESS_KEY,
        super::multi_agent::KEY,
        super::router::ROUTER_KEY,
        super::middleware::MODEL_ROUTE_KEY,
    ];
    for key in own {
        schema = schema.channel(key, BoxedChannel(channel_of(key)));
    }
    if let Some(frequency) = delta_messages {
        let channel = DeltaChannel::new(messages_delta_reducer_json, Value::Array(Vec::new()));
        if let Ok(channel) = channel.with_snapshot_frequency(frequency) {
            schema = schema.channel(MESSAGES_KEY, channel);
        }
    }
    for field in declared.fields() {
        let channel: Box<dyn Channel> = if declared.is_untracked(field) {
            Box::new(UntrackedValue::new())
        } else {
            typed_channel(field, declared.field(field))
        };
        schema = schema.channel(field, BoxedChannel(channel));
    }
    schema.fallback(|key| is_annotated(key).then(|| channel_of(key)))
}

/// A boxed channel as a channel, for [`langgraph::StateSchema::channel`].
#[derive(Debug, Clone)]
struct BoxedChannel(Box<dyn Channel>);

impl Channel for BoxedChannel {
    fn key(&self) -> &str {
        self.0.key()
    }
    fn set_key(&mut self, key: &str) {
        self.0.set_key(key);
    }
    fn get(&self) -> Option<Value> {
        self.0.get()
    }
    fn is_available(&self) -> bool {
        self.0.is_available()
    }
    fn update(&mut self, values: Vec<Value>) -> Result<bool> {
        self.0.update(values)
    }
    fn consume(&mut self) -> bool {
        self.0.consume()
    }
    fn finish(&mut self) -> bool {
        self.0.finish()
    }
    fn checkpoint(&self) -> Option<Value> {
        self.0.checkpoint()
    }
    fn saved(&self) -> Option<Value> {
        self.0.saved()
    }
    fn snapshot_frequency(&self) -> Option<usize> {
        self.0.snapshot_frequency()
    }
    fn replays_writes(&self) -> bool {
        self.0.replays_writes()
    }
    fn replay(&self, seed: Option<Value>, writes: Vec<Value>) -> Result<Box<dyn Channel>> {
        self.0.replay(seed, writes)
    }
    fn from_checkpoint(&self, checkpoint: Option<Value>) -> Result<Box<dyn Channel>> {
        self.0.from_checkpoint(checkpoint)
    }
    fn copy(&self) -> Box<dyn Channel> {
        self.0.copy()
    }
    fn is_untracked(&self) -> bool {
        self.0.is_untracked()
    }
    fn is_hidden(&self) -> bool {
        self.0.is_hidden()
    }
}

/// A reducer that merges objects key by key, the later value of a key
/// winning: Python's `{**left, **right}`.
pub(crate) fn merge_objects(left: Option<Value>, right: Value) -> Value {
    match (left, right) {
        (Some(Value::Object(mut left)), Value::Object(right)) => {
            left.extend(right);
            Value::Object(left)
        }
        (_, right) => right,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn state() -> AgentState {
        let mut state =
            AgentState { messages: vec![Message::human("hi")], ..AgentState::default() };
        state.data.insert("obj".into(), json!({"a": 1, "b": 2}));
        state.data.insert("plain".into(), json!(5));
        state.data.insert(super::super::structured::RESPONSE_KEY.into(), json!(1));
        state
    }

    fn work(calls: u64) -> Counters {
        Counters { model_calls: calls, ..Counters::default() }
    }

    /// Applying `first` then `second` equals applying their merge.
    fn check(first: AgentUpdate, second: AgentUpdate) {
        let mut sequential = state();
        sequential.apply(first.clone()).unwrap();
        sequential.apply(second.clone()).unwrap();
        let mut merged = first;
        merged.merge(second);
        let mut combined = state();
        combined.apply(merged).unwrap();
        // Messages get fresh identifiers when added; compare the rest.
        let texts =
            |state: &AgentState| state.messages.iter().map(Message::text).collect::<Vec<_>>();
        assert_eq!(texts(&sequential), texts(&combined));
        assert_eq!(sequential.data, combined.data);
        assert_eq!(sequential.run, combined.run);
        assert_eq!(sequential.thread, combined.thread);
        assert_eq!(sequential.finish, combined.finish);
    }

    #[test]
    fn keys_with_reducers_add_up_and_overwrites_replace() {
        fn append(left: Option<Value>, right: Value) -> Value {
            let mut all = match left {
                Some(Value::Array(items)) => items,
                _ => Vec::new(),
            };
            all.extend(right.as_array().cloned().unwrap_or_default());
            Value::Array(all)
        }
        register_reducer("test_pins", append);
        let first = AgentUpdate::default().set("test_pins", ["a"]).unwrap();
        let second = AgentUpdate::default().with_data("test_pins", json!(["b"]));
        // Parallel writes, merged into one update, add up, as applied apart.
        let mut sequential = state();
        sequential.apply(first.clone()).unwrap();
        sequential.apply(second.clone()).unwrap();
        assert_eq!(sequential.data["test_pins"], json!(["a", "b"]));
        let mut merged = first.clone();
        merged.merge(second.clone());
        let mut combined = state();
        combined.apply(merged).unwrap();
        assert_eq!(combined.data, sequential.data);
        // Python's `Overwrite`: replaces, and later writes add to it.
        let clear = AgentUpdate::default().overwrite("test_pins", Vec::<String>::new()).unwrap();
        let mut cleared = sequential.clone();
        cleared.apply(clear.clone()).unwrap();
        assert_eq!(cleared.data["test_pins"], json!([]));
        let mut merged = clear;
        merged.merge(second.clone());
        let mut combined = sequential.clone();
        combined.apply(merged).unwrap();
        assert_eq!(combined.data["test_pins"], json!(["b"]));
    }

    #[test]
    fn merge_equals_sequential_application() {
        let data = |key: &str, value: Value| AgentUpdate::default().with_data(key, value);
        // As in Python, a write replaces the value of a key without a reducer.
        check(data("obj", json!(7)), data("obj", json!({"c": 3, "d": null})));
        check(data("obj", json!({"a": null})), data("obj", json!({"a": 9})));
        check(data("plain", json!({"x": 1})), data("plain", json!(null)));
        // A replaced entry followed by a plain `null`, which is kept.
        let replaced = AgentUpdate::default().set("obj", Value::Null).unwrap();
        check(replaced.clone(), data("obj", json!(null)));
        check(replaced, data("obj", json!({"z": 1, "y": null})));
        // New input in the middle resets the run.
        let before = AgentUpdate {
            work: work(2),
            finish: Some(Finish::Completed),
            messages: vec![Message::ai("done")],
            ..data(super::super::structured::RESPONSE_KEY, json!(2))
        };
        let begin = AgentUpdate {
            begin: true,
            work: work(1),
            messages: vec![Message::human("again")],
            ..AgentUpdate::default()
        };
        check(before, begin.clone());
        check(begin, AgentUpdate { work: work(3), ..AgentUpdate::default() });
    }

    #[test]
    fn writes_replace_values_and_the_thread_is_counted_from_messages() {
        let mut state = state();
        state.apply(AgentUpdate::default().with_data("obj", json!({"c": 3}))).unwrap();
        assert_eq!(state.data["obj"], json!({"c": 3}));
        let reply = AiMessage {
            usage: Some(Usage { input_tokens: 3, output_tokens: 4, ..Usage::default() }),
            ..AiMessage::new("ok")
        };
        let update = AgentUpdate {
            messages: vec![Message::Ai(reply)],
            work: work(1),
            ..AgentUpdate::default()
        };
        state.apply(update).unwrap();
        assert_eq!((state.thread.model_calls, state.thread.usage.total()), (1, 7));
        assert_eq!(state.run.model_calls, 1);
        // The run's bookkeeping is a hidden channel: never saved.
        let channel = channel_of(PROGRESS_KEY);
        assert!(channel.is_hidden() && channel.checkpoint().is_none());
        // Read back, the thread counts again from the messages.
        let back: AgentState =
            serde_json::from_value(serde_json::to_value(&state).unwrap()).unwrap();
        assert_eq!(back.thread, state.thread);
    }

    #[test]
    fn reducer_channels_start_with_python_s_typ() {
        register_reducer("test_total", |left, right| {
            json!(left.and_then(|l| l.as_i64()).unwrap_or(0) + right.as_i64().unwrap_or(0))
        });
        let channel = typed_channel("test_total", Some(&json!({"type": "integer"})));
        assert_eq!(channel.get(), Some(json!(0)));
        let optional = typed_channel("test_total", Some(&json!({"type": ["integer", "null"]})));
        assert_eq!(optional.get().filter(|v| !v.is_null()), None);
    }

    #[test]
    fn new_input_leaves_open_calls_as_python_does() {
        let call = langchain_core::ToolCall {
            extras: Default::default(),
            id: "1".into(),
            name: "t".into(),
            args: json!({}),
        };
        let reply = AiMessage {
            content: vec![langchain_core::ContentBlock::ToolCall(call)],
            ..AiMessage::default()
        };
        let mut state = AgentState { messages: vec![Message::Ai(reply)], ..AgentState::default() };
        let update = AgentUpdate {
            begin: true,
            messages: vec![Message::human("something else")],
            ..AgentUpdate::default()
        };
        state.apply(update).unwrap();
        assert_eq!(state.messages.len(), 2);
        assert!(matches!(state.messages[1], Message::Human { .. }));
    }
}

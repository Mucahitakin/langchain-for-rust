//! What an agent remembers.

use std::collections::BTreeMap;

use langchain_core::{AiMessage, Message, Result, Usage};
use langgraph::{State, add_messages_into, remove_all_messages};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::{Finish, typed_state};

/// Work done so far.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Counters {
    /// Model calls.
    pub model_calls: u64,
    /// Tool calls that were run, by tool.
    pub tool_calls: BTreeMap<String, u64>,
    /// Tokens.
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
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AgentState {
    /// The conversation, without the agent's own system prompt.
    pub messages: Vec<Message>,
    /// Data kept by tools and middleware. Python's `UntrackedValue` fields
    /// ([`RUN_COUNT_KEY`](super::middleware::RUN_COUNT_KEY)) are kept from
    /// step to step but never saved, so they are empty again whenever a run
    /// loads a checkpoint, as after an interrupt.
    #[serde(default, serialize_with = "serialize_tracked")]
    pub data: BTreeMap<String, Value>,
    /// Work since the last user input.
    #[serde(default)]
    pub run: Counters,
    /// Work in the whole conversation.
    #[serde(default)]
    pub thread: Counters,
    /// How the run ended, if it has.
    #[serde(default)]
    pub finish: Option<Finish>,
}

impl AgentState {
    /// The last model reply.
    pub fn last_reply(&self) -> Option<&AiMessage> {
        self.messages.iter().rev().find_map(|message| match message {
            Message::Ai(reply) => Some(reply),
            _ => None,
        })
    }

    /// The structured answer of the current run, if it gave one.
    pub fn structured_response(&self) -> Option<&Value> {
        self.data.get(super::structured::RESPONSE_KEY)?.get("value")
    }

    /// Name of the schema the structured answer follows.
    pub fn structured_response_name(&self) -> Option<&str> {
        self.data.get(super::structured::RESPONSE_KEY)?.get("name")?.as_str()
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
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AgentUpdate {
    /// Replaces the conversation, before `messages` are added; the same as
    /// starting `messages` with
    /// [`remove_all_messages`](langgraph::remove_all_messages)`()`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replace_messages: Option<Vec<Message>>,
    /// Added to the conversation with `add_messages` semantics (see above).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub messages: Vec<Message>,
    /// Merged into the data. An object is merged into an existing object field
    /// by field, with `null` removing a field, so that parallel tools can change
    /// different fields. Anything else replaces the old value.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub data: BTreeMap<String, Value>,
    /// Replaces entries of the data whole, after `data` was merged; `null`
    /// removes one. Typed state is written this way (see
    /// [`set`](Self::set)).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub replace_data: BTreeMap<String, Value>,
    /// Added to the counters.
    #[serde(default)]
    pub work: Counters,
    /// Added to the [thread](AgentState::thread) counters only: work done
    /// before a [`begin`](Self::begin) that [`merge`](Self::merge) combined
    /// into this update, which does not count for the new run.
    #[serde(default, skip_serializing_if = "Counters::is_empty")]
    pub thread_work: Counters,
    /// Marks the run as ended.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish: Option<Finish>,
    /// Marks new user input, which starts a run.
    #[serde(default)]
    pub begin: bool,
}

impl AgentUpdate {
    /// Adds messages.
    pub fn messages(messages: Vec<Message>) -> Self {
        Self { messages, ..Self::default() }
    }

    /// Changes one entry of the data. An object is merged into the old one
    /// (see [`data`](Self::data)); [`set`](Self::set) replaces it instead.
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

    /// Replaces every field of a typed state, such as the type given to
    /// [`AgentBuilder::state_schema`](super::AgentBuilder::state_schema) or
    /// one middleware declares. Other entries of the data stay.
    pub fn set_state<S: Serialize>(self, state: &S) -> Result<Self> {
        typed_state::fields(state)?
            .into_iter()
            .try_fold(self, |update, (key, value)| update.set(key, value))
    }

    /// Combines two updates into one with the same effect as applying this
    /// one and then `next`.
    pub fn merge(&mut self, next: Self) {
        if next.begin {
            // What `begin` resets: the run's counters and finish, and the
            // data that belongs to a run. Work before it still counts for
            // the thread.
            let work = std::mem::take(&mut self.work);
            self.thread_work.add(&work);
            self.finish = None;
            for key in RUN_KEYS {
                self.data.remove(key);
                self.replace_data.remove(key);
            }
            self.begin = true;
        }
        if next.replace_messages.is_some() {
            self.replace_messages = next.replace_messages;
            self.messages.clear();
        }
        self.messages.extend(next.messages);
        for (key, value) in next.data {
            if !value.is_object() {
                // Applied, it is set whatever was there.
                self.replace_data.remove(&key);
                self.data.insert(key, value);
                continue;
            }
            if let Some(replaced) = self.replace_data.get_mut(&key) {
                merge_into(replaced, value);
                continue;
            }
            match self.data.get_mut(&key) {
                Some(Value::Object(old)) => old.extend(value_fields(value)),
                Some(old) => {
                    // An object merged into what this update sets: the
                    // result replaces the entry.
                    let mut merged = std::mem::take(old);
                    merge_into(&mut merged, value);
                    self.data.remove(&key);
                    self.replace_data.insert(key, merged);
                }
                None => {
                    self.data.insert(key, value);
                }
            }
        }
        for (key, value) in next.replace_data {
            self.data.remove(&key);
            self.replace_data.insert(key, value);
        }
        self.work.add(&next.work);
        self.thread_work.add(&next.thread_work);
        self.finish = next.finish.or(self.finish);
    }
}

/// Data that belongs to one run, cleared when new input starts one: a
/// structured answer, its retries, a tool's request to end, and Python's
/// `UntrackedValue` count of `ToolCallLimitMiddleware`.
const RUN_KEYS: [&str; 5] = [
    super::structured::RESPONSE_KEY,
    super::structured::RETRIES_KEY,
    super::nodes::JUMP_KEY,
    super::nodes::TOOL_END_KEY,
    super::middleware::RUN_COUNT_KEY,
];

/// Fields of [`AgentState::data`] that are never saved, Python's
/// `UntrackedValue`s.
const UNTRACKED_KEYS: [&str; 1] = [super::middleware::RUN_COUNT_KEY];

/// Serializes the data without its [`UNTRACKED_KEYS`].
fn serialize_tracked<S: serde::Serializer>(
    data: &BTreeMap<String, Value>,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    use serde::ser::SerializeMap;
    let tracked = data.iter().filter(|(key, _)| !UNTRACKED_KEYS.contains(&key.as_str()));
    let mut map = serializer.serialize_map(None)?;
    for (key, value) in tracked {
        map.serialize_entry(key, value)?;
    }
    map.end()
}

/// The fields of an object value.
fn value_fields(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(fields) => fields,
        _ => Map::new(),
    }
}

impl State for AgentState {
    type Update = AgentUpdate;

    fn apply(&mut self, update: AgentUpdate) -> Result<()> {
        if update.begin {
            self.run = Counters::default();
            self.finish = None;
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
        for (key, value) in update.data {
            if !value.is_object() {
                self.data.insert(key, value);
                continue;
            }
            merge_into(self.data.entry(key).or_insert(Value::Null), value);
        }
        for (key, value) in update.replace_data {
            if value.is_null() {
                self.data.remove(&key);
            } else {
                self.data.insert(key, value);
            }
        }
        self.run.add(&update.work);
        self.thread.add(&update.work);
        self.thread.add(&update.thread_work);
        self.finish = update.finish.or(self.finish);
        Ok(())
    }
}

/// Merges `value` into `entry` the way [`AgentUpdate::data`] is applied: an
/// object field by field, with `null` removing a field; anything else replaces.
fn merge_into(entry: &mut Value, value: Value) {
    let Value::Object(fields) = value else {
        *entry = value;
        return;
    };
    if !entry.is_object() {
        *entry = Value::Object(Map::new());
    }
    if let Value::Object(old) = entry {
        for (field, value) in fields {
            if value.is_null() {
                old.remove(&field);
            } else {
                old.insert(field, value);
            }
        }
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
        state.data.insert(super::super::structured::RESPONSE_KEY.into(), json!({"value": 1}));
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
    fn merge_equals_sequential_application() {
        let data = |key: &str, value: Value| AgentUpdate::default().with_data(key, value);
        // An object merged onto a plain value set before.
        check(data("obj", json!(7)), data("obj", json!({"c": 3, "d": null})));
        // A plain value onto an object; nulls inside objects remove fields.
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
            ..data(super::super::structured::RESPONSE_KEY, json!({"value": 2}))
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
    fn new_input_leaves_open_calls_as_python_does() {
        let call = langchain_core::ToolCall { id: "1".into(), name: "t".into(), args: json!({}) };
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

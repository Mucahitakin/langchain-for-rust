//! What an agent remembers.

use std::collections::{BTreeMap, HashSet};

use langchain_core::{AiMessage, ContentBlock, Message, Result, ToolMessage, Usage};
use langgraph::State;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::Finish;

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
    pub(super) fn add(&mut self, other: &Self) {
        self.model_calls += other.model_calls;
        self.usage.accumulate(other.usage);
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
    /// Data kept by tools and middleware.
    #[serde(default)]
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

    /// Providers reject a call without a result. Calls can be left open when a
    /// user writes something else instead of approving them.
    fn close_open_calls(&mut self) {
        let Some(index) = self.messages.iter().rposition(|m| matches!(m, Message::Ai(_))) else {
            return;
        };
        let (Message::Ai(reply), rest) = (&self.messages[index], &self.messages[index + 1..])
        else {
            return;
        };
        let results: Vec<&str> = rest
            .iter()
            .map_while(|message| match message {
                Message::Tool(result) => Some(result.tool_call_id.as_str()),
                _ => None,
            })
            .collect();
        // Results have to follow the calls directly.
        let end = index + 1 + results.len();
        let answered: HashSet<&str> = results.into_iter().collect();
        let closed: Vec<Message> = reply
            .content
            .iter()
            .filter_map(|block| match block {
                ContentBlock::ToolCall(call) => Some((&call.id, &call.name)),
                ContentBlock::InvalidToolCall { id, name, .. } => Some((id, name)),
                _ => None,
            })
            .filter(|(id, _)| !answered.contains(id.as_str()))
            .map(|(id, name)| {
                Message::Tool(ToolMessage {
                    tool_call_id: id.clone(),
                    name: name.clone(),
                    content: "cancelled: this call was not run".into(),
                    is_error: true,
                })
            })
            .collect();
        self.messages.splice(end..end, closed);
    }
}

/// A change to [`AgentState`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AgentUpdate {
    /// Replaces the conversation, before `messages` are added.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replace_messages: Option<Vec<Message>>,
    /// Added to the conversation.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub messages: Vec<Message>,
    /// Merged into the data. An object is merged into an existing object field
    /// by field, with `null` removing a field, so that parallel tools can change
    /// different fields. Anything else replaces the old value.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub data: BTreeMap<String, Value>,
    /// Added to the counters.
    #[serde(default)]
    pub work: Counters,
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

    /// Changes one entry of the data.
    #[must_use]
    pub fn with_data(mut self, key: impl Into<String>, value: Value) -> Self {
        self.data.insert(key.into(), value);
        self
    }

    /// Combines two updates into one with the same effect.
    pub fn merge(&mut self, next: Self) {
        if next.replace_messages.is_some() {
            self.replace_messages = next.replace_messages;
            self.messages.clear();
        }
        self.messages.extend(next.messages);
        for (key, value) in next.data {
            match (self.data.get_mut(&key), value) {
                (Some(Value::Object(old)), Value::Object(new)) => old.extend(new),
                (_, value) => {
                    self.data.insert(key, value);
                }
            }
        }
        self.work.add(&next.work);
        self.finish = next.finish.or(self.finish);
    }
}

impl State for AgentState {
    type Update = AgentUpdate;

    fn apply(&mut self, update: AgentUpdate) -> Result<()> {
        if update.begin {
            self.run = Counters::default();
            self.finish = None;
            self.close_open_calls();
        }
        if let Some(messages) = update.replace_messages {
            self.messages = messages;
        }
        self.messages.extend(update.messages);
        for (key, value) in update.data {
            let Value::Object(fields) = value else {
                self.data.insert(key, value);
                continue;
            };
            let entry = self.data.entry(key).or_insert_with(|| Value::Object(Default::default()));
            if !entry.is_object() {
                *entry = Value::Object(Default::default());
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
        self.run.add(&update.work);
        self.thread.add(&update.work);
        self.finish = update.finish.or(self.finish);
        Ok(())
    }
}

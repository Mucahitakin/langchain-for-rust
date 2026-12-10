//! State of a plain conversation.

use langchain_core::{Message, Result};
use serde::{Deserialize, Serialize};

use crate::State;
use crate::graph::add_messages_into;

/// A conversation that nodes add to, LangGraph's `MessagesState`.
///
/// Its update is a list of messages merged with [`add_messages`](crate::add_messages): a message
/// whose id is already in the conversation replaces it, a
/// [`Message::Remove`] removes one (or, with
/// [`REMOVE_ALL_MESSAGES`](crate::REMOVE_ALL_MESSAGES), all earlier ones),
/// and any other message is appended. Messages get an id when they are
/// added.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MessagesState {
    /// Oldest first.
    pub messages: Vec<Message>,
}

impl State for MessagesState {
    type Update = Vec<Message>;

    fn apply(&mut self, update: Self::Update) -> Result<()> {
        add_messages_into(&mut self.messages, update)
    }
}

//! State of a plain conversation.

use langchain_core::{Message, Result};
use serde::{Deserialize, Serialize};

use crate::State;

/// A conversation that nodes append to.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MessagesState {
    /// Oldest first.
    pub messages: Vec<Message>,
}

impl State for MessagesState {
    type Update = Vec<Message>;

    fn apply(&mut self, update: Self::Update) -> Result<()> {
        self.messages.extend(update);
        Ok(())
    }
}

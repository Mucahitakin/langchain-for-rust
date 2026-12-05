//! Values for a template.

use std::collections::HashMap;

use crate::messages::Message;

/// Text variables and message lists used to fill a template.
#[derive(Debug, Clone, Default)]
pub struct PromptArgs {
    pub(super) text: HashMap<String, String>,
    pub(super) messages: HashMap<String, Vec<Message>>,
}

impl PromptArgs {
    /// Creates an empty set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets a text variable.
    #[must_use]
    pub fn text(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.text.insert(name.into(), value.into());
        self
    }

    /// Sets the messages for a placeholder.
    #[must_use]
    pub fn messages(mut self, name: impl Into<String>, value: Vec<Message>) -> Self {
        self.messages.insert(name.into(), value);
        self
    }
}

impl<K: Into<String>, V: Into<String>, const N: usize> From<[(K, V); N]> for PromptArgs {
    fn from(pairs: [(K, V); N]) -> Self {
        Self {
            text: pairs.into_iter().map(|(k, v)| (k.into(), v.into())).collect(),
            messages: HashMap::new(),
        }
    }
}

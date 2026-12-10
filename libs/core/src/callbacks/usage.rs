//! Token usage by model, LangChain's `UsageMetadataCallbackHandler`.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
use serde::Deserialize as _;

use super::{CallbackHandler, StreamEvent};
use crate::Result;
use crate::messages::{AiMessage, Usage};

/// Adds up the token usage of every chat model call it sees, by model name:
/// LangChain's `UsageMetadataCallbackHandler`.
///
/// Attach it to a run's callbacks (for example LangGraph's
/// `RunConfig::with_callback`); after the run,
/// [`usage_metadata`](Self::usage_metadata) holds the totals. As in
/// LangChain, the model name is the reply's `response_metadata["model_name"]`
/// (never [`AiMessage::model`]); replies without one, or without usage, are
/// not counted.
///
/// ```
/// use langchain_core::callbacks::get_usage_metadata_callback;
///
/// let usage = get_usage_metadata_callback();
/// // ... run with `usage.clone()` among the callbacks ...
/// assert!(usage.usage_metadata().is_empty());
/// ```
#[derive(Debug, Default)]
pub struct UsageMetadataCallbackHandler {
    usage: Mutex<BTreeMap<String, Usage>>,
}

impl UsageMetadataCallbackHandler {
    /// A handler with no usage yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Usage so far, by model name, LangChain's `usage_metadata`.
    pub fn usage_metadata(&self) -> BTreeMap<String, Usage> {
        self.usage.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Adds the usage of one reply, as the handler does on
    /// `on_chat_model_end`.
    pub fn record(&self, reply: &AiMessage) {
        let name = reply
            .response_metadata
            .get("model_name")
            .and_then(serde_json::Value::as_str)
            .filter(|name| !name.is_empty());
        let (Some(usage), Some(name)) = (&reply.usage, name) else { return };
        let mut totals = self.usage.lock().unwrap_or_else(PoisonError::into_inner);
        match totals.get_mut(name) {
            Some(total) => total.accumulate(usage),
            None => {
                totals.insert(name.to_owned(), usage.clone());
            }
        }
    }
}

#[async_trait]
impl CallbackHandler for UsageMetadataCallbackHandler {
    async fn on_chat_model_end(&self, event: &StreamEvent) -> Result<()> {
        if let Some(output) = &event.data.output
            && let Ok(reply) = AiMessage::deserialize(output)
        {
            self.record(&reply);
        }
        Ok(())
    }
}

/// A new [`UsageMetadataCallbackHandler`], LangChain's
/// `get_usage_metadata_callback`. Python's context manager registers it for
/// every run in its block; here, add it to the callbacks of the runs to
/// count and read [`usage_metadata`](UsageMetadataCallbackHandler::usage_metadata)
/// afterwards.
pub fn get_usage_metadata_callback() -> Arc<UsageMetadataCallbackHandler> {
    Arc::new(UsageMetadataCallbackHandler::new())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;
    use crate::callbacks::{EventData, EventType};

    fn reply(model: &str, input: u64, output: u64) -> AiMessage {
        let mut reply = AiMessage::new("x");
        reply.response_metadata.insert("model_name".into(), model.into());
        reply.usage = Some(Usage::new(input, output).with_cache_read(1));
        reply
    }

    #[tokio::test]
    async fn adds_usage_by_model_name() {
        let handler = get_usage_metadata_callback();
        for message in [reply("a", 10, 5), reply("b", 1, 1), reply("a", 2, 3)] {
            let event = StreamEvent {
                event: EventType::OnChatModelEnd,
                name: "m".into(),
                run_id: "r".into(),
                parent_ids: Vec::new(),
                tags: Vec::new(),
                metadata: serde_json::Map::new(),
                data: EventData::output(serde_json::to_value(&message).unwrap()),
            };
            handler.on_event(&event).await.unwrap();
        }
        // Without usage or a model name, a reply is not counted.
        handler.record(&AiMessage::new("no usage"));
        // `AiMessage::model` is not a model name: Python reads only
        // `response_metadata["model_name"]`.
        let mut model_only = AiMessage::new("x");
        model_only.model = Some("c".into());
        model_only.usage = Some(Usage::new(1, 1));
        handler.record(&model_only);
        let totals = handler.usage_metadata();
        assert_eq!(totals.len(), 2);
        assert_eq!(
            serde_json::to_value(&totals["a"]).unwrap(),
            json!({"input_tokens": 12, "output_tokens": 8, "total_tokens": 20,
                   "input_token_details": {"cache_read": 2}})
        );
        assert_eq!(totals["b"].total(), 2);
    }
}

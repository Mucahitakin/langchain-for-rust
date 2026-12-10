//! Run ids of chat model calls and the message ids made from them, as
//! LangChain's `BaseChatModel` assigns them.

use std::future::Future;

use super::{ChatModel, ChatRequest};
use crate::Result;
use crate::messages::AiMessage;
use crate::utils::uuid4;

/// Prefix of ids made from a run id, Python's `LC_ID_PREFIX` (`"lc_run-"`).
pub const LC_ID_PREFIX: &str = "lc_run-";

/// Prefix of ids LangChain generates, Python's `LC_AUTO_PREFIX` (`"lc_"`).
pub const LC_AUTO_PREFIX: &str = "lc_";

tokio::task_local! {
    static RUN_ID: String;
}

/// Runs `future` as the chat model run `run_id`: inside it,
/// [`current_run_id`] returns `run_id`, so the reply ids made by
/// [`invoke_chat_model`] and by streams (`lc_run-<run id>`) name this run,
/// as Python's ids name the run of the callback manager. Code that traces a
/// model call (such as LangGraph's run events) wraps the call with the run
/// id of its events.
pub async fn with_run_id<F: Future>(run_id: impl Into<String>, future: F) -> F::Output {
    RUN_ID.scope(run_id.into(), future).await
}

/// The id of the chat model run being executed, if a caller set one with
/// [`with_run_id`].
pub fn current_run_id() -> Option<String> {
    RUN_ID.try_with(Clone::clone).ok()
}

/// The current run id, or a new one (a random UUID) when there is none:
/// Python creates a run, with a fresh id, for every call.
pub fn run_id_or_new() -> String {
    current_run_id().unwrap_or_else(uuid4)
}

/// Whether `id` was given by the provider, Python's `_provider_message_id`:
/// not empty and not starting with `lc_` (which includes `lc_run-`).
pub fn is_provider_message_id(id: &str) -> bool {
    !id.is_empty() && !id.starts_with(LC_AUTO_PREFIX)
}

/// Whether a reply with this id gets one made from the run id, Python's
/// `_needs_reply_id`: it has none, or an auto-generated one (`lc_…` but not
/// `lc_run-…`).
pub fn needs_reply_id(id: Option<&str>) -> bool {
    match id {
        None => true,
        Some(id) => id.starts_with(LC_AUTO_PREFIX) && !id.starts_with(LC_ID_PREFIX),
    }
}

/// The id of streamed chunks of run `run_id`, Python's
/// `"-".join((LC_ID_PREFIX, str(run_id)))`: `lc_run--<run id>`.
pub fn stream_message_id(run_id: &str) -> String {
    format!("{LC_ID_PREFIX}-{run_id}")
}

/// The id of generation `index` of run `run_id`, Python's
/// `f"{LC_ID_PREFIX}-{run_id}-{idx}"`: `lc_run--<run id>-<index>`.
pub fn generation_message_id(run_id: &str, index: usize) -> String {
    format!("{LC_ID_PREFIX}-{run_id}-{index}")
}

/// Calls [`ChatModel::generate`] as LangChain's `BaseChatModel.invoke` does
/// with ids: the call runs as the current run (or a new one), and a reply
/// without a provider id (see [`needs_reply_id`]) gets
/// `lc_run--<run id>-0`.
pub async fn invoke_chat_model<M: ChatModel + ?Sized>(
    model: &M,
    request: &ChatRequest,
) -> Result<AiMessage> {
    let run_id = run_id_or_new();
    let mut reply = with_run_id(run_id.clone(), model.generate(request)).await?;
    if needs_reply_id(reply.id.as_deref()) {
        reply.id = Some(generation_message_id(&run_id, 0));
    }
    Ok(reply)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::testing::FakeChatModel;

    #[test]
    fn classifies_ids_like_python() {
        assert!(needs_reply_id(None));
        assert!(needs_reply_id(Some("lc_abc")));
        assert!(!needs_reply_id(Some("lc_run--1")));
        assert!(!needs_reply_id(Some("msg_1")));
        assert!(!needs_reply_id(Some("")));
        assert!(is_provider_message_id("msg_1"));
        assert!(!is_provider_message_id("lc_run--1"));
        assert!(!is_provider_message_id(""));
        assert_eq!(stream_message_id("r"), "lc_run--r");
        assert_eq!(generation_message_id("r", 0), "lc_run--r-0");
    }

    #[tokio::test]
    async fn invoke_assigns_run_ids() {
        let model = FakeChatModel::new([
            Ok(AiMessage::new("a")),
            Ok(AiMessage { id: Some("msg_1".into()), ..AiMessage::new("b") }),
            Ok(AiMessage::new("c")),
        ]);
        let request = ChatRequest::default();
        let reply = with_run_id("run-1", invoke_chat_model(&model, &request)).await.unwrap();
        assert_eq!(reply.id.as_deref(), Some("lc_run--run-1-0"));
        let reply = invoke_chat_model(&model, &request).await.unwrap();
        assert_eq!(reply.id.as_deref(), Some("msg_1"));
        assert!(current_run_id().is_none());
        let reply = invoke_chat_model(&model, &request).await.unwrap();
        assert!(reply.id.unwrap().starts_with("lc_run--"));
    }
}

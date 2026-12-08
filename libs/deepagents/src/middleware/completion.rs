//! Telling code that the agent is done.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;
use langchain::agents::middleware::{Hook, Middleware};
use langchain::agents::{AgentState, Finish};
use langchain::{AiMessage, Result};
use langgraph::Context;

/// How a run ended.
#[derive(Debug, Clone, PartialEq)]
pub struct Completion {
    /// Why it ended.
    pub status: Finish,
    /// The last reply of the model.
    pub message: Option<AiMessage>,
    /// Thread of the conversation, if it is saved.
    pub thread_id: Option<String>,
}

type Callback = dyn Fn(Completion) -> Pin<Box<dyn Future<Output = ()> + Send>> + Send + Sync;

/// Calls a function when the agent finishes a run: with an answer, at a limit,
/// or stopped by middleware.
///
/// It is not called when a run pauses for approval (it is when the resumed run
/// ends) or fails with an error. Like every hook, it can be called again when
/// a run that failed afterwards is retried. The run waits for the function, so
/// keep it short or spawn the work.
#[derive(Clone)]
pub struct CompletionCallback(Arc<Callback>);

impl CompletionCallback {
    /// Creates the middleware.
    pub fn new<F, Fut>(callback: F) -> Self
    where
        F: Fn(Completion) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        Self(Arc::new(move |completion| Box::pin(callback(completion))))
    }
}

#[async_trait]
impl Middleware for CompletionCallback {
    fn hooks(&self) -> langchain::agents::middleware::Hooks {
        langchain::agents::middleware::Hooks::NONE.with_after_agent()
    }

    async fn after_agent(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        let completion = Completion {
            status: state.finish.unwrap_or(Finish::Stopped),
            message: state.last_reply().cloned(),
            thread_id: context.thread_id().map(str::to_owned),
        };
        (self.0)(completion).await;
        Ok(Hook::default())
    }
}

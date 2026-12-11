//! Helpers for scripted runs.

#![allow(dead_code, clippy::unwrap_used)]

use std::path::PathBuf;
use std::sync::Arc;

use langchain::testing::FakeChatModel;
use langchain::{AiMessage, ChatModel, ChatRequest, ContentBlock, Message, Result, ToolCall};
use serde_json::Value;

pub fn says(text: &str) -> Result<AiMessage> {
    Ok(AiMessage::new(text))
}

pub fn calls(calls: &[(&str, Value)]) -> Result<AiMessage> {
    let call = |(i, (name, args)): (usize, &(&str, Value))| {
        ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: format!("c{i}"),
            name: (*name).to_owned(),
            args: args.clone(),
        })
    };
    Ok(AiMessage { content: calls.iter().enumerate().map(call).collect(), ..Default::default() })
}

pub fn fake(replies: Vec<Result<AiMessage>>) -> Arc<FakeChatModel> {
    Arc::new(FakeChatModel::new(replies))
}

/// Tool results with a mark for failures.
pub fn results(messages: &[Message]) -> Vec<String> {
    let result = |message: &Message| match message {
        Message::Tool(result) if result.is_error => Some(format!("! {}", result.content)),
        Message::Tool(result) => Some(result.content.clone()),
        _ => None,
    };
    messages.iter().filter_map(result).collect()
}

/// The contents of the `files` state, Python's `FileData` dictionaries.
pub fn contents(files: &Value) -> Value {
    let files = files.as_object().unwrap();
    files.iter().map(|(path, data)| (path.clone(), data["content"].clone())).collect()
}

/// A model with another name, accepted media, or a delay before each reply.
pub struct Wrapped {
    pub inner: Arc<FakeChatModel>,
    pub provider: String,
    pub name: String,
    pub media: Vec<String>,
    pub delay: std::time::Duration,
}

impl Wrapped {
    pub fn new(inner: Arc<FakeChatModel>) -> Self {
        Self {
            inner,
            provider: "fake".into(),
            name: "fake".into(),
            media: Vec::new(),
            delay: std::time::Duration::ZERO,
        }
    }

    pub fn named(mut self, provider: &str, name: &str) -> Self {
        self.provider = provider.into();
        self.name = name.into();
        self
    }

    pub fn accepting(mut self, media_type: &str) -> Self {
        self.media.push(media_type.into());
        self
    }

    pub fn slow(mut self, delay: std::time::Duration) -> Self {
        self.delay = delay;
        self
    }
}

#[async_trait::async_trait]
impl ChatModel for Wrapped {
    fn provider(&self) -> &str {
        &self.provider
    }

    fn model_name(&self) -> &str {
        &self.name
    }

    fn supports_media(&self, media_type: &str) -> bool {
        self.media.iter().any(|m| m == media_type)
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        tokio::time::sleep(self.delay).await;
        self.inner.generate(request).await
    }
}

type Script = dyn Fn(&ChatRequest) -> Result<AiMessage> + Send + Sync;

/// A model whose replies are computed from the request, and that records them.
pub struct Scripted {
    script: Box<Script>,
    pub requests: std::sync::Mutex<Vec<ChatRequest>>,
}

impl Scripted {
    pub fn new(
        script: impl Fn(&ChatRequest) -> Result<AiMessage> + Send + Sync + 'static,
    ) -> Arc<Self> {
        Arc::new(Self { script: Box::new(script), requests: Default::default() })
    }

    pub fn requests(&self) -> Vec<ChatRequest> {
        self.requests.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl ChatModel for Scripted {
    fn provider(&self) -> &str {
        "fake"
    }

    fn model_name(&self) -> &str {
        "scripted"
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        self.requests.lock().unwrap().push(request.clone());
        (self.script)(request)
    }
}

/// Results of tools in a request, newest last.
pub fn tool_results(request: &ChatRequest) -> Vec<String> {
    results(&request.messages)
}

/// Number of model replies in a request.
pub fn turns(request: &ChatRequest) -> usize {
    request.messages.iter().filter(|m| matches!(m, Message::Ai(_))).count()
}

/// A directory that is deleted at the end.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new() -> Self {
        let path = std::env::temp_dir().join(format!("deepagents-{:016x}", fastrand::u64(..)));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

//! Moving long text out of the conversation.

use std::sync::Arc;

use async_trait::async_trait;
use langchain::agents::middleware::{
    Archive, Middleware, NextTool, ToolRequest, estimate_text_tokens, transcript,
};
use langchain::agents::{AgentState, AgentUpdate, ToolOutput};
use langchain::{ContentBlock, Message, Result};
use langgraph::Context;

use super::FILE_TOOLS;
use crate::VirtualPath;
use crate::backends::{Backend, Run, artifacts_path};

/// Moves long tool results and replaced messages into files the agent can read,
/// below the backend's [artifacts root](Backend::artifacts_root).
#[derive(Clone)]
pub struct Offload {
    backend: Arc<dyn Backend>,
    max_result_tokens: usize,
}

impl Offload {
    /// Moves results of more than 20,000 estimated tokens.
    pub fn new(backend: Arc<dyn Backend>) -> Self {
        Self { backend, max_result_tokens: 20_000 }
    }

    /// Sets the longest result that stays in the conversation.
    #[must_use]
    pub fn with_max_result_tokens(mut self, tokens: usize) -> Self {
        self.max_result_tokens = tokens;
        self
    }
}

#[async_trait]
impl Middleware for Offload {
    fn hooks(&self) -> langchain::agents::middleware::Hooks {
        langchain::agents::middleware::Hooks::NONE.with_wrap_tool_call()
    }

    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        let (state, context) = (Arc::clone(&request.state), request.context.clone());
        // File tools limit their output themselves.
        let exempt = FILE_TOOLS.contains(&request.call.name.as_str());
        let mut output = next.run(request).await?;
        if exempt || estimate_text_tokens(&output.content) <= self.max_result_tokens {
            return Ok(output);
        }
        // Named by the graph and not by the model.
        let name = format!("large_tool_results/{}", context.task_id());
        let path = VirtualPath::parse(&artifacts_path(&*self.backend, &name))?;
        let head: Vec<&str> = output.content.lines().take(10).collect();
        let head = head.join("\n");
        let head = head[..head.floor_char_boundary(2000)].to_owned();
        let content = std::mem::take(&mut output.content);
        let run = Run { state: &state, context: &context };
        // Replacing is safe: the name is unique, and the tool may be running again.
        let saved = self.backend.write(&path, content, true, run).await;
        output.content = match saved {
            Ok(update) => {
                output.update.merge(update);
                format!("The result was too long and is in {path}. It begins with:\n{head}")
            }
            Err(_) => {
                format!("The result was too long and could not be saved. It begins with:\n{head}")
            }
        };
        // A multimodal result keeps its other blocks, such as images, after the note.
        if !output.content_blocks.is_empty() {
            output.content_blocks.retain(|block| !matches!(block, ContentBlock::Text { .. }));
            output.content_blocks.insert(0, ContentBlock::text(output.content.clone()));
        }
        Ok(output)
    }
}

#[async_trait]
impl Archive for Offload {
    async fn save(
        &self,
        messages: &[Message],
        state: &AgentState,
        context: &Context,
    ) -> Result<(AgentUpdate, String)> {
        let name = format!("conversation_history/{}.md", context.task_id());
        let path = VirtualPath::parse(&artifacts_path(&*self.backend, &name))?;
        let run = Run { state, context };
        let update = self.backend.write(&path, transcript(messages), true, run).await?;
        Ok((update, format!("The original messages are in {path}.")))
    }
}

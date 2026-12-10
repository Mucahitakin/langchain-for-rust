//! Closing tool calls that never got a result.

use std::collections::HashSet;

use async_trait::async_trait;
use langchain::agents::middleware::{Hook, Middleware};
use langchain::agents::{AgentState, AgentUpdate};
use langchain::{ContentBlock, Message, Result, ToolMessage};
use langgraph::Context;

/// Gives every tool call in the conversation a result before the model is
/// called, because providers reject calls without one.
///
/// Calls stay open when a run was interrupted or cancelled, or failed between
/// the model's reply and its tools. Each open call gets a result that says it
/// was cancelled, right after the results the reply did get.
#[derive(Debug, Clone, Copy, Default)]
pub struct PatchToolCalls;

/// The conversation with results for open calls, if any were open.
pub fn patch_tool_calls(messages: &[Message]) -> Option<Vec<Message>> {
    let mut patched = Vec::with_capacity(messages.len());
    let mut changed = false;
    let mut index = 0;
    while let Some(message) = messages.get(index) {
        patched.push(message.clone());
        index += 1;
        let Message::Ai(reply) = message else { continue };
        let mut answered = HashSet::new();
        while let Some(Message::Tool(result)) = messages.get(index) {
            answered.insert(result.tool_call_id.as_str());
            patched.push(Message::Tool(result.clone()));
            index += 1;
        }
        for block in &reply.content {
            let (id, name) = match block {
                ContentBlock::ToolCall(call) => (&call.id, &call.name),
                ContentBlock::InvalidToolCall { id, name, .. } => (id, name),
                _ => continue,
            };
            if answered.insert(id.as_str()) {
                changed = true;
                patched.push(Message::Tool(ToolMessage {
                    tool_call_id: id.clone(),
                    name: name.clone(),
                    content: format!(
                        "Tool call {name} with id {id} was cancelled: it was not run."
                    ),
                    content_blocks: Vec::new(),
                    is_error: true,
                    artifact: None,
                    ..ToolMessage::default()
                }));
            }
        }
    }
    changed.then_some(patched)
}

#[async_trait]
impl Middleware for PatchToolCalls {
    fn name(&self) -> String {
        "PatchToolCallsMiddleware".into()
    }

    fn hooks(&self) -> langchain::agents::middleware::Hooks {
        langchain::agents::middleware::Hooks::NONE.with_before_model()
    }

    async fn before_model(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        let update = patch_tool_calls(&state.messages).map(|messages| AgentUpdate {
            replace_messages: Some(messages),
            ..AgentUpdate::default()
        });
        Ok(Hook::from(update.unwrap_or_default()))
    }
}

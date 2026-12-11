//! Replacing content that a model cannot read.

use async_trait::async_trait;
use base64::Engine;
use langchain::agents::middleware::{Middleware, ModelRequest, NextModel};
use langchain::{AiMessage, ChatModel, ContentBlock, Message, Result};

/// Characters of text-like content shown in a preview.
const PREVIEW: usize = 2000;

/// Replaces images and other media in the request that the model does not
/// accept, according to [`ChatModel::supports_media`], with a short text that
/// says what was left out. Text-like media, such as JSON, are shown in part.
///
/// Only the request changes; the saved conversation keeps the content.
#[derive(Debug, Clone, Copy, Default)]
pub struct UnsupportedContent;

fn is_text(media_type: &str) -> bool {
    media_type.starts_with("text/")
        || matches!(media_type, "application/json" | "application/xml" | "application/yaml")
}

/// A text block in place of media the model cannot read.
fn preview(media_type: &str, data: Option<&str>) -> ContentBlock {
    let bytes = data.and_then(|data| base64::engine::general_purpose::STANDARD.decode(data).ok());
    let mut text = match &bytes {
        Some(bytes) => format!(
            "[{media_type} content of {} bytes was left out: this model cannot read it]",
            bytes.len()
        ),
        None => format!("[{media_type} content was left out: this model cannot read it]"),
    };
    if let Some(bytes) = bytes.filter(|_| is_text(media_type)) {
        let content = String::from_utf8_lossy(&bytes);
        let end = content.floor_char_boundary(PREVIEW);
        text.push_str("\nIt begins with:\n");
        text.push_str(&content[..end]);
    }
    ContentBlock::text(text)
}

/// Replaces what the model cannot read; returns how many blocks were replaced.
pub fn replace_unsupported(model: &dyn ChatModel, messages: &mut [Message]) -> usize {
    let mut replaced = 0;
    for message in messages {
        let content = match message {
            Message::Human { content, .. } => content,
            Message::Tool(result) => &mut result.content_blocks,
            _ => continue,
        };
        for block in content.iter_mut() {
            let (media_type, data) = match (&*block, block.data()) {
                (_, Some(d)) if d.base64.is_some() && d.mime_type.is_some() => {
                    (d.mime_type.clone().unwrap_or_default(), d.base64.clone())
                }
                // An image given by URL or file id.
                (ContentBlock::Image(_), Some(_)) => ("image/*".into(), None),
                (_, Some(d)) => match &d.mime_type {
                    Some(media_type) => (media_type.clone(), None),
                    None => continue,
                },
                _ => continue,
            };
            if !model.supports_media(&media_type) {
                *block = preview(&media_type, data.as_deref());
                replaced += 1;
            }
        }
    }
    replaced
}

#[async_trait]
impl Middleware for UnsupportedContent {
    fn name(&self) -> String {
        "UnsupportedContentMiddleware".into()
    }

    fn hooks(&self) -> langchain::agents::middleware::Hooks {
        langchain::agents::middleware::Hooks::NONE
    }

    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        replace_unsupported(&*request.model, &mut request.chat.messages);
        next.run(request).await
    }
}

//! Media kept in files under `/blobs` instead of in the conversation.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use base64::Engine;
use langchain::messages::ImageSource;
use langchain::{ContentBlock, Message};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::VirtualPath;
use crate::backends::{Backend, Run};

/// Marks a reference in a [`ContentBlock::Provider`] block. Providers drop
/// such blocks, so a reference that was not restored is never sent.
pub(crate) const PROVIDER: &str = "deepagents";

/// Entries kept in memory before the cache starts over.
const CACHED: usize = 32;

/// Saves content under `/blobs/<sha256>` and returns the path. `None` if the
/// backend cannot keep it outside the agent's state, where it would gain nothing.
pub(crate) async fn store(backend: &dyn Backend, bytes: Vec<u8>, run: Run<'_>) -> Option<String> {
    let digest = Sha256::digest(&bytes);
    let hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
    let path = VirtualPath::parse(&format!("/blobs/{hex}")).ok()?;
    if let Ok(Some(_)) = backend.read_bytes(&path, run).await {
        return Some(path.as_str().to_owned());
    }
    match backend.write_bytes(&path, bytes, true, run).await {
        Ok(update) if update == Default::default() => Some(path.as_str().to_owned()),
        _ => None,
    }
}

/// A block that stands for stored media.
pub(crate) fn reference(blob: &str, media_type: &str) -> ContentBlock {
    ContentBlock::Provider {
        provider: PROVIDER.into(),
        data: json!({ "blob": blob, "media_type": media_type }),
    }
}

/// A block with the content itself.
pub(crate) fn inline(media_type: &str, data: String) -> ContentBlock {
    if media_type.starts_with("image/") {
        ContentBlock::Image { source: ImageSource::Base64 { media_type: media_type.into(), data } }
    } else {
        ContentBlock::Media { media_type: media_type.into(), data }
    }
}

/// Base64 of blobs that were used recently.
#[derive(Clone, Default)]
pub(crate) struct Cache(Arc<Mutex<HashMap<String, String>>>);

impl Cache {
    fn get(&self, blob: &str) -> Option<String> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).get(blob).cloned()
    }

    fn put(&self, blob: &str, data: String) {
        let mut cache = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if cache.len() >= CACHED {
            cache.clear();
        }
        cache.insert(blob.to_owned(), data);
    }

    /// Replaces inline media in user messages with references. Returns the
    /// messages if anything changed.
    pub(crate) async fn offload(
        &self,
        backend: &dyn Backend,
        messages: &[Message],
        run: Run<'_>,
    ) -> Option<Vec<Message>> {
        let mut changed = false;
        let mut result = Vec::with_capacity(messages.len());
        for message in messages {
            let Message::Human { content, name } = message else {
                result.push(message.clone());
                continue;
            };
            let mut blocks = Vec::with_capacity(content.len());
            for block in content {
                let (media_type, data) = match block {
                    ContentBlock::Image { source: ImageSource::Base64 { media_type, data } }
                    | ContentBlock::Media { media_type, data } => (media_type, data),
                    other => {
                        blocks.push(other.clone());
                        continue;
                    }
                };
                let bytes = base64::engine::general_purpose::STANDARD.decode(data).ok();
                let stored = match bytes {
                    Some(bytes) => store(backend, bytes, run).await,
                    None => None,
                };
                match stored {
                    Some(blob) => {
                        self.put(&blob, data.clone());
                        blocks.push(reference(&blob, media_type));
                        changed = true;
                    }
                    None => blocks.push(block.clone()),
                }
            }
            result.push(Message::Human { content: blocks, name: name.clone() });
        }
        changed.then_some(result)
    }

    /// Puts the content back in place of references, before a model call.
    pub(crate) async fn restore(
        &self,
        backend: &dyn Backend,
        messages: &mut [Message],
        run: Run<'_>,
    ) {
        for message in messages {
            let Message::Human { content, .. } = message else { continue };
            for block in content.iter_mut() {
                let ContentBlock::Provider { provider, data } = block else { continue };
                if provider != PROVIDER {
                    continue;
                }
                let field = |name: &str| data.get(name).and_then(Value::as_str).map(str::to_owned);
                let (Some(blob), Some(media_type)) = (field("blob"), field("media_type")) else {
                    continue;
                };
                let found = match self.get(&blob) {
                    Some(data) => Some(data),
                    None => self.load(backend, &blob, run).await,
                };
                *block = match found {
                    Some(data) => inline(&media_type, data),
                    None => ContentBlock::text(format!(
                        "[{blob} ({media_type}) is no longer available]"
                    )),
                };
            }
        }
    }

    async fn load(&self, backend: &dyn Backend, blob: &str, run: Run<'_>) -> Option<String> {
        let path = VirtualPath::parse(blob).ok()?;
        let bytes = backend.read_bytes(&path, run).await.ok()??;
        let data = base64::engine::general_purpose::STANDARD.encode(bytes);
        self.put(blob, data.clone());
        Some(data)
    }
}

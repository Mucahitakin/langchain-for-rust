//! Content lists of typed chunks, as `ChatMistralAI` reads them
//! ([`Compatibility::typed_content_lists`](crate::Compatibility::typed_content_lists)):
//! `text`, `thinking` (a list of text chunks) and `reference` (cited text)
//! chunks, read as LangChain's `_normalize_mistral_content` and its
//! `_convert_to_v1_from_mistral` translator make them.

use langchain_core::ContentBlock;
use langchain_core::messages::{Annotation, Citation, ContentDelta, ReasoningContent};
use serde::Deserialize;
use serde_json::{Map, Value};

/// A message's `content`: text, or (from some servers) a list of chunks.
#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum WireText {
    Text(String),
    Chunks(Vec<Value>),
}

/// What one chunk of a content list stands for.
enum Chunk {
    Text { text: String, citation: Option<Citation> },
    Reasoning(String),
    Other(Value),
}

/// The block type LangChain's stream indexing tracks: the chunk's `type`
/// (`reference` for a cited text, as after `_normalize_mistral_content`).
fn kind(chunk: &Value) -> Option<&str> {
    chunk.get("type").and_then(Value::as_str)
}

fn read(chunk: &Value) -> Option<Chunk> {
    match chunk {
        Value::String(text) => Some(Chunk::Text { text: text.clone(), citation: None }),
        Value::Object(fields) => Some(match fields.get("type").and_then(Value::as_str) {
            Some("text") if fields.get("text").is_some_and(Value::is_string) => Chunk::Text {
                text: fields.get("text").and_then(Value::as_str).unwrap_or_default().to_owned(),
                citation: None,
            },
            // `_normalize_mistral_content` makes it a text chunk whose other
            // fields become a `Citation`.
            Some("reference") => {
                let mut meta: Map<String, Value> = fields
                    .iter()
                    .filter(|(key, _)| !matches!(key.as_str(), "type" | "text"))
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect();
                let cited_text = meta
                    .remove("cited_text")
                    .and_then(|v| v.as_str().map(str::to_owned))
                    .filter(|t| !t.is_empty());
                Chunk::Text {
                    text: fields.get("text").and_then(Value::as_str).unwrap_or_default().to_owned(),
                    citation: Some(Citation { cited_text, extras: meta, ..Citation::default() }),
                }
            }
            Some("thinking") if fields.get("thinking").is_some_and(Value::is_array) => {
                let empty = Vec::new();
                let parts = fields.get("thinking").and_then(Value::as_array).unwrap_or(&empty);
                Chunk::Reasoning(
                    parts
                        .iter()
                        .filter(|part| part.get("type").and_then(Value::as_str) == Some("text"))
                        .map(|part| part.get("text").and_then(Value::as_str).unwrap_or_default())
                        .collect(),
                )
            }
            _ => Chunk::Other(chunk.clone()),
        }),
        _ => None,
    }
}

/// The blocks of a complete reply's content list.
pub(super) fn blocks(chunks: &[Value]) -> Vec<ContentBlock> {
    chunks
        .iter()
        .filter_map(read)
        .filter_map(|chunk| match chunk {
            Chunk::Text { text, citation } => {
                (!text.is_empty() || citation.is_some()).then(|| ContentBlock::Text {
                    text,
                    annotations: citation.map(Annotation::Citation).into_iter().collect(),
                    id: None,
                    index: None,
                    extras: Map::new(),
                })
            }
            Chunk::Reasoning(text) => Some(ContentBlock::Reasoning(ReasoningContent::new(text))),
            Chunk::Other(value) => Some(ContentBlock::NonStandard { id: None, index: None, value }),
        })
        .collect()
}

/// LangChain's `_convert_chunk_to_message_chunk` indexing: a new index
/// whenever the chunk type changes, once a stream has sent a list.
#[derive(Default)]
pub(super) struct Indexer {
    index: Option<u32>,
    kind: String,
}

impl Indexer {
    /// The deltas of one streamed `content`.
    pub(super) fn deltas(&mut self, content: WireText) -> Vec<ContentDelta> {
        let chunks = match content {
            WireText::Text(text) if self.kind.is_empty() => {
                return if text.is_empty() {
                    Vec::new()
                } else {
                    vec![ContentDelta::Text { index: 0, text }]
                };
            }
            // Later text goes as a text chunk.
            WireText::Text(text) if text.is_empty() => return Vec::new(),
            WireText::Text(text) => vec![Value::String(text)],
            WireText::Chunks(chunks) => chunks,
        };
        let mut deltas = Vec::new();
        for chunk in &chunks {
            let kind = match chunk {
                Value::String(_) => Some("text"),
                other => kind(other),
            };
            if let Some(kind) = kind
                && kind != self.kind
            {
                self.kind = kind.to_owned();
                self.index = Some(self.index.map_or(0, |i| i.saturating_add(1)));
            }
            let own =
                chunk.get("index").and_then(Value::as_u64).and_then(|i| u32::try_from(i).ok());
            let index = own.or(self.index).unwrap_or(0);
            match read(chunk) {
                Some(Chunk::Text { text, citation }) => {
                    if !text.is_empty() {
                        deltas.push(ContentDelta::Text { index, text });
                    }
                    if let Some(citation) = citation {
                        deltas.push(ContentDelta::TextAnnotation {
                            index,
                            annotation: Annotation::Citation(citation),
                        });
                    }
                }
                Some(Chunk::Reasoning(reasoning)) => {
                    deltas.push(ContentDelta::Reasoning { index, reasoning, extras: Map::new() })
                }
                Some(Chunk::Other(value)) => deltas.push(ContentDelta::Block {
                    index,
                    block: ContentBlock::NonStandard { id: None, index: None, value },
                }),
                None => {}
            }
        }
        deltas
    }
}

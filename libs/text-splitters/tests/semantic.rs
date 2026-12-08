//! `SemanticChunker` with a deterministic fake embedding model.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::{Document, Embeddings, Result};
use langchain_text_splitters::{BreakpointThresholdType, SemanticChunker};

/// Embeds a text as `[mentions of "cat", mentions of "dog"]`.
struct TopicEmbeddings;

#[async_trait]
impl Embeddings for TopicEmbeddings {
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(texts
            .iter()
            .map(|t| {
                let t = t.to_lowercase();
                vec![t.matches("cat").count() as f32, t.matches("dog").count() as f32]
            })
            .collect())
    }
}

const TEXT: &str = "Cats purr. Cats meow. Dogs bark. Dogs growl.";

fn chunker() -> SemanticChunker {
    SemanticChunker::new(Arc::new(TopicEmbeddings)).with_buffer_size(0)
}

#[tokio::test]
async fn splits_at_the_percentile_threshold() {
    // Distances [0, 1, 0]; the 95th percentile is 0.9.
    assert_eq!(
        chunker().split_text(TEXT).await.unwrap(),
        ["Cats purr. Cats meow.", "Dogs bark. Dogs growl."]
    );
}

#[tokio::test]
async fn threshold_types_use_python_defaults() {
    let with = |kind| chunker().with_breakpoint_threshold(kind, None);
    // mean + 3 std = 1.75 and mean + 1.5 IQR = 1.083: no breakpoint.
    for kind in [BreakpointThresholdType::StandardDeviation, BreakpointThresholdType::Interquartile]
    {
        assert_eq!(with(kind).split_text(TEXT).await.unwrap(), [TEXT]);
    }
    // Gradient [1, 0, -1]; its 95th percentile is 0.9, exceeded at index 0.
    assert_eq!(
        with(BreakpointThresholdType::Gradient).split_text(TEXT).await.unwrap(),
        ["Cats purr.", "Cats meow. Dogs bark. Dogs growl."]
    );
    // An explicit amount: the 10th percentile of [0, 0, 1] is 0.
    assert_eq!(
        chunker()
            .with_breakpoint_threshold(BreakpointThresholdType::Percentile, Some(10.0))
            .split_text(TEXT)
            .await
            .unwrap(),
        ["Cats purr. Cats meow.", "Dogs bark. Dogs growl."]
    );
}

#[tokio::test]
async fn number_of_chunks_and_min_chunk_size() {
    assert_eq!(
        chunker().with_number_of_chunks(Some(2)).split_text(TEXT).await.unwrap(),
        ["Cats purr. Cats meow.", "Dogs bark. Dogs growl."]
    );
    // The first group is too short, so it is merged into the rest.
    assert_eq!(chunker().with_min_chunk_size(Some(30)).split_text(TEXT).await.unwrap(), [TEXT]);
}

#[tokio::test]
async fn short_inputs_are_returned_as_split() {
    assert_eq!(chunker().split_text("Hello").await.unwrap(), ["Hello"]);
    assert_eq!(chunker().split_text("").await.unwrap(), [""]);
    let gradient = chunker().with_breakpoint_threshold(BreakpointThresholdType::Gradient, None);
    assert_eq!(gradient.split_text("Cats. Dogs.").await.unwrap(), ["Cats.", "Dogs."]);
}

#[tokio::test]
async fn sentence_regex_follows_python_re_split() {
    let text = "Cats. Cats?  Dogs!\nDogs";
    assert_eq!(chunker().split_text(text).await.unwrap(), ["Cats. Cats?", "Dogs! Dogs"]);
    let custom = chunker().with_sentence_split_regex(r"(;)\s*").unwrap();
    assert_eq!(custom.split_text("cat; dog").await.unwrap(), ["cat ; dog"]);
    assert!(chunker().with_sentence_split_regex("(").is_err());
}

#[tokio::test]
async fn documents_carry_metadata_and_start_index() {
    let source = Document::new(TEXT).with_metadata("source", "pets");
    let docs = chunker().with_add_start_index(true).split_documents(&[source]).await.unwrap();
    assert_eq!(docs.len(), 2);
    assert_eq!(docs[0].metadata["start_index"], 0);
    assert_eq!(docs[1].metadata["start_index"], 21);
    assert_eq!(docs[1].metadata["source"], "pets");
}

#[tokio::test]
async fn buffer_combines_neighbouring_sentences() {
    // With the default buffer of one sentence each group sees its neighbours:
    // [2,0], [2,1], [1,2], [0,2] -> the largest distance is in the middle.
    let chunker = SemanticChunker::new(Arc::new(TopicEmbeddings));
    assert_eq!(
        chunker.split_text(TEXT).await.unwrap(),
        ["Cats purr. Cats meow.", "Dogs bark. Dogs growl."]
    );
}

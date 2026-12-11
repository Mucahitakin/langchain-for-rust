//! The FAISS store: exact search and Python's `save_local` files.

#![cfg(feature = "faiss")]
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use async_trait::async_trait;
use langchain_community::vectorstores::{DistanceStrategy, FaissVectorStore};
use langchain_core::vectorstores::VectorStore;
use langchain_core::{Embeddings, Result};

/// Embeds "a", "b", "c" ... as points on a line.
struct Line;

#[async_trait]
impl Embeddings for Line {
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| vec![f32::from(t.as_bytes()[0] - b'a'), 1.0]).collect())
    }
}

#[tokio::test]
async fn searches_saves_and_loads() {
    let store = FaissVectorStore::new(Arc::new(Line), DistanceStrategy::EuclideanDistance, false);
    let texts: Vec<String> = ["a", "b", "c", "d"].iter().map(|s| (*s).to_owned()).collect();
    let mut metadata = serde_json::Map::new();
    metadata.insert("k".into(), "v".into());
    let ids = store
        .add_texts(
            texts,
            Some(vec![metadata.clone(); 4]),
            Some(vec!["1".into(), "2".into(), "3".into(), "4".into()]),
        )
        .await
        .unwrap();
    assert_eq!(ids, ["1", "2", "3", "4"]);
    let hits = store.similarity_search("c", 2, None).await.unwrap();
    assert_eq!(hits[0].document.page_content, "c");
    assert_eq!(hits[0].score, 0.0);
    assert_eq!(hits[1].score, 1.0);
    let only_a = |d: &langchain_core::Document| d.page_content == "a";
    let hits = store.similarity_search("d", 1, Some(&only_a)).await.unwrap();
    assert_eq!(hits[0].document.page_content, "a");
    assert_eq!(hits[0].score, 9.0);
    let error = store.add_texts(vec!["e".into()], None, Some(vec!["1".into()])).await.unwrap_err();
    assert!(error.to_string().contains("Tried to add ids that already exist: {'1'}"), "{error}");

    store.delete(&["2".to_owned()]).await.unwrap();
    let dir = std::env::temp_dir().join(format!("faiss-test-{}", std::process::id()));
    store.save_local(&dir, "index").unwrap();
    let faiss = std::fs::read(dir.join("index.faiss")).unwrap();
    assert_eq!(&faiss[..4], b"IxF2");
    assert_eq!(&faiss[4..8], &2i32.to_le_bytes());
    assert_eq!(&faiss[8..16], &3i64.to_le_bytes());
    let pickle = std::fs::read(dir.join("index.pkl")).unwrap();
    assert_eq!(&pickle[..2], &[0x80, 4]);
    let loaded = FaissVectorStore::load_local(
        &dir,
        Arc::new(Line),
        "index",
        DistanceStrategy::EuclideanDistance,
        false,
    )
    .unwrap();
    assert_eq!(loaded.len(), 3);
    let hits = loaded.similarity_search("b", 3, None).await.unwrap();
    let order: Vec<&str> = hits.iter().map(|h| h.document.page_content.as_str()).collect();
    assert_eq!(order, ["a", "c", "d"]);
    assert_eq!(hits[0].document.metadata["k"], "v");
    assert_eq!(hits[0].document.id.as_deref(), Some("1"));
    let error = loaded.delete(&["9".to_owned()]).await.unwrap_err();
    assert!(error.to_string().contains("Ids not found: {'9'}"), "{error}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[tokio::test]
async fn refuses_other_index_types() {
    let dir = std::env::temp_dir().join(format!("faiss-ivf-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("index.faiss"), b"IwFl\0\0\0\0").unwrap();
    std::fs::write(dir.join("index.pkl"), [0x80, 4, b'.']).unwrap();
    let error = FaissVectorStore::load_local(
        &dir,
        Arc::new(Line),
        "index",
        DistanceStrategy::EuclideanDistance,
        false,
    )
    .unwrap_err();
    assert!(error.to_string().contains("\"IwFl\" is not supported"), "{error}");
    std::fs::remove_dir_all(&dir).unwrap();
}

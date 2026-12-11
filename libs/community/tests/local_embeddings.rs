//! Pre- and post-processing of the local embeddings (`FastEmbedEmbeddings`,
//! `HuggingFaceEmbeddings`) with a stub encoder: no model is downloaded.
#![allow(clippy::unwrap_used)]
#![cfg(feature = "sentence-transformers")]

use std::sync::{Arc, Mutex};

use langchain_community::embeddings::fastembed::{
    DocEmbedType, FastEmbedConfig, FastEmbedPostProcess, find_model,
};
use langchain_community::embeddings::sentence_transformers::{
    HuggingFaceEmbeddingsConfig, SentenceTransformerSpec,
};
use langchain_community::embeddings::{
    EncoderFactory, FastEmbedEmbeddings, HuggingFaceEmbeddings, LocalTextEncoder,
};
use langchain_core::embeddings::Embeddings;
use serde_json::json;

/// Returns `[len, 0]` for each text, after recording the batches.
struct Stub {
    seen: Arc<Mutex<Vec<Vec<String>>>>,
}

impl LocalTextEncoder for Stub {
    fn encode(&mut self, texts: &[String]) -> langchain_core::Result<Vec<Vec<f32>>> {
        self.seen.lock().unwrap().push(texts.to_vec());
        Ok(texts.iter().map(|t| vec![t.chars().count() as f32, 0.0]).collect())
    }
}

type Calls = Arc<Mutex<Vec<Vec<String>>>>;

fn stub() -> (EncoderFactory, Calls, Arc<Mutex<usize>>) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let made = Arc::new(Mutex::new(0));
    let (s, m) = (Arc::clone(&seen), Arc::clone(&made));
    let factory: EncoderFactory = Arc::new(move || {
        *m.lock().unwrap() += 1;
        Ok(Box::new(Stub { seen: Arc::clone(&s) }) as Box<dyn LocalTextEncoder>)
    });
    (factory, seen, made)
}

fn texts(n: usize) -> Vec<String> {
    (1..=n).map(|i| "x".repeat(i)).collect()
}

#[test]
fn fastembed_model_table() {
    assert_eq!(FastEmbedConfig::default().model_name, "BAAI/bge-small-en-v1.5");
    assert_eq!(FastEmbedConfig::default().batch_size, 256);
    assert_eq!(FastEmbedConfig::default().max_length, 512);
    let bge = find_model("baai/BGE-small-en-v1.5").unwrap();
    assert_eq!(bge.hf_repo, "Qdrant/bge-small-en-v1.5-onnx-Q");
    assert_eq!(bge.post_process, FastEmbedPostProcess::ClsNormalized);
    assert_eq!(
        find_model("nomic-ai/nomic-embed-text-v1.5").unwrap().post_process,
        FastEmbedPostProcess::Mean
    );
    assert_eq!(
        find_model("sentence-transformers/all-MiniLM-L6-v2").unwrap().post_process,
        FastEmbedPostProcess::MeanNormalized
    );
    assert!(find_model("unknown/model").is_err());
}

#[tokio::test]
async fn fastembed_normalizes_and_batches() {
    let (factory, seen, _) = stub();
    let config = FastEmbedConfig { batch_size: 2, ..FastEmbedConfig::default() };
    let e = FastEmbedEmbeddings::with_encoder(config, factory).unwrap();
    let out = e.embed_documents(&texts(3)).await.unwrap();
    assert_eq!(out, vec![vec![1.0, 0.0]; 3]);
    assert_eq!(seen.lock().unwrap().iter().map(Vec::len).collect::<Vec<_>>(), vec![2, 1]);
    assert_eq!(e.embed_query("abc").await.unwrap(), vec![1.0, 0.0]);
    assert!(e.embed_documents(&[]).await.unwrap().is_empty());
}

#[tokio::test]
async fn fastembed_pooled_models_are_not_normalized() {
    let (factory, _, _) = stub();
    let config = FastEmbedConfig {
        model_name: "nomic-ai/nomic-embed-text-v1".into(),
        doc_embed_type: DocEmbedType::Passage,
        ..FastEmbedConfig::default()
    };
    let e = FastEmbedEmbeddings::with_encoder(config, factory).unwrap();
    assert_eq!(e.embed_documents(&texts(2)).await.unwrap(), vec![vec![1.0, 0.0], vec![2.0, 0.0]]);
}

#[tokio::test]
async fn fastembed_parallel_keeps_order() {
    let (factory, _, made) = stub();
    let config = FastEmbedConfig {
        model_name: "nomic-ai/nomic-embed-text-v1".into(),
        batch_size: 2,
        parallel: Some(3),
        ..FastEmbedConfig::default()
    };
    let e = FastEmbedEmbeddings::with_encoder(config, factory).unwrap();
    let out = e.embed_documents(&texts(7)).await.unwrap();
    assert_eq!(out.iter().map(|v| v[0]).collect::<Vec<_>>(), vec![1., 2., 3., 4., 5., 6., 7.]);
    assert_eq!(*made.lock().unwrap(), 3);
    // Fewer texts than a batch stay in one worker.
    let (factory, _, made) = stub();
    let config = FastEmbedConfig { parallel: Some(0), ..FastEmbedConfig::default() };
    let e = FastEmbedEmbeddings::with_encoder(config, factory).unwrap();
    e.embed_documents(&texts(3)).await.unwrap();
    assert_eq!(*made.lock().unwrap(), 1);
}

fn spec() -> SentenceTransformerSpec {
    SentenceTransformerSpec::from_configs(
        Some(&json!([
            {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
            {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"}
        ])),
        Some(&json!({"word_embedding_dimension": 2, "pooling_mode_mean_tokens": true})),
        Some(&json!({"max_seq_length": 384, "do_lower_case": true})),
        Some(&json!({"prompts": {"query": "query: ", "doc": "passage: "}, "default_prompt_name": "doc"})),
    )
    .unwrap()
}

#[test]
fn sentence_transformer_configs() {
    let s = spec();
    assert!(!s.cls_pooling && !s.normalize_module && s.do_lower_case);
    assert_eq!(s.max_seq_length, Some(384));
    assert_eq!(s.default_prompt_name.as_deref(), Some("doc"));
    let normalized = SentenceTransformerSpec::from_configs(
        Some(&json!([{"path": "2_Normalize", "type": "sentence_transformers.models.Normalize"}])),
        Some(&json!({"pooling_mode_cls_token": true})),
        None,
        None,
    )
    .unwrap();
    assert!(normalized.cls_pooling && normalized.normalize_module);
    assert!(
        SentenceTransformerSpec::from_configs(
            None,
            Some(&json!({"pooling_mode_max_tokens": true})),
            None,
            None
        )
        .is_err()
    );
    assert!(
        SentenceTransformerSpec::from_configs(
            Some(&json!([{"type": "sentence_transformers.models.Dense"}])),
            None,
            None,
            None
        )
        .is_err()
    );
}

#[tokio::test]
async fn huggingface_prompts_newlines_and_kwargs() {
    let (factory, seen, _) = stub();
    let config = HuggingFaceEmbeddingsConfig {
        encode_kwargs: json!({"batch_size": 1}).as_object().unwrap().clone(),
        query_encode_kwargs: json!({"prompt_name": "query", "normalize_embeddings": true})
            .as_object()
            .unwrap()
            .clone(),
        ..HuggingFaceEmbeddingsConfig::default()
    };
    assert_eq!(config.model_name, "sentence-transformers/all-mpnet-base-v2");
    let e = HuggingFaceEmbeddings::with_encoder(config, spec(), factory).unwrap();
    let docs = e.embed_documents(&["A\nB".to_owned(), "c".to_owned()]).await.unwrap();
    // The default prompt `passage: ` is prepended, the text lowercased.
    assert_eq!(docs, vec![vec![12.0, 0.0], vec![10.0, 0.0]]);
    assert_eq!(seen.lock().unwrap()[0], vec!["passage: a b".to_owned()]);
    assert_eq!(seen.lock().unwrap().len(), 2);
    let q = e.embed_query("Q").await.unwrap();
    assert_eq!(q, vec![1.0, 0.0]);
    assert_eq!(seen.lock().unwrap()[2], vec!["query: q".to_owned()]);
}

#[tokio::test]
async fn huggingface_truncate_then_normalize_and_unknown_prompt() {
    let (factory, _, _) = stub();
    let mut s = spec();
    s.do_lower_case = false;
    s.normalize_module = true;
    let config = HuggingFaceEmbeddingsConfig {
        encode_kwargs: json!({"truncate_dim": 1, "prompt": ""}).as_object().unwrap().clone(),
        ..HuggingFaceEmbeddingsConfig::default()
    };
    let e = HuggingFaceEmbeddings::with_encoder(config, s.clone(), factory).unwrap();
    assert_eq!(e.embed_documents(&["abcd".to_owned()]).await.unwrap(), vec![vec![1.0]]);
    let (factory, _, _) = stub();
    let config = HuggingFaceEmbeddingsConfig {
        encode_kwargs: json!({"prompt_name": "nope"}).as_object().unwrap().clone(),
        ..HuggingFaceEmbeddingsConfig::default()
    };
    let e = HuggingFaceEmbeddings::with_encoder(config, s, factory).unwrap();
    assert!(e.embed_documents(&["x".to_owned()]).await.is_err());
}

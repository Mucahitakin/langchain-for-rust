//! Hugging Face against a local server.

#![cfg(feature = "huggingface")]
#![allow(clippy::unwrap_used)]

mod common;

use common::*;
use langchain_community::HttpConfig;
use langchain_community::chat_models::ChatHuggingFace;
use langchain_community::embeddings::HuggingFaceInferenceEmbeddings;
use langchain_core::*;
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

fn model(server: &MockServer) -> ChatHuggingFace {
    let config = HttpConfig::new(server.uri());
    ChatHuggingFace::with_config("meta-llama/Llama-3.1-8B-Instruct:fastest", &KEY.into(), config)
        .unwrap()
}

#[tokio::test]
async fn replies_streams_and_calls_tools() {
    let server = serve("/chat/completions", Some(KEY), text_reply("Hi there")).await;
    let model = model(&server);
    assert_eq!(model.provider(), "huggingface");
    assert!(!model.supports_native_structured_output());
    let body = check_reply(&model, &server, 0).await;
    assert_eq!(body["model"], "meta-llama/Llama-3.1-8B-Instruct:fastest");
    assert_eq!(body["max_tokens"], 64);

    let server = serve("/chat/completions", Some(KEY), text_stream()).await;
    let body = check_stream(&self::model(&server), &server, 0).await;
    assert!(body.get("stream_options").is_none());

    let server = serve("/chat/completions", Some(KEY), tool_reply()).await;
    check_tool_call(&self::model(&server), &server).await;
}

#[tokio::test]
async fn errors_hide_the_token() {
    let server = serve("/chat/completions", None, unauthorized()).await;
    check_error_hides_key(&model(&server), "huggingface").await;
}

fn vectors(request: &Request) -> ResponseTemplate {
    let body: Value = request.body_json().unwrap();
    let out: Vec<Value> = body["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| json!([t.as_str().unwrap().len(), 0.5]))
        .collect();
    ResponseTemplate::new(200).set_body_json(out)
}

#[tokio::test]
async fn embeds_with_feature_extraction() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/BAAI/bge-base-en-v1.5/pipeline/feature-extraction"))
        .and(header("authorization", format!("Bearer {KEY}").as_str()))
        .respond_with(vectors)
        .mount(&server)
        .await;
    let embeddings = HuggingFaceInferenceEmbeddings::with_config(
        "BAAI/bge-base-en-v1.5",
        &KEY.into(),
        HttpConfig::new(server.uri()),
    )
    .unwrap()
    .with_batch_size(2)
    .with_normalize(true);
    let texts: Vec<String> = ["a", "bb", "ccc"].map(String::from).to_vec();
    let got = embeddings.embed_documents(&texts).await.unwrap();
    assert_eq!(got, vec![vec![1.0, 0.5], vec![2.0, 0.5], vec![3.0, 0.5]]);
    assert_eq!(embeddings.embed_query("dddd").await.unwrap(), vec![4.0, 0.5]);
    let body = sent(&server, 0).await;
    assert_eq!(body, json!({"inputs": ["a", "bb"], "normalize": true}));
    assert!(
        HuggingFaceInferenceEmbeddings::new("../evil", &KEY.into()).is_err(),
        "model ids are checked"
    );
}

#[tokio::test]
async fn token_embeddings_are_rejected_and_endpoints_work() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([[[0.1, 0.2], [0.3, 0.4]]])))
        .mount(&server)
        .await;
    let embeddings =
        HuggingFaceInferenceEmbeddings::for_endpoint(&KEY.into(), HttpConfig::new(server.uri()))
            .unwrap();
    let error = embeddings.embed_query("x").await.unwrap_err();
    assert!(matches!(&error, Error::Parse(m) if m.contains("token embeddings")), "{error}");
}

#[tokio::test]
async fn structured_output_matches_chat_hugging_face() {
    use langchain_core::language_models::StructuredOutputMethod as M;
    let server = serve("/chat/completions", Some(KEY), structured_reply()).await;
    let model: std::sync::Arc<dyn ChatModel> = std::sync::Arc::new(model(&server));
    // Function calling by default; `strict` is dropped and no
    // `parallel_tool_calls` is sent.
    let (parsed, body) = structured_call(model.clone(), &server, None, Some(true)).await.unwrap();
    assert_eq!(parsed, json!({"a": 1}));
    assert_eq!(body["tool_choice"], json!({"type": "function", "function": {"name": "A"}}));
    assert!(body.get("parallel_tool_calls").is_none());
    assert!(body["tools"][0]["function"].get("strict").is_none());
    // JSON schema: `{"type": "json_object", "schema": convert_to_json_schema(schema)}`.
    let (_, body) =
        structured_call(model.clone(), &server, Some(M::JsonSchema), None).await.unwrap();
    assert_eq!(body["response_format"], json!({"type": "json_object", "schema": schema_a()}));
    let (_, body) = structured_call(model.clone(), &server, Some(M::JsonMode), None).await.unwrap();
    assert_eq!(body["response_format"], json!({"type": "json_object"}));
    // A typed schema is refused for function calling before sending, as
    // Python raises `NotImplementedError`; JSON schema takes it.
    let sent_before = server.received_requests().await.unwrap().len();
    let error = structured_call_typed(model.clone(), &server, None, None).await.unwrap_err();
    assert_eq!(
        error.to_string(),
        Error::InvalidInput("Pydantic schema is not supported for function calling".into())
            .to_string()
    );
    assert_eq!(server.received_requests().await.unwrap().len(), sent_before);
    structured_call_typed(model, &server, Some(M::JsonSchema), None).await.unwrap();
}

//! IBM watsonx.ai against a local server.

#![cfg(feature = "ibm")]
#![allow(clippy::unwrap_used)]

mod common;

use common::*;
use langchain_community::HttpConfig;
use langchain_community::chat_models::{ChatWatsonx, WatsonxAuth, WatsonxScope};
use langchain_community::embeddings::WatsonxEmbeddings;
use langchain_core::language_models::ToolChoice;
use langchain_core::*;
use serde_json::{Value, json};
use wiremock::matchers::{body_string_contains, header, method, path, query_param};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

const API_KEY: &str = "ibm-api-key-secret-42";
const IAM_TOKEN: &str = "iam-access-token-secret-77";

/// Answers the IAM exchange once; a second exchange would fail the test.
async fn iam(server: &MockServer) -> WatsonxAuth {
    Mock::given(method("POST"))
        .and(path("/identity/token"))
        .and(header("content-type", "application/x-www-form-urlencoded"))
        .and(body_string_contains("grant_type=urn%3Aibm%3Aparams%3Aoauth%3Agrant-type%3Aapikey"))
        .and(body_string_contains(format!("apikey={API_KEY}").as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "access_token": IAM_TOKEN, "refresh_token": "not_supported", "token_type": "Bearer",
            "expires_in": 3600, "expiration": 1_900_000_000
        })))
        .expect(1)
        .mount(server)
        .await;
    WatsonxAuth::iam_with_config(&API_KEY.into(), HttpConfig::new(server.uri())).unwrap()
}

fn chat(server: &MockServer, auth: &WatsonxAuth) -> ChatWatsonx {
    let scope = WatsonxScope::Project("proj-1".into());
    ChatWatsonx::with_config(
        "ibm/granite-3-8b-instruct",
        scope,
        auth,
        HttpConfig::new(server.uri()),
    )
    .unwrap()
}

async fn mount(server: &MockServer, route: &str, response: ResponseTemplate) {
    Mock::given(method("POST"))
        .and(path(route))
        .and(query_param("version", "2024-05-31"))
        .and(header("authorization", format!("Bearer {IAM_TOKEN}").as_str()))
        .respond_with(response)
        .mount(server)
        .await;
}

#[tokio::test]
async fn chats_streams_and_calls_tools_with_one_iam_token() {
    let server = MockServer::start().await;
    let auth = iam(&server).await;
    mount(&server, "/ml/v1/text/chat", tool_reply()).await;
    mount(&server, "/ml/v1/text/chat_stream", text_stream()).await;
    let model = chat(&server, &auth);
    assert_eq!(model.provider(), "ibm");

    let request = ask("Weather in Oslo?")
        .with_tools(vec![tool()])
        .with_tool_choice(ToolChoice::Required)
        .with_max_tokens(50);
    let reply = model.generate(&request).await.unwrap();
    assert_eq!(reply.tool_calls().next().unwrap().name, "weather");
    let body = sent(&server, 1).await;
    assert_eq!(body["model"], "ibm/granite-3-8b-instruct");
    assert_eq!(body["project_id"], "proj-1");
    assert_eq!(body["tool_choice_option"], "required");
    assert_eq!(body["max_completion_tokens"], 50);
    assert!(body.get("tool_choice").is_none());

    let reply =
        language_models::collect_stream(model.stream(&ask("Hi")).await.unwrap()).await.unwrap();
    assert_eq!(reply.text(), "Hello world");
    let body = sent(&server, 2).await;
    assert_eq!(body["stream"], true);
    assert!(body.get("stream_options").is_none());

    // Embeddings share the cached token.
    let embedder = WatsonxEmbeddings::with_config(
        "ibm/slate-125m-english-rtrvr-v2",
        WatsonxScope::Space("space-9".into()),
        &auth,
        HttpConfig::new(server.uri()),
    )
    .unwrap()
    .with_truncate_input_tokens(512);
    server.reset().await;
    iam_free_routes(&server).await;
    let vectors = embedder.embed_documents(&["a".into(), "bb".into()]).await.unwrap();
    assert_eq!(vectors, vec![vec![1.0], vec![2.0]]);
    let body = sent(&server, 0).await;
    assert_eq!(body["inputs"], json!(["a", "bb"]));
    assert_eq!(body["model_id"], "ibm/slate-125m-english-rtrvr-v2");
    assert_eq!(body["space_id"], "space-9");
    assert!(body.get("project_id").is_none());
    assert_eq!(body["parameters"], json!({"truncate_input_tokens": 512}));
}

/// The embeddings route alone: an IAM call now would find no mock and fail.
async fn iam_free_routes(server: &MockServer) {
    let respond = |request: &Request| {
        let body: Value = request.body_json().unwrap();
        let results: Vec<Value> = body["inputs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| json!({"embedding": [t.as_str().unwrap().len()]}))
            .collect();
        ResponseTemplate::new(200).set_body_json(json!({"model_id": "m", "results": results}))
    };
    Mock::given(method("POST"))
        .and(path("/ml/v1/text/embeddings"))
        .and(query_param("version", "2024-05-31"))
        .and(header("authorization", format!("Bearer {IAM_TOKEN}").as_str()))
        .respond_with(respond)
        .mount(server)
        .await;
}

#[tokio::test]
async fn iam_failures_hide_the_api_key() {
    let server = MockServer::start().await;
    Mock::given(path("/identity/token"))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({
            "errorCode": "BXNIM0415E", "errorMessage": format!("Provided API key could not be found: {API_KEY}")
        })))
        .mount(&server)
        .await;
    let auth =
        WatsonxAuth::iam_with_config(&API_KEY.into(), HttpConfig::new(server.uri())).unwrap();
    let error = chat(&server, &auth).generate(&ask("Hi")).await.unwrap_err();
    let shown = format!("{error} {error:?} {auth:?}");
    assert!(
        matches!(&error, Error::Provider { provider, status: Some(400), .. } if provider == "ibm_iam")
    );
    assert!(!shown.contains(API_KEY), "{shown}");
}

#[tokio::test]
async fn bearer_tokens_are_sent_and_hidden() {
    let server = serve("/ml/v1/text/chat", None, unauthorized()).await;
    let auth = WatsonxAuth::bearer_token(KEY.into());
    let model = chat(&server, &auth).with_version("2025-02-11").unwrap();
    check_error_hides_key(&model, "ibm").await;
    let request = &server.received_requests().await.unwrap()[0];
    assert_eq!(request.url.query(), Some("version=2025-02-11"));
    assert_eq!(request.headers["authorization"], format!("Bearer {KEY}").as_str());
    assert!(chat(&server, &auth).with_version("2025-02-11&x=1").is_err());
    let empty = WatsonxScope::Project(" ".into());
    assert!(ChatWatsonx::with_config("m", empty, &auth, HttpConfig::new(server.uri())).is_err());
}

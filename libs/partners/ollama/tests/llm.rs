//! The `/api/generate` text model against a local server.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use futures::TryStreamExt;
use langchain_core::Error;
use langchain_core::language_models::{BaseLlm, LlmRunnable};
use langchain_core::runnables::{Runnable, StreamRunnable};
use langchain_ollama::{HttpConfig, OllamaLlm};
use serde_json::{Value, json};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn ndjson(lines: &[Value]) -> ResponseTemplate {
    let body: String = lines.iter().map(|l| format!("{l}\n")).collect();
    ResponseTemplate::new(200).set_body_raw(body, "application/x-ndjson")
}

async fn serve(response: ResponseTemplate) -> (MockServer, OllamaLlm) {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/generate"))
        .respond_with(response)
        .mount(&server)
        .await;
    let llm = OllamaLlm::with_config("llama3", HttpConfig::new(server.uri())).unwrap();
    (server, llm)
}

fn reply() -> ResponseTemplate {
    ndjson(&[
        json!({"model": "llama3", "response": "Hel", "done": false}),
        json!({"model": "llama3", "response": "lo", "done": false}),
        json!({"model": "llama3", "response": "", "done": true, "done_reason": "stop",
            "eval_count": 2}),
    ])
}

#[tokio::test]
async fn generate_sends_python_params_and_joins_pieces() {
    let (server, llm) = serve(reply()).await;
    let llm = llm.with_temperature(0.2).with_format("json").with_keep_alive("5m");
    let result = llm.generate(&["Hi".into()], Some(&["\n".into()])).await.unwrap();
    let body: Value = server.received_requests().await.unwrap()[0].body_json().unwrap();
    assert_eq!(
        body,
        json!({
            "model": "llama3", "prompt": "Hi", "stream": true,
            "options": {"temperature": 0.2, "stop": ["\n"]},
            "format": "json", "keep_alive": "5m"
        })
    );
    let generation = &result.generations[0][0];
    assert_eq!(generation.text, "Hello");
    let info = generation.generation_info.as_ref().unwrap();
    assert_eq!(info["done_reason"], "stop");
    assert_eq!(info["eval_count"], 2);
}

#[tokio::test]
async fn streams_and_invokes() {
    let (_server, llm) = serve(reply()).await;
    let runnable = LlmRunnable::<String>::new(Arc::new(llm));
    let pieces: Vec<String> =
        runnable.stream("Hi".into()).await.unwrap().try_collect().await.unwrap();
    assert_eq!(pieces, ["Hel", "lo", ""]);
    assert_eq!(runnable.invoke("Hi".into()).await.unwrap(), "Hello");
}

#[tokio::test]
async fn thinking_is_kept_and_errors_surface() {
    let (server, llm) = serve(ndjson(&[
        json!({"response": "", "thinking": "hmm", "done": false}),
        json!({"response": "ok", "done": true}),
    ]))
    .await;
    let llm = llm.with_reasoning(true);
    let result = llm.generate(&["q".into()], None).await.unwrap();
    let generation = &result.generations[0][0];
    assert_eq!(generation.text, "ok");
    assert_eq!(generation.generation_info.as_ref().unwrap()["thinking"], "hmm");
    let body: Value = server.received_requests().await.unwrap()[0].body_json().unwrap();
    assert_eq!(body["think"], true);

    let stopped = llm.clone().with_stop(["x"]);
    let error = stopped.generate(&["q".into()], Some(&["y".into()])).await.unwrap_err();
    assert_eq!(
        error.to_string(),
        Error::InvalidInput("`stop` found in both the input and default params.".into())
            .to_string()
    );

    let (_server, empty) = serve(ndjson(&[])).await;
    assert!(empty.generate(&["q".into()], None).await.is_err());
    let (_server, failing) = serve(ndjson(&[json!({"error": "model not found"})])).await;
    let error = BaseLlm::invoke(&failing, "q", None).await.unwrap_err();
    assert!(error.to_string().contains("model not found"), "{error}");
}

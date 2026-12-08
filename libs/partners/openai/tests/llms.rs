//! The `/completions` text model against a local server.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use futures::TryStreamExt;
use langchain_core::language_models::{BaseLlm, Generation, LlmRunnable};
use langchain_core::prompts::{PromptArgs, PromptTemplate};
use langchain_core::runnables::{Runnable, RunnableExt, StreamRunnable};
use langchain_openai::{HttpConfig, OpenAi};
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn serve(response: ResponseTemplate) -> (MockServer, OpenAi) {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/completions"))
        .and(header("authorization", "Bearer k"))
        .respond_with(response)
        .mount(&server)
        .await;
    let llm =
        OpenAi::with_config("gpt-3.5-turbo-instruct", &"k".into(), HttpConfig::new(server.uri()))
            .unwrap();
    (server, llm)
}

async fn bodies(server: &MockServer) -> Vec<Value> {
    server.received_requests().await.unwrap().iter().map(|r| r.body_json().unwrap()).collect()
}

fn choice(text: &str, finish: &str) -> Value {
    json!({"text": text, "index": 0, "logprobs": null, "finish_reason": finish})
}

#[tokio::test]
async fn generate_sends_python_defaults_and_groups_choices() {
    let (server, llm) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "id": "c", "object": "text_completion", "model": "gpt-3.5-turbo-instruct",
        "system_fingerprint": "fp",
        "choices": [choice("Paris", "stop"), choice("Rome", "length")],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    })))
    .await;
    let prompts = ["France?".to_owned(), "Italy?".to_owned()];
    let result = llm.generate(&prompts, Some(&["\n".to_owned()])).await.unwrap();
    assert_eq!(
        bodies(&server).await[0],
        json!({
            "model": "gpt-3.5-turbo-instruct", "prompt": ["France?", "Italy?"],
            "temperature": 0.7, "top_p": 1.0, "frequency_penalty": 0.0, "presence_penalty": 0.0,
            "n": 1, "max_tokens": 256, "stop": ["\n"]
        })
    );
    assert_eq!(result.generations.len(), 2);
    assert_eq!(result.generations[1][0].text, "Rome");
    let info = result.generations[0][0].generation_info.clone().unwrap();
    assert_eq!(Value::Object(info), json!({"finish_reason": "stop", "logprobs": null}));
    let output = Value::Object(result.llm_output.unwrap());
    assert_eq!(
        output,
        json!({
            "token_usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            "model_name": "gpt-3.5-turbo-instruct",
            "system_fingerprint": "fp"
        })
    );
}

#[tokio::test]
async fn batches_and_sums_usage() {
    let (server, llm) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "choices": [choice("a", "stop"), choice("b", "stop")],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    })))
    .await;
    let llm = llm.with_batch_size(1).with_n(2).with_max_tokens(None).with_seed(Some(3));
    let result = llm.generate(&["x".into(), "y".into()], None).await.unwrap();
    let sent = bodies(&server).await;
    assert_eq!(sent.len(), 2);
    assert_eq!(sent[1]["prompt"], json!(["y"]));
    assert_eq!(sent[0]["n"], 2);
    assert_eq!(sent[0]["seed"], 3);
    assert!(sent[0].get("max_tokens").is_none());
    let texts = |i: usize| -> Vec<String> {
        result.generations[i].iter().map(|g: &Generation| g.text.clone()).collect()
    };
    assert_eq!(texts(0), ["a", "b"]);
    assert_eq!(texts(1), ["a", "b"]);
    assert_eq!(result.llm_output.unwrap()["token_usage"]["total_tokens"], 4);
}

fn sse(events: &[Value]) -> ResponseTemplate {
    let mut body: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
    body.push_str("data: [DONE]\n\n");
    ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")
}

#[tokio::test]
async fn streams_text_pieces() {
    let (server, llm) = serve(sse(&[
        json!({"choices": [{"text": "Hel", "index": 0, "finish_reason": null}]}),
        json!({"choices": [{"text": "lo", "index": 0, "finish_reason": "stop"}]}),
    ]))
    .await;
    let pieces: Vec<String> = LlmRunnable::<String>::new(Arc::new(llm.clone()))
        .stream("Say hi".into())
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(pieces, ["Hel", "lo"]);
    assert_eq!(bodies(&server).await[0]["stream"], true);
    assert_eq!(bodies(&server).await[0]["prompt"], "Say hi");
    // With `streaming`, generate joins the pieces.
    let joined = llm.with_streaming(true).generate(&["Say hi".into()], None).await.unwrap();
    assert_eq!(joined.generations[0][0].text, "Hello");
    assert_eq!(joined.generations[0][0].generation_info.as_ref().unwrap()["finish_reason"], "stop");
}

#[tokio::test]
async fn invoke_and_errors() {
    let (_server, llm) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "choices": [choice("Paris", "stop")]
    })))
    .await;
    let chain = PromptTemplate::new("Capital of {c}?")
        .unwrap()
        .pipe(LlmRunnable::new(Arc::new(llm.clone())));
    assert_eq!(chain.invoke(PromptArgs::from([("c", "France")])).await.unwrap(), "Paris");
    assert!(llm.clone().with_n(2).stream("x", None).await.is_err());
    let streaming = llm.with_streaming(true);
    assert!(streaming.generate(&["a".into(), "b".into()], None).await.is_err());

    let (_server, failing) =
        serve(ResponseTemplate::new(401).set_body_json(json!({"error": {"message": "bad key"}})))
            .await;
    assert!(BaseLlm::invoke(&failing, "x", None).await.is_err());
}

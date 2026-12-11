//! BedrockLlm (InvokeModel text completion) against a mocked Bedrock runtime.
#![allow(clippy::unwrap_used)]

use base64::Engine;
use futures::StreamExt;
use langchain_aws::eventstream::encode;
use langchain_aws::{AwsCredentials, BedrockAuth, BedrockLlm};
use langchain_core::SecretString;
use langchain_core::language_models::{BaseLlm, Llm};
use langchain_http::HttpConfig;
use serde_json::{Map, Value, json};
use std::sync::{Arc, Mutex};

use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn llm(server: &MockServer, id: &str) -> BedrockLlm {
    let auth =
        BedrockAuth::Credentials(AwsCredentials::new("AKIDEXAMPLE", SecretString::new("secret")));
    BedrockLlm::with_auth(id, &auth, Some("us-east-1"), Some(HttpConfig::new(server.uri())))
        .unwrap()
}

async fn sent(server: &MockServer, n: usize) -> Value {
    server.received_requests().await.unwrap()[n].body_json().unwrap()
}

fn chunk(object: Value) -> Vec<u8> {
    let bytes = base64::engine::general_purpose::STANDARD.encode(object.to_string());
    encode(
        &[
            (":event-type", "chunk"),
            (":content-type", "application/json"),
            (":message-type", "event"),
        ],
        json!({"bytes": bytes}).to_string().as_bytes(),
    )
}

#[tokio::test]
async fn titan_completion_with_guardrails_and_stop() {
    let server = MockServer::start().await;
    Mock::given(path("/model/amazon.titan-text-express-v1/invoke"))
        .and(header("x-amzn-bedrock-guardrailidentifier", "g1"))
        .and(header("x-amzn-bedrock-trace", "ENABLED"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "results": [{"outputText": "one two STOP three"}],
            "amazon-bedrock-guardrailAction": "INTERVENED",
            "amazon-bedrock-trace": {"guardrail": {}}
        })))
        .mount(&server)
        .await;
    let mut kwargs = Map::new();
    kwargs.insert("temperature".into(), json!(0.2));
    kwargs.insert("topP".into(), json!(0.9));
    let model = llm(&server, "amazon.titan-text-express-v1")
        .with_model_kwargs(kwargs)
        .with_max_tokens(50)
        .with_guardrails("g1", "1", true)
        .unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    let model = model.with_services_signal_handler(Arc::new(move |error, signal| {
        sink.lock().unwrap().push((error.to_string(), Value::Object(signal.clone())));
    }));
    let text = model.call("hello", Some(&["STOP".to_owned()])).await.unwrap();
    assert_eq!(text, "one two ");
    let request = &server.received_requests().await.unwrap()[0];
    assert_eq!(request.headers.get("accept").unwrap(), "application/json");
    assert_eq!(request.headers.get("content-type").unwrap(), "application/json");
    // The stop sequences are not sent by `_call`; `temperature` moves out of
    // `model_kwargs`.
    assert_eq!(
        sent(&server, 0).await,
        json!({"inputText": "hello",
               "textGenerationConfig": {"topP": 0.9, "maxTokenCount": 50, "temperature": 0.2}})
    );
    assert_eq!(BaseLlm::llm_type(&model), "amazon_bedrock");
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert!(seen[0].0.contains("Error raised by bedrock service: GUARDRAIL_INTERVENED"));
    assert_eq!(
        seen[0].1,
        json!({"signal": true, "reason": "GUARDRAIL_INTERVENED", "trace": {"guardrail": {}}})
    );
}

#[tokio::test]
async fn inference_profile_base_model_tier_and_metadata() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"models": [
            {"modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-lite-v1:0"}
        ]})))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(header("x-amzn-bedrock-service-tier", "flex"))
        .and(header("x-amzn-bedrock-request-metadata", "{\"team\": \"a\"}"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "output": {"message": {"content": [{"text": "hi"}, {"text": " there"}]}}
        })))
        .mount(&server)
        .await;
    let mut metadata = Map::new();
    metadata.insert("team".into(), json!("a"));
    let model = llm(&server, "arn:aws:bedrock:us-east-1:123:application-inference-profile/abc")
        .with_provider("amazon")
        .with_service_tier("flex")
        .unwrap()
        .with_request_metadata(&metadata)
        .unwrap();
    assert_eq!(model.call("p", None).await.unwrap(), "hi there");
    assert_eq!(model.call("p", None).await.unwrap(), "hi there");
    // The base model makes the Nova format.
    let requests = server.received_requests().await.unwrap();
    let invoke = requests.iter().find(|r| r.method.as_str() == "POST").unwrap();
    assert_eq!(
        invoke.body_json::<Value>().unwrap(),
        json!({"schemaVersion": "messages-v1",
               "messages": [{"role": "user", "content": [{"text": "p"}]}]})
    );

    // A Claude 3 base model is refused, as `validate_environment_llm` does.
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"models": [
            {"modelArn": "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-3-haiku"}
        ]})))
        .mount(&server)
        .await;
    let model = llm(&server, "arn:aws:bedrock:us-east-1:123:application-inference-profile/abc")
        .with_provider("anthropic");
    let error = model.call("p", None).await.unwrap_err();
    assert!(error.to_string().contains("Claude v3 models are not supported by this LLM."));
}

#[tokio::test]
async fn legacy_anthropic_prompt_and_claude_3_refusal() {
    let server = MockServer::start().await;
    Mock::given(path("/model/anthropic.claude-v2/invoke"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"completion": " Hi", "stop_reason": "stop_sequence"})),
        )
        .mount(&server)
        .await;
    let model = llm(&server, "anthropic.claude-v2");
    assert_eq!(model.call("Hello", None).await.unwrap(), " Hi");
    assert_eq!(
        sent(&server, 0).await,
        json!({"prompt": "\n\nHuman: Hello\n\nAssistant:", "max_tokens_to_sample": 1024})
    );
    let auth =
        BedrockAuth::Credentials(AwsCredentials::new("AKIDEXAMPLE", SecretString::new("secret")));
    let error = BedrockLlm::with_auth(
        "anthropic.claude-3-haiku",
        &auth,
        Some("us-east-1"),
        Some(HttpConfig::new(server.uri())),
    )
    .unwrap_err();
    assert!(error.to_string().contains("Claude v3 models are not supported by this LLM."));
}

#[tokio::test]
async fn streams_meta_and_mistral_chunks() {
    let server = MockServer::start().await;
    let body: Vec<u8> = [
        chunk(json!({"generation": "Hel", "prompt_token_count": 2, "stop_reason": null})),
        chunk(json!({"generation": "lo", "stop_reason": "stop",
                     "amazon-bedrock-invocationMetrics": {"inputTokenCount": 2,
                                                          "outputTokenCount": 2}})),
        chunk(json!({"generation": "ignored", "stop_reason": null})),
    ]
    .concat();
    Mock::given(path("/model/meta.llama3-8b-instruct-v1/invoke-with-response-stream"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(body, "application/vnd.amazon.eventstream"),
        )
        .mount(&server)
        .await;
    let model = llm(&server, "meta.llama3-8b-instruct-v1").with_max_tokens(7);
    let chunks: Vec<_> =
        model.stream_call("p", None).await.unwrap().unwrap().map(|c| c.unwrap()).collect().await;
    let texts: Vec<&str> = chunks.iter().map(|c| c.text.as_str()).collect();
    assert_eq!(texts, ["Hel", "lo", ""]);
    let info = chunks[0].generation_info.as_ref().unwrap();
    assert_eq!(info.get("stop_reason"), Some(&Value::Null));
    assert!(info.get("prompt_token_count").is_none());
    assert_eq!(chunks[2].generation_info.as_ref().unwrap()["usage_metadata"]["total_tokens"], 4);
    assert_eq!(sent(&server, 0).await, json!({"prompt": "p", "max_gen_len": 7}));
    // botocore's wire: the stream's `accept` is `X-Amzn-Bedrock-Accept`.
    let request = &server.received_requests().await.unwrap()[0];
    assert_eq!(request.headers.get("x-amzn-bedrock-accept").unwrap(), "application/json");
    assert_ne!(
        request.headers.get("accept").map(|v| v.to_str().unwrap().to_owned()).as_deref(),
        Some("application/json")
    );

    // Streaming text with `streaming` on; a stop sequence for a provider
    // without a key is refused.
    let streaming = model.clone().with_streaming(true);
    assert_eq!(streaming.call("p", None).await.unwrap(), "Hello");
    let error = streaming.call("p", Some(&["x".to_owned()])).await.unwrap_err();
    assert!(error.to_string().contains("Stop sequence key name for meta is not supported."));
}

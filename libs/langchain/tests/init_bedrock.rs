//! `init_chat_model` with the `bedrock_converse` provider, against a local
//! server.
#![cfg(feature = "aws")]
#![allow(clippy::unwrap_used)]

use langchain::Message;
use langchain::chat_models::InitChatModel;
use langchain::language_models::ChatRequest;
use serde_json::json;
use wiremock::matchers::{header_exists, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

#[tokio::test]
async fn bedrock_converse_takes_python_arguments() {
    let server = MockServer::start().await;
    Mock::given(path("/model/anthropic.claude-x/converse"))
        .and(header_exists("authorization"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            "metrics": {"latencyMs": 5}
        })))
        .mount(&server)
        .await;
    let model = InitChatModel::new("bedrock_converse:anthropic.claude-x")
        .kwarg("region_name", json!("us-west-2"))
        .kwarg("aws_access_key_id", json!("AKIDEXAMPLE"))
        .kwarg("aws_secret_access_key", json!("secret"))
        .kwarg("endpoint_url", json!(server.uri()))
        .kwarg("stop_sequences", json!(["END"]))
        .build()
        .unwrap();
    assert_eq!(model.provider(), "bedrock_converse");
    let reply = model.generate(&ChatRequest::new(vec![Message::human("hi")])).await.unwrap();
    assert_eq!(reply.text(), "ok");
    let request = &server.received_requests().await.unwrap()[0];
    let auth = request.headers.get("authorization").unwrap().to_str().unwrap();
    assert!(auth.contains("/us-west-2/bedrock/aws4_request"), "{auth}");
    let body: serde_json::Value = request.body_json().unwrap();
    assert_eq!(body["inferenceConfig"]["stopSequences"], json!(["END"]));

    let Err(error) = InitChatModel::new("bedrock_converse:anthropic.claude-x")
        .kwarg("region_name", json!("us-west-2"))
        .kwarg("aws_access_key_id", json!("AKIDEXAMPLE"))
        .build()
    else {
        panic!("built without a secret key");
    };
    assert!(error.to_string().contains("must be specified"), "{error}");
}

#[tokio::test]
async fn bedrock_is_chat_bedrock() {
    let server = MockServer::start().await;
    Mock::given(path("/model/meta.llama3-x/invoke"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"generation": "ok"})))
        .mount(&server)
        .await;
    // `meta.` models are inferred as `bedrock`.
    let model = InitChatModel::new("meta.llama3-x")
        .kwarg("region_name", json!("us-east-1"))
        .kwarg("aws_access_key_id", json!("AKIDEXAMPLE"))
        .kwarg("aws_secret_access_key", json!("secret"))
        .kwarg("endpoint_url", json!(server.uri()))
        .build()
        .unwrap();
    let reply = model.generate(&ChatRequest::new(vec![Message::human("hi")])).await.unwrap();
    assert_eq!(reply.text(), "ok");
    let body: serde_json::Value = server.received_requests().await.unwrap()[0].body_json().unwrap();
    assert!(body["prompt"].as_str().unwrap().starts_with("<|begin_of_text|>"));
}

#[tokio::test]
async fn bedrock_takes_more_python_arguments() {
    let server = MockServer::start().await;
    Mock::given(path("/model/meta.llama3-x/invoke"))
        .and(wiremock::matchers::header("x-amzn-bedrock-guardrailidentifier", "g"))
        .and(wiremock::matchers::header("x-amzn-bedrock-service-tier", "flex"))
        .and(wiremock::matchers::header("x-amzn-bedrock-request-metadata", "{\"k\": \"v\"}"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"generation": "ok"})))
        .mount(&server)
        .await;
    let model = InitChatModel::new("bedrock:meta.llama3-x")
        .kwarg("region_name", json!("us-east-1"))
        .kwarg("aws_access_key_id", json!("AKIDEXAMPLE"))
        .kwarg("aws_secret_access_key", json!("secret"))
        .kwarg("endpoint_url", json!(server.uri()))
        .kwarg("model_kwargs", json!({"top_p": 0.5}))
        .kwarg("guardrails", json!({"guardrailIdentifier": "g", "guardrailVersion": "1"}))
        .kwarg("service_tier", json!("flex"))
        .kwarg("request_metadata", json!({"k": "v"}))
        .kwarg("base_model_id", json!("meta.llama3-x"))
        .build()
        .unwrap();
    let reply = model.generate(&ChatRequest::new(vec![Message::human("hi")])).await.unwrap();
    assert_eq!(reply.text(), "ok");
    let body: serde_json::Value = server.received_requests().await.unwrap()[0].body_json().unwrap();
    assert_eq!(body["top_p"], json!(0.5));

    // `ultrafast` is a tier of the Converse API only.
    let Err(error) = InitChatModel::new("bedrock:meta.llama3-x")
        .kwarg("region_name", json!("us-east-1"))
        .kwarg("aws_access_key_id", json!("AKIDEXAMPLE"))
        .kwarg("aws_secret_access_key", json!("secret"))
        .kwarg("service_tier", json!("ultrafast"))
        .build()
    else {
        panic!("built with a Converse-only tier");
    };
    assert!(error.to_string().contains("service_tier"), "{error}");
}

#[tokio::test]
async fn bedrock_converse_takes_request_settings() {
    let server = MockServer::start().await;
    Mock::given(path("/model/anthropic.claude-x/converse"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            "metrics": {"latencyMs": 5}
        })))
        .mount(&server)
        .await;
    let model = InitChatModel::new("bedrock_converse:anthropic.claude-x")
        .kwarg("region_name", json!("us-east-1"))
        .kwarg("aws_access_key_id", json!("AKIDEXAMPLE"))
        .kwarg("aws_secret_access_key", json!("secret"))
        .kwarg("endpoint_url", json!(server.uri()))
        .kwarg("top_p", json!(0.25))
        .kwarg("additional_model_request_fields", json!({"top_k": 5}))
        .kwarg("service_tier", json!("priority"))
        .kwarg("request_metadata", json!({"k": "v"}))
        .build()
        .unwrap();
    model.generate(&ChatRequest::new(vec![Message::human("hi")])).await.unwrap();
    let body: serde_json::Value = server.received_requests().await.unwrap()[0].body_json().unwrap();
    assert_eq!(body["inferenceConfig"]["topP"], json!(0.25));
    assert_eq!(body["additionalModelRequestFields"], json!({"top_k": 5}));
    assert_eq!(body["serviceTier"], json!({"type": "priority"}));
    assert_eq!(body["requestMetadata"], json!({"k": "v"}));
}

#[tokio::test]
async fn bedrock_model_kwargs_keep_their_fields_and_win() {
    let server = MockServer::start().await;
    Mock::given(path("/model/meta.llama3-x/invoke"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"generation": "ok"})))
        .mount(&server)
        .await;
    // `build_extra` takes `model_kwargs` out first: a declared field in it
    // stays there, and an argument also in it is no error (it wins).
    let model = InitChatModel::new("bedrock:meta.llama3-x")
        .kwarg("region_name", json!("us-east-1"))
        .kwarg("aws_access_key_id", json!("AKIDEXAMPLE"))
        .kwarg("aws_secret_access_key", json!("secret"))
        .kwarg("endpoint_url", json!(server.uri()))
        .kwarg("top_k", json!(1))
        .kwarg("model_kwargs", json!({"top_k": 2, "streaming": "x"}))
        .build()
        .unwrap();
    model.generate(&ChatRequest::new(vec![Message::human("hi")])).await.unwrap();
    let body: serde_json::Value = server.received_requests().await.unwrap()[0].body_json().unwrap();
    assert_eq!(body["top_k"], json!(2));
    assert_eq!(body["streaming"], json!("x"));
}

#[tokio::test]
async fn declared_converse_fields_are_fields_not_model_kwargs() {
    let server = MockServer::start().await;
    Mock::given(path("/model/anthropic.claude-x/converse"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            "metrics": {"latencyMs": 5}
        })))
        .mount(&server)
        .await;
    let base = || {
        InitChatModel::new("bedrock_converse:anthropic.claude-x")
            .kwarg("region_name", json!("us-west-2"))
            .kwarg("aws_access_key_id", json!("AKIDEXAMPLE"))
            .kwarg("aws_secret_access_key", json!("secret"))
            .kwarg("endpoint_url", json!(server.uri()))
    };
    let model = base()
        .kwarg("system", json!(["be brief"]))
        .kwarg("additional_model_response_field_paths", json!(["/stop_sequence"]))
        .build()
        .unwrap();
    model.generate(&ChatRequest::new(vec![Message::human("hi")])).await.unwrap();
    let body: serde_json::Value = server.received_requests().await.unwrap()[0].body_json().unwrap();
    assert_eq!(body["system"], json!([{"text": "be brief"}]));
    assert_eq!(body["additionalModelResponseFieldPaths"], json!(["/stop_sequence"]));
    assert!(body.get("additionalModelRequestFields").is_none(), "{body}");
    // `default_headers` go on every call; botocore `config` and `max_retries`
    // set the retries.
    let model = base()
        .kwarg("default_headers", json!({"x-team": "search"}))
        .kwarg("config", json!({"retries": {"max_attempts": 7}, "read_timeout": 5}))
        .build()
        .unwrap();
    model.generate(&ChatRequest::new(vec![Message::human("hi")])).await.unwrap();
    let request = &server.received_requests().await.unwrap()[1];
    assert_eq!(request.headers.get("x-team").unwrap(), "search");
    let Err(error) = base().kwarg("config", json!({"proxies": {}})).build() else {
        panic!("an unknown botocore setting was accepted");
    };
    assert!(error.to_string().contains("`proxies`"), "{error}");
    // A Python client object has no equivalent; it is refused, not sent
    // among the model's request fields.
    let Err(error) = base().kwarg("client", json!("boto3")).build() else {
        panic!("client was accepted");
    };
    assert!(error.to_string().contains("`client` is an argument of ChatBedrockConverse"));

    // `streaming=True` makes `invoke` stream.
    Mock::given(path("/model/anthropic.claude-3-haiku/converse-stream"))
        .respond_with(ResponseTemplate::new(500))
        .mount(&server)
        .await;
    let model = InitChatModel::new("bedrock_converse:anthropic.claude-3-haiku")
        .kwarg("region_name", json!("us-west-2"))
        .kwarg("aws_access_key_id", json!("AKIDEXAMPLE"))
        .kwarg("aws_secret_access_key", json!("secret"))
        .kwarg("endpoint_url", json!(server.uri()))
        .kwarg("streaming", json!(true))
        .kwarg("max_retries", json!(0))
        .build()
        .unwrap();
    let Err(error) = model.generate(&ChatRequest::new(vec![Message::human("hi")])).await else {
        panic!("did not stream");
    };
    assert!(error.to_string().contains("ConverseStream"), "{error}");
}

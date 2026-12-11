//! ChatBedrockConverse and BedrockEmbeddings against a mocked Bedrock
//! runtime.
#![allow(clippy::unwrap_used)]

use futures::StreamExt;
use langchain_aws::converse::{ServiceTier, Streaming};
use langchain_aws::eventstream::encode;
use langchain_aws::{AwsCredentials, BedrockAuth, BedrockEmbeddings, ChatBedrockConverse};
use langchain_core::language_models::{ToolChoice, collect_stream};
use langchain_core::messages::{ContentBlock, ReasoningContent, ToolMessage};
use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use langchain_http::HttpConfig;
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn auth() -> BedrockAuth {
    BedrockAuth::Credentials(AwsCredentials::new("AKIDEXAMPLE", SecretString::new("secret")))
}

fn model(server: &MockServer, id: &str) -> ChatBedrockConverse {
    ChatBedrockConverse::with_auth(
        id,
        &auth(),
        Some("us-east-1"),
        Some(HttpConfig::new(server.uri())),
    )
    .unwrap()
}

async fn sent(server: &MockServer, n: usize) -> Value {
    server.received_requests().await.unwrap()[n].body_json().unwrap()
}

fn tool() -> ToolDefinition {
    ToolDefinition {
        name: "get weather".into(),
        description: "Weather".into(),
        parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
    }
}

#[tokio::test]
async fn converse_request_reply_and_round_trip() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/model/anthropic.claude-3-7-sonnet-20250219-v1%3A0/converse"))
        .respond_with(ResponseTemplate::new(200).insert_header("x-amzn-RequestId", "req-1").set_body_json(json!({
            "output": {"message": {"role": "assistant", "content": [
                {"reasoningContent": {"reasoningText": {"text": "hmm", "signature": "sig"}}},
                {"text": "Let me check."},
                {"toolUse": {"toolUseId": "tu_1", "name": "get_weather", "input": {"city": "Paris"}}}
            ]}},
            "stopReason": "tool_use",
            "usage": {"inputTokens": 10, "outputTokens": 5, "totalTokens": 20,
                      "cacheReadInputTokens": 3, "cacheWriteInputTokens": 2},
            "metrics": {"latencyMs": 42}
        })))
        .mount(&server)
        .await;
    let model = model(&server, "anthropic.claude-3-7-sonnet-20250219-v1:0")
        .with_max_tokens(100)
        .with_temperature(0.5)
        .with_system(vec![json!("Be brief.")])
        .with_guardrails(json!({"guardrail_identifier": "g", "guardrail_version": "1"}));
    let request = ChatRequest::new(vec![Message::system("sys"), Message::human("weather?")])
        .with_tools(vec![tool()])
        .with_tool_choice(ToolChoice::Tool("get weather".into()));
    let reply = model.generate(&request).await.unwrap();

    let body = sent(&server, 0).await;
    assert!(server.received_requests().await.unwrap()[0].headers.get("authorization").is_some());
    assert_eq!(body["system"], json!([{"text": "Be brief."}, {"text": "sys"}]));
    assert_eq!(body["messages"], json!([{"role": "user", "content": [{"text": "weather?"}]}]));
    assert_eq!(body["inferenceConfig"], json!({"maxTokens": 100, "temperature": 0.5}));
    assert_eq!(
        body["toolConfig"],
        json!({"tools": [{"toolSpec": {"name": "get weather", "description": "Weather",
            "inputSchema": {"json": tool().parameters}}}],
            "toolChoice": {"tool": {"name": "get weather"}}})
    );
    assert_eq!(
        body["guardrailConfig"],
        json!({"guardrailIdentifier": "g", "guardrailVersion": "1"})
    );
    assert!(body.get("modelId").is_none());

    let mut reasoning = ReasoningContent { reasoning: "hmm".into(), ..ReasoningContent::default() };
    reasoning.extras.insert("signature".into(), "sig".into());
    assert_eq!(reply.content[0], ContentBlock::Reasoning(reasoning));
    assert_eq!(reply.content[1], ContentBlock::text("Let me check."));
    let calls: Vec<_> = reply.tool_calls().collect();
    assert_eq!((calls[0].id.as_str(), calls[0].args.clone()), ("tu_1", json!({"city": "Paris"})));
    let usage = reply.usage.clone().unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens, usage.total_tokens), (15, 5, 20));
    assert_eq!(usage.input_token_details.cache_read, Some(3));
    let meta = &reply.response_metadata;
    assert_eq!(meta["model_provider"], "bedrock_converse");
    assert_eq!(meta["finish_reason"], "tool_use");
    assert_eq!(meta["normalized_finish_reason"], "tool_call");
    assert_eq!(meta["metrics"]["latencyMs"], json!([42]));
    assert_eq!(meta["ResponseMetadata"]["RequestId"], "req-1");

    // The reply goes back as Converse blocks, with the tool result.
    let result = ToolMessage {
        tool_call_id: "tu_1".into(),
        name: "get_weather".into(),
        content: "sunny".into(),
        ..ToolMessage::default()
    };
    let request = ChatRequest::new(vec![
        Message::human("weather?"),
        Message::Ai(reply),
        Message::Tool(result),
    ])
    .with_tools(vec![tool()]);
    model.generate(&request).await.unwrap();
    let body = sent(&server, 1).await;
    assert_eq!(
        body["messages"],
        json!([
            {"role": "user", "content": [{"text": "weather?"}]},
            {"role": "assistant", "content": [
                {"reasoningContent": {"reasoningText": {"text": "hmm", "signature": "sig"}}},
                {"text": "Let me check."},
                {"toolUse": {"toolUseId": "tu_1", "input": {"city": "Paris"}, "name": "get_weather"}}
            ]},
            {"role": "user", "content": [{"toolResult": {
                "content": [{"text": "sunny"}], "toolUseId": "tu_1", "status": "success"}}]}
        ])
    );
}

#[tokio::test]
async fn provider_options_cache_points_and_structured_output() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "output": {"message": {"role": "assistant", "content": [{"text": "{\"a\": 1}"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}
        })))
        .mount(&server)
        .await;
    let model = model(&server, "us.anthropic.claude-sonnet-4-6")
        .with_service_tier(ServiceTier::Flex)
        .with_reasoning_effort("low")
        .unwrap();
    let mut request = ChatRequest::new(vec![
        Message::system("sys"),
        Message::human("a"),
        Message::Ai(AiMessage::new("b ")),
        Message::human("c"),
    ]);
    request.stop = vec!["END".into()];
    request.provider_options.insert(
        "bedrock_converse".into(),
        json!({"cache_control": {"type": "ephemeral", "ttl": "1h"},
               "request_metadata": {"k": "v"}, "top_p": 0.5}),
    );
    model.generate(&request).await.unwrap();
    let body = sent(&server, 0).await;
    let point = json!({"cachePoint": {"type": "default", "ttl": "1h"}});
    assert_eq!(body["system"], json!([{"text": "sys"}, point]));
    assert_eq!(
        body["messages"],
        json!([
            {"role": "user", "content": [{"text": "a"}]},
            {"role": "assistant", "content": [{"text": "b "}, point]},
            {"role": "user", "content": [{"text": "c"}, point]}
        ])
    );
    assert_eq!(body["inferenceConfig"], json!({"topP": 0.5, "stopSequences": ["END"]}));
    assert_eq!(body["serviceTier"], json!({"type": "flex"}));
    assert_eq!(body["requestMetadata"], json!({"k": "v"}));
    assert_eq!(
        body["additionalModelRequestFields"],
        json!({"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}})
    );

    request.provider_options.insert("bedrock_converse".into(), json!({"bogus": 1}));
    assert!(matches!(model.generate(&request).await, Err(Error::InvalidInput(_))));

    // Structured output with a JSON schema becomes `outputConfig`.
    let schema = langchain_core::language_models::StructuredSchema::from_value(json!({
        "title": "Answer", "type": "object", "properties": {"a": {"type": "integer"}}
    }))
    .unwrap();
    let options = langchain_core::language_models::StructuredOutputOptions::default()
        .method(langchain_core::language_models::StructuredOutputMethod::JsonSchema);
    let structured: langchain_core::language_models::StructuredOutput<Value> =
        langchain_core::language_models::with_structured_output(
            std::sync::Arc::new(model.clone()),
            schema,
            options,
        )
        .unwrap();
    let answer = structured.invoke(vec![Message::human("q")]).await.unwrap();
    assert_eq!(answer, Some(json!({"a": 1})));
    let body = sent(&server, 1).await;
    let format = &body["outputConfig"]["textFormat"];
    assert_eq!(format["type"], "json_schema");
    assert_eq!(format["structure"]["jsonSchema"]["name"], "Answer");
    assert_eq!(format["structure"]["jsonSchema"]["description"], "Answer");
    // The dictionary is sent as given (`copy.deepcopy(schema)`), key order
    // included.
    assert_eq!(
        format["structure"]["jsonSchema"]["schema"],
        "{\"title\": \"Answer\", \"type\": \"object\", \"properties\": {\"a\": {\"type\": \
         \"integer\"}}, \"additionalProperties\": false}"
    );

    // Function calling that cannot force the tool (thinking on): a reply
    // without tool calls fails with Bedrock's admonition.
    let schema = langchain_core::language_models::StructuredSchema::from_value(json!({
        "title": "Answer", "type": "object", "properties": {"a": {"type": "integer"}}
    }))
    .unwrap();
    let structured: langchain_core::language_models::StructuredOutput<Value> =
        langchain_core::language_models::with_structured_output(
            std::sync::Arc::new(model.clone()),
            schema,
            langchain_core::language_models::StructuredOutputOptions::default(),
        )
        .unwrap();
    let err = structured.invoke(vec![Message::human("q")]).await.unwrap_err();
    assert!(
        err.to_string().contains(
            "ChatBedrockConverse structured output relies on forced tool calling, which is not \
             supported for this model. This method will raise \
             langchain_core.exceptions.OutputParserException if tool calls are not generated. \
             Consider adjusting your prompt to ensure the tool is called. For Claude 3/4 \
             models, you can also support forced tool use by disabling `thinking`."
        ),
        "{err}"
    );
    let body = sent(&server, 2).await;
    assert!(body["toolConfig"].get("toolChoice").is_none(), "{body}");
}

fn event(kind: &str, payload: Value) -> Vec<u8> {
    encode(
        &[(":event-type", kind), (":content-type", "application/json"), (":message-type", "event")],
        payload.to_string().as_bytes(),
    )
}

#[tokio::test]
async fn converse_stream_events() {
    let mut body = Vec::new();
    for (kind, payload) in [
        ("messageStart", json!({"role": "assistant", "p": "abc"})),
        (
            "contentBlockDelta",
            json!({"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "think"}}}),
        ),
        (
            "contentBlockDelta",
            json!({"contentBlockIndex": 0, "delta": {"reasoningContent": {"signature": "sig"}}}),
        ),
        ("contentBlockStop", json!({"contentBlockIndex": 0})),
        ("contentBlockDelta", json!({"contentBlockIndex": 1, "delta": {"text": "Hel"}})),
        ("contentBlockDelta", json!({"contentBlockIndex": 1, "delta": {"text": "lo"}})),
        (
            "contentBlockStart",
            json!({"contentBlockIndex": 2, "start": {"toolUse": {"toolUseId": "tu", "name": "t"}}}),
        ),
        (
            "contentBlockDelta",
            json!({"contentBlockIndex": 2, "delta": {"toolUse": {"input": "{\"x\": "}}}),
        ),
        (
            "contentBlockDelta",
            json!({"contentBlockIndex": 2, "delta": {"toolUse": {"input": "1}"}}}),
        ),
        ("messageStop", json!({"stopReason": "tool_use"})),
        (
            "metadata",
            json!({"usage": {"inputTokens": 4, "outputTokens": 6, "totalTokens": 10},
                             "metrics": {"latencyMs": 7}}),
        ),
    ] {
        body.extend(event(kind, payload));
    }
    let server = MockServer::start().await;
    Mock::given(path("/model/anthropic.claude-3-5-sonnet-20240620-v1%3A0/converse-stream"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(body, "application/vnd.amazon.eventstream"),
        )
        .mount(&server)
        .await;
    let model = model(&server, "anthropic.claude-3-5-sonnet-20240620-v1:0");
    assert_eq!(model.streaming(), Streaming::Enabled);
    let request = ChatRequest::new(vec![Message::human("h")]).with_tools(vec![tool()]);
    let reply = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();
    let mut reasoning = ReasoningContent {
        reasoning: "think".into(),
        index: Some(json!(0)),
        ..ReasoningContent::default()
    };
    reasoning.extras.insert("signature".into(), "sig".into());
    assert_eq!(reply.content[0], ContentBlock::Reasoning(reasoning));
    assert_eq!(
        reply.content[1],
        ContentBlock::Text {
            text: "Hello".into(),
            annotations: Vec::new(),
            id: None,
            index: Some(json!(1)),
            extras: serde_json::Map::new(),
        }
    );
    let calls: Vec<_> = reply.tool_calls().collect();
    assert_eq!((calls[0].id.as_str(), calls[0].args.clone()), ("tu", json!({"x": 1})));
    assert_eq!(reply.usage.unwrap().total_tokens, 10);
    assert_eq!(reply.response_metadata["stopReason"], "tool_use");
    assert_eq!(reply.response_metadata["model_name"], "anthropic.claude-3-5-sonnet-20240620-v1:0");
    assert_eq!(reply.response_metadata["model_provider"], "bedrock_converse");
}

#[tokio::test]
async fn stream_errors_and_context_overflow() {
    let server = MockServer::start().await;
    let mut body = event("messageStart", json!({"role": "assistant"}));
    body.extend(encode(
        &[(":exception-type", "throttlingException"), (":message-type", "exception")],
        br#"{"message": "slow down"}"#,
    ));
    Mock::given(path("/model/m.x/converse-stream"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(body, "application/vnd.amazon.eventstream"),
        )
        .mount(&server)
        .await;
    Mock::given(path("/model/m.x/converse"))
        .respond_with(
            ResponseTemplate::new(400)
                .insert_header("x-amzn-ErrorType", "ValidationException")
                .set_body_json(json!({"message": "Input is too long for requested model."})),
        )
        .mount(&server)
        .await;
    let chat = model(&server, "m.x").with_streaming(Streaming::Enabled);
    let request = ChatRequest::new(vec![Message::human("h")]);
    let chunks: Vec<_> = chat.stream(&request).await.unwrap().collect().await;
    let error = chunks.into_iter().find_map(std::result::Result::err).unwrap();
    assert!(error.is_retryable(), "{error}");
    assert!(error.to_string().contains("slow down"));
    let error = chat.generate(&request).await.unwrap_err();
    assert!(matches!(error, Error::ContextOverflow { .. }), "{error}");
    // botocore's `ClientError` text.
    assert_eq!(
        error.to_string(),
        "An error occurred (ValidationException) when calling the Converse operation: Input is \
         too long for requested model."
    );

    // A stream without `messageStop` is incomplete.
    let server = MockServer::start().await;
    Mock::given(path("/model/m.x/converse-stream"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            event("messageStart", json!({"role": "assistant"})),
            "application/vnd.amazon.eventstream",
        ))
        .mount(&server)
        .await;
    let chat = model(&server, "m.x").with_streaming(Streaming::Enabled);
    let chunks: Vec<_> = chat.stream(&request).await.unwrap().collect().await;
    let error = chunks.into_iter().find_map(std::result::Result::err).unwrap();
    assert!(error.to_string().contains("missing messageStop"));
}

#[tokio::test]
async fn documents_media_and_tool_text_fallback() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
            "stopReason": "end_turn", "usage": {"inputTokens": 1, "outputTokens": 1}
        })))
        .mount(&server)
        .await;
    let model = model(&server, "amazon.nova-pro-v1:0");
    let pdf = langchain_core::messages::DataContent::from_base64("application/pdf", "YWJj");
    let png = langchain_core::messages::DataContent::from_base64("image/png", "YWJj");
    let mut tool_call = AiMessage::new("");
    tool_call.content = vec![ContentBlock::ToolCall(langchain_core::messages::ToolCall {
        extras: Default::default(),
        id: "c1".into(),
        name: "t".into(),
        args: json!({"q": "é"}),
    })];
    let request = ChatRequest::new(vec![
        Message::human_blocks(vec![
            ContentBlock::text("read"),
            ContentBlock::File(pdf),
            ContentBlock::Image(png),
        ]),
        Message::Ai(tool_call),
        Message::Tool(ToolMessage {
            tool_call_id: "c1".into(),
            name: "t".into(),
            content: "done".into(),
            is_error: true,
            ..ToolMessage::default()
        }),
    ]);
    model.generate(&request).await.unwrap();
    let body = sent(&server, 0).await;
    assert_eq!(
        body["messages"],
        json!([
            {"role": "user", "content": [
                {"text": "read"},
                {"document": {"format": "pdf", "source": {"bytes": "YWJj"}, "name": "ba7816bf8f01"}},
                {"image": {"format": "png", "source": {"bytes": "YWJj"}}}
            ]},
            {"role": "assistant", "content": [{"text": "[Called t with parameters: {\"q\": \"é\"}]"}]},
            {"role": "user", "content": [{"text": "[Tool output: done]"}]}
        ])
    );
    assert_eq!(body["inferenceConfig"], json!({}));
}

#[tokio::test]
async fn api_key_and_embeddings() {
    let server = MockServer::start().await;
    Mock::given(path("/model/amazon.titan-embed-text-v2%3A0/invoke"))
        .and(header("authorization", "Bearer key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"embedding": [3.0, 4.0]})))
        .mount(&server)
        .await;
    Mock::given(path("/model/cohere.embed-english-v3/invoke"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"embeddings": [[1.0], [2.0]]})),
        )
        .mount(&server)
        .await;
    let key = BedrockAuth::ApiKey(SecretString::new("key"));
    let config = || Some(HttpConfig::new(server.uri()));
    let titan = BedrockEmbeddings::with_auth(
        "amazon.titan-embed-text-v2:0",
        &key,
        Some("us-east-1"),
        config(),
    )
    .unwrap()
    .with_dimensions(256)
    .with_normalize(true);
    assert_eq!(titan.embed_query("a\nb").await.unwrap(), vec![0.6, 0.8]);
    assert_eq!(sent(&server, 0).await, json!({"inputText": "a b", "dimensions": 256}));
    let cohere =
        BedrockEmbeddings::with_auth("cohere.embed-english-v3", &key, Some("us-east-1"), config())
            .unwrap();
    let vectors = cohere.embed_documents(&["x".into(), "y".into()]).await.unwrap();
    assert_eq!(vectors, vec![vec![1.0], vec![2.0]]);
    assert_eq!(
        sent(&server, 1).await,
        json!({"input_type": "search_document", "texts": ["x", "y"]})
    );
    cohere.embed_query("q").await.unwrap();
    assert_eq!(sent(&server, 2).await, json!({"input_type": "search_query", "texts": ["q"]}));
}

#[tokio::test]
async fn resolves_application_inference_profiles_and_retry_counts() {
    let arn = "arn:aws:bedrock:us-east-1:123:application-inference-profile/abc";
    let server = MockServer::start().await;
    let encoded = "arn%3Aaws%3Abedrock%3Aus-east-1%3A123%3Aapplication-inference-profile%2Fabc";
    Mock::given(wiremock::matchers::method("GET"))
        .and(path(format!("/inference-profiles/{encoded}").as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"models": [
            {"modelArn": "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-sonnet-4-5-20250929-v1:0"}
        ]})))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(path(format!("/model/{encoded}/converse").as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            "metrics": {"latencyMs": 5}
        })))
        .mount(&server)
        .await;
    let request = ChatRequest::new(vec![Message::human("h")]);
    // An ARN needs an explicit provider, as in Python.
    assert!(model(&server, arn).generate(&request).await.is_err());
    let chat = model(&server, arn).with_provider("anthropic");
    let reply = chat.generate(&request).await.unwrap();
    assert_eq!(reply.response_metadata["model_name"], "anthropic.claude-sonnet-4-5-20250929-v1:0");
    assert_eq!(reply.response_metadata["ResponseMetadata"]["RetryAttempts"], 0);
    chat.generate(&request).await.unwrap();
}

#[tokio::test]
async fn prompt_prefill_structured_output() {
    let server = MockServer::start().await;
    Mock::given(path("/model/anthropic.claude-x/converse"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "output": {"message": {"role": "assistant", "content": [{"text": "\n{\"a\": 1}\n"}]}},
            "stopReason": "stop_sequence",
            "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            "metrics": {"latencyMs": 5}
        })))
        .mount(&server)
        .await;
    let chat = model(&server, "anthropic.claude-x");
    let schema = json!({"title": "T", "type": "object", "properties": {"a": {"type": "integer"}}});
    let prefill = chat.with_prompt_prefill_output::<Value>(&schema, vec!["x".into()]).unwrap();
    let value = prefill.invoke(&[Message::system("s"), Message::human("h")]).await.unwrap();
    assert_eq!(value, json!({"a": 1}));
    let body = sent(&server, 0).await;
    let system = body["system"][0]["text"].as_str().unwrap();
    assert!(system.starts_with("s\n\nYou MUST respond with a single JSON object"), "{system}");
    assert!(system.ends_with(
        "## Response Schema:\n{\n  \"properties\": {\n    \"a\": {\n      \"type\": \"integer\"\n    }\n  }\n}\n"
    ));
    assert_eq!(body["messages"][1]["role"], "assistant");
    assert_eq!(body["messages"][1]["content"][0]["text"], "```json");
    assert_eq!(body["inferenceConfig"]["stopSequences"], json!(["x", "```"]));
}

#[tokio::test]
async fn profiles_gate_effort_temperature_and_system_messages() {
    assert!(langchain_aws::profiles::len() > 200);
    let server = MockServer::start().await;
    let reply = json!({
        "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}
    });
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(reply))
        .mount(&server)
        .await;
    // This model takes no temperature, and takes a system message in place.
    let chat = model(&server, "anthropic.claude-fable-5-2").with_temperature(0.3);
    let profile = chat.profile().unwrap();
    assert_eq!(profile.temperature, Some(false));
    assert_eq!(profile.mid_conversation_tools, None);
    let request = ChatRequest::new(vec![
        Message::system("first"),
        Message::human("a"),
        Message::system("later"),
        Message::Ai(AiMessage::new("b")),
        Message::human("c"),
    ]);
    chat.generate(&request).await.unwrap();
    let body = sent(&server, 0).await;
    assert!(body["inferenceConfig"].get("temperature").is_none(), "{body}");
    assert_eq!(profile.mid_conversation_system_messages, Some(true));
    assert_eq!(body["system"], json!([{"text": "first"}]));
    assert_eq!(body["messages"][1], json!({"role": "system", "content": [{"text": "later"}]}));
    // An effort outside the profile's levels is an error when the model is built.
    let error =
        model(&server, "anthropic.claude-sonnet-4-6").with_reasoning_effort("xhigh").unwrap_err();
    assert!(
        error.to_string().contains("Valid values: ['low', 'medium', 'high', 'max']"),
        "{error}"
    );
}

#[tokio::test]
async fn review_fixes_model_name_count_tokens_and_nova_reasoning() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/model/us.anthropic.claude-sonnet-4-20250514-v1%3A0/converse"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/model/anthropic.claude-sonnet-4-20250514-v1%3A0/count-tokens"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"inputTokens": 17})))
        .mount(&server)
        .await;
    let llm = model(&server, "us.anthropic.claude-sonnet-4-20250514-v1:0");
    let reply = llm.generate(&ChatRequest::new(vec![Message::human("hello")])).await.unwrap();
    // `base_model_id or model_id`: the geographic prefix stays.
    assert_eq!(
        reply.response_metadata["model_name"],
        json!("us.anthropic.claude-sonnet-4-20250514-v1:0")
    );
    let messages = vec![Message::system("be brief"), Message::human("hello")];
    assert_eq!(llm.get_num_tokens_from_messages(&messages, None).await.unwrap(), 17);
    let body = sent(&server, 1).await;
    assert_eq!(body["input"]["converse"]["system"], json!([{"text": "be brief"}]));
    assert_eq!(body["input"]["converse"]["messages"][0]["content"], json!([{"text": "hello"}]));

    // Nova 2 reasoning configs are checked as `_validate_nova_reasoning_config` does.
    let mut fields = serde_json::Map::new();
    fields.insert("reasoningConfig".into(), json!({"type": "enabled"}));
    let error = model(&server, "amazon.nova-2-lite-v1:0")
        .with_additional_model_request_fields(fields)
        .unwrap_err()
        .to_string();
    assert!(error.contains("'maxReasoningEffort' must be specified"), "{error}");
    let mut fields = serde_json::Map::new();
    fields
        .insert("reasoningConfig".into(), json!({"type": "enabled", "maxReasoningEffort": "max"}));
    let error = model(&server, "amazon.nova-2-lite-v1:0")
        .with_additional_model_request_fields(fields.clone())
        .unwrap_err()
        .to_string();
    assert!(error.contains("Invalid maxReasoningEffort: 'max'"), "{error}");
    // Fine for another model, until the base model makes it Nova 2: the
    // request checks again.
    let later = model(&server, "arn:aws:bedrock:us-east-1:1:application-inference-profile/p")
        .with_provider("amazon")
        .with_additional_model_request_fields(fields)
        .unwrap()
        .with_base_model("amazon.nova-2-lite-v1:0");
    let error =
        later.generate(&ChatRequest::new(vec![Message::human("x")])).await.unwrap_err().to_string();
    assert!(error.contains("Invalid maxReasoningEffort: 'max'"), "{error}");
    // `reasoning_effort` fields are checked the same way.
    let error = model(&server, "amazon.nova-2-lite-v1:0")
        .with_reasoning_effort("max")
        .unwrap_err()
        .to_string();
    assert!(error.contains("reasoning_effort='max' is not supported"), "{error}");

    // Unsupported tool choice: Python's message, tuple and all.
    let llama = model(&server, "meta.llama3-1-70b-instruct-v1:0");
    let request = ChatRequest::new(vec![Message::human("x")])
        .with_tools(vec![tool()])
        .with_tool_choice(ToolChoice::Any);
    let error = llama.generate(&request).await.unwrap_err().to_string();
    assert!(
        error.contains(
            "does not currently support tool_choice of type any. The following \
                        tool_choice types are supported: ('auto',). Please see"
        ),
        "{error}"
    );
}

#[tokio::test]
async fn token_count_falls_back_to_gpt2() {
    let server = MockServer::start().await;
    let llm = model(&server, "meta.llama3-1-70b-instruct-v1:0");
    // "Human: hello world" is 4 GPT-2 tokens: "Human", ":", " hello", " world".
    let n = llm.get_num_tokens_from_messages(&[Message::human("hello world")], None).await.unwrap();
    assert_eq!(n, 4);
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn guard_last_turn_only_in_any_order_and_index_merged_runs() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/model/anthropic.claude-3-haiku-20240307-v1%3A0/converse"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}
        })))
        .mount(&server)
        .await;
    let id = "anthropic.claude-3-haiku-20240307-v1:0";
    let guardrails = json!({"guardrailIdentifier": "g", "guardrailVersion": "1"});
    let request = ChatRequest::new(vec![Message::human("hi")]);
    // Guardrails given after `guard_last_turn_only`, or before: the same.
    for chat in [
        model(&server, id).with_guard_last_turn_only(true).with_guardrails(guardrails.clone()),
        model(&server, id).with_guardrails(guardrails.clone()).with_guard_last_turn_only(true),
    ] {
        chat.generate(&request).await.unwrap();
        let requests = server.received_requests().await.unwrap();
        let body: Value = requests.last().unwrap().body_json().unwrap();
        assert_eq!(
            body["messages"][0]["content"],
            json!([{"guardContent": {"text": {"text": "hi"}}}])
        );
    }
    // Without guardrails it is an error.
    let error = model(&server, id)
        .with_guard_last_turn_only(true)
        .generate(&request)
        .await
        .unwrap_err()
        .to_string();
    assert!(error.contains("`guard_last_turn_only=True` but no `guardrail_config`"), "{error}");

    // Consecutive human messages merge as `merge_lists` does: blocks with
    // the same `index` become one.
    let indexed = |text: &str| ContentBlock::Text {
        text: text.into(),
        annotations: Vec::new(),
        id: None,
        index: Some(json!(0)),
        extras: serde_json::Map::new(),
    };
    let request = ChatRequest::new(vec![
        Message::human_blocks(vec![indexed("a")]),
        Message::human_blocks(vec![indexed("b")]),
        Message::human_blocks(vec![]),
    ]);
    let before = server.received_requests().await.unwrap().len();
    model(&server, id).generate(&request).await.unwrap();
    let body: Value = server.received_requests().await.unwrap()[before].body_json().unwrap();
    assert_eq!(body["messages"], json!([{"role": "user", "content": [{"text": "ab"}]}]));
}

#[test]
fn default_clients_use_botocores_timeouts_and_retries() {
    let config =
        langchain_aws::botocore_http_config("https://bedrock-runtime.us-east-1.amazonaws.com");
    assert_eq!(config.timeout, std::time::Duration::from_secs(60));
    assert_eq!(config.connect_timeout, std::time::Duration::from_secs(60));
    assert_eq!(config.retry.max_retries, 4);
    assert!(config.retry.ignore_retry_after);
}

#[tokio::test]
async fn embeddings_review_fixes() {
    use langchain_core::embeddings::Embeddings;
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"embedding": [3.0, 4.0]})))
        .mount(&server)
        .await;
    let embeddings = BedrockEmbeddings::with_auth(
        "amazon.titan-embed-text-v2:0",
        &auth(),
        Some("us-east-1"),
        Some(HttpConfig::new(server.uri())),
    )
    .unwrap()
    .with_normalize(true);
    assert_eq!(embeddings.embed_query("a").await.unwrap(), vec![0.6, 0.8]);

    let cohere = BedrockEmbeddings::with_auth(
        "cohere.embed-v4:0",
        &auth(),
        Some("us-east-1"),
        Some(HttpConfig::new(server.uri())),
    )
    .unwrap();
    let error = cohere.embed_documents(&["x".repeat(512_001)]).await.unwrap_err();
    assert!(
        error.to_string().contains(
            "The Cohere Embed v4 embedding API does not support texts longer than approximately \
             128K tokens (~512,000 characters)."
        ),
        "{error}"
    );
}

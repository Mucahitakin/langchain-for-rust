//! ChatBedrock (InvokeModel) against a mocked Bedrock runtime.
#![allow(clippy::unwrap_used)]

use base64::Engine;
use langchain_aws::eventstream::encode;
use langchain_aws::{AwsCredentials, BedrockAuth, ChatBedrock};
use langchain_core::language_models::collect_stream;
use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use langchain_http::HttpConfig;
use serde_json::{Value, json};
use wiremock::matchers::path;
use wiremock::{Mock, MockServer, ResponseTemplate};

fn model(server: &MockServer, id: &str) -> ChatBedrock {
    let auth =
        BedrockAuth::Credentials(AwsCredentials::new("AKIDEXAMPLE", SecretString::new("secret")));
    ChatBedrock::with_auth(id, &auth, Some("us-east-1"), Some(HttpConfig::new(server.uri())))
        .unwrap()
}

async fn sent(server: &MockServer) -> Value {
    server.received_requests().await.unwrap()[0].body_json().unwrap()
}

#[tokio::test]
async fn anthropic_messages_api() {
    let server = MockServer::start().await;
    Mock::given(path("/model/anthropic.claude-x/invoke"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("x-amzn-bedrock-input-token-count", "10")
                .insert_header("x-amzn-bedrock-output-token-count", "3")
                .set_body_json(json!({
                    "content": [{"type": "text", "text": "Hi"},
                                {"type": "tool_use", "id": "t1", "name": "f", "input": {"a": 1}}],
                    "stop_reason": "tool_use"
                })),
        )
        .mount(&server)
        .await;
    let chat = model(&server, "anthropic.claude-x").with_temperature(0.5);
    let mut request = ChatRequest::new(vec![Message::system("be brief"), Message::human("hello")]);
    request.tools = vec![ToolDefinition {
        name: "f".into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    }];
    let reply = chat.generate(&request).await.unwrap();
    assert_eq!(reply.text(), "Hi");
    assert_eq!(reply.tool_calls().next().unwrap().args, json!({"a": 1}));
    assert_eq!(reply.usage.as_ref().unwrap().total_tokens, 13);
    assert_eq!(reply.additional_kwargs["model_id"], "anthropic.claude-x");
    assert_eq!(reply.response_metadata["model_provider"], "bedrock");
    assert_eq!(
        sent(&server).await,
        json!({
            "anthropic_version": "bedrock-2023-05-31",
            "system": "be brief",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [{"name": "f", "description": "d", "input_schema": {"type": "object"}}],
            "max_tokens": 1024,
            "temperature": 0.5
        })
    );
}

#[tokio::test]
async fn llama3_prompt_and_titan() {
    let server = MockServer::start().await;
    Mock::given(path("/model/meta.llama3-8b-instruct-v1%3A0/invoke"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "generation": "ok", "stop_reason": "stop"})))
        .mount(&server)
        .await;
    let chat = model(&server, "meta.llama3-8b-instruct-v1:0").with_max_tokens(5);
    let reply = chat
        .generate(&ChatRequest::new(vec![Message::system("s"), Message::human("h")]))
        .await
        .unwrap();
    assert_eq!(reply.text(), "ok");
    assert_eq!(
        sent(&server).await,
        json!({
            "prompt": "<|begin_of_text|>\n<|start_header_id|>system<|end_header_id|>s<|eot_id|>\n\
                       <|start_header_id|>user<|end_header_id|>h<|eot_id|>\n\
                       <|start_header_id|>assistant<|end_header_id|>\n\n",
            "max_gen_len": 5
        })
    );
    let prompt = langchain_aws::bedrock::convert_messages_to_prompt(
        "amazon",
        &[Message::human("h")],
        "amazon.titan-text-express-v1",
    )
    .unwrap();
    assert_eq!(prompt, "\n\nUser: h\n\nBot:");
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
async fn streams_messages_api_events() {
    let server = MockServer::start().await;
    let body: Vec<u8> = [
        chunk(json!({"type": "message_start", "message": {}})),
        chunk(json!({"type": "content_block_delta", "index": 0,
                     "delta": {"type": "text_delta", "text": "He"}})),
        chunk(json!({"type": "content_block_delta", "index": 0,
                     "delta": {"type": "text_delta", "text": "llo"}})),
        chunk(json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}})),
        chunk(json!({"type": "message_stop", "amazon-bedrock-invocationMetrics":
                     {"inputTokenCount": 4, "outputTokenCount": 2}})),
    ]
    .concat();
    Mock::given(path("/model/anthropic.claude-x/invoke-with-response-stream"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(body, "application/vnd.amazon.eventstream"),
        )
        .mount(&server)
        .await;
    let chat = model(&server, "anthropic.claude-x");
    let stream = chat.stream(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    let message = collect_stream(stream).await.unwrap();
    assert_eq!(message.text(), "Hello");
    assert_eq!(message.usage.unwrap().total_tokens, 6);
    assert_eq!(message.stop_reason, Some(messages::StopReason::EndTurn));
}

#[tokio::test]
async fn region_comes_from_the_profile_config() {
    let dir = std::env::temp_dir().join(format!("lc-aws-region-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let config = dir.join("config");
    std::fs::write(
        &config,
        "[profile work]\nregion = eu-west-3\naws_access_key_id = AKID\naws_secret_access_key = s\n",
    )
    .unwrap();
    let config_path = config.to_string_lossy().into_owned();
    let env: langchain_aws::credentials::EnvLookup = std::sync::Arc::new(move |name: &str| {
        (name == "AWS_CONFIG_FILE").then(|| config_path.clone())
    });
    let auth = BedrockAuth::Chain { profile: Some("work".into()), env };
    let server = MockServer::start().await;
    Mock::given(path("/model/meta.llama2-x/invoke"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"generation": "ok"})))
        .mount(&server)
        .await;
    // Without a region argument or variable, the profile's region signs.
    if std::env::var("AWS_REGION").is_err() && std::env::var("AWS_DEFAULT_REGION").is_err() {
        let chat = ChatBedrock::with_auth(
            "meta.llama2-x",
            &auth,
            None,
            Some(HttpConfig::new(server.uri())),
        )
        .unwrap();
        chat.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
        let request = &server.received_requests().await.unwrap()[0];
        let signature = request.headers.get("authorization").unwrap().to_str().unwrap();
        assert!(signature.contains("/eu-west-3/bedrock/"), "{signature}");
        assert!(signature.contains("Credential=AKID/"), "{signature}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[tokio::test]
async fn anthropic_citations_cache_control_tools_prompt_and_v1_history() {
    let server = MockServer::start().await;
    let reply_body = json!({
        "content": [
            {"type": "thinking", "thinking": "hmm", "signature": "sig"},
            {"type": "text", "text": "Paris", "citations": [{"type": "char_location",
              "cited_text": "Paris is", "document_index": 0, "document_title": "Doc",
              "start_char_index": 0, "end_char_index": 8}]}
        ],
        "stop_reason": "end_turn"
    });
    Mock::given(path("/model/anthropic.claude-sonnet-4-x/invoke"))
        .respond_with(ResponseTemplate::new(200).set_body_json(reply_body))
        .mount(&server)
        .await;
    let chat = model(&server, "anthropic.claude-sonnet-4-x");
    let mut request = ChatRequest::new(vec![Message::human("where?")]);
    request
        .provider_options
        .insert("bedrock".into(), json!({"cache_control": {"type": "ephemeral"}}));
    let reply = chat.generate(&request).await.unwrap();
    // Thinking keeps the reply's blocks: reasoning with its signature,
    // text with the citation as an annotation.
    let content = serde_json::to_value(&reply.content).unwrap();
    assert_eq!(content[0]["type"], "reasoning");
    assert_eq!(content[0]["extras"]["signature"], "sig");
    assert_eq!(content[1]["annotations"][0]["cited_text"], "Paris is");
    let body = sent(&server).await;
    assert_eq!(
        body["messages"],
        json!([{"role": "user", "content": [{"type": "text", "text": "where?",
                                             "cache_control": {"type": "ephemeral"}}]}])
    );

    // The reply sent back: `_convert_from_v1_to_anthropic`.
    let history = ChatRequest::new(vec![
        Message::human("where?"),
        Message::Ai(reply),
        Message::human("sure?"),
    ]);
    chat.generate(&history).await.unwrap();
    let body: Value = server.received_requests().await.unwrap()[1].body_json().unwrap();
    assert_eq!(
        body["messages"][1]["content"],
        json!([
            {"type": "thinking", "thinking": "hmm", "signature": "sig"},
            {"type": "text", "text": "Paris", "citations": [{"type": "char_location",
              "cited_text": "Paris is", "document_title": "Doc", "document_index": 0,
              "start_char_index": 0, "end_char_index": 8}]}
        ])
    );

    // Without native tool use (no `claude-` in the base model), tools go in
    // the system prompt.
    Mock::given(path("/model/arn%3Aaws%3Abedrock%3Aus-east-1%3A1%3Acustom-model%2Fm/invoke"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"content": [{"type": "text", "text": "ok"}]})),
        )
        .mount(&server)
        .await;
    let custom =
        model(&server, "arn:aws:bedrock:us-east-1:1:custom-model/m").with_provider("anthropic");
    let mut request = ChatRequest::new(vec![Message::system("sys"), Message::human("hi")]);
    request.tools = vec![ToolDefinition {
        name: "f".into(),
        description: "d".into(),
        parameters: json!({"type": "object", "properties": {"a": {"type": "string", "description": "x"}}}),
    }];
    custom.generate(&request).await.unwrap();
    let body: Value = server.received_requests().await.unwrap()[2].body_json().unwrap();
    assert!(body.get("tools").is_none());
    let system = body["system"].as_str().unwrap();
    assert!(system.starts_with("In this environment you have access to a set of tools"));
    assert!(system.contains("<parameter>\n<name>a</name>\n<type>string</type>\n<description>x</description>\n</parameter>"));
    assert!(system.ends_with("</tools>\nsys"));
}

#[tokio::test]
async fn application_inference_profile_of_nova_uses_converse() {
    let server = MockServer::start().await;
    let id = "arn:aws:bedrock:us-east-1:1:application-inference-profile/p";
    Mock::given(path("/inference-profiles/arn%3Aaws%3Abedrock%3Aus-east-1%3A1%3Aapplication-inference-profile%2Fp"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "models": [{"modelArn": "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-pro-v1:0"}]
        })))
        .mount(&server)
        .await;
    Mock::given(path(
        "/model/arn%3Aaws%3Abedrock%3Aus-east-1%3A1%3Aapplication-inference-profile%2Fp/converse",
    ))
    .respond_with(ResponseTemplate::new(200).set_body_json(json!({
        "output": {"message": {"role": "assistant", "content": [{"text": "hi"}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}
    })))
    .mount(&server)
    .await;
    let chat = model(&server, id).with_provider("amazon").with_max_tokens(7);
    let reply = chat.generate(&ChatRequest::new(vec![Message::human("x")])).await.unwrap();
    assert_eq!(reply.text(), "hi");
    let requests = server.received_requests().await.unwrap();
    let body: Value = requests.last().unwrap().body_json().unwrap();
    assert_eq!(body["inferenceConfig"]["maxTokens"], 7);
}

#[tokio::test]
async fn streams_citations_and_sends_foreign_reasoning_as_python_does() {
    let server = MockServer::start().await;
    let citation = json!({"type": "char_location", "cited_text": "Paris is",
                          "document_index": 0, "document_title": "Doc",
                          "start_char_index": 0, "end_char_index": 8});
    let body: Vec<u8> = [
        chunk(json!({"type": "message_start", "message": {}})),
        chunk(json!({"type": "content_block_delta", "index": 0,
                     "delta": {"type": "text_delta", "text": "Paris"}})),
        chunk(json!({"type": "content_block_delta", "index": 0,
                     "delta": {"type": "citations_delta", "citation": citation}})),
        chunk(json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}})),
        chunk(json!({"type": "message_stop"})),
    ]
    .concat();
    Mock::given(path("/model/anthropic.claude-x/invoke-with-response-stream"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(body, "application/vnd.amazon.eventstream"),
        )
        .mount(&server)
        .await;
    Mock::given(path("/model/anthropic.claude-x/invoke"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"content": [{"type": "text", "text": "ok"}]})),
        )
        .mount(&server)
        .await;
    let chat = model(&server, "anthropic.claude-x");
    let stream = chat.stream(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    let message = collect_stream(stream).await.unwrap();
    // `citations_delta`: the citation joins the text block at its index.
    let content = serde_json::to_value(&message.content).unwrap();
    assert_eq!(content.as_array().unwrap().len(), 1, "{content}");
    assert_eq!(content[0]["text"], "Paris");
    assert_eq!(content[0]["annotations"][0]["cited_text"], "Paris is");

    // Reasoning another provider keeps in the content is sent in that
    // provider's form, as Python does (the API rejects it); `ChatAnthropic`'s
    // goes back as thinking; DeepSeek's is outside the content in Python.
    let ai = |provider: &str| {
        let mut extras = serde_json::Map::new();
        extras.insert("signature".into(), json!("sig"));
        let mut ai = AiMessage {
            content: vec![
                ContentBlock::Reasoning(messages::ReasoningContent {
                    reasoning: "hmm".into(),
                    extras,
                    ..Default::default()
                }),
                ContentBlock::text("a"),
            ],
            ..AiMessage::default()
        };
        ai.response_metadata.insert("model_provider".into(), json!(provider));
        Message::Ai(ai)
    };
    for (provider, expected) in [
        (
            "openai",
            json!([{"type": "text", "text": "a"},
                   {"type": "reasoning", "signature": "sig",
                    "summary": [{"type": "summary_text", "text": "hmm"}]}]),
        ),
        ("deepseek", json!([{"type": "text", "text": "a"}])),
        (
            "anthropic",
            json!([{"thinking": "hmm", "type": "thinking", "signature": "sig"},
                   {"type": "text", "text": "a"}]),
        ),
    ] {
        let request =
            ChatRequest::new(vec![Message::human("q"), ai(provider), Message::human("again")]);
        chat.generate(&request).await.unwrap();
        let requests = server.received_requests().await.unwrap();
        let body: Value = requests.last().unwrap().body_json().unwrap();
        assert_eq!(body["messages"][1]["content"], expected, "{provider}");
    }
}

#[tokio::test]
async fn invoke_errors_read_as_botocore_with_the_converse_hint() {
    let server = MockServer::start().await;
    Mock::given(path("/model/meta.llama3-8b-instruct-v1%3A0/invoke"))
        .respond_with(
            ResponseTemplate::new(400)
                .insert_header("x-amzn-ErrorType", "ValidationException")
                .set_body_json(json!({"message": "Malformed input request: bad"})),
        )
        .mount(&server)
        .await;
    let chat = model(&server, "meta.llama3-8b-instruct-v1:0");
    let error = chat.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap_err();
    let text = error.to_string();
    assert!(
        text.contains(
            "An error occurred (ValidationException) when calling the InvokeModel operation: \
             Malformed input request: bad\nmeta.llama3-8b-instruct-v1:0 may not support the \
             request format"
        ),
        "{text}"
    );
    // InvokeModel errors are not turned into context overflows.
    assert!(!matches!(error, Error::ContextOverflow { .. }));
}

#[tokio::test]
async fn review_invoke_stop_tools_prompts_and_metadata() {
    let server = MockServer::start().await;
    Mock::given(path("/model/meta.llama3-8b-instruct-v1/invoke"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "generation": "Hello END world", "stop_reason": "stop"
        })))
        .mount(&server)
        .await;
    // The `stop_sequences` field is for the Converse API only; tools are
    // ignored for providers other than Anthropic.
    let chat = model(&server, "meta.llama3-8b-instruct-v1").with_stop_sequences(vec!["X".into()]);
    let mut request = ChatRequest::new(vec![Message::human("hi")]);
    request.stop = vec!["END".into()];
    request.tools = vec![ToolDefinition {
        name: "f".into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    }];
    let reply = chat.generate(&request).await.unwrap();
    // `enforce_stop_tokens` cuts the text at the first stop sequence.
    assert_eq!(reply.text(), "Hello ");
    // The empty thinking of a reply without `content` stays.
    assert_eq!(reply.additional_kwargs["thinking"], json!({}));
    let body = sent(&server).await;
    // `_generate` sends `stop_sequences` whatever the provider.
    assert_eq!(body["stop_sequences"], json!(["END"]));
    assert_eq!(
        body["prompt"],
        "<|begin_of_text|>\n<|start_header_id|>user<|end_header_id|>hi<|eot_id|>\n\
         <|start_header_id|>assistant<|end_header_id|>\n\n"
    );

    // Streaming refuses a stop sequence for a provider without a key.
    let error = chat.stream(&request).await.err().unwrap();
    assert!(error.to_string().contains("Stop sequence key name for meta is not supported."));

    // Cohere is not a chat provider through InvokeModel.
    let cohere = model(&server, "cohere.command-r-v1:0");
    let error = cohere.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap_err();
    assert!(
        error.to_string().contains(
            "ChatBedrock doesn't support cohere models through InvokeModel. Please try using \
             ChatBedrockConverse instead."
        ),
        "{error}"
    );
}

#[test]
fn openai_and_qwen_prompts() {
    let messages = vec![
        Message::system("s"),
        Message::human("h"),
        Message::ai("a"),
        Message::Tool(messages::ToolMessage::new("call1", "", "r")),
    ];
    assert_eq!(
        langchain_aws::bedrock::convert_messages_to_prompt("openai", &messages, "gpt-oss").unwrap(),
        "\n<|start|>system<|message|>s<|end|><|start|>user<|message|>h<|end|>\
         <|start|>assistant<|channel|>final<|message|>a<|end|>\
         <|start|>call1 to=assistant<|channel|>commentary<|message|>r<|end|><|start|>assistant\n\n"
    );
    assert_eq!(
        langchain_aws::bedrock::convert_messages_to_prompt("qwen", &messages[..3], "qwen3")
            .unwrap(),
        "<|im_start|>system\ns<|im_end|>\n<|im_start|>user\nh<|im_end|>\n\
         <|im_start|>assistant\na<|im_end|>\n<|im_start|>assistant\n"
    );
}

#[tokio::test]
async fn streams_generation_info_and_anthropic_error_events() {
    let server = MockServer::start().await;
    let body: Vec<u8> = [
        chunk(json!({"generation": "Hi", "prompt_token_count": 3, "stop_reason": null})),
        chunk(json!({"generation": "!", "stop_reason": "stop",
                     "amazon-bedrock-invocationMetrics": {"inputTokenCount": 3,
                                                          "outputTokenCount": 2}})),
    ]
    .concat();
    Mock::given(path("/model/meta.llama3-8b-instruct-v1/invoke-with-response-stream"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(body, "application/vnd.amazon.eventstream"),
        )
        .mount(&server)
        .await;
    let error_body = chunk(json!({"type": "error", "request_id": "r1",
                                  "error": {"type": "overloaded_error", "message": "busy"}}));
    Mock::given(path("/model/anthropic.claude-x/invoke-with-response-stream"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(error_body, "application/vnd.amazon.eventstream"),
        )
        .mount(&server)
        .await;
    let chat = model(&server, "meta.llama3-8b-instruct-v1");
    let stream = chat.stream(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    let message = collect_stream(stream).await.unwrap();
    assert_eq!(message.text(), "Hi!");
    assert_eq!(message.response_metadata["stop_reason"], "stop");
    assert_eq!(
        message.response_metadata["amazon-bedrock-invocationMetrics"]["outputTokenCount"],
        2
    );
    assert!(message.response_metadata.get("prompt_token_count").is_none());
    assert_eq!(message.usage.unwrap().total_tokens, 5);

    let chat = model(&server, "anthropic.claude-x");
    let stream = chat.stream(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    let error = collect_stream(stream).await.unwrap_err().to_string();
    assert!(
        error.contains(
            "An error occurred (serviceUnavailableException) when calling the \
             InvokeModelWithResponseStream operation: busy (request_id: r1)"
        ),
        "{error}"
    );
    let stream = chat.stream(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    let error = collect_stream(stream).await.unwrap_err();
    assert!(matches!(error, Error::Provider { retryable: true, .. }), "{error:?}");

    // `_generate` with `streaming` reads `body`, which only the
    // non-streaming branch assigns, for providers other than Anthropic.
    let streaming = model(&server, "meta.llama3-8b-instruct-v1").with_streaming(true);
    let error = streaming.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap_err();
    assert!(error.to_string().contains("UnboundLocalError"), "{error}");
}

#[tokio::test]
async fn structured_output_forces_the_named_tool_on_claude_only() {
    use langchain_core::language_models::{
        StructuredOutput, StructuredOutputOptions, StructuredSchema, with_structured_output,
    };
    let server = MockServer::start().await;
    Mock::given(path("/model/anthropic.claude-3-5-sonnet/invoke"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "content": [{"type": "tool_use", "id": "t1", "name": "Answer", "input": {"a": 1}}],
            "stop_reason": "tool_use"
        })))
        .mount(&server)
        .await;
    let schema = || {
        StructuredSchema::from_value(json!({
            "title": "Answer", "type": "object", "properties": {"a": {"type": "integer"}}
        }))
        .unwrap()
    };
    let chat = model(&server, "anthropic.claude-3-5-sonnet");
    let structured: StructuredOutput<Value> = with_structured_output(
        std::sync::Arc::new(chat),
        schema(),
        StructuredOutputOptions::default(),
    )
    .unwrap();
    assert_eq!(structured.invoke(vec![Message::human("q")]).await.unwrap(), Some(json!({"a": 1})));
    assert_eq!(sent(&server).await["tool_choice"], json!({"type": "tool", "name": "Answer"}));

    let llama = model(&server, "meta.llama3-8b-instruct-v1");
    let structured: Result<StructuredOutput<Value>> = with_structured_output(
        std::sync::Arc::new(llama),
        schema(),
        StructuredOutputOptions::default(),
    );
    let error = match structured {
        Err(e) => e.to_string(),
        Ok(s) => s.invoke(vec![Message::human("q")]).await.unwrap_err().to_string(),
    };
    assert!(
        error.contains("Structured output is not supported for model llama3-8b-instruct-v1"),
        "{error}"
    );
}

#[tokio::test]
async fn invoke_sends_service_tier_and_request_metadata() {
    let server = MockServer::start().await;
    Mock::given(path("/model/meta.llama3-8b-instruct-v1/invoke"))
        .and(wiremock::matchers::header("x-amzn-bedrock-service-tier", "priority"))
        .and(wiremock::matchers::header("x-amzn-bedrock-request-metadata", "{\"k\": \"v\"}"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "generation": "ok", "stop_reason": "stop"
        })))
        .mount(&server)
        .await;
    let mut metadata = serde_json::Map::new();
    metadata.insert("k".into(), json!("v"));
    let chat = model(&server, "meta.llama3-8b-instruct-v1")
        .with_service_tier(langchain_aws::converse::ServiceTier::Priority)
        .unwrap()
        .with_request_metadata(metadata)
        .unwrap();
    let reply = chat.generate(&ChatRequest::new(vec![Message::human("hi")])).await.unwrap();
    assert_eq!(reply.text(), "ok");
}

#[tokio::test]
async fn nova_base_model_uses_converse_and_guardrail_signals_reach_the_handler() {
    let server = MockServer::start().await;
    Mock::given(wiremock::matchers::path_regex("/converse$"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "output": {"message": {"role": "assistant", "content": [{"text": "nova"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            "metrics": {"latencyMs": 1}
        })))
        .mount(&server)
        .await;
    let chat = model(&server, "arn:aws:bedrock:us-east-1:1:inference-profile/p")
        .with_provider("amazon")
        .with_base_model("amazon.nova-lite-v1:0");
    let reply = chat.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    assert_eq!(reply.text(), "nova");

    Mock::given(path("/model/meta.llama3-8b-instruct-v1/invoke"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "generation": "blocked", "stop_reason": "stop",
            "amazon-bedrock-guardrailAction": "INTERVENED",
            "amazon-bedrock-trace": {"guardrail": {}}
        })))
        .mount(&server)
        .await;
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let sink = std::sync::Arc::clone(&seen);
    let chat = model(&server, "meta.llama3-8b-instruct-v1")
        .with_guardrails("g", "1", true)
        .unwrap()
        .with_services_signal_handler(std::sync::Arc::new(move |_, signal| {
            sink.lock().unwrap().push(Value::Object(signal.clone()));
        }));
    chat.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    assert_eq!(
        *seen.lock().unwrap(),
        vec![json!({"signal": true, "reason": "GUARDRAIL_INTERVENED", "trace": {"guardrail": {}}})]
    );
}

#[tokio::test]
async fn stop_key_map_and_converse_choice_can_be_replaced() {
    let server = MockServer::start().await;
    Mock::given(path("/model/meta.llama3-8b-instruct-v1/invoke-with-response-stream"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(Vec::<u8>::new()))
        .mount(&server)
        .await;
    Mock::given(path("/model/meta.llama3-8b-instruct-v1/converse"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "output": {"message": {"role": "assistant", "content": [{"text": "conv"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            "metrics": {"latencyMs": 5}
        })))
        .mount(&server)
        .await;
    let mut request = ChatRequest::new(vec![Message::human("hi")]);
    request.stop = vec!["END".into()];
    // `provider_stop_sequence_key_name_map` names a key for meta.
    let mut keys = serde_json::Map::new();
    keys.insert("meta".into(), json!("stop"));
    let chat = model(&server, "meta.llama3-8b-instruct-v1").with_stop_sequence_keys(keys);
    let _ = collect_stream(chat.stream(&request).await.unwrap()).await;
    assert_eq!(sent(&server).await["stop"], json!(["END"]));
    // `beta_use_converse_api=True` sends any model through Converse.
    let chat = model(&server, "meta.llama3-8b-instruct-v1").with_converse_api(true);
    let reply = chat.generate(&ChatRequest::new(vec![Message::human("hi")])).await.unwrap();
    assert_eq!(reply.text(), "conv");
}

#[tokio::test]
async fn converse_guardrails_keep_python_s_boolean_trace() {
    let server = MockServer::start().await;
    Mock::given(path("/model/meta.llama3-8b-instruct-v1/converse"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "output": {"message": {"role": "assistant", "content": [{"text": "ok"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
            "metrics": {"latencyMs": 5}
        })))
        .mount(&server)
        .await;
    let request = ChatRequest::new(vec![Message::human("hi")]);
    // Python passes `guardrails={"guardrailIdentifier": "g",
    // "guardrailVersion": "1", "trace": True}` on as it is.
    let chat = model(&server, "meta.llama3-8b-instruct-v1")
        .with_converse_api(true)
        .with_guardrails("g", "1", true)
        .unwrap();
    chat.generate(&request).await.unwrap();
    assert_eq!(
        sent(&server).await["guardrailConfig"],
        json!({"guardrailIdentifier": "g", "guardrailVersion": "1", "trace": true})
    );
}

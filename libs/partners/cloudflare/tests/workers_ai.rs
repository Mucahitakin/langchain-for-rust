//! Workers AI chat, embeddings, reranker and AI Search against a local server.

#![allow(clippy::unwrap_used)]

use futures::StreamExt;
use langchain_cloudflare::{
    AiGateway, AiSearchOptions, ChatCloudflareWorkersAI, CloudflareAISearchRetriever,
    CloudflareWorkersAIEmbeddings, CloudflareWorkersAIReranker, EndpointFormat, HttpConfig,
};
use langchain_core::language_models::ToolChoice;
use langchain_core::messages::MessageAccumulator;
use langchain_core::tools::ToolDefinition;
use langchain_core::utils::{OutputSchema, RetryPolicy};
use langchain_core::{
    AiMessage, ChatModel, ChatRequest, ContentBlock, Embeddings, Error, Message, Reranker,
    Retriever, SecretString, ToolCall, ToolMessage,
};
use serde_json::{Value, json};
use wiremock::matchers::{body_partial_json, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const TOKEN: &str = "cf-secret-token-123";
const ACCOUNT: &str = "acc123";

fn config(server: &MockServer) -> HttpConfig {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    config
}

fn token() -> SecretString {
    SecretString::new(TOKEN)
}

fn chat(server: &MockServer, model: &str) -> ChatCloudflareWorkersAI {
    ChatCloudflareWorkersAI::with_config(model, ACCOUNT, &token(), config(server)).unwrap()
}

async fn mount(server: &MockServer, route: &str, reply: Value) {
    Mock::given(method("POST"))
        .and(path(route))
        .and(header("authorization", format!("Bearer {TOKEN}").as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_json(reply))
        .mount(server)
        .await;
}

async fn last_body(server: &MockServer) -> Value {
    server.received_requests().await.unwrap().last().unwrap().body_json().unwrap()
}

const LLAMA: &str = "@cf/meta/llama-3.3-70b-instruct-fp8-fast";

#[tokio::test]
async fn sends_the_native_payload_and_reads_the_reply() {
    let server = MockServer::start().await;
    let route = format!("/accounts/{ACCOUNT}/ai/run/{LLAMA}");
    mount(
        &server,
        &route,
        json!({"result": {"response": "Hi!", "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
               "success": true, "errors": []}),
    )
    .await;
    let model = chat(&server, LLAMA).with_top_k(5).with_reject_if_busy(true);
    let reply = model
        .generate(&ChatRequest::new(vec![Message::system("Be brief."), Message::human("Hello")]))
        .await
        .unwrap();
    assert_eq!(reply.text(), "Hi!");
    assert_eq!(reply.model.as_deref(), Some(LLAMA));
    let usage = reply.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens), (5, 2));
    assert_eq!(
        last_body(&server).await,
        json!({
            "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hello"}],
            "temperature": 0.7,
            "stop": null,
            "top_k": 5,
            "options": {"rejectIfBusy": true},
        })
    );
}

#[tokio::test]
async fn sends_tools_and_history_and_reads_tool_calls() {
    let server = MockServer::start().await;
    let model_id = "@cf/qwen/qwen3-30b-a3b-fp8";
    mount(
        &server,
        &format!("/accounts/{ACCOUNT}/ai/run/{model_id}"),
        json!({"result": {"choices": [{"message": {
            "content": null,
            "reasoning_content": "think",
            "tool_calls": [{"id": "c1", "type": "function",
                            "function": {"name": "weather", "arguments": "{\"city\": \"Paris\"}"}}]
        }, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}}),
    )
    .await;
    let tool = ToolDefinition {
        name: "weather".into(),
        description: "Weather of a city".into(),
        parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
    };
    let history = vec![
        Message::human("Weather?"),
        Message::Ai(AiMessage {
            content: vec![ContentBlock::ToolCall(ToolCall {
                extras: Default::default(),
                id: "c0".into(),
                name: "weather".into(),
                args: json!({"city": "Rome"}),
            })],
            ..AiMessage::default()
        }),
        Message::Tool(ToolMessage {
            tool_call_id: "c0".into(),
            name: "weather".into(),
            content: "sunny".into(),
            ..ToolMessage::default()
        }),
    ];
    let request = ChatRequest::new(history)
        .with_tools(vec![tool])
        .with_tool_choice(ToolChoice::Tool("weather".into()));
    let reply = chat(&server, model_id).with_temperature(0.0).generate(&request).await.unwrap();
    let call = reply.tool_calls().next().unwrap();
    assert_eq!((call.id.as_str(), call.name.as_str()), ("c1", "weather"));
    assert_eq!(call.args, json!({"city": "Paris"}));
    assert!(
        matches!(&reply.content[0], ContentBlock::Provider { data, .. } if data["thinking"] == "think")
    );
    let body = last_body(&server).await;
    assert_eq!(body["temperature"], json!(1e-8));
    assert_eq!(body["tool_choice"], json!({"type": "function", "function": {"name": "weather"}}));
    assert_eq!(
        body["tools"][0]["function"]["parameters"],
        json!({"type": "object", "properties": {"city": {"type": "string"}},
               "$schema": "http://json-schema.org/draft-07/schema#", "additionalProperties": false})
    );
    assert_eq!(
        body["messages"][1],
        json!({"role": "assistant", "content": "", "tool_calls": [{"id": "c0", "type": "function",
               "function": {"name": "weather", "arguments": "{\"city\": \"Rome\"}"}}]})
    );
    assert_eq!(
        body["messages"][2],
        json!({"role": "tool", "name": "weather", "content": "sunny", "tool_call_id": "c0"})
    );
}

#[tokio::test]
async fn llama_embeds_tool_calls_and_json_text_becomes_a_call() {
    let server = MockServer::start().await;
    mount(
        &server,
        &format!("/accounts/{ACCOUNT}/ai/run/{LLAMA}"),
        json!({"result": {"response": "{\"name\": \"f\", \"arguments\": {\"x\": 1}}"}}),
    )
    .await;
    let history = vec![Message::Ai(AiMessage {
        content: vec![ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: "a".into(),
            name: "f".into(),
            args: json!({"x": "é"}),
        })],
        ..AiMessage::default()
    })];
    let reply = chat(&server, LLAMA).generate(&ChatRequest::new(history)).await.unwrap();
    let call = reply.tool_calls().next().unwrap();
    assert_eq!((call.name.as_str(), &call.args), ("f", &json!({"x": 1})));
    assert_eq!(reply.text(), "");
    let body = last_body(&server).await;
    assert_eq!(
        body["messages"][0]["content"],
        json!("{\"name\": \"f\", \"parameters\": {\"x\": \"\\u00e9\"}}")
    );
}

#[tokio::test]
async fn structured_output_follows_the_json_schema_method() {
    let server = MockServer::start().await;
    let schema = OutputSchema {
        name: "answer".into(),
        schema: json!({"type": "object", "properties": {"a": {"type": "string"}}}),
    };
    // GPT-OSS: a json_schema response format and a reasoning token floor.
    let gpt = "@cf/openai/gpt-oss-20b";
    mount(
        &server,
        &format!("/accounts/{ACCOUNT}/ai/run/{gpt}"),
        json!({"result": {"response": "{\"a\": \"b\"}"}}),
    )
    .await;
    let request = ChatRequest::new(vec![Message::human("q")]).with_output_schema(schema.clone());
    let model = chat(&server, gpt);
    assert!(model.supports_native_structured_output());
    let reply = model.generate(&request).await.unwrap();
    assert_eq!(reply.text(), "{\"a\": \"b\"}");
    let body = last_body(&server).await;
    assert_eq!(
        body["response_format"],
        json!({"type": "json_schema", "json_schema": schema.schema})
    );
    assert_eq!(body["max_tokens"], json!(4096));

    // Mistral: the schema in a merged system message and `guided_json: {}`.
    let mistral = "@cf/mistralai/mistral-small-3.1-24b-instruct";
    mount(
        &server,
        &format!("/accounts/{ACCOUNT}/ai/run/{mistral}"),
        json!({"result": {"response": "{}"}}),
    )
    .await;
    let request = ChatRequest::new(vec![Message::system("S"), Message::human("q")])
        .with_output_schema(schema)
        .with_tool_choice(ToolChoice::Auto);
    chat(&server, mistral).generate(&request).await.unwrap();
    let body = last_body(&server).await;
    assert_eq!(body["guided_json"], json!({}));
    assert!(body.get("response_format").is_none());
    assert!(body.get("tool_choice").is_none());
    assert!(body.get("max_tokens").is_none());
    let system = body["messages"][0]["content"].as_str().unwrap();
    assert!(system.starts_with("S\n\nYou must respond with valid JSON that matches this schema."));
    assert!(system.contains("tool/function calls.\n{\n  \""), "{system}");
    assert!(system.contains("    \"a\": {\n      \"type\": \"string\"\n    }"), "{system}");
}

#[tokio::test]
async fn mistral_json_answer_to_a_forced_tool_becomes_the_call() {
    let server = MockServer::start().await;
    let mistral = "@cf/mistralai/mistral-small-3.1-24b-instruct";
    mount(
        &server,
        &format!("/accounts/{ACCOUNT}/ai/run/{mistral}"),
        json!({"result": {"response": "```json\n{\"q\": 1}\n```"}}),
    )
    .await;
    let tool = ToolDefinition {
        name: "answer".into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    };
    let request = ChatRequest::new(vec![Message::human("q")])
        .with_tools(vec![tool])
        .with_tool_choice(ToolChoice::Required);
    let reply = chat(&server, mistral).generate(&request).await.unwrap();
    let call = reply.tool_calls().next().unwrap();
    assert_eq!((call.name.as_str(), &call.args), ("answer", &json!({"q": 1})));
    assert!(call.id.starts_with("call_"));
}

#[tokio::test]
async fn openai_endpoint_and_gateway_headers() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!("/accounts/{ACCOUNT}/ai/v1/chat/completions")))
        .and(header("cf-aig-gateway-id", "gw"))
        .and(header("cf-aig-session-id", "s1"))
        .and(header("cf-aig-max-attempts", "3"))
        .and(header("x-session-affinity", "sess"))
        .and(body_partial_json(json!({"model": "cloudflare/auto"})))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("cf-aig-routed-model", "@cf/a")
                .set_body_json(json!({"choices": [{"message": {"content": "ok"}}]})),
        )
        .mount(&server)
        .await;
    let gateway = AiGateway {
        allowed_models: vec!["@cf/a".into(), "@cf/b".into()],
        session_id: Some("s1".into()),
        max_attempts: Some(3),
        ..AiGateway::new("gw")
    };
    let auto = chat(&server, "cloudflare/auto").with_ai_gateway(gateway.clone()).unwrap();
    let request = ChatRequest::new(vec![Message::human("q")]);
    // The Auto Router needs the OpenAI-compatible endpoint.
    assert!(matches!(auto.generate(&request).await, Err(Error::Config(_))));
    let auto = auto
        .with_endpoint_format(EndpointFormat::OpenAiCompatible)
        .with_session_id("sess")
        .unwrap();
    let reply = auto.generate(&request).await.unwrap();
    assert_eq!((reply.text().as_str(), reply.model.as_deref()), ("ok", Some("@cf/a")));
    let sent = server.received_requests().await.unwrap();
    let allowed = sent.last().unwrap().headers.get("cf-aig-allowed-models").unwrap();
    assert_eq!(allowed, "@cf/a,@cf/b");
    // Session controls belong to the Auto Router only.
    let other = chat(&server, LLAMA).with_ai_gateway(gateway).unwrap();
    assert!(matches!(other.generate(&request).await, Err(Error::Config(_))));
    // Dynamic routes need the OpenAI-compatible endpoint too.
    let route = chat(&server, "dynamic/support");
    assert!(matches!(route.generate(&request).await, Err(Error::Config(_))));
}

#[tokio::test]
async fn errors_keep_the_status_and_hide_the_token() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(429).set_body_json(json!({
            "errors": [{"code": 3040, "message": format!("busy {TOKEN}")}], "success": false})))
        .mount(&server)
        .await;
    let error = chat(&server, LLAMA)
        .generate(&ChatRequest::new(vec![Message::human("q")]))
        .await
        .unwrap_err();
    match error {
        Error::Provider { status, message, .. } => {
            assert_eq!(status, Some(429));
            assert!(message.contains("3040") && !message.contains(TOKEN), "{message}");
        }
        other => unreachable!("unexpected {other:?}"),
    }
    assert!(
        ChatCloudflareWorkersAI::with_config(
            LLAMA,
            ACCOUNT,
            &SecretString::new(" "),
            config(&server)
        )
        .is_err()
    );
    assert!(
        ChatCloudflareWorkersAI::with_config("@cf/../x", ACCOUNT, &token(), config(&server))
            .is_err()
    );
    assert!(ChatCloudflareWorkersAI::with_config(LLAMA, "a/b", &token(), config(&server)).is_err());
}

async fn collect(model: &ChatCloudflareWorkersAI, request: &ChatRequest) -> AiMessage {
    let mut stream = model.stream(request).await.unwrap();
    let mut accumulator = MessageAccumulator::default();
    while let Some(chunk) = stream.next().await {
        accumulator.push(chunk.unwrap()).unwrap();
    }
    accumulator.finish()
}

#[tokio::test]
async fn streams_both_event_formats() {
    let server = MockServer::start().await;
    let sse = "data: {\"response\": \"Hel\"}\n\ndata: {\"response\": \"lo\", \"usage\": {\"prompt_tokens\": 3, \"completion_tokens\": 2, \"neurons\": 0.5}}\n\ndata: [DONE]\n\n";
    Mock::given(method("POST"))
        .and(path(format!("/accounts/{ACCOUNT}/ai/run/{LLAMA}")))
        .and(body_partial_json(json!({"stream": true})))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .mount(&server)
        .await;
    let message =
        collect(&chat(&server, LLAMA), &ChatRequest::new(vec![Message::human("q")])).await;
    assert_eq!(message.text(), "Hello");
    assert_eq!(message.usage.unwrap().output_tokens, 2);
    assert_eq!(message.model.as_deref(), Some(LLAMA));

    let server = MockServer::start().await;
    let sse = "data: {\"model\": \"m\", \"choices\": [{\"delta\": {\"content\": \"a\"}}]}\n\ndata: {\"choices\": [{\"delta\": {\"content\": \"b\"}}]}\n\ndata: [DONE]\n\n";
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .mount(&server)
        .await;
    let model = chat(&server, LLAMA).with_endpoint_format(EndpointFormat::OpenAiCompatible);
    let message = collect(&model, &ChatRequest::new(vec![Message::human("q")])).await;
    assert_eq!((message.text().as_str(), message.model.as_deref()), ("ab", Some("m")));
}

#[tokio::test]
async fn streamed_json_tool_call_is_recognized() {
    let server = MockServer::start().await;
    let sse = "data: {\"response\": \"{\\\"name\\\": \\\"f\\\", \"}\n\ndata: {\"response\": \"\\\"arguments\\\": {\\\"x\\\": 1}}\"}\n\ndata: [DONE]\n\n";
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .mount(&server)
        .await;
    let message =
        collect(&chat(&server, LLAMA), &ChatRequest::new(vec![Message::human("q")])).await;
    let call = message.tool_calls().next().unwrap();
    assert_eq!((call.name.as_str(), &call.args), ("f", &json!({"x": 1})));
}

#[tokio::test]
async fn embeds_in_batches() {
    let server = MockServer::start().await;
    let route = format!("/accounts/{ACCOUNT}/ai/run/@cf/baai/bge-base-en-v1.5");
    Mock::given(method("POST"))
        .and(path(route.as_str()))
        .and(header("authorization", format!("Bearer {TOKEN}").as_str()))
        .and(header("cf-aig-gateway-id", "gw"))
        .respond_with(|request: &wiremock::Request| {
            let body: Value = request.body_json().unwrap();
            let n = body["text"].as_array().unwrap().len();
            let data: Vec<Vec<f32>> = (0..n).map(|i| vec![i as f32, 1.0]).collect();
            ResponseTemplate::new(200)
                .set_body_json(json!({"result": {"shape": [n, 2], "data": data}, "success": true}))
        })
        .mount(&server)
        .await;
    let embeddings = CloudflareWorkersAIEmbeddings::with_config(ACCOUNT, &token(), config(&server))
        .unwrap()
        .with_batch_size(2)
        .with_ai_gateway("gw")
        .unwrap();
    let texts: Vec<String> = ["a\nb", "c", "d"].iter().map(|s| (*s).to_owned()).collect();
    let vectors = embeddings.embed_documents(&texts).await.unwrap();
    assert_eq!(vectors, vec![vec![0.0, 1.0], vec![1.0, 1.0], vec![0.0, 1.0]]);
    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].body_json::<Value>().unwrap(), json!({"text": ["a b", "c"]}));
    assert_eq!(embeddings.embed_query("q").await.unwrap(), vec![0.0, 1.0]);
}

#[tokio::test]
async fn embedding_gemma_has_its_own_payload() {
    let server = MockServer::start().await;
    mount(
        &server,
        &format!("/accounts/{ACCOUNT}/ai/run/@cf/google/embeddinggemma-2"),
        json!({"result": {"data": [{"embedding": [0.5, 0.25]}]}}),
    )
    .await;
    let embeddings = CloudflareWorkersAIEmbeddings::with_config(ACCOUNT, &token(), config(&server))
        .unwrap()
        .with_model("@cf/google/embeddinggemma-2")
        .unwrap()
        .with_dimensions(2)
        .unwrap()
        .with_reject_if_busy(true);
    assert_eq!(embeddings.embed_query("q").await.unwrap(), vec![0.5, 0.25]);
    assert_eq!(
        last_body(&server).await,
        json!({"input": ["q"], "encoding_format": "float", "dimensions": 2, "options": {"rejectIfBusy": true}})
    );
}

#[tokio::test]
async fn embedding_errors_are_reported() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(400).set_body_string("bad input"))
        .mount(&server)
        .await;
    let embeddings =
        CloudflareWorkersAIEmbeddings::with_config(ACCOUNT, &token(), config(&server)).unwrap();
    assert!(matches!(
        embeddings.embed_query("q").await,
        Err(Error::Provider { status: Some(400), .. })
    ));
}

#[tokio::test]
async fn reranks_and_sorts_by_score() {
    let server = MockServer::start().await;
    mount(
        &server,
        &format!("/accounts/{ACCOUNT}/ai/run/@cf/baai/bge-reranker-base"),
        json!({"result": {"response": [{"id": 0, "score": 0.1}, {"id": 1, "score": 0.9}]}}),
    )
    .await;
    let reranker = CloudflareWorkersAIReranker::with_config(ACCOUNT, &token(), config(&server))
        .unwrap()
        .with_top_k(2);
    let ranking = reranker.rerank("q", &["a", "b"]).await.unwrap();
    assert_eq!(ranking.iter().map(|r| r.index).collect::<Vec<_>>(), vec![1, 0]);
    assert_eq!(
        last_body(&server).await,
        json!({"query": "q", "contexts": [{"text": "a"}, {"text": "b"}], "top_k": 2})
    );
}

#[tokio::test]
async fn ai_search_sends_options_and_maps_chunks() {
    let server = MockServer::start().await;
    mount(
        &server,
        &format!("/accounts/{ACCOUNT}/ai-search/namespaces/team/instances/docs/search"),
        json!({"success": true, "result": {"chunks": [{
            "id": "c1", "type": "text", "score": 0.8, "text": "hello",
            "item": {"key": "a.md", "timestamp": 1, "metadata": {"lang": "en", "id": "x"}}
        }]}}),
    )
    .await;
    let options = AiSearchOptions {
        k: 99,
        retrieval_type: Some("hybrid".into()),
        reranking: Some(true),
        extra: serde_json::from_value(json!({"retrieval": {"filters": {"a": 1}}})).unwrap(),
        ..AiSearchOptions::default()
    };
    let retriever = CloudflareAISearchRetriever::with_config(
        ACCOUNT,
        &token(),
        "docs",
        "team",
        config(&server),
    )
    .unwrap()
    .with_options(options);
    let documents = retriever.retrieve("what?").await.unwrap();
    assert_eq!(documents.len(), 1);
    assert_eq!(documents[0].page_content, "hello");
    let metadata = &documents[0].metadata;
    assert_eq!(metadata["id"], json!("c1"));
    assert_eq!(metadata["lang"], json!("en"));
    assert_eq!(metadata["filename"], json!("a.md"));
    assert_eq!(metadata["instance_id"], json!("docs"));
    assert_eq!(metadata["scoring_details"], Value::Null);
    assert_eq!(
        last_body(&server).await,
        json!({"query": "what?", "ai_search_options": {
            "retrieval": {"max_num_results": 50, "retrieval_type": "hybrid", "filters": {"a": 1}},
            "reranking": {"enabled": true},
        }})
    );
}

#[tokio::test]
async fn repeated_stream_usage_is_counted_once() {
    let server = MockServer::start().await;
    let sse = concat!(
        "data: {\"response\": \"a\", \"usage\": {\"prompt_tokens\": 3, \"completion_tokens\": 1}}\n\n",
        "data: {\"response\": \"b\", \"usage\": {\"prompt_tokens\": 3, \"completion_tokens\": 2}}\n\n",
        "data: {\"response\": \"\", \"usage\": {\"prompt_tokens\": 3, \"completion_tokens\": 2}}\n\n",
        "data: [DONE]\n\n",
    );
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .mount(&server)
        .await;
    let message =
        collect(&chat(&server, LLAMA), &ChatRequest::new(vec![Message::human("q")])).await;
    let usage = message.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens, usage.total_tokens), (3, 2, 5));
}

//! Wire format and decoding against a local server.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use futures::StreamExt;
use langchain_cohere::{
    ChatCohere, CohereEmbeddings, CohereRerank, HttpConfig, InputType, citations, documents,
    tool_plan,
};
use langchain_core::documents::RELEVANCE_SCORE;
use langchain_core::language_models::{ToolChoice, collect_stream};
use langchain_core::tools::ToolDefinition;
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

const KEY: &str = "co-test-secret-0123456789";

async fn serve(route: &str, response: impl Respond + 'static) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(route))
        .and(header("authorization", format!("Bearer {KEY}").as_str()))
        .respond_with(response)
        .mount(&server)
        .await;
    server
}

fn config(server: &MockServer) -> HttpConfig {
    HttpConfig::new(server.uri())
}

fn model(server: &MockServer) -> ChatCohere {
    ChatCohere::with_config("command-a-03-2025", &KEY.into(), config(server)).unwrap()
}

async fn sent(server: &MockServer, n: usize) -> Value {
    server.received_requests().await.unwrap()[n].body_json().unwrap()
}

fn tool() -> ToolDefinition {
    ToolDefinition {
        name: "weather".into(),
        description: "Weather in a city".into(),
        parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
    }
}

fn reply(message: Value, finish: &str) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "id": "r1", "finish_reason": finish, "message": message,
        "usage": {"billed_units": {"input_tokens": 5, "output_tokens": 4},
                  "tokens": {"input_tokens": 70, "output_tokens": 4}, "cached_tokens": 10}
    }))
}

#[tokio::test]
async fn replies_with_citations_from_documents() {
    let citation = json!({"start": 0, "end": 5, "text": "Sunny", "type": "TEXT_CONTENT",
        "sources": [{"type": "document", "id": "a", "document": {"text": "Oslo is sunny"}}]});
    let message = json!({"role": "assistant",
        "content": [{"type": "text", "text": "Sunny in Oslo."}], "citations": [citation]});
    let server = serve("/v2/chat", reply(message, "COMPLETE")).await;
    let model = model(&server).with_seed(7).with_top_p(0.5);
    assert_eq!(model.provider(), "cohere");

    let docs = [Document::new("Oslo is sunny").with_id("a").with_metadata("year", 2026)];
    let mut request = ChatRequest::new(vec![Message::system("Be brief."), Message::human("Oslo?")])
        .with_max_tokens(64);
    request.temperature = Some(0.2);
    request.stop = vec!["END".into()];
    request.provider_options.insert(
        "cohere".into(),
        json!({"documents": documents(&docs), "citation_options": {"mode": "FAST"}}),
    );
    let answer = model.generate(&request).await.unwrap();
    assert_eq!(answer.text(), "Sunny in Oslo.");
    assert_eq!(answer.stop_reason, Some(StopReason::EndTurn));
    assert_eq!(answer.id.as_deref(), Some("r1"));
    assert_eq!(answer.model.as_deref(), Some("command-a-03-2025"));
    assert_eq!(answer.usage, Some(Usage::new(70, 4).with_cache_read(10)));
    assert_eq!(citations(&answer), [&citation]);

    assert_eq!(
        sent(&server, 0).await,
        json!({
            "model": "command-a-03-2025",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": [{"type": "text", "text": "Oslo?"}]}
            ],
            "temperature": 0.2,
            "max_tokens": 64,
            "stop_sequences": ["END"],
            "seed": 7,
            "p": 0.5,
            "documents": [{"id": "a", "data": {"text": "Oslo is sunny", "year": "2026"}}],
            "citation_options": {"mode": "FAST"},
            "stream": false
        })
    );

    // Citations are not sent back; the text is.
    let followup = ChatRequest::new(vec![Message::human("Oslo?"), answer.into()]);
    model.generate(&followup).await.unwrap();
    assert_eq!(
        sent(&server, 1).await["messages"][1],
        json!({"role": "assistant", "content": [{"type": "text", "text": "Sunny in Oslo."}]})
    );
}

#[tokio::test]
async fn calls_tools_and_sends_results_back() {
    let message = json!({"role": "assistant", "tool_plan": "I will look it up.",
        "tool_calls": [{"id": "call_0", "type": "function",
            "function": {"name": "weather", "arguments": "{\"city\":\"Oslo\"}"}}]});
    let server = serve("/v2/chat", reply(message, "TOOL_CALL")).await;
    let model = model(&server);
    let request = ChatRequest::new(vec![Message::human("Weather in Oslo?")])
        .with_tools(vec![tool()])
        .with_tool_choice(ToolChoice::Required);
    let answer = model.generate(&request).await.unwrap();
    assert_eq!(answer.stop_reason, Some(StopReason::ToolUse));
    assert_eq!(tool_plan(&answer), Some("I will look it up."));
    let call = answer.tool_calls().next().unwrap().clone();
    assert_eq!((call.id.as_str(), call.name.as_str()), ("call_0", "weather"));
    assert_eq!(call.args, json!({"city": "Oslo"}));
    let first = sent(&server, 0).await;
    assert_eq!(first["tool_choice"], "REQUIRED");
    assert_eq!(
        first["tools"],
        json!([{"type": "function", "function": {"name": "weather",
            "description": "Weather in a city", "parameters": tool().parameters}}])
    );

    let followup = ChatRequest::new(vec![
        Message::human("Weather in Oslo?"),
        Message::Ai(answer),
        Message::Tool(ToolMessage {
            tool_call_id: "call_0".into(),
            name: "weather".into(),
            content: "sunny".into(),
            content_blocks: Vec::new(),
            is_error: false,
            artifact: None,
            ..ToolMessage::default()
        }),
    ])
    .with_tools(vec![tool()]);
    model.generate(&followup).await.unwrap();
    let body = sent(&server, 1).await;
    assert!(body.get("tool_choice").is_none());
    assert_eq!(
        body["messages"],
        json!([
            {"role": "user", "content": [{"type": "text", "text": "Weather in Oslo?"}]},
            {"role": "assistant", "tool_plan": "I will look it up.", "tool_calls": [
                {"id": "call_0", "type": "function",
                 "function": {"name": "weather", "arguments": "{\"city\":\"Oslo\"}"}}]},
            {"role": "tool", "tool_call_id": "call_0", "content": "sunny"}
        ])
    );
}

#[tokio::test]
async fn sends_structured_output_and_named_tool_choice() {
    #[derive(schemars::JsonSchema)]
    #[allow(dead_code)]
    struct City {
        name: String,
    }
    let message = json!({"role": "assistant", "content": [{"type": "text", "text": "{}"}]});
    let server = serve("/v2/chat", reply(message, "COMPLETE")).await;
    let model = model(&server);
    assert!(model.supports_native_structured_output());
    let schema = OutputSchema::of::<City>("city").unwrap();
    let request = ChatRequest::new(vec![Message::human("x")]).with_output_schema(schema.clone());
    model.generate(&request).await.unwrap();
    assert_eq!(
        sent(&server, 0).await["response_format"],
        json!({"type": "json_object", "json_schema": schema.schema})
    );

    let mut other = tool();
    other.name = "other".into();
    let request = ChatRequest::new(vec![Message::human("x")])
        .with_tools(vec![other, tool()])
        .with_tool_choice(ToolChoice::Tool("weather".into()));
    model.generate(&request).await.unwrap();
    let body = sent(&server, 1).await;
    assert_eq!(body["tool_choice"], "REQUIRED");
    assert_eq!(body["tools"].as_array().unwrap().len(), 1);
    assert_eq!(body["tools"][0]["function"]["name"], "weather");

    // Wrong option types and unknown tools fail before sending.
    let mut bad = ChatRequest::new(vec![Message::human("x")]);
    bad.provider_options.insert("cohere".into(), json!({"documents": "not a list"}));
    assert!(matches!(model.generate(&bad).await, Err(Error::InvalidInput(_))));
    let unknown = ChatRequest::new(vec![Message::human("x")])
        .with_tool_choice(ToolChoice::Tool("missing".into()));
    assert!(matches!(model.generate(&unknown).await, Err(Error::InvalidInput(_))));
    assert_eq!(server.received_requests().await.unwrap().len(), 2);
}

fn sse(events: &[Value]) -> ResponseTemplate {
    let body: String = events
        .iter()
        .map(|e| format!("event: {}\ndata: {e}\n\n", e["type"].as_str().unwrap()))
        .collect();
    ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")
}

fn event(kind: &str, index: Option<u32>, message: Value) -> Value {
    let mut event = json!({"type": kind, "delta": {"message": message}});
    if let Some(index) = index {
        event["index"] = index.into();
    }
    event
}

fn message_end(finish: &str) -> Value {
    json!({"type": "message-end", "delta": {"finish_reason": finish,
        "usage": {"billed_units": {"input_tokens": 1, "output_tokens": 2},
                  "tokens": {"input_tokens": 3, "output_tokens": 2}}}})
}

#[tokio::test]
async fn streams_text_and_citations() {
    let citation = json!({"start": 0, "end": 5, "text": "Hello", "type": "TEXT_CONTENT",
        "sources": [{"type": "document", "id": "doc_0"}]});
    let server = serve(
        "/v2/chat",
        sse(&[
            json!({"type": "message-start", "id": "r2",
                   "delta": {"message": {"role": "assistant"}}}),
            event("content-start", Some(0), json!({"content": {"type": "text", "text": ""}})),
            event("content-delta", Some(0), json!({"content": {"text": "Hello"}})),
            event("content-delta", Some(0), json!({"content": {"text": " world"}})),
            event("citation-start", Some(0), json!({"citations": citation})),
            json!({"type": "citation-end", "index": 0}),
            json!({"type": "content-end", "index": 0}),
            message_end("COMPLETE"),
        ]),
    )
    .await;
    let stream = model(&server).stream(&ChatRequest::new(vec![Message::human("Hi")])).await;
    let answer = collect_stream(stream.unwrap()).await.unwrap();
    assert_eq!(answer.text(), "Hello world");
    assert_eq!(answer.id.as_deref(), Some("r2"));
    assert_eq!(answer.stop_reason, Some(StopReason::EndTurn));
    assert_eq!(answer.usage.as_ref().unwrap().total(), 5);
    assert_eq!(citations(&answer), [&citation]);
    assert_eq!(sent(&server, 0).await["stream"], true);
}

#[tokio::test]
async fn streams_thinking_plan_and_tool_calls() {
    let server = serve(
        "/v2/chat",
        sse(&[
            json!({"type": "message-start", "id": "r3", "delta": {"message": {}}}),
            event(
                "content-start",
                Some(0),
                json!({"content": {"type": "thinking", "thinking": "H"}}),
            ),
            event("content-delta", Some(0), json!({"content": {"thinking": "m."}})),
            json!({"type": "content-end", "index": 0}),
            event("tool-plan-delta", None, json!({"tool_plan": "I will "})),
            event("tool-plan-delta", None, json!({"tool_plan": "check."})),
            event(
                "tool-call-start",
                Some(0),
                json!({"tool_calls": {"id": "c0", "type": "function",
                "function": {"name": "weather", "arguments": ""}}}),
            ),
            event(
                "tool-call-delta",
                Some(0),
                json!({"tool_calls": {"function": {"arguments": "{\"city\":"}}}),
            ),
            event(
                "tool-call-delta",
                Some(0),
                json!({"tool_calls": [{"function": {"arguments": "\"Oslo\"}"}}]}),
            ),
            json!({"type": "tool-call-end", "index": 0}),
            event(
                "tool-call-start",
                Some(1),
                json!({"tool_calls": {"id": "c1", "type": "function",
                "function": {"name": "weather", "arguments": "{}"}}}),
            ),
            json!({"type": "tool-call-end", "index": 1}),
            message_end("TOOL_CALL"),
        ]),
    )
    .await;
    let request = ChatRequest::new(vec![Message::human("Hi")]).with_tools(vec![tool()]);
    let answer = collect_stream(model(&server).stream(&request).await.unwrap()).await.unwrap();
    assert_eq!(
        answer.content,
        [
            ContentBlock::Provider {
                provider: "cohere".into(),
                data: json!({"type": "thinking", "thinking": "Hm."}),
            },
            ContentBlock::Provider {
                provider: "cohere".into(),
                data: json!({"type": "tool_plan", "tool_plan": "I will check."}),
            },
            ContentBlock::ToolCall(ToolCall {
                extras: Default::default(),
                id: "c0".into(),
                name: "weather".into(),
                args: json!({"city": "Oslo"}),
            }),
            ContentBlock::ToolCall(ToolCall {
                extras: Default::default(),
                id: "c1".into(),
                name: "weather".into(),
                args: json!({}),
            }),
        ]
    );
    assert_eq!(answer.stop_reason, Some(StopReason::ToolUse));

    // Thinking goes back as a content part, the plan in its own field.
    model(&server).generate(&ChatRequest::new(vec![answer.into()])).await.ok();
    let body = sent(&server, 1).await;
    assert_eq!(body["messages"][0]["content"], json!([{"type": "thinking", "thinking": "Hm."}]));
    assert_eq!(body["messages"][0]["tool_plan"], "I will check.");
    assert_eq!(body["messages"][0]["tool_calls"][1]["function"]["arguments"], "{}");
}

#[tokio::test]
async fn cut_off_streams_are_errors() {
    let server = serve(
        "/v2/chat",
        sse(&[event("content-start", Some(0), json!({"content": {"type": "text", "text": "x"}}))]),
    )
    .await;
    let stream = model(&server).stream(&ChatRequest::new(vec![Message::human("Hi")])).await;
    let error = collect_stream(stream.unwrap()).await.unwrap_err();
    assert!(matches!(error, Error::Transport { .. }));
}

/// Answers an embed request with `[position, length]` for each text, and the
/// input type's length as a third number.
struct EmbedReply;

impl Respond for EmbedReply {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        let body: Value = request.body_json().unwrap();
        let kind = body["input_type"].as_str().unwrap().len();
        let vectors: Vec<Value> = body["texts"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(i, t)| json!([i, t.as_str().unwrap().len(), kind]))
            .collect();
        ResponseTemplate::new(200).set_body_json(json!({
            "id": "e", "embeddings": {"float": vectors}, "texts": body["texts"]
        }))
    }
}

#[tokio::test]
async fn embeds_documents_and_queries_with_their_input_types() {
    let server = serve("/v2/embed", EmbedReply).await;
    let embeddings =
        CohereEmbeddings::with_config("embed-v4.0", &KEY.into(), config(&server)).unwrap();
    let texts: Vec<String> = (0..100).map(|i| "x".repeat(i % 3 + 1)).collect();
    let vectors = embeddings.embed_documents(&texts).await.unwrap();
    assert_eq!(vectors.len(), 100);
    // Second batch restarts its positions at 0: 96 texts fit in one request.
    assert_eq!(vectors[96], vec![0.0, 1.0, 15.0]);
    assert_eq!(vectors[2], vec![2.0, 3.0, 15.0]);
    assert_eq!(embeddings.embed_query("abcd").await.unwrap(), vec![0.0, 4.0, 12.0]);

    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 3);
    // The two batches run concurrently, so they may arrive in either order.
    let mut sizes = Vec::new();
    for request in &requests[..2] {
        let body: Value = request.body_json().unwrap();
        assert_eq!(body["model"], "embed-v4.0");
        assert_eq!(body["input_type"], "search_document");
        assert_eq!(body["embedding_types"], json!(["float"]));
        sizes.push(body["texts"].as_array().unwrap().len());
    }
    sizes.sort_unstable();
    assert_eq!(sizes, [4, 96]);
    let query: Value = requests[2].body_json().unwrap();
    assert_eq!(query["input_type"], "search_query");

    let fixed = embeddings.with_input_type(InputType::Clustering).with_output_dimension(256);
    fixed.embed_query("a").await.unwrap();
    let body = sent(&server, 3).await;
    assert_eq!(body["input_type"], "clustering");
    assert_eq!(body["output_dimension"], 256);
}

#[tokio::test]
async fn reranks_documents_with_scores() {
    let server = serve(
        "/v2/rerank",
        ResponseTemplate::new(200).set_body_json(json!({"id": "x", "results": [
            {"index": 2, "relevance_score": 0.9},
            {"index": 0, "relevance_score": 0.25}
        ]})),
    )
    .await;
    let reranker = CohereRerank::with_config(&KEY.into(), config(&server))
        .unwrap()
        .with_model("rerank-v3.5")
        .with_top_n(Some(2));
    let docs = vec![Document::new("a"), Document::new("b"), Document::new("c").with_id("c")];
    let kept = reranker.compress(docs, "q").await.unwrap();
    let texts: Vec<_> = kept.iter().map(|d| d.page_content.as_str()).collect();
    assert_eq!(texts, ["c", "a"]);
    assert_eq!(kept[0].id.as_deref(), Some("c"));
    assert_eq!(kept[0].metadata[RELEVANCE_SCORE], json!(0.9));
    assert_eq!(kept[1].metadata[RELEVANCE_SCORE], json!(0.25));
    assert_eq!(
        sent(&server, 0).await,
        json!({"model": "rerank-v3.5", "query": "q", "documents": ["a", "b", "c"], "top_n": 2})
    );

    // Nothing to rank: no request.
    assert!(reranker.compress(Vec::new(), "q").await.unwrap().is_empty());
    assert_eq!(server.received_requests().await.unwrap().len(), 1);

    // As the compressor of a retriever.
    struct Fixed;
    #[async_trait::async_trait]
    impl Retriever for Fixed {
        async fn retrieve(&self, _query: &str) -> Result<Vec<Document>> {
            Ok(vec![Document::new("a"), Document::new("b"), Document::new("c")])
        }
    }
    let retriever = ContextualCompressionRetriever::new(Arc::new(Fixed), Arc::new(reranker));
    assert_eq!(retriever.retrieve("q").await.unwrap()[0].page_content, "c");
}

#[tokio::test]
async fn errors_hide_the_key() {
    let failure = ResponseTemplate::new(401)
        .set_body_json(json!({"message": format!("invalid api token {KEY}")}));
    let server = serve("/v2/chat", failure.clone()).await;
    Mock::given(path("/v2/embed")).respond_with(failure.clone()).mount(&server).await;
    Mock::given(path("/v2/rerank")).respond_with(failure).mount(&server).await;
    let check = |error: Error| {
        assert!(
            matches!(&error, Error::Provider { provider, status: Some(401), .. } if provider == "cohere"),
            "{error:?}"
        );
        let shown = format!("{error} {error:?}");
        assert!(!shown.contains(KEY), "{shown}");
    };
    let request = ChatRequest::new(vec![Message::human("Hi")]);
    check(model(&server).generate(&request).await.unwrap_err());
    let error = match model(&server).stream(&request).await {
        Err(error) => error,
        Ok(stream) => stream.collect::<Vec<_>>().await.into_iter().find_map(Result::err).unwrap(),
    };
    check(error);
    let embeddings = CohereEmbeddings::with_config("e", &KEY.into(), config(&server)).unwrap();
    check(embeddings.embed_query("x").await.unwrap_err());
    let reranker = CohereRerank::with_config(&KEY.into(), config(&server)).unwrap();
    check(reranker.rerank("q", &["a"]).await.unwrap_err());
}

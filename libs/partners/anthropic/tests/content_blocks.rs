//! Standard content blocks: thinking as reasoning, citations as annotations,
//! server tools, and how they go back to the API; response metadata, usage
//! details and system blocks.

#![allow(clippy::unwrap_used)]

use futures::StreamExt;
use langchain_anthropic::{ChatAnthropic, HttpConfig};
use langchain_core::language_models::collect_stream;
use langchain_core::messages::{
    AiMessageChunk, Annotation, Citation, ContentDelta, ReasoningContent, ServerToolStatus,
};
use langchain_core::*;
use serde_json::{Map, Value, json};
use wiremock::matchers::path;
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn serve(response: ResponseTemplate) -> (MockServer, ChatAnthropic) {
    let server = MockServer::start().await;
    Mock::given(path("/v1/messages")).respond_with(response).mount(&server).await;
    let config = HttpConfig::new(server.uri());
    (server, ChatAnthropic::with_config("m", &"k".into(), config).unwrap())
}

async fn last_sent(server: &MockServer) -> Value {
    server.received_requests().await.unwrap().last().unwrap().body_json().unwrap()
}

fn object(value: Value) -> Map<String, Value> {
    value.as_object().unwrap().clone()
}

fn content() -> Value {
    json!([
        {"type": "thinking", "thinking": "Let me search.", "signature": "c2ln"},
        {"type": "redacted_thinking", "data": "ZW5j"},
        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search",
         "input": {"query": "rust"}},
        {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": [
            {"type": "web_search_result", "url": "https://rust.test", "title": "Rust",
             "encrypted_content": "e", "page_age": null}]},
        {"type": "text", "text": "Rust is fast.", "citations": [
            {"type": "web_search_result_location", "cited_text": "fast", "url": "https://rust.test",
             "title": "Rust", "encrypted_index": "ix"},
            {"type": "char_location", "cited_text": "fast", "document_index": 0,
             "document_title": "Doc", "start_char_index": 3, "end_char_index": 7}]}
    ])
}

#[tokio::test]
async fn replies_use_standard_blocks_and_go_back_unchanged() {
    let usage = json!({"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 4,
        "cache_creation_input_tokens": 6,
        "cache_creation": {"ephemeral_5m_input_tokens": 2, "ephemeral_1h_input_tokens": 4}});
    let (server, model) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "id": "msg_1", "model": "claude-x", "role": "assistant", "type": "message",
        "content": content(), "stop_reason": "end_turn", "stop_sequence": null, "usage": usage
    })))
    .await;
    let reply = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();

    assert_eq!(
        reply.content[0],
        ContentBlock::Reasoning(ReasoningContent {
            reasoning: "Let me search.".into(),
            extras: object(json!({"signature": "c2ln"})),
            ..ReasoningContent::default()
        })
    );
    assert!(matches!(&reply.content[1], ContentBlock::NonStandard { value, .. }
        if value["type"] == "redacted_thinking"));
    let ContentBlock::ServerToolCall(call) = &reply.content[2] else { unreachable!() };
    assert_eq!((call.id.as_str(), call.name.as_str()), ("srvtoolu_1", "web_search"));
    assert_eq!(call.args, json!({"query": "rust"}));
    let ContentBlock::ServerToolResult(result) = &reply.content[3] else { unreachable!() };
    assert_eq!(result.tool_call_id, "srvtoolu_1");
    assert_eq!(result.status, ServerToolStatus::Success);
    assert_eq!(result.extras["block_type"], "web_search_tool_result");
    let ContentBlock::Text { text, annotations, .. } = &reply.content[4] else { unreachable!() };
    assert_eq!(text, "Rust is fast.");
    assert_eq!(
        annotations,
        &[
            Annotation::Citation(Citation {
                url: Some("https://rust.test".into()),
                title: Some("Rust".into()),
                cited_text: Some("fast".into()),
                extras: object(json!({"encrypted_index": "ix"})),
                ..Citation::default()
            }),
            Annotation::Citation(Citation {
                title: Some("Doc".into()),
                cited_text: Some("fast".into()),
                extras: object(
                    json!({"document_index": 0, "start_char_index": 3, "end_char_index": 7}),
                ),
                ..Citation::default()
            }),
        ]
    );

    assert_eq!(
        Value::Object(reply.response_metadata.clone()),
        json!({"id": "msg_1", "model": "claude-x", "model_name": "claude-x",
               "stop_reason": "end_turn", "stop_sequence": null, "usage": usage,
               "model_provider": "anthropic", "finish_reason": "end_turn",
               "normalized_finish_reason": "stop", "finish_state": "complete"})
    );
    // LangChain adds cache reads and writes to the input tokens, and counts
    // the 5 minute and 1 hour writes instead of the generic one.
    let counts = reply.usage.clone().unwrap();
    assert_eq!((counts.input_tokens, counts.output_tokens, counts.total_tokens), (20, 5, 25));
    assert_eq!(
        serde_json::to_value(&counts.input_token_details).unwrap(),
        json!({"cache_creation": 0, "cache_read": 4,
               "ephemeral_5m_input_tokens": 2, "ephemeral_1h_input_tokens": 4})
    );

    // Sent back, every block is as the API wrote it.
    let history = vec![Message::human("h"), reply.into(), Message::human("more")];
    model.generate(&ChatRequest::new(history)).await.unwrap();
    assert_eq!(last_sent(&server).await["messages"][1]["content"], content());
}

#[tokio::test]
async fn reasoning_and_server_blocks_from_another_provider_are_left_out() {
    let (server, model) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "id": "m", "model": "m", "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}
    })))
    .await;
    let mut other = AiMessage {
        content: vec![
            ContentBlock::reasoning("unsigned"),
            ContentBlock::NonStandard { id: None, index: None, value: json!({"type": "x"}) },
            ContentBlock::text("answer"),
        ],
        ..AiMessage::default()
    };
    other.response_metadata.insert("model_provider".into(), "openai".into());
    let unsigned = AiMessage {
        content: vec![ContentBlock::reasoning("no signature"), ContentBlock::text("a")],
        ..AiMessage::default()
    };
    let history = vec![
        Message::human("h"),
        other.into(),
        Message::human("h2"),
        unsigned.into(),
        Message::human("h3"),
    ];
    model.generate(&ChatRequest::new(history)).await.unwrap();
    let sent = last_sent(&server).await;
    assert_eq!(sent["messages"][1]["content"], json!([{"type": "text", "text": "answer"}]));
    assert_eq!(sent["messages"][3]["content"], json!([{"type": "text", "text": "a"}]));
}

#[tokio::test]
async fn system_blocks_keep_their_cache_control() {
    let (server, model) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "id": "m", "model": "m", "content": [], "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1}
    })))
    .await;
    let cached = ContentBlock::Text {
        text: "long rules".into(),
        annotations: Vec::new(),
        id: None,
        index: None,
        extras: object(json!({"cache_control": {"type": "ephemeral"}})),
    };
    let system = Message::system_blocks(vec![ContentBlock::text("intro"), cached]);
    assert_eq!(system.text(), "introlong rules");
    model.generate(&ChatRequest::new(vec![system, Message::human("h")])).await.unwrap();
    assert_eq!(
        last_sent(&server).await["system"],
        json!([{"type": "text", "text": "intro"},
               {"type": "text", "text": "long rules", "cache_control": {"type": "ephemeral"}}])
    );
}

fn sse(events: &[Value]) -> ResponseTemplate {
    let body: String = events
        .iter()
        .map(|e| format!("event: {}\ndata: {e}\n\n", e["type"].as_str().unwrap()))
        .collect();
    ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")
}

fn start(index: u32, block: Value) -> Value {
    json!({"type": "content_block_start", "index": index, "content_block": block})
}

fn delta(index: u32, delta: Value) -> Value {
    json!({"type": "content_block_delta", "index": index, "delta": delta})
}

fn stop(index: u32) -> Value {
    json!({"type": "content_block_stop", "index": index})
}

#[tokio::test]
async fn streams_reasoning_citations_and_server_tools() {
    let citation = json!({"type": "char_location", "cited_text": "fast", "document_index": 0,
        "document_title": "Doc", "start_char_index": 3, "end_char_index": 7});
    let events = [
        json!({"type": "message_start", "message": {"id": "msg", "model": "claude-x",
            "usage": {"input_tokens": 5, "output_tokens": 1}}}),
        start(0, json!({"type": "thinking", "thinking": "", "signature": ""})),
        delta(0, json!({"type": "thinking_delta", "thinking": "Hm"})),
        delta(0, json!({"type": "thinking_delta", "thinking": "m."})),
        delta(0, json!({"type": "signature_delta", "signature": "c2ln"})),
        stop(0),
        start(1, json!({"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {}})),
        delta(1, json!({"type": "input_json_delta", "partial_json": "{\"query\":"})),
        delta(1, json!({"type": "input_json_delta", "partial_json": "\"rust\"}"})),
        stop(1),
        start(2, json!({"type": "web_search_tool_result", "tool_use_id": "s1", "content": []})),
        stop(2),
        start(3, json!({"type": "text", "text": "", "citations": []})),
        delta(3, json!({"type": "text_delta", "text": "Rust is "})),
        delta(3, json!({"type": "citations_delta", "citation": citation})),
        delta(3, json!({"type": "text_delta", "text": "fast."})),
        stop(3),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null},
            "usage": {"output_tokens": 9}}),
        json!({"type": "message_stop"}),
    ];
    let (_server, model) = serve(sse(&events)).await;
    let request = ChatRequest::new(vec![Message::human("h")]);
    let chunks: Vec<AiMessageChunk> =
        model.stream(&request).await.unwrap().map(Result::unwrap).collect().await;
    let deltas: Vec<&ContentDelta> = chunks.iter().flat_map(|c| &c.deltas).collect();
    assert!(deltas.iter().any(|d| matches!(d,
        ContentDelta::Reasoning { index: 0, reasoning, .. } if reasoning == "Hm")));
    assert!(deltas.iter().any(|d| matches!(d, ContentDelta::TextAnnotation { index: 3, .. })));
    // Python's `server_tool_call_chunk`s: the call without arguments, then
    // each piece of its input; the whole call when the block ends.
    let server: Vec<Value> = deltas
        .iter()
        .filter_map(|d| match d {
            ContentDelta::Block { index: 1, block } => Some(serde_json::to_value(block).unwrap()),
            _ => None,
        })
        .collect();
    assert_eq!(
        server[..3],
        [
            json!({"type": "server_tool_call_chunk", "id": "s1", "name": "web_search",
                   "args": "", "index": 1}),
            json!({"type": "server_tool_call_chunk", "args": "{\"query\":", "index": 1}),
            json!({"type": "server_tool_call_chunk", "args": "\"rust\"}", "index": 1}),
        ]
    );
    assert_eq!(server[3]["type"], json!("server_tool_call"));

    let reply = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();
    assert_eq!(
        reply.content[0],
        ContentBlock::Reasoning(ReasoningContent {
            reasoning: "Hmm.".into(),
            extras: object(json!({"signature": "c2ln"})),
            ..ReasoningContent::default()
        })
    );
    let ContentBlock::ServerToolCall(call) = &reply.content[1] else { unreachable!() };
    assert_eq!(call.args, json!({"query": "rust"}));
    assert!(matches!(&reply.content[2], ContentBlock::ServerToolResult(r)
        if r.tool_call_id == "s1" && r.output.is_none()));
    let ContentBlock::Text { text, annotations, .. } = &reply.content[3] else { unreachable!() };
    assert_eq!(text, "Rust is fast.");
    assert!(
        matches!(&annotations[0], Annotation::Citation(c) if c.title.as_deref() == Some("Doc"))
    );
    assert_eq!(
        Value::Object(reply.response_metadata),
        json!({"model_provider": "anthropic", "model_name": "claude-x",
               "stop_reason": "end_turn", "stop_sequence": null, "finish_reason": "end_turn",
               "normalized_finish_reason": "stop", "finish_state": "complete"})
    );
}

fn respond(content: Value, stop_reason: &str, extra: Value) -> ResponseTemplate {
    let mut body = json!({"id": "msg", "model": "claude-x", "role": "assistant",
        "type": "message", "content": content, "stop_reason": stop_reason,
        "usage": {"input_tokens": 1, "output_tokens": 1}});
    if let (Some(body), Value::Object(extra)) = (body.as_object_mut(), extra) {
        body.extend(extra);
    }
    ResponseTemplate::new(200).set_body_json(body)
}

#[tokio::test]
async fn code_execution_and_mcp_blocks_translate_like_langchain() {
    let content = json!([
        {"type": "server_tool_use", "id": "s1", "name": "code_execution",
         "input": {"code": "1"}, "caller": {"type": "direct"}},
        {"type": "code_execution_tool_result", "tool_use_id": "s1",
         "content": {"type": "code_execution_tool_result_error", "error_code": "unavailable"},
         "caller": {"type": "direct"}},
        {"type": "mcp_tool_use", "id": "m1", "name": "lookup", "server_name": "docs",
         "input": {"q": "x"}},
        {"type": "mcp_tool_result", "tool_use_id": "m1", "is_error": true,
         "content": [{"type": "text", "text": "no"}]}
    ]);
    let (server, model) = serve(respond(content, "end_turn", json!({}))).await;
    let reply = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    let ContentBlock::ServerToolCall(code) = &reply.content[0] else { unreachable!() };
    assert_eq!(code.name, "code_interpreter");
    assert_eq!(code.extras, object(json!({"caller": {"type": "direct"}})));
    let ContentBlock::ServerToolResult(result) = &reply.content[1] else { unreachable!() };
    assert_eq!(result.status, ServerToolStatus::Error);
    assert_eq!(
        result.extras,
        object(json!({"block_type": "code_execution_tool_result", "caller": {"type": "direct"}}))
    );
    let ContentBlock::ServerToolCall(mcp) = &reply.content[2] else { unreachable!() };
    assert_eq!(mcp.name, "remote_mcp");
    assert_eq!(mcp.args, json!({"q": "x"}));
    assert_eq!(mcp.extras, object(json!({"tool_name": "lookup", "server_name": "docs"})));
    let ContentBlock::ServerToolResult(mcp_result) = &reply.content[3] else { unreachable!() };
    assert_eq!(mcp_result.status, ServerToolStatus::Error);
    assert_eq!(mcp_result.extras["block_type"], "mcp_tool_result");

    // `_convert_from_v1_to_anthropic` sends them back.
    let history = vec![Message::human("h"), reply.into(), Message::human("more")];
    model.generate(&ChatRequest::new(history)).await.unwrap();
    assert_eq!(
        last_sent(&server).await["messages"][1]["content"],
        json!([
            {"type": "server_tool_use", "id": "s1", "name": "code_execution",
             "input": {"code": "1"}, "caller": {"type": "direct"}},
            {"type": "code_execution_tool_result", "tool_use_id": "s1",
             "content": {"type": "code_execution_tool_result_error", "error_code": "unavailable"},
             "caller": {"type": "direct"}},
            {"type": "mcp_tool_use", "id": "m1", "name": "lookup", "server_name": "docs",
             "input": {"q": "x"}},
            {"type": "mcp_tool_result", "tool_use_id": "m1", "is_error": true,
             "content": [{"type": "text", "text": "no"}]}
        ])
    );
}

#[tokio::test]
async fn citations_without_their_fields_stay_non_standard() {
    let content = json!([{"type": "text", "text": "t", "citations": [
        {"type": "web_search_result_location", "cited_text": "t", "title": "no url"},
        {"type": "page_location", "document_index": 0, "start_page_number": 1}
    ]}]);
    let (_server, model) = serve(respond(content, "end_turn", json!({}))).await;
    let reply = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    let ContentBlock::Text { annotations, .. } = &reply.content[0] else { unreachable!() };
    assert!(matches!(&annotations[0], Annotation::NonStandardAnnotation { value, .. }
        if value["title"] == "no url"));
    assert!(matches!(&annotations[1], Annotation::NonStandardAnnotation { value, .. }
        if value["type"] == "page_location"));
}

#[tokio::test]
async fn refusals_carry_finish_fields_stop_details_and_a_refusal_block() {
    let details = json!({"type": "refusal", "category": "cyber", "explanation": "Not that."});
    let (_server, model) = serve(respond(
        json!([{"type": "text", "text": "I won't"}]),
        "refusal",
        json!({"stop_details": details}),
    ))
    .await;
    let reply = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    assert_eq!(reply.response_metadata["normalized_finish_reason"], "refusal");
    assert_eq!(reply.response_metadata["finish_state"], "complete");
    assert_eq!(reply.response_metadata["stop_details"], details);
    let mut refusal = langchain_core::messages::RefusalContent::new("Not that.");
    refusal.extras.insert("category".into(), "cyber".into());
    assert_eq!(reply.content.last(), Some(&ContentBlock::Refusal(refusal)));

    for (stop, normalized, state) in [
        ("pause_turn", "other", "suspended"),
        ("model_context_window_exceeded", "context_exceeded", "complete"),
        ("tool_use", "tool_call", "complete"),
        ("max_tokens", "length", "complete"),
    ] {
        let (_server, model) = serve(respond(json!([]), stop, json!({}))).await;
        let reply = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
        assert_eq!(reply.response_metadata["normalized_finish_reason"], normalized, "{stop}");
        assert_eq!(reply.response_metadata["finish_state"], state, "{stop}");
    }

    // Streamed, the refusal block comes with the final chunk.
    let events = [
        json!({"type": "message_start", "message": {"id": "msg", "model": "claude-x",
            "usage": {"input_tokens": 5, "output_tokens": 1}}}),
        start(0, json!({"type": "text", "text": ""})),
        delta(0, json!({"type": "text_delta", "text": "No"})),
        stop(0),
        json!({"type": "message_delta", "delta": {"stop_reason": "refusal", "stop_sequence": null,
            "stop_details": {"type": "refusal", "category": null, "explanation": null}},
            "usage": {"output_tokens": 2}}),
        json!({"type": "message_stop"}),
    ];
    let (_server, model) = serve(sse(&events)).await;
    let request = ChatRequest::new(vec![Message::human("h")]);
    let reply = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();
    assert_eq!(
        reply.content[1],
        ContentBlock::Refusal(langchain_core::messages::RefusalContent::new(""))
    );
    assert_eq!(reply.response_metadata["normalized_finish_reason"], "refusal");
}

#[tokio::test]
async fn thinking_tokens_are_reasoning_output() {
    let (_server, model) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "id": "m", "model": "m", "content": [], "stop_reason": "end_turn",
        "usage": {"input_tokens": 3, "output_tokens": 20,
                  "output_tokens_details": {"thinking_tokens": 12}}
    })))
    .await;
    let usage = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap().usage;
    let usage = usage.unwrap();
    assert_eq!(usage.output_tokens, 20);
    assert_eq!(usage.output_token_details.reasoning, Some(12));
}

#[tokio::test]
async fn broken_server_tool_input_does_not_fail_the_stream() {
    let events = [
        json!({"type": "message_start", "message": {"id": "msg", "model": "claude-x",
            "usage": {"input_tokens": 5, "output_tokens": 1}}}),
        start(0, json!({"type": "server_tool_use", "id": "s1", "name": "web_search", "input": {}})),
        delta(0, json!({"type": "input_json_delta", "partial_json": "{\"query\": "})),
        stop(0),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null},
            "usage": {"output_tokens": 9}}),
        json!({"type": "message_stop"}),
    ];
    let (_server, model) = serve(sse(&events)).await;
    let request = ChatRequest::new(vec![Message::human("h")]);
    let reply = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();
    let ContentBlock::ServerToolCall(call) = &reply.content[0] else { unreachable!() };
    assert_eq!(call.args, json!({}));
    assert!(call.extras.is_empty());
}

#[tokio::test]
async fn invalid_tool_calls_go_back_as_langchain_sends_them() {
    let (server, model) =
        serve(respond(json!([{"type": "text", "text": "ok"}]), "end_turn", json!({}))).await;
    let invalid = |id: &str, args: &str| ContentBlock::InvalidToolCall {
        extras: Default::default(),
        id: id.into(),
        name: "f".into(),
        args: args.into(),
        error: "bad".into(),
        index: None,
    };
    let message = |provider: Option<&str>| {
        let mut message = AiMessage {
            content: vec![
                invalid("t1", "{\"a\": 1}"),
                ContentBlock::text("x"),
                invalid("t2", "{broken"),
                invalid("", "{}"),
            ],
            ..AiMessage::default()
        };
        if let Some(provider) = provider {
            message.response_metadata.insert("model_provider".into(), provider.into());
        }
        Message::Ai(message)
    };
    let history = vec![
        Message::human("h"),
        message(Some("anthropic")),
        Message::human("h2"),
        message(Some("openai")),
        Message::human("h3"),
    ];
    model.generate(&ChatRequest::new(history)).await.unwrap();
    let sent = last_sent(&server).await;
    // From Anthropic: in place, with an empty input.
    assert_eq!(
        sent["messages"][1]["content"],
        json!([{"type": "tool_use", "id": "t1", "name": "f", "input": {}},
               {"type": "text", "text": "x"},
               {"type": "tool_use", "id": "t2", "name": "f", "input": {}}])
    );
    // From elsewhere: after the other blocks, with arguments that parse.
    assert_eq!(
        sent["messages"][3]["content"],
        json!([{"type": "text", "text": "x"},
               {"type": "tool_use", "id": "t1", "name": "f", "input": {"a": 1}},
               {"type": "tool_use", "id": "t2", "name": "f", "input": {}}])
    );
}

#[tokio::test]
async fn tools_with_a_root_one_of_or_any_of_are_dropped() {
    let (server, model) =
        serve(respond(json!([{"type": "text", "text": "ok"}]), "end_turn", json!({}))).await;
    let tool = |name: &str, parameters: Value| tools::ToolDefinition {
        name: name.into(),
        description: "d".into(),
        parameters,
    };
    let good = tool("good", json!({"type": "object", "properties": {"a": {"anyOf": []}}}));
    let bad = tool("bad", json!({"anyOf": [{"type": "object"}]}));
    let worse = tool("worse", json!({"oneOf": [{"type": "object"}]}));
    let ask = |tools: Vec<tools::ToolDefinition>| {
        ChatRequest::new(vec![Message::human("h")]).with_tools(tools)
    };

    model.generate(&ask(vec![good.clone(), bad.clone()])).await.unwrap();
    let sent = last_sent(&server).await;
    assert_eq!(sent["tools"].as_array().unwrap().len(), 1);
    assert_eq!(sent["tools"][0]["name"], "good");

    let sent_before = server.received_requests().await.unwrap().len();
    let error = model.generate(&ask(vec![bad.clone(), worse.clone()])).await.unwrap_err();
    assert!(
        error.to_string().contains(
            "All 2 bound tool(s) use a top-level oneOf/anyOf in their input_schema, which the \
         Anthropic API rejects: ['bad', 'worse']. No tool is left"
        ),
        "{error}"
    );
    let forced = ask(vec![good.clone(), bad.clone()])
        .with_tool_choice(language_models::ToolChoice::Tool("bad".into()));
    let error = model.generate(&forced).await.unwrap_err();
    assert!(error.to_string().contains("tool_choice forces 'bad', but that tool was dropped"));
    let any =
        ask(vec![good.clone(), bad.clone()]).with_tool_choice(language_models::ToolChoice::Any);
    let error = model.generate(&any).await.unwrap_err();
    assert!(
        error.to_string().contains(
            "tool_choice='any' forces the model to call a tool, but ['bad'] were dropped"
        )
    );
    assert_eq!(server.received_requests().await.unwrap().len(), sent_before);
}

#[tokio::test]
async fn stream_usage_comes_from_message_delta_alone() {
    let events = [
        json!({"type": "message_start", "message": {"id": "msg", "model": "claude-x",
            "usage": {"input_tokens": 5, "output_tokens": 1}}}),
        start(0, json!({"type": "text", "text": ""})),
        delta(0, json!({"type": "text_delta", "text": "hi"})),
        stop(0),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": null},
            "usage": {"input_tokens": 5, "output_tokens": 9}}),
        json!({"type": "message_stop"}),
    ];
    let (_server, model) = serve(sse(&events)).await;
    let request = ChatRequest::new(vec![Message::human("h")]);
    let chunks: Vec<_> = model.stream(&request).await.unwrap().collect().await;
    let usages: Vec<_> = chunks.iter().filter_map(|c| c.as_ref().unwrap().usage.clone()).collect();
    assert_eq!(usages.len(), 1, "message_start reports no usage");
    let reply = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();
    let usage = reply.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens, usage.total_tokens), (5, 9, 14));
}

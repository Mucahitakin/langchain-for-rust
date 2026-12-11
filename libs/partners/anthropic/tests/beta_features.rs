//! Context management, MCP servers, containers, request betas and token
//! counting against a local server.

#![allow(clippy::unwrap_used)]

use langchain_anthropic::{ChatAnthropic, Effort, HttpConfig};
use langchain_core::language_models::collect_stream;
use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use serde_json::{Map, Value, json};
use wiremock::matchers::path;
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

fn reply(extra: Value) -> ResponseTemplate {
    let mut body = json!({
        "id": "msg", "model": "m", "role": "assistant", "type": "message",
        "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1}
    });
    body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    ResponseTemplate::new(200).set_body_json(body)
}

async fn serve(at: &str, response: ResponseTemplate) -> (MockServer, ChatAnthropic) {
    let server = MockServer::start().await;
    Mock::given(path(at)).respond_with(response).mount(&server).await;
    let config = HttpConfig::new(server.uri());
    (server, ChatAnthropic::with_config("m", &"k".into(), config).unwrap())
}

async fn last(server: &MockServer) -> Request {
    server.received_requests().await.unwrap().pop().unwrap()
}

fn beta(request: &Request) -> Option<String> {
    request.headers.get("anthropic-beta").map(|v| v.to_str().unwrap().to_owned())
}

#[tokio::test]
async fn sends_model_settings_and_adds_the_betas_they_need() {
    let (server, model) = serve(
        "/v1/messages",
        reply(json!({"context_management": {"applied_edits": [{"type": "clear_tool_uses_20250919"}]}})),
    )
    .await;
    let model = model
        .with_beta("files-api-2025-04-14")
        .unwrap()
        .with_context_management(json!({"edits": [{"type": "clear_tool_uses_20250919"}]}))
        .with_mcp_servers(vec![
            json!({"type": "url", "url": "https://mcp.example.com/mcp", "name": "ex"}),
        ])
        .with_inference_geo("us")
        .with_user_profile_id("uprof_1")
        .with_effort(Effort::Low)
        .with_output_config(
            json!({"task_budget": {"type": "tokens", "total": 1000}, "effort": "high"})
                .as_object()
                .unwrap()
                .clone(),
        );
    let message = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    let request = last(&server).await;
    let body: Value = request.body_json().unwrap();
    assert_eq!(
        body["context_management"],
        json!({"edits": [{"type": "clear_tool_uses_20250919"}]})
    );
    assert_eq!(body["mcp_servers"][0]["name"], "ex");
    assert_eq!(body["inference_geo"], "us");
    assert_eq!(body["user_profile_id"], "uprof_1");
    // The effort wins over the model's output config.
    assert_eq!(
        body["output_config"],
        json!({"task_budget": {"type": "tokens", "total": 1000}, "effort": "low"})
    );
    assert_eq!(
        beta(&request).as_deref(),
        Some(
            "files-api-2025-04-14,mcp-client-2025-11-20,task-budgets-2026-03-13,user-profiles-2026-03-24"
        )
    );
    assert_eq!(
        message.response_metadata["context_management"],
        json!({"applied_edits": [{"type": "clear_tool_uses_20250919"}]})
    );

    // Per-call options win; a request needing no betas keeps the model's.
    let plain =
        ChatAnthropic::with_config("m", &"k".into(), HttpConfig::new(server.uri())).unwrap();
    let mut call = ChatRequest::new(vec![Message::human("h")]);
    call.provider_options.insert(
        "anthropic".into(),
        json!({"context_management": {"edits": []}, "container": "ctr_9",
               "output_config": {"effort": "max"}}),
    );
    plain.generate(&call).await.unwrap();
    let request = last(&server).await;
    let body: Value = request.body_json().unwrap();
    assert_eq!(body["context_management"], json!({"edits": []}));
    assert_eq!(body["container"], "ctr_9");
    assert_eq!(body["output_config"], json!({"effort": "max"}));
    assert_eq!(beta(&request), None);
}

#[tokio::test]
async fn server_tool_types_turn_on_their_betas() {
    let (server, model) = serve("/v1/messages", reply(json!({}))).await;
    let mut call = ChatRequest::new(vec![Message::human("h")]);
    call.provider_options.insert(
        "anthropic".into(),
        json!({"server_tools": [
            {"type": "web_fetch_20250910", "name": "web_fetch"},
            {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}
        ]}),
    );
    model.generate(&call).await.unwrap();
    assert_eq!(
        beta(&last(&server).await).as_deref(),
        Some("web-fetch-2025-09-10,advanced-tool-use-2025-11-20")
    );
}

#[tokio::test]
async fn reuses_the_last_container() {
    let (server, model) = serve(
        "/v1/messages",
        reply(json!({"container": {"id": "ctr_new", "expires_at": "2026-12-11T00:00:00Z"}})),
    )
    .await;
    let model = model
        .with_container(
            json!({"skills": [{"type": "anthropic", "skill_id": "pptx", "version": "latest"}]}),
        )
        .with_reuse_last_container();
    let first = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    assert_eq!(first.response_metadata["container"]["id"], "ctr_new");
    let body: Value = last(&server).await.body_json().unwrap();
    assert!(body["container"].get("id").is_none());
    let history = vec![Message::human("h"), Message::Ai(first), Message::human("again")];
    model.generate(&ChatRequest::new(history)).await.unwrap();
    let body: Value = last(&server).await.body_json().unwrap();
    assert_eq!(
        body["container"],
        json!({"skills": [{"type": "anthropic", "skill_id": "pptx", "version": "latest"}], "id": "ctr_new"})
    );
}

#[tokio::test]
async fn streams_context_management_and_the_container() {
    let events = [
        json!({"type": "message_start", "message": {"id": "msg", "model": "m"}}),
        json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "message_delta",
               "delta": {"stop_reason": "end_turn", "stop_sequence": null, "container": {"id": "ctr_1"}},
               "usage": {"output_tokens": 1},
               "context_management": {"applied_edits": []}}),
        json!({"type": "message_stop"}),
    ];
    let body: String = events.iter().map(|e| format!("event: x\ndata: {e}\n\n")).collect();
    let (_server, model) =
        serve("/v1/messages", ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
            .await;
    let stream = model.stream(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    let message = collect_stream(stream).await.unwrap();
    assert_eq!(message.response_metadata["container"], json!({"id": "ctr_1"}));
    assert_eq!(message.response_metadata["context_management"], json!({"applied_edits": []}));
}

#[tokio::test]
async fn counts_tokens_with_the_token_counting_api() {
    let (server, model) = serve(
        "/v1/messages/count_tokens",
        ResponseTemplate::new(200).set_body_json(json!({"input_tokens": 14})),
    )
    .await;
    let model = model.with_context_management(json!({"edits": []})).with_prompt_caching();
    let tools = [ToolDefinition {
        name: "t".into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    }];
    let count = model
        .get_num_tokens_from_messages(
            &[Message::system("You are a scientist"), Message::human("Hello")],
            &tools,
        )
        .await
        .unwrap();
    assert_eq!(count, 14);
    let body: Map<String, Value> = last(&server).await.body_json().unwrap();
    assert_eq!(
        body.keys().map(String::as_str).collect::<Vec<_>>(),
        ["model", "messages", "system", "tools", "context_management"]
    );
    assert_eq!(body["system"], "You are a scientist");
    assert_eq!(
        body["tools"],
        json!([{"name": "t", "description": "d", "input_schema": {"type": "object"}}])
    );
}

#[tokio::test]
async fn tool_changes_in_system_turns_turn_on_their_betas() {
    let (server, model) = serve("/v1/messages", reply(json!({}))).await;
    let model = model.with_profile(
        langchain_core::language_models::ModelProfile::from_value(
            json!({"mid_conversation_system_messages": true}),
        )
        .unwrap(),
    );
    let block = |value: Value| ContentBlock::NonStandard { id: None, index: None, value };
    let conversation = |change: Value| {
        ChatRequest::new(vec![
            Message::human("h"),
            Message::system_blocks(vec![block(change)]),
            Message::Ai(AiMessage::new("a")),
        ])
    };
    // A removal (or an addition by name) needs the tool-changes beta.
    model.generate(&conversation(json!({"type": "tool_removal", "tool_name": "t"}))).await.unwrap();
    let request = last(&server).await;
    let body: Value = request.body_json().unwrap();
    assert_eq!(body["messages"][1]["content"][0]["type"], "tool_removal");
    assert_eq!(beta(&request).as_deref(), Some("mid-conversation-tool-changes-2026-07-01"));
    // A tool defined inline needs the inline-tools beta instead.
    let inline = json!({"type": "tool_addition",
                        "tool": {"type": "tool_definition", "definition": {"name": "t"}}});
    model.generate(&conversation(inline)).await.unwrap();
    assert_eq!(beta(&last(&server).await).as_deref(), Some("inline-tools-2026-09-15"));
    // With the inline-tools beta already on, a plain change adds nothing.
    let with_inline = model.clone().with_beta("inline-tools-2026-09-15").unwrap();
    with_inline
        .generate(&conversation(json!({"type": "tool_addition", "tool": {"name": "t"}})))
        .await
        .unwrap();
    assert_eq!(beta(&last(&server).await).as_deref(), Some("inline-tools-2026-09-15"));
    // A hoisted system message drops its tool changes and needs no beta.
    let hoisted = ChatRequest::new(vec![
        Message::human("h"),
        Message::Ai(AiMessage::new("a")),
        Message::system_blocks(vec![
            ContentBlock::text("rules"),
            block(json!({"type": "tool_removal", "tool_name": "t"})),
        ]),
    ]);
    model.generate(&hoisted).await.unwrap();
    let request = last(&server).await;
    let body: Value = request.body_json().unwrap();
    assert_eq!(body["system"], json!([{"type": "text", "text": "rules"}]));
    assert_eq!(beta(&request), None);
}

//! The Responses API against a local server: payloads, replies, streaming
//! and what earlier replies send back.

#![allow(clippy::unwrap_used)]

use futures::StreamExt;
use langchain_core::language_models::{ToolChoice, collect_stream};
use langchain_core::messages::{Annotation, Citation, DataContent, ReasoningContent};
use langchain_core::messages::{ServerToolCall, ServerToolResult, ServerToolStatus};
use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use langchain_openai::{AzureApi, AzureChatOpenAi, AzureCredential, ChatOpenAi, HttpConfig};
use serde_json::{Map, Value, json};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn server(at: &str, response: ResponseTemplate) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST")).and(path(at)).respond_with(response).mount(&server).await;
    server
}

fn model(server: &MockServer, name: &str) -> ChatOpenAi {
    ChatOpenAi::with_config(name, &"k".into(), HttpConfig::new(server.uri())).unwrap()
}

async fn sent(server: &MockServer, n: usize) -> Value {
    server.received_requests().await.unwrap()[n].body_json().unwrap()
}

fn tool() -> ToolDefinition {
    ToolDefinition {
        name: "t".into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    }
}

fn reply_json() -> Value {
    json!({
        "id": "resp_1", "object": "response", "created_at": 1, "status": "completed",
        "model": "gpt-5-2025", "error": null, "incomplete_details": null, "metadata": {},
        "service_tier": "default", "user": null,
        "output": [
            {"type": "reasoning", "id": "rs_1", "encrypted_content": null,
             "summary": [{"type": "summary_text", "text": "a"},
                         {"type": "summary_text", "text": "b"}]},
            {"type": "web_search_call", "id": "ws_1", "status": "completed",
             "action": {"type": "search", "query": "q", "sources": [{"url": "u"}]}},
            {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
             "content": [{"type": "output_text", "text": "hi", "annotations": [
                {"type": "url_citation", "url": "https://x", "title": "X",
                 "start_index": 0, "end_index": 2}]}]},
            {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "t",
             "arguments": "{\"x\":1}", "status": "completed"}
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
                  "input_tokens_details": {"cached_tokens": 2},
                  "output_tokens_details": {"reasoning_tokens": 3}}
    })
}

#[tokio::test]
async fn sends_a_responses_payload_and_reads_every_item() {
    let server = server("/responses", ResponseTemplate::new(200).set_body_json(reply_json())).await;
    let model = model(&server, "gpt-5")
        .with_body_field("reasoning", json!({"effort": "low", "summary": "auto"}))
        .unwrap();
    let mut request = ChatRequest::new(vec![Message::system("s"), Message::human("h")])
        .with_tools(vec![tool()])
        .with_tool_choice(ToolChoice::Auto)
        .with_max_tokens(100);
    request.temperature = Some(0.5);
    request.stop = vec!["X".into()];
    request
        .provider_options
        .insert("openai".into(), json!({"server_tools": [{"type": "web_search"}]}));
    let reply = model.generate(&request).await.unwrap();

    assert_eq!(
        sent(&server, 0).await,
        json!({
            "model": "gpt-5",
            "reasoning": {"effort": "low", "summary": "auto"},
            "max_output_tokens": 100,
            "input": [
                {"content": "s", "role": "system", "type": "message"},
                {"content": "h", "role": "user", "type": "message"}
            ],
            "tools": [
                {"type": "function", "name": "t", "description": "d",
                 "parameters": {"type": "object"}, "strict": false},
                {"type": "web_search"}
            ],
            "tool_choice": "auto"
        })
    );
    let reasoning = |text: &str| {
        ContentBlock::Reasoning(ReasoningContent {
            id: Some("rs_1".into()),
            reasoning: text.into(),
            ..ReasoningContent::default()
        })
    };
    let citation = Annotation::Citation(Citation {
        url: Some("https://x".into()),
        title: Some("X".into()),
        start_index: Some(0),
        end_index: Some(2),
        ..Citation::default()
    });
    assert_eq!(
        reply.content,
        vec![
            reasoning("a"),
            reasoning("b"),
            ContentBlock::ServerToolCall(ServerToolCall {
                id: "ws_1".into(),
                name: "web_search".into(),
                args: json!({"type": "search", "query": "q"}),
                ..ServerToolCall::default()
            }),
            ContentBlock::ServerToolResult(ServerToolResult {
                tool_call_id: "ws_1".into(),
                status: ServerToolStatus::Success,
                output: Some(json!({"sources": [{"url": "u"}]})),
                ..ServerToolResult::default()
            }),
            ContentBlock::Text {
                text: "hi".into(),
                annotations: vec![citation],
                id: Some("msg_1".into()),
                index: None,
                extras: Map::new(),
            },
            ContentBlock::ToolCall(ToolCall {
                // LangChain's v1 tool call `extras`.
                extras: json!({"item_id": "fc_1", "status": "completed"})
                    .as_object()
                    .unwrap()
                    .clone(),
                id: "call_1".into(),
                name: "t".into(),
                args: json!({"x": 1})
            }),
        ]
    );
    assert_eq!(reply.id.as_deref(), Some("resp_1"));
    assert_eq!(reply.stop_reason, Some(StopReason::ToolUse));
    assert_eq!(reply.usage, Some(Usage::new(10, 5).with_cache_read(2).with_reasoning(3)));
    assert_eq!(
        Value::Object(reply.response_metadata.clone()),
        json!({
            "created_at": 1, "id": "resp_1", "metadata": {}, "object": "response",
            "status": "completed", "model": "gpt-5-2025", "service_tier": "default",
            "model_provider": "openai", "model_name": "gpt-5-2025",
            "finish_reason": "completed", "normalized_finish_reason": "tool_call"
        })
    );
    assert_eq!(
        Value::Object(reply.additional_kwargs.clone()),
        json!({"__openai_function_call_ids__": {"call_1": "fc_1"}})
    );

    // The reply goes back as the items it came from.
    let next = ChatRequest::new(vec![
        Message::human("h"),
        Message::Ai(reply),
        Message::Tool(ToolMessage::new("call_1", "t", "ok")),
        Message::human("next"),
    ]);
    model.generate(&next).await.unwrap();
    assert_eq!(
        sent(&server, 1).await["input"],
        json!([
            {"content": "h", "role": "user", "type": "message"},
            {"type": "reasoning", "id": "rs_1", "summary": [
                {"type": "summary_text", "text": "a"}, {"type": "summary_text", "text": "b"}]},
            {"id": "ws_1", "action": {"type": "search", "query": "q"}, "status": "completed",
             "type": "web_search_call"},
            {"type": "message", "role": "assistant", "id": "msg_1", "content": [
                {"type": "output_text", "text": "hi", "annotations": [
                    {"type": "url_citation", "url": "https://x", "title": "X",
                     "start_index": 0, "end_index": 2}]}]},
            {"type": "function_call", "call_id": "call_1", "id": "fc_1", "name": "t",
             "arguments": "{\"x\":1}", "status": "completed"},
            {"type": "function_call_output", "output": "ok", "call_id": "call_1"},
            {"content": "next", "role": "user", "type": "message"}
        ])
    );
}

#[tokio::test]
async fn stateless_requests_drop_ids_and_unencrypted_reasoning() {
    let server = server("/responses", ResponseTemplate::new(200).set_body_json(reply_json())).await;
    let model = model(&server, "gpt-4.1")
        .with_responses_api(true)
        .with_body_field("store", false.into())
        .unwrap();
    let reply = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    let mut encrypted = reply.clone();
    if let ContentBlock::Reasoning(r) = &mut encrypted.content[0] {
        r.extras.insert("encrypted_content".into(), "enc".into());
    }
    model.generate(&ChatRequest::new(vec![Message::Ai(encrypted)])).await.unwrap();
    let input = sent(&server, 1).await["input"].clone();
    assert_eq!(
        input[0],
        json!({"type": "reasoning", "id": "rs_1", "encrypted_content": "enc",
        "summary": [{"type": "summary_text", "text": "a"}, {"type": "summary_text", "text": "b"}]})
    );
    assert!(input[2].get("id").is_none(), "{input}");
    assert_eq!(sent(&server, 1).await["store"], false);

    model.generate(&ChatRequest::new(vec![Message::Ai(reply)])).await.unwrap();
    let input = sent(&server, 2).await["input"].clone();
    assert_eq!(input[0]["type"], "web_search_call");
}

#[tokio::test]
async fn routes_by_settings_and_request() {
    let chat = json!({"id": "c", "model": "m", "choices": [{"index": 0, "finish_reason": "stop",
        "message": {"role": "assistant", "content": "x"}}]});
    let server = MockServer::start().await;
    Mock::given(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat))
        .mount(&server)
        .await;
    Mock::given(path("/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(reply_json()))
        .mount(&server)
        .await;
    let request = ChatRequest::new(vec![Message::human("h")]);
    model(&server, "gpt-4o").generate(&request).await.unwrap();
    model(&server, "gpt-5-pro").generate(&request).await.unwrap();
    model(&server, "gpt-4o").with_output_version("responses/v1").generate(&request).await.unwrap();
    model(&server, "gpt-4o")
        .with_body_field("use_responses_api", true.into())
        .unwrap()
        .generate(&request)
        .await
        .unwrap();
    let mut hosted = request.clone();
    hosted
        .provider_options
        .insert("openai".into(), json!({"server_tools": [{"type": "file_search"}]}));
    model(&server, "gpt-4o").generate(&hosted).await.unwrap();
    let mut previous = request.clone();
    previous.provider_options.insert("openai".into(), json!({"previous_response_id": "resp_0"}));
    model(&server, "gpt-4o").generate(&previous).await.unwrap();
    model(&server, "gpt-5-pro").with_responses_api(false).generate(&request).await.unwrap();

    let requests = server.received_requests().await.unwrap();
    let paths: Vec<&str> = requests.iter().map(|r| r.url.path()).collect();
    assert_eq!(
        paths,
        [
            "/chat/completions",
            "/responses",
            "/responses",
            "/responses",
            "/responses",
            "/responses",
            "/chat/completions"
        ]
    );
    let body: Value = requests[5].body_json().unwrap();
    assert_eq!(body["previous_response_id"], "resp_0");
    // Settings given as body fields are not sent.
    let body: Value = requests[3].body_json().unwrap();
    assert!(body.get("use_responses_api").is_none());
}

#[tokio::test]
async fn previous_response_id_sends_only_the_new_messages() {
    let server = server("/responses", ResponseTemplate::new(200).set_body_json(reply_json())).await;
    let model = model(&server, "gpt-4.1").with_previous_response_id(true);
    let mut earlier = AiMessage::new("Hi there!");
    earlier.response_metadata.insert("id".into(), "resp_123".into());
    let request = ChatRequest::new(vec![
        Message::human("Hello"),
        Message::Ai(earlier),
        Message::human("How are you?"),
    ]);
    model.generate(&request).await.unwrap();
    let body = sent(&server, 0).await;
    assert_eq!(body["previous_response_id"], "resp_123");
    assert_eq!(
        body["input"],
        json!([{"content": "How are you?", "role": "user", "type": "message"}])
    );
}

#[tokio::test]
async fn structured_output_and_verbosity_go_in_text() {
    let mut body = reply_json();
    body["output"] = json!([{"type": "message", "id": "msg_1", "role": "assistant",
        "content": [{"type": "output_text", "text": "{\"a\":1}", "annotations": []}]}]);
    body["text"] = json!({"format": {"type": "json_schema", "name": "s"}});
    let server = server("/responses", ResponseTemplate::new(200).set_body_json(body)).await;
    let model = model(&server, "gpt-5")
        .with_responses_api(true)
        .with_body_field("verbosity", "low".into())
        .unwrap();
    let mut request = ChatRequest::new(vec![Message::human("h")]);
    request.output_schema = Some(langchain_core::utils::OutputSchema {
        name: "s".into(),
        schema: json!({"type": "object"}),
    });
    request.reasoning_effort = Some("none".into());
    request.temperature = Some(0.25);
    let reply = model.generate(&request).await.unwrap();
    let body = sent(&server, 0).await;
    assert_eq!(
        body["text"],
        json!({"format": {"type": "json_schema", "name": "s", "strict": true,
                          "schema": {"type": "object"}}, "verbosity": "low"})
    );
    assert_eq!(body["reasoning"], json!({"effort": "none"}));
    // With reasoning effort `none`, gpt-5 keeps its temperature.
    assert_eq!(body["temperature"], json!(0.25));
    assert_eq!(reply.additional_kwargs["parsed"], json!({"a": 1}));
    assert_eq!(reply.stop_reason, Some(StopReason::EndTurn));
}

#[tokio::test]
async fn hosted_tool_items_and_custom_tools_round_trip() {
    let mut body = reply_json();
    body["output"] = json!([
        {"type": "image_generation_call", "id": "ig_1", "status": "completed", "result": "QUJD",
         "output_format": "png", "revised_prompt": "r", "size": "1024x1024"},
        {"type": "mcp_call", "id": "mcp_1", "name": "roll", "server_label": "dice",
         "arguments": "{\"n\":2}", "output": "4", "error": null},
        {"type": "code_interpreter_call", "id": "ci_1", "status": "completed",
         "code": "1+1", "container_id": "cntr", "outputs": [{"type": "logs", "logs": "2"}]},
        {"type": "custom_tool_call", "id": "ctc_1", "call_id": "call_c", "name": "code",
         "input": "print(1)", "status": "completed"},
        {"type": "computer_call", "id": "cu_1", "call_id": "call_cu", "status": "completed",
         "action": {"type": "click", "x": 1, "y": 2}, "pending_safety_checks": []}
    ]);
    let server = server("/responses", ResponseTemplate::new(200).set_body_json(body)).await;
    let model = model(&server, "gpt-4.1").with_responses_api(true);
    let mut extras = Map::new();
    extras.insert(
        "custom_tool".into(),
        json!({"type": "grammar", "syntax": "lark", "definition": "x"}),
    );
    let request = ChatRequest::new(vec![Message::human("h")])
        .with_tools(vec![ToolDefinition {
            name: "code".into(),
            description: "Run code.".into(),
            parameters: json!({"type": "object"}),
        }])
        .with_tool_extras([("code".to_owned(), extras)].into_iter().collect());
    let reply = model.generate(&request).await.unwrap();
    assert_eq!(
        sent(&server, 0).await["tools"],
        json!([{"type": "custom", "name": "code", "description": "Run code.",
                "format": {"type": "grammar", "syntax": "lark", "definition": "x"}}])
    );
    let image = DataContent {
        id: Some("ig_1".into()),
        base64: Some("QUJD".into()),
        mime_type: Some("image/png".into()),
        extras: json!({"status": "completed", "output_format": "png", "revised_prompt": "r",
                       "size": "1024x1024"})
        .as_object()
        .unwrap()
        .clone(),
        ..DataContent::default()
    };
    assert_eq!(reply.content[0], ContentBlock::Image(image));
    assert_eq!(
        reply.content[1],
        ContentBlock::ServerToolCall(ServerToolCall {
            id: "mcp_1".into(),
            name: "remote_mcp".into(),
            args: json!({"n": 2}),
            extras: json!({"tool_name": "roll", "server_label": "dice"})
                .as_object()
                .unwrap()
                .clone(),
            ..ServerToolCall::default()
        })
    );
    assert_eq!(
        reply.content[2],
        ContentBlock::ServerToolResult(ServerToolResult {
            tool_call_id: "mcp_1".into(),
            output: Some("4".into()),
            ..ServerToolResult::default()
        })
    );
    assert_eq!(
        reply.content[3],
        ContentBlock::ServerToolCall(ServerToolCall {
            id: "ci_1".into(),
            name: "code_interpreter".into(),
            args: json!({"code": "1+1"}),
            extras: json!({"container_id": "cntr"}).as_object().unwrap().clone(),
            ..ServerToolCall::default()
        })
    );
    assert!(matches!(&reply.content[5], ContentBlock::NonStandard { value, .. }
        if value["type"] == "custom_tool_call"));
    assert_eq!(
        reply.content[6],
        ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: "call_c".into(),
            name: "code".into(),
            args: json!({"__arg1": "print(1)"})
        })
    );
    assert!(matches!(&reply.content[7], ContentBlock::NonStandard { value, .. }
        if value["type"] == "computer_call"));

    let output =
        ToolMessage::new("call_c", "code", "").with_blocks(vec![ContentBlock::NonStandard {
            id: None,
            index: None,
            value: json!({"type": "custom_tool_call_output", "output": "1"}),
        }]);
    let mut screenshot = ToolMessage::new("call_cu", "computer", "data:image/png;base64,AA");
    screenshot.additional_kwargs.insert("type".into(), "computer_call_output".into());
    let next = ChatRequest::new(vec![
        Message::Ai(reply),
        Message::Tool(output),
        Message::Tool(screenshot),
    ]);
    model.generate(&next).await.unwrap();
    assert_eq!(
        sent(&server, 1).await["input"],
        json!([
            {"type": "image_generation_call", "id": "ig_1"},
            {"id": "mcp_1", "arguments": "{\"n\":2}", "name": "roll", "server_label": "dice",
             "type": "mcp_call", "output": "4"},
            {"id": "ci_1", "code": "1+1", "container_id": "cntr",
             "outputs": [{"type": "logs", "logs": "2"}], "status": "completed",
             "type": "code_interpreter_call"},
            {"type": "custom_tool_call", "id": "ctc_1", "call_id": "call_c", "name": "code",
             "input": "print(1)", "status": "completed"},
            {"type": "computer_call", "id": "cu_1", "call_id": "call_cu", "status": "completed",
             "action": {"type": "click", "x": 1, "y": 2}, "pending_safety_checks": []},
            {"type": "custom_tool_call_output", "call_id": "call_c", "output": "1"},
            {"call_id": "call_cu", "type": "computer_call_output",
             "output": {"type": "input_image", "image_url": "data:image/png;base64,AA"}}
        ])
    );
}

#[tokio::test]
async fn sends_media_and_items_of_user_messages() {
    let server = server("/responses", ResponseTemplate::new(200).set_body_json(reply_json())).await;
    let model = model(&server, "gpt-4.1").with_responses_api(true);
    let request = ChatRequest::new(vec![Message::Human {
        content: vec![
            ContentBlock::text("look"),
            ContentBlock::Image(DataContent::from_url("https://i").with_extra("detail", "high")),
            ContentBlock::File(DataContent::from_url("https://f.pdf")),
            ContentBlock::File(DataContent::from_base64("application/pdf", "UERG")),
            ContentBlock::File(DataContent::from_file_id("file-1")),
            ContentBlock::Audio(DataContent::from_base64("audio/wav", "AA")),
            ContentBlock::NonStandard {
                id: None,
                index: None,
                value: json!({"type": "mcp_approval_response", "approve": true,
                              "approval_request_id": "mcpr_1"}),
            },
        ],
        name: Some("n".into()),
        id: None,
        additional_kwargs: Map::new(),
        response_metadata: Map::new(),
    }]);
    model.generate(&request).await.unwrap();
    assert_eq!(
        sent(&server, 0).await["input"],
        json!([
            {"type": "mcp_approval_response", "approve": true, "approval_request_id": "mcpr_1"},
            {"role": "user", "type": "message", "content": [
                {"type": "input_text", "text": "look"},
                {"type": "input_image", "image_url": "https://i", "detail": "high"},
                {"type": "input_file", "file_url": "https://f.pdf"},
                {"type": "input_file", "file_data": "data:application/pdf;base64,UERG",
                 "filename": "LC_AUTOGENERATED"},
                {"type": "input_file", "file_id": "file-1"}
            ]}
        ])
    );
}

fn sse(events: &[Value]) -> ResponseTemplate {
    let body: String = events
        .iter()
        .map(|e| format!("event: {}\ndata: {e}\n\n", e["type"].as_str().unwrap()))
        .collect();
    ResponseTemplate::new(200)
        .insert_header("content-type", "text/event-stream")
        .set_body_string(body)
}

#[tokio::test]
async fn streams_reasoning_text_and_function_calls() {
    let completed = json!({
        "id": "resp_2", "object": "response", "created_at": 2, "status": "completed",
        "model": "m", "metadata": {},
        "output": [
            {"type": "reasoning", "id": "rs_2", "summary": [{"type": "summary_text", "text": "think"}],
             "encrypted_content": "enc"},
            {"type": "message", "id": "msg_2", "role": "assistant",
             "content": [{"type": "output_text", "text": "Hello", "annotations": []}]},
            {"type": "function_call", "id": "fc_2", "call_id": "call_2", "name": "t",
             "arguments": "{\"x\":2}", "status": "completed"}
        ],
        "usage": {"input_tokens": 3, "output_tokens": 4, "total_tokens": 7}
    });
    let events = [
        json!({"type": "response.created", "response": {"id": "resp_2", "status": "in_progress"}}),
        json!({"type": "response.output_item.added", "output_index": 0,
               "item": {"type": "reasoning", "id": "rs_2", "summary": []}}),
        json!({"type": "response.reasoning_summary_part.added", "item_id": "rs_2",
               "output_index": 0, "summary_index": 0,
               "part": {"type": "summary_text", "text": ""}}),
        json!({"type": "response.reasoning_summary_text.delta", "item_id": "rs_2",
               "output_index": 0, "summary_index": 0, "delta": "thi"}),
        json!({"type": "response.reasoning_summary_text.delta", "item_id": "rs_2",
               "output_index": 0, "summary_index": 0, "delta": "nk"}),
        json!({"type": "response.output_item.done", "output_index": 0,
               "item": {"type": "reasoning", "id": "rs_2", "encrypted_content": "enc",
                        "summary": [{"type": "summary_text", "text": "think"}]}}),
        json!({"type": "response.output_item.added", "output_index": 1,
               "item": {"type": "message", "id": "msg_2", "role": "assistant", "content": []}}),
        json!({"type": "response.content_part.added", "item_id": "msg_2", "output_index": 1,
               "content_index": 0, "part": {"type": "output_text", "text": ""}}),
        json!({"type": "response.output_text.delta", "item_id": "msg_2", "output_index": 1,
               "content_index": 0, "delta": "Hel"}),
        json!({"type": "response.output_text.delta", "item_id": "msg_2", "output_index": 1,
               "content_index": 0, "delta": "lo"}),
        json!({"type": "response.output_text.done", "item_id": "msg_2", "output_index": 1,
               "content_index": 0, "text": "Hello"}),
        json!({"type": "response.output_item.added", "output_index": 2,
               "item": {"type": "function_call", "id": "fc_2", "call_id": "call_2", "name": "t",
                        "arguments": ""}}),
        json!({"type": "response.function_call_arguments.delta", "item_id": "fc_2",
               "output_index": 2, "delta": "{\"x\""}),
        json!({"type": "response.function_call_arguments.delta", "item_id": "fc_2",
               "output_index": 2, "delta": ":2}"}),
        json!({"type": "response.function_call_arguments.done", "item_id": "fc_2",
               "output_index": 2, "arguments": "{\"x\":2}"}),
        json!({"type": "response.output_item.done", "output_index": 2,
               "item": {"type": "function_call", "id": "fc_2", "call_id": "call_2", "name": "t",
                        "arguments": "{\"x\":2}", "status": "completed"}}),
        json!({"type": "response.completed", "response": completed}),
    ];
    let server = server("/responses", sse(&events)).await;
    let model = model(&server, "gpt-4.1").with_responses_api(true);
    let request = ChatRequest::new(vec![Message::human("h")]).with_tools(vec![tool()]);
    let stream = model.stream(&request).await.unwrap();
    let reply = collect_stream(stream).await.unwrap();
    assert_eq!(sent(&server, 0).await["stream"], true);
    let mut reasoning = ReasoningContent {
        id: Some("rs_2".into()),
        // Streamed v1 blocks keep LangChain's indexes.
        index: Some(json!("lc_rs_305f30")),
        reasoning: "think".into(),
        ..ReasoningContent::default()
    };
    reasoning.extras.insert("encrypted_content".into(), "enc".into());
    assert_eq!(
        reply.content,
        vec![
            ContentBlock::Reasoning(reasoning),
            ContentBlock::Text {
                text: "Hello".into(),
                annotations: Vec::new(),
                id: Some("msg_2".into()),
                index: Some(json!("lc_txt_1")),
                extras: Map::new(),
            },
            ContentBlock::ToolCall(ToolCall {
                // Streamed: the item id (no status), as LangChain streams it.
                extras: json!({"item_id": "fc_2"}).as_object().unwrap().clone(),
                id: "call_2".into(),
                name: "t".into(),
                args: json!({"x": 2})
            }),
        ]
    );
    assert_eq!(reply.id.as_deref(), Some("resp_2"));
    assert_eq!(reply.usage, Some(Usage::new(3, 4)));
    assert_eq!(reply.stop_reason, Some(StopReason::ToolUse));
    assert_eq!(reply.response_metadata["id"], "resp_2");
    assert_eq!(reply.response_metadata["normalized_finish_reason"], "tool_call");
    assert_eq!(reply.additional_kwargs["__openai_function_call_ids__"], json!({"call_2": "fc_2"}));
}

#[tokio::test]
async fn function_call_extras_and_lenient_arguments_round_trip() {
    // A raw newline inside a string: `json.loads(..., strict=False)` accepts it.
    let reply = json!({
        "id": "resp_9", "object": "response", "created_at": 1, "status": "completed",
        "model": "m",
        "output": [{"type": "function_call", "id": "fc_9", "call_id": "call_9", "name": "t",
                    "namespace": "ns", "async": true, "status": "completed",
                    "arguments": "{\"x\": \"a\nb\"}"}]
    });
    let server = server("/responses", ResponseTemplate::new(200).set_body_json(reply)).await;
    let model = model(&server, "gpt-4.1").with_responses_api(true);
    let reply = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    assert_eq!(
        reply.content,
        vec![ContentBlock::ToolCall(ToolCall {
            extras: json!({"item_id": "fc_9", "status": "completed", "namespace": "ns",
                           "async": true})
            .as_object()
            .unwrap()
            .clone(),
            id: "call_9".into(),
            name: "t".into(),
            args: json!({"x": "a\nb"})
        })]
    );
    model
        .generate(&ChatRequest::new(vec![
            Message::Ai(reply),
            Message::Tool(ToolMessage::new("call_9", "t", "ok")),
        ]))
        .await
        .unwrap();
    assert_eq!(
        sent(&server, 1).await["input"][0],
        json!({"type": "function_call", "call_id": "call_9", "id": "fc_9", "name": "t",
               "arguments": "{\"x\":\"a\\nb\"}", "status": "completed",
               "namespace": "ns", "async": true})
    );
}

#[tokio::test]
async fn stream_failures_are_errors() {
    let events = [
        json!({"type": "response.created", "response": {"id": "resp_3"}}),
        json!({"type": "response.failed", "response": {"id": "resp_3", "status": "failed",
               "error": {"code": "server_error", "message": "boom"}}}),
    ];
    let server = server("/responses", sse(&events)).await;
    let model = model(&server, "gpt-4.1").with_responses_api(true);
    let mut stream = model.stream(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    let mut error = None;
    while let Some(item) = stream.next().await {
        if let Err(e) = item {
            error = Some(e);
        }
    }
    match error.unwrap() {
        Error::Provider { message, retryable, .. } => {
            assert_eq!(message, "server_error: boom");
            assert!(retryable);
        }
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn incomplete_replies_stop_at_the_token_cap() {
    let mut body = reply_json();
    body["status"] = "incomplete".into();
    body["incomplete_details"] = json!({"reason": "max_output_tokens"});
    body["output"] = json!([]);
    let server = server("/responses", ResponseTemplate::new(200).set_body_json(body)).await;
    let reply = model(&server, "gpt-4.1")
        .with_responses_api(true)
        .generate(&ChatRequest::new(vec![Message::human("h")]))
        .await
        .unwrap();
    assert_eq!(reply.stop_reason, Some(StopReason::MaxTokens));
    assert_eq!(reply.response_metadata["normalized_finish_reason"], "length");
    assert_eq!(
        reply.response_metadata["incomplete_details"],
        json!({"reason": "max_output_tokens"})
    );
}

#[tokio::test]
async fn priority_tier_usage_is_counted_by_tier() {
    let mut body = reply_json();
    body["service_tier"] = "priority".into();
    let server = server("/responses", ResponseTemplate::new(200).set_body_json(body)).await;
    let reply = model(&server, "gpt-4.1")
        .with_responses_api(true)
        .generate(&ChatRequest::new(vec![Message::human("h")]))
        .await
        .unwrap();
    let usage = reply.usage.unwrap();
    assert_eq!(usage.input_token_details.other["priority"], 8);
    assert_eq!(usage.input_token_details.other["priority_cache_read"], 2);
    assert_eq!(usage.output_token_details.other["priority"], 2);
    assert_eq!(usage.output_token_details.other["priority_reasoning"], 3);
    assert_eq!(usage.input_token_details.cache_read, None);
}

#[tokio::test]
async fn azure_dated_api_sends_responses_outside_the_deployment() {
    let server =
        server("/openai/responses", ResponseTemplate::new(200).set_body_json(reply_json())).await;
    let model = AzureChatOpenAi::with_config(
        "dep",
        AzureApi::Versioned("2025-04-01-preview".into()),
        &AzureCredential::ApiKey("k".into()),
        HttpConfig::new(server.uri()),
    )
    .unwrap()
    .with_responses_api(true);
    model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests[0].url.query(), Some("api-version=2025-04-01-preview"));
    assert_eq!(requests[0].body_json::<Value>().unwrap()["model"], "dep");
}

#[tokio::test]
async fn chat_completions_extras_n_audio_and_developer_role() {
    let chat = json!({"id": "c", "model": "o3", "choices": [
        {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "a",
            "audio": {"id": "audio_1", "data": "AA", "transcript": "a"}}},
        {"index": 1, "finish_reason": "stop", "message": {"role": "assistant", "content": "b"}}
    ]});
    let server = server("/chat/completions", ResponseTemplate::new(200).set_body_json(chat)).await;
    let model = model(&server, "o3").with_n(2).unwrap();
    assert!(model.clone().with_n(0).is_err());
    let request = ChatRequest::new(vec![Message::system("s"), Message::human("h")]);
    let choices = model.generate_choices(&request).await.unwrap();
    assert_eq!(choices.iter().map(AiMessage::text).collect::<Vec<_>>(), ["a", "b"]);
    let body = sent(&server, 0).await;
    assert_eq!(body["n"], 2);
    assert_eq!(body["messages"][0]["role"], "developer");

    let next = ChatRequest::new(vec![Message::Ai(choices[0].clone()), Message::human("again")]);
    model.generate(&next).await.unwrap();
    assert_eq!(sent(&server, 1).await["messages"][0]["audio"], json!({"id": "audio_1"}));
}

#[tokio::test]
async fn partial_images_and_logprobs_are_refused() {
    let server = server("/responses", ResponseTemplate::new(200).set_body_json(reply_json())).await;
    let model = model(&server, "gpt-4.1").with_responses_api(true);
    let mut request = ChatRequest::new(vec![Message::human("h")]);
    request.provider_options.insert(
        "openai".into(),
        json!({"server_tools": [{"type": "image_generation", "partial_images": 2}]}),
    );
    assert!(matches!(model.generate(&request).await, Err(Error::InvalidInput(_))));
    let mut request = ChatRequest::new(vec![Message::human("h")]);
    request.logprobs = Some(true);
    assert!(matches!(model.generate(&request).await, Err(Error::InvalidInput(_))));

    // While streaming, image generation asks for one partial image.
    let mut request = ChatRequest::new(vec![Message::human("h")]);
    request
        .provider_options
        .insert("openai".into(), json!({"server_tools": [{"type": "image_generation"}]}));
    request.tool_choice = Some(ToolChoice::Tool("image_generation".into()));
    let _ = model.stream(&request).await.unwrap().collect::<Vec<_>>().await;
    let body = sent(&server, 0).await;
    assert_eq!(body["tools"], json!([{"type": "image_generation", "partial_images": 1}]));
    assert_eq!(body["tool_choice"], json!({"type": "image_generation"}));
}

#[tokio::test]
async fn leaves_strict_unset_and_returns_headers() {
    use langchain_core::language_models::{
        LEAVE_STRICT_UNSET, StructuredOutputMethod, StructuredOutputOptions, StructuredSchema,
        with_structured_output,
    };
    let server = MockServer::start().await;
    Mock::given(path("/responses"))
        .respond_with(
            ResponseTemplate::new(200).insert_header("x-request-id", "req_1").set_body_json(
                json!({
                    "id": "resp_1", "object": "response", "model": "gpt-4.1", "status": "completed",
                    "output": [{"type": "function_call", "id": "fc_1", "call_id": "call_1",
                                "name": "Answer", "arguments": "{\"a\":1}"}]
                }),
            ),
        )
        .mount(&server)
        .await;
    let model = model(&server, "gpt-4.1").with_responses_api(true).with_response_headers(true);
    use langchain_core::runnables::Runnable;
    let schema = StructuredSchema::from_value(json!({
        "title": "Answer", "type": "object", "properties": {"a": {"type": "integer"}}
    }))
    .unwrap();
    let options =
        StructuredOutputOptions::default().method(StructuredOutputMethod::FunctionCalling);
    let structured: langchain_core::language_models::StructuredOutput<Value> =
        with_structured_output(std::sync::Arc::new(model.clone()), schema, options).unwrap();
    let answer = structured.invoke(vec![Message::human("h")]).await.unwrap();
    assert_eq!(answer, Some(json!({"a": 1})));
    let body = sent(&server, 0).await;
    // `strict=None` keeps the Responses API's implicit strict mode.
    assert!(body["tools"][0].get("strict").is_none(), "{body}");
    assert!(body.get(LEAVE_STRICT_UNSET).is_none());

    let reply = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    assert_eq!(reply.response_metadata["headers"]["x-request-id"], "req_1");
    assert_eq!(reply.additional_kwargs["__openai_function_call_ids__"], json!({"call_1": "fc_1"}));
}

#[tokio::test]
async fn invalid_function_calls_keep_their_extras() {
    let reply = json!({
        "id": "resp_8", "object": "response", "created_at": 1, "status": "completed",
        "model": "m",
        "output": [{"type": "function_call", "id": "fc_8", "call_id": "call_8", "name": "t",
                    "status": "completed", "arguments": "{oops"}]
    });
    let server = server("/responses", ResponseTemplate::new(200).set_body_json(reply)).await;
    let model = model(&server, "gpt-4.1").with_responses_api(true);
    let reply = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    let ContentBlock::InvalidToolCall { id, extras, .. } = &reply.content[0] else {
        panic!("{:?}", reply.content)
    };
    assert_eq!(id, "call_8");
    assert_eq!(Value::Object(extras.clone()), json!({"item_id": "fc_8", "status": "completed"}));
}

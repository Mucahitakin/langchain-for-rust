//! Wire format and decoding against a local server.

#![allow(clippy::unwrap_used)]

use langchain_anthropic::{ChatAnthropic, Effort, HttpConfig, Thinking, ThinkingDisplay};
use langchain_core::language_models::collect_stream;
use langchain_core::messages::ReasoningContent;
use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use serde_json::{Value, json};
use wiremock::matchers::{header, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn serve(response: ResponseTemplate) -> (MockServer, ChatAnthropic) {
    let server = MockServer::start().await;
    Mock::given(path("/v1/messages"))
        .and(header("x-api-key", "k"))
        .and(header("anthropic-version", "2026-10-21"))
        .respond_with(response)
        .mount(&server)
        .await;
    let config = HttpConfig::new(server.uri());
    (server, ChatAnthropic::with_config("m", &"k".into(), config).unwrap())
}

async fn sent(server: &MockServer) -> Value {
    server.received_requests().await.unwrap().last().unwrap().body_json().unwrap()
}

fn tool() -> ToolDefinition {
    ToolDefinition {
        name: "t".into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    }
}

fn result(id: &str, is_error: bool) -> Message {
    Message::Tool(ToolMessage {
        tool_call_id: id.into(),
        name: "t".into(),
        content: "r".into(),
        content_blocks: Vec::new(),
        is_error,
        artifact: None,
        ..ToolMessage::default()
    })
}

#[tokio::test]
async fn replays_a_reply_exactly_and_groups_tool_results() {
    let content = json!([
        {"type": "thinking", "thinking": "", "signature": "sig=="},
        {"type": "text", "text": "ok"},
        {"type": "tool_use", "id": "a", "name": "t", "input": {"x": 1}},
        {"type": "tool_use", "id": "b", "name": "t", "input": {}}
    ]);
    let (server, model) = serve(ResponseTemplate::new(200).set_body_json(json!({
        "id": "msg", "model": "m", "role": "assistant", "type": "message",
        "content": content, "stop_reason": "tool_use",
        "usage": {"input_tokens": 1, "cache_creation_input_tokens": 2,
                  "cache_read_input_tokens": 3, "output_tokens": 4}
    })))
    .await;
    let model = model.with_effort(Effort::High).with_prompt_caching();
    let first = ChatRequest::new(vec![Message::human("h")]);
    let reply = model.generate(&first).await.unwrap();
    assert_eq!(reply.stop_reason, Some(StopReason::ToolUse));
    // As in LangChain, cache reads and writes are part of the input tokens.
    let mut usage = Usage::new(6, 4).with_cache_read(3);
    usage.input_token_details.cache_creation = Some(2);
    assert_eq!(reply.usage, Some(usage));

    let second = ChatRequest::new(vec![
        Message::system("s1"),
        Message::system("s2"),
        Message::human("h"),
        reply.into(),
        result("a", false),
        result("b", true),
    ])
    .with_tools(vec![tool()]);
    model.generate(&second).await.unwrap();
    assert_eq!(
        sent(&server).await,
        json!({
            "model": "m",
            "max_tokens": 4096,
            // Consecutive system messages are merged into blocks, as
            // LangChain's `_merge_messages` does.
            "system": [{"type": "text", "text": "s1"}, {"type": "text", "text": "s2"}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "h"}]},
                {"role": "assistant", "content": content},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "a", "content": "r", "is_error": false},
                    {"type": "tool_result", "tool_use_id": "b", "content": "r", "is_error": true}]}
            ],
            "tools": [{"name": "t", "description": "d", "input_schema": {"type": "object"}}],
            "output_config": {"effort": "high"},
            "cache_control": {"type": "ephemeral"}
        })
    );
}

fn reply() -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "id": "msg", "model": "m", "role": "assistant", "type": "message",
        "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1}
    }))
}

#[tokio::test]
async fn sends_sampling_settings() {
    let (server, model) = serve(reply()).await;
    let model = model.with_temperature(0.5).with_top_k(40).with_top_p(0.75);
    model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(
        (&body["temperature"], &body["top_k"], &body["top_p"]),
        (&json!(0.5), &json!(40), &json!(0.75))
    );

    // The request's temperature wins.
    let request =
        ChatRequest { temperature: Some(0.25), ..ChatRequest::new(vec![Message::human("h")]) };
    model.generate(&request).await.unwrap();
    assert_eq!(sent(&server).await["temperature"], json!(0.25));
}

#[tokio::test]
async fn models_without_sampling_refuse_other_values() {
    let server = MockServer::start().await;
    Mock::given(path("/v1/messages")).respond_with(reply()).mount(&server).await;
    let model = |name: &str| {
        ChatAnthropic::with_config(name, &"k".into(), HttpConfig::new(server.uri())).unwrap()
    };
    let request = || ChatRequest::new(vec![Message::human("h")]);
    for name in ["claude-fable-5", "claude-mythos-5-2-x", "claude-sonnet-5-5"] {
        let hot = model(name).with_temperature(0.2);
        assert!(matches!(hot.generate(&request()).await, Err(Error::InvalidInput(_))));
        let top_k = model(name).with_top_k(5);
        assert!(matches!(top_k.generate(&request()).await, Err(Error::InvalidInput(_))));
    }
    assert!(server.received_requests().await.unwrap().is_empty());

    // Default values are accepted; Fable models get none, Sonnet 5.5 gets them.
    model("claude-fable-5")
        .with_temperature(1.0)
        .with_top_p(1.0)
        .generate(&request())
        .await
        .unwrap();
    let body = sent(&server).await;
    assert!(body.get("temperature").is_none() && body.get("top_p").is_none(), "{body}");
    model("claude-sonnet-5-5").with_temperature(1.0).generate(&request()).await.unwrap();
    assert_eq!(sent(&server).await["temperature"], json!(1.0));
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
async fn streams_thinking_text_and_tools() {
    let (server, model) = serve(sse(&[
        json!({"type": "message_start", "message": {"id": "msg", "model": "m",
            "usage": {"input_tokens": 5, "output_tokens": 1}}}),
        start(0, json!({"type": "thinking", "thinking": "", "signature": ""})),
        json!({"type": "ping"}),
        delta(0, json!({"type": "thinking_delta", "thinking": "hm"})),
        delta(0, json!({"type": "signature_delta", "signature": "sig"})),
        stop(0),
        start(1, json!({"type": "text", "text": ""})),
        delta(1, json!({"type": "text_delta", "text": "Mer"})),
        delta(1, json!({"type": "text_delta", "text": "haba"})),
        stop(1),
        start(2, json!({"type": "tool_use", "id": "a", "name": "t", "input": {}})),
        delta(2, json!({"type": "input_json_delta", "partial_json": "{\"x\":"})),
        delta(2, json!({"type": "input_json_delta", "partial_json": "1}"})),
        stop(2),
        // The API repeats the input count here; LangChain reads usage from
        // `message_delta` alone.
        json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"},
            "usage": {"input_tokens": 5, "output_tokens": 9}}),
        json!({"type": "message_stop"}),
    ]))
    .await;
    let request = ChatRequest::new(vec![Message::human("h")]).with_tools(vec![tool()]);
    let reply = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();
    assert_eq!(
        reply.content,
        [
            ContentBlock::Reasoning(ReasoningContent {
                reasoning: "hm".into(),
                extras: json!({"signature": "sig"}).as_object().unwrap().clone(),
                ..ReasoningContent::default()
            }),
            ContentBlock::text("Merhaba"),
            ContentBlock::ToolCall(ToolCall {
                extras: Default::default(),
                id: "a".into(),
                name: "t".into(),
                args: json!({"x": 1}),
            }),
        ]
    );
    assert_eq!(reply.usage.unwrap().total(), 14);
    let body = sent(&server).await;
    assert_eq!(body["stream"], true);
    assert_eq!(body["tools"][0]["eager_input_streaming"], true);
}

#[tokio::test]
async fn failed_or_cut_off_streams_are_errors() {
    let request = ChatRequest::new(vec![Message::human("h")]);
    let begin = [start(0, json!({"type": "text", "text": ""}))];
    let (_server, model) = serve(sse(&begin)).await;
    let error = collect_stream(model.stream(&request).await.unwrap()).await.unwrap_err();
    assert!(matches!(error, Error::Transport { .. }));

    let failure = json!({"type": "error", "error": {"type": "overloaded_error", "message": "x"}});
    let (_server, model) = serve(sse(&[failure])).await;
    let error = collect_stream(model.stream(&request).await.unwrap()).await.unwrap_err();
    assert!(error.is_retryable());
}

fn profiled(model: ChatAnthropic, profile: serde_json::Value) -> ChatAnthropic {
    model.with_profile(language_models::ModelProfile::from_value(profile).unwrap())
}

fn ai(text: &str) -> Message {
    Message::Ai(AiMessage::new(text))
}

#[tokio::test]
async fn later_system_messages_are_hoisted_unless_the_profile_allows_them() {
    let (server, model) = serve(reply()).await;
    // Without `mid_conversation_system_messages`, a later system message
    // becomes the system prompt.
    let request = ChatRequest::new(vec![Message::human("h"), Message::system("late"), ai("a")]);
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(body["system"], "late");
    assert_eq!(
        body["messages"],
        json!([{"role": "user", "content": [{"type": "text", "text": "h"}]},
               {"role": "assistant", "content": [{"type": "text", "text": "a"}]}])
    );
    // A second one cannot be, as in LangChain.
    let request = ChatRequest::new(vec![
        Message::system("lead"),
        Message::human("h"),
        Message::system("late"),
    ]);
    let error = model.generate(&request).await.unwrap_err();
    assert!(error.to_string().contains("Received multiple non-consecutive system messages."));

    // With it, a system message after a user turn stays where it is.
    let model = profiled(model, json!({"mid_conversation_system_messages": true}));
    let request = ChatRequest::new(vec![
        Message::system("lead"),
        Message::human("h"),
        Message::system("late"),
        ai("a"),
        Message::human("h2"),
        Message::system("last"),
    ]);
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(body["system"], "lead");
    assert_eq!(
        body["messages"],
        json!([{"role": "user", "content": [{"type": "text", "text": "h"}]},
               {"role": "system", "content": [{"type": "text", "text": "late"}]},
               {"role": "assistant", "content": [{"type": "text", "text": "a"}]},
               {"role": "user", "content": [{"type": "text", "text": "h2"}]},
               {"role": "system", "content": [{"type": "text", "text": "last"}]}])
    );

    // After an assistant turn it is hoisted even then.
    let request = ChatRequest::new(vec![Message::human("h"), ai("a"), Message::system("late")]);
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(body["system"], "late");
    assert_eq!(body["messages"].as_array().unwrap().len(), 2);

    // One waiting before a user turn is hoisted too.
    let request =
        ChatRequest::new(vec![Message::human("h"), Message::system("late"), Message::human("h2")]);
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(body["system"], "late");
    assert!(body["messages"].as_array().unwrap().iter().all(|m| m["role"] == "user"));
}

#[tokio::test]
async fn system_blocks_are_narrowed_to_what_anthropic_takes() {
    let (server, model) = serve(reply()).await;
    let model = profiled(model, json!({"mid_conversation_system_messages": true}));
    let addition = json!({"type": "tool_addition", "tool": {"name": "t"}});
    let system = |extra: Value| {
        Message::system_blocks(vec![
            ContentBlock::text("rules"),
            ContentBlock::NonStandard { id: None, index: None, value: extra },
            ContentBlock::NonStandard {
                id: None,
                index: None,
                value: json!({"type": "image", "x": 1}),
            },
        ])
    };
    let request = ChatRequest::new(vec![Message::human("h"), system(addition.clone()), ai("a")]);
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    // In place, tool changes stay; unknown blocks are dropped.
    assert_eq!(
        body["messages"][1],
        json!({"role": "system", "content": [
        {"type": "text", "text": "rules"}, addition]})
    );
    // Hoisted, tool changes are dropped too.
    let request = ChatRequest::new(vec![Message::human("h"), ai("a"), system(addition.clone())]);
    model.generate(&request).await.unwrap();
    assert_eq!(sent(&server).await["system"], json!([{"type": "text", "text": "rules"}]));
}

#[tokio::test]
async fn an_empty_system_prompt_gets_no_cache_breakpoint() {
    let (server, model) = serve(reply()).await;
    let cache = json!({"type": "ephemeral"});
    let mut request = ChatRequest::new(vec![Message::system(""), Message::human("h")]);
    request.provider_options.insert("anthropic".into(), json!({"cache_control": cache}));
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(body["system"], "");
    assert_eq!(body["cache_control"], cache);
}

#[tokio::test]
async fn effort_turns_on_adaptive_thinking_for_models_with_xhigh() {
    let (server, model) = serve(reply()).await;
    let request = ChatRequest::new(vec![Message::human("h")]);
    let levels = json!({"reasoning_effort_levels": ["low", "medium", "high", "xhigh", "max"]});

    let model = model.with_effort(Effort::High);
    model.generate(&request).await.unwrap();
    assert!(sent(&server).await.get("thinking").is_none());

    let adaptive = profiled(model.clone(), levels.clone());
    adaptive.generate(&request).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(body["thinking"], json!({"type": "adaptive", "display": "summarized"}));
    assert_eq!(body["output_config"], json!({"effort": "high"}));

    // An explicit `thinking` wins.
    let explicit = profiled(model, levels).with_thinking(Thinking::Adaptive { display: None });
    explicit.unwrap().generate(&request).await.unwrap();
    assert_eq!(sent(&server).await["thinking"], json!({"type": "adaptive"}));
}

#[tokio::test]
async fn sends_the_thinking_setting() {
    let (server, model) = serve(reply()).await;
    let request = ChatRequest::new(vec![Message::human("h")]);
    let budget = model.clone().with_thinking(Thinking::Enabled { budget_tokens: 2048 }).unwrap();
    budget.generate(&request).await.unwrap();
    assert_eq!(sent(&server).await["thinking"], json!({"type": "enabled", "budget_tokens": 2048}));

    let updates = Thinking::Adaptive { display: Some(ThinkingDisplay::Updates) };
    model.clone().with_thinking(updates).unwrap().generate(&request).await.unwrap();
    let received = server.received_requests().await.unwrap();
    let last = received.last().unwrap();
    assert_eq!(
        last.body_json::<Value>().unwrap()["thinking"],
        json!({"type": "adaptive", "display": "updates"})
    );
    assert_eq!(
        last.headers.get("anthropic-beta").unwrap().to_str().unwrap(),
        "thinking-display-updates-2026-08-18"
    );
}

#[tokio::test]
async fn rejects_thinking_the_model_does_not_take() {
    let server = MockServer::start().await;
    let config = || HttpConfig::new(server.uri());
    let request = ChatRequest::new(vec![Message::human("h")]);
    let cases = [
        ("claude-sonnet-5-5", Thinking::Disabled, None, "is not supported for claude-sonnet-5-5"),
        ("claude-opus-5", Thinking::Enabled { budget_tokens: 1 }, None, "use adaptive thinking"),
        ("claude-opus-5", Thinking::Disabled, Some(Effort::Max), "`output_config.effort='max'`"),
    ];
    for (name, thinking, effort, expected) in cases {
        let mut model = ChatAnthropic::with_config(name, &"k".into(), config())
            .unwrap()
            .with_thinking(thinking)
            .unwrap();
        if let Some(effort) = effort {
            model = model.with_effort(effort);
        }
        let error = model.generate(&request).await.unwrap_err();
        assert!(error.to_string().contains(expected), "{error}");
    }
    // Opus 5 may turn thinking off at high effort.
    let model = ChatAnthropic::with_config("claude-opus-5", &"k".into(), config())
        .unwrap()
        .with_thinking(Thinking::Disabled)
        .unwrap()
        .with_effort(Effort::High);
    let result = model.generate(&request).await;
    assert!(!matches!(result, Err(Error::InvalidInput(_))));
    assert_eq!(server.received_requests().await.unwrap().len(), 1);
}

/// LangChain's `_assert_valid_model_configuration` checks the resolved
/// `output_config.effort`: the model's `output_config` and the call's count,
/// not only the model's effort.
#[tokio::test]
async fn rejects_disabled_thinking_at_a_strong_effort_from_output_config() {
    let server = MockServer::start().await;
    let model = || {
        ChatAnthropic::with_config("claude-opus-5", &"k".into(), HttpConfig::new(server.uri()))
            .unwrap()
            .with_thinking(Thinking::Disabled)
            .unwrap()
    };
    let request = ChatRequest::new(vec![Message::human("h")]);
    let mut config = serde_json::Map::new();
    config.insert("effort".into(), json!("xhigh"));
    let error =
        model().with_output_config(config).generate(&request).await.unwrap_err().to_string();
    assert!(error.contains("`output_config.effort='xhigh'`"), "{error}");

    // The call's `output_config` wins over the model's effort.
    let mut call = request.clone();
    call.provider_options.insert("anthropic".into(), json!({"output_config": {"effort": "max"}}));
    let error = model().with_effort(Effort::High).generate(&call).await.unwrap_err().to_string();
    assert!(error.contains("`output_config.effort='max'`"), "{error}");
    let mut call = request.clone();
    call.provider_options.insert("anthropic".into(), json!({"output_config": {"effort": "low"}}));
    let result = model().with_effort(Effort::Max).generate(&call).await;
    assert!(!matches!(result, Err(Error::InvalidInput(_))), "{result:?}");
    assert_eq!(server.received_requests().await.unwrap().len(), 1);
}

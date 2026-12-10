//! Response metadata, logprobs, reasoning and usage details, as
//! LangChain's `ChatOpenAI` reports them.

#![allow(clippy::unwrap_used)]

use futures::StreamExt;
use langchain_core::language_models::collect_stream;
use langchain_core::messages::{AiMessageChunk, ChunkPosition, ContentDelta, MessageAccumulator};
use langchain_core::*;
use langchain_openai::{ChatOpenAi, Compatibility, HttpConfig};
use serde_json::{Value, json};
use wiremock::matchers::path;
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn serve(response: ResponseTemplate, compat: Compatibility) -> (MockServer, ChatOpenAi) {
    let server = MockServer::start().await;
    Mock::given(path("/chat/completions")).respond_with(response).mount(&server).await;
    let config = HttpConfig::new(server.uri());
    let model = ChatOpenAi::compatible("m", &"k".into(), config, compat).unwrap();
    (server, model)
}

fn sse(events: &[Value]) -> ResponseTemplate {
    let mut body: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
    body.push_str("data: [DONE]\n\n");
    ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")
}

fn request() -> ChatRequest {
    ChatRequest::new(vec![Message::human("h")])
}

#[tokio::test]
async fn complete_replies_carry_response_metadata_and_usage_details() {
    let logprobs = json!({"content": [{"token": "Hi", "logprob": -0.1, "bytes": [72, 105],
                                         "top_logprobs": []}], "refusal": null});
    let usage = json!({
        "prompt_tokens": 20, "completion_tokens": 30, "total_tokens": 50,
        "prompt_tokens_details": {"cached_tokens": 8, "audio_tokens": 2},
        "completion_tokens_details": {"reasoning_tokens": 12, "audio_tokens": 0}
    });
    let body = json!({
        "id": "chatcmpl-1", "model": "gpt-4o-search-preview", "system_fingerprint": "fp_1",
        "service_tier": "default",
        "choices": [{"index": 0, "finish_reason": "stop", "logprobs": logprobs,
            "message": {"role": "assistant", "content": "Hi, see the docs.", "annotations": [
                {"type": "url_citation", "url_citation": {
                    "url": "https://docs.test/a", "title": "A", "start_index": 9, "end_index": 17}},
                {"type": "file_citation", "file_id": "f"}
            ]}}],
        "usage": usage
    });
    let (_server, model) =
        serve(ResponseTemplate::new(200).set_body_json(body), Compatibility::openai()).await;
    let reply = model.generate(&request()).await.unwrap();

    let expected = json!({
        "token_usage": usage, "model_provider": "openai", "model_name": "gpt-4o-search-preview",
        "system_fingerprint": "fp_1", "id": "chatcmpl-1", "service_tier": "default",
        "finish_reason": "stop", "logprobs": logprobs, "normalized_finish_reason": "stop",
    });
    assert_eq!(Value::Object(reply.response_metadata.clone()), expected);

    // `_convert_dict_to_message` does not read Chat Completions annotations.
    assert_eq!(reply.content, vec![ContentBlock::text("Hi, see the docs.")]);

    let usage = reply.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens, usage.total_tokens), (20, 30, 50));
    assert_eq!(usage.input_token_details.cache_read, Some(8));
    assert_eq!(usage.input_token_details.audio, Some(2));
    assert_eq!(usage.output_token_details.reasoning, Some(12));
    assert_eq!(usage.output_token_details.audio, Some(0));
    assert_eq!(
        serde_json::to_value(&usage).unwrap(),
        json!({"input_tokens": 20, "output_tokens": 30, "total_tokens": 50,
               "input_token_details": {"audio": 2, "cache_read": 8},
               "output_token_details": {"audio": 0, "reasoning": 12}})
    );
}

#[tokio::test]
async fn flex_and_priority_tiers_split_the_counts_like_python() {
    let body = json!({
        "id": "r", "model": "o4-mini", "service_tier": "flex",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"content": "x"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 7,
                  "prompt_tokens_details": {"cached_tokens": 4},
                  "completion_tokens_details": {"reasoning_tokens": 5}}
    });
    let (_server, model) =
        serve(ResponseTemplate::new(200).set_body_json(body), Compatibility::openai()).await;
    let usage = model.generate(&request()).await.unwrap().usage.unwrap();
    assert_eq!(usage.total_tokens, 17);
    let input = serde_json::to_value(&usage.input_token_details).unwrap();
    assert_eq!(input, json!({"flex_cache_read": 4, "flex": 6}));
    let output = serde_json::to_value(&usage.output_token_details).unwrap();
    assert_eq!(output, json!({"flex_reasoning": 5, "flex": 2}));
}

#[tokio::test]
async fn refusals_go_into_additional_kwargs() {
    let body = json!({"id": "r", "model": "m", "choices": [{"index": 0, "finish_reason": "stop",
        "message": {"content": null, "refusal": "I can't."}}]});
    let (_server, model) =
        serve(ResponseTemplate::new(200).set_body_json(body), Compatibility::openai()).await;
    let reply = model.generate(&request()).await.unwrap();
    assert_eq!(reply.additional_kwargs["refusal"], "I can't.");
    // The content stays empty.
    assert!(reply.content.is_empty());
    assert_eq!(reply.stop_reason, Some(StopReason::Refusal));
    assert_eq!(reply.response_metadata["normalized_finish_reason"], "refusal");
}

#[tokio::test]
async fn usage_keeps_cache_writes_and_reported_totals() {
    let body = json!({"id": "r", "model": "m", "choices": [{"index": 0, "finish_reason": "stop",
        "message": {"content": "x"}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 7, "total_tokens": 0,
                  "prompt_tokens_details": {"cached_tokens": 4, "cache_write_tokens": 3}}});
    let (_server, model) =
        serve(ResponseTemplate::new(200).set_body_json(body.clone()), Compatibility::openai())
            .await;
    let usage = model.generate(&request()).await.unwrap().usage.unwrap();
    // `total_tokens` is taken as reported, even 0.
    assert_eq!(usage.total_tokens, 0);
    assert_eq!(usage.input_token_details.cache_read, Some(4));
    assert_eq!(usage.input_token_details.cache_creation, Some(3));

    let mut body = body;
    body["service_tier"] = json!("priority");
    let (_server, model) =
        serve(ResponseTemplate::new(200).set_body_json(body), Compatibility::openai()).await;
    let usage = model.generate(&request()).await.unwrap().usage.unwrap();
    assert_eq!(
        serde_json::to_value(&usage.input_token_details).unwrap(),
        json!({"priority_cache_read": 4, "priority_cache_creation": 3, "priority": 6})
    );
}

#[tokio::test]
async fn normalized_finish_reasons_follow_chat_finish_reason_fields() {
    // A forced tool call ends with `stop`; it is still a tool call.
    let body = json!({"id": "r", "model": "m", "choices": [{"index": 0, "finish_reason": "stop",
        "message": {"content": null, "tool_calls": [{"id": "c", "type": "function",
            "function": {"name": "f", "arguments": "{}"}}]}}]});
    let (_server, model) =
        serve(ResponseTemplate::new(200).set_body_json(body), Compatibility::openai()).await;
    let reply = model.generate(&request()).await.unwrap();
    assert_eq!(reply.response_metadata["normalized_finish_reason"], "tool_call");

    for (finish, normalized) in
        [("length", "length"), ("content_filter", "content_filter"), ("odd", "other")]
    {
        let body = json!({"id": "r", "model": "m", "choices": [{"index": 0,
            "finish_reason": finish, "message": {"content": "x"}}]});
        let (_server, model) =
            serve(ResponseTemplate::new(200).set_body_json(body), Compatibility::openai()).await;
        let reply = model.generate(&request()).await.unwrap();
        assert_eq!(reply.response_metadata["normalized_finish_reason"], normalized);
    }

    // Streamed: a refusal delta seen earlier makes the final `stop` a refusal,
    // and neither the refusal nor annotations are kept, as in LangChain.
    let events = [
        chunk(json!({"role": "assistant", "content": "", "refusal": "No."}), None, Value::Null),
        chunk(json!({"annotations": [{"type": "url_citation"}]}), None, Value::Null),
        chunk(json!({}), Some("stop"), Value::Null),
    ];
    let (_server, model) = serve(sse(&events), Compatibility::openai()).await;
    let reply = collect_stream(model.stream(&request()).await.unwrap()).await.unwrap();
    assert_eq!(reply.response_metadata["normalized_finish_reason"], "refusal");
    assert_eq!(reply.stop_reason, Some(StopReason::Refusal));
    assert!(reply.content.is_empty());
    assert!(!reply.additional_kwargs.contains_key("refusal"));

    // Streamed tool calls with a final `stop`.
    let events = [
        chunk(
            json!({"tool_calls": [{"index": 0, "id": "c", "function":
            {"name": "f", "arguments": "{}"}}]}),
            None,
            Value::Null,
        ),
        chunk(json!({}), Some("stop"), Value::Null),
    ];
    let (_server, model) = serve(sse(&events), Compatibility::openai()).await;
    let reply = collect_stream(model.stream(&request()).await.unwrap()).await.unwrap();
    assert_eq!(reply.response_metadata["normalized_finish_reason"], "tool_call");
}

fn chunk(delta: Value, finish: Option<&str>, logprobs: Value) -> Value {
    json!({"id": "r", "model": "m-1", "system_fingerprint": "fp",
           "choices": [{"index": 0, "delta": delta, "finish_reason": finish, "logprobs": logprobs}]})
}

#[tokio::test]
async fn streamed_metadata_merges_like_python() {
    let lp = |token: &str| json!({"content": [{"token": token, "logprob": -1.0}]});
    let events = [
        chunk(json!({"role": "assistant", "content": "Hel"}), None, lp("Hel")),
        chunk(json!({"content": "lo"}), None, lp("lo")),
        chunk(json!({}), Some("stop"), Value::Null),
        json!({"id": "r", "model": "m-1", "choices": [], "usage":
            {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5,
             "completion_tokens_details": {"reasoning_tokens": 1}}}),
    ];
    let (_server, model) = serve(sse(&events), Compatibility::openai()).await;
    let chunks: Vec<AiMessageChunk> =
        model.stream(&request()).await.unwrap().map(Result::unwrap).collect().await;
    assert_eq!(chunks.last().unwrap().chunk_position, Some(ChunkPosition::Last));
    assert!(chunks[..chunks.len() - 1].iter().all(|c| c.chunk_position.is_none()));
    let mut acc = MessageAccumulator::default();
    for chunk in chunks {
        acc.push(chunk).unwrap();
    }
    let reply = acc.finish();
    assert_eq!(reply.text(), "Hello");
    // `model_provider` is sent with every chunk and kept once; the rest once.
    assert_eq!(
        Value::Object(reply.response_metadata),
        json!({"model_provider": "openai", "finish_reason": "stop", "model_name": "m-1",
               "system_fingerprint": "fp", "normalized_finish_reason": "stop",
               "logprobs": {"content": [{"token": "Hel", "logprob": -1.0},
                                        {"token": "lo", "logprob": -1.0}]}})
    );
    assert_eq!(reply.usage.unwrap().output_token_details.reasoning, Some(1));
}

fn reasoning_compat() -> Compatibility {
    Compatibility {
        provider: "deepseek",
        reasoning_field: Some("reasoning_content"),
        echo_reasoning: true,
        ..Compatibility::openai()
    }
}

#[tokio::test]
async fn reasoning_fields_become_reasoning_blocks_and_stream_as_deltas() {
    let events = [
        json!({"id": "r", "model": "m", "choices": [{"index": 0,
            "delta": {"reasoning_content": "Think"}, "finish_reason": null}]}),
        json!({"id": "r", "model": "m", "choices": [{"index": 0,
            "delta": {"reasoning_content": "ing."}, "finish_reason": null}]}),
        json!({"id": "r", "model": "m", "choices": [{"index": 0,
            "delta": {"content": "4"}, "finish_reason": "stop"}]}),
    ];
    let (_server, model) = serve(sse(&events), reasoning_compat()).await;
    let chunks: Vec<AiMessageChunk> =
        model.stream(&request()).await.unwrap().map(Result::unwrap).collect().await;
    let deltas: Vec<&ContentDelta> = chunks.iter().flat_map(|c| &c.deltas).collect();
    assert!(matches!(deltas[0], ContentDelta::Reasoning { index: 0, reasoning, .. }
        if reasoning == "Think"));
    let reply = collect_stream(model.stream(&request()).await.unwrap()).await.unwrap();
    assert_eq!(reply.content[0], ContentBlock::reasoning("Thinking."));
    assert_eq!(reply.text(), "4");
    assert_eq!(reply.response_metadata["model_provider"], "deepseek");

    // The reasoning goes back to the same provider.
    let body = json!({"id": "r", "model": "m", "choices": [{"index": 0, "finish_reason": "stop",
        "message": {"content": "ok", "reasoning_content": "Because."}}]});
    let (server, model) =
        serve(ResponseTemplate::new(200).set_body_json(body), reasoning_compat()).await;
    let first = model.generate(&request()).await.unwrap();
    assert_eq!(first.content[0], ContentBlock::reasoning("Because."));
    let history = vec![Message::human("h"), Message::Ai(first), Message::human("again")];
    let _ = model.generate(&ChatRequest::new(history)).await.unwrap();
    let sent: Value = server.received_requests().await.unwrap()[1].body_json().unwrap();
    assert_eq!(sent["messages"][1]["reasoning_content"], "Because.");
}

#[tokio::test]
async fn refusals_go_back_as_refusal_parts() {
    let reply = json!({"id": "r", "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                     "finish_reason": "stop"}]});
    let (server, model) =
        serve(ResponseTemplate::new(200).set_body_json(reply), Compatibility::openai()).await;
    let history = |content: Vec<ContentBlock>| {
        ChatRequest::new(vec![
            Message::human("h"),
            Message::Ai(AiMessage { content, ..AiMessage::default() }),
            Message::human("again"),
        ])
    };
    let refusal = |text: &str| ContentBlock::Refusal(messages::RefusalContent::new(text));
    model
        .generate(&history(vec![ContentBlock::text("a"), refusal("no"), refusal("")]))
        .await
        .unwrap();
    model.generate(&history(vec![refusal("")])).await.unwrap();
    let bodies: Vec<Value> =
        server.received_requests().await.unwrap().iter().map(|r| r.body_json().unwrap()).collect();
    assert_eq!(
        bodies[0]["messages"][1]["content"],
        json!([{"type": "text", "text": "a"}, {"type": "refusal", "refusal": "no"}])
    );
    // A refusal without text has nothing to send.
    assert_eq!(bodies[1]["messages"][1]["content"], json!(""));
}

#[tokio::test]
async fn cumulative_stream_usage_is_sent_as_increments() {
    let usage = |input: u64, output: u64| {
        json!({"prompt_tokens": input, "completion_tokens": output,
               "total_tokens": input + output})
    };
    let mut first = chunk(json!({"role": "assistant", "content": "a"}), None, Value::Null);
    first["usage"] = usage(3, 1);
    let mut last = chunk(json!({"content": "b"}), Some("stop"), Value::Null);
    last["usage"] = usage(3, 2);
    let events = [first, last];
    let compat = Compatibility { cumulative_stream_usage: true, ..Compatibility::openai() };
    let (_server, model) = serve(sse(&events), compat).await;
    let reply = collect_stream(model.stream(&request()).await.unwrap()).await.unwrap();
    let usage = reply.usage.unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens, usage.total_tokens), (3, 2, 5));
}

#[tokio::test]
async fn any_tool_choice_is_sent_as_required() {
    let reply = json!({"id": "r", "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                     "finish_reason": "stop"}]});
    let (server, model) =
        serve(ResponseTemplate::new(200).set_body_json(reply), Compatibility::openai()).await;
    let tool = tools::ToolDefinition {
        name: "t".into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    };
    for choice in [language_models::ToolChoice::Any, language_models::ToolChoice::Required] {
        let request = request().with_tools(vec![tool.clone()]).with_tool_choice(choice);
        model.generate(&request).await.unwrap();
    }
    // `BaseChatOpenAI.bind_tools` maps `"any"` to `"required"`.
    for request in server.received_requests().await.unwrap() {
        assert_eq!(request.body_json::<Value>().unwrap()["tool_choice"], "required");
    }
}

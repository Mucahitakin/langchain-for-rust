//! Helpers shared by the integration tests: a local server that answers in
//! the Chat Completions format, and checks every integration runs.

#![allow(dead_code, clippy::unwrap_used)]

use futures::StreamExt;
use langchain_core::language_models::collect_stream;
use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

/// A fake key, which must never show up in errors.
pub const KEY: &str = "sk-community-test-secret-0123";

/// Starts a server that answers `POST {route}` with `response`, only when the
/// request carries [`KEY`] as a bearer token (or when `key` is `None`).
pub async fn serve(route: &str, key: Option<&str>, response: ResponseTemplate) -> MockServer {
    let server = MockServer::start().await;
    let mock = Mock::given(method("POST")).and(path(route));
    let mock = match key {
        Some(key) => mock.and(header("authorization", format!("Bearer {key}").as_str())),
        None => mock,
    };
    mock.respond_with(response).mount(&server).await;
    server
}

/// Body of the `n`th request the server received.
pub async fn sent(server: &MockServer, n: usize) -> Value {
    server.received_requests().await.unwrap()[n].body_json().unwrap()
}

/// A complete reply with `message` and some usage.
pub fn completion(message: Value, finish: &str) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(completion_json(message, finish))
}

/// The JSON of [`completion`].
pub fn completion_json(message: Value, finish: &str) -> Value {
    json!({
        "id": "r1", "object": "chat.completion", "model": "served-model",
        "choices": [{"index": 0, "finish_reason": finish, "message": message}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    })
}

/// A text reply.
pub fn text_reply(text: &str) -> ResponseTemplate {
    completion(json!({"role": "assistant", "content": text}), "stop")
}

/// A reply that calls the [`tool`] with `{"city": "Oslo"}`.
pub fn tool_reply() -> ResponseTemplate {
    completion(
        json!({"role": "assistant", "content": null, "tool_calls": [{
            "id": "call_0", "type": "function",
            "function": {"name": "weather", "arguments": "{\"city\":\"Oslo\"}"}}]}),
        "tool_calls",
    )
}

/// A server-sent event stream of `events`, ending with `[DONE]`.
pub fn sse(events: &[Value]) -> ResponseTemplate {
    let mut body: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
    body.push_str("data: [DONE]\n\n");
    ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")
}

/// One stream chunk.
pub fn delta(delta: Value, finish: Option<&str>) -> Value {
    json!({"id": "r", "object": "chat.completion.chunk", "model": "served-model",
           "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
}

/// A streamed text reply, "Hello world", with usage in the last chunk.
pub fn text_stream() -> ResponseTemplate {
    let mut last = delta(json!({}), Some("stop"));
    last["usage"] = json!({"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5});
    sse(&[
        delta(json!({"role": "assistant", "content": "Hello"}), None),
        delta(json!({"content": " world"}), None),
        last,
    ])
}

/// A tool to offer.
pub fn tool() -> ToolDefinition {
    ToolDefinition {
        name: "weather".into(),
        description: "Weather in a city".into(),
        parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
    }
}

/// A one-message request.
pub fn ask(text: &str) -> ChatRequest {
    ChatRequest::new(vec![Message::human(text)])
}

/// Checks a plain reply against [`text_reply`] and returns the request body.
pub async fn check_reply(model: &dyn ChatModel, server: &MockServer, n: usize) -> Value {
    let reply = model.generate(&ask("Hi").with_max_tokens(64)).await.unwrap();
    assert_eq!(reply.text(), "Hi there");
    assert_eq!(reply.stop_reason, Some(StopReason::EndTurn));
    assert_eq!(reply.model.as_deref(), Some("served-model"));
    assert_eq!(reply.usage.unwrap().total(), 15);
    let body = sent(server, n).await;
    assert_eq!(body["model"], model.model_name());
    assert_eq!(body["messages"], json!([{"role": "user", "content": "Hi"}]));
    body
}

/// Checks a streamed reply against [`text_stream`] and returns the request body.
pub async fn check_stream(model: &dyn ChatModel, server: &MockServer, n: usize) -> Value {
    let stream = model.stream(&ask("Hi")).await.unwrap();
    let reply = collect_stream(stream).await.unwrap();
    assert_eq!(reply.text(), "Hello world");
    assert_eq!(reply.stop_reason, Some(StopReason::EndTurn));
    assert_eq!(reply.usage.unwrap().total(), 5);
    let body = sent(server, n).await;
    assert_eq!(body["stream"], true);
    body
}

/// Checks a tool call against [`tool_reply`], then sends the result back and
/// returns the body of that second request.
pub async fn check_tool_call(model: &dyn ChatModel, server: &MockServer) -> Value {
    let request = ask("Weather in Oslo?").with_tools(vec![tool()]);
    let reply = model.generate(&request).await.unwrap();
    assert_eq!(reply.stop_reason, Some(StopReason::ToolUse));
    let call = reply.tool_calls().next().unwrap().clone();
    assert_eq!((call.id.as_str(), call.name.as_str()), ("call_0", "weather"));
    assert_eq!(call.args, json!({"city": "Oslo"}));
    let first = sent(server, 0).await;
    assert_eq!(first["tools"][0]["function"]["name"], "weather");

    let followup = ChatRequest::new(vec![
        Message::human("Weather in Oslo?"),
        Message::Ai(reply),
        Message::Tool(ToolMessage {
            tool_call_id: call.id,
            name: call.name,
            content: "sunny".into(),
            ..ToolMessage::default()
        }),
    ])
    .with_tools(vec![tool()]);
    model.generate(&followup).await.unwrap();
    let body = sent(server, 1).await;
    assert_eq!(body["messages"][1]["tool_calls"][0]["id"], "call_0");
    assert_eq!(body["messages"][2]["role"], "tool");
    assert_eq!(body["messages"][2]["tool_call_id"], "call_0");
    body
}

/// A 401 reply that quotes the key back, as some servers do.
pub fn unauthorized() -> ResponseTemplate {
    ResponseTemplate::new(401).set_body_json(json!({
        "error": {"message": format!("Invalid API key: {KEY}"), "type": "invalid_request_error"}
    }))
}

/// Checks that a failed request names `provider` and hides [`KEY`], both
/// complete and streamed.
pub async fn check_error_hides_key(model: &dyn ChatModel, provider: &str) {
    let error = model.generate(&ask("Hi")).await.unwrap_err();
    assert!(
        matches!(&error, Error::Provider { provider: p, status: Some(401), .. } if p == provider),
        "{error:?}"
    );
    let shown = format!("{error} {error:?}");
    assert!(!shown.contains(KEY), "{shown}");

    let error = match model.stream(&ask("Hi")).await {
        Err(error) => error,
        Ok(stream) => {
            let results: Vec<_> = stream.collect().await;
            results.into_iter().find_map(Result::err).unwrap()
        }
    };
    let shown = format!("{error} {error:?}");
    assert!(!shown.contains(KEY), "{shown}");
}

/// Checks that `embeddings` sends the texts to the server and reads the
/// vectors back in input order, though [`EmbeddingsReply`] shuffles them.
pub async fn check_embeddings(embeddings: &dyn Embeddings, server: &MockServer, model: &str) {
    let vectors = embeddings.embed_documents(&["a".into(), "bb".into()]).await.unwrap();
    assert_eq!(vectors, vec![vec![0.0, 1.0], vec![1.0, 2.0]]);
    assert_eq!(embeddings.embed_query("ccc").await.unwrap(), vec![0.0, 3.0]);
    let body = sent(server, 0).await;
    assert_eq!(body["model"], model);
    assert_eq!(body["input"], json!(["a", "bb"]));
}

/// Answers an embeddings request with `[index, length]` for each input, in
/// reverse order.
pub struct EmbeddingsReply;

impl Respond for EmbeddingsReply {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        let body: Value = request.body_json().unwrap();
        let data: Vec<Value> = body["input"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .rev()
            .map(|(index, text)| {
                let length = text.as_str().unwrap().len();
                json!({"object": "embedding", "index": index, "embedding": [index, length]})
            })
            .collect();
        ResponseTemplate::new(200).set_body_json(json!({"object": "list", "data": data}))
    }
}

/// Starts a server that answers `POST {route}` with [`EmbeddingsReply`].
pub async fn serve_embeddings(route: &str, key: Option<&str>) -> MockServer {
    let server = MockServer::start().await;
    let mock = Mock::given(method("POST")).and(path(route));
    let mock = match key {
        Some(key) => mock.and(header("authorization", format!("Bearer {key}").as_str())),
        None => mock,
    };
    mock.respond_with(EmbeddingsReply).mount(&server).await;
    server
}

/// A reply that suits every structured output method for the schema
/// [`schema_a`]: `{"a": 1}` as text and as a call of the tool `A`.
pub fn structured_reply() -> ResponseTemplate {
    completion(
        json!({"role": "assistant", "content": "{\"a\": 1}", "tool_calls": [{
            "id": "call_0", "type": "function",
            "function": {"name": "A", "arguments": "{\"a\": 1}"}}]}),
        "stop",
    )
}

/// A dictionary schema titled `A`.
pub fn schema_a() -> Value {
    json!({"title": "A", "type": "object", "properties": {"a": {"type": "integer"}}})
}

/// Runs `with_structured_output(schema_a, method=..., strict=...)` on
/// `model`, whose server answers with [`structured_reply`], and returns the
/// parsed value with the body of the request it sent (the server's last).
pub async fn structured_call(
    model: std::sync::Arc<dyn ChatModel>,
    server: &MockServer,
    method: Option<langchain_core::language_models::StructuredOutputMethod>,
    strict: Option<bool>,
) -> Result<(Value, Value)> {
    use langchain_core::language_models::{
        StructuredOutputOptions, StructuredSchema, with_structured_output,
    };
    use langchain_core::runnables::Runnable;
    let options = StructuredOutputOptions { method, strict };
    let structured = with_structured_output::<Value>(
        model,
        StructuredSchema::from_value(schema_a()).unwrap(),
        options,
    )?;
    let parsed = structured.invoke(vec![Message::human("Hi")]).await?;
    let requests = server.received_requests().await.unwrap();
    let body = requests.last().unwrap().body_json().unwrap();
    Ok((parsed.unwrap_or(Value::Null), body))
}

/// The typed schema `A` of [`structured_call_typed`], Python's Pydantic class.
#[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
pub struct A {
    /// The answer.
    pub a: i64,
}

/// [`structured_call`] with the typed schema [`A`].
pub async fn structured_call_typed(
    model: std::sync::Arc<dyn ChatModel>,
    server: &MockServer,
    method: Option<langchain_core::language_models::StructuredOutputMethod>,
    strict: Option<bool>,
) -> Result<Value> {
    structured_call_type::<A>(model, server, method, strict).await
}

/// [`structured_call`] with the typed schema `T`, named `A`.
pub async fn structured_call_type<T: schemars::JsonSchema>(
    model: std::sync::Arc<dyn ChatModel>,
    server: &MockServer,
    method: Option<langchain_core::language_models::StructuredOutputMethod>,
    strict: Option<bool>,
) -> Result<Value> {
    use langchain_core::language_models::{
        StructuredOutputOptions, StructuredSchema, with_structured_output,
    };
    use langchain_core::runnables::Runnable;
    let options = StructuredOutputOptions { method, strict };
    let structured =
        with_structured_output::<Value>(model, StructuredSchema::of::<T>("A").unwrap(), options)?;
    structured.invoke(vec![Message::human("Hi")]).await?;
    let requests = server.received_requests().await.unwrap();
    Ok(requests.last().unwrap().body_json().unwrap())
}

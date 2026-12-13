//! `llm_string` against what `_get_llm_string` of `ChatAnthropic` and
//! `ChatAnthropicVertex` gives.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::time::Duration;

use langchain_anthropic::*;
use langchain_core::language_models::ToolChoice;
use langchain_core::tools::ToolDefinition;
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use langchain_http::StaticToken;
use serde_json::{Map, Value, json};

fn model(name: &str) -> ChatAnthropic {
    ChatAnthropic::new(name, &SecretString::new("k")).unwrap()
}

fn string(model: &ChatAnthropic, call: &ChatRequest) -> String {
    model.llm_string(call, &ChatRequest::default()).unwrap()
}

fn options(value: Value) -> Map<String, Value> {
    Map::from_iter([(PROVIDER.to_owned(), value)])
}

fn weather() -> ToolDefinition {
    ToolDefinition {
        name: "get_weather".into(),
        description: "Weather.".into(),
        parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
    }
}

const HEAD: &str = concat!(
    r#"{"id": ["langchain", "chat_models", "anthropic", "ChatAnthropic"], "kwargs": "#,
    r#"{"anthropic_api_key": {"id": ["ANTHROPIC_API_KEY"], "lc": 1, "type": "secret"}, "#,
    r#""anthropic_api_url": "https://api.anthropic.com", "#,
);

/// The default configuration of `claude-sonnet-5`.
fn default_json() -> String {
    format!(
        "{HEAD}{}",
        concat!(
            r#""max_retries": 2, "max_tokens": 128000, "model": "claude-sonnet-5", "#,
            r#""stream_usage": true}, "lc": 1, "name": "ChatAnthropic", "type": "constructor"}---"#,
        )
    )
}

#[test]
fn default_configuration() {
    let model = model("claude-sonnet-5");
    assert_eq!(
        string(&model, &ChatRequest::default()),
        format!("{}[('stop', None)]", default_json())
    );
    let call =
        ChatRequest::default().with_stop(["a", "b"]).with_temperature(0.7).with_max_tokens(9);
    assert_eq!(
        string(&model, &call),
        format!(
            "{}[('max_tokens', 9), ('stop', ['a', 'b']), ('temperature', 0.7)]",
            default_json()
        )
    );
}

/// `test_serdes` of LangChain's `TestAnthropicStandard`, whose `stop=[]`
/// is written as `"stop_sequences": []`.
#[test]
fn matches_the_python_snapshot() {
    let mut config = HttpConfig::new("https://api.anthropic.com");
    config.timeout = Duration::from_secs(60);
    let model =
        ChatAnthropic::with_config("claude-3-haiku-20240307", &SecretString::new("test"), config)
            .unwrap()
            .with_constructor_argument("stop_sequences", json!([]));
    let settings = ChatRequest::default().with_temperature(0.0).with_max_tokens(100);
    let string = model.llm_string(&ChatRequest::default(), &settings).unwrap();
    assert_eq!(
        string,
        format!(
            "{HEAD}{}",
            concat!(
                r#""default_request_timeout": 60.0, "max_retries": 2, "max_tokens": 100, "#,
                r#""model": "claude-3-haiku-20240307", "stop_sequences": [], "#,
                r#""stream_usage": true, "temperature": 0.0}, "#,
                r#""lc": 1, "name": "ChatAnthropic", "type": "constructor"}---[('stop', None)]"#,
            )
        )
    );
}

#[test]
fn constructor_arguments() {
    let mut config = HttpConfig::new("https://proxy.example.com");
    config.retry.max_retries = 0;
    config.timeout = Duration::from_millis(2500);
    let model = ChatAnthropic::with_config("claude-x", &SecretString::new("k"), config)
        .unwrap()
        .with_temperature(0.3)
        .with_top_k(5)
        .with_top_p(0.9)
        .with_effort(Effort::High)
        .with_thinking(Thinking::Adaptive { display: Some(ThinkingDisplay::Updates) })
        .unwrap()
        .with_beta("b1")
        .unwrap()
        .with_prompt_caching()
        .with_context_management(json!({"edits": [{"type": "x"}]}))
        .with_mcp_servers(vec![json!({"authorization_token": "hidden"})])
        .with_container(json!("c1"))
        .with_reuse_last_container()
        .with_inference_geo("us")
        .with_user_profile_id("u1")
        .with_output_config(Map::from_iter([("task_budget".to_owned(), json!({"n": 1}))]));
    let settings = ChatRequest {
        provider_options: options(json!({"container": "c2", "output_config": {"a": 1}})),
        ..ChatRequest::default().with_temperature(1.0).with_stop(["s"])
    };
    assert_eq!(
        model.llm_string(&ChatRequest::default(), &settings).unwrap(),
        concat!(
            r#"{"id": ["langchain", "chat_models", "anthropic", "ChatAnthropic"], "kwargs": "#,
            r#"{"anthropic_api_key": {"id": ["ANTHROPIC_API_KEY"], "lc": 1, "type": "secret"}, "#,
            r#""anthropic_api_url": "https://proxy.example.com", "betas": ["b1"], "#,
            r#""container": "c2", "context_management": {"edits": [{"type": "x"}]}, "#,
            r#""default_request_timeout": 2.5, "inference_geo": "us", "max_retries": 0, "#,
            r#""max_tokens": 4096, "mcp_servers": {"id": ["ANTHROPIC_MCP_SERVERS"], "lc": 1, "#,
            r#""type": "secret"}, "model": "claude-x", "#,
            r#""model_kwargs": {"cache_control": {"type": "ephemeral"}}, "#,
            r#""output_config": {"a": 1, "task_budget": {"n": 1}}, "reasoning_effort": "high", "#,
            r#""reuse_last_container": true, "stop_sequences": ["s"], "stream_usage": true, "#,
            r#""temperature": 1.0, "thinking": {"display": "updates", "type": "adaptive"}, "#,
            r#""top_k": 5, "top_p": 0.9, "user_profile_id": "u1"}, "lc": 1, "#,
            r#""name": "ChatAnthropic", "type": "constructor"}---[('stop', None)]"#,
        )
    );
}

#[test]
fn tools_and_tool_choice() {
    let model = model("claude-sonnet-5");
    let mut call = ChatRequest::default()
        .with_tools(vec![weather()])
        .with_tool_choice(ToolChoice::Any)
        .with_strict(true)
        .with_parallel_tool_calls(false);
    call.tool_extras.insert(
        "get_weather".into(),
        Map::from_iter([
            ("defer_loading".to_owned(), json!(true)),
            ("ignored".to_owned(), json!(1)),
        ]),
    );
    call.provider_options =
        options(json!({"server_tools": [{"type": "web_search_20250305", "name": "web_search"}]}));
    assert_eq!(
        string(&model, &call),
        format!(
            "{}{}",
            default_json(),
            concat!(
                "[('stop', None), ('tool_choice', {'type': 'any', ",
                "'disable_parallel_tool_use': True}), ('tools', [{'name': 'get_weather', ",
                "'input_schema': {'type': 'object', 'properties': {'city': {'type': 'string'}}, ",
                "'required': ['city'], 'additionalProperties': False}, ",
                "'description': 'Weather.', 'strict': True, 'defer_loading': True}, ",
                "{'type': 'web_search_20250305', 'name': 'web_search'}])]",
            )
        )
    );
    // Thinking drops a forced choice when the tools are bound.
    let thinking = model.with_thinking(Thinking::Enabled { budget_tokens: 1024 }).unwrap();
    let call = ChatRequest::default()
        .with_tools(vec![weather()])
        .with_tool_choice(ToolChoice::Tool("get_weather".into()));
    assert!(string(&thinking, &call).contains("---[('stop', None), ('tools', [{'name'"));
}

#[test]
fn prompt_caching_marks_the_last_tool() {
    let call = ChatRequest {
        provider_options: options(json!({"cache_control": {"type": "ephemeral", "ttl": "5m"}})),
        ..ChatRequest::default().with_tools(vec![weather()])
    };
    assert_eq!(
        string(&model("claude-sonnet-5"), &call),
        format!(
            "{}{}",
            default_json(),
            concat!(
                "[('cache_control', {'type': 'ephemeral', 'ttl': '5m'}), ('stop', None), ",
                "('tools', [{'name': 'get_weather', 'input_schema': {'type': 'object', ",
                "'properties': {'city': {'type': 'string'}}}, 'description': 'Weather.', ",
                "'cache_control': {'type': 'ephemeral', 'ttl': '5m'}}])]",
            )
        )
    );
}

#[test]
fn structured_output() {
    let schema = OutputSchema {
        name: "Answer".into(),
        schema: json!({
            "title": "Answer", "type": "object",
            "properties": {"a": {"type": "string"}}, "required": ["a"],
        }),
    };
    let model = model("claude-sonnet-5");
    let call = ChatRequest::default().with_output_schema(schema.clone());
    assert_eq!(
        string(&model, &call),
        format!(
            "{}{}",
            default_json(),
            concat!(
                "[('output_config', {'format': {'type': 'json_schema', 'schema': ",
                "{'type': 'object', 'title': 'Answer', 'properties': {'a': {'type': 'string'}}, ",
                "'additionalProperties': False, 'required': ['a']}}}), ('stop', None)]",
            )
        )
    );
    // With tools it is an agent's `ProviderStrategy`.
    let call = ChatRequest::default().with_tools(vec![weather()]).with_output_schema(schema);
    assert!(string(&model, &call).contains(concat!(
        "---[('response_format', {'type': 'json_schema', 'json_schema': {'name': 'Answer', ",
        "'schema': {'title': 'Answer', 'type': 'object', 'properties': {'a': {'type': ",
        "'string'}}, 'required': ['a']}}}), ('stop', None), ('tools', "
    )));
}

#[test]
fn settings_python_has_no_argument_for_give_none() {
    let model = model("claude-sonnet-5");
    let call = ChatRequest { json_mode: true, ..ChatRequest::default() };
    assert_eq!(model.llm_string(&call, &ChatRequest::default()), None);
    let call = ChatRequest::default().with_tool_choice(ToolChoice::Any);
    assert_eq!(model.llm_string(&call, &ChatRequest::default()), None);
    let fallback = model.with_refusal_fallback().unwrap();
    assert_eq!(fallback.llm_string(&ChatRequest::default(), &ChatRequest::default()), None);
}

#[test]
fn vertex() {
    let model = ChatAnthropicVertex::model(
        "claude-haiku-4-5@20251001",
        "p",
        "us-east5",
        Arc::new(StaticToken::new(SecretString::new("t"))),
    )
    .unwrap()
    .with_temperature(0.5)
    .with_thinking(Thinking::Enabled { budget_tokens: 1024 })
    .unwrap()
    .with_beta("b1")
    .unwrap();
    let call = ChatRequest::default()
        .with_tools(vec![weather()])
        .with_tool_choice(ToolChoice::Tool("get_weather".into()))
        .with_stop(["x"]);
    assert_eq!(
        model.llm_string(&call, &ChatRequest::default()).unwrap(),
        concat!(
            "[('_type', 'anthropic-chat-vertexai'), ('betas', ['b1']), ('max_tokens', 64000), ",
            "('model', 'claude-haiku-4-5@20251001'), ('model_name', 'claude-haiku-4-5@20251001'), ",
            "('stop', ['x']), ('temperature', 0.5), ",
            "('thinking', {'type': 'enabled', 'budget_tokens': 1024}), ",
            "('tool_choice', {'type': 'tool', 'name': 'get_weather'}), ",
            "('tools', [{'name': 'get_weather', 'description': 'Weather.', 'input_schema': ",
            "{'type': 'object', 'properties': {'city': {'type': 'string'}}}}]), ",
            "('top_k', None), ('top_p', None)]",
        )
    );
}

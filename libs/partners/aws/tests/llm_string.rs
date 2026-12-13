//! `llm_string` against what `_get_llm_string` of `ChatBedrockConverse`
//! and `ChatBedrock` gives.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::time::Duration;

use langchain_aws::{BedrockAuth, ChatBedrock, ChatBedrockConverse, HttpConfig};
use langchain_core::language_models::ToolChoice;
use langchain_core::tools::ToolDefinition;
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use serde_json::{Map, Value, json};

const MODEL: &str = "anthropic.claude-sonnet-4-5-20250929-v1:0";

/// Credentials from a stand-in for the process environment.
fn auth(variables: &'static [&'static str]) -> BedrockAuth {
    BedrockAuth::Chain {
        profile: None,
        env: Arc::new(move |name: &str| variables.contains(&name).then(|| "v".to_owned())),
    }
}

fn converse(id: &str) -> ChatBedrockConverse {
    ChatBedrockConverse::with_auth(id, &auth(&[]), Some("us-east-1"), None).unwrap()
}

fn chat(id: &str) -> ChatBedrock {
    ChatBedrock::with_auth(id, &auth(&[]), Some("us-east-1"), None).unwrap()
}

fn string(model: &dyn ChatModel, call: &ChatRequest) -> String {
    model.llm_string(call, &ChatRequest::default()).unwrap()
}

fn object(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap()
}

fn weather() -> ToolDefinition {
    ToolDefinition {
        name: "get_weather".into(),
        description: "Weather.".into(),
        parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
    }
}

const CONVERSE: &str = concat!(
    r#"{"id": ["langchain_aws", "chat_models", "ChatBedrockConverse"], "kwargs": "#,
    r#"{"model_id": "anthropic.claude-sonnet-4-5-20250929-v1:0", "provider": "anthropic", "#,
    r#""region_name": "us-east-1", "supports_tool_choice_values": ["auto", "any", "tool"]}, "#,
    r#""lc": 1, "name": "ChatBedrockConverse", "type": "constructor"}---"#,
);

#[test]
fn converse_default_configuration() {
    let model = converse(MODEL);
    assert_eq!(string(&model, &ChatRequest::default()), format!("{CONVERSE}[('stop', None)]"));
    let mut call = ChatRequest::default().with_stop(["a"]).with_temperature(0.7).with_max_tokens(9);
    call.provider_options =
        object(json!({"bedrock_converse": {"performance_config": {"latency": "optimized"}}}));
    assert_eq!(
        string(&model, &call),
        format!(
            "{CONVERSE}{}",
            concat!(
                "[('max_tokens', 9), ('performance_config', {'latency': 'optimized'}), ",
                "('stop', ['a']), ('temperature', 0.7)]"
            )
        )
    );
}

#[test]
fn converse_constructor_arguments() {
    let mut config = langchain_aws::botocore_http_config("https://vpce.example.com");
    config.timeout = Duration::from_secs(30);
    config.retry.max_retries = 1;
    let model = ChatBedrockConverse::with_auth(
        "us.meta.llama3-1-8b-instruct-v1:0",
        &auth(&["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"]),
        Some("us-east-1"),
        Some(config),
    )
    .unwrap()
    .with_system(vec![json!("hi")])
    .with_top_p(0.9)
    .with_stop_sequences(vec!["x".into()])
    .with_streaming_field(true)
    .with_guardrails(json!({"guardrailIdentifier": "g", "guardrailVersion": "1"}))
    .with_guard_last_turn_only(true)
    .with_additional_model_request_fields(object(json!({"k": 1})))
    .unwrap()
    .with_additional_model_response_field_paths(vec!["/a".into()])
    .with_service_tier(langchain_aws::converse::ServiceTier::Flex)
    .with_request_metadata(object(json!({"team": "t"})))
    .with_default_headers(&object(json!({"x-a": "b"})))
    .unwrap();
    let settings = ChatRequest::default().with_temperature(0.0).with_max_tokens(100);
    assert_eq!(
        model.llm_string(&ChatRequest::default(), &settings).unwrap(),
        concat!(
            r#"{"id": ["langchain_aws", "chat_models", "ChatBedrockConverse"], "kwargs": "#,
            r#"{"additional_model_request_fields": {"k": 1}, "#,
            r#""additional_model_response_field_paths": ["/a"], "#,
            r#""aws_access_key_id": {"id": ["AWS_ACCESS_KEY_ID"], "lc": 1, "type": "secret"}, "#,
            r#""aws_secret_access_key": {"id": ["AWS_SECRET_ACCESS_KEY"], "lc": 1, "#,
            r#""type": "secret"}, "default_headers": {"x-a": "b"}, "#,
            r#""disable_streaming": "tool_calling", "endpoint_url": "https://vpce.example.com", "#,
            r#""guard_last_turn_only": true, "guardrail_config": {"guardrailIdentifier": "g", "#,
            r#""guardrailVersion": "1"}, "max_retries": 1, "max_tokens": 100, "#,
            r#""model_id": "us.meta.llama3-1-8b-instruct-v1:0", "provider": "meta", "#,
            r#""region_name": "us-east-1", "request_metadata": {"team": "t"}, "#,
            r#""service_tier": "flex", "stop_sequences": ["x"], "streaming": true, "#,
            r#""supports_tool_choice_values": ["auto"], "system": ["hi"], "temperature": 0.0, "#,
            r#""timeout": 30, "top_p": 0.9}, "lc": 1, "name": "ChatBedrockConverse", "#,
            r#""type": "constructor"}---[('stop', None)]"#,
        )
    );
}

#[test]
fn converse_tools() {
    let model = converse(MODEL);
    let call = ChatRequest::default()
        .with_tools(vec![weather()])
        .with_tool_choice(ToolChoice::Any)
        .with_strict(true);
    assert_eq!(
        string(&model, &call),
        format!(
            "{CONVERSE}{}",
            concat!(
                "[('stop', None), ('tool_choice', {'any': {}}), ('tools', [{'type': 'function', ",
                "'function': {'name': 'get_weather', 'description': 'Weather.', 'parameters': ",
                "{'type': 'object', 'properties': {'city': {'type': 'string'}}, ",
                "'required': ['city'], 'additionalProperties': False}, 'strict': True}}])]",
            )
        )
    );
    // Without a choice, `bind_tools` binds `tool_choice=None`.
    let call = ChatRequest::default().with_tools(vec![weather()]);
    assert!(string(&model, &call).contains("---[('stop', None), ('tool_choice', None), ('tools'"));
}

#[test]
fn converse_nova_system_tools() {
    let call = ChatRequest {
        provider_options: object(json!({"bedrock_converse": {"server_tools": ["nova_grounding"]}})),
        ..ChatRequest::default()
    };
    assert!(string(&converse("amazon.nova-pro-v1:0"), &call).ends_with(concat!(
        "---[('disable_streaming', True), ('stop', None), ",
        "('toolConfig', {'tools': [{'systemTool': {'name': 'nova_grounding'}}]})]"
    )));
}

#[test]
fn converse_structured_output() {
    let model = converse(MODEL);
    let schema = OutputSchema {
        name: "Answer".into(),
        schema: json!({"title": "Answer", "type": "object", "properties": {"a": {"type": "string"}}}),
    };
    let call = ChatRequest::default().with_output_schema(schema.clone());
    assert_eq!(
        string(&model, &call),
        format!(
            "{CONVERSE}{}",
            concat!(
                "[('output_config', {'textFormat': {'type': 'json_schema', 'structure': ",
                "{'jsonSchema': {'schema': '{\"title\": \"Answer\", \"type\": \"object\", ",
                "\"properties\": {\"a\": {\"type\": \"string\"}}, ",
                "\"additionalProperties\": false}', 'name': 'Answer', 'description': ",
                "'Answer'}}}}), ('stop', None)]",
            )
        )
    );
    let call = ChatRequest::default().with_tools(vec![weather()]).with_output_schema(schema);
    assert!(string(&model, &call).contains(concat!(
        "---[('response_format', {'type': 'json_schema', 'json_schema': {'name': 'Answer', ",
        "'schema': {'title': 'Answer', 'type': 'object', 'properties': {'a': {'type': ",
        "'string'}}}}}), ('stop', None), ('tool_choice', None), ('tools', "
    )));
}

#[test]
fn converse_unknown_configurations() {
    let none = ChatRequest::default();
    let arn = "arn:aws:bedrock:us-east-1:1:application-inference-profile/x";
    assert_eq!(converse(arn).llm_string(&none, &none), None);
    // The base model is not looked up yet.
    assert_eq!(converse(arn).with_provider("anthropic").llm_string(&none, &none), None);
    let known = converse(arn).with_provider("anthropic").with_base_model(MODEL);
    assert!(known.llm_string(&none, &none).unwrap().contains(r#""base_model_id": "anthropic."#));
    let mut config = langchain_aws::botocore_http_config("https://vpce.example.com");
    config.timeout = Duration::from_millis(1500);
    let model =
        ChatBedrockConverse::with_auth(MODEL, &auth(&[]), Some("us-east-1"), Some(config)).unwrap();
    assert_eq!(model.llm_string(&none, &none), None);
}

const MAPS: &str = concat!(
    r#""provider_stop_reason_key_map": {"ai21": "finishReason", "amazon": "completionReason", "#,
    r#""anthropic": "stop_reason", "cohere": "finish_reason", "mistral": "stop_reason"}, "#,
    r#""provider_stop_sequence_key_name_map": {"ai21": "stop_sequences", "#,
    r#""amazon": "stopSequences", "anthropic": "stop_sequences", "cohere": "stop_sequences", "#,
    r#""mistral": "stop_sequences", "nova": "stopSequences"}, "region_name": "us-east-1""#,
);

#[test]
fn invoke_model_default_configuration() {
    assert_eq!(
        string(&chat(MODEL), &ChatRequest::default()),
        format!(
            "{}{MAPS}{}",
            concat!(
                r#"{"id": ["langchain", "chat_models", "bedrock", "ChatBedrock"], "kwargs": "#,
                r#"{"guardrails": {"guardrailIdentifier": null, "guardrailVersion": null, "#,
                r#""trace": null}, "model_id": "anthropic.claude-sonnet-4-5-20250929-v1:0", "#,
                r#""model_kwargs": {}, "#,
            ),
            concat!(
                r#"}, "lc": 1, "name": "ChatBedrock", "type": "constructor"}"#,
                "---[('stop', None)]"
            ),
        )
    );
}

#[test]
fn invoke_model_constructor_arguments_and_tools() {
    let model = chat(MODEL)
        .with_provider("anthropic")
        .with_model_kwargs(object(json!({"temperature": 1, "top_k": 3})))
        .with_guardrails("g", "1", true)
        .unwrap()
        .with_streaming(true);
    let settings = ChatRequest::default().with_max_tokens(7).with_stop(["s"]);
    let call = ChatRequest::default()
        .with_tools(vec![ToolDefinition { description: String::new(), ..weather() }])
        .with_tool_choice(ToolChoice::Tool("get_weather".into()));
    assert_eq!(
        model.llm_string(&call, &settings).unwrap(),
        format!(
            "{}{MAPS}{}",
            concat!(
                r#"{"id": ["langchain", "chat_models", "bedrock", "ChatBedrock"], "kwargs": "#,
                r#"{"guardrails": {"guardrailIdentifier": "g", "guardrailVersion": "1", "#,
                r#""trace": true}, "max_tokens": 7, "#,
                r#""model_id": "anthropic.claude-sonnet-4-5-20250929-v1:0", "#,
                r#""model_kwargs": {"top_k": 3}, "provider": "anthropic", "#,
            ),
            concat!(
                r#", "stop_sequences": ["s"], "streaming": true, "temperature": 1}, "#,
                r#""lc": 1, "name": "ChatBedrock", "type": "constructor"}---"#,
                "[('stop', None), ('tool_choice', {'type': 'tool', 'name': 'get_weather'}), ",
                "('tools', [{'name': 'get_weather', 'description': 'get_weather', ",
                "'input_schema': {'type': 'object', 'properties': {'city': {'type': 'string'}}}}])]",
            ),
        )
    );
}

#[test]
fn invoke_model_through_converse() {
    let model = chat("amazon.nova-pro-v1:0").with_temperature(0.5);
    assert!(
        string(&model, &ChatRequest::default())
            .contains(r#"{"beta_use_converse_api": true, "guardrails": "#)
    );
    // `bind_tools` returns the Converse model.
    let call = ChatRequest::default().with_tools(vec![weather()]);
    assert!(string(&model, &call).starts_with(concat!(
        r#"{"id": ["langchain_aws", "chat_models", "ChatBedrockConverse"], "kwargs": "#,
        r#"{"model_id": "amazon.nova-pro-v1:0", "provider": "amazon", "#,
        r#""region_name": "us-east-1", "supports_tool_choice_values": ["auto", "any", "tool"], "#,
        r#""temperature": 0.5}, "lc": 1, "name": "ChatBedrockConverse", "#,
    )));
}

#[test]
fn a_plain_config_is_not_boto_default() {
    // `HttpConfig::new` has other limits than botocore, which are set then.
    let model = ChatBedrockConverse::with_auth(
        MODEL,
        &auth(&[]),
        Some("us-east-1"),
        Some(HttpConfig::new("https://vpce.example.com")),
    )
    .unwrap();
    assert!(
        string(&model, &ChatRequest::default())
            .contains(r#""endpoint_url": "https://vpce.example.com", "max_retries": 2, "#)
    );
}

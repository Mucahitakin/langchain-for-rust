//! `llm_string` against what `_get_llm_string` of `ChatOpenAI`,
//! `AzureChatOpenAI` and `_ChatOpenAICodex` gives. The `snapshot_*` tests
//! hold the serialized models of `langchain-openai`'s own tests
//! (`tests/unit_tests/chat_models/__snapshots__`). They expect none of the
//! variables LangChain reads (`OPENAI_API_BASE`, ...) to be set.

#![allow(clippy::unwrap_used)]

use std::time::Duration;

use langchain_core::language_models::{
    StructuredOutputMethod, StructuredOutputOptions, StructuredSchema, ToolChoice,
};
use langchain_core::tools::ToolDefinition;
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use langchain_openai::*;
use serde_json::{Map, Value, json};

fn key() -> SecretString {
    SecretString::new("k")
}

fn string(model: &dyn ChatModel, call: &ChatRequest) -> Option<String> {
    model.llm_string(call, &ChatRequest::default())
}

fn weather() -> ToolDefinition {
    ToolDefinition {
        name: "get_weather".into(),
        description: "Weather.".into(),
        parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
    }
}

fn options(provider: &str, value: Value) -> Map<String, Value> {
    Map::from_iter([(provider.to_owned(), value)])
}

/// The serialized model of a string, and its call.
fn parts(string: &str) -> (Value, &str) {
    let (model, call) = string.split_once("---").unwrap();
    (serde_json::from_str(model).unwrap(), call)
}

/// The model's JSON with `kwargs` (already in order) and the keyword
/// arguments of the call.
fn openai(kwargs: &str, call: &str) -> String {
    format!(
        concat!(
            r#"{{"id": ["langchain", "chat_models", "openai", "ChatOpenAI"], "kwargs": {{{}}}, "#,
            r#""lc": 1, "name": "ChatOpenAI", "type": "constructor"}}---{}"#,
        ),
        kwargs, call
    )
}

const KEY: &str = r#""openai_api_key": {"id": ["OPENAI_API_KEY"], "lc": 1, "type": "secret"}"#;

#[test]
fn chat_openai_defaults_and_stop() {
    let model = ChatOpenAi::new("gpt-4o", &key()).unwrap();
    let fields = format!(r#""model_name": "gpt-4o", {KEY}, "stream_usage": true"#);
    assert_eq!(
        string(&model, &ChatRequest::default()).unwrap(),
        openai(&fields, "[('stop', None)]")
    );
    let call =
        ChatRequest::default().with_stop(["a", "b"]).with_temperature(0.7).with_max_tokens(9);
    assert_eq!(
        string(&model, &call).unwrap(),
        openai(&fields, "[('max_tokens', 9), ('stop', ['a', 'b']), ('temperature', 0.7)]")
    );
    // `HttpConfig::new`'s limits are nobody's choice either.
    let model =
        ChatOpenAi::with_config("gpt-4o", &key(), HttpConfig::new("https://api.openai.com/v1"));
    assert_eq!(
        string(&model.unwrap(), &ChatRequest::default()).unwrap(),
        openai(&fields, "[('stop', None)]")
    );
}

#[test]
fn chat_openai_fields() {
    let mut config = HttpConfig::new("https://proxy.example/v1");
    config.timeout = Duration::from_millis(1500);
    config.retry.max_retries = 0;
    let model = ChatOpenAi::with_config("gpt-4o", &key(), config)
        .and_then(|m| m.with_header("x-team", "a"))
        .and_then(|m| m.with_header("openai-organization", "org"))
        .and_then(|m| m.with_body_field("top_p", json!(1)))
        .and_then(|m| m.with_body_field("seed", json!(7)))
        .and_then(|m| m.with_body_field("user", json!("u")))
        .and_then(|m| m.with_body_field("custom", json!({"lc": 1})))
        .and_then(|m| m.with_n(2))
        .unwrap()
        .with_responses_api(false);
    let settings = ChatRequest::default()
        .with_temperature(0.0)
        .with_stop(["x"])
        .with_parallel_tool_calls(false);
    assert_eq!(
        model.llm_string(&ChatRequest::default(), &settings).unwrap(),
        openai(
            &format!(
                concat!(
                    r#""default_headers": {{"x-team": "a"}}, "#,
                    r#""extra_body": {{"custom": {{"__lc_escaped__": {{"lc": 1}}}}}}, "#,
                    r#""max_retries": 0, "model_kwargs": {{"parallel_tool_calls": false, "#,
                    r#""user": "u"}}, "model_name": "gpt-4o", "n": 2, "#,
                    r#""openai_api_base": "https://proxy.example/v1", {}, "#,
                    r#""openai_organization": "org", "request_timeout": 1.5, "seed": 7, "#,
                    r#""stop": ["x"], "temperature": 0.0, "top_p": 1.0, "#,
                    r#""use_responses_api": false"#,
                ),
                KEY
            ),
            "[('stop', None)]"
        )
    );
}

/// `validate_temperature` and `_infer_use_responses_api`.
#[test]
fn chat_openai_validators() {
    let kwargs = |model: ChatOpenAi, settings: ChatRequest| {
        let string = model.llm_string(&ChatRequest::default(), &settings).unwrap();
        parts(&string).0["kwargs"].clone()
    };
    let new = |name: &str| ChatOpenAi::new(name, &key()).unwrap();
    let hot = || ChatRequest::default().with_temperature(0.5);
    assert_eq!(kwargs(new("o1-mini"), ChatRequest::default())["temperature"], json!(1.0));
    assert_eq!(kwargs(new("o1-mini"), hot())["temperature"], json!(0.5));
    assert_eq!(kwargs(new("gpt-5"), hot()).get("temperature"), None);
    assert_eq!(kwargs(new("gpt-5-chat"), hot())["temperature"], json!(0.5));
    assert_eq!(
        kwargs(new("gpt-5"), hot().with_reasoning_effort("none"))["temperature"],
        json!(0.5)
    );
    let one = ChatRequest::default().with_temperature(1.0);
    assert_eq!(kwargs(new("gpt-5"), one)["temperature"], json!(1.0));
    assert_eq!(kwargs(new("gpt-5-pro"), ChatRequest::default())["use_responses_api"], json!(true));
    let reasoning = new("gpt-5").with_body_field("reasoning", json!({"effort": "low"})).unwrap();
    assert_eq!(kwargs(reasoning, ChatRequest::default())["use_responses_api"], json!(true));
    let version = kwargs(
        new("gpt-5").with_output_version("responses/v1").with_previous_response_id(true),
        ChatRequest::default(),
    );
    assert_eq!(version["use_responses_api"], json!(true));
    assert_eq!(version["use_previous_response_id"], json!(true));
    assert_eq!(version["output_version"], json!("responses/v1"));
}

#[test]
fn chat_openai_tools() {
    let model = ChatOpenAi::new("gpt-4o", &key()).unwrap();
    let calls = |call: &ChatRequest| string(&model, call).map(|s| parts(&s).1.to_owned());
    let mut call = ChatRequest::default()
        .with_tools(vec![weather()])
        .with_tool_choice(ToolChoice::Tool("get_weather".into()))
        .with_parallel_tool_calls(false);
    call.strict = Some(true);
    assert_eq!(
        calls(&call).unwrap(),
        concat!(
            "[('parallel_tool_calls', False), ('stop', None), ",
            "('tool_choice', {'type': 'function', 'function': {'name': 'get_weather'}}), ",
            "('tools', [{'type': 'function', 'function': {'name': 'get_weather', ",
            "'description': 'Weather.', 'parameters': {'type': 'object', 'properties': ",
            "{'city': {'type': 'string'}}, 'required': ['city'], 'additionalProperties': False}, ",
            "'strict': True}}])]",
        )
    );
    // Hosted tools are bound as given, and `invoke(**kwargs)` adds more.
    let mut call = ChatRequest::default().with_tools(vec![weather()]);
    call.provider_options = options(
        "openai",
        json!({"server_tools": [{"type": "web_search"}], "defer_loading": ["get_weather"],
               "top_p": 0.5}),
    );
    const TOOLS: &str = concat!(
        "('tools', [{'type': 'function', 'function': {'name': 'get_weather', ",
        "'description': 'Weather.', 'parameters': {'type': 'object', 'properties': ",
        "{'city': {'type': 'string'}}}}, 'defer_loading': True}, {'type': 'web_search'}]), ",
        "('top_p', 0.5)]",
    );
    for (choice, bound) in [
        (ToolChoice::Any, "'required'"),
        (ToolChoice::Required, "'required'"),
        (ToolChoice::Auto, "'auto'"),
        (ToolChoice::None, "'none'"),
        (ToolChoice::Tool("web_search".into()), "{'type': 'web_search'}"),
        // No tool has this name: `bind_tools` leaves the string.
        (ToolChoice::Tool("other".into()), "'other'"),
    ] {
        call.tool_choice = Some(choice);
        assert_eq!(
            calls(&call).unwrap(),
            format!("[('stop', None), ('tool_choice', {bound}), {TOOLS}")
        );
    }
}

#[tokio::test]
async fn chat_openai_structured_output() {
    let schema = || {
        StructuredSchema::from_value(json!({
            "type": "object", "properties": {"text": {"type": "string"}},
            "required": ["text"], "description": "An answer.", "title": "Answer",
        }))
        .unwrap()
    };
    let call = |method| {
        let model = std::sync::Arc::new(ChatOpenAi::new("gpt-4o", &key()).unwrap());
        let options = StructuredOutputOptions { method: Some(method), ..Default::default() };
        with_captured(model, schema(), options)
    };
    assert_eq!(
        call(StructuredOutputMethod::FunctionCalling).await.unwrap(),
        concat!(
            "[('_leave_strict_unset', True), ('parallel_tool_calls', False), ('stop', None), ",
            "('tool_choice', {'type': 'function', 'function': {'name': 'Answer'}}), ",
            "('tools', [{'type': 'function', 'function': {'name': 'Answer', 'description': ",
            "'An answer.', 'parameters': {'type': 'object', 'properties': {'text': {'type': ",
            "'string'}}, 'required': ['text']}}}])]",
        )
    );
    assert_eq!(
        call(StructuredOutputMethod::JsonMode).await.unwrap(),
        "[('response_format', {'type': 'json_object'}), ('stop', None)]"
    );
    // A class is bound as the class; a dictionary in the form it was given.
    assert_eq!(call(StructuredOutputMethod::JsonSchema).await, None);
}

/// The call part of the string of the request `with_structured_output` sends.
async fn with_captured(
    model: std::sync::Arc<ChatOpenAi>,
    schema: StructuredSchema,
    options: StructuredOutputOptions,
) -> Option<String> {
    struct Capture(std::sync::Arc<ChatOpenAi>, std::sync::Mutex<Option<ChatRequest>>);
    #[async_trait::async_trait]
    impl ChatModel for Capture {
        fn provider(&self) -> &str {
            self.0.provider()
        }
        fn model_name(&self) -> &str {
            self.0.model_name()
        }
        fn structured_output_style(
            &self,
            request: &ChatRequest,
        ) -> langchain_core::language_models::StructuredOutputStyle {
            self.0.structured_output_style(request)
        }
        async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
            *self.1.lock().unwrap() = Some(request.clone());
            Err(Error::Config("captured".into()))
        }
    }
    let capture = std::sync::Arc::new(Capture(model, std::sync::Mutex::new(None)));
    let structured = langchain_core::language_models::with_structured_output::<Value>(
        capture.clone(),
        schema,
        options,
    )
    .unwrap();
    let _ = structured.invoke(vec![Message::human("x")]).await;
    let request = capture.1.lock().unwrap().clone().unwrap();
    string(&*capture.0, &request).map(|s| parts(&s).1.to_owned())
}

#[test]
fn none_where_python_is_unknown() {
    let model = ChatOpenAi::new("gpt-4o", &key()).unwrap();
    let schema = OutputSchema { name: "A".into(), schema: json!({"title": "A"}) };
    let call = ChatRequest { output_schema: Some(schema), ..ChatRequest::default() };
    assert_eq!(string(&model, &call), None);
    // A dictionary without a description, or a class with an empty one.
    let mut tool = weather();
    tool.description.clear();
    assert_eq!(string(&model, &ChatRequest::default().with_tools(vec![tool])), None);
    let biased = model.clone().with_body_field("logit_bias", json!({"1": 2})).unwrap();
    assert_eq!(string(&biased, &ChatRequest::default()), None);
    let moved = model.with_path("/v2/chat").unwrap();
    assert_eq!(string(&moved, &ChatRequest::default()), None);
    let compatible = ChatOpenAi::compatible(
        "m",
        &key(),
        HttpConfig::new("https://x.example/v1"),
        Compatibility::openai(),
    );
    assert_eq!(string(&compatible.unwrap(), &ChatRequest::default()), None);
}

/// `ChatOpenAIStandardTests`: `max_tokens=100`, `timeout=60`, `stop=[]`,
/// `max_retries=2`, `temperature=0`, the default base URL and `stream_usage`.
fn standard() -> ChatOpenAi {
    let mut config = sdk_http_config("https://api.openai.com/v1");
    config.timeout = Duration::from_secs(60);
    ChatOpenAi::with_config("gpt-3.5-turbo", &key(), config)
        .unwrap()
        .with_constructor_argument("stop", json!([]))
        .with_constructor_argument("max_retries", json!(2))
        .with_constructor_argument("openai_api_base", json!("https://api.openai.com/v1"))
        .with_constructor_argument("stream_usage", json!(true))
}

fn standard_settings() -> ChatRequest {
    ChatRequest::default().with_temperature(0.0).with_max_tokens(100)
}

#[test]
fn snapshot_chat_openai() {
    let mut expected = json!({
        "id": ["langchain", "chat_models", "openai", "ChatOpenAI"],
        "kwargs": {
            "max_retries": 2,
            "max_tokens": 100,
            "model_name": "gpt-3.5-turbo",
            "openai_api_base": "https://api.openai.com/v1",
            "openai_api_key": {"id": ["OPENAI_API_KEY"], "lc": 1, "type": "secret"},
            "request_timeout": 60.0,
            "stop": [],
            "stream_usage": true,
            "temperature": 0.0,
        },
        "lc": 1,
        "name": "ChatOpenAI",
        "type": "constructor",
    });
    let model = standard();
    let string = model.llm_string(&ChatRequest::default(), &standard_settings()).unwrap();
    assert_eq!(parts(&string).0, expected);
    let string = model
        .with_responses_api(true)
        .llm_string(&ChatRequest::default(), &standard_settings())
        .unwrap();
    expected["kwargs"]["use_responses_api"] = json!(true);
    assert_eq!(parts(&string).0, expected);
}

fn azure(api: AzureApi) -> AzureChatOpenAi {
    let mut config = sdk_http_config("https://test.azure.com");
    config.timeout = Duration::from_secs(60);
    AzureChatOpenAi::with_config("test", api, &AzureCredential::ApiKey(key()), config).unwrap()
}

#[test]
fn snapshot_azure() {
    let model = azure(AzureApi::Versioned("2021-10-01".into()))
        .with_constructor_argument("stop", json!([]))
        .with_constructor_argument("max_retries", json!(2));
    let string = model.llm_string(&ChatRequest::default(), &standard_settings()).unwrap();
    assert_eq!(
        parts(&string).0,
        json!({
            "id": ["langchain", "chat_models", "azure_openai", "AzureChatOpenAI"],
            "kwargs": {
                "azure_endpoint": "https://test.azure.com",
                "deployment_name": "test",
                "disabled_params": {"parallel_tool_calls": null},
                "max_retries": 2,
                "max_tokens": 100,
                "openai_api_key": {"id": ["AZURE_OPENAI_API_KEY"], "lc": 1, "type": "secret"},
                "openai_api_type": "azure",
                "openai_api_version": "2021-10-01",
                "request_timeout": 60.0,
                "stop": [],
                "stream_usage": true,
                "temperature": 0.0,
                "validate_base_url": true,
            },
            "lc": 1,
            "name": "AzureChatOpenAI",
            "type": "constructor",
        })
    );
    assert_eq!(string_of_default(&azure(AzureApi::V1)), None);
}

fn string_of_default(model: &dyn ChatModel) -> Option<String> {
    string(model, &ChatRequest::default())
}

#[test]
fn azure_base_url_and_token() {
    let model = AzureChatOpenAi::with_base_url(
        "gpt-4o",
        "https://r.openai.azure.com/openai",
        "2024-10-21",
        &AzureCredential::BearerToken(key()),
        sdk_http_config(""),
    )
    .unwrap();
    let mut call = ChatRequest::default()
        .with_tools(vec![weather()])
        .with_tool_choice(ToolChoice::Tool("get_weather".into()))
        .with_parallel_tool_calls(false);
    assert_eq!(
        string(&model, &call).unwrap(),
        concat!(
            r#"{"id": ["langchain", "chat_models", "azure_openai", "AzureChatOpenAI"], "kwargs": "#,
            r#"{"azure_ad_token": {"id": ["AZURE_OPENAI_AD_TOKEN"], "lc": 1, "type": "secret"}, "#,
            r#""model_name": "gpt-4o", "openai_api_base": "https://r.openai.azure.com/openai", "#,
            r#""openai_api_type": "azure", "openai_api_version": "2024-10-21", "#,
            r#""validate_base_url": true}, "lc": 1, "name": "AzureChatOpenAI", "#,
            r#""type": "constructor"}---"#,
            "[('parallel_tool_calls', False), ('stop', None), ",
            "('tool_choice', {'type': 'function', 'function': {'name': 'get_weather'}}), ",
            "('tools', [{'type': 'function', 'function': {'name': 'get_weather', ",
            "'description': 'Weather.', 'parameters': {'type': 'object', 'properties': ",
            "{'city': {'type': 'string'}}}}}])]",
        )
    );
    // Other names disable `parallel_tool_calls` in `with_structured_output`.
    let model = azure(AzureApi::Versioned("2024-10-21".into()));
    assert_eq!(string(&model, &call), None);
    call.provider_options = options(AZURE_PROVIDER, json!({"_leave_strict_unset": true}));
    let string = string(&model, &call).unwrap();
    assert!(parts(&string).1.starts_with("[('_leave_strict_unset', True), ('stop', None), "));
}

struct NoToken;

#[async_trait::async_trait]
impl chatgpt_oauth::ChatGptTokenProvider for NoToken {
    async fn get_token(
        &self,
    ) -> std::result::Result<chatgpt_oauth::ChatGptToken, chatgpt_oauth::OAuthError> {
        unreachable!()
    }
}

#[test]
fn codex() {
    let model = ChatOpenAiCodex::with_token_provider("gpt-5.2-codex", std::sync::Arc::new(NoToken))
        .and_then(|m| m.with_body_field("reasoning", json!({"effort": "low"})))
        .unwrap();
    assert_eq!(
        string(&model, &ChatRequest::default().with_stop(["x"])).unwrap(),
        concat!(
            "[('_type', 'openai-codex-chat'), ('model', 'gpt-5.2-codex'), ",
            "('model_name', 'gpt-5.2-codex'), ('reasoning', {'effort': 'low'}), ",
            "('stop', ['x']), ('store', False), ('stream', True)]",
        )
    );
    // A model-level `stop` is bound after the call's.
    assert_eq!(
        model
            .llm_string(
                &ChatRequest::default().with_stop(["x"]),
                &ChatRequest::default().with_stop(["y"])
            )
            .unwrap(),
        concat!(
            "[('_type', 'openai-codex-chat'), ('model', 'gpt-5.2-codex'), ",
            "('model_name', 'gpt-5.2-codex'), ('reasoning', {'effort': 'low'}), ",
            "('stop', ['y']), ('store', False), ('stream', True)]",
        )
    );
}

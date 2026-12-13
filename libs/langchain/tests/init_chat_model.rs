//! `init_chat_model` with LangChain's arguments and configurable models,
//! against a local OpenAI-compatible server.
#![cfg(feature = "openai")]
#![allow(clippy::unwrap_used)]

use std::time::Duration;

use langchain::chat_models::{ConfigurableFields, InitChatModel};
use langchain::language_models::{ChatRequest, DisableStreaming, collect_stream};
use langchain::{ChatModel, Message, SecretString};
use serde_json::{Map, Value, json};
use wiremock::matchers::path;
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn serve() -> MockServer {
    let server = MockServer::start().await;
    Mock::given(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "r", "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
        })))
        .mount(&server)
        .await;
    server
}

async fn sent(server: &MockServer) -> Value {
    server.received_requests().await.unwrap().last().unwrap().body_json().unwrap()
}

fn hello() -> ChatRequest {
    ChatRequest::new(vec![Message::human("hi")])
}

#[tokio::test]
async fn standard_parameters_and_kwargs_reach_the_request() {
    let server = serve().await;
    let model = InitChatModel::new("gpt-5")
        .api_key(SecretString::new("k"))
        .base_url(server.uri())
        .temperature(0.25)
        .max_tokens(7)
        .timeout(Duration::from_secs(5))
        .max_retries(0)
        .reasoning_effort("low")
        .kwarg("top_p", json!(0.5))
        .disable_streaming(DisableStreaming::Yes)
        .build()
        .unwrap();
    assert_eq!((model.provider(), model.model_name()), ("openai", "gpt-5"));
    // Streaming is disabled: the reply comes from one generate call.
    let reply = collect_stream(model.stream(&hello()).await.unwrap()).await.unwrap();
    assert_eq!(reply.text(), "ok");
    let body = sent(&server).await;
    assert_eq!(body["model"], "gpt-5");
    assert_eq!(body["temperature"], 0.25);
    assert_eq!(body["max_completion_tokens"], 7);
    assert_eq!(body["reasoning_effort"], "low");
    assert_eq!(body["top_p"], 0.5);
    assert!(body.get("stream").is_none_or(|s| s == false));
    // A request's own values win.
    model.generate(&hello().with_temperature(0.75)).await.unwrap();
    assert_eq!(sent(&server).await["temperature"], 0.75);
}

#[tokio::test]
async fn model_kwargs_are_flattened_and_client_arguments_are_not_sent() {
    let server = serve().await;
    let model = InitChatModel::new("gpt-5")
        .api_key(SecretString::new("k"))
        .base_url(server.uri())
        .kwarg("model_kwargs", json!({"top_k": 3}))
        .kwarg("user", json!("u1"))
        .kwarg("seed", json!(7))
        .kwarg("extra_body", json!({"custom": {"a": 1}}))
        .kwarg("organization", json!("org-1"))
        .kwarg("streaming", json!(false))
        .kwarg("stream_usage", json!(true))
        .build()
        .unwrap();
    model.generate(&hello()).await.unwrap();
    let request = &server.received_requests().await.unwrap()[0];
    assert_eq!(request.headers.get("openai-organization").unwrap(), "org-1");
    let body: Value = request.body_json().unwrap();
    assert_eq!(body["top_k"], 3);
    assert_eq!(body["user"], "u1");
    assert_eq!(body["seed"], 7);
    assert_eq!(body["custom"], json!({"a": 1}));
    for field in ["model_kwargs", "extra_body", "organization", "streaming", "stream_usage"] {
        assert!(body.get(field).is_none(), "{field} was sent");
    }

    // Python's `build_extra` refuses an argument given twice.
    let error = InitChatModel::new("gpt-5")
        .api_key(SecretString::new("k"))
        .kwarg("user", json!("a"))
        .kwarg("model_kwargs", json!({"user": "b"}))
        .build()
        .err()
        .unwrap();
    assert!(error.to_string().ends_with("Found user supplied twice."), "{error}");
    // Client arguments without an equivalent are refused, not sent.
    for (name, value) in [
        ("default_headers", json!({"x-a": "b"})),
        ("use_responses_api", json!(true)),
        ("streaming", json!(true)),
    ] {
        let error = InitChatModel::new("gpt-5")
            .api_key(SecretString::new("k"))
            .kwarg(name, value)
            .build()
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains(&format!("`{name}` is an argument of ChatOpenAI")), "{error}");
    }
}

#[tokio::test]
async fn with_config_keeps_the_rest_of_the_configurable_map() {
    let server = serve().await;
    let model = InitChatModel::new("gpt-5")
        .api_key(SecretString::new("k"))
        .base_url(server.uri())
        .configurable_fields(ConfigurableFields::Fields(vec!["temperature".into()]))
        .build_configurable();
    let configurable: Map<String, Value> =
        serde_json::from_value(json!({"temperature": 0.5, "user_id": "u"})).unwrap();
    let configured = model.with_config(&configurable);
    assert_eq!(configured.bound_configurable().get("user_id"), Some(&json!("u")));
    configured.generate(&hello()).await.unwrap();
    assert_eq!(sent(&server).await["temperature"], 0.5);
}

#[tokio::test]
async fn configurable_models_resolve_per_request() {
    let server = serve().await;
    let model = InitChatModel::configurable()
        .api_key(SecretString::new("k"))
        .base_url(server.uri())
        .configurable_fields(ConfigurableFields::Any)
        .config_prefix("first")
        .build()
        .unwrap();
    let configurable: Map<String, Value> = serde_json::from_value(json!({
        "first_model": "openai:gpt-5-mini",
        "first_temperature": 0.5,
        "other_model": "ignored",
    }))
    .unwrap();
    model.generate(&hello().with_configurable(configurable)).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(body["model"], "gpt-5-mini");
    assert_eq!(body["temperature"], 0.5);

    // Without a model in the request there is nothing to call.
    assert!(model.generate(&hello()).await.is_err());

    // Only the listed fields are read.
    let model = InitChatModel::new("gpt-5")
        .api_key(SecretString::new("k"))
        .base_url(server.uri())
        .configurable_fields(ConfigurableFields::Fields(vec!["model".into()]))
        .build()
        .unwrap();
    let configurable: Map<String, Value> =
        serde_json::from_value(json!({"model": "gpt-4.1", "temperature": 0.9})).unwrap();
    model.generate(&hello().with_configurable(configurable)).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(body["model"], "gpt-4.1");
    assert!(body.get("temperature").is_none());
}

#[tokio::test]
async fn init_embeddings_passes_python_arguments() {
    use langchain::embeddings::InitEmbeddings;
    let server = MockServer::start().await;
    Mock::given(path("/embeddings"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"index": 0, "embedding": [0.5, 0.25]}]
        })))
        .mount(&server)
        .await;
    let embeddings = InitEmbeddings::new("openai:text-embedding-3-small")
        .kwarg("openai_api_key", "k".into())
        .kwarg("openai_api_base", server.uri().into())
        .kwarg("dimensions", 2.into())
        .kwarg("user", "u1".into())
        .kwarg("model_kwargs", json!({"extra": true}))
        .build()
        .unwrap();
    let vector = embeddings.embed_query("hi").await.unwrap();
    assert_eq!(vector, vec![0.5, 0.25]);
    let request = &server.received_requests().await.unwrap()[0];
    assert_eq!(request.headers.get("authorization").unwrap(), "Bearer k");
    let body: Value = request.body_json().unwrap();
    assert_eq!(body["dimensions"], 2);
    assert_eq!(body["user"], "u1");
    assert_eq!(body["extra"], true);
    // A field the class sets itself is refused, as `build_extra` refuses it.
    let error = InitEmbeddings::new("openai:m")
        .api_key(SecretString::new("k"))
        .kwarg("model_kwargs", json!({"input": "x"}))
        .build()
        .err()
        .unwrap();
    assert!(error.to_string().contains("Parameters {'input'} should be specified explicitly"));
}

#[tokio::test]
async fn azure_arguments_reach_the_client() {
    let server = MockServer::start().await;
    Mock::given(path("/openai/deployments/dep/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "r", "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "ok"}}]
        })))
        .mount(&server)
        .await;
    let model = InitChatModel::new("azure_openai:gpt-4o")
        .api_key(SecretString::new("k"))
        .kwarg("azure_endpoint", server.uri().into())
        .kwarg("azure_deployment", "dep".into())
        .kwarg("api_version", "2024-10-21".into())
        .build()
        .unwrap();
    model.generate(&hello()).await.unwrap();
    let request = &server.received_requests().await.unwrap()[0];
    assert_eq!(request.url.query(), Some("api-version=2024-10-21"));
    assert_eq!(request.headers.get("api-key").unwrap(), "k");
    let body: Value = request.body_json().unwrap();
    assert!(body.get("azure_endpoint").is_none() && body.get("api_version").is_none());

    // `deployment` is not an argument of `AzureChatOpenAI` (it is of
    // `AzureOpenAIEmbeddings`): `build_extra` sends it in the body.
    let model = InitChatModel::new("azure_openai:dep")
        .api_key(SecretString::new("k"))
        .kwarg("azure_endpoint", server.uri().into())
        .kwarg("api_version", "2024-10-21".into())
        .kwarg("deployment", "other".into())
        .build()
        .unwrap();
    model.generate(&hello()).await.unwrap();
    let request = server.received_requests().await.unwrap().pop().unwrap();
    assert_eq!(request.url.path(), "/openai/deployments/dep/chat/completions");
    assert_eq!(request.body_json::<Value>().unwrap()["deployment"], "other");
}

#[tokio::test]
async fn azure_base_url_is_used_as_the_sdk_does() {
    let server = MockServer::start().await;
    Mock::given(path("/openai/deployments/dep/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "r", "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "ok"}}]
        })))
        .mount(&server)
        .await;
    // A URL naming the deployment: `/chat/completions` goes right after it.
    let model = InitChatModel::new("azure_openai:gpt-4o")
        .api_key(SecretString::new("k"))
        .base_url(format!("{}/openai/deployments/dep", server.uri()))
        .kwarg("api_version", "2024-10-21".into())
        .build()
        .unwrap();
    model.generate(&hello()).await.unwrap();
    // Without one, the SDK adds `/deployments/{model}`.
    let model = InitChatModel::new("azure_openai:dep")
        .api_key(SecretString::new("k"))
        .base_url(format!("{}/openai", server.uri()))
        .kwarg("api_version", "2024-10-21".into())
        .build()
        .unwrap();
    model.generate(&hello()).await.unwrap();
    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 2);
    assert!(requests.iter().all(|r| r.url.query() == Some("api-version=2024-10-21")));

    // `validate_environment`'s checks.
    let error = InitChatModel::new("azure_openai:dep")
        .api_key(SecretString::new("k"))
        .base_url(server.uri())
        .kwarg("api_version", "2024-10-21".into())
        .build()
        .err()
        .unwrap();
    assert!(error.to_string().contains("should be specified via the `azure_endpoint` param"));
    let error = InitChatModel::new("azure_openai:dep")
        .api_key(SecretString::new("k"))
        .base_url(format!("{}/openai", server.uri()))
        .kwarg("azure_deployment", "dep".into())
        .kwarg("api_version", "2024-10-21".into())
        .build()
        .err()
        .unwrap();
    assert!(
        error.to_string().contains("then `base_url` (or alias `openai_api_base`) should not be")
    );
}

#[cfg(feature = "anthropic")]
#[test]
fn the_llm_string_is_the_chosen_model_s() {
    let request = |configurable: Value| {
        let Value::Object(configurable) = configurable else { unreachable!() };
        hello().with_configurable(configurable)
    };
    let model = InitChatModel::configurable()
        .api_key(SecretString::new("k"))
        .configurable_fields(ConfigurableFields::Any)
        .build()
        .unwrap();
    let none = ChatRequest::default();
    assert_eq!(model.llm_string(&hello(), &none), None);
    let chosen = request(json!({"model": "anthropic:claude-haiku-4-5", "temperature": 0.5}));
    let string = model.llm_string(&chosen, &none).unwrap();
    assert!(string.contains(r#""model": "claude-haiku-4-5""#), "{string}");
    assert!(string.contains(r#""temperature": 0.5"#), "{string}");
    let fixed = InitChatModel::new("anthropic:claude-haiku-4-5")
        .api_key(SecretString::new("k"))
        .kwarg("temperature", 0.5.into())
        .build()
        .unwrap();
    assert_eq!(fixed.llm_string(&hello(), &none), Some(string.clone()));
    // Configured values given as defaults count too.
    assert_eq!(model.llm_string(&hello(), &chosen), Some(string));
}

//! ChatDatabricks, AzureAIOpenAIApiChatModel and NVIDIA's image checks
//! against a local server.

#![cfg(all(feature = "databricks", feature = "azure-ai", feature = "nvidia"))]
#![allow(clippy::unwrap_used)]

mod common;

use std::sync::Arc;

use common::*;
use langchain_community::HttpConfig;
use langchain_community::chat_models::azure_ai::{
    AzureAiCredential, AzureAiOptions, AzureClientSecretCredential,
};
use langchain_community::chat_models::databricks::{DatabricksAuth, DatabricksConfig, Route};
use langchain_community::chat_models::{AzureAiOpenAiApiChatModel, ChatDatabricks, ChatNvidia};
use langchain_core::messages::{AiMessage, DataContent, ReasoningContent};
use langchain_core::*;
use langchain_http::StaticToken;
use serde_json::json;
use wiremock::matchers::{body_string_contains, header, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

#[tokio::test]
async fn databricks_claude_thinking_custom_inputs_and_outputs() {
    let reply = json!({
        "id": "r1", "model": "claude", "object": "chat.completion",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": "Answer",
            "thinking_blocks": [{"type": "thinking", "thinking": "Hmm", "signature": "sig"}],
            "custom_outputs": {"k": 1}}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5,
                  "cache_read_input_tokens": 4, "cache_creation_input_tokens": 1}
    });
    let server = serve(
        "/serving-endpoints/chat/completions",
        Some(KEY),
        ResponseTemplate::new(200).set_body_json(reply),
    )
    .await;
    let model = ChatDatabricks::new("databricks-claude-sonnet-4-5", &server.uri(), &KEY.into())
        .unwrap()
        .with_temperature(0.5)
        .with_n(2);
    let history = AiMessage {
        content: vec![
            ContentBlock::Reasoning(ReasoningContent {
                reasoning: "Before".into(),
                extras: [("signature".to_owned(), json!("s0"))].into_iter().collect(),
                ..ReasoningContent::default()
            }),
            ContentBlock::text("Earlier"),
        ],
        ..AiMessage::default()
    };
    let mut request =
        ChatRequest::new(vec![Message::human("Hi"), Message::Ai(history), Message::human("Again")]);
    request.provider_options.insert("databricks".into(), json!({"custom_inputs": {"user": "u"}}));
    let message = model.generate(&request).await.unwrap();
    assert!(matches!(&message.content[0], ContentBlock::Reasoning(r) if r.reasoning == "Hmm"));
    assert_eq!(message.text(), "Answer");
    assert_eq!(message.additional_kwargs["custom_outputs"], json!({"k": 1}));
    let usage = message.usage.unwrap();
    assert_eq!(usage.input_tokens, 8);
    assert_eq!(usage.input_token_details.cache_read, Some(4));
    let body = sent(&server, 0).await;
    assert_eq!(body["custom_inputs"], json!({"user": "u"}));
    assert_eq!(body["n"], 2);
    assert_eq!(body["temperature"], 0.5);
    assert_eq!(body["stream"], false);
    assert_eq!(
        body["messages"][1]["content"],
        json!([
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Before", "signature": "s0"}]},
            {"type": "text", "text": "Earlier"}
        ])
    );
}

#[tokio::test]
async fn databricks_streams_claude_blocks_and_final_usage() {
    let events = [
        delta(
            json!({"role": "assistant", "content": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Th"}]}]}),
            None,
        ),
        delta(
            json!({"content": [
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "ink", "signature": "s"}]}]}),
            None,
        ),
        delta(json!({"content": [{"type": "text", "text": "Done"}]}), Some("stop")),
        json!({"id": "r", "choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}}),
    ];
    let server = serve("/serving-endpoints/chat/completions", Some(KEY), sse(&events)).await;
    let model = ChatDatabricks::new("databricks-claude", &server.uri(), &KEY.into()).unwrap();
    let stream = model.stream(&ask("Hi")).await.unwrap();
    let reply = language_models::collect_stream(stream).await.unwrap();
    assert!(matches!(&reply.content[0], ContentBlock::Reasoning(r) if r.reasoning == "Think"));
    assert_eq!(reply.text(), "Done");
    assert_eq!(reply.usage.unwrap().total_tokens, 5);
    let body = sent(&server, 0).await;
    assert_eq!(body["stream"], true);
    assert!(body.get("stream_options").is_none());
}

#[tokio::test]
async fn databricks_responses_api_through_the_ai_gateway() {
    let reply = json!({
        "id": "resp_1", "object": "response",
        "output": [
            {"type": "message", "id": "msg_1", "role": "assistant",
             "content": [{"type": "output_text", "text": "Hello", "annotations": []}]},
            {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "f", "arguments": "{\"a\":1}"}
        ],
        "usage": {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3}
    });
    let server = serve(
        "/ai-gateway/mlflow/v1/responses",
        Some(KEY),
        ResponseTemplate::new(200).set_body_json(reply),
    )
    .await;
    let model = ChatDatabricks::with_auth(
        "ep",
        &server.uri(),
        DatabricksAuth::Pat(KEY.into()),
        Route::AiGateway,
        None,
    )
    .unwrap()
    .with_responses_api(true)
    .with_max_tokens(7);
    let mut request = ask("Hi");
    request.tools = vec![langchain_core::tools::ToolDefinition {
        name: "f".into(),
        description: "does f".into(),
        parameters: json!({"type": "object"}),
    }];
    let message = model.generate(&request).await.unwrap();
    assert_eq!(message.text(), "Hello");
    assert_eq!(message.tool_calls().next().unwrap().args, json!({"a": 1}));
    assert_eq!(message.id.as_deref(), Some("resp_1"));
    let body = sent(&server, 0).await;
    assert_eq!(body["input"], json!([{"content": "Hi", "role": "user"}]));
    assert_eq!(
        body["tools"],
        json!([{"type": "function", "name": "f", "description": "does f", "parameters": {"type": "object"}}])
    );
    assert!(body.get("max_tokens").is_none(), "{body}");
}

#[tokio::test]
async fn databricks_oauth_m2m_and_azure_service_principal() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/oidc/.well-known/oauth-authorization-server"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(
                json!({"token_endpoint": format!("{}/oidc/v1/token", server.uri())}),
            ),
        )
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/oidc/v1/token"))
        .and(header("authorization", "Basic aWQ6c2VjcmV0"))
        .and(body_string_contains("scope=all-apis"))
        .respond_with(ResponseTemplate::new(200).set_body_json(
            json!({"access_token": "tok", "token_type": "Bearer", "expires_in": 3600}),
        ))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/serving-endpoints/chat/completions"))
        .and(header("authorization", "Bearer tok"))
        .respond_with(completion(json!({"role": "assistant", "content": "ok"}), "stop"))
        .mount(&server)
        .await;
    // The discovery URL comes from the host metadata, as in the SDK.
    Mock::given(method("GET"))
        .and(path("/.well-known/databricks-config"))
        .respond_with(ResponseTemplate::new(200).set_body_json(
            json!({"oidc_endpoint": format!("{}/oidc", server.uri()), "workspace_id": "1"}),
        ))
        .mount(&server)
        .await;
    let config = DatabricksConfig {
        host: Some(server.uri()),
        client_id: Some("id".into()),
        client_secret: Some("secret".into()),
        ..DatabricksConfig::default()
    };
    let auth = DatabricksAuth::from_config(&config).await.unwrap();
    let model = ChatDatabricks::with_auth("ep", &server.uri(), auth, Route::ServingEndpoints, None)
        .unwrap();
    assert_eq!(model.generate(&ask("Hi")).await.unwrap().text(), "ok");
    assert_eq!(model.generate(&ask("Hi")).await.unwrap().text(), "ok");
    let token_calls = server
        .received_requests()
        .await
        .unwrap()
        .iter()
        .filter(|r| r.url.path() == "/oidc/v1/token")
        .count();
    assert_eq!(token_calls, 1);

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/tenant/oauth2/token"))
        .and(body_string_contains("resource=2ff814a6"))
        .respond_with(ResponseTemplate::new(200).set_body_json(
            json!({"access_token": "ws", "token_type": "Bearer", "expires_in": "3600"}),
        ))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/tenant/oauth2/token"))
        .and(body_string_contains("resource=https%3A%2F%2Fmanagement.core.windows.net%2F"))
        .respond_with(ResponseTemplate::new(200).set_body_json(
            json!({"access_token": "mgmt", "token_type": "Bearer", "expires_in": 3600}),
        ))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/serving-endpoints/chat/completions"))
        .and(header("authorization", "Bearer ws"))
        .and(header("x-databricks-azure-sp-management-token", "mgmt"))
        .and(header("x-databricks-azure-workspace-resource-id", "/sub/rg/ws"))
        .respond_with(completion(json!({"role": "assistant", "content": "az"}), "stop"))
        .mount(&server)
        .await;
    // A host outside the Azure DNS zones has no Azure environment: Python's
    // `cfg.arm_environment.active_directory_endpoint` raises, even with a
    // workspace resource id.
    let mut config = DatabricksConfig {
        host: Some(server.uri()),
        azure_client_id: Some("aid".into()),
        azure_client_secret: Some("asecret".into()),
        azure_tenant_id: Some("tenant".into()),
        azure_workspace_resource_id: Some("/sub/rg/ws".into()),
        azure_aad_endpoint: Some(format!("{}/", server.uri())),
        ..DatabricksConfig::default()
    };
    let error = DatabricksAuth::from_config(&config).await.err().unwrap();
    assert!(
        error.to_string().contains("azure-client-secret")
            && error
                .to_string()
                .contains("'NoneType' object has no attribute 'active_directory_endpoint'"),
        "{error}"
    );
    config.host = Some("https://adb-1.azuredatabricks.net".into());
    let auth = DatabricksAuth::from_config(&config).await.unwrap();
    let model = ChatDatabricks::with_auth("ep", &server.uri(), auth, Route::ServingEndpoints, None)
        .unwrap();
    assert_eq!(model.generate(&ask("Hi")).await.unwrap().text(), "az");
}

#[tokio::test]
async fn azure_ai_token_credentials_api_version_and_project_endpoint() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/openai/v1/responses"))
        .and(query_param("api-version", "preview"))
        .and(header("authorization", "Bearer entra"))
        .and(header("x-ms-useragent", "langchain-azure-ai"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "resp_1", "object": "response", "status": "completed", "model": "gpt",
            "output": [{"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": "ok", "annotations": []}]}],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
        })))
        .mount(&server)
        .await;
    let token = AzureAiCredential::Token(Arc::new(StaticToken::new("entra".into())));
    let model = AzureAiOpenAiApiChatModel::from_options(AzureAiOptions {
        model: Some("gpt".into()),
        endpoint: Some(format!("{}/openai/v1", server.uri())),
        credential: Some(token.clone()),
        api_version: Some("preview".into()),
        ..AzureAiOptions::default()
    })
    .unwrap();
    assert_eq!(model.generate(&ask("Hi")).await.unwrap().text(), "ok");

    // A project endpoint: `{project}/openai/v1`, the Responses API.
    let project = format!("{}/api/projects/p", server.uri());
    Mock::given(method("POST"))
        .and(path("/api/projects/p/openai/v1/responses"))
        .and(header("authorization", "Bearer entra"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "resp_2", "object": "response", "status": "completed", "model": "gpt",
            "output": [{"type": "message", "id": "msg_2", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": "proj", "annotations": []}]}]
        })))
        .mount(&server)
        .await;
    let model = AzureAiOpenAiApiChatModel::from_options(AzureAiOptions {
        model: Some("gpt".into()),
        project_endpoint: Some(project.clone()),
        credential: Some(token),
        ..AzureAiOptions::default()
    })
    .unwrap();
    assert_eq!(model.generate(&ask("Hi")).await.unwrap().text(), "proj");

    let error = AzureAiOpenAiApiChatModel::from_options(AzureAiOptions {
        model: Some("gpt".into()),
        project_endpoint: Some(project.clone()),
        credential: Some(AzureAiCredential::ApiKey(KEY.into())),
        ..AzureAiOptions::default()
    })
    .err()
    .unwrap();
    assert!(error.to_string().contains("must be a `TokenCredential`"), "{error}");
    let error = AzureAiOpenAiApiChatModel::from_options(AzureAiOptions {
        model: Some("gpt".into()),
        project_endpoint: Some(project),
        endpoint: Some(server.uri()),
        ..AzureAiOptions::default()
    })
    .err()
    .unwrap();
    assert!(error.to_string().contains("Both `project_endpoint` and `endpoint`"), "{error}");
}

#[tokio::test]
async fn azure_client_secret_credential_fetches_entra_tokens() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/t/oauth2/v2.0/token"))
        .and(body_string_contains("scope=https%3A%2F%2Fai.azure.com%2F.default"))
        .and(body_string_contains("client_id=c"))
        .respond_with(ResponseTemplate::new(200).set_body_json(
            json!({"access_token": "e1", "token_type": "Bearer", "expires_in": 3600}),
        ))
        .mount(&server)
        .await;
    let credential = AzureClientSecretCredential::with_authority(
        &server.uri(),
        "t",
        "c",
        &"s".into(),
        langchain_community::chat_models::azure_ai::FOUNDRY_SCOPE,
    )
    .unwrap();
    let token = langchain_http::TokenSource::token(&credential).await.unwrap();
    assert_eq!(token.expose(), "e1");
}

#[tokio::test]
async fn nvidia_checks_image_detail() {
    let server = serve("/chat/completions", Some(KEY), text_reply("ok")).await;
    let model = ChatNvidia::with_config(
        "meta/llama-3.2-11b-vision-instruct",
        &KEY.into(),
        HttpConfig::new(server.uri()),
    )
    .unwrap();
    let image = DataContent {
        url: Some("https://example.com/a.png".into()),
        extras: [("detail".to_owned(), json!("ultra"))].into_iter().collect(),
        ..DataContent::default()
    };
    let request = ChatRequest::new(vec![Message::Human {
        content: vec![ContentBlock::text("What?"), ContentBlock::Image(image)],
        id: None,
        name: None,
        additional_kwargs: Default::default(),
        response_metadata: Default::default(),
    }]);
    let error = model.generate(&request).await.unwrap_err();
    assert_eq!(
        error.to_string(),
        "invalid input: Invalid detail value: 'ultra'. Must be one of 'auto', 'low', or 'high'. "
    );
    assert!(model.stream(&request).await.is_err());
}

#[tokio::test]
async fn databricks_metadata_service_and_file_oidc() {
    let server = MockServer::start().await;
    let expires =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs()
            + 3600;
    Mock::given(method("GET"))
        .and(path("/metadata"))
        .and(header("x-databricks-metadata-version", "1"))
        .and(header("x-databricks-host", server.uri().as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_json(
            json!({"access_token": "meta", "token_type": "Bearer", "expires_on": expires}),
        ))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/serving-endpoints/chat/completions"))
        .and(header("authorization", "Bearer meta"))
        .respond_with(completion(json!({"role": "assistant", "content": "m"}), "stop"))
        .mount(&server)
        .await;
    let config = DatabricksConfig {
        host: Some(server.uri()),
        metadata_service_url: Some(format!("{}/metadata", server.uri())),
        ..DatabricksConfig::default()
    };
    let auth = DatabricksAuth::from_config(&config).await.unwrap();
    assert_eq!(auth.auth_type(), "metadata-service");
    let model = ChatDatabricks::with_auth("ep", &server.uri(), auth, Route::ServingEndpoints, None)
        .unwrap();
    assert_eq!(model.generate(&ask("Hi")).await.unwrap().text(), "m");

    // file-oidc: the ID token is exchanged (RFC 8693) at the token endpoint
    // that the host metadata names.
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/.well-known/databricks-config"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"oidc_endpoint": format!("{}/oidc", server.uri())})),
        )
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/oidc/.well-known/oauth-authorization-server"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "authorization_endpoint": format!("{}/oidc/v1/authorize", server.uri()),
            "token_endpoint": format!("{}/oidc/v1/token", server.uri()),
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/oidc/v1/token"))
        .and(body_string_contains(
            "grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Atoken-exchange&scope=all-apis\
             &subject_token_type=urn%3Aietf%3Aparams%3Aoauth%3Atoken-type%3Ajwt\
             &subject_token=id.jwt&client_id=sp",
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(
            json!({"access_token": "fed", "token_type": "Bearer", "expires_in": 3600}),
        ))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/serving-endpoints/chat/completions"))
        .and(header("authorization", "Bearer fed"))
        .respond_with(completion(json!({"role": "assistant", "content": "f"}), "stop"))
        .mount(&server)
        .await;
    let file = std::env::temp_dir().join(format!("oidc-{}.jwt", std::process::id()));
    std::fs::write(&file, "id.jwt\n").unwrap();
    let config = DatabricksConfig {
        host: Some(server.uri()),
        client_id: Some("sp".into()),
        oidc_token_env: Some("LANGCHAIN_TEST_UNSET_OIDC_VARIABLE".into()),
        oidc_token_filepath: Some(file.display().to_string()),
        ..DatabricksConfig::default()
    };
    let auth = DatabricksAuth::from_config(&config).await.unwrap();
    assert_eq!(auth.auth_type(), "file-oidc");
    let model = ChatDatabricks::with_auth("ep", &server.uri(), auth, Route::ServingEndpoints, None)
        .unwrap();
    assert_eq!(model.generate(&ask("Hi")).await.unwrap().text(), "f");
    std::fs::remove_file(&file).unwrap();

    // Nothing configured: the SDK's error.
    let error = DatabricksAuth::from_config(&DatabricksConfig {
        host: Some(server.uri()),
        auth_type: Some("pat".into()),
        ..DatabricksConfig::default()
    })
    .await
    .unwrap_err();
    assert!(error.to_string().contains("cannot configure default credentials"), "{error}");
}

#[tokio::test]
async fn databricks_streamed_tool_calls_keep_their_own_blocks() {
    let body = [
        json!({"choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hi"}}]}),
        json!({"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "id": "c0", "type": "function", "function": {"name": "a", "arguments": "{\"x\""}}]}}]}),
        json!({"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": ": 1}"}},
            {"index": 1, "id": "c1", "type": "function", "function": {"name": "b", "arguments": "{}"}}]}}]}),
        json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]}),
    ]
    .iter()
    .map(|c| format!("data: {c}\n\n"))
    .collect::<String>()
        + "data: [DONE]\n\n";
    let server = serve(
        "/serving-endpoints/chat/completions",
        Some(KEY),
        ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"),
    )
    .await;
    let model = ChatDatabricks::new("databricks-llama", &server.uri(), &KEY.into()).unwrap();
    let stream = model.stream(&ask("Hi")).await.unwrap();
    let message = language_models::collect_stream(stream).await.unwrap();
    assert_eq!(message.text(), "Hi");
    let calls: Vec<_> = message.tool_calls().map(|c| (c.name.clone(), c.args.clone())).collect();
    assert_eq!(calls, [("a".to_owned(), json!({"x": 1})), ("b".to_owned(), json!({}))]);
}

#[tokio::test]
async fn azure_ai_builtin_tool_headers_and_managed_identity() {
    use langchain_community::chat_models::azure_ai::{BuiltinTool, DefaultAzureCredential};
    let mut options = AzureAiOptions {
        extra_headers: vec![("x-ms-oai-image-generation-deployment".into(), "mine".into())],
        ..AzureAiOptions::default()
    };
    let tool = BuiltinTool::image_generation(
        Some("gpt-image-1"),
        None,
        serde_json::Map::from_iter([("size".to_owned(), json!("auto"))]),
    );
    let payloads = options.bind_builtin_tools(&[tool]);
    assert_eq!(
        payloads,
        [json!({"type": "image_generation", "model": "gpt-image-1", "size": "auto"})]
    );
    // The caller's `extra_headers` win over the tool's.
    assert_eq!(
        options.extra_headers,
        [("x-ms-oai-image-generation-deployment".to_owned(), "mine".to_owned())]
    );
    let mut options = AzureAiOptions::default();
    options.bind_builtin_tools(&[BuiltinTool::image_generation(
        Some("m"),
        Some("dep"),
        Default::default(),
    )]);
    assert_eq!(
        options.extra_headers,
        [("x-ms-oai-image-generation-deployment".to_owned(), "dep".to_owned())]
    );

    // Managed identity through IMDS, when nothing earlier in the chain is
    // configured on this machine.
    let configured = [
        "AZURE_CLIENT_SECRET",
        "AZURE_USERNAME",
        "AZURE_FEDERATED_TOKEN_FILE",
        "IDENTITY_ENDPOINT",
        "MSI_ENDPOINT",
        "AZURE_TOKEN_CREDENTIALS",
        "AZURE_CLIENT_CERTIFICATE_PATH",
    ]
    .iter()
    .any(|v| std::env::var_os(v).is_some());
    if configured {
        return;
    }
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/metadata/identity/oauth2/token"))
        .and(query_param("api-version", "2018-02-01"))
        .and(query_param("resource", "https://ai.azure.com"))
        .and(header("metadata", "true"))
        .respond_with(ResponseTemplate::new(200).set_body_json(
            json!({"access_token": "mi", "expires_in": "3599", "token_type": "Bearer"}),
        ))
        .mount(&server)
        .await;
    let credential =
        DefaultAzureCredential::new(FOUNDRY).unwrap().with_imds_authority(server.uri());
    let token = langchain_http::TokenSource::token(&credential).await.unwrap();
    assert_eq!(token.expose(), "mi");
}

const FOUNDRY: &str = "https://ai.azure.com/.default";

#[tokio::test]
async fn databricks_oidc_needs_a_discovery_url_and_skips_unknown_azure_zones() {
    let server = MockServer::start().await;
    // No host metadata and no discovery_url: no fallback endpoint is tried.
    let config = DatabricksConfig {
        host: Some(server.uri()),
        client_id: Some("id".into()),
        client_secret: Some("secret".into()),
        ..DatabricksConfig::default()
    };
    let error = DatabricksAuth::from_config(&config).await.unwrap_err().to_string();
    assert!(error.contains("oauth-m2m") && error.contains("discovery"), "{error}");
    // azure-cli is skipped for hosts of no Azure zone, so the chain ends.
    let config = DatabricksConfig {
        host: Some(server.uri()),
        auth_type: Some("azure-cli".into()),
        ..DatabricksConfig::default()
    };
    assert!(DatabricksAuth::from_config(&config).await.is_err());
}

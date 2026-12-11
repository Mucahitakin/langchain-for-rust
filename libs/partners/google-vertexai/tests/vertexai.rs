//! Vertex AI and Google credentials against a local server.

#![allow(clippy::unwrap_used)]

use aws_lc_rs::encoding::AsDer;
use aws_lc_rs::rsa::KeySize;
use aws_lc_rs::signature::{KeyPair, RSA_PKCS1_2048_8192_SHA256, RsaKeyPair, UnparsedPublicKey};
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use futures::StreamExt;
use langchain_core::language_models::collect_stream;
use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use langchain_google_vertexai::{
    ChatVertexAi, GoogleCredentials, HttpConfig, TaskType, VertexAiEmbeddings,
};
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

const MODEL_PATH: &str =
    "/projects/my-proj/locations/us-central1/publishers/google/models/gemini-x";
const TOKEN: &str = "ya29.test-access-token-0123";

fn model(server: &MockServer, credentials: &GoogleCredentials) -> ChatVertexAi {
    let config = HttpConfig::new(server.uri());
    // Cloud Storage on the same mock server, never the real one.
    let storage = HttpConfig::new(format!("{}/storage/v1", server.uri()));
    ChatVertexAi::with_config("gemini-x", "my-proj", "us-central1", credentials, config)
        .unwrap()
        .with_storage_config(storage)
        .unwrap()
}

fn static_token() -> GoogleCredentials {
    GoogleCredentials::from_access_token(TOKEN.into())
}

fn text_reply(text: &str) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2},
        "modelVersion": "gemini-x-001",
        "responseId": "resp-1"
    }))
}

async fn serve_chat(token: &str, response: ResponseTemplate) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!("{MODEL_PATH}:generateContent")))
        .and(header("authorization", format!("Bearer {token}").as_str()))
        .respond_with(response)
        .mount(&server)
        .await;
    server
}

async fn sent(server: &MockServer, n: usize) -> Value {
    server.received_requests().await.unwrap()[n].body_json().unwrap()
}

#[tokio::test]
async fn generates_with_a_static_token() {
    let server = serve_chat(TOKEN, text_reply("Hello")).await;
    let model = model(&server, &static_token());
    assert_eq!(model.provider(), "google_vertexai");
    assert!(model.supports_native_structured_output());
    let request = ChatRequest::new(vec![Message::system("Be brief"), Message::human("Hi")])
        .with_max_tokens(20);
    let reply = model.generate(&request).await.unwrap();
    assert_eq!(reply.text(), "Hello");
    assert_eq!(reply.stop_reason, Some(StopReason::EndTurn));
    assert_eq!(reply.usage.unwrap().total(), 6);
    assert_eq!(reply.model.as_deref(), Some("gemini-x-001"));
    let body = sent(&server, 0).await;
    assert_eq!(body["contents"], json!([{"role": "user", "parts": [{"text": "Hi"}]}]));
    assert_eq!(body["systemInstruction"]["parts"][0]["text"], "Be brief");
    assert_eq!(body["generationConfig"]["maxOutputTokens"], 20);
    // `_default_params` sends `candidate_count=n`, 1 by default.
    assert_eq!(body["generationConfig"]["candidateCount"], 1);
}

#[tokio::test]
async fn calls_tools_and_sends_the_raw_parts_back() {
    let call = json!({"functionCall": {"name": "weather", "args": {"city": "Oslo"}}, "thoughtSignature": "sig"});
    let response = ResponseTemplate::new(200).set_body_json(json!({
        "candidates": [{"content": {"role": "model", "parts": [call]}, "finishReason": "STOP"}]
    }));
    let server = serve_chat(TOKEN, response).await;
    let model = model(&server, &static_token());
    let tool = ToolDefinition {
        name: "weather".into(),
        description: "Weather in a city".into(),
        parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
    };
    let request = ChatRequest::new(vec![Message::human("Weather?")])
        .with_tools(vec![tool.clone()])
        .with_tool_choice(language_models::ToolChoice::Required);
    let reply = model.generate(&request).await.unwrap();
    assert_eq!(reply.stop_reason, Some(StopReason::ToolUse));
    let call_made = reply.tool_calls().next().unwrap().clone();
    assert_eq!(call_made.args, json!({"city": "Oslo"}));
    let first = sent(&server, 0).await;
    assert_eq!(first["tools"][0]["functionDeclarations"][0]["name"], "weather");
    assert_eq!(first["toolConfig"]["functionCallingConfig"]["mode"], "ANY");

    let followup = ChatRequest::new(vec![
        Message::human("Weather?"),
        Message::Ai(reply),
        Message::Tool(ToolMessage {
            tool_call_id: call_made.id,
            name: "weather".into(),
            content: "sunny".into(),
            content_blocks: Vec::new(),
            is_error: false,
            artifact: None,
            ..ToolMessage::default()
        }),
    ])
    .with_tools(vec![tool]);
    model.generate(&followup).await.unwrap();
    let body = sent(&server, 1).await;
    // The signature only survives through the provider block of this provider.
    assert_eq!(body["contents"][1]["parts"][0]["thoughtSignature"], "sig");
    // `ChatVertexAI`: text that is not a JSON object goes under `content`.
    assert_eq!(
        body["contents"][2]["parts"][0]["functionResponse"]["response"],
        json!({"content": "sunny"})
    );
}

#[tokio::test]
async fn streams_from_the_sse_endpoint() {
    let events = [
        json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "Hel"}]}}]}),
        json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "lo"}]}, "finishReason": "STOP"}],
               "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 2}}),
    ];
    let body: String = events.iter().map(|e| format!("data: {e}\r\n\r\n")).collect();
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!("{MODEL_PATH}:streamGenerateContent")))
        .and(wiremock::matchers::query_param("alt", "sse"))
        .and(header("authorization", format!("Bearer {TOKEN}").as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
        .mount(&server)
        .await;
    let model = model(&server, &static_token());
    let stream = model.stream(&ChatRequest::new(vec![Message::human("Hi")])).await.unwrap();
    let reply = collect_stream(stream).await.unwrap();
    assert_eq!(reply.text(), "Hello");
    assert_eq!(reply.usage.unwrap().total(), 3);
    // `_prepare_params(stream=True)` drops `candidate_count`.
    assert!(sent(&server, 0).await.get("generationConfig").is_none());
}

/// A token endpoint that checks the signed assertion against `public_key`.
struct JwtExchange {
    public_key: Vec<u8>,
    audience: String,
}

impl Respond for JwtExchange {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        let body = String::from_utf8(request.body.clone()).unwrap();
        assert!(body.contains("grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Ajwt-bearer"));
        let assertion = body.split('&').find_map(|f| f.strip_prefix("assertion=")).unwrap();
        let (input, signature) = assertion.rsplit_once('.').unwrap();
        let signature = URL_SAFE_NO_PAD.decode(signature).unwrap();
        let key = UnparsedPublicKey::new(&RSA_PKCS1_2048_8192_SHA256, &self.public_key);
        if key.verify(input.as_bytes(), &signature).is_err() {
            return ResponseTemplate::new(400).set_body_json(json!({"error": "invalid_grant"}));
        }
        let (header, claims) = input.split_once('.').unwrap();
        let header: Value =
            serde_json::from_slice(&URL_SAFE_NO_PAD.decode(header).unwrap()).unwrap();
        let claims: Value =
            serde_json::from_slice(&URL_SAFE_NO_PAD.decode(claims).unwrap()).unwrap();
        assert_eq!(header["alg"], "RS256");
        assert_eq!(header["kid"], "key-1");
        assert_eq!(claims["iss"], "bot@my-proj.iam.gserviceaccount.com");
        assert_eq!(claims["aud"], self.audience.as_str());
        assert_eq!(claims["scope"], "https://www.googleapis.com/auth/cloud-platform");
        let lifetime = claims["exp"].as_u64().unwrap() - claims["iat"].as_u64().unwrap();
        assert_eq!(lifetime, 3600);
        ResponseTemplate::new(200).set_body_json(json!({
            "access_token": TOKEN, "expires_in": 3599, "token_type": "Bearer"
        }))
    }
}

/// A fresh 2048-bit key, so no private key is kept in the repository.
fn test_key() -> (String, Vec<u8>) {
    let key = RsaKeyPair::generate(KeySize::Rsa2048).unwrap();
    let der = key.as_der().unwrap();
    let encoded = STANDARD.encode(der.as_ref());
    let lines: Vec<&str> =
        encoded.as_bytes().chunks(64).map(|line| std::str::from_utf8(line).unwrap()).collect();
    let pem =
        format!("-----BEGIN PRIVATE KEY-----\n{}\n-----END PRIVATE KEY-----\n", lines.join("\n"));
    (pem, key.public_key().as_ref().to_vec())
}

#[tokio::test]
async fn exchanges_a_service_account_assertion_once() {
    let server = serve_chat(TOKEN, text_reply("Hi")).await;
    let (pem, public_key) = test_key();
    let token_uri = format!("{}/token", server.uri());
    Mock::given(method("POST"))
        .and(path("/token"))
        .and(header("content-type", "application/x-www-form-urlencoded"))
        .respond_with(JwtExchange { public_key, audience: token_uri.clone() })
        .expect(1)
        .mount(&server)
        .await;
    let key = json!({
        "type": "service_account",
        "project_id": "my-proj",
        "private_key_id": "key-1",
        "private_key": pem,
        "client_email": "bot@my-proj.iam.gserviceaccount.com",
        "token_uri": token_uri,
    });
    let dir = std::env::temp_dir().join(format!("lc-vertex-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("key.json");
    std::fs::write(&file, key.to_string()).unwrap();
    let credentials = GoogleCredentials::from_file(&file).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(credentials.project_id(), Some("my-proj"));
    let debug = format!("{credentials:?}");
    assert!(debug.contains("service_account") && !debug.contains("PRIVATE"), "{debug}");

    let model = model(&server, &credentials);
    // Concurrent requests share one exchange.
    let request = ChatRequest::new(vec![Message::human("Hi")]);
    let (a, b) = tokio::join!(model.generate(&request), model.generate(&request));
    assert_eq!(a.unwrap().text(), "Hi");
    assert_eq!(b.unwrap().text(), "Hi");
    model.generate(&request).await.unwrap();
}

#[tokio::test]
async fn a_rejected_assertion_is_an_error_without_secrets() {
    let server = MockServer::start().await;
    Mock::given(path("/token"))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({"error": "invalid_grant"})))
        .mount(&server)
        .await;
    let (pem, _) = test_key();
    let key = json!({
        "type": "service_account", "private_key": pem, "client_email": "bot@x",
        "token_uri": format!("{}/token", server.uri()),
    });
    let credentials = GoogleCredentials::from_json(&key.to_string()).unwrap();
    let error = model(&server, &credentials)
        .generate(&ChatRequest::new(vec![Message::human("Hi")]))
        .await
        .unwrap_err();
    assert!(
        matches!(&error, Error::Provider { provider, status: Some(400), .. } if provider == "google_auth")
    );
    assert!(!format!("{error:?}").contains("PRIVATE"));
}

#[tokio::test]
async fn refreshes_authorized_user_tokens_without_leaking_them() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/token"))
        .and(wiremock::matchers::body_string_contains("grant_type=refresh_token"))
        .and(wiremock::matchers::body_string_contains("refresh_token=1%2F%2Frefresh-secret"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"access_token": TOKEN, "expires_in": 3600})),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("{MODEL_PATH}:generateContent")))
        .respond_with(ResponseTemplate::new(403).set_body_json(json!({
            "error": {"code": 403, "message": format!("token {TOKEN} lacks permission"), "status": "PERMISSION_DENIED"}
        })))
        .mount(&server)
        .await;
    let file = json!({
        "type": "authorized_user", "client_id": "cid", "client_secret": "client-secret-x",
        "refresh_token": "1//refresh-secret", "quota_project_id": "quota-proj",
        "token_uri": format!("{}/token", server.uri()),
    });
    let credentials = GoogleCredentials::from_json(&file.to_string()).unwrap();
    assert_eq!(credentials.project_id(), Some("quota-proj"));
    let model = model(&server, &credentials);
    let error = model.generate(&ChatRequest::new(vec![Message::human("Hi")])).await.unwrap_err();
    let shown = format!("{error} {error:?}");
    assert!(shown.contains("[REDACTED]") && !shown.contains(TOKEN), "{shown}");
    let error = match model.stream(&ChatRequest::new(vec![Message::human("Hi")])).await {
        Err(error) => error,
        Ok(stream) => stream.collect::<Vec<_>>().await.into_iter().find_map(Result::err).unwrap(),
    };
    assert!(!format!("{error:?}").contains(TOKEN));
}

#[tokio::test]
async fn uses_the_metadata_server() {
    let server = serve_chat(TOKEN, text_reply("Hi")).await;
    Mock::given(method("GET"))
        .and(path("/computeMetadata/v1/instance/service-accounts/default/token"))
        .and(header("metadata-flavor", "Google"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "access_token": TOKEN, "expires_in": 3000, "token_type": "Bearer"
        })))
        .expect(1)
        .mount(&server)
        .await;
    let config = HttpConfig::new(format!("{}/computeMetadata/v1", server.uri()));
    let credentials = GoogleCredentials::metadata_server_at(config).unwrap();
    let model = model(&server, &credentials);
    let request = ChatRequest::new(vec![Message::human("Hi")]);
    model.generate(&request).await.unwrap();
    model.generate(&request).await.unwrap();
    assert_eq!(credentials.access_token().await.unwrap().expose(), TOKEN);
}

#[tokio::test]
async fn short_lived_metadata_tokens_are_renewed() {
    let server = MockServer::start().await;
    Mock::given(path("/computeMetadata/v1/instance/service-accounts/default/token"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"access_token": TOKEN, "expires_in": 10})),
        )
        .expect(2)
        .mount(&server)
        .await;
    let config = HttpConfig::new(format!("{}/computeMetadata/v1", server.uri()));
    let credentials = GoogleCredentials::metadata_server_at(config).unwrap();
    credentials.access_token().await.unwrap();
    credentials.access_token().await.unwrap();
}

struct EmbedReply;

impl Respond for EmbedReply {
    fn respond(&self, request: &Request) -> ResponseTemplate {
        let body: Value = request.body_json().unwrap();
        let predictions: Vec<Value> = body["instances"]
            .as_array()
            .unwrap()
            .iter()
            .map(|i| json!({"embeddings": {"values": [i["content"].as_str().unwrap().len(), 1.0], "statistics": {}}}))
            .collect();
        ResponseTemplate::new(200).set_body_json(json!({"predictions": predictions}))
    }
}

#[tokio::test]
async fn embeds_in_batches_with_task_types() {
    let server = MockServer::start().await;
    let route = "/projects/my-proj/locations/europe-west4/publishers/google/models/text-embedding-005:predict";
    Mock::given(method("POST"))
        .and(path(route))
        .and(header("authorization", format!("Bearer {TOKEN}").as_str()))
        .respond_with(EmbedReply)
        .mount(&server)
        .await;
    let embeddings = VertexAiEmbeddings::with_config(
        "text-embedding-005",
        "my-proj",
        "europe-west4",
        &static_token(),
        HttpConfig::new(server.uri()),
    )
    .unwrap()
    .with_batch_size(2)
    .with_dimensions(256);
    let texts: Vec<String> = ["a", "bb", "ccc"].map(String::from).to_vec();
    let vectors = embeddings.embed_documents(&texts).await.unwrap();
    assert_eq!(vectors, vec![vec![1.0, 1.0], vec![2.0, 1.0], vec![3.0, 1.0]]);
    assert_eq!(embeddings.embed_query("dddd").await.unwrap(), vec![4.0, 1.0]);
    let first = sent(&server, 0).await;
    assert_eq!(first["instances"][0], json!({"content": "a", "task_type": "RETRIEVAL_DOCUMENT"}));
    assert_eq!(first["parameters"], json!({"outputDimensionality": 256}));
    let query = sent(&server, 2).await;
    assert_eq!(query["instances"][0]["task_type"], "RETRIEVAL_QUERY");

    let clustering = embeddings.with_task_type(TaskType::Clustering);
    clustering.embed_query("x").await.unwrap();
    assert_eq!(sent(&server, 3).await["instances"][0]["task_type"], "CLUSTERING");
}

#[test]
fn rejects_names_that_would_change_the_url() {
    let credentials = static_token();
    assert!(
        ChatVertexAi::new("gemini-x", "my-proj", "us-central1.evil.com/", &credentials).is_err()
    );
    assert!(ChatVertexAi::new("gemini-x", "../other", "us-central1", &credentials).is_err());
    assert!(ChatVertexAi::new("a/b:x", "my-proj", "us-central1", &credentials).is_err());
    assert!(ChatVertexAi::new("gemini-x", "my-proj", "global", &credentials).is_ok());
}

#[tokio::test]
async fn data_blocks_go_as_chat_vertex_ai_sends_them() {
    use langchain_core::messages::DataContent;
    let server = serve_chat(TOKEN, text_reply("ok")).await;
    // `load_gapic_part` types a `gs://` image from its GCS metadata.
    Mock::given(method("GET"))
        .and(path("/storage/v1/b/b/o/dir%2Fa.png"))
        .and(header("authorization", format!("Bearer {TOKEN}").as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "bucket": "b", "name": "dir/a.png", "contentType": "image/webp"})))
        .mount(&server)
        .await;
    let model = model(&server, &static_token());
    let blocks = vec![
        ContentBlock::image_url("gs://b/dir/a.png"),
        ContentBlock::image_url("data:image/jpeg;base64,/9j/"),
        ContentBlock::image_base64("image/png", "AAAA"),
        ContentBlock::Audio(DataContent::from_url("gs://b/a.mp3")),
        ContentBlock::Video(DataContent::from_url("gs://b/v.mp4").with_mime_type("video/mp4")),
        ContentBlock::File(DataContent::from_base64("application/pdf", "JVBE")),
        ContentBlock::File(DataContent { base64: Some("JVBE".into()), ..Default::default() }),
    ];
    model.generate(&ChatRequest::new(vec![Message::human_blocks(blocks)])).await.unwrap();
    let posts = |requests: Vec<wiremock::Request>| {
        requests.into_iter().filter(|r| r.method.as_str() == "POST").collect::<Vec<_>>()
    };
    assert_eq!(
        posts(server.received_requests().await.unwrap())[0].body_json::<Value>().unwrap()["contents"]
            [0]["parts"],
        json!([
            {"fileData": {"mimeType": "image/webp", "fileUri": "gs://b/dir/a.png"}},
            {"inlineData": {"mimeType": "image/jpeg", "data": "/9j/"}},
            {"inlineData": {"mimeType": "image/png", "data": "AAAA"}},
            {"fileData": {"mimeType": "audio/mpeg", "fileUri": "gs://b/a.mp3"}},
            {"fileData": {"mimeType": "video/mp4", "fileUri": "gs://b/v.mp4"}},
            {"inlineData": {"mimeType": "application/pdf", "data": "JVBE"}},
            {"inlineData": {"data": "JVBE"}},
        ])
    );
    // LangChain's `ChatVertexAI` takes no file ids.
    let id = ContentBlock::File(DataContent::from_file_id("files/abc"));
    let error = model.generate(&ChatRequest::new(vec![Message::human_blocks(vec![id])])).await;
    assert!(error.unwrap_err().to_string().contains("source_type must be url or base64"));
    assert_eq!(posts(server.received_requests().await.unwrap()).len(), 1);
    assert!(model.supports_media("audio/wav"));
    // Chat Completions `image_url` blocks go through `load_gapic_part` too.
    let image_url = |url: &str| {
        ContentBlock::try_from(json!({"type": "image_url", "image_url": {"url": url}})).unwrap()
    };
    let blocks = vec![
        image_url("https://x.test/a"),
        image_url("https://x.test/a.gif"),
        image_url("data:image/png;base64,iVBORw0KGgo="),
        image_url("data:application/pdf;base64,JVBE"),
    ];
    model.generate(&ChatRequest::new(vec![Message::human_blocks(blocks)])).await.unwrap();
    assert_eq!(
        posts(server.received_requests().await.unwrap())[1].body_json::<Value>().unwrap()["contents"]
            [0]["parts"],
        json!([
            {"fileData": {"mimeType": "application/octet-stream", "fileUri": "https://x.test/a"}},
            {"fileData": {"mimeType": "image/gif", "fileUri": "https://x.test/a.gif"}},
            {"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}},
            {"inlineData": {"mimeType": "application/pdf", "data": "JVBE"}},
        ])
    );
    for (url, error) in [
        ("data:text/plain,hi", "Error in b64 encoded image"),
        // Bytes no `PIL.Image.open` plugin accepts.
        ("data:image/png;base64,AAAA", "cannot identify image file"),
        ("nowhere", "Instead got 'nowhere'."),
    ] {
        let request = ChatRequest::new(vec![Message::human_blocks(vec![image_url(url)])]);
        let message = model.generate(&request).await.unwrap_err().to_string();
        assert!(message.contains(error), "{message}");
    }
}

#[tokio::test]
async fn sends_thinking_settings_one_tool_labels_and_a_full_cache_name() {
    let server = serve_chat(TOKEN, text_reply("ok")).await;
    let settings: langchain_google_vertexai::GeminiSettings = serde_json::from_value(json!({
        "top_k": 20, "seed": 3, "labels": {"team": "a"},
        "safety_settings": {"HARM_CATEGORY_HATE_SPEECH": "BLOCK_LOW_AND_ABOVE"},
        "tools": [{"google_search": {}}, {"code_execution": {}}]
    }))
    .unwrap();
    let model = model(&server, &static_token())
        .with_thinking_budget(128)
        .with_include_thoughts(true)
        .with_settings(settings)
        .unwrap();
    let mut request = ChatRequest::new(vec![Message::human("h")]);
    request.tools = vec![ToolDefinition {
        name: "t".into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    }];
    model.generate(&request).await.unwrap();
    let body = sent(&server, 0).await;
    assert_eq!(
        body["generationConfig"]["thinkingConfig"],
        json!({"thinkingBudget": 128, "includeThoughts": true})
    );
    assert_eq!(body["generationConfig"]["topK"], 20);
    assert_eq!(body["generationConfig"]["seed"], 3);
    assert_eq!(body["labels"], json!({"team": "a"}));
    assert_eq!(
        body["safetySettings"],
        json!([{"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_LOW_AND_ABOVE"}])
    );
    assert_eq!(
        body["tools"],
        json!([{
            "googleSearch": {},
            "codeExecution": {},
            "functionDeclarations": [{"name": "t", "description": "d",
                                      "parametersJsonSchema": {"type": "object"}}]
        }])
    );

    let mut request = ChatRequest::new(vec![Message::human("h")]);
    request.provider_options.insert("google_vertexai".into(), json!({"cached_content": "abc"}));
    model.generate(&request).await.unwrap();
    let body = sent(&server, 1).await;
    assert_eq!(body["cachedContent"], "projects/my-proj/locations/us-central1/cachedContents/abc");
    assert!(body.get("tools").is_none());
}

#[tokio::test]
async fn sends_and_reads_logprobs_and_merges_tool_config_as_vertex_does() {
    let reply = ResponseTemplate::new(200).set_body_json(json!({
        "candidates": [{
            "content": {"role": "model", "parts": [{"text": "J'adore"}]},
            "finishReason": "STOP",
            "avgLogprobs": -0.5,
            "logprobsResult": {
                "chosenCandidates": [
                    {"token": "J", "logProbability": -0.1},
                    {"token": "'", "logProbability": 0.5},
                    {"token": "adore", "logProbability": 0.0},
                    // The JSON wire leaves out proto3 defaults (0.0, "").
                    {"token": "!"},
                    {}
                ],
                "topCandidates": [
                    {"candidates": [{"token": "J", "logProbability": -0.1},
                                    {"token": "I", "logProbability": -2.0}]},
                    {"candidates": []},
                    {"candidates": [{"token": "adore", "logProbability": 0.0}]},
                    {"candidates": [{"token": "!"}]},
                    {"candidates": []}
                ]
            }
        }]
    }));
    let server = serve_chat(TOKEN, reply).await;
    let settings: langchain_google_vertexai::GeminiSettings = serde_json::from_value(json!({
        "logprobs": 1, "audio_timestamp": true,
        "tool_config": {"function_calling_config": {"mode": "NONE"}}
    }))
    .unwrap();
    let model = model(&server, &static_token()).with_settings(settings).unwrap();
    let mut request = ChatRequest::new(vec![Message::human("h")]);
    request.tools = vec![ToolDefinition {
        name: "t".into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    }];
    request.tool_choice = Some(langchain_core::language_models::ToolChoice::Auto);
    let message = model.generate(&request).await.unwrap();
    let body = sent(&server, 0).await;
    assert_eq!(body["generationConfig"]["responseLogprobs"], true);
    assert_eq!(body["generationConfig"]["logprobs"], 1);
    assert_eq!(body["generationConfig"]["audioTimestamp"], true);
    // Vertex AI sends the tool config instead of the tool choice.
    assert_eq!(body["toolConfig"], json!({"functionCallingConfig": {"mode": "NONE"}}));
    assert_eq!(message.response_metadata["avg_logprobs"], -0.5);
    assert_eq!(
        message.response_metadata["logprobs_result"],
        json!([
            {"token": "J", "logprob": -0.1, "top_logprobs": [{"token": "J", "logprob": -0.1}]},
            {"token": "adore", "logprob": 0.0, "top_logprobs": [{"token": "adore", "logprob": 0.0}]},
            {"token": "!", "logprob": 0.0, "top_logprobs": [{"token": "!", "logprob": 0.0}]},
            {"token": "", "logprob": 0.0, "top_logprobs": []}
        ])
    );
}

#[tokio::test]
async fn ignores_a_generation_config_as_chat_vertex_ai_does() {
    let server = serve_chat(TOKEN, text_reply("ok")).await;
    let model = model(&server, &static_token());
    let mut request = ChatRequest::new(vec![Message::human("h")]);
    // Not in `_allowed_params`, so the call's value is dropped.
    request.provider_options.insert(
        "google_vertexai".into(),
        json!({"generation_config": {"seed": 5, "response_modalities": ["NOPE"]}}),
    );
    model.generate(&request).await.unwrap();
    assert_eq!(sent(&server, 0).await["generationConfig"], json!({"candidateCount": 1}));
}

#[tokio::test]
async fn counts_tokens_with_the_count_tokens_api() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!("{MODEL_PATH}:countTokens")))
        .and(header("authorization", format!("Bearer {TOKEN}").as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"totalTokens": 7})))
        .mount(&server)
        .await;
    let chat = model(&server, &static_token());
    assert_eq!(chat.get_num_tokens("Hello").await.unwrap(), 7);
    let full = MODEL_PATH.trim_start_matches('/');
    assert_eq!(
        sent(&server, 0).await,
        json!({"model": full, "contents": [{"role": "user", "parts": [{"text": "Hello"}]}]})
    );
    // One call for all messages; the system message is not counted.
    let messages = [Message::system("Be brief."), Message::human("Hi"), Message::ai("Hello")];
    assert_eq!(chat.get_num_tokens_from_messages(&messages, Some(&[])).await.unwrap(), 7);
    assert_eq!(
        sent(&server, 1).await["contents"],
        json!([
            {"role": "user", "parts": [{"text": "Hi"}]},
            {"role": "model", "parts": [{"text": "Hello"}]}
        ])
    );
}

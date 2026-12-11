//! Generation settings, built-in tools, grounding and code execution against a
//! local server.

#![allow(clippy::unwrap_used)]

use langchain_core::messages::{Annotation, ServerToolCall, ServerToolStatus};
use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use langchain_google_genai::{ChatGoogleGenerativeAi, GeminiSettings, HttpConfig};
use serde_json::{Value, json};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const KEY: &str = "test-key-123";

async fn serve(model: &str, response: ResponseTemplate) -> (MockServer, ChatGoogleGenerativeAi) {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!("/models/{model}:generateContent")))
        .respond_with(response)
        .mount(&server)
        .await;
    let config = HttpConfig::new(server.uri());
    (server, ChatGoogleGenerativeAi::with_config(model, &KEY.into(), config).unwrap())
}

async fn sent(server: &MockServer) -> Value {
    server.received_requests().await.unwrap().last().unwrap().body_json().unwrap()
}

fn text_reply() -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}]
    }))
}

fn settings(value: Value) -> GeminiSettings {
    serde_json::from_value(value).unwrap()
}

fn tool() -> ToolDefinition {
    ToolDefinition {
        name: "t".into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    }
}

#[tokio::test]
async fn sends_sampling_safety_and_builtin_tools() {
    let (server, model) = serve("m", text_reply()).await;
    let model = model
        .with_settings(settings(json!({
            "top_p": 0.5, "top_k": 40, "seed": 7, "n": 1,
            "presence_penalty": 0.25, "frequency_penalty": -0.5,
            "response_modalities": ["TEXT", "IMAGE"],
            "safety_settings": {
                "HARM_CATEGORY_HARASSMENT": "BLOCK_NONE",
                "HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_ONLY_HIGH"
            },
            "tools": [{"google_search": {}}, {"url_context": {}}]
        })))
        .unwrap();
    let mut request = ChatRequest::new(vec![Message::system("s"), Message::human("h")]);
    request.tools = vec![tool()];
    // A per-call value wins over the model's.
    request.provider_options.insert("google_genai".into(), json!({"top_k": 3}));
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    let config = &body["generationConfig"];
    assert_eq!(config["topP"], 0.5);
    assert_eq!(config["topK"], 3);
    assert_eq!(config["seed"], 7);
    assert_eq!(config["candidateCount"], 1);
    assert_eq!(config["presencePenalty"], 0.25);
    assert_eq!(config["frequencyPenalty"], -0.5);
    assert_eq!(config["responseModalities"], json!(["TEXT", "IMAGE"]));
    assert_eq!(
        body["safetySettings"],
        json!([
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_ONLY_HIGH"}
        ])
    );
    assert_eq!(
        body["tools"],
        json!([
            {"googleSearch": {}},
            {"urlContext": {}},
            {"functionDeclarations": [{"name": "t", "description": "d",
                                       "parametersJsonSchema": {"type": "object"}}]}
        ])
    );
}

#[tokio::test]
async fn cached_content_leaves_out_tools_and_the_system_instruction() {
    let (server, model) = serve("m", text_reply()).await;
    let model =
        model.with_settings(settings(json!({"cached_content": "cachedContents/abc"}))).unwrap();
    let mut request = ChatRequest::new(vec![Message::system("s"), Message::human("h")]);
    request.tools = vec![tool()];
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(body["cachedContent"], "cachedContents/abc");
    assert!(body.get("tools").is_none());
    assert!(body.get("systemInstruction").is_none());
    assert!(body.get("toolConfig").is_none());
}

#[tokio::test]
async fn rejects_out_of_range_settings_and_labels() {
    let (_server, model) = serve("m", text_reply()).await;
    let error = model.clone().with_settings(settings(json!({"top_p": 2.0}))).err().unwrap();
    assert!(error.to_string().contains("top_p must be in the range [0.0, 1.0]"));
    let mut request = ChatRequest::new(vec![Message::human("h")]);
    request.provider_options.insert("google_genai".into(), json!({"labels": {"a": "b"}}));
    assert!(model.generate(&request).await.is_err());
    let mut request = ChatRequest::new(vec![Message::human("h")]);
    request.provider_options.insert("google_genai".into(), json!({"unknown": 1}));
    assert!(model.generate(&request).await.is_err());
}

#[tokio::test]
async fn tts_models_default_to_audio_and_read_audio_back() {
    let pcm = base64_of(&[1, 0, 2, 0]);
    let reply = ResponseTemplate::new(200).set_body_json(json!({
        "candidates": [{"content": {"role": "model", "parts": [
            {"inlineData": {"mimeType": "audio/L16;codec=pcm;rate=24000", "data": pcm}}]},
            "finishReason": "STOP"}]
    }));
    let (server, model) = serve("gemini-tts-x-tts", reply).await;
    let message = model.generate(&ChatRequest::new(vec![Message::human("say hi")])).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(body["generationConfig"]["responseModalities"], json!(["AUDIO"]));
    assert_eq!(
        body["generationConfig"]["speechConfig"],
        json!({"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Kore"}}})
    );
    let ContentBlock::Audio(audio) = &message.content[0] else { panic!("{:?}", message.content) };
    assert_eq!(audio.mime_type.as_deref(), Some("audio/wav"));
    // A 44-byte header and the samples.
    assert_eq!(audio.base64.as_ref().unwrap().len(), 64);
    // As in LangChain, there is no `voice_name` setting.
    let mut request = ChatRequest::new(vec![Message::human("say hi")]);
    request.provider_options.insert("google_genai".into(), json!({"voice_name": "Puck"}));
    assert!(model.generate(&request).await.is_err());
}

fn base64_of(bytes: &[u8]) -> String {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

#[tokio::test]
async fn reads_grounding_code_execution_and_images() {
    let reply = ResponseTemplate::new(200).set_body_json(json!({
        "candidates": [{
            "content": {"role": "model", "parts": [
                {"executableCode": {"language": "PYTHON", "code": "print(1)"}},
                {"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": "1\n"}},
                {"text": "Spain won Euro 2024."},
                {"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}}
            ]},
            "finishReason": "STOP",
            "groundingMetadata": {
                "webSearchQueries": ["euro 2024 winner"],
                "groundingChunks": [{"web": {"uri": "https://a.example", "title": "a.example"}}],
                "groundingSupports": [{
                    "segment": {"startIndex": 0, "endIndex": 20, "text": "Spain won Euro 2024."},
                    "groundingChunkIndices": [0, 5],
                    "confidenceScores": [0.9]
                }]
            }
        }]
    }));
    let (_server, model) = serve("m", reply).await;
    let message = model.generate(&ChatRequest::new(vec![Message::human("who?")])).await.unwrap();
    let ContentBlock::ServerToolCall(ServerToolCall { name, args, id, .. }) = &message.content[0]
    else {
        panic!("{:?}", message.content)
    };
    assert_eq!(name, "code_interpreter");
    assert_eq!(args, &json!({"code": "print(1)", "language": "PYTHON"}));
    assert!(!id.is_empty());
    let ContentBlock::ServerToolResult(result) = &message.content[1] else { panic!() };
    assert_eq!(result.status, ServerToolStatus::Success);
    assert_eq!(result.output, Some(json!("1\n")));
    assert_eq!(result.extras["outcome"], 1);
    assert_eq!(result.extras["block_type"], "code_execution_result");
    let ContentBlock::Text { annotations, .. } = &message.content[2] else { panic!() };
    assert_eq!(annotations.len(), 1, "the out-of-range chunk index is skipped");
    let Annotation::Citation(citation) = &annotations[0] else { panic!() };
    assert_eq!(citation.url.as_deref(), Some("https://a.example"));
    assert_eq!(citation.title.as_deref(), Some("a.example"));
    assert_eq!((citation.start_index, citation.end_index), (Some(0), Some(20)));
    assert_eq!(citation.cited_text.as_deref(), Some("Spain won Euro 2024."));
    assert!(citation.id.as_deref().unwrap().starts_with("lc_"));
    assert_eq!(
        citation.extras["google_ai_metadata"],
        json!({"web_search_queries": ["euro 2024 winner"], "grounding_chunk_index": 0,
               "confidence_scores": [0.9]})
    );
    let ContentBlock::Image(image) = &message.content[3] else { panic!() };
    assert_eq!(image.mime_type.as_deref(), Some("image/png"));
    let grounding = &message.response_metadata["grounding_metadata"];
    assert_eq!(grounding["web_search_queries"], json!(["euro 2024 winner"]));
    assert_eq!(grounding["image_search_queries"], json!([]));
    assert_eq!(grounding["grounding_supports"][0]["grounding_chunk_indices"], json!([0, 5]));
}

#[tokio::test]
async fn sends_code_execution_back_without_raw_parts() {
    let (server, model) = serve("m", text_reply()).await;
    let reply = AiMessage {
        content: vec![
            ContentBlock::ServerToolCall(ServerToolCall {
                id: "c".into(),
                name: "code_interpreter".into(),
                args: json!({"code": "print(1)", "language": "PYTHON"}),
                ..ServerToolCall::default()
            }),
            ContentBlock::ServerToolResult(langchain_core::messages::ServerToolResult {
                tool_call_id: String::new(),
                output: Some(json!("1")),
                extras: json!({"block_type": "code_execution_result", "outcome": 1})
                    .as_object()
                    .unwrap()
                    .clone(),
                ..Default::default()
            }),
            ContentBlock::text("done"),
        ],
        ..AiMessage::default()
    };
    let request =
        ChatRequest::new(vec![Message::human("h"), Message::Ai(reply), Message::human("again")]);
    model.generate(&request).await.unwrap();
    assert_eq!(
        sent(&server).await["contents"][1]["parts"],
        json!([
            {"executableCode": {"language": "PYTHON", "code": "print(1)"}},
            {"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": "1"}},
            {"text": "done"}
        ])
    );
}

#[tokio::test]
async fn tool_config_merges_with_the_tool_choice_and_bridges_maps() {
    let (server, model) = serve("m", text_reply()).await;
    let model = model
        .with_settings(settings(json!({
            "tools": [{"type": "google_maps", "latitude": 48.85, "longitude": 2.29}]
        })))
        .unwrap();
    let mut request = ChatRequest::new(vec![Message::human("h")]);
    request.tools = vec![tool()];
    request.tool_choice = Some(langchain_core::language_models::ToolChoice::Auto);
    model.generate(&request).await.unwrap();
    let body = sent(&server).await;
    assert_eq!(body["tools"][0], json!({"googleMaps": {}}));
    assert_eq!(
        body["toolConfig"],
        json!({"functionCallingConfig": {"mode": "AUTO"},
               "retrievalConfig": {"latLng": {"latitude": 48.85, "longitude": 2.29}}})
    );
    // A tool choice with a function calling config is an error.
    let mut request = request.clone();
    request.provider_options.insert(
        "google_genai".into(),
        json!({"tool_config": {"function_calling_config": {"mode": "ANY"}}}),
    );
    let error = model.generate(&request).await.unwrap_err();
    assert!(error.to_string().contains("Cannot specify both tool_choice"));
    // LangChain names the tool choice as given (`{tool_choice=}`), and checks
    // the conflict before whether there are tools.
    assert!(error.to_string().contains("Received tool_choice='auto' and"), "{error}");
    let mut without_tools = ChatRequest::new(vec![Message::human("h")]);
    without_tools.tool_choice = Some(langchain_core::language_models::ToolChoice::Auto);
    without_tools.provider_options.insert(
        "google_genai".into(),
        json!({"tool_config": {"function_calling_config": {"mode": "ANY"}}}),
    );
    let error = model.generate(&without_tools).await.unwrap_err();
    assert!(error.to_string().contains("Cannot specify both tool_choice"), "{error}");
    // Vertex-only settings are refused on the Gemini API.
    let mut request = ChatRequest::new(vec![Message::human("h")]);
    request.provider_options.insert("google_genai".into(), json!({"logprobs": true}));
    assert!(model.generate(&request).await.is_err());
}

#[tokio::test]
async fn audio_goes_after_the_other_blocks_and_before_tool_calls() {
    let pcm = base64_of(&[1, 0]);
    let reply = ResponseTemplate::new(200).set_body_json(json!({
        "candidates": [{"content": {"role": "model", "parts": [
            {"inlineData": {"mimeType": "audio/pcm", "data": pcm}},
            {"functionCall": {"name": "t", "args": {}, "id": "c1"}},
            {"text": "said"}
        ]}, "finishReason": "STOP"}]
    }));
    let (_server, model) = serve("m", reply).await;
    let message = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    assert!(matches!(message.content[0], ContentBlock::Text { .. }));
    assert!(matches!(message.content[1], ContentBlock::Audio(_)));
    assert!(matches!(message.content[2], ContentBlock::ToolCall(_)));
    assert!(matches!(message.content[3], ContentBlock::Provider { .. }));
}

#[tokio::test]
async fn streamed_grounding_annotates_the_first_text_block() {
    let events = [
        json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "Spain won."}]}}]}),
        json!({"candidates": [{"content": {"role": "model", "parts": [{"text": " Yes."}]},
               "finishReason": "STOP",
               "groundingMetadata": {
                   "groundingChunks": [{"web": {"uri": "https://a.example", "title": "a"}}],
                   "groundingSupports": [{"segment": {"startIndex": 0, "endIndex": 10, "text": "Spain won."},
                                          "groundingChunkIndices": [0]}]}}]}),
    ];
    let body: String = events.iter().map(|e| format!("data: {e}\r\n\r\n")).collect();
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/models/m:streamGenerateContent"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
        .mount(&server)
        .await;
    let model =
        ChatGoogleGenerativeAi::with_config("m", &KEY.into(), HttpConfig::new(server.uri()))
            .unwrap();
    let stream = model.stream(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    let message = langchain_core::language_models::collect_stream(stream).await.unwrap();
    let ContentBlock::Text { text, annotations, .. } = &message.content[0] else { panic!() };
    assert_eq!(text, "Spain won. Yes.");
    let Annotation::Citation(citation) = &annotations[0] else { panic!() };
    assert_eq!(citation.url.as_deref(), Some("https://a.example"));
    assert_eq!(message.response_metadata["grounding_metadata"]["web_search_queries"], json!([]));
}

#[tokio::test]
async fn a_call_generation_config_is_merged_over_the_settings() {
    let (server, model) = serve("gemini-tts-x-tts", text_reply()).await;
    let call = |config: Value| {
        let mut request = ChatRequest::new(vec![Message::human("say hi")]).with_temperature(0.5);
        request
            .provider_options
            .insert("google_genai".into(), json!({"generation_config": config}));
        request
    };
    // `_merge_generation_config`: the call's fields win (snake or camel
    // case, nested keys in camel case), and `None` leaves a field out.
    let request = call(json!({
        "speech_config": {"voice_config": {"prebuilt_voice_config": {"voice_name": "Puck"}}},
        "candidate_count": null,
        "topK": 3,
        "response_modalities": ["TEXT", "AUDIO"]
    }));
    model.generate(&request).await.unwrap();
    assert_eq!(
        sent(&server).await["generationConfig"],
        json!({
            "temperature": 0.5,
            "topK": 3,
            "responseModalities": ["TEXT", "AUDIO"],
            "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Puck"}}}
        })
    );
    // A raw JSON schema keeps its keys.
    let request = call(json!({"response_json_schema": {"properties": {"a_b": {}}}}));
    model.generate(&request).await.unwrap();
    assert_eq!(
        sent(&server).await["generationConfig"]["responseJsonSchema"],
        json!({"properties": {"a_b": {}}})
    );
    // `getattr(Modality, name)` and the SDK's `extra="forbid"`.
    let error = model.generate(&call(json!({"response_modalities": ["SOUND"]}))).await;
    assert!(
        error
            .unwrap_err()
            .to_string()
            .contains("Invalid response modality: type object 'Modality' has no attribute 'SOUND'")
    );
    let error = model.generate(&call(json!({"voice_name": "Puck"}))).await.unwrap_err();
    assert!(error.to_string().contains("Extra inputs are not permitted"), "{error}");

    // On the model it is not sent, as LangChain moves it to `model_kwargs`.
    let model = model.with_settings(settings(json!({"generation_config": {"seed": 4}}))).unwrap();
    model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    assert!(sent(&server).await["generationConfig"].get("seed").is_none());
}

#[tokio::test]
async fn fixed_sampling_models_drop_sampling_from_the_generation_config_too() {
    let (server, model) = serve("gemini-3.6-flash-001", text_reply()).await;
    let mut request = ChatRequest::new(vec![Message::human("h")]);
    request.provider_options.insert(
        "google_genai".into(),
        json!({"generation_config": {"top_p": 0.3, "temperature": null, "seed": 2}}),
    );
    model.generate(&request).await.unwrap();
    assert_eq!(sent(&server).await["generationConfig"], json!({"candidateCount": 1, "seed": 2}));
}

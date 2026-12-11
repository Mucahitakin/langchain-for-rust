//! Image, file and plain-text blocks as LangChain's `ChatAnthropic` sends
//! them (`_format_data_content_block`), in user messages and tool results.

#![allow(clippy::unwrap_used)]

use langchain_anthropic::{ChatAnthropic, HttpConfig};
use langchain_core::messages::{DataContent, PlainTextContent};
use langchain_core::*;
use serde_json::{Value, json};
use wiremock::matchers::path;
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn serve() -> (MockServer, ChatAnthropic) {
    let server = MockServer::start().await;
    Mock::given(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "msg", "model": "m", "role": "assistant", "type": "message",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1}
        })))
        .mount(&server)
        .await;
    let model = ChatAnthropic::with_config("m", &"k".into(), HttpConfig::new(server.uri()));
    (server, model.unwrap())
}

fn call() -> Message {
    let call =
        ToolCall { extras: Default::default(), id: "c1".into(), name: "t".into(), args: json!({}) };
    Message::Ai(AiMessage { content: vec![ContentBlock::ToolCall(call)], ..AiMessage::default() })
}

fn blocks() -> Vec<ContentBlock> {
    vec![
        ContentBlock::image_url("https://x.test/a.png"),
        ContentBlock::image_url("data:image/jpeg;base64,/9j/"),
        ContentBlock::Image(
            DataContent::from_base64("image/png", "AAAA")
                .with_extra("cache_control", json!({"type": "ephemeral"})),
        ),
        ContentBlock::Image(DataContent::from_file_id("file_img")),
        ContentBlock::File(DataContent::from_url("https://x.test/a.pdf")),
        ContentBlock::File(
            DataContent::from_base64("application/pdf", "JVBE")
                .with_extra("citations", json!({"enabled": true}))
                .with_extra("title", "Report"),
        ),
        ContentBlock::File(DataContent { base64: Some("JVBE".into()), ..Default::default() }),
        ContentBlock::File(DataContent::from_file_id("file_pdf")),
        PlainTextContent::new("plain doc").with_title("T").with_context("C").into(),
    ]
}

fn expected() -> Value {
    json!([
        {"type": "image", "source": {"type": "url", "url": "https://x.test/a.png"}},
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "/9j/"}},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
         "cache_control": {"type": "ephemeral"}},
        {"type": "image", "source": {"type": "file", "file_id": "file_img"}},
        {"type": "document", "source": {"type": "url", "url": "https://x.test/a.pdf"}},
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBE"},
         "citations": {"enabled": true}, "title": "Report"},
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBE"}},
        {"type": "document", "source": {"type": "file", "file_id": "file_pdf"}},
        {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "plain doc"},
         "title": "T", "context": "C"},
    ])
}

#[tokio::test]
async fn data_blocks_go_as_anthropic_image_and_document_blocks() {
    let (server, model) = serve().await;
    let result = ToolMessage::new("c1", "t", "").with_blocks(blocks());
    let request = ChatRequest::new(vec![Message::human_blocks(blocks()), call(), result.into()]);
    model.generate(&request).await.unwrap();
    let body: Value = server.received_requests().await.unwrap()[0].body_json().unwrap();
    assert_eq!(body["messages"][0]["content"], expected());
    let tool_result = &body["messages"][2]["content"][0];
    assert_eq!(tool_result["type"], "tool_result");
    assert_eq!(tool_result["content"], expected());
}

#[tokio::test]
async fn audio_video_and_sourceless_blocks_fail_as_in_langchain() {
    let (server, model) = serve().await;
    let cases = [
        (
            ContentBlock::Audio(DataContent::from_base64("audio/wav", "UklG")),
            "audio is not supported",
        ),
        (
            ContentBlock::Video(DataContent::from_url("https://x.test/v.mp4")),
            "video is not supported",
        ),
        (ContentBlock::Image(DataContent::default()), "only supports 'url', 'base64', or 'id'"),
        (ContentBlock::File(DataContent::default()), "only supports 'url', 'base64', or 'id'"),
        (ContentBlock::image_url("data:text/plain;base64,AAAA"), "Malformed url"),
        (
            ContentBlock::Image(DataContent { base64: Some("A".into()), ..Default::default() }),
            "mime_type",
        ),
    ];
    for (block, message) in cases {
        for request in [
            ChatRequest::new(vec![Message::human_blocks(vec![block.clone()])]),
            ChatRequest::new(vec![
                Message::human("h"),
                call(),
                ToolMessage::new("c1", "t", "").with_blocks(vec![block.clone()]).into(),
            ]),
        ] {
            let error = model.generate(&request).await.unwrap_err().to_string();
            assert!(error.contains(message), "{error}");
        }
    }
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn betas_are_joined_in_one_header() {
    let (server, model) = serve().await;
    let model = model.with_beta("files-api-2025-04-14").unwrap().with_refusal_fallback().unwrap();
    model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    let request = &server.received_requests().await.unwrap()[0];
    let beta = request.headers.get("anthropic-beta").unwrap().to_str().unwrap();
    assert_eq!(beta, "files-api-2025-04-14,server-side-fallback-2026-07-01");
}

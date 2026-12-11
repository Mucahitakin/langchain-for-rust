//! `get_num_tokens_from_messages` and `get_token_ids` with tiktoken, as
//! langchain-openai counts.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_core::*;
use langchain_openai::ChatOpenAi;
use serde_json::{Map, json};
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, ResponseTemplate};

/// A 1x1 PNG.
const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";

fn model(name: &str) -> ChatOpenAi {
    ChatOpenAi::new(name, &"k".into()).unwrap()
}

fn n(model: &ChatOpenAi, text: &str) -> u64 {
    model.get_num_tokens(text).unwrap() as u64
}

#[tokio::test]
async fn counts_text_messages_with_the_per_message_formula() {
    let m = model("gpt-4o");
    assert_eq!(m.get_token_ids("hello world").unwrap(), vec![24912, 2375]);
    let messages = [Message::system("Be brief."), Message::human("hello world").with_name("bob")];
    let expected = 3
        + n(&m, "system")
        + n(&m, "Be brief.")
        + 3
        + n(&m, "user")
        + n(&m, "hello world")
        + n(&m, "bob")
        + 1
        + 3;
    assert_eq!(m.get_num_tokens_from_messages(&messages, None).await.unwrap(), expected);
    // cl100k_base for gpt-4.
    let m4 = model("gpt-4");
    assert_eq!(m4.get_token_ids("hello world").unwrap(), vec![15339, 1917]);
}

#[tokio::test]
async fn counts_tool_calls_and_tool_results() {
    let m = model("gpt-5");
    let call = ToolCall {
        extras: Map::default(),
        id: "c1".into(),
        name: "search".into(),
        args: json!({"q": "rust"}),
    };
    let ai = Message::Ai(AiMessage {
        content: vec![ContentBlock::ToolCall(call)],
        ..AiMessage::default()
    });
    let result: Message = ToolMessage::new("c1", "search", "found").into();
    let tools = [tools::ToolDefinition {
        name: "search".into(),
        description: "Searches.".into(),
        parameters: json!({"type": "object"}),
    }];
    let count = m.get_num_tokens_from_messages(&[ai, result], Some(&tools)).await.unwrap();
    // The assistant's content is `None`; the call's arguments are
    // `json.dumps`'d; `tool_call_id` costs 3; tool schemas are ignored.
    let expected = 3
        + n(&m, "assistant")
        + n(&m, r#"{"q": "rust"}"#)
        + n(&m, "search")
        + 3
        + n(&m, "tool")
        + 3
        + n(&m, "found")
        + 3;
    assert_eq!(count, expected);
}

#[tokio::test]
async fn counts_images_by_detail_and_size() {
    let m = model("gpt-4.1");
    let user = |block: ContentBlock| Message::human_blocks(vec![ContentBlock::text("hi"), block]);
    let base = 3 + n(&m, "user") + n(&m, "hi") + 3;
    let low = ContentBlock::Image(
        messages::DataContent::from_url("https://example.com/a.png").with_extra("detail", "low"),
    );
    assert_eq!(m.get_num_tokens_from_messages(&[user(low)], None).await.unwrap(), base + 85);
    let inline = ContentBlock::image_base64("image/png", PNG);
    assert_eq!(
        m.get_num_tokens_from_messages(&[user(inline.clone())], None).await.unwrap(),
        base + 255
    );
    // Not counted when fetching is off, even when inline.
    let off = m.get_num_tokens_from_messages_with(&[user(inline)], None, false).await.unwrap();
    assert_eq!(off, base);
    // A broken inline image is an error, as Pillow's is.
    let broken = ContentBlock::image_base64("image/png", "AAAA");
    assert!(m.get_num_tokens_from_messages(&[user(broken)], None).await.is_err());
}

#[tokio::test]
async fn image_urls_are_fetched_only_through_the_ssrf_guard() {
    let server = MockServer::start().await;
    Mock::given(method("GET")).respond_with(ResponseTemplate::new(200)).mount(&server).await;
    let m = model("gpt-4o");
    let url = format!("{}/a.png", server.uri());
    let message = Message::human_blocks(vec![ContentBlock::image_url(url)]);
    let count = m.get_num_tokens_from_messages(&[message], None).await.unwrap();
    // The loopback address is blocked, so the image adds nothing.
    assert_eq!(count, 3 + n(&m, "user") + 3);
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn errors_follow_langchain() {
    let message = [Message::human("hi")];
    let error = model("llama-3").get_num_tokens_from_messages(&message, None).await.unwrap_err();
    assert!(error.to_string().contains("not presently implemented for model llama-3"), "{error}");
    // `tiktoken_model_name` picks the format and the encoding.
    let named = model("my-deployment").with_tiktoken_model_name("gpt-4o");
    assert!(named.get_num_tokens_from_messages(&message, None).await.is_ok());
    // gpt-3.5-turbo-0301: 4 per message, a name replaces the role.
    let old = model("gpt-3.5-turbo-0301");
    let with_name = [Message::human("hi").with_name("bob")];
    let expected = 4 + n(&old, "user") + n(&old, "hi") + n(&old, "bob") - 1 + 3;
    assert_eq!(old.get_num_tokens_from_messages(&with_name, None).await.unwrap(), expected);
    // Audio is not a block LangChain counts.
    let audio = Message::human_blocks(vec![ContentBlock::from_base64("audio/wav", "AAAA")]);
    let error = model("gpt-4o").get_num_tokens_from_messages(&[audio], None).await.unwrap_err();
    assert!(error.to_string().contains("Unrecognized content block type"), "{error}");
    // Special tokens are refused, as tiktoken's `encode` refuses them.
    assert!(model("gpt-4o").get_token_ids("<|endoftext|>").is_err());
}

#[test]
fn a_custom_tokenizer_replaces_tiktoken_for_text() {
    let m = model("gpt-4o").with_custom_get_token_ids(Arc::new(|text: &str| {
        text.split_whitespace().map(|_| 7).collect()
    }));
    assert_eq!(m.get_token_ids("a b c").unwrap(), vec![7, 7, 7]);
    assert_eq!(m.get_num_tokens("a b").unwrap(), 2);
}

//! The parsers that ask a model to repair a bad reply: `OutputFixingParser`,
//! `RetryOutputParser`, and `RetryWithErrorOutputParser`.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain::output_parsers::{
    BooleanOutputParser, JsonOutputParser, NAIVE_FIX, OutputFixingParser, RetryOutputParser,
    RetryWithErrorOutputParser,
};
use langchain_core::Error;
use langchain_core::messages::{AiMessage, Message};
use langchain_core::prompts::PromptValue;
use langchain_core::runnables::Runnable;
use langchain_core::testing::{FakeChatModel, FakeListLlm};
use serde_json::{Value, json};

const LINK: &str = "\\nFor troubleshooting, visit: https://docs.langchain.com/oss/python/langchain/errors/OUTPUT_PARSING_FAILURE ";

#[tokio::test]
async fn fixing_parser_sends_python_prompt() {
    let model = Arc::new(FakeChatModel::new([Ok(AiMessage::new("{\"a\": 1}"))]));
    let parser =
        OutputFixingParser::from_llm(model.clone(), JsonOutputParser::<Value>::new()).unwrap();
    assert_eq!(parser.parse("not json").await.unwrap(), json!({"a": 1}));
    let request = &model.requests()[0];
    let expected = NAIVE_FIX
        .replace("{instructions}", "Return a JSON object.")
        .replace("{completion}", "not json")
        .replace(
            "{error}",
            &format!("OutputParserException('Invalid json output: not json{LINK}')"),
        );
    assert_eq!(request.messages, [Message::human(expected)]);
    // Good replies never reach the model; the runnable reads message text.
    assert_eq!(parser.invoke(AiMessage::new("[1]")).await.unwrap(), json!([1]));
    assert_eq!(model.requests().len(), 1);
}

#[tokio::test]
async fn fixing_parser_stops_after_max_retries() {
    let llm = Arc::new(FakeListLlm::new(["still bad", "still bad", "{}"]));
    let parser =
        OutputFixingParser::from_text_llm(llm.clone(), JsonOutputParser::<Value>::new()).unwrap();
    let error = parser.parse("bad").await.unwrap_err();
    assert!(matches!(error, Error::Parse(m) if m == "Invalid json output: still bad"));
    assert_eq!(llm.prompts().len(), 1);

    let parser = parser.with_max_retries(2);
    assert_eq!(parser.parse("bad").await.unwrap(), json!({}));
    assert_eq!(llm.prompts().len(), 3);
}

#[tokio::test]
async fn only_parse_errors_are_retried() {
    // Python's BooleanOutputParser raises ValueError, not
    // OutputParserException, so nothing is asked of the model.
    let llm = Arc::new(FakeListLlm::new(["YES"]));
    let parser =
        OutputFixingParser::from_text_llm(llm.clone(), BooleanOutputParser::new()).unwrap();
    assert!(matches!(parser.parse("maybe").await, Err(Error::InvalidInput(_))));
    assert!(llm.prompts().is_empty());
}

#[tokio::test]
async fn retry_parsers_show_prompt_and_error() {
    let prompt = PromptValue::Text("Give JSON".into());
    let llm = Arc::new(FakeListLlm::new(["{\"ok\": true}"]));
    let parser =
        RetryOutputParser::from_text_llm(llm.clone(), JsonOutputParser::<Value>::new()).unwrap();
    assert!(matches!(parser.parse("x"), Err(Error::InvalidInput(_))));
    assert_eq!(parser.parse_with_prompt("nope", &prompt).await.unwrap(), json!({"ok": true}));
    assert_eq!(
        llm.prompts(),
        ["Prompt:\nGive JSON\nCompletion:\nnope\n\nAbove, the Completion did not satisfy the \
          constraints given in the Prompt.\nPlease try again:"]
    );

    let model = Arc::new(FakeChatModel::new([Ok(AiMessage::new("{}"))]));
    let parser =
        RetryWithErrorOutputParser::from_llm(model.clone(), JsonOutputParser::<Value>::new())
            .unwrap();
    assert_eq!(parser.parse_with_prompt("nope", &prompt).await.unwrap(), json!({}));
    let expected = format!(
        "Prompt:\nGive JSON\nCompletion:\nnope\n\nAbove, the Completion did not satisfy the \
         constraints given in the Prompt.\nDetails: OutputParserException('Invalid json output: \
         nope{LINK}')\nPlease try again:"
    );
    assert_eq!(model.requests()[0].messages, [Message::human(expected)]);
}

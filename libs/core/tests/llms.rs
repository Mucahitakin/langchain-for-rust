//! The text LLM interface: fakes, generate, streaming, and chains.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use async_trait::async_trait;
use futures::TryStreamExt;
use langchain_core::Result;
use langchain_core::language_models::{
    BaseLlm, FakeListLlm, FakeStreamingListLlm, Generation, Llm, LlmResult, LlmRunnable,
};
use langchain_core::messages::Message;
use langchain_core::output_parsers::{
    BaseOutputParserExt, JsonOutputParser, StrOutputParser, StreamParseExt,
};
use langchain_core::prompts::{ChatPromptTemplate, PromptArgs, PromptTemplate};
use langchain_core::runnables::{Runnable, RunnableExt, StreamRunnable};
use serde_json::{Value, json};

#[tokio::test]
async fn fake_list_llm_cycles_like_python() {
    let llm = FakeListLlm::new(["a", "b"]);
    let result = llm.generate(&["p1".into(), "p2".into(), "p3".into()], None).await.unwrap();
    assert_eq!(
        result,
        LlmResult {
            generations: vec![
                vec![Generation::new("a")],
                vec![Generation::new("b")],
                vec![Generation::new("a")]
            ],
            llm_output: None,
        }
    );
    assert_eq!(llm.index(), 1);
    assert_eq!(BaseLlm::invoke(&llm, "p4", None).await.unwrap(), "b");
    assert_eq!(llm.prompts(), ["p1", "p2", "p3", "p4"]);
    assert_eq!(BaseLlm::llm_type(&llm), "fake-list");
}

#[tokio::test]
async fn prompts_feed_llms_and_parsers() {
    let llm = Arc::new(FakeListLlm::new(["Paris"]));
    let chain = PromptTemplate::new("Capital of {country}?")
        .unwrap()
        .pipe(LlmRunnable::new(llm.clone()))
        .pipe(StrOutputParser.for_text());
    assert_eq!(chain.invoke(PromptArgs::from([("country", "France")])).await.unwrap(), "Paris");
    assert_eq!(llm.prompts(), ["Capital of France?"]);

    // Messages become `Role: text` lines, as Python's get_buffer_string.
    let chat = ChatPromptTemplate::new().system("Be brief.").unwrap().human("{q}").unwrap();
    let chain = chat.pipe(LlmRunnable::<Vec<Message>>::new(llm.clone()));
    chain.invoke(PromptArgs::from([("q", "Hi")])).await.unwrap();
    assert_eq!(llm.prompts()[1], "System: Be brief.\nHuman: Hi");
}

#[tokio::test]
async fn streaming_llm_streams_characters_and_parsed_json() {
    let llm = Arc::new(FakeStreamingListLlm::new(["{\"a\": [1, 2]}"]));
    let runnable = LlmRunnable::<String>::new(llm.clone());
    let chunks: Vec<String> =
        runnable.stream("go".into()).await.unwrap().try_collect().await.unwrap();
    assert_eq!(chunks.len(), 13);
    assert_eq!(chunks.concat(), "{\"a\": [1, 2]}");
    let parsed: Vec<Value> = runnable
        .pipe_parser(JsonOutputParser::<Value>::new())
        .stream("go".into())
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(parsed, [json!({}), json!({"a": []}), json!({"a": [1]}), json!({"a": [1, 2]})]);

    let failing = Arc::new(FakeStreamingListLlm::new(["abc"]).with_error_on_chunk_number(1));
    let chunks: Vec<Result<String>> = futures::StreamExt::collect(
        LlmRunnable::<String>::new(failing).stream("go".into()).await.unwrap(),
    )
    .await;
    assert_eq!(chunks.len(), 2);
    assert!(chunks[1].is_err());
}

struct Echo;

#[async_trait]
impl Llm for Echo {
    fn llm_type(&self) -> &str {
        "echo"
    }

    async fn call(&self, prompt: &str, stop: Option<&[String]>) -> Result<String> {
        let stop = stop.map(|s| s.join("|")).unwrap_or_default();
        Ok(format!("{prompt}/{stop}"))
    }
}

#[tokio::test]
async fn custom_llms_get_generate_and_stop() {
    let echo = Arc::new(Echo);
    let result = echo.generate(&["x".into()], Some(&["\n".into()])).await.unwrap();
    assert_eq!(result.generations[0][0].text, "x/\n");
    let runnable = LlmRunnable::<&str>::new(echo).with_stop(["END"]);
    assert_eq!(runnable.invoke("y").await.unwrap(), "y/END");
    let joined = Generation::new("a").concat(Generation {
        text: "b".into(),
        generation_info: Some(serde_json::Map::from_iter([(
            "finish_reason".into(),
            json!("stop"),
        )])),
    });
    assert_eq!(joined.text, "ab");
    assert_eq!(joined.generation_info.unwrap()["finish_reason"], "stop");
}

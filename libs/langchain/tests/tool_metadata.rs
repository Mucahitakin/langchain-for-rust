//! Multimodal tool results, tool tags, metadata and extras, and a jump back
//! to the model after a tool that answers directly, in agents.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use futures::StreamExt;
use langchain::agents::middleware::*;
use langchain::agents::*;
use langchain::testing::FakeChatModel;
use langchain::tools::{FnTool, ToolRuntime};
use langchain::*;
use langgraph::{Context, Input, RunConfig};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, json};

#[derive(Deserialize, JsonSchema)]
struct NoArgs {}

fn fake(replies: Vec<Result<AiMessage>>) -> Arc<FakeChatModel> {
    Arc::new(FakeChatModel::new(replies))
}

fn calls(name: &str) -> Result<AiMessage> {
    let call = ToolCall {
        extras: Default::default(),
        id: "c1".into(),
        name: name.into(),
        args: json!({}),
    };
    Ok(AiMessage {
        content: vec![ContentBlock::ToolCall(call)],
        stop_reason: Some(StopReason::ToolUse),
        ..Default::default()
    })
}

fn image() -> ContentBlock {
    ContentBlock::image_base64("image/png", "AAAA")
}

fn screenshot() -> FnTool {
    FnTool::with_runtime("screenshot", "Takes a screenshot.", |_: NoArgs, _: ToolRuntime| async {
        Ok(vec![ContentBlock::text("the screen:"), image()])
    })
    .unwrap()
    .with_tags(["ui"])
    .with_metadata(Map::from_iter([("team".to_owned(), json!("qa"))]))
    .with_extras(Map::from_iter([("cache_control".to_owned(), json!({"type": "ephemeral"}))]))
}

#[tokio::test]
async fn content_blocks_extras_tags_and_metadata_reach_where_they_belong() {
    let model = fake(vec![calls("screenshot"), Ok(AiMessage::new("seen"))]);
    let agent = create_agent(model.clone()).tool(screenshot()).build().unwrap();
    let outcome = agent.run("look").await.unwrap();
    let Message::Tool(result) = &outcome.messages()[2] else { panic!("no tool result") };
    assert_eq!(result.content_blocks, [ContentBlock::text("the screen:"), image()]);
    assert_eq!(result.content, "the screen:");
    // The model gets the blocks and the extras of the tool.
    let second = &model.requests()[1];
    assert!(matches!(second.messages.last(), Some(Message::Tool(m)) if m.is_multimodal()));
    assert_eq!(second.extras_of("screenshot").unwrap()["cache_control"]["type"], "ephemeral");

    let model = fake(vec![calls("screenshot"), Ok(AiMessage::new("seen"))]);
    let agent = create_agent(model).tool(screenshot()).build().unwrap();
    let input = Input::New(AgentUpdate::messages(vec![Message::human("look")]));
    let events: Vec<StreamEvent> = agent
        .stream_events(input, &RunConfig::default())
        .map(|event| event.unwrap())
        .collect()
        .await;
    let start = events.iter().find(|e| e.event == EventType::OnToolStart).unwrap();
    assert!(start.tags.contains(&"ui".to_owned()), "{:?}", start.tags);
    assert_eq!(start.metadata["team"], "qa");
    let model_start = events.iter().find(|e| e.event == EventType::OnChatModelStart).unwrap();
    assert!(!model_start.tags.contains(&"ui".to_owned()));
}

/// Sends the agent back to the model once, from `after_agent`.
#[derive(Default)]
struct OnceMore(AtomicBool);

#[async_trait::async_trait]
impl Middleware for OnceMore {
    fn can_jump_to(&self, _: HookKind) -> Vec<Jump> {
        vec![Jump::Model]
    }

    async fn after_agent(&self, _: &AgentState, _: &Context) -> Result<Hook> {
        if self.0.swap(true, Ordering::SeqCst) {
            return Ok(Hook::default());
        }
        Ok(Hook { jump: Some(Jump::Model), ..Hook::default() })
    }
}

#[tokio::test]
async fn a_jump_back_after_a_tool_that_answers_directly_calls_the_model() {
    let lookup = FnTool::new("lookup", "Looks up.", |_: NoArgs| async { Ok("42".to_owned()) })
        .unwrap()
        .with_return_direct();
    let model = fake(vec![calls("lookup"), Ok(AiMessage::new("the answer is 42"))]);
    let agent =
        create_agent(model.clone()).tool(lookup).middleware(OnceMore::default()).build().unwrap();
    let outcome = agent.run("go").await.unwrap();
    // As in LangChain, only the edge after the tools ends the run; the jump
    // back from `after_agent` goes on to the model.
    assert_eq!(model.requests().len(), 2);
    assert_eq!(outcome.text(), "the answer is 42");
    assert_eq!(outcome.finish, Finish::Completed);
}

#[tokio::test]
async fn a_run_that_ends_after_a_direct_answer_is_complete_and_a_new_run_calls_the_model() {
    let lookup = FnTool::new("lookup", "Looks up.", |_: NoArgs| async { Ok("42".to_owned()) })
        .unwrap()
        .with_return_direct();
    let model = fake(vec![calls("lookup"), Ok(AiMessage::new("again"))]);
    let agent = create_agent(model.clone())
        .tool(lookup)
        .checkpointer(Arc::new(langgraph::InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let first = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    assert_eq!(first.finish, Finish::Completed);
    assert_eq!(first.messages().last().unwrap().text(), "42");
    // A run without new input starts at the model, as in LangChain.
    let second = agent.invoke(Vec::new(), &thread).await.unwrap();
    assert_eq!((second.finish, second.text()), (Finish::Completed, "again".to_owned()));
    assert_eq!(model.requests().len(), 2);
}

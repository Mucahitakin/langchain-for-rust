//! Plain tools that read the run and change the agent's state, and the
//! `create_agent` options around them.

#![allow(clippy::unwrap_used)]

use std::sync::{Arc, Mutex};

use langchain::agents::*;
use langchain::testing::FakeChatModel;
use langchain::tools::{FnTool, ToolCommand, ToolRuntime};
use langchain::*;
use langgraph::{InMemorySaver, Input, RunConfig};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

fn fake(replies: Vec<Result<AiMessage>>) -> Arc<FakeChatModel> {
    Arc::new(FakeChatModel::new(replies))
}

fn calls(list: &[(&str, &str, Value)]) -> Result<AiMessage> {
    let content = list
        .iter()
        .map(|(id, name, args)| {
            ContentBlock::ToolCall(ToolCall {
                extras: Default::default(),
                id: (*id).into(),
                name: (*name).into(),
                args: args.clone(),
            })
        })
        .collect();
    Ok(AiMessage { content, stop_reason: Some(StopReason::ToolUse), ..Default::default() })
}

fn says(text: &str) -> Result<AiMessage> {
    Ok(AiMessage::new(text))
}

#[derive(Debug, Default, Serialize, Deserialize, JsonSchema, PartialEq)]
struct Profile {
    #[serde(default)]
    user_name: Option<String>,
    #[serde(default)]
    lookups: u32,
}

#[derive(Deserialize, JsonSchema)]
struct NoArgs {}

#[derive(Deserialize, JsonSchema)]
struct SetName {
    name: String,
}

/// The run's context, like a LangChain `context_schema`.
struct UserContext {
    user_id: String,
}

#[tokio::test]
async fn a_plain_tool_reads_the_run_and_updates_the_state() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    let remember = FnTool::with_runtime(
        "remember_name",
        "Saves the user's name.",
        move |args: SetName, runtime: ToolRuntime| {
            let sink = Arc::clone(&sink);
            async move {
                let user = runtime.context::<UserContext>().map(|c| c.user_id.clone());
                let lookups = runtime.state_field::<u32>("lookups")?.unwrap_or(0);
                let messages = runtime.messages()?;
                sink.lock().unwrap().push((
                    user,
                    lookups,
                    messages.len(),
                    runtime.tool_call_id.clone(),
                ));
                runtime.write(json!({"saving": args.name}))?;
                ToolCommand::new(format!("Saved {}", args.name))
                    .with_update("user_name", &args.name)?
                    .with_update("lookups", lookups + 1)
            }
        },
    )
    .unwrap();
    let model = fake(vec![calls(&[("c1", "remember_name", json!({"name": "Ada"}))]), says("ok")]);
    let agent = create_agent(model)
        .tool(remember)
        .state_schema::<Profile>()
        .context_schema::<UserContext>()
        .build()
        .unwrap();
    let config = RunConfig::default().with_context(UserContext { user_id: "u1".into() });
    let profile = Profile { user_name: None, lookups: 4 };
    let outcome =
        agent.invoke_with_state(vec![Message::human("I am Ada")], &profile, &config).await.unwrap();

    assert_eq!(outcome.finish, Finish::Completed);
    assert_eq!(
        outcome.extra::<Profile>().unwrap(),
        Profile { user_name: Some("Ada".into()), lookups: 5 }
    );
    assert_eq!(*seen.lock().unwrap(), [(Some("u1".to_owned()), 4, 2, "c1".to_owned())]);
    assert!(matches!(&outcome.messages()[2], Message::Tool(m) if m.content == "Saved Ada"));
}

#[tokio::test]
async fn a_tool_s_goto_end_adds_its_messages_and_the_model_goes_on() {
    let finish = FnTool::with_runtime("finish", "Ends.", |_: NoArgs, _: ToolRuntime| async {
        Ok(ToolCommand::new("finished").with_messages(vec![Message::human("noted")])?.goto("end"))
    })
    .unwrap();
    let model = fake(vec![calls(&[("c1", "finish", json!({}))]), says("never")]);
    let agent = create_agent(model.clone()).tool(finish).build().unwrap();
    let outcome = agent.run("go").await.unwrap();

    // As in Python, where a node's `Command(goto=END)` writes nothing, the
    // edge after the tools leads back to the model.
    assert_eq!(outcome.finish, Finish::Completed);
    assert_eq!(model.requests().len(), 2);
    let texts: Vec<String> = outcome.messages().iter().map(Message::text).collect();
    assert_eq!(texts, ["go", "", "finished", "noted", "never"]);
    // The jump is not kept for the next run.
    assert!(outcome.state.data.get("jump_to").is_none_or(Value::is_null));
}

#[tokio::test]
async fn an_unknown_goto_fails_the_run() {
    let lost = FnTool::with_runtime("lost", "Goes nowhere.", |_: NoArgs, _: ToolRuntime| async {
        Ok(ToolCommand::new("x").goto("elsewhere"))
    })
    .unwrap();
    let model = fake(vec![calls(&[("c1", "lost", json!({}))]), says("done")]);
    let agent = create_agent(model).tool(lost).build().unwrap();
    // As in Python, where a `Command` to an unknown node fails the graph.
    let error = agent.run("go").await.unwrap_err();
    assert!(error.to_string().contains("elsewhere"), "{error}");
}

fn lookup(direct: bool) -> FnTool {
    let tool = FnTool::new("lookup", "Looks up.", |_: NoArgs| async { Ok("42".to_owned()) });
    let tool = tool.unwrap();
    if direct { tool.with_return_direct() } else { tool }
}

#[tokio::test]
async fn return_direct_ends_the_run_with_the_tool_answer() {
    let model = fake(vec![calls(&[("c1", "lookup", json!({}))]), says("never")]);
    let agent = create_agent(model.clone()).tool(lookup(true)).build().unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert_eq!((outcome.finish, model.requests().len()), (Finish::Completed, 1));
    assert_eq!(outcome.messages().last().unwrap().text(), "42");

    // Only when every call of the reply was to such a tool.
    let other = FnTool::new("other", "Other.", |_: NoArgs| async { Ok("x".to_owned()) }).unwrap();
    let both = calls(&[("c1", "lookup", json!({})), ("c2", "other", json!({}))]);
    let model = fake(vec![both, says("done")]);
    let agent = create_agent(model.clone()).tool(lookup(true)).tool(other).build().unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert_eq!((outcome.text(), model.requests().len()), ("done".to_owned(), 2));
}

#[tokio::test]
async fn a_context_of_another_type_fails_the_run() {
    let agent = create_agent(fake(vec![says("hi"), says("hi")]))
        .context_schema::<UserContext>()
        .build()
        .unwrap();
    let wrong = RunConfig::default().with_context(7_u32);
    assert!(agent.invoke(vec![Message::human("x")], &wrong).await.is_err());
    // Without a context the run goes ahead, as in LangChain.
    assert_eq!(agent.run("x").await.unwrap().text(), "hi");
}

#[tokio::test]
async fn interrupts_before_and_after_steps() {
    let model = fake(vec![calls(&[("c1", "lookup", json!({}))]), says("done")]);
    let agent = create_agent(model.clone())
        .tool(lookup(false))
        .interrupt_before(["tools"])
        .interrupt_after(["model"])
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let paused = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    assert_eq!((paused.finish, paused.messages().len()), (Finish::Interrupted, 2));
    // As in Python, where the model leads straight to the tools, continuing
    // past the pause after the model does not pause again before the tools.
    // Python pauses after the model's last reply too (`interrupt_after`
    // fires whether or not anything follows).
    let again = agent.resume(Input::Continue, &thread).await.unwrap();
    assert_eq!((again.finish, again.messages().len()), (Finish::Interrupted, 4));
    let done = agent.resume(Input::Continue, &thread).await.unwrap();
    assert_eq!((done.finish, done.messages().len()), (Finish::Completed, 4));
    assert_eq!(done.text(), "done");

    // Before the tools, on a fresh thread.
    let model = fake(vec![calls(&[("c1", "lookup", json!({}))]), says("done")]);
    let agent = create_agent(model)
        .tool(lookup(false))
        .interrupt_before(["tools"])
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let paused = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    assert_eq!((paused.finish, paused.messages().len()), (Finish::Interrupted, 2));
    let done = agent.resume(Input::Continue, &thread).await.unwrap();
    assert_eq!((done.finish, done.text()), (Finish::Completed, "done".to_owned()));

    let unknown = create_agent(fake(vec![])).interrupt_before(["nowhere"]).build();
    assert!(unknown.is_err());
}

#[test]
fn an_agent_has_a_name() {
    let agent = create_agent(fake(vec![])).name("helper").build().unwrap();
    assert_eq!(agent.name(), Some("helper"));
}

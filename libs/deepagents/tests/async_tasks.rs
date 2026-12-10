//! Background subagents: updates, cancelling, listing, and notifications.

#![allow(clippy::unwrap_used, clippy::panic)]

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::*;
use deepagents::middleware::{AsyncStatus, AsyncTaskInfo};
use deepagents::*;
use langchain::{AiMessage, ChatRequest, Result};
use langgraph::InMemorySaver;
use serde_json::{Value, json};

fn worker(
    replies: Vec<Result<AiMessage>>,
    delay: Duration,
) -> (langchain::agents::Agent, Arc<langchain::testing::FakeChatModel>) {
    let model = fake(replies);
    let slow = Arc::new(Wrapped::new(model.clone()).slow(delay));
    let agent = create_deep_agent(slow)
        .without_general_purpose()
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    (agent, model)
}

fn subagents(agent: langchain::agents::Agent) -> AsyncSubAgents {
    AsyncSubAgents::new([("worker".to_owned(), "Works.".to_owned(), agent)]).unwrap()
}

/// The task id in the newest tool result.
fn last_task(request: &ChatRequest) -> String {
    let results = tool_results(request);
    let info: AsyncTaskInfo = serde_json::from_str(results.last().unwrap()).unwrap();
    info.task_id
}

fn start() -> Result<AiMessage> {
    calls(&[("start_async_task", json!({"subagent_type": "worker", "description": "first"}))])
}

async fn wait_until(tasks: &AsyncSubAgents, done: impl Fn(AsyncStatus) -> bool) -> AsyncTaskInfo {
    for _ in 0..400 {
        let list = tasks.tasks(None);
        if let Some(info) = list.first().filter(|info| done(info.status)) {
            return info.clone();
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("the task did not get there: {:?}", tasks.tasks(None));
}

#[tokio::test]
async fn queued_instructions_run_after_the_current_ones_and_the_parent_is_told() {
    let (agent, model) =
        worker(vec![says("first answer"), says("second answer")], Duration::from_millis(200));
    let tasks = subagents(agent);
    let mut events = tasks.subscribe();
    let supervisor = Scripted::new(|request| match turns(request) {
        0 => start(),
        1 => {
            let id = last_task(request);
            let update = json!({"task_id": id, "message": "second", "strategy": "enqueue"});
            calls(&[("update_async_task", update)])
        }
        _ => says("waiting"),
    });
    let agent = create_deep_agent(supervisor.clone())
        .without_general_purpose()
        .middleware(tasks.clone())
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    let updated: AsyncTaskInfo = serde_json::from_str(&results(outcome.messages())[1]).unwrap();
    assert_eq!(updated.status, AsyncStatus::Pending);

    let done = wait_until(&tasks, |status| status == AsyncStatus::Success).await;
    assert_eq!(done.result.as_deref(), Some("second answer"));
    let sent = model.requests();
    assert_eq!(sent.len(), 2);
    let texts: Vec<String> = sent[1].messages.iter().map(langchain::Message::text).collect();
    assert!(texts.contains(&"first".to_owned()) && texts.contains(&"second".to_owned()));

    let event = tokio::time::timeout(Duration::from_secs(5), events.recv()).await.unwrap().unwrap();
    assert_eq!((event.task_id, event.status), (done.task_id.clone(), AsyncStatus::Success));

    // The next run of the supervisor hears about it before its first model call.
    let _ = agent.run("anything new?").await.unwrap();
    let request = supervisor.requests().pop().unwrap();
    // One note per change, marked as Python's `add_notification_metadata`
    // marks it, with the event as its data.
    let note = request
        .messages
        .iter()
        .find(|m| {
            let text = m.text();
            text.starts_with("[Background tasks changed]") && text.contains("success")
        })
        .unwrap();
    assert!(note.text().contains(&done.task_id), "{}", note.text());
    let langchain::Message::Human { additional_kwargs, .. } = note else { panic!("{note:?}") };
    assert_eq!(additional_kwargs["lc_source"], json!("async_subagent"));
    assert_eq!(additional_kwargs["lc_data"]["task_id"], json!(done.task_id));
    assert_eq!(additional_kwargs["lc_data"]["status"], json!("success"));
}

#[tokio::test]
async fn new_instructions_can_interrupt_and_tasks_can_be_cancelled() {
    let (agent, model) = worker(vec![says("answer"), says("never")], Duration::from_millis(300));
    let tasks = subagents(agent);
    let supervisor = Scripted::new(|request| match turns(request) {
        0 => start(),
        1 => {
            let update = json!({"task_id": last_task(request), "message": "changed my mind"});
            calls(&[("update_async_task", update)])
        }
        _ => says("ok"),
    });
    let agent = create_deep_agent(supervisor)
        .without_general_purpose()
        .middleware(tasks.clone())
        .build()
        .unwrap();
    let _ = agent.run("go").await.unwrap();
    let done = wait_until(&tasks, |status| status == AsyncStatus::Success).await;
    assert_eq!(done.result.as_deref(), Some("answer"));
    // The first run was stopped before it reached the model.
    let sent = model.requests();
    assert_eq!(sent.len(), 1);
    let texts: Vec<String> = sent[0].messages.iter().map(langchain::Message::text).collect();
    assert!(texts.contains(&"changed my mind".to_owned()), "{texts:?}");

    let (agent, _) = worker(vec![says("never")], Duration::from_secs(30));
    let tasks = subagents(agent);
    let supervisor = Scripted::new(|request| match turns(request) {
        0 => start(),
        1 => calls(&[("cancel_async_task", json!({"task_id": last_task(request)}))]),
        2 => calls(&[
            ("list_async_tasks", json!({"status": "cancelled"})),
            ("list_async_tasks", json!({"status": "running"})),
            ("list_async_tasks", json!({})),
        ]),
        _ => says("ok"),
    });
    let agent = create_deep_agent(supervisor)
        .without_general_purpose()
        .middleware(tasks.clone())
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    let results = results(outcome.messages());
    let cancelled: AsyncTaskInfo = serde_json::from_str(&results[1]).unwrap();
    assert_eq!(cancelled.status, AsyncStatus::Cancelled);
    let list = |i: usize| serde_json::from_str::<Vec<Value>>(&results[i]).unwrap();
    assert_eq!(list(2).len(), 1);
    assert_eq!(list(2)[0]["status"], "cancelled");
    assert!(list(3).is_empty());
    assert_eq!(list(4).len(), 1);
}

#[tokio::test]
async fn slow_tasks_time_out() {
    let (agent, _) = worker(vec![says("late")], Duration::from_secs(30));
    let tasks = subagents(agent).with_task_timeout(Duration::from_millis(50));
    let supervisor = Scripted::new(|request| match turns(request) {
        0 => start(),
        _ => says("ok"),
    });
    let agent = create_deep_agent(supervisor)
        .without_general_purpose()
        .middleware(tasks.clone())
        .build()
        .unwrap();
    let _ = agent.run("go").await.unwrap();
    let done = wait_until(&tasks, AsyncStatus::is_terminal).await;
    assert_eq!(done.status, AsyncStatus::Timeout);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn news_after_a_final_answer_gives_the_model_another_turn() {
    // Python's `aafter_model` with `jump_to="model"`.
    let (agent, _) = worker(vec![says("found it")], Duration::from_millis(50));
    let tasks = subagents(agent);
    let supervisor = Scripted::new(|request| match turns(request) {
        0 => start(),
        1 => {
            // The task finishes while the model answers.
            std::thread::sleep(Duration::from_millis(400));
            says("waiting")
        }
        _ => says("done"),
    });
    let agent = create_deep_agent(supervisor.clone())
        .without_general_purpose()
        .middleware(tasks.clone())
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert_eq!(outcome.text(), "done");
    let requests = supervisor.requests();
    assert_eq!(requests.len(), 3);
    let last = requests[2].messages.last().unwrap().text();
    assert!(last.starts_with("[Background tasks changed]"), "{last}");
}

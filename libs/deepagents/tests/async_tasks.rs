//! Async subagents on Agent Protocol servers: the HTTP calls Python's
//! `langgraph_sdk` makes (against a mock server), the tools' answers, the
//! `async_tasks` state, notifications, and an in-process deployment.

#![allow(clippy::unwrap_used, clippy::panic)]

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::*;
use deepagents::middleware::{
    AsyncSubAgent, AsyncSubAgents, LocalDeployment, ParentNotifier, RunCreate, set_deployment,
};
use langchain::agents::{Agent, AgentOutcome, create_agent};
use langchain::{AiMessage, Message, Result};
use langgraph::{InMemorySaver, RunConfig};
use serde_json::{Value, json};
use wiremock::matchers::{body_json, header, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn spec(server: &MockServer) -> AsyncSubAgent {
    AsyncSubAgent::new("researcher", "Research agent", "research_agent").with_url(server.uri())
}

/// A plain agent with the middleware and a scripted model.
fn lead(middleware: AsyncSubAgents, replies: Vec<Result<AiMessage>>) -> Agent {
    create_agent(fake(replies)).shared_middleware(Arc::new(middleware)).build().unwrap()
}

fn task(id: &str, run: &str, status: &str) -> Value {
    json!({
        "task_id": id, "agent_name": "researcher", "thread_id": id, "run_id": run,
        "status": status, "created_at": "2024-01-15T10:30:00Z",
        "last_checked_at": "2024-01-15T10:30:00Z", "last_updated_at": "2024-01-15T10:30:00Z",
    })
}

async fn run_with_tasks(agent: &Agent, tasks: Value) -> AgentOutcome {
    let state = json!({"async_tasks": tasks});
    agent
        .invoke_with_state(vec![Message::human("go")], &state, &RunConfig::default())
        .await
        .unwrap()
}

fn tasks_of(outcome: &AgentOutcome) -> Value {
    outcome.state.data.get("async_tasks").cloned().unwrap_or(Value::Null)
}

#[tokio::test]
async fn launch_creates_a_thread_and_a_run_like_the_sdk() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/threads"))
        .and(header("x-auth-scheme", "langsmith"))
        .and(header("x-team", "blue"))
        .and(body_json(json!({"metadata": {"subagent_name": "researcher"}})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"thread_id": "thread_abc"})))
        .expect(1)
        .mount(&server)
        .await;
    // A subagent on another server: no stream options, context, or parent.
    Mock::given(method("POST"))
        .and(path("/threads/thread_abc/runs"))
        .and(body_json(json!({
            "input": {"messages": [{"role": "user", "content": "look it up"}]},
            "stream_mode": "values",
            "stream_subgraphs": false,
            "stream_resumable": false,
            "assistant_id": "research_agent",
            "webhook": "https://hooks.example/done",
        })))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"run_id": "run_xyz", "status": "pending"})),
        )
        .expect(1)
        .mount(&server)
        .await;
    let spec =
        spec(&server).with_header("x-team", "blue").with_webhook("https://hooks.example/done");
    let middleware = AsyncSubAgents::new([spec]).unwrap();
    let start = json!({"description": "look it up", "subagent_type": "researcher"});
    let agent = lead(middleware, vec![calls(&[("start_async_task", start)]), says("started")]);
    let outcome = agent.run("go").await.unwrap();
    assert_eq!(results(outcome.messages()), ["Launched async subagent. task_id: thread_abc"]);
    let tracked = &tasks_of(&outcome)["thread_abc"];
    assert_eq!(
        (&tracked["agent_name"], &tracked["run_id"], &tracked["status"], &tracked["thread_id"]),
        (&json!("researcher"), &json!("run_xyz"), &json!("running"), &json!("thread_abc"))
    );
    let created = tracked["created_at"].as_str().unwrap();
    assert_eq!((created.len(), &created[10..11]), (20, "T"));
}

#[tokio::test]
async fn launch_failures_and_unknown_types_are_answered_with_text() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/threads"))
        .respond_with(ResponseTemplate::new(503).set_body_json(json!({"detail": "server down"})))
        .mount(&server)
        .await;
    let reserved = spec(&server).with_header("x-api-key", "k");
    let other = AsyncSubAgent::new("other", "Other", "g").with_url(server.uri());
    let middleware = AsyncSubAgents::new([reserved, other]).unwrap();
    let start =
        |kind: &str| ("start_async_task", json!({"description": "d", "subagent_type": kind}));
    let agent = lead(
        middleware,
        vec![calls(&[start("researcher"), start("other"), start("nobody")]), says("ok")],
    );
    let outcome = agent.run("go").await.unwrap();
    assert_eq!(
        results(outcome.messages()),
        [
            "Failed to launch async subagent 'researcher': Cannot set reserved header 'x-api-key'",
            "Failed to launch async subagent 'other': server down",
            "Unknown async subagent type `nobody`. Available types: `researcher`, `other`",
        ]
    );
}

#[tokio::test]
async fn a_finished_task_is_reported_before_the_model_call_and_checked() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/threads/t1/runs/r1"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"run_id": "r1", "status": "success"})),
        )
        .mount(&server)
        .await;
    // Only what a check needs: no full thread state.
    Mock::given(method("POST"))
        .and(path("/threads/search"))
        .and(body_json(json!({
            "limit": 1, "offset": 0, "ids": ["t1"],
            "select": ["thread_id", "status", "interrupts"],
            "extract": {"last_message": "values.messages[-1]"},
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([{
            "thread_id": "t1", "status": "idle", "interrupts": {},
            "extracted": {"last_message": {"type": "ai", "content": "found <it>"}},
        }])))
        .mount(&server)
        .await;
    let middleware = AsyncSubAgents::new([spec(&server)]).unwrap();
    let check = ("check_async_task", json!({"task_id": " t1 "}));
    let model = Scripted::new(move |request| match turns(request) {
        0 => calls(std::slice::from_ref(&check)),
        _ => says("done"),
    });
    let agent =
        create_agent(model.clone()).shared_middleware(Arc::new(middleware)).build().unwrap();
    let outcome = run_with_tasks(&agent, json!({"t1": task("t1", "r1", "running")})).await;
    assert_eq!(
        results(outcome.messages()),
        [r#"{"status": "success", "thread_id": "t1", "result": "found <it>"}"#]
    );
    assert_eq!(tasks_of(&outcome)["t1"]["status"], "success");
    // The notification came first, escaped, labeled with its event.
    let first = &model.requests()[0];
    let note = first.messages.iter().find(|m| m.text().contains("<task-notification>")).unwrap();
    let text = note.text();
    assert!(text.starts_with(
        "An async subagent task you started has an update. This is not a message from the user"
    ));
    assert!(text.contains("<task-id>t1</task-id>\n<agent-name>researcher</agent-name>\n<status>success</status>\n<result>\nfound &lt;it&gt;\n</result>\n</task-notification>\nUse the result to continue"), "{text}");
    let kwargs = note.additional_kwargs().unwrap();
    assert_eq!(kwargs["lc_source"], "async_subagent");
    let event =
        json!({"task_id": "t1", "agent_name": "researcher", "status": "success", "run_id": "r1"});
    assert_eq!((&kwargs["lc_data"], &kwargs["deepagents_notification"]), (&event, &event));
}

#[tokio::test]
async fn errors_waits_and_unknown_ids() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/threads/te/runs/re"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"run_id": "re", "status": "error", "error": "boom"})),
        )
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/threads/tw/runs/rw"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"run_id": "rw", "status": "success"})),
        )
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/threads/search"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([{
            "thread_id": "tw", "status": "interrupted",
            "interrupts": {"task": [{"id": "i1", "value": "Approve?", "when": "during"}]},
            "extracted": {"last_message": null},
        }])))
        .mount(&server)
        .await;
    let middleware = AsyncSubAgents::new([spec(&server)]).unwrap();
    let ask = |id: &str| ("check_async_task", json!({"task_id": id}));
    let agent = lead(middleware, vec![calls(&[ask("te"), ask("tw"), ask("nope")]), says("ok")]);
    let tasks = json!({
        "te": task("te", "re", "error"),
        "tw": task("tw", "rw", "waiting"),
    });
    let outcome = run_with_tasks(&agent, tasks).await;
    assert_eq!(
        results(outcome.messages()),
        [
            r#"{"status": "error", "thread_id": "te", "error": "boom"}"#,
            r#"{"status": "waiting", "thread_id": "tw", "interrupts": [{"id": "i1", "value": "Approve?"}], "note": "The subagent is waiting for a human. The user answers it directly; you can't answer or approve it. Keep working; check again later for its result."}"#,
            "No tracked task found for task_id: 'nope'",
        ]
    );
}

#[tokio::test]
async fn updates_interrupt_or_queue_and_parallel_follow_ups_are_refused() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/threads/t1/runs"))
        .and(body_json(json!({
            "input": {"messages": [{"role": "user", "content": "more"}]},
            "stream_mode": "values", "stream_subgraphs": false, "stream_resumable": false,
            "assistant_id": "research_agent", "multitask_strategy": "enqueue",
        })))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"run_id": "r2", "status": "pending"})),
        )
        .expect(1)
        .mount(&server)
        .await;
    // `pending` and `running` tasks are checked before each model call.
    Mock::given(method("GET"))
        .and(path("/threads/t1/runs/r1"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"run_id": "r1", "status": "running"})),
        )
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/threads/t1/runs/r2"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"run_id": "r2", "status": "pending"})),
        )
        .mount(&server)
        .await;
    let middleware = AsyncSubAgents::new([spec(&server).with_update_strategy("enqueue")]).unwrap();
    let update = |text: &str| ("update_async_task", json!({"task_id": "t1", "message": text}));
    let agent = lead(middleware, vec![calls(&[update("more"), update("again")]), says("ok")]);
    let outcome = run_with_tasks(&agent, json!({"t1": task("t1", "r1", "running")})).await;
    assert_eq!(
        results(outcome.messages()),
        [
            "Queued follow-up to async subagent without interrupting its current run. task_id: t1",
            "Not sent: an earlier `update_async_task` call in this turn already queues a follow-up for task t1. Send this follow-up in a later turn, or combine the two into one message.",
        ]
    );
    let tracked = &tasks_of(&outcome)["t1"];
    assert_eq!((&tracked["run_id"], &tracked["status"]), (&json!("r2"), &json!("pending")));
    assert_eq!(tracked["superseded_run_ids"], json!(["r1"]));
}

#[tokio::test]
async fn cancel_and_list() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/threads/t1/runs/r1/cancel"))
        .and(query_param("wait", "0"))
        .and(query_param("action", "interrupt"))
        .respond_with(ResponseTemplate::new(200))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/threads/t2/runs/r2/cancel"))
        .respond_with(ResponseTemplate::new(404).set_body_json(json!({"detail": "Run not found"})))
        .mount(&server)
        .await;
    for (thread, run) in [("t1", "r1"), ("t2", "r2")] {
        Mock::given(method("GET"))
            .and(path(format!("/threads/{thread}/runs/{run}")))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(json!({"run_id": run, "status": "running"})),
            )
            .mount(&server)
            .await;
    }
    let middleware = AsyncSubAgents::new([spec(&server)]).unwrap();
    let cancel = |id: &str| ("cancel_async_task", json!({"task_id": id}));
    let agent = lead(
        middleware.clone(),
        vec![
            calls(&[cancel("t1"), cancel("t2")]),
            calls(&[("list_async_tasks", json!({"status_filter": "cancelled"}))]),
            says("ok"),
        ],
    );
    let tasks = json!({"t1": task("t1", "r1", "running"), "t2": task("t2", "r2", "success")});
    let outcome = run_with_tasks(&agent, tasks).await;
    assert_eq!(
        results(outcome.messages()),
        [
            "Cancelled async subagent task: t1",
            "Failed to cancel run: Run not found",
            "1 tracked task(s):\n- task_id: t1  agent: researcher  status: cancelled",
        ]
    );
    let empty = lead(middleware, vec![calls(&[("list_async_tasks", json!({}))]), says("ok")]);
    let outcome = empty.run("go").await.unwrap();
    assert_eq!(results(outcome.messages()), ["No async subagent tasks tracked."]);
}

#[tokio::test]
async fn sdk_payloads_have_python_shapes() {
    let mut run = RunCreate::new("agent");
    run.multitask_strategy = Some("reject".into());
    assert_eq!(
        run.payload(),
        json!({
            "stream_mode": "values", "stream_subgraphs": false, "stream_resumable": false,
            "assistant_id": "agent", "multitask_strategy": "reject",
        })
    );
}

/// An agent in this process that answers after a while and, as every deep
/// agent does, wakes the agent that started it.
fn worker(reply: &str, delay: Duration) -> Agent {
    let model = Arc::new(Wrapped::new(fake(vec![says(reply)])).slow(delay));
    create_agent(model)
        .middleware(ParentNotifier::new())
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap()
}

/// The only test that sets the process's deployment.
#[tokio::test]
async fn a_local_deployment_runs_tasks_and_wakes_an_idle_parent() {
    let start = ("start_async_task", json!({"description": "look", "subagent_type": "worker"}));
    let lead_model = Scripted::new(move |request| {
        let woken = request.messages.iter().any(|m| m.text().contains("<task-notification>"));
        match turns(request) {
            0 => calls(std::slice::from_ref(&start)),
            _ if woken => says("heard back"),
            _ => says("started"),
        }
    });
    let spec = AsyncSubAgent::new("worker", "Looks things up.", "worker");
    let lead_agent = create_agent(lead_model.clone())
        .shared_middleware(Arc::new(AsyncSubAgents::new([spec]).unwrap()))
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let deployment = LocalDeployment::new([
        ("lead".to_owned(), lead_agent),
        ("worker".to_owned(), worker("found it", Duration::from_millis(300))),
    ])
    .unwrap();
    let shared: Arc<dyn deepagents::middleware::AgentProtocol> = Arc::new(deployment.clone());
    set_deployment(Some(Arc::clone(&shared)));

    let thread = shared.create_thread(serde_json::Map::new()).await.unwrap();
    let thread_id = thread["thread_id"].as_str().unwrap().to_owned();
    let mut first = RunCreate::new("lead");
    first.input = Some(json!({"messages": [{"role": "user", "content": "go"}]}));
    shared.create_run(&thread_id, &first).await.unwrap();

    // The lead starts the task and ends its run; the worker finishes later
    // and wakes the idle lead with a notification run.
    let mut woken = false;
    for _ in 0..500 {
        let values = shared.get_thread(&thread_id).await.unwrap();
        let messages = values["values"]["messages"].as_array().cloned().unwrap_or_default();
        if messages.iter().any(|m| m["content"] == "heard back") && values["status"] == "idle" {
            woken = true;
            let tracked = values["values"]["async_tasks"].as_object().unwrap();
            let (_, task) = tracked.iter().next().unwrap();
            // The notification run recorded the outcome.
            assert_eq!(task["status"], "success");
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    set_deployment(None);
    assert!(woken, "{:?}", shared.get_thread(&thread_id).await.unwrap());
    let request = lead_model.requests().pop().unwrap();
    let note = request.messages.iter().find(|m| m.text().contains("<task-notification>")).unwrap();
    assert!(note.text().contains("<result>\nfound it\n</result>"), "{}", note.text());
    // Threads can be searched for their status alone.
    let lead_thread = shared
        .search_threads(&deepagents::middleware::ThreadSearch {
            ids: vec![thread_id.clone()],
            limit: 1,
            offset: 0,
            select: vec!["thread_id".into(), "status".into()],
            extract: serde_json::Map::new(),
        })
        .await
        .unwrap();
    assert_eq!(lead_thread[0], json!({"thread_id": thread_id, "status": "idle"}));
}

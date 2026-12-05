//! Grading answers against a rubric and revising them with the grader's feedback.

#![allow(clippy::unwrap_used)]

mod common;

use std::sync::{Arc, Mutex};

use common::*;
use deepagents::middleware::{
    RUBRIC_FEEDBACK_MARKER, RubricEvaluation, RubricResult, RubricState, RubricStatus,
};
use deepagents::*;
use langchain::agents::{AgentOutcome, Finish};
use langchain::testing::FakeChatModel;
use langchain::{AiMessage, Message, Result};
use langgraph::{InMemorySaver, RunConfig};
use serde_json::{Value, json};

const RUBRIC: &str = "- The poem has three lines\n- The poem mentions the sea\n";

fn verdict(result: &str, criteria: Value) -> Result<AiMessage> {
    let args = json!({"result": result, "explanation": format!("{result}!"), "criteria": criteria});
    calls(&[("GraderResponse", args)])
}

fn satisfied() -> Result<AiMessage> {
    verdict(
        "satisfied",
        json!([
            {"name": "three lines", "passed": true, "gap": null},
            {"name": "mentions the sea", "passed": true, "gap": null},
        ]),
    )
}

fn needs_revision(gap: &str) -> Result<AiMessage> {
    verdict(
        "needs_revision",
        json!([
            {"name": "three lines", "passed": true, "gap": null},
            {"name": "mentions the sea", "passed": false, "gap": gap},
        ]),
    )
}

/// A deep agent with a grader, and the evaluations its callback saw.
fn agent(
    worker: Arc<FakeChatModel>,
    grader: Arc<FakeChatModel>,
    max_iterations: u32,
) -> (langchain::agents::Agent, Arc<Mutex<Vec<RubricEvaluation>>>) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&seen);
    let rubric = RubricMiddleware::new(grader)
        .with_max_iterations(max_iterations)
        .on_evaluation(move |evaluation| sink.lock().unwrap().push(evaluation.clone()));
    let agent = create_deep_agent(worker)
        .rubric(rubric)
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    (agent, seen)
}

async fn ask(agent: &langchain::agents::Agent, rubric: Option<&str>) -> AgentOutcome {
    let thread = RunConfig::thread("t").unwrap();
    let messages = vec![Message::human("Write a poem")];
    match rubric {
        Some(rubric) => {
            agent.invoke_with_state(messages, &RubricInput::new(rubric), &thread).await.unwrap()
        }
        None => agent.invoke(messages, &thread).await.unwrap(),
    }
}

fn last_human(messages: &[Message]) -> String {
    let last = messages.iter().rev().find(|m| matches!(m, Message::Human { .. }));
    last.unwrap().text()
}

#[tokio::test]
async fn passes_first_time() {
    let worker = fake(vec![says("waves\non the\nsea")]);
    let grader = fake(vec![satisfied()]);
    let (agent, seen) = agent(worker.clone(), grader.clone(), 3);
    let outcome = ask(&agent, Some(RUBRIC)).await;

    assert_eq!(
        (outcome.finish, outcome.text().as_str()),
        (Finish::Completed, "waves\non the\nsea")
    );
    let state: RubricState = outcome.extra().unwrap();
    assert_eq!(state.status, Some(RubricStatus::Satisfied));
    assert_eq!(state.iterations, 1);
    assert_eq!(state.rubric.as_deref(), Some(RUBRIC));
    assert_eq!(state.evaluations.len(), 1);
    assert_eq!(state.evaluations[0].result, RubricResult::Satisfied);
    assert_eq!(state.evaluations[0].iteration, 0);
    assert_eq!(state.criteria.unwrap(), ["three lines", "mentions the sea"]);
    assert_eq!(worker.requests().len(), 1);
    assert!(!outcome.messages().iter().any(RubricMiddleware::is_feedback));
    assert_eq!(seen.lock().unwrap().clone(), state.evaluations);

    // The grader sees the rubric and the work, and has to answer in shape.
    let sent = &grader.requests()[0];
    let prompt = last_human(&sent.messages);
    assert!(prompt.contains("The poem mentions the sea"));
    assert!(prompt.contains("[user]\nWrite a poem"));
    assert!(prompt.contains("[assistant]\nwaves\non the\nsea"));
    assert!(sent.tools.iter().any(|tool| tool.name == "GraderResponse"));
}

#[tokio::test]
async fn fails_then_passes_with_feedback() {
    let worker = fake(vec![says("waves\non the\nshore"), says("waves\non the\nsea")]);
    let grader = fake(vec![needs_revision("Name the sea."), satisfied()]);
    let (agent, seen) = agent(worker.clone(), grader.clone(), 3);
    let outcome = ask(&agent, Some(RUBRIC)).await;

    assert_eq!(
        (outcome.finish, outcome.text().as_str()),
        (Finish::Completed, "waves\non the\nsea")
    );
    let state: RubricState = outcome.extra().unwrap();
    assert_eq!(state.status, Some(RubricStatus::Satisfied));
    assert_eq!(state.iterations, 2);
    let results: Vec<_> = state.evaluations.iter().map(|e| (e.iteration, e.result)).collect();
    assert_eq!(results, [(0, RubricResult::NeedsRevision), (1, RubricResult::Satisfied)]);
    assert_eq!(state.evaluations[0].grading_run_id, state.evaluations[1].grading_run_id);
    assert_eq!(seen.lock().unwrap().len(), 2);

    // The feedback reached the agent as a user message.
    let requests = worker.requests();
    assert_eq!(requests.len(), 2);
    let feedback = last_human(&requests[1].messages);
    assert!(feedback.starts_with(RUBRIC_FEEDBACK_MARKER));
    assert!(feedback.contains("Grader feedback: needs_revision!"));
    assert!(feedback.contains("- mentions the sea: Name the sea."));
    assert!(feedback.contains("Passing criteria (do not regress):\n- three lines"));
    assert_eq!(outcome.messages().iter().filter(|m| RubricMiddleware::is_feedback(m)).count(), 1);

    // The second pass judges the criteria the first one found.
    let prompt = last_human(&grader.requests()[1].messages);
    assert!(prompt.contains("1. three lines\n2. mentions the sea"));
    assert!(prompt.contains("[rubric_grader]\n"));
}

#[tokio::test]
async fn stops_at_max_iterations() {
    let worker = fake(vec![says("one"), says("two")]);
    let grader = fake(vec![needs_revision("No sea."), needs_revision("Still no sea.")]);
    let (agent, seen) = agent(worker.clone(), grader.clone(), 2);
    let outcome = ask(&agent, Some(RUBRIC)).await;

    // The last answer stands; the status tells that the cap was hit.
    assert_eq!((outcome.finish, outcome.text().as_str()), (Finish::Completed, "two"));
    let state: RubricState = outcome.extra().unwrap();
    assert_eq!(state.status, Some(RubricStatus::MaxIterationsReached));
    assert_eq!(state.iterations, 2);
    assert_eq!(state.evaluations.last().unwrap().result, RubricResult::NeedsRevision);
    assert_eq!(worker.requests().len(), 2);
    assert_eq!(grader.requests().len(), 2);
    assert_eq!(seen.lock().unwrap().len(), 2);
    assert_eq!(outcome.messages().iter().filter(|m| RubricMiddleware::is_feedback(m)).count(), 1);
}

#[tokio::test]
async fn without_a_rubric_nothing_is_graded() {
    let grader = fake(Vec::new());
    let (agent, _) = agent(fake(vec![says("hi")]), grader.clone(), 3);
    let outcome = ask(&agent, None).await;
    assert_eq!((outcome.finish, outcome.text().as_str()), (Finish::Completed, "hi"));
    assert_eq!(outcome.extra::<RubricState>().unwrap(), RubricState::default());
    assert!(grader.requests().is_empty());
}

#[tokio::test]
async fn grader_errors_end_the_grading_run() {
    let grader = fake(vec![Ok(AiMessage::new("not json"))]);
    let (agent, _) = agent(fake(vec![says("hi")]), grader, 3);
    let outcome = ask(&agent, Some(RUBRIC)).await;
    assert_eq!((outcome.finish, outcome.text().as_str()), (Finish::Completed, "hi"));
    let state: RubricState = outcome.extra().unwrap();
    assert_eq!(state.status, Some(RubricStatus::GraderError));
    assert!(state.evaluations[0].explanation.starts_with("grader error"));
}

#[tokio::test]
async fn the_rubric_stays_and_a_finished_run_starts_over() {
    let worker = fake(vec![says("a"), says("b")]);
    let grader = fake(vec![satisfied(), satisfied()]);
    let (agent, _) = agent(worker, grader.clone(), 3);
    let first: RubricState = ask(&agent, Some(RUBRIC)).await.extra().unwrap();
    // Asked again without a rubric, the saved one is used for a new run.
    let second: RubricState = ask(&agent, None).await.extra().unwrap();
    assert_eq!(grader.requests().len(), 2);
    assert_eq!(second.rubric.as_deref(), Some(RUBRIC));
    assert_eq!((second.iterations, second.evaluations.len()), (1, 1));
    assert_ne!(first.grading_run_id, second.grading_run_id);
}

#[tokio::test]
async fn an_unchecked_criterion_is_not_a_pass() {
    // The second pass leaves out a criterion the first one found, twice.
    let partial =
        || verdict("satisfied", json!([{"name": "three lines", "passed": true, "gap": null}]));
    let worker = fake(vec![says("a"), says("b")]);
    let grader = fake(vec![needs_revision("No sea."), partial(), partial()]);
    let (agent, _) = agent(worker.clone(), grader.clone(), 2);
    let outcome = ask(&agent, Some(RUBRIC)).await;
    let state: RubricState = outcome.extra().unwrap();
    let last = state.evaluations.last().unwrap();
    assert!(last.unverified);
    assert_eq!(last.result, RubricResult::NeedsRevision);
    assert_eq!(state.status, Some(RubricStatus::MaxIterationsReached));
    assert_eq!(grader.requests().len(), 3);
    assert!(last_human(&grader.requests()[2].messages).contains("previous verdict judged 1"));
}

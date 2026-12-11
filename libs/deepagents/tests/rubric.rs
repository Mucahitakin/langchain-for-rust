//! Grading answers against a rubric and revising them with the grader's feedback.

#![allow(clippy::unwrap_used)]

mod common;

use std::sync::{Arc, Mutex};

use common::*;
use deepagents::middleware::{
    RUBRIC_GRADER_MESSAGE_SOURCE, RubricEvaluation, RubricResult, RubricState, RubricStatus,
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

/// The rubric state saved for the thread; as in Python, all but `rubric` are
/// private, so a run's output does not show them.
async fn saved(agent: &langchain::agents::Agent) -> RubricState {
    let thread = RunConfig::thread("t").unwrap();
    let snapshot = agent.graph().get_state(&thread).await.unwrap().unwrap();
    snapshot.state.extra().unwrap()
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
    // Private, as in Python.
    assert!(outcome.state.data.keys().all(|key| !key.starts_with("_rubric")));
    let state = saved(&agent).await;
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
    let state = saved(&agent).await;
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
    assert_eq!(
        feedback,
        "A grader reviewed your work against the rubric and asked for revisions before we can \
         finish.\n\nGrader feedback: needs_revision!\n\nCriteria that still need work:\n- \
         mentions the sea: Name the sea.\n\nCriteria already satisfied -- do not regress \
         these:\n- three lines\n\nAddress every failing criterion without regressing any \
         criterion that already passes, then respond when you believe the rubric is satisfied."
    );
    // Tagged as Python does: `name` and `additional_kwargs["lc_source"]`.
    let message = requests[1].messages.iter().rev().find(|m| matches!(m, Message::Human { .. }));
    let message = message.unwrap();
    assert_eq!(message.name(), Some(RUBRIC_GRADER_MESSAGE_SOURCE));
    assert_eq!(
        message.additional_kwargs().unwrap().get("lc_source"),
        Some(&json!(RUBRIC_GRADER_MESSAGE_SOURCE))
    );
    assert!(RubricMiddleware::is_feedback(message));
    assert!(!RubricMiddleware::is_feedback(&Message::human("[rubric_grader]\nfix it")));
    assert_eq!(outcome.messages().iter().filter(|m| RubricMiddleware::is_feedback(m)).count(), 1);

    // The second pass judges the criteria the first one found.
    let prompt = last_human(&grader.requests()[1].messages);
    assert!(prompt.contains("1. three lines\n2. mentions the sea"));
    // Python labels the feedback `user` in the grader's transcript.
    assert!(prompt.contains("[user]\nA grader reviewed your work"));
}

#[tokio::test]
async fn stops_at_max_iterations() {
    let worker = fake(vec![says("one"), says("two")]);
    let grader = fake(vec![needs_revision("No sea."), needs_revision("Still no sea.")]);
    let (agent, seen) = agent(worker.clone(), grader.clone(), 2);
    let outcome = ask(&agent, Some(RUBRIC)).await;

    // The last answer stands; the status tells that the cap was hit.
    assert_eq!((outcome.finish, outcome.text().as_str()), (Finish::Completed, "two"));
    let state = saved(&agent).await;
    assert_eq!(state.status, Some(RubricStatus::MaxIterationsReached));
    assert_eq!(state.iterations, 2);
    // As in Python, the last pass is recorded and reported as
    // `max_iterations_reached`, not `needs_revision`.
    let results: Vec<_> = state.evaluations.iter().map(|e| e.result).collect();
    assert_eq!(results, [RubricResult::NeedsRevision, RubricResult::MaxIterationsReached]);
    assert_eq!(worker.requests().len(), 2);
    assert_eq!(grader.requests().len(), 2);
    assert_eq!(seen.lock().unwrap().clone(), state.evaluations);
    assert_eq!(outcome.messages().iter().filter(|m| RubricMiddleware::is_feedback(m)).count(), 1);
}

#[tokio::test]
async fn without_a_rubric_nothing_is_graded() {
    let grader = fake(Vec::new());
    let (agent, _) = agent(fake(vec![says("hi")]), grader.clone(), 3);
    let outcome = ask(&agent, None).await;
    assert_eq!((outcome.finish, outcome.text().as_str()), (Finish::Completed, "hi"));
    assert_eq!(saved(&agent).await, RubricState::default());
    assert!(grader.requests().is_empty());
}

#[tokio::test]
async fn grader_errors_end_the_grading_run() {
    let grader = fake(vec![Ok(AiMessage::new("not json"))]);
    let (agent, _) = agent(fake(vec![says("hi")]), grader, 3);
    let outcome = ask(&agent, Some(RUBRIC)).await;
    assert_eq!((outcome.finish, outcome.text().as_str()), (Finish::Completed, "hi"));
    let state = saved(&agent).await;
    assert_eq!(state.status, Some(RubricStatus::GraderError));
    assert!(state.evaluations[0].explanation.starts_with("grader error"));
}

#[tokio::test]
async fn the_rubric_stays_and_a_finished_run_starts_over() {
    let worker = fake(vec![says("a"), says("b")]);
    let grader = fake(vec![satisfied(), satisfied()]);
    let (agent, _) = agent(worker, grader.clone(), 3);
    let _ = ask(&agent, Some(RUBRIC)).await;
    let first = saved(&agent).await;
    // Asked again without a rubric, the saved one is used for a new run.
    let _ = ask(&agent, None).await;
    let second = saved(&agent).await;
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
    let _ = ask(&agent, Some(RUBRIC)).await;
    let state = saved(&agent).await;
    let last = state.evaluations.last().unwrap();
    assert!(last.unverified);
    assert_eq!(last.result, RubricResult::MaxIterationsReached);
    assert_eq!(state.status, Some(RubricStatus::MaxIterationsReached));
    assert_eq!(grader.requests().len(), 3);
    assert!(last_human(&grader.requests()[2].messages).contains("previous verdict judged 1"));
}

/// A plain agent with only the rubric middleware.
fn plain_agent(
    worker: Arc<FakeChatModel>,
    rubric: RubricMiddleware,
    limits: langchain::agents::AgentLimits,
) -> langchain::Result<langchain::agents::Agent> {
    let echo = langchain::tools::FnTool::new(
        "echo",
        "Echoes.",
        |args: serde_json::Map<String, Value>| async move { Ok(Value::Object(args).to_string()) },
    )?;
    langchain::agents::create_agent(worker)
        .tool(echo)
        .middleware(rubric)
        .limits(limits)
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
}

#[tokio::test]
async fn zero_iterations_fail_the_build() {
    let rubric = RubricMiddleware::new(fake(Vec::new())).with_max_iterations(0);
    let built = plain_agent(fake(Vec::new()), rubric, Default::default());
    let error = built.err().unwrap().to_string();
    assert!(error.contains("must be positive, got 0"), "{error}");
}

#[tokio::test]
async fn a_run_that_hit_a_limit_is_sent_back_until_max_iterations() {
    let worker = fake(vec![calls(&[("echo", json!({"a": 1}))]), says("unused")]);
    let grader = fake(vec![
        needs_revision("No sea."),
        needs_revision("Still no sea."),
        needs_revision("No sea yet."),
        satisfied(),
    ]);
    let limits = langchain::agents::AgentLimits { max_turns: 1, ..Default::default() };
    let agent = plain_agent(worker.clone(), RubricMiddleware::new(grader.clone()), limits).unwrap();
    let outcome = ask(&agent, Some(RUBRIC)).await;

    // Sent back within the run, as in Deep Agents: the turn limit ends it again
    // each time, until the grader has run `max_iterations` times.
    assert_eq!(outcome.finish, Finish::TurnLimit);
    assert_eq!((worker.requests().len(), grader.requests().len()), (1, 3));
    let state = saved(&agent).await;
    assert_eq!(state.status, Some(RubricStatus::MaxIterationsReached));
    assert_eq!(state.iterations, 3);
    let feedback = outcome.messages().iter().filter(|m| RubricMiddleware::is_feedback(m)).count();
    assert_eq!(feedback, 2);
}

#[tokio::test]
async fn a_run_that_hit_a_limit_can_still_satisfy_the_grader_in_the_same_run() {
    let worker = fake(vec![
        says(
            "waves
on the
sea",
        ),
        says("unused"),
    ]);
    let grader = fake(vec![needs_revision("Say it again."), satisfied()]);
    let limits = langchain::agents::AgentLimits { max_turns: 1, ..Default::default() };
    let agent = plain_agent(worker.clone(), RubricMiddleware::new(grader.clone()), limits).unwrap();
    let outcome = ask(&agent, Some(RUBRIC)).await;

    // The first pass completed; the revision hit the turn limit and was graded
    // again without another model call.
    assert_eq!(outcome.finish, Finish::TurnLimit);
    assert_eq!(worker.requests().len(), 1);
    let state = saved(&agent).await;
    assert_eq!((state.status, state.iterations), (Some(RubricStatus::Satisfied), 2));
}

/// Notes what the grader's state holds before each of its model calls.
struct Counting(Arc<Mutex<Vec<u32>>>);

#[async_trait::async_trait]
impl langchain::agents::middleware::Middleware for Counting {
    async fn before_model(
        &self,
        state: &langchain::agents::AgentState,
        _: &langgraph::Context,
    ) -> Result<langchain::agents::middleware::Hook> {
        self.0.lock().unwrap().push(state.extra::<GraderNotes>()?.pass_index);
        Ok(Default::default())
    }
}

#[derive(Debug, Default, serde::Serialize, serde::Deserialize, schemars::JsonSchema)]
struct GraderNotes {
    #[serde(default)]
    pass_index: u32,
}

#[tokio::test]
async fn the_grader_takes_middleware_state_and_prepared_messages() {
    let calls_seen = Arc::new(Mutex::new(Vec::new()));
    let grader = fake(vec![satisfied()]);
    let rubric = RubricMiddleware::new(grader.clone())
        .with_grader_middleware(Counting(Arc::clone(&calls_seen)))
        .with_grader_state_schema::<GraderNotes>()
        .with_grader_state(|_, iteration| Ok(GraderNotes { pass_index: iteration + 7 }))
        .with_prepare_messages(|messages| {
            messages.into_iter().filter(|m| !m.text().contains("secret")).collect()
        });
    let worker = fake(vec![says("the secret plan"), says("unused")]);
    let agent = plain_agent(worker, rubric, Default::default()).unwrap();
    let outcome = ask(&agent, Some(RUBRIC)).await;

    assert_eq!(outcome.finish, Finish::Completed);
    assert_eq!(*calls_seen.lock().unwrap(), [7]);
    let prompt = last_human(&grader.requests()[0].messages);
    assert!(prompt.contains("[user]\nWrite a poem"));
    assert!(!prompt.contains("secret"));
}

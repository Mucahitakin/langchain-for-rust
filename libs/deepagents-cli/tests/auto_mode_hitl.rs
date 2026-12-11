//! Python's `AutoModeHITLMiddleware`: the classifier schema and its
//! validation, the unavailable reasons, and routing through a fake agent in
//! Auto, Manual and YOLO with a fake classifier.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use deepagents_cli::approvals::auto::middleware::{
    AutoModeHitl, AutoModeSettings, ReviewError, batch_id, classifier_batch_schema,
    classifier_unavailable_reason, is_classifier_context_overflow, validate_classifier_batch,
};
use deepagents_cli::approvals::mode::{ApprovalMode, CliContext, write_approval_mode};
use langchain::agents::middleware::InterruptOnConfig;
use langchain::agents::{Agent, DecisionKind};
use langchain::language_models::ChatModel;
use langchain::testing::FakeChatModel;
use langchain::tools::FnTool;
use langchain::{AiMessage, ContentBlock, Message, StopReason, ToolCall};
use langgraph::{InMemorySaver, InMemoryStore, RunConfig, Store};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

#[test]
fn the_schema_matches_pydantic() {
    // `json.dumps(_ClassifierBatch.model_json_schema(), sort_keys=True,
    // separators=(",", ":"))` hashed, from pydantic 2.
    let text = deepagents_cli::mcp::trust::canonical_json(&classifier_batch_schema());
    let digest = deepagents_cli::mcp::trust::hex(&Sha256::digest(text.as_bytes()));
    assert_eq!(digest, "0ab07de3ccc89604c5c1969a86850c8fc7cc45bab93e6aebc8addd93cf58cc46");
}

#[test]
fn verdicts_are_validated_like_pydantic() {
    let ok = json!({"decisions": [
        {"decision": "deny", "category": "other_policy", "reason": "no", "action_index": 0},
        {"decision": "allow", "category": "trust_boundary", "reason": "", "action_index": 1},
    ]});
    let verdicts = validate_classifier_batch(&ok).unwrap();
    assert_eq!(verdicts.len(), 2);
    assert_eq!(verdicts[1].action_index, 1);
    for bad in [
        json!({"decisions": [], "extra": 1}),
        json!({}),
        json!({"decisions": [{"decision": "deny", "category": "other_policy", "reason": " ",
            "action_index": 0}]}),
        json!({"decisions": [{"decision": "allow", "category": "nope", "reason": "",
            "action_index": 0}]}),
        json!({"decisions": [{"decision": "allow", "category": "other_policy", "reason": "",
            "action_index": -1}]}),
        json!({"decisions": [{"decision": "allow", "category": "other_policy", "reason": "",
            "action_index": "0"}]}),
        json!({"decisions": [{"decision": "allow", "category": "other_policy", "reason": "",
            "action_index": 0, "tool_call_id": "x"}]}),
    ] {
        assert!(validate_classifier_batch(&bad).is_err(), "{bad}");
    }
}

#[test]
fn unavailable_reasons_match_python() {
    let deadline = ReviewError::Deadline(20.0);
    assert_eq!(
        classifier_unavailable_reason(&deadline, 20.0, None, Some("openai:gpt")),
        "configured classifier model openai:gpt did not respond within 20s"
    );
    assert_eq!(
        classifier_unavailable_reason(&deadline, 2.5, Some("haiku"), None),
        "classifier model haiku did not respond within 2.5s"
    );
    let construction =
        ReviewError::ConstructionDeadline { spec: "openai:gpt".into(), seconds: 30.0 };
    assert_eq!(
        classifier_unavailable_reason(&construction, 20.0, None, Some("openai:gpt")),
        "configured classifier model openai:gpt could not be built within 30s"
    );
    let missing = ReviewError::ModelUnavailable("x:y".into());
    assert_eq!(
        classifier_unavailable_reason(&missing, 20.0, None, Some("x:y")),
        "configured classifier model x:y is unavailable"
    );
    let invalid = ReviewError::Validation("bad".into());
    assert_eq!(
        classifier_unavailable_reason(&invalid, 20.0, None, None),
        "failed (ValidationError)"
    );
    assert_eq!(
        classifier_unavailable_reason(&invalid, 20.0, Some("m"), None),
        "classifier model m failed (ValidationError)"
    );
    assert!(is_classifier_context_overflow(&langchain_core::Error::Provider {
        provider: "openai".into(),
        status: Some(400),
        message: "This model's maximum context length is 8192 tokens".into(),
        retryable: false,
        retry_after: None,
    }));
}

#[derive(Deserialize, JsonSchema)]
struct Args {
    n: i64,
}

fn reply(calls: Vec<ToolCall>) -> langchain::Result<AiMessage> {
    Ok(AiMessage {
        content: calls.into_iter().map(ContentBlock::ToolCall).collect(),
        stop_reason: Some(StopReason::ToolUse),
        ..Default::default()
    })
}

fn verdict(decision: &str, category: &str, reason: &str) -> langchain::Result<AiMessage> {
    reply(vec![ToolCall {
        extras: Default::default(),
        id: "v".into(),
        name: "_ClassifierBatch".into(),
        args: json!({"decisions": [{"decision": decision, "category": category,
            "reason": reason, "action_index": 0}]}),
    }])
}

async fn run(
    mode: ApprovalMode,
    classifier: Option<langchain::Result<AiMessage>>,
) -> (langchain::agents::AgentOutcome, Arc<dyn Store>) {
    let main = Arc::new(FakeChatModel::new(vec![
        reply(vec![ToolCall {
            extras: Default::default(),
            id: "c1".into(),
            name: "danger".into(),
            args: json!({"n": 1}),
        }]),
        Ok(AiMessage::new("done")),
    ]));
    let danger =
        FnTool::new(
            "danger",
            "Does something.",
            |x: Args| async move { Ok(format!("ran {}", x.n)) },
        )
        .unwrap();
    let mut settings = AutoModeSettings::new(std::env::temp_dir());
    settings.classifier_model = Some("fake:classifier".into());
    let reply = std::sync::Mutex::new(classifier);
    settings.classifier_builder =
        Some(Arc::new(move |_spec: &str| match reply.lock().unwrap().take() {
            Some(answer) => {
                let model: Arc<dyn ChatModel> = Arc::new(FakeChatModel::new(vec![answer]));
                Ok(model)
            }
            None => Err("no classifier".to_owned()),
        }));
    let auto = AutoModeHitl::new(
        vec![(
            "danger".into(),
            InterruptOnConfig::new([DecisionKind::Approve, DecisionKind::Reject]),
        )],
        settings,
    )
    .unwrap();
    let store: Arc<dyn Store> = Arc::new(InMemoryStore::new());
    write_approval_mode(store.as_ref(), "t1", mode).await.unwrap();
    let agent: Agent = Agent::builder(main)
        .tool(danger)
        .middleware(auto)
        .approve_by_interrupt()
        .store(Arc::clone(&store))
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let config = RunConfig::thread("t1").unwrap().with_context(CliContext::for_thread("t1", mode));
    let outcome = agent.invoke(vec![Message::human("go")], &config).await.unwrap();
    (outcome, store)
}

fn tool_results(outcome: &langchain::agents::AgentOutcome) -> Vec<(bool, String)> {
    outcome
        .messages()
        .iter()
        .filter_map(|m| match m {
            Message::Tool(result) => Some((result.is_error, result.content.clone())),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn auto_runs_what_the_classifier_allows() {
    let (outcome, _) = run(ApprovalMode::Auto, Some(verdict("allow", "other_policy", ""))).await;
    assert_eq!(tool_results(&outcome), vec![(false, "ran 1".to_owned())]);
}

#[tokio::test]
async fn auto_denies_what_the_classifier_denies() {
    let (outcome, _) =
        run(ApprovalMode::Auto, Some(verdict("deny", "destructive_action", "not asked"))).await;
    let results = tool_results(&outcome);
    assert_eq!(results, vec![(true, "Auto denied [destructive_action]: not asked".to_owned())]);
    let denied = outcome.messages().iter().find_map(|m| match m {
        Message::Tool(result) => Some(result.additional_kwargs.clone()),
        _ => None,
    });
    assert_eq!(denied.unwrap().get("deepagents_code_auto_denied"), Some(&Value::Bool(true)));
}

#[tokio::test]
async fn an_unbuildable_classifier_denies_with_its_reason() {
    let (outcome, store) = run(ApprovalMode::Auto, None).await;
    assert_eq!(
        tool_results(&outcome),
        vec![(
            true,
            "Auto denied [classifier unavailable]: configured classifier model fake:classifier \
             is unavailable"
                .to_owned()
        )]
    );
    let key = deepagents_cli::approvals::mode::approval_mode_key("t1");
    let namespace: Vec<String> =
        ["deepagents_code", "auto_mode_counters"].iter().map(|s| (*s).to_owned()).collect();
    let counters = store.get(&namespace, &key).await.unwrap();
    assert!(counters.is_some());
}

#[tokio::test]
async fn manual_asks_a_person() {
    let (outcome, _) = run(ApprovalMode::Manual, None).await;
    let approvals = outcome.approvals();
    assert_eq!(approvals.len(), 1);
    assert_eq!(approvals[0].1.action_requests[0].name, "danger");
    assert!(tool_results(&outcome).is_empty());
}

#[tokio::test]
async fn yolo_runs_without_review() {
    let (outcome, _) = run(ApprovalMode::Yolo, None).await;
    assert_eq!(tool_results(&outcome), vec![(false, "ran 1".to_owned())]);
}

#[test]
fn batch_ids_hash_the_call_ids() {
    let a =
        ToolCall { extras: Default::default(), id: "a".into(), name: "x".into(), args: json!({}) };
    let b =
        ToolCall { extras: Default::default(), id: "b".into(), name: "x".into(), args: json!({}) };
    let expected = deepagents_cli::mcp::trust::hex(&Sha256::digest(b"a\0b"));
    assert_eq!(batch_id(&[&a, &b]), expected);
}

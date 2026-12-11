//! Human review of tool calls: the `respond` decision and per-call interrupts.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use langchain::agents::middleware::{self, DEFAULT_EDIT_NOTICE, InterruptOn};
use langchain::agents::*;
use langchain::testing::FakeChatModel;
use langchain::tools::FnTool;
use langchain::*;
use langgraph::{InMemorySaver, RunConfig};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize, JsonSchema)]
struct Ask {
    n: i64,
}

fn call(id: &str, name: &str, args: Value) -> ContentBlock {
    ContentBlock::ToolCall(ToolCall {
        extras: Default::default(),
        id: id.into(),
        name: name.into(),
        args,
    })
}

fn script() -> Vec<Result<AiMessage>> {
    vec![
        Ok(AiMessage {
            content: vec![
                call("1", "wipe", json!({"n": 1})),
                call("2", "echo", json!({"n": 2})),
                call("3", "wipe", json!({"n": 3})),
                call("4", "wipe", json!({"n": 4})),
            ],
            stop_reason: Some(StopReason::ToolUse),
            ..Default::default()
        }),
        Ok(AiMessage {
            content: vec![ContentBlock::text("ok")],
            stop_reason: Some(StopReason::EndTurn),
            ..Default::default()
        }),
    ]
}

fn setup() -> (Arc<AtomicUsize>, AgentBuilder) {
    let model = Arc::new(FakeChatModel::new(script()));
    let wipes = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&wipes);
    let wipe = FnTool::new("wipe", "Deletes.", move |x: Ask| {
        counter.fetch_add(1, Ordering::SeqCst);
        async move { Ok(format!("wiped {}", x.n)) }
    })
    .unwrap();
    let echo = FnTool::new("echo", "Echoes.", |x: Ask| async move { Ok(x.n.to_string()) });
    let agent = Agent::builder(model)
        .tool(wipe)
        .tool(echo.unwrap())
        .approve_tools(["wipe"])
        .checkpointer(Arc::new(InMemorySaver::new()));
    (wipes, agent)
}

fn results(outcome: &AgentOutcome) -> Vec<(String, String, bool)> {
    let mut results: Vec<_> = outcome
        .messages()
        .iter()
        .filter_map(|m| match m {
            Message::Tool(t) => Some((t.tool_call_id.clone(), t.content.clone(), t.is_error)),
            _ => None,
        })
        .collect();
    results.sort();
    results
}

#[tokio::test]
async fn a_response_replaces_the_tool_result() {
    let (wipes, agent) = setup();
    let agent = agent.approve_by_interrupt().build().unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    let [(id, request)] = &outcome.approvals()[..] else { panic!("expected one request") };
    assert_eq!(request.action_requests.len(), 3);
    assert_eq!(request.action_requests[1].args, json!({"n": 3}));
    assert!(request.review_configs[0].allowed_decisions.contains(&DecisionKind::Respond));

    // As in Python, a blank response is a response.
    let respond = Decision::Respond { message: "it is already clean".into() };
    let decisions = vec![respond, Decision::Approve, Decision::Reject { message: None }];
    let outcome = agent.decide([(id.clone(), decisions)], &thread).await.unwrap();
    assert_eq!(outcome.finish, Finish::Completed);
    assert_eq!(wipes.load(Ordering::SeqCst), 1);
    let results = results(&outcome);
    assert_eq!(results[0], ("1".into(), "it is already clean".into(), false));
    assert_eq!(results[2], ("3".into(), "wiped 3".into(), false));
    let rejected = "User rejected the tool call for `wipe` with id 4. The tool was not executed. \
                    Do not retry this tool call unless the user explicitly requests it.";
    assert_eq!(results[3], ("4".into(), rejected.into(), true));
    // The made-up results carry Python's notification metadata.
    let kwargs = |id: &str| {
        outcome
            .messages()
            .iter()
            .find_map(|m| match m {
                Message::Tool(t) if t.tool_call_id == id => Some(t.additional_kwargs.clone()),
                _ => None,
            })
            .unwrap()
    };
    assert_eq!(kwargs("1")["lc_source"], "hitl_interrupt_decision");
    assert_eq!(kwargs("1")["lc_data"], json!({"decision": "respond"}));
    assert_eq!(kwargs("4")["lc_data"], json!({"decision": "reject"}));
    assert!(kwargs("3").is_empty());
}

#[tokio::test]
async fn responses_can_be_disallowed() {
    let (wipes, agent) = setup();
    let agent = agent
        .approve_tool_with("wipe", &[DecisionKind::Approve, DecisionKind::Reject])
        .approve_by_interrupt()
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    let id = outcome.approvals()[0].0.clone();
    let respond = Decision::Respond { message: "done".into() };
    let decisions = vec![respond, Decision::Approve, Decision::Approve];
    let error = agent.decide([(id.clone(), decisions)], &thread).await.unwrap_err();
    assert_eq!(wipes.load(Ordering::SeqCst), 0);
    assert!(error.to_string().contains(
        "Unexpected human decision: {'type': 'respond', 'message': 'done'}. Decision type \
         'respond' is not allowed for tool 'wipe'. Expected one of ['approve', 'reject'] based \
         on the tool's configuration."
    ));
    // As in Python, which raises after `interrupt()` returned, the answer
    // was saved: every later resume gets it back and fails the same way.
    let error = agent.decide([(id, vec![Decision::Approve; 3])], &thread).await.unwrap_err();
    assert!(error.to_string().contains("Decision type 'respond' is not allowed"), "{error}");
    assert_eq!(wipes.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn per_call_mode_asks_about_each_call_on_its_own() {
    let (wipes, agent) = setup();
    let agent = agent.approve_by_interrupt_with(InterruptMode::PerCall).build().unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    assert_eq!(outcome.finish, Finish::Interrupted);
    assert!(outcome.approvals().is_empty());
    let approvals = outcome.tool_approvals();
    assert_eq!(approvals.len(), 3);
    // Python's `ToolApprovalRequest`.
    let raw = outcome.interrupts.iter().find(|open| open.value["tool_call_id"] == "1").unwrap();
    assert_eq!(
        raw.value,
        json!({
            "type": "tool_approval",
            "tool_call_id": "1",
            "name": "wipe",
            "args": {"n": 1},
            "description": "Tool execution requires approval\n\nTool: wipe\nArgs: {'n': 1}",
        })
    );
    let id_of = |call: &str| {
        approvals
            .iter()
            .find(|(_, request)| request.tool_call_id == call)
            .map(|(id, _)| id.clone())
            .unwrap()
    };
    let (first, third, fourth) = (id_of("1"), id_of("3"), id_of("4"));

    // Answering one call runs it; the others stay open.
    let outcome = agent.decide_each([(first, Decision::Approve)], &thread).await.unwrap();
    assert_eq!((outcome.finish, wipes.load(Ordering::SeqCst)), (Finish::Interrupted, 1));
    assert_eq!(outcome.tool_approvals().len(), 2);

    // An edit may not switch tools, nor leave out required arguments; the
    // question stays open.
    let other = Action { name: "echo".into(), args: json!({"n": 30}) };
    let wrong = Decision::Edit { edited_action: other };
    let error = agent.decide_each([(third.clone(), wrong)], &thread).await.unwrap_err();
    assert_eq!(wipes.load(Ordering::SeqCst), 1);
    assert!(error.to_string().contains(
        "1 validation error for tagged-union[ApproveDecision,function-wrap[_as_sent()],\
         RejectDecision,RespondDecision]\nedit.edited_action.name\n  Input should be 'wipe' \
         [type=literal_error, input_value='echo', input_type=str]"
    ));
    let missing = Action { name: "wipe".into(), args: json!({"n": "x"}) };
    let wrong = Decision::Edit { edited_action: missing };
    let error = agent.decide_each([(third.clone(), wrong)], &thread).await.unwrap_err();
    assert!(error.to_string().contains(
        "edit.edited_action.args.n\n  Input should be a valid integer, unable to parse string \
         as an integer [type=int_parsing, input_value='x', input_type=str]"
    ));
    // As in Python, the questions are still open, and each has its schema.
    let state = agent.graph().get_state(&thread).await.unwrap().unwrap();
    assert_eq!(state.interrupts.len(), 2);
    let schema = state.interrupts[0].response_schema.as_ref().unwrap();
    // Pydantic's `TypeAdapter(_decision_schema(...)).json_schema()`, with
    // this tool's own argument schema as `Ask`.
    let python = r##"{"$defs": {"ApproveDecision": {"description": "Response when a human approves the action.", "properties": {"type": {"const": "approve", "title": "Type", "type": "string"}}, "required": ["type"], "title": "ApproveDecision", "type": "object"}, "Ask": {}, "EditDecision": {"properties": {"type": {"const": "edit", "title": "Type", "type": "string"}, "edited_action": {"$ref": "#/$defs/EditedAction"}}, "required": ["type", "edited_action"], "title": "EditDecision", "type": "object"}, "EditedAction": {"properties": {"name": {"const": "wipe", "title": "Name", "type": "string"}, "args": {"$ref": "#/$defs/Ask"}}, "required": ["name", "args"], "title": "EditedAction", "type": "object"}, "RejectDecision": {"description": "Response when a human rejects the action.", "properties": {"type": {"const": "reject", "title": "Type", "type": "string"}, "message": {"title": "Message", "type": "string"}}, "required": ["type"], "title": "RejectDecision", "type": "object"}, "RespondDecision": {"description": "Response when a human answers on behalf of the tool, skipping execution.\n\nUsed for \"ask user\" style tools whose real implementation is the human's\nresponse. The tool is not executed; instead, a synthetic `ToolMessage` with\n`status=\"success\"` and the provided `message` is returned to the model.", "properties": {"type": {"const": "respond", "title": "Type", "type": "string"}, "message": {"title": "Message", "type": "string"}}, "required": ["type", "message"], "title": "RespondDecision", "type": "object"}}, "discriminator": {"mapping": {"approve": "#/$defs/ApproveDecision", "edit": "#/$defs/EditDecision", "reject": "#/$defs/RejectDecision", "respond": "#/$defs/RespondDecision"}, "propertyName": "type"}, "oneOf": [{"$ref": "#/$defs/ApproveDecision"}, {"$ref": "#/$defs/EditDecision"}, {"$ref": "#/$defs/RejectDecision"}, {"$ref": "#/$defs/RespondDecision"}]}"##;
    let mut python: serde_json::Value = serde_json::from_str(python).unwrap();
    python["$defs"]["Ask"] = schema["$defs"]["Ask"].clone();
    assert_eq!(schema["$defs"]["Ask"]["title"], "Ask");
    assert_eq!(*schema, python);
    assert_eq!(schema["discriminator"]["propertyName"], "type");
    assert_eq!(schema["$defs"]["EditedAction"]["properties"]["name"]["const"], "wipe");

    let edit =
        Decision::Edit { edited_action: Action { name: "wipe".into(), args: json!({"n": 30}) } };
    let respond = Decision::Respond { message: "skipped".into() };
    let outcome = agent.decide_each([(third, edit), (fourth, respond)], &thread).await.unwrap();
    assert_eq!((outcome.finish, outcome.text().as_str()), (Finish::Completed, "ok"));
    assert_eq!(wipes.load(Ordering::SeqCst), 2);
    let results = results(&outcome);
    assert_eq!(results.len(), 4);
    assert_eq!(results[0], ("1".into(), "wiped 1".into(), false));
    assert!(results[2].1.starts_with(DEFAULT_EDIT_NOTICE));
    assert!(results[2].1.ends_with(
        "Executed instead: wipe with arguments {\"n\": 30}.\n\nTool response:\nwiped 30"
    ));
    assert_eq!(results[3], ("4".into(), "skipped".into(), false));
}

#[tokio::test]
async fn naming_tools_to_approve_pauses_the_run_like_python() {
    // `approve_tools` alone, like `HumanInTheLoopMiddleware(interrupt_on=...)`.
    let (wipes, agent) = setup();
    let agent = agent.build().unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    assert_eq!(outcome.finish, Finish::Interrupted);
    let [(id, request)] = &outcome.approvals()[..] else { panic!("expected one request") };
    assert_eq!(request.action_requests.len(), 3);
    assert_eq!(wipes.load(Ordering::SeqCst), 0);
    let decisions = vec![Decision::Approve; 3];
    let outcome = agent.decide([(id.clone(), decisions)], &thread).await.unwrap();
    assert_eq!((outcome.finish, wipes.load(Ordering::SeqCst)), (Finish::Completed, 3));
}

fn tools() -> (Arc<AtomicUsize>, FnTool, FnTool) {
    let wipes = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&wipes);
    let wipe = FnTool::new("wipe", "Deletes.", move |x: Ask| {
        counter.fetch_add(1, Ordering::SeqCst);
        async move { Ok(format!("wiped {}", x.n)) }
    })
    .unwrap();
    let echo = FnTool::new("echo", "Echoes.", |x: Ask| async move { Ok(x.n.to_string()) });
    (wipes, wipe, echo.unwrap())
}

fn hitl_agent(hitl: middleware::HumanInTheLoop) -> (Arc<AtomicUsize>, Agent) {
    let model = Arc::new(FakeChatModel::new(script()));
    let (wipes, wipe, echo) = tools();
    let agent = Agent::builder(model)
        .tool(wipe)
        .tool(echo)
        .middleware(hitl)
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    (wipes, agent)
}

#[tokio::test]
async fn the_interrupt_value_is_pythons_hitl_request() {
    use middleware::{HumanInTheLoop, InterruptOnConfig};
    let config = InterruptOnConfig::new([DecisionKind::Approve, DecisionKind::Reject])
        .with_description_fn(|call, state, _| {
            format!("{} with {} after {} messages", call.name, call.args["n"], state.messages.len())
        })
        // Only odd numbers are asked about.
        .with_when(|request| request.tool.is_none() && request.call.args["n"] != 4);
    let hitl = HumanInTheLoop::new([("wipe", config)]).unwrap().description_prefix("Check");
    let (_, agent) = hitl_agent(hitl);
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    let [open] = &outcome.interrupts[..] else { panic!("expected one interrupt") };
    assert_eq!(open.node, "HumanInTheLoopMiddleware.after_model");
    assert_eq!(
        open.value,
        json!({
            "action_requests": [
                {"name": "wipe", "args": {"n": 1}, "description": "wipe with 1 after 2 messages"},
                {"name": "wipe", "args": {"n": 3}, "description": "wipe with 3 after 2 messages"},
            ],
            "review_configs": [
                {"action_name": "wipe", "allowed_decisions": ["approve", "reject"]},
                {"action_name": "wipe", "allowed_decisions": ["approve", "reject"]},
            ],
        })
    );
    // The answer is Python's `HITLResponse`.
    let answer =
        HitlResponse { decisions: vec![Decision::Approve, Decision::Reject { message: None }] };
    assert_eq!(
        serde_json::to_value(&answer).unwrap(),
        json!({"decisions": [{"type": "approve"}, {"type": "reject"}]})
    );
}

#[tokio::test]
async fn a_static_description_and_the_prefix() {
    use middleware::{HumanInTheLoop, InterruptOnConfig};
    let hitl = HumanInTheLoop::new([
        ("wipe", InterruptOn::from(true)),
        ("echo", InterruptOn::from(InterruptOnConfig::all().with_description("Echo it?"))),
    ])
    .unwrap()
    .description_prefix("Check");
    let (_, agent) = hitl_agent(hitl);
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    let [(_, request)] = &outcome.approvals()[..] else { panic!("expected one request") };
    let descriptions: Vec<_> =
        request.action_requests.iter().map(|action| action.description.clone().unwrap()).collect();
    assert_eq!(descriptions[0], "Check\n\nTool: wipe\nArgs: {'n': 1}");
    assert_eq!(descriptions[1], "Echo it?");
    assert_eq!(request.action_requests.len(), 4);
}

#[test]
fn a_config_without_decisions_is_refused() {
    use middleware::{HumanInTheLoop, InterruptOnConfig};
    let config = InterruptOnConfig::new([]).with_description("x");
    let error = HumanInTheLoop::new([("wipe", config)]).unwrap_err().to_string();
    assert!(error.contains(
        "Invalid `interrupt_on` config for tool 'wipe': `allowed_decisions` must be a non-empty \
         list of decision types (e.g. ['approve', 'reject']). Got config with keys \
         ['allowed_decisions', 'description'] and allowed_decisions=[]."
    ));
    // `False` turns review off.
    let hitl = HumanInTheLoop::new([("wipe", false)]).unwrap();
    assert!(format!("{hitl:?}").contains("interrupt_on: {}"));
}

#[tokio::test]
async fn an_edit_may_run_another_tool_and_says_so() {
    use middleware::HumanInTheLoop;
    let hitl = HumanInTheLoop::new([("wipe", true)]).unwrap();
    let (wipes, agent) = hitl_agent(hitl);
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    let id = outcome.approvals()[0].0.clone();
    let to_echo = Action { name: "echo".into(), args: json!({"n": 7}) };
    let decisions = vec![
        Decision::Edit { edited_action: to_echo },
        Decision::Approve,
        Decision::Respond { message: String::new() },
    ];
    let outcome = agent.decide([(id, decisions)], &thread).await.unwrap();
    assert_eq!(outcome.finish, Finish::Completed);
    assert_eq!(wipes.load(Ordering::SeqCst), 1);
    let result = outcome
        .messages()
        .iter()
        .find_map(|m| match m {
            Message::Tool(t) if t.tool_call_id == "1" => Some(t.clone()),
            _ => None,
        })
        .unwrap();
    // Named after the tool that ran, as Python's `ToolNode` names it.
    assert_eq!(result.name, "echo");
    assert_eq!(
        result.content,
        format!(
            "{DEFAULT_EDIT_NOTICE} Executed instead: echo with arguments {{\"n\": 7}}.\n\nTool \
             response:\n7"
        )
    );
    // The model's own call stays in its message.
    let reply = outcome.messages().iter().find_map(|m| match m {
        Message::Ai(reply) if reply.tool_calls().next().is_some() => Some(reply.clone()),
        _ => None,
    });
    assert_eq!(reply.unwrap().tool_calls().next().unwrap().name, "wipe");
    // Edits are private state.
    assert!(!outcome.state.data.contains_key(middleware::EDITED_TOOL_CALLS_KEY));
}

#[tokio::test]
async fn an_edit_to_an_unknown_tool_fails_and_no_notice_when_turned_off() {
    use middleware::HumanInTheLoop;
    let hitl = HumanInTheLoop::new([("wipe", true)]).unwrap();
    let (_, agent) = hitl_agent(hitl);
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    let id = outcome.approvals()[0].0.clone();
    let nowhere = Action { name: "nope".into(), args: json!({}) };
    let decisions =
        vec![Decision::Edit { edited_action: nowhere }, Decision::Approve, Decision::Approve];
    let error = agent.decide([(id, decisions)], &thread).await.unwrap_err().to_string();
    assert!(error.contains(
        "Reviewer edited tool call '1' to 'nope', which is not an available tool. Available \
         tools: echo, wipe."
    ));

    let hitl = HumanInTheLoop::new([("wipe", true)]).unwrap().edit_notice(None);
    let (_, agent) = hitl_agent(hitl);
    let outcome = agent.invoke(vec![Message::human("go")], &thread_2()).await.unwrap();
    let id = outcome.approvals()[0].0.clone();
    let edit = Action { name: "wipe".into(), args: json!({"n": 9}) };
    let decisions =
        vec![Decision::Edit { edited_action: edit }, Decision::Approve, Decision::Approve];
    let outcome = agent.decide([(id, decisions)], &thread_2()).await.unwrap();
    assert!(results(&outcome).contains(&("1".into(), "wiped 9".into(), false)));
}

fn thread_2() -> RunConfig {
    RunConfig::thread("t2").unwrap()
}

#[test]
fn a_human_in_the_loop_of_ones_own_is_not_doubled() {
    use middleware::{HumanInTheLoop, InterruptOnConfig};
    let own = || HumanInTheLoop::new([("wipe", InterruptOnConfig::all())]).unwrap();
    // Approval through interrupts uses the agent's own one instead of adding
    // a second of the same name.
    let (_, agent) = setup();
    let built = agent.approve_tools(Vec::<&str>::new()).middleware(own());
    // `setup` names `wipe` to approve, which then belongs in `interrupt_on`.
    let error = built.build().err().unwrap().to_string();
    assert!(error.contains("already has a `HumanInTheLoopMiddleware`"), "{error}");
    let model = Arc::new(FakeChatModel::new(script()));
    let agent = Agent::builder(model)
        .tool(FnTool::new("wipe", "Deletes.", |x: Ask| async move { Ok(x.n.to_string()) }).unwrap())
        .middleware(own())
        .approve_by_interrupt()
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build();
    assert!(agent.is_ok());
}

#[tokio::test]
async fn the_run_count_of_the_tool_call_limit_is_not_saved() {
    // Python's `run_tool_call_count` is an `UntrackedValue`: it is not in the
    // checkpoint, so after a resume the run's count starts again.
    let one_wipe = |n: i64| {
        Ok(AiMessage {
            content: vec![call(&n.to_string(), "wipe", json!({"n": n}))],
            stop_reason: Some(StopReason::ToolUse),
            ..Default::default()
        })
    };
    let model = Arc::new(FakeChatModel::new(vec![one_wipe(1), one_wipe(2), script().remove(1)]));
    let wipe = FnTool::new("wipe", "Deletes.", |x: Ask| async move { Ok(x.n.to_string()) });
    let limit = middleware::ToolCallLimit { per_run: Some(1), ..Default::default() };
    let agent = Agent::builder(model)
        .tool(wipe.unwrap())
        .middleware(limit)
        .approve_tools(["wipe"])
        .approve_by_interrupt()
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    let id = outcome.approvals()[0].0.clone();
    // The second call is within the limit again, so it is asked about
    // instead of being refused.
    let outcome = agent.decide([(id, vec![Decision::Approve])], &thread).await.unwrap();
    assert_eq!(outcome.approvals().len(), 1);
    assert!(
        !outcome.messages().iter().any(|m| m.text().contains("Tool call limit exceeded")),
        "{:?}",
        outcome.messages()
    );
}

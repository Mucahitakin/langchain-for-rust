//! `--goal` and `--rubric`: the argument checks, `--rubric` text, the
//! headless rubric lines, the grader middleware and goal criteria drafting,
//! with fake models. Expected texts were recorded from Python.
#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use deepagents::backends::FilesystemBackend;
use deepagents::{Backend, RubricInput, create_deep_agent};
use deepagents_cli::args::parse_args;
use deepagents_cli::glyphs::{ASCII_GLYPHS, UNICODE_GLYPHS};
use deepagents_cli::rubric::bounds::{LocalRepository, RepositoryBounds};
use deepagents_cli::rubric::goal::{
    GoalCriteriaError, GoalCriteriaRequest, GoalReview, GoalReviewChoice, PendingGoalProposal,
    check_goal_objective, conversation_context, create_goal_criteria_agent,
    create_goal_criteria_fallback_agent, draft_goal_criteria, goal_continuation,
    goal_criteria_error_text, goal_criteria_request, goal_proposal_from_text, goal_review_text,
    goal_rubric_human_prompt, parse_goal_review_choice, review_edit, review_reject,
};
use deepagents_cli::rubric::grader::{
    GraderRepository, RubricOptions, build_rubric_middleware, is_conversation_control_message,
    rubric_grader_repository_tool_names, rubric_grader_system_prompt,
};
use deepagents_cli::rubric::limits::{validate_goal_application, validate_rubric};
use deepagents_cli::rubric::{
    render_rubric_event, resolve_rubric_text, rubric_input, validate_goal_rubric_args,
    validate_rubric_resume_args,
};
use langchain::messages::ToolCall;
use langchain::testing::FakeChatModel;
use langchain::{AiMessage, ContentBlock, Message, Result};
use langgraph::{EventKind, Input, RunConfig, StreamItem, StreamMode};
use serde_json::{Value, json};

fn budget() -> deepagents_cli::model_retry::RetryBudget {
    deepagents_cli::model_retry::RetryBudget::default()
}

fn strings(args: &[&str]) -> Vec<String> {
    args.iter().map(|s| (*s).to_owned()).collect()
}

fn temp_dir(name: &str) -> PathBuf {
    let nanos =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("dcode-rubric-{name}-{nanos}"));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn says(text: &str) -> Result<AiMessage> {
    Ok(AiMessage::new(text))
}

fn calls(list: &[(&str, &str, Value)]) -> Result<AiMessage> {
    let content = list
        .iter()
        .map(|(id, name, args)| {
            ContentBlock::ToolCall(ToolCall {
                extras: Default::default(),
                id: (*id).to_owned(),
                name: (*name).to_owned(),
                args: args.clone(),
            })
        })
        .collect();
    Ok(AiMessage { content, ..AiMessage::default() })
}

fn fake(replies: Vec<Result<AiMessage>>) -> Arc<FakeChatModel> {
    Arc::new(FakeChatModel::new(replies))
}

fn verdict(result: &str, criteria: Value) -> Result<AiMessage> {
    let args = json!({"result": result, "explanation": format!("{result}!"), "criteria": criteria});
    calls(&[("v", "GraderResponse", args)])
}

// --- Argument checks -------------------------------------------------------

fn check(argv: &[&str]) -> std::result::Result<(), (i32, String)> {
    let args = parse_args(&strings(argv)).unwrap();
    validate_goal_rubric_args(&args.main)?;
    validate_rubric_resume_args(&args.main)
}

#[test]
fn goal_and_rubric_flags_are_checked_like_python() {
    let exclusive = "Error: --goal is mutually exclusive with --rubric/--rubric-model/--rubric-max-iterations. Use --goal to generate criteria interactively, or --rubric (with -n) to provide them directly.";
    assert_eq!(check(&["--goal", "x", "--rubric", "y"]), Err((2, exclusive.into())));
    assert_eq!(check(&["--goal", "x", "--rubric-model", "m"]), Err((2, exclusive.into())));
    assert_eq!(check(&["--goal", "x", "--rubric-max-iterations", "2"]), Err((2, exclusive.into())));
    assert_eq!(check(&["--goal", "  "]), Err((2, "Error: --goal must not be empty.".into())));
    assert_eq!(
        check(&["--goal", "x", "-n", "go"]),
        Err((
            2,
            "Error: --goal is only supported in interactive mode for now.\n  dcode --goal 'add OAuth refresh handling'".into()
        ))
    );
    let combined = "Error: --goal cannot be combined with -m/--message or --skill.\n  dcode --goal 'add OAuth refresh handling'";
    assert_eq!(check(&["--goal", "x", "-m", "hi"]), Err((2, combined.into())));
    assert_eq!(check(&["--goal", "x", "--skill", "s"]), Err((2, combined.into())));
    let needs_n = "Error: --rubric/--rubric-model/--rubric-max-iterations require --non-interactive (-n) or piped stdin\n  dcode -n 'implement X' --rubric 'tests pass'";
    assert_eq!(check(&["--rubric", "y"]), Err((2, needs_n.into())));
    assert_eq!(check(&["--rubric-max-iterations", "3"]), Err((2, needs_n.into())));
    assert_eq!(
        check(&["-n", "go", "--rubric", "y", "-r", "abc"]),
        Err((
            2,
            "Error: --rubric cannot be combined with -r in non-interactive mode yet. Resume without --rubric.".into()
        ))
    );
    assert_eq!(check(&["--goal", "ship it"]), Ok(()));
    assert_eq!(check(&["-n", "go", "--rubric", "y", "--rubric-model", "m"]), Ok(()));
    assert_eq!(check(&["-n", "go", "--rubric-model", "m", "-r", "abc"]), Ok(()));
}

#[test]
fn rubric_input_and_iterations_flag() {
    assert_eq!(rubric_input(Some("a"), false), Some(json!("a")));
    assert_eq!(rubric_input(None, true), Some(Value::Null));
    assert_eq!(rubric_input(None, false), None);
    let args = parse_args(&strings(&["-n", "x", "--rubric-max-iterations", "2"])).unwrap();
    assert!(deepagents_cli::rubric::show_rubric_iterations(&args.main));
}

// --- `--rubric` text --------------------------------------------------------

#[test]
fn rubric_text_resolves_like_python() {
    let dir = temp_dir("resolve");
    let home = dir.join("home");
    std::fs::create_dir_all(&home).unwrap();
    let resolve = |v: &str| resolve_rubric_text(Some(v), &dir, Some(&home));

    assert_eq!(resolve_rubric_text(None, &dir, None), Ok(None));
    assert_eq!(resolve("  a  "), Ok(Some("a".into())));
    assert_eq!(resolve(""), Err("--rubric must not be empty.".into()));
    assert_eq!(resolve("   "), Err("--rubric must not be empty.".into()));
    assert_eq!(
        resolve(&"x".repeat(12_001)),
        Err("Rubric is 12,001 characters; maximum is 12,000. Remove at least 1 characters.".into())
    );
    assert_eq!(
        resolve("@nope.txt"),
        Err("Could not read rubric file 'nope.txt': [Errno 2] No such file or directory: 'nope.txt'.".into())
    );
    let expected = if cfg!(windows) {
        "Could not read rubric file './sub//nope.txt': [Errno 2] No such file or directory: 'sub\\\\nope.txt'."
    } else {
        "Could not read rubric file './sub//nope.txt': [Errno 2] No such file or directory: 'sub/nope.txt'."
    };
    assert_eq!(resolve("@./sub//nope.txt"), Err(expected.into()));

    std::fs::write(dir.join("r.md"), "\r\n- tests pass\r\n- docs\r\n\r\n").unwrap();
    assert_eq!(resolve("@r.md"), Ok(Some("- tests pass\n- docs".into())));
    std::fs::write(home.join("h.md"), "home rubric").unwrap();
    assert_eq!(resolve("@~/h.md"), Ok(Some("home rubric".into())));
    std::fs::write(dir.join("empty.md"), " \n\t").unwrap();
    assert_eq!(resolve("@empty.md"), Err("Rubric file 'empty.md' is empty.".into()));
    std::fs::write(dir.join("bin.md"), b"ab\xe2\x82").unwrap();
    assert_eq!(
        resolve("@bin.md"),
        Err("Could not read rubric file 'bin.md': 'utf-8' codec can't decode bytes in position 2-3: unexpected end of data.".into())
    );
    std::fs::write(dir.join("bad.md"), b"\xff").unwrap();
    assert_eq!(
        resolve("@bad.md"),
        Err("Could not read rubric file 'bad.md': 'utf-8' codec can't decode byte 0xff in position 0: invalid start byte.".into())
    );
    std::fs::write(dir.join("cont.md"), b"\xf0\x9f\x98A").unwrap();
    assert_eq!(
        resolve("@cont.md"),
        Err("Could not read rubric file 'cont.md': 'utf-8' codec can't decode bytes in position 0-2: invalid continuation byte.".into())
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn size_errors_match_python() {
    assert_eq!(
        validate_goal_application(&"o".repeat(7000), &"c".repeat(5001)).unwrap_err().to_string(),
        "Goal objective and criteria combined is 12,001 characters; maximum is 12,000. Remove at least 1 characters."
    );
    assert_eq!(
        validate_goal_application(&"<".repeat(5000), &"&".repeat(500)).unwrap_err().to_string(),
        "Goal objective and criteria combined is 22,500 characters; maximum is 16,000. Remove at least 6,500 characters."
    );
    assert!(validate_rubric(&"é".repeat(12_000)).is_ok());
}

// --- Headless lines ---------------------------------------------------------

#[test]
fn rubric_events_render_like_python() {
    let g = &UNICODE_GLYPHS;
    let cases: Vec<(Value, Option<&str>, Option<&str>)> = vec![
        (
            json!({"type":"rubric_evaluation_start","grading_run_id":"x","iteration":0}),
            Some("⏳ Checking acceptance criteria…"),
            Some("⏳ Checking acceptance criteria (iteration 1)…"),
        ),
        (
            json!({"type":"rubric_evaluation_start","iteration":true}),
            Some("⏳ Checking acceptance criteria…"),
            Some("⏳ Checking acceptance criteria (iteration 2)…"),
        ),
        (
            json!({"type":"rubric_evaluation_start","iteration":null}),
            Some("⏳ Checking acceptance criteria…"),
            Some("⏳ Checking acceptance criteria…"),
        ),
        (
            json!({"type":"rubric_evaluation_start"}),
            Some("⏳ Checking acceptance criteria…"),
            Some("⏳ Checking acceptance criteria (iteration 1)…"),
        ),
        (
            json!({"type":"rubric_evaluation_end","result":"satisfied","explanation":"ok","criteria":[]}),
            Some("✓ Acceptance criteria satisfied"),
            None,
        ),
        (
            json!({"type":"rubric_evaluation_end","result":"needs_revision","explanation":"  fix [bold]x[/bold] ","criteria":[{"name":"a","passed":true},{"name":"b","passed":false,"gap":" add b "},{"passed":0},{"name":"c","passed":false,"gap":null},{"name":5,"passed":null,"gap":""}]}),
            Some(
                "↻ Acceptance criteria not yet satisfied: fix [bold]x[/bold]\n  ✗ b — add b\n  ✗ criterion\n  ✗ c — None\n  ✗ 5",
            ),
            None,
        ),
        (
            json!({"type":"rubric_evaluation_end","result":"max_iterations_reached","explanation":"","criteria":[{"name":"b","passed":false,"gap":"g"}]}),
            Some("⚠ Acceptance criteria not yet satisfied (iteration limit reached)\n  ✗ b — g"),
            None,
        ),
        (
            json!({"type":"rubric_evaluation_end","result":"failed","explanation":"bad"}),
            Some("⚠ Rubric is invalid or cannot be evaluated: bad"),
            None,
        ),
        (
            json!({"type":"rubric_evaluation_end","result":"grader_error","explanation":null}),
            Some("⚠ Acceptance criteria check failed"),
            None,
        ),
        (
            json!({"type":"rubric_evaluation_end","result":"weird","explanation":"e"}),
            Some("⚠ Acceptance criteria check ended: e"),
            None,
        ),
        (
            json!({"type":"rubric_evaluation_end","result":7}),
            Some("⚠ Acceptance criteria check ended"),
            None,
        ),
        (json!({"type":"rubric_evaluation_end"}), None, None),
        (json!({"type":"other"}), None, None),
    ];
    for (event, plain, with_iterations) in cases {
        assert_eq!(render_rubric_event(&event, false, g).as_deref(), plain, "{event}");
        assert_eq!(
            render_rubric_event(&event, true, g).as_deref(),
            with_iterations.or(plain),
            "{event}"
        );
    }
    let start = json!({"type":"rubric_evaluation_start","iteration":1});
    assert_eq!(
        render_rubric_event(&start, true, &ASCII_GLYPHS).as_deref(),
        Some("[~] Checking acceptance criteria (iteration 2)...")
    );
    let retry = json!({"type":"rubric_evaluation_end","result":"needs_revision","criteria":[{"name":"n","passed":false,"gap":"g"}]});
    assert_eq!(
        render_rubric_event(&retry, false, &ASCII_GLYPHS).as_deref(),
        Some("[R] Acceptance criteria not yet satisfied\n  [X] n — g")
    );
}

// --- Grader -----------------------------------------------------------------

#[test]
fn grader_prompt_names_the_tools() {
    let prompt = rubric_grader_system_prompt(
        "/large_tool_results/",
        Some("/"),
        &["fetch_url".to_owned()],
        &rubric_grader_repository_tool_names(None),
    );
    assert!(prompt.starts_with("You are a grader. You evaluate whether"));
    assert!(prompt.contains(
        "When the transcript says a tool result was saved under `/large_tool_results/`, use the `read_file` tool"
    ));
    assert!(prompt.contains(
        "You also have read-only `ls`, `read_file`, `glob`, and `grep` tools scoped to the working directory rooted at `/`."
    ));
    assert!(prompt.contains("Read-only external context tools are available: `fetch_url`."));
    let allowed = vec!["read_file".to_owned(), "grep".to_owned()];
    let two = rubric_grader_system_prompt(
        "/x/",
        Some("/w"),
        &[],
        &rubric_grader_repository_tool_names(Some(&allowed)),
    );
    assert!(two.contains("read-only `read_file` and `grep` tools scoped"));
    assert!(!two.contains("external context tools"));
}

#[test]
fn control_turns_are_left_out_of_the_transcript() {
    assert!(is_conversation_control_message(&goal_continuation("o", "c")));
    assert!(is_conversation_control_message(&Message::human(
        "[SYSTEM] Task interrupted by user. stop"
    )));
    // The grader's feedback is tagged with `lc_source`, not by its text.
    let mut feedback = Message::human("fix it");
    if let Message::Human { additional_kwargs, .. } = &mut feedback {
        additional_kwargs.insert("lc_source".into(), json!("rubric_grader"));
    }
    assert!(is_conversation_control_message(&feedback));
    assert!(!is_conversation_control_message(&Message::human("[rubric_grader]\nfix it")));
    assert!(!is_conversation_control_message(&Message::human("hello")));
    assert!(!is_conversation_control_message(&Message::ai("[SYSTEM] Goal set by the user")));
}

fn grader_middleware(
    grader: Arc<FakeChatModel>,
    dir: &Path,
    max_iterations: Option<u32>,
) -> deepagents::RubricMiddleware {
    let backend: Arc<dyn Backend> = Arc::new(FilesystemBackend::new(dir).unwrap());
    build_rubric_middleware(RubricOptions {
        model: grader,
        max_iterations,
        backend,
        repository: GraderRepository::Local(dir.to_path_buf()),
        context_tools: Vec::new(),
        fs_tools: None,
        retry_budget: budget(),
        approvals: None,
    })
    .unwrap()
}

#[tokio::test]
async fn grader_inspects_files_and_sends_feedback() {
    let dir = temp_dir("grader");
    std::fs::write(dir.join("hello.txt"), "hello world\n").unwrap();
    let worker = fake(vec![says("first"), says("second")]);
    let grader = fake(vec![
        calls(&[
            ("r1", "read_file", json!({"file_path": "/hello.txt"})),
            ("r2", "read_file", json!({"file_path": "/../secret"})),
            ("r3", "read_file", json!({"file_path": "/large_tool_results/../x"})),
            ("r4", "ls", json!({"path": "/"})),
        ]),
        verdict("needs_revision", json!([{"name": "greets", "passed": false, "gap": "say hi"}])),
        verdict("satisfied", json!([{"name": "greets", "passed": true}])),
    ]);
    let agent = create_deep_agent(worker.clone())
        .rubric(grader_middleware(grader.clone(), &dir, Some(2)))
        .build()
        .unwrap();
    let input = Input::New(
        langchain::agents::Agent::new_run(vec![Message::human("Greet")])
            .set_state(&RubricInput::new("- greets"))
            .unwrap(),
    );
    let mut stream =
        agent.stream(input, &RunConfig::default(), &[StreamMode::Custom, StreamMode::Updates]);
    let mut lines = Vec::new();
    use futures::StreamExt;
    while let Some(item) = stream.next().await {
        if let StreamItem::Event(event) = item.unwrap()
            && let EventKind::Custom(value) = event.kind
            && let Some(text) = render_rubric_event(&value, true, &UNICODE_GLYPHS)
        {
            lines.push(text);
        }
    }
    assert_eq!(
        lines,
        [
            "⏳ Checking acceptance criteria (iteration 1)…",
            "↻ Acceptance criteria not yet satisfied: needs_revision!\n  ✗ greets — say hi",
            "⏳ Checking acceptance criteria (iteration 2)…",
            "✓ Acceptance criteria satisfied",
        ]
    );

    // The feedback the agent got is a control turn, left out of transcripts.
    let requests = worker.requests();
    let feedback = requests[1].messages.iter().rev().find(|m| matches!(m, Message::Human { .. }));
    let feedback = feedback.unwrap();
    assert!(feedback.text().starts_with("A grader reviewed your work"));
    assert!(is_conversation_control_message(feedback));

    // The grader's own prompt and tools.
    let first = &grader.requests()[0];
    let system = first.messages.iter().find_map(|m| match m {
        Message::System { content, .. } => Some(content.clone()),
        _ => None,
    });
    assert!(
        system
            .unwrap()
            .contains("You also have read-only `ls`, `read_file`, `glob`, and `grep` tools")
    );
    let names: Vec<&str> = first.tools.iter().map(|t| t.name.as_str()).collect();
    for name in ["read_file", "ls", "glob", "grep", "GraderResponse"] {
        assert!(names.contains(&name), "{names:?}");
    }
    // The tool results the grader saw.
    let second = &grader.requests()[1];
    let results: Vec<String> = second
        .messages
        .iter()
        .filter_map(|m| match m {
            Message::Tool(result) => Some(result.content.clone()),
            _ => None,
        })
        .collect();
    assert!(results[0].contains("hello world"), "{results:?}");
    assert_eq!(results[1], "Repository path is unavailable.");
    assert_eq!(results[2], "Invalid path.");
    assert!(results[3].contains("hello.txt"), "{results:?}");
    // The worker got the feedback; the grader's transcript left it out.
    let revised = &worker.requests()[1];
    assert!(revised.messages.iter().any(|m| m.text().contains("say hi")));
    let regrade = &grader.requests()[2];
    let prompt =
        regrade.messages.iter().rev().find(|m| matches!(m, Message::Human { .. })).unwrap();
    assert!(!prompt.text().contains("say hi"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn repository_bounds_reject_escapes_and_clamp() {
    let dir = temp_dir("bounds");
    let backend: Arc<dyn Backend> = Arc::new(FilesystemBackend::new(&dir).unwrap());
    let local = LocalRepository { dir: dir.clone(), virtual_mode: true };
    assert_eq!(
        RepositoryBounds::new(Arc::clone(&backend), "rel", None).err().unwrap(),
        "Repository root must be an absolute contained path: 'rel'"
    );
    let bounds = RepositoryBounds::new(backend, "/", Some(local)).unwrap();
    assert!(bounds.safe_path("/a/b"));
    assert!(!bounds.safe_path("a/b"));
    assert!(!bounds.safe_path("/a/../b"));
    assert!(!bounds.safe_path("/~/b"));
    let clamped = bounds.clamp_args("read_file", json!({"limit": 1000}).as_object().unwrap());
    assert_eq!(clamped["limit"], 120);
    let clamped =
        bounds.clamp_args("grep", json!({"pattern": "x", "max_count": -1}).as_object().unwrap());
    assert_eq!((clamped["max_count"].clone(), clamped["path"].clone()), (json!(100), json!("/")));
    let many: Vec<String> = (0..201).map(|i| format!("'/f{i}'")).collect();
    let glob = format!("[{}]", many.join(", "));
    let bounded = RepositoryBounds::bounded_glob_content(&glob);
    assert!(bounded.ends_with("'/f199']\n\n[Glob results limited to the first 200 matches.]"));
    let long = "x".repeat(13_000);
    let cut = bounds.bound_text("read_file", &long);
    assert_eq!(cut.chars().count(), 12_000);
    assert!(cut.ends_with("\n[Repository tool result shortened to the context limit.]"));
    let _ = std::fs::remove_dir_all(&dir);
}

// --- Goal criteria ----------------------------------------------------------

#[test]
fn criteria_requests_and_prompts() {
    assert_eq!(
        goal_criteria_request(&json!(1)).unwrap_err(),
        "Goal criteria request must be an object."
    );
    assert_eq!(
        goal_criteria_request(&json!({"request_id": " ", "kind": "create", "objective": "o"}))
            .unwrap_err(),
        "Goal criteria request requires a request_id."
    );
    assert_eq!(
        goal_criteria_request(&json!({"request_id": "r", "kind": "x", "objective": "o"}))
            .unwrap_err(),
        "Goal criteria request kind must be create or amend."
    );
    assert_eq!(
        goal_criteria_request(
            &json!({"request_id": "r", "kind": "amend", "objective": "o", "criteria": "c"})
        )
        .unwrap_err(),
        "Goal amendment requests require criteria and feedback."
    );
    assert_eq!(
        goal_criteria_request(
            &json!({"request_id": "r", "kind": "create", "objective": "o", "feedback": 3})
        )
        .unwrap_err(),
        "Goal criteria request field feedback must be text."
    );
    let request = goal_criteria_request(
        &json!({"request_id": "r", "kind": "create", "objective": "o", "feedback": "f", "previous_criteria": "p"}),
    )
    .unwrap();
    assert_eq!(request.to_value()["previous_criteria"], "p");
    assert_eq!(
        goal_rubric_human_prompt("Do X", Some("more"), Some("- a")),
        "<operation>draft</operation>\n<goal>\nDo X\n</goal>\n\nThe user rejected the previous criteria. Regenerate the criteria entirely using this feedback; do not merely patch the prior list.\n\n<previous_criteria>\n- a\n</previous_criteria>\n\n<user_feedback>\nmore\n</user_feedback>"
    );
    assert_eq!(
        goal_rubric_human_prompt("Do X", None, Some("- a")),
        "<operation>draft</operation>\n<goal>\nDo X\n</goal>"
    );
    let context = conversation_context(&[
        Message::human("fix <the> bug & more"),
        Message::ai("ok"),
        goal_continuation("o", "c"),
    ]);
    assert_eq!(
        context,
        "<message type=\"human\">fix &lt;the&gt; bug &amp; more</message>\n<message type=\"ai\">ok</message>"
    );
    assert_eq!(
        goal_proposal_from_text("```json\n{\"objective\": \" o \", \"criteria\": \"- c\"}\n```"),
        Some(("o".into(), "- c".into()))
    );
    assert_eq!(check_goal_objective(" "), Err("Usage: /goal <objective>".into()));
    assert_eq!(
        check_goal_objective(&"x".repeat(8001)),
        Err("Goal objective is 8,001 characters; maximum is 8,000. Remove at least 1 characters."
            .into())
    );
}

fn proposal(objective: &str, criteria: &str) -> Result<AiMessage> {
    calls(&[("p", "GoalProposal", json!({"objective": objective, "criteria": criteria}))])
}

#[tokio::test]
async fn criteria_are_drafted_and_the_user_objective_kept() {
    let dir = temp_dir("goal");
    let model = fake(vec![
        // Whitespace-only criteria are retried, as Python's validator does.
        proposal("Ship it", "   "),
        proposal("Ship it (reworded)", "- tests pass"),
    ]);
    let agent = create_goal_criteria_agent(
        model.clone(),
        &GraderRepository::Local(dir.clone()),
        &[],
        None,
        &budget(),
    )
    .unwrap();
    let request = GoalCriteriaRequest::create("Ship it", None, None);
    let drafted =
        draft_goal_criteria(&agent, None, &request, &[Message::human("earlier")]).await.unwrap();
    assert_eq!(drafted.objective, "Ship it");
    assert_eq!(drafted.criteria, "- tests pass");
    assert_eq!(drafted.kind, "create");
    let first = &model.requests()[0];
    let prompt = first.messages.iter().find(|m| matches!(m, Message::Human { .. })).unwrap().text();
    assert!(prompt.starts_with(
        "<operation>draft</operation>\n<goal>\nShip it\n</goal>\n\n<conversation_context>"
    ));
    assert!(prompt.contains("<message type=\"human\">earlier</message>"));
    let names: Vec<&str> = first.tools.iter().map(|t| t.name.as_str()).collect();
    for name in ["ls", "read_file", "glob", "grep", "GoalProposal"] {
        assert!(names.contains(&name), "{names:?}");
    }
    let retry = &model.requests()[1];
    assert!(retry.messages.iter().any(|m| m.text().contains("must contain non-whitespace text")));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn fallback_and_size_errors() {
    // The context agent answers in prose; the goal-only agent drafts.
    let context = fake(vec![says("I could not decide.")]);
    let fallback = fake(vec![proposal("Do X", "- X done")]);
    let agent =
        create_goal_criteria_agent(context, &GraderRepository::None, &[], None, &budget()).unwrap();
    let goal_only = create_goal_criteria_fallback_agent(fallback, &budget()).unwrap();
    let request = GoalCriteriaRequest::create("Do X", None, None);
    let drafted = draft_goal_criteria(&agent, Some(&goal_only), &request, &[]).await.unwrap();
    assert_eq!((drafted.objective.as_str(), drafted.criteria.as_str()), ("Do X", "- X done"));

    // A JSON answer instead of the tool is accepted. With tools, a reply
    // without tool calls ends the run (Python's `model_to_tools`); with no
    // tools at all, Python's `model_to_model` would ask the model again.
    let dir = temp_dir("goal-json");
    let json_answer = fake(vec![says("{\"objective\": \"Do X\", \"criteria\": \"- json\"}")]);
    let agent = create_goal_criteria_agent(
        json_answer,
        &GraderRepository::Local(dir.clone()),
        &[],
        None,
        &budget(),
    )
    .unwrap();
    let drafted = draft_goal_criteria(&agent, None, &request, &[]).await.unwrap();
    assert_eq!(drafted.criteria, "- json");
    let _ = std::fs::remove_dir_all(&dir);

    // Over the combined budget with both fields fitting: terminal, no fallback.
    let objective = "o".repeat(7000);
    let big = fake(vec![proposal(&objective, &"c".repeat(5001))]);
    let unused = fake(vec![]);
    let agent =
        create_goal_criteria_agent(big, &GraderRepository::None, &[], None, &budget()).unwrap();
    let goal_only = create_goal_criteria_fallback_agent(unused.clone(), &budget()).unwrap();
    let request = GoalCriteriaRequest::create(objective, None, None);
    let error = draft_goal_criteria(&agent, Some(&goal_only), &request, &[]).await.unwrap_err();
    let size = "Goal objective and criteria combined is 12,001 characters; maximum is 12,000. Remove at least 1 characters.";
    assert_eq!(error, GoalCriteriaError::Size(size.into()));
    assert!(unused.requests().is_empty());
    assert_eq!(
        goal_criteria_error_text(&error),
        format!(
            "{size} Retry with `/goal`, or shorten the objective to leave room for the generated criteria."
        )
    );
    assert_eq!(
        goal_criteria_error_text(&GoalCriteriaError::NoProposal),
        "Could not generate acceptance criteria for this goal. Run `/goal` again to retry."
    );
}

#[test]
fn review_choices() {
    let pending = PendingGoalProposal {
        objective: "Do X".into(),
        criteria: "- a".into(),
        kind: "create",
        request_id: "r".into(),
    };
    assert_eq!(
        goal_review_text(&pending, &ASCII_GLYPHS),
        "> Review goal criteria\n\n**Proposed criteria**\n\n- a\n\n1. Accept proposed criteria (y)\n2. Edit criteria (e)\n3. Reject with message (r)\n4. Cancel (n)"
    );
    assert_eq!(parse_goal_review_choice("Y"), Some(GoalReviewChoice::Accept));
    assert_eq!(parse_goal_review_choice("3"), Some(GoalReviewChoice::Reject));
    assert_eq!(parse_goal_review_choice("q"), None);
    assert_eq!(review_edit("Do X", " - b "), Ok(GoalReview::Edited("- b".into())));
    assert_eq!(
        review_edit("Do X", " "),
        Err("Enter some criteria, or press Esc to go back".into())
    );
    assert_eq!(review_reject(" more "), Ok(GoalReview::Rejected("more".into())));
    let start = goal_continuation("Do \"X\"", "- a\n- b");
    assert_eq!(
        start.text(),
        "[SYSTEM] Goal set by the user, but its checkpoint write failed. Earlier goal-state notices do not describe this accepted goal. Begin working from the accepted objective supplied here as a JSON string: \"Do \\\"X\\\"\" Its accepted acceptance criteria, also as a JSON string: \"- a\\n- b\""
    );
}

#[tokio::test]
async fn the_last_allowed_pass_reports_the_iteration_limit() {
    let dir = temp_dir("grader_limit");
    let worker = fake(vec![says("first"), says("unused")]);
    let grader = fake(vec![verdict(
        "needs_revision",
        json!([{"name": "greets", "passed": false, "gap": "say hi"}]),
    )]);
    let agent = create_deep_agent(worker.clone())
        .rubric(grader_middleware(grader.clone(), &dir, Some(1)))
        .build()
        .unwrap();
    let input = Input::New(
        langchain::agents::Agent::new_run(vec![Message::human("Greet")])
            .set_state(&RubricInput::new("- greets"))
            .unwrap(),
    );
    let mut stream =
        agent.stream(input, &RunConfig::default(), &[StreamMode::Custom, StreamMode::Updates]);
    let mut lines = Vec::new();
    use futures::StreamExt;
    while let Some(item) = stream.next().await {
        if let StreamItem::Event(event) = item.unwrap()
            && let EventKind::Custom(value) = event.kind
            && let Some(text) = render_rubric_event(&value, true, &UNICODE_GLYPHS)
        {
            lines.push(text);
        }
    }
    // As in Python, the end event says `max_iterations_reached`, and no
    // revision is asked for.
    assert_eq!(
        lines,
        [
            "⏳ Checking acceptance criteria (iteration 1)…",
            "⚠ Acceptance criteria not yet satisfied (iteration limit reached): needs_revision!\n  ✗ greets — say hi",
        ]
    );
    assert_eq!(worker.requests().len(), 1);
}

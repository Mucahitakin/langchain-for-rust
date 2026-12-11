//! Summarization, the `compact_conversation` tool, and recovery from
//! requests too long for the model, ported from Python Deep Agents'
//! `test_summarization_middleware.py`, `test_compact_tool.py`,
//! `test_compaction_recovery.py`, and `test_summarization_factory.py`.

#![allow(clippy::unwrap_used, clippy::panic)]

mod common;

use std::sync::{Arc, Mutex};

use common::*;
use deepagents::backends::{Backend, FilesystemBackend, StateBackend};
use deepagents::middleware::{
    ContextSize, DEFAULT_SUMMARY_PROMPT, FileTools, Filesystem, Summarization, SummarizationTool,
    TriggerClause, create_summarization_tool_middleware, summarization_defaults,
};
use langchain::agents::middleware::Middleware;
use langchain::agents::{Agent, AgentOutcome, AgentState};
use langchain::language_models::WithProfile;
use langchain::tools::ToolDefinition;
use langchain::{AiMessage, ChatModel, ChatRequest, ContentBlock, Error, Message, ToolCall, Usage};
use langgraph::{InMemorySaver, RunConfig};
use serde_json::{Value, json};

/// Python's `_count`: the characters of the messages and of the tool
/// descriptions.
fn count(messages: &[Message], tools: &[ToolDefinition]) -> usize {
    let text: usize = messages.iter().map(|m| m.text().chars().count()).sum();
    text + tools.iter().map(|t| t.description.chars().count()).sum::<usize>()
}

/// The characters of the messages of a request, without the system message.
fn sent_size(request: &ChatRequest) -> usize {
    let messages: Vec<Message> =
        request.messages.iter().filter(|m| !matches!(m, Message::System { .. })).cloned().collect();
    count(&messages, &[])
}

fn with_window(model: Arc<dyn ChatModel>, window: u64) -> Arc<dyn ChatModel> {
    let profile = langchain::ModelProfile { max_input_tokens: Some(window), ..Default::default() };
    Arc::new(WithProfile::new(model, profile))
}

fn with_id(mut message: Message, id: &str) -> Message {
    match &mut message {
        Message::Human { id: own, .. } => *own = Some(id.into()),
        Message::Ai(reply) => reply.id = Some(id.into()),
        Message::Tool(result) => result.id = Some(id.into()),
        _ => {}
    }
    message
}

fn tool_call(id: &str, name: &str, args: Value) -> Message {
    Message::Ai(AiMessage {
        content: vec![ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: id.into(),
            name: name.into(),
            args,
        })],
        ..Default::default()
    })
}

fn tool_result(id: &str, text: &str) -> Message {
    Message::Tool(langchain::ToolMessage {
        tool_call_id: id.into(),
        name: "search".into(),
        content: text.into(),
        ..Default::default()
    })
}

fn too_long() -> Error {
    Error::Provider {
        provider: "fake".into(),
        status: Some(400),
        message: "maximum context length exceeded".into(),
        retryable: false,
        retry_after: None,
    }
}

/// Python's `_request`: old context, then a tool call whose result is large.
fn history(tail: usize) -> Vec<Message> {
    vec![
        with_id(Message::human("old context ".repeat(1000)), "old"),
        with_id(Message::Ai(AiMessage::new("old answer")), "answer"),
        with_id(Message::human("run the tool"), "user"),
        with_id(tool_call("call", "search", json!({})), "ai"),
        with_id(tool_result("call", &"x".repeat(tail)), "result"),
    ]
}

/// An agent of `model` with `summarization`, files on disk, and a saver.
fn agent(model: Arc<dyn ChatModel>, summarization: Summarization) -> Agent {
    langchain::agents::create_agent(model)
        .shared_middleware(Arc::new(summarization))
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap()
}

fn summary_model() -> Arc<dyn ChatModel> {
    Scripted::new(|_| Ok(AiMessage::new("summary")))
}

/// Python's `_middleware`: a message trigger and a message count kept.
fn middleware(dir: &TempDir, trigger: usize, keep: usize) -> Summarization {
    let backend: Arc<dyn Backend> = Arc::new(FilesystemBackend::new(&dir.0).unwrap());
    Summarization::new(summary_model(), backend, None)
        .with_trigger(Some(ContextSize::Messages(trigger)))
        .with_keep(ContextSize::Messages(keep))
        .with_token_counter(count)
}

async fn saved(agent: &Agent, thread: &RunConfig) -> AgentState {
    agent.graph().get_state(thread).await.unwrap().unwrap().state
}

// test_compaction_recovery.py

#[tokio::test]
async fn an_oversized_tail_fits_before_it_is_sent() {
    for trigger in [1, 100] {
        let dir = TempDir::new();
        let scripted = Scripted::new(|request| {
            assert!(sent_size(request) <= 9500, "{}", sent_size(request));
            Ok(AiMessage::new("done"))
        });
        let model = with_window(scripted.clone(), 10_000);
        let agent = agent(Arc::clone(&model), middleware(&dir, trigger, 3));
        let thread = RunConfig::thread("t").unwrap();
        let outcome = agent.invoke(history(20_000), &thread).await.unwrap();
        assert_eq!(outcome.text(), "done");
        assert_eq!(scripted.requests().len(), 1);
        // The result went to a file and is replaced in the saved conversation.
        let written = std::fs::read_to_string(dir.0.join("large_tool_results/call")).unwrap();
        assert_eq!(written, "x".repeat(20_000));
        let state = saved(&agent, &thread).await;
        let result = state.messages.iter().find(|m| m.id() == Some("result")).unwrap();
        assert_ne!(result.text(), "x".repeat(20_000));
    }
}

#[tokio::test]
async fn a_provider_overflow_recovers_once() {
    for trigger in [1, 100] {
        let dir = TempDir::new();
        let calls = Arc::new(Mutex::new(0));
        let seen = Arc::clone(&calls);
        let scripted = Scripted::new(move |_| {
            let mut calls = seen.lock().unwrap();
            *calls += 1;
            if *calls == 1 { Err(too_long()) } else { Ok(AiMessage::new("done")) }
        });
        let model = with_window(scripted.clone(), 100_000);
        let agent = agent(Arc::clone(&model), middleware(&dir, trigger, 3));
        let thread = RunConfig::thread("t").unwrap();
        let outcome = agent.invoke(history(20_000), &thread).await.unwrap();
        assert_eq!(outcome.text(), "done");
        let sent: Vec<usize> = scripted.requests().iter().map(sent_size).collect();
        assert_eq!(sent.len(), 2);
        assert!(sent[1] < sent[0], "{sent:?}");
        let state = saved(&agent, &thread).await;
        let result = state.messages.iter().find(|m| m.id() == Some("result")).unwrap();
        assert!(result.text().len() < 20_000);
    }
}

#[tokio::test]
async fn repeated_overflow_stops_after_one_smaller_retry() {
    for trigger in [1, 100] {
        let dir = TempDir::new();
        let scripted = Scripted::new(|_| Err(Error::context_overflow("too long")));
        let model = with_window(scripted.clone(), 100_000);
        let agent = agent(Arc::clone(&model), middleware(&dir, trigger, 3));
        let error =
            agent.invoke(history(20_000), &RunConfig::thread("t").unwrap()).await.unwrap_err();
        assert!(error.is_context_overflow(), "{error:?}");
        let sent: Vec<usize> = scripted.requests().iter().map(sent_size).collect();
        assert_eq!(sent.len(), 2);
        assert!(sent[1] < sent[0]);
    }
}

#[tokio::test]
async fn without_a_cut_unchanged_input_is_never_sent_again() {
    let dir = TempDir::new();
    let scripted = Scripted::new(|_| Err(Error::context_overflow("too long")));
    let model = with_window(scripted.clone(), 100_000);
    let agent = agent(Arc::clone(&model), middleware(&dir, 100, 100));
    let error = agent.invoke(history(1), &RunConfig::thread("t").unwrap()).await.unwrap_err();
    assert!(error.is_context_overflow(), "{error:?}");
    assert_eq!(scripted.requests().len(), 1);
}

#[tokio::test]
async fn irreducible_overhead_never_reaches_the_server() {
    for overhead in ["system", "output"] {
        let dir = TempDir::new();
        let scripted = Scripted::new(|_| panic!("a known oversized request must not be sent"));
        let model = with_window(scripted.clone(), 10_000);
        let mut builder = langchain::agents::create_agent(Arc::clone(&model));
        if overhead == "system" {
            builder = builder.system("s".repeat(10_000));
        } else {
            // Just under the 95% headroom, so the reservation leaves no room.
            // Outside, so the request the summarization sees has it, as
            // Python's `model_settings` does.
            builder = builder.middleware(MaxTokens(9400));
        }
        builder = builder.shared_middleware(Arc::new(middleware(&dir, 1, 3)));
        let error = builder.build().unwrap().invoke(history(20_000), &RunConfig::default()).await;
        let error = error.unwrap_err();
        assert!(error.to_string().contains("above the input budget"), "{error}");
        assert!(scripted.requests().is_empty());
    }
}

/// Sets the request's output cap, like Python's `model_settings`.
struct MaxTokens(u32);

#[async_trait::async_trait]
impl Middleware for MaxTokens {
    fn name(&self) -> String {
        "MaxTokens".into()
    }

    async fn wrap_model_call(
        &self,
        mut request: langchain::agents::middleware::ModelRequest,
        next: langchain::agents::middleware::NextModel<'_>,
    ) -> langchain::Result<AiMessage> {
        request.chat.max_tokens = Some(self.0);
        next.run(request).await
    }
}

#[tokio::test]
async fn output_as_large_as_the_window_still_leaves_room_for_input() {
    let dir = TempDir::new();
    let scripted = Scripted::new(|_| Ok(AiMessage::new("done")));
    let model = with_window(scripted.clone(), 100_000);
    let agent = langchain::agents::create_agent(Arc::clone(&model))
        .middleware(MaxTokens(100_000))
        .shared_middleware(Arc::new(middleware(&dir, 100, 100)))
        .build()
        .unwrap();
    let _ = agent.invoke(history(20_000), &RunConfig::default()).await.unwrap();
    assert_eq!(scripted.requests().len(), 1);
}

#[tokio::test]
async fn an_unrelated_bad_request_is_not_retried() {
    let dir = TempDir::new();
    let scripted = Scripted::new(|_| {
        Err(Error::Provider {
            provider: "fake".into(),
            status: Some(400),
            message: "invalid tool schema".into(),
            retryable: false,
            retry_after: None,
        })
    });
    let model = with_window(scripted.clone(), 100_000);
    let agent = agent(Arc::clone(&model), middleware(&dir, 100, 3));
    let error = agent.invoke(history(20_000), &RunConfig::thread("t").unwrap()).await;
    assert!(error.unwrap_err().to_string().contains("invalid tool schema"));
    assert_eq!(scripted.requests().len(), 1);
    assert!(std::fs::read_dir(&dir.0).unwrap().next().is_none());
}

#[tokio::test]
async fn an_exhausted_provider_error_is_terminal() {
    let dir = TempDir::new();
    let scripted = Scripted::new(|_| Err(too_long()));
    let model = with_window(scripted.clone(), 100_000);
    let agent = agent(Arc::clone(&model), middleware(&dir, 1, 3));
    let error = agent.invoke(history(20_000), &RunConfig::thread("t").unwrap()).await;
    let error = error.unwrap_err();
    assert!(matches!(error, Error::ContextOverflow { .. }), "{error:?}");
    assert!(error.to_string().contains("after recovery"));
    let source = std::error::Error::source(&error).unwrap().to_string();
    assert!(source.contains("maximum context length exceeded"), "{source}");
    assert_eq!(scripted.requests().len(), 2);
}

#[tokio::test]
async fn without_a_cut_recovery_keeps_the_tool_pair_and_saves_the_result() {
    let dir = TempDir::new();
    let calls = Arc::new(Mutex::new(0));
    let seen = Arc::clone(&calls);
    let scripted = Scripted::new(move |_| {
        let mut calls = seen.lock().unwrap();
        *calls += 1;
        if *calls == 1 {
            Err(Error::context_overflow("too long"))
        } else {
            Ok(AiMessage::new("ok"))
        }
    });
    let model = with_window(scripted.clone(), 100_000);
    let agent = agent(Arc::clone(&model), middleware(&dir, 100, 100));
    let thread = RunConfig::thread("t").unwrap();
    let _ = agent.invoke(history(20_000), &thread).await.unwrap();
    let requests = scripted.requests();
    assert_eq!(requests.len(), 2);
    assert!(sent_size(&requests[1]) < sent_size(&requests[0]));
    let state = saved(&agent, &thread).await;
    assert!(!state.data.contains_key("_summarization_event"));
    let result = state.messages.iter().find(|m| m.id() == Some("result")).unwrap();
    assert!(result.text().len() < 20_000);
}

// test_summarization_factory.py

#[test]
fn the_factory_picks_defaults_from_the_profile() {
    let plain: Arc<dyn ChatModel> = fake(Vec::new());
    let profiled = with_window(Arc::clone(&plain), 200_000);
    let defaults = summarization_defaults(&*profiled);
    assert_eq!(defaults.trigger, ContextSize::Fraction(0.85));
    assert_eq!(defaults.keep, ContextSize::Fraction(0.10));
    assert_eq!(defaults.truncate_trigger, ContextSize::Fraction(0.85));
    assert_eq!(defaults.truncate_keep, ContextSize::Fraction(0.10));
    let defaults = summarization_defaults(&*plain);
    assert_eq!(defaults.trigger, ContextSize::Tokens(170_000));
    assert_eq!(defaults.keep, ContextSize::Messages(6));
    assert_eq!(defaults.truncate_trigger, ContextSize::Messages(20));
    assert_eq!(defaults.truncate_keep, ContextSize::Messages(20));
}

#[test]
fn the_default_prompt_explains_media_references() {
    let media = DEFAULT_SUMMARY_PROMPT.find("<media_reference_information>").unwrap();
    let messages = DEFAULT_SUMMARY_PROMPT.find("\n<messages>\n").unwrap();
    assert!(media < messages);
    assert!(
        DEFAULT_SUMMARY_PROMPT
            .contains("<image url=\"/conversation_history/media/{{hash}}.png\" />")
    );
}

/// A conversation of `n` turns, each a user message and a reply.
fn turns_of(n: usize) -> Vec<Message> {
    (0..n)
        .flat_map(|i| {
            [
                with_id(Message::human(format!("question {i}")), &format!("h{i}")),
                with_id(Message::Ai(AiMessage::new(format!("answer {i}"))), &format!("a{i}")),
            ]
        })
        .collect()
}

#[tokio::test]
async fn a_summarizer_function_replaces_the_model() {
    let summarized = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&summarized);
    let model = fake(vec![says("done")]);
    let backend: Arc<dyn Backend> = Arc::new(StateBackend);
    let summarization = Summarization::new(model.clone(), Arc::clone(&backend), None)
        .with_trigger(Some(ContextSize::Messages(4)))
        .with_keep(ContextSize::Messages(2))
        .with_summarizer_fn(move |messages: Vec<Message>| {
            seen.lock().unwrap().push(messages.len());
            async { Ok("  from the function  ".to_owned()) }
        });
    let agent = langchain::agents::create_agent(model.clone())
        .shared_middleware(Arc::new(Filesystem::new(FileTools::new(backend))))
        .shared_middleware(Arc::new(summarization))
        .build()
        .unwrap();
    let mut messages = turns_of(2);
    messages.push(Message::human("next"));
    let _ = agent.invoke(messages, &RunConfig::default()).await.unwrap();
    assert_eq!(*summarized.lock().unwrap(), [3]);
    // The model is called once, for the answer, with the trimmed summary.
    let requests = model.requests();
    assert_eq!(requests.len(), 1);
    let summary = requests[0].messages.iter().find(|m| m.text().contains("<summary>")).unwrap();
    assert!(
        summary.text().contains("<summary>\nfrom the function\n</summary>"),
        "{}",
        summary.text()
    );
}

#[tokio::test]
async fn a_summarizer_model_gets_the_deepagents_prompt() {
    let summarizer = fake(vec![says("by the summarizer")]);
    let model = fake(vec![says("done")]);
    let backend: Arc<dyn Backend> = Arc::new(StateBackend);
    let summarization = Summarization::new(model.clone(), Arc::clone(&backend), None)
        .with_trigger(Some(ContextSize::Messages(4)))
        .with_keep(ContextSize::Messages(2))
        .with_summarizer(summarizer.clone());
    let agent = langchain::agents::create_agent(model.clone())
        .shared_middleware(Arc::new(Filesystem::new(FileTools::new(backend))))
        .shared_middleware(Arc::new(summarization))
        .build()
        .unwrap();
    let mut messages = turns_of(2);
    messages.push(Message::human("next"));
    let _ = agent.invoke(messages, &RunConfig::default()).await.unwrap();
    let asked = summarizer.requests()[0].messages[0].text();
    assert!(asked.contains("<media_reference_information>"), "{asked}");
    assert!(asked.contains("<message type=\"human\">question 0</message>"));
    assert_eq!(model.requests().len(), 1);
}

#[tokio::test]
async fn the_history_to_summarize_can_be_trimmed() {
    let summarizer = fake(vec![says("S")]);
    let model = fake(vec![says("done")]);
    let backend: Arc<dyn Backend> = Arc::new(StateBackend);
    let summarization = Summarization::new(model.clone(), Arc::clone(&backend), None)
        .with_trigger(Some(ContextSize::Messages(4)))
        .with_keep(ContextSize::Messages(1))
        .with_summarizer(summarizer.clone())
        .with_trim_tokens_to_summarize(Some(2))
        .with_token_counter(|messages, _| messages.len());
    let agent = langchain::agents::create_agent(model.clone())
        .shared_middleware(Arc::new(Filesystem::new(FileTools::new(backend))))
        .shared_middleware(Arc::new(summarization))
        .build()
        .unwrap();
    let mut messages = turns_of(3);
    messages.push(Message::human("next"));
    let _ = agent.invoke(messages, &RunConfig::default()).await.unwrap();
    // The last two messages of the six old ones, which start on a question.
    let asked = summarizer.requests()[0].messages[0].text();
    assert!(asked.contains("question 2") && asked.contains("answer 2"), "{asked}");
    assert!(!asked.contains("question 1"), "{asked}");
}

// test_summarization_middleware.py

#[tokio::test]
async fn old_write_and_edit_arguments_are_truncated() {
    let model = fake(vec![says("done")]);
    let backend: Arc<dyn Backend> = Arc::new(StateBackend);
    let summarization = Summarization::new(model.clone(), Arc::clone(&backend), None)
        .with_trigger(None)
        .with_truncate_args(Some(ContextSize::Messages(5)), ContextSize::Messages(2))
        .with_truncation(100, "...(truncated)");
    let agent = langchain::agents::create_agent(model.clone())
        .shared_middleware(Arc::new(summarization))
        .build()
        .unwrap();
    let long = "y".repeat(200);
    let messages = vec![
        Message::human("start"),
        tool_call("w", "write_file", json!({"file_path": "/a", "content": long})),
        tool_result("w", "ok"),
        tool_call("s", "search", json!({"query": long})),
        tool_result("s", "ok"),
        tool_call(
            "e",
            "edit_file",
            json!({"file_path": "/a", "old_string": "y", "new_string": long}),
        ),
        tool_result("e", "ok"),
    ];
    let _ = agent.invoke(messages, &RunConfig::default()).await.unwrap();
    let sent = &model.requests()[0].messages;
    let args = |id: &str| {
        sent.iter()
            .find_map(|m| match m {
                Message::Ai(reply) => {
                    reply.tool_calls().find(|c| c.id == id).map(|c| c.args.clone())
                }
                _ => None,
            })
            .unwrap()
    };
    // Before the two kept messages: truncated to 20 characters and the text.
    assert_eq!(args("w")["content"], json!(format!("{}...(truncated)", "y".repeat(20))));
    assert_eq!(args("w")["file_path"], json!("/a"));
    // Other tools keep their arguments.
    assert_eq!(args("s")["query"], json!(long));
    // The recent messages are left as they are.
    assert_eq!(args("e")["new_string"], json!(long));
}

fn reasoning_reply(provider: Option<&str>, model: &str) -> Message {
    let mut reply = AiMessage::new("S1");
    reply.content.insert(0, ContentBlock::reasoning("plan"));
    if let Some(provider) = provider {
        reply.response_metadata.insert("model_provider".into(), json!(provider));
        reply.response_metadata.insert("model_name".into(), json!(model));
    }
    with_id(Message::Ai(reply), "r")
}

#[tokio::test]
async fn reasoning_is_dropped_only_for_models_that_bind_it() {
    let cases = [
        (Some("anthropic"), "claude-opus-5-5", true),
        (Some("bedrock"), "anthropic.claude-opus-5-5", true),
        (Some("bedrock_converse"), "openai.gpt-oss-120b-1:0", false),
        (Some("google_genai"), "gemini-3-pro", false),
        (Some("openai"), "gpt-6.1", false),
        (None, "", true),
    ];
    for (provider, name, dropped) in cases {
        let summarizer = fake(vec![says("S")]);
        let model = fake(vec![says("done")]);
        let backend: Arc<dyn Backend> = Arc::new(StateBackend);
        let summarization = Summarization::new(model.clone(), Arc::clone(&backend), None)
            .with_trigger(Some(ContextSize::Messages(3)))
            .with_keep(ContextSize::Messages(2))
            .with_summarizer(summarizer);
        let agent = langchain::agents::create_agent(model.clone())
            .shared_middleware(Arc::new(Filesystem::new(FileTools::new(backend))))
            .shared_middleware(Arc::new(summarization))
            .build()
            .unwrap();
        let messages =
            vec![Message::human("S0"), reasoning_reply(provider, name), Message::human("S2")];
        let _ = agent.invoke(messages, &RunConfig::default()).await.unwrap();
        let sent = &model.requests()[0].messages;
        let kept = sent.iter().find(|m| m.id() == Some("r")).unwrap();
        let Message::Ai(kept) = kept else { panic!() };
        let has = kept.content.iter().any(|b| matches!(b, ContentBlock::Reasoning(_)));
        assert_eq!(has, !dropped, "{provider:?} {name}");
    }
}

#[tokio::test]
async fn trigger_clauses_need_all_their_thresholds_and_any_clause() {
    let run = |clauses: Vec<TriggerClause>, n: usize| async move {
        let summarizer = fake(vec![says("S")]);
        let model = fake(vec![says("done")]);
        let backend: Arc<dyn Backend> = Arc::new(StateBackend);
        let summarization = Summarization::new(model.clone(), Arc::clone(&backend), None)
            .with_triggers(clauses)
            .with_keep(ContextSize::Messages(1))
            .with_summarizer(summarizer.clone())
            .with_token_counter(count);
        let agent = langchain::agents::create_agent(model)
            .shared_middleware(Arc::new(Filesystem::new(FileTools::new(backend))))
            .shared_middleware(Arc::new(summarization))
            .build()
            .unwrap();
        let mut messages = turns_of(n);
        messages.push(Message::human("next"));
        let _ = agent.invoke(messages, &RunConfig::default()).await.unwrap();
        !summarizer.requests().is_empty()
    };
    // The file tools carry Python's long descriptions, which are counted.
    let both = TriggerClause { messages: Some(5), tokens: Some(100_000), fraction: None };
    // Enough messages but too few tokens.
    assert!(!run(vec![both], 3).await);
    let few = TriggerClause { messages: Some(5), tokens: Some(10), fraction: None };
    assert!(run(vec![few], 3).await);
    // Any clause of a list.
    assert!(run(vec![both, ContextSize::Messages(3).into()], 3).await);
    assert!(!run(Vec::new(), 3).await);
    // A fraction without a window is never reached.
    assert!(!run(vec![ContextSize::Fraction(0.1).into()], 3).await);
}

#[tokio::test]
async fn sessions_keep_one_history_file_across_summaries() {
    let model = fake(vec![says("one"), says("two")]);
    let summarizer = fake(vec![says("S1"), says("S2")]);
    let backend: Arc<dyn Backend> = Arc::new(StateBackend);
    let summarization = Summarization::new(model.clone(), Arc::clone(&backend), None)
        .with_trigger(Some(ContextSize::Messages(4)))
        .with_keep(ContextSize::Messages(2))
        .with_summarizer(summarizer.clone());
    let agent = langchain::agents::create_agent(model.clone())
        .shared_middleware(Arc::new(Filesystem::new(FileTools::new(backend))))
        .shared_middleware(Arc::new(summarization))
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let mut first = turns_of(2);
    first.push(Message::human("next"));
    let _ = agent.invoke(first, &thread).await.unwrap();
    let state = saved(&agent, &thread).await;
    let session = state.data["_summarization_session_id"].as_str().unwrap().to_owned();
    assert!(session.starts_with("session_") && session.len() == 8 + 32, "{session}");
    let _ =
        agent.invoke(vec![Message::human("again"), Message::human("more")], &thread).await.unwrap();
    let state = saved(&agent, &thread).await;
    assert_eq!(state.data["_summarization_session_id"], json!(session));
    let files = state.data["files"].as_object().unwrap();
    assert_eq!(files.len(), 1);
    let history =
        files[&format!("/conversation_history/{session}.md")]["content"].as_str().unwrap();
    assert_eq!(history.matches("## Summarized at ").count(), 2, "{history}");
    // The second summary is not saved again in the history.
    assert!(!history.contains("S1"), "{history}");
    // The chained event is cut in the state, past the first cut.
    let event = &state.data["_summarization_event"];
    let first_cut = 3;
    assert!(event["cutoff_index"].as_u64().unwrap() > first_cut, "{event}");
}

// test_compact_tool.py

fn compact_agent(
    model: Arc<dyn ChatModel>,
    summarization: Summarization,
    system_prompt: Option<String>,
) -> Agent {
    let backend: Arc<dyn Backend> = Arc::new(StateBackend);
    langchain::agents::create_agent(model)
        .shared_middleware(Arc::new(Filesystem::new(FileTools::new(backend))))
        .shared_middleware(Arc::new(
            SummarizationTool::new(summarization).with_system_prompt(system_prompt),
        ))
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap()
}

fn compact() -> langchain::Result<AiMessage> {
    calls(&[("compact_conversation", json!({}))])
}

#[test]
fn the_tool_is_registered_with_pythons_description() {
    let model: Arc<dyn ChatModel> = fake(Vec::new());
    let tool = create_summarization_tool_middleware(model, Arc::new(StateBackend), None);
    assert_eq!(tool.name(), "SummarizationToolMiddleware");
    let tools = tool.tools().unwrap();
    let definition = tools[0].definition();
    assert_eq!(definition.name, "compact_conversation");
    assert!(definition.description.starts_with("Compact the conversation by summarizing older"));
    assert!(definition.description.ends_with("This tool takes no arguments."));
    assert_eq!(definition.parameters, json!({"properties": {}, "type": "object"}));
}

async fn compact_run(
    summarization: impl FnOnce(Arc<dyn ChatModel>, Arc<dyn Backend>) -> Summarization,
    history: Vec<Message>,
    replies: Vec<langchain::Result<AiMessage>>,
) -> (AgentOutcome, AgentState, Vec<ChatRequest>) {
    let model = fake(replies);
    let summarization = summarization(model.clone(), Arc::new(StateBackend));
    let agent = compact_agent(model.clone(), summarization, None);
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(history, &thread).await.unwrap();
    let state = saved(&agent, &thread).await;
    (outcome, state, model.requests())
}

#[tokio::test]
async fn too_little_conversation_is_not_compacted() {
    let (outcome, state, _) = compact_run(
        |model, backend| {
            Summarization::new(model, backend, None)
                .with_trigger(Some(ContextSize::Messages(20)))
                .with_keep(ContextSize::Messages(2))
        },
        turns_of(2),
        vec![compact(), says("done")],
    )
    .await;
    assert_eq!(
        results(outcome.messages()),
        ["Nothing to compact yet \u{2014} conversation is within the token budget."]
    );
    assert!(!state.data.contains_key("_summarization_event"));
}

#[tokio::test]
async fn compacting_saves_a_summary_event() {
    // Ten messages and the call reach half of 20; two are kept.
    let (outcome, state, requests) = compact_run(
        |model, backend| {
            Summarization::new(model, backend, None)
                .with_trigger(Some(ContextSize::Messages(20)))
                .with_keep(ContextSize::Messages(2))
        },
        turns_of(5),
        vec![compact(), says("SUMMARY"), says("done")],
    )
    .await;
    assert_eq!(
        results(outcome.messages()),
        ["Conversation compacted. Summarized 9 messages into a concise summary."]
    );
    // The second request is the summary's.
    assert!(requests[1].messages[0].text().contains("question 0"));
    let event = &state.data["_summarization_event"];
    assert_eq!(event["cutoff_index"], json!(9));
    assert_eq!(event["cutoff_message_id"], json!("a4"));
    assert_eq!(event["created_at_index"], json!(11));
    let session = state.data["_summarization_session_id"].as_str().unwrap();
    let path = format!("/conversation_history/{session}.md");
    assert_eq!(event["file_path"], json!(path));
    let summary: Message = serde_json::from_value(event["summary_message"].clone()).unwrap();
    assert!(summary.text().contains(&format!("saved to {path}")));
    assert!(summary.text().contains("<summary>\nSUMMARY\n</summary>"));
    assert!(state.data["files"].get(&path).is_some());
}

#[tokio::test]
async fn a_failing_summary_becomes_an_error_answer() {
    let (outcome, state, _) = compact_run(
        |model, backend| {
            Summarization::new(model, backend, None)
                .with_trigger(Some(ContextSize::Messages(4)))
                .with_keep(ContextSize::Messages(2))
                .with_summarizer_fn(|_| async { Err(Error::InvalidInput("no".into())) })
        },
        turns_of(3),
        vec![compact(), says("done")],
    )
    .await;
    let answer = &results(outcome.messages())[0];
    assert_eq!(
        answer,
        "! Compaction failed: an error occurred while generating the summary (ValueError: \
         invalid input: no). The conversation has not been compacted \u{2014} no messages were \
         summarized or removed."
    );
    assert!(!state.data.contains_key("_summarization_event"));
}

/// A call of `compact_conversation` whose reply reports `total` tokens.
fn compact_reporting(total: u64, provider: &str) -> langchain::Result<AiMessage> {
    let mut reply = compact()?;
    reply.usage = Some(Usage::new(total, 0));
    reply.response_metadata.insert("model_provider".into(), json!(provider));
    Ok(reply)
}

async fn eligible(
    clauses: Vec<TriggerClause>,
    history: Vec<Message>,
    call: langchain::Result<AiMessage>,
    window: Option<u64>,
) -> bool {
    let (outcome, _, _) = compact_run(
        |model, backend| {
            let model = match window {
                Some(window) => with_window(model, window),
                None => model,
            };
            Summarization::new(model, backend, None)
                .with_triggers(clauses)
                .with_keep(ContextSize::Messages(1))
                .with_summarizer_fn(|_| async { Ok("S".to_owned()) })
        },
        history,
        vec![call, says("done")],
    )
    .await;
    results(outcome.messages())[0].starts_with("Conversation compacted.")
}

#[tokio::test]
async fn compacting_needs_half_of_a_trigger() {
    let history =
        || vec![Message::human("q"), Message::Ai(AiMessage::new("a")), Message::human("go")];
    let tokens = |n| vec![ContextSize::Tokens(n).into()];
    let at = |total| compact_reporting(total, "fake");
    assert!(!eligible(tokens(1000), history(), at(400), None).await);
    assert!(eligible(tokens(1000), history(), at(600), None).await);
    // Without reported usage, the estimate does not count.
    let long = vec![Message::human("q".repeat(10_000)), Message::human("go")];
    assert!(!eligible(tokens(10), long, compact(), None).await);
    // Another provider's usage does not count either.
    assert!(!eligible(tokens(1000), history(), compact_reporting(600, "openai"), None).await);
    // Fractions of the window.
    let fraction = || vec![ContextSize::Fraction(0.5).into()];
    assert!(!eligible(fraction(), history(), at(240), Some(1000)).await);
    assert!(eligible(fraction(), history(), at(260), Some(1000)).await);
    // All thresholds of a clause, any clause of a list.
    let both = TriggerClause { messages: Some(20), tokens: Some(1000), fraction: None };
    assert!(!eligible(vec![both], history(), at(600), None).await);
    let either = vec![both, ContextSize::Tokens(1000).into()];
    assert!(eligible(either, history(), at(600), None).await);
    // Messages count the conversation, with the call.
    let messages = || vec![ContextSize::Messages(10).into()];
    assert!(!eligible(messages(), turns_of(1), compact(), None).await);
    assert!(eligible(messages(), turns_of(2), compact(), None).await);
}

#[tokio::test]
async fn the_nudge_is_added_to_the_system_prompt() {
    for prompt in [None, Some("Compact when the conversation is long.".to_owned())] {
        let model = fake(vec![says("done")]);
        let summarization = Summarization::new(model.clone(), Arc::new(StateBackend), None);
        let agent = langchain::agents::create_agent(model.clone())
            .system("Base.")
            .shared_middleware(Arc::new(
                SummarizationTool::new(summarization).with_system_prompt(prompt.clone()),
            ))
            .build()
            .unwrap();
        let _ = agent.run("hi").await.unwrap();
        let system = model.requests()[0].messages[0].text();
        match prompt {
            None => assert_eq!(system, "Base."),
            Some(text) => assert_eq!(system, format!("Base.\n\n{text}")),
        }
    }
}

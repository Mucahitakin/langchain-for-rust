//! Middleware with scripted models.

#![allow(clippy::unwrap_used)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use langchain::agents::middleware::*;
use langchain::agents::*;
use langchain::testing::FakeChatModel;
use langchain::tools::FnTool;
use langchain::utils::{OutputSchema, RetryPolicy};
use langchain::*;
use langgraph::{Context, EventKind, RunConfig, StreamItem, StreamMessage, StreamMode};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize, JsonSchema)]
struct Text {
    text: String,
}

fn echo() -> FnTool {
    FnTool::new("echo", "Repeats.", |x: Text| async move { Ok(x.text) }).unwrap()
}

fn says(text: &str) -> Result<AiMessage> {
    Ok(AiMessage::new(text))
}

fn echoes(texts: &[&str]) -> Result<AiMessage> {
    let call = |(i, text): (usize, &&str)| {
        ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: i.to_string(),
            name: "echo".into(),
            args: json!({ "text": text }),
        })
    };
    Ok(AiMessage { content: texts.iter().enumerate().map(call).collect(), ..Default::default() })
}

fn fake(replies: Vec<Result<AiMessage>>) -> Arc<FakeChatModel> {
    Arc::new(FakeChatModel::new(replies))
}

fn tool_texts(messages: &[Message]) -> Vec<String> {
    messages.iter().filter(|m| matches!(m, Message::Tool(_))).map(Message::text).collect()
}

type Trace = Arc<Mutex<Vec<String>>>;

struct Tracer(&'static str, Trace);

impl Tracer {
    fn note(&self, what: &str) -> Result<Hook> {
        self.1.lock().unwrap().push(format!("{}{what}", self.0));
        Ok(Hook::default())
    }
}

#[async_trait::async_trait]
impl Middleware for Tracer {
    fn name(&self) -> String {
        format!("Tracer{}", self.0)
    }

    async fn before_agent(&self, _: &AgentState, _: &Context) -> Result<Hook> {
        self.note(" begin")
    }
    async fn before_model(&self, _: &AgentState, _: &Context) -> Result<Hook> {
        self.note(" before")
    }
    async fn after_model(&self, _: &AgentState, _: &Context) -> Result<Hook> {
        self.note(" after")
    }
    async fn after_agent(&self, _: &AgentState, _: &Context) -> Result<Hook> {
        self.note(" end")
    }
    async fn wrap_model_call(&self, r: ModelRequest, next: NextModel<'_>) -> Result<AiMessage> {
        self.note(">")?;
        let reply = next.run(r).await;
        self.note("<")?;
        reply
    }
}

#[tokio::test]
async fn hooks_run_in_the_documented_order() {
    let trace = Trace::default();
    let agent = Agent::builder(fake(vec![says("hi")]))
        .middleware(Tracer("1", Arc::clone(&trace)))
        .middleware(Tracer("2", Arc::clone(&trace)))
        .build()
        .unwrap();
    let _ = agent.run("x").await.unwrap();
    let expected = [
        "1 begin", "2 begin", "1 before", "2 before", "1>", "2>", "2<", "1<", "2 after", "1 after",
        "2 end", "1 end",
    ];
    assert_eq!(*trace.lock().unwrap(), expected);
}

/// Sends the agent back until it has run often enough.
struct Again;

#[async_trait::async_trait]
impl Middleware for Again {
    fn can_jump_to(&self, _: HookKind) -> Vec<Jump> {
        vec![Jump::Model]
    }

    async fn after_agent(&self, _: &AgentState, _: &Context) -> Result<Hook> {
        Ok(Hook { jump: Some(Jump::Model), ..Hook::default() })
    }
}

#[tokio::test]
async fn jumping_back_forever_ends_at_the_step_limit() {
    // As in Python: the jump is allowed after the turn limit, the limit ends
    // the run again each time, and the recursion limit of 9 999 steps ends
    // the loop with an error.
    let model = fake((0..20).map(|_| says("hi")).collect());
    let limits = AgentLimits { max_turns: 4, ..Default::default() };
    let agent = Agent::builder(model.clone()).middleware(Again).limits(limits).build().unwrap();
    let error = agent.run("x").await.unwrap_err();
    assert!(matches!(error, Error::LimitExceeded(_)), "{error}");
    assert!(error.to_string().contains("Recursion limit of 9999 reached"), "{error}");
    assert_eq!(model.requests().len(), 4);

    // A step limit of the run's config replaces the agent's.
    let model = fake((0..20).map(|_| says("hi")).collect());
    let agent = Agent::builder(model.clone()).middleware(Again).limits(limits).build().unwrap();
    let config = RunConfig::default().with_step_limit(30);
    let error = agent.invoke(vec![Message::human("x")], &config).await.unwrap_err();
    assert!(error.to_string().contains("Recursion limit of 30 reached"), "{error}");
    assert_eq!(model.requests().len(), 4);
}

#[tokio::test]
async fn summarizes_without_separating_calls_from_results() {
    let long = "word ".repeat(200);
    let model = fake(vec![
        echoes(&[&long]),
        says("SHORT"),
        echoes(&["a", "b"]),
        says(" SHORTER "),
        says("done"),
    ]);
    let agent = Agent::builder(model.clone())
        .tool(echo())
        .middleware(Summarization::new(model.clone(), 400).with_keep_messages(1))
        .build()
        .unwrap();
    let outcome = agent.run("start").await.unwrap();
    assert_eq!(outcome.text(), "done");
    let requests = model.requests();
    // Python's prompt, with the messages as XML, as one user message.
    let prompt = requests[1].messages[0].text();
    assert!(prompt.starts_with("<role>\nContext Extraction Assistant"), "{prompt}");
    assert!(prompt.ends_with("<message type=\"human\">start</message>\n</messages>"), "{prompt}");
    // Keeping one message would split the last call from its results, so the
    // reply with the calls is kept too.
    let last = &requests[4].messages;
    assert_eq!(last.len(), 4);
    assert_eq!(last[0].text(), "Here is a summary of the conversation to date:\n\nSHORTER");
    assert!(matches!(&last[1], Message::Ai(reply) if reply.tool_calls().count() == 2));
    // As in Python, the saved conversation is rewritten.
    assert_eq!(outcome.messages().len(), 5);
    assert_eq!(outcome.messages()[0].text(), last[0].text());
}

async fn summarized_twice(summarization: Summarization) -> (Vec<ChatRequest>, Vec<Message>) {
    let main = fake(vec![says("one"), says("two")]);
    let agent = Agent::builder(main.clone())
        .middleware(summarization)
        .checkpointer(Arc::new(langgraph::InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let _ = agent.invoke(vec![Message::human("a")], &thread).await.unwrap();
    let outcome = agent.invoke(vec![Message::human("b")], &thread).await.unwrap();
    (main.requests(), outcome.messages().to_vec())
}

#[tokio::test]
async fn summarization_triggers_and_keeps_like_python() {
    // No trigger: never summarizes.
    let summarizer = fake(vec![says("SUM")]);
    let (requests, _) = summarized_twice(Summarization::with_model(summarizer.clone())).await;
    assert_eq!(requests[1].messages.len(), 3);
    assert!(summarizer.requests().is_empty());

    // Three messages reach the trigger; one message is kept.
    let summarizer = fake(vec![says("SUM")]);
    let summarization = Summarization::with_model(summarizer.clone())
        .trigger(ContextSize::Messages(3))
        .keep(ContextSize::Messages(1));
    let (requests, messages) = summarized_twice(summarization).await;
    let texts: Vec<String> = requests[1].messages.iter().map(Message::text).collect();
    assert_eq!(texts, ["Here is a summary of the conversation to date:\n\nSUM", "b"]);
    assert_eq!(messages.len(), 3);
    let prompt = summarizer.requests()[0].messages[0].text();
    assert!(prompt.contains("<message type=\"human\">a</message>\n<message type=\"ai\">one"));

    // All thresholds of a clause have to be reached.
    let summarizer = fake(vec![says("SUM")]);
    let clause = TriggerClause { messages: Some(3), tokens: Some(10_000), fraction: None };
    let summarization = Summarization::with_model(summarizer.clone()).triggers([clause]);
    let _ = summarized_twice(summarization).await;
    assert!(summarizer.requests().is_empty());

    // Keeping tokens, counted by a custom counter, and a custom prompt.
    let summarizer = fake(vec![says("SUM")]);
    let summarization = Summarization::with_model(summarizer.clone())
        .trigger(ContextSize::Fraction(0.5))
        .max_input_tokens(6)
        .keep(ContextSize::Tokens(2))
        .token_counter(|messages| messages.len())
        .summary_prompt("Sum up: {messages}");
    let (requests, _) = summarized_twice(summarization).await;
    let texts: Vec<String> = requests[1].messages.iter().map(Message::text).collect();
    assert_eq!(texts[1..], ["one", "b"]);
    assert_eq!(
        summarizer.requests()[0].messages[0].text(),
        "Sum up: <message type=\"human\">a</message>"
    );

    // A fraction needs the model's maximum input tokens.
    let agent = Agent::builder(fake(vec![says("x")]))
        .middleware(Summarization::with_model(fake(vec![])).trigger(ContextSize::Fraction(0.5)))
        .build()
        .unwrap();
    assert!(matches!(agent.run("x").await, Err(Error::Config(_))));
}

#[tokio::test]
async fn reported_tokens_of_the_same_provider_trigger_summarization() {
    // The last reply reports 5000 tokens: far over the counted size of the
    // conversation, it reaches the trigger when it came from the
    // summarization model's provider (`fake`), as Python's
    // `_should_summarize_based_on_reported_tokens`.
    let reply = |provider: &str| {
        let mut reply = AiMessage::new("one");
        reply.usage = Some(Usage { total_tokens: 5000, ..Usage::default() });
        reply.response_metadata.insert("model_provider".into(), provider.into());
        Ok(reply)
    };
    for (provider, summarized) in [("fake", true), ("openai", false)] {
        let summarizer = fake(vec![says("SUM")]);
        let main = fake(vec![reply(provider), says("two")]);
        let agent = Agent::builder(main.clone())
            .middleware(
                Summarization::with_model(summarizer.clone())
                    .trigger(ContextSize::Tokens(1000))
                    .keep(ContextSize::Messages(1)),
            )
            .checkpointer(Arc::new(langgraph::InMemorySaver::new()))
            .build()
            .unwrap();
        let thread = RunConfig::thread("t").unwrap();
        let _ = agent.invoke(vec![Message::human("a")], &thread).await.unwrap();
        let outcome = agent.invoke(vec![Message::human("b")], &thread).await.unwrap();
        assert_eq!(!summarizer.requests().is_empty(), summarized, "{provider}");
        if summarized {
            // Python's marker of the summary message.
            let Message::Human { additional_kwargs, .. } = &outcome.messages()[0] else {
                panic!("{:?}", outcome.messages()[0]);
            };
            assert_eq!(additional_kwargs["lc_source"], "summarization");
        }
    }
}

#[tokio::test]
async fn summary_prompts_are_formatted_like_str_format() {
    let run = |prompt: &str| {
        let summarizer = fake(vec![says("SUM")]);
        let summarization = Summarization::with_model(summarizer.clone())
            .trigger(ContextSize::Messages(3))
            .keep(ContextSize::Messages(1))
            .summary_prompt(prompt);
        async move { (summarized_twice_result(summarization).await, summarizer) }
    };
    let (result, summarizer) = run("{{json}}: {messages}").await;
    result.unwrap();
    assert_eq!(
        summarizer.requests()[0].messages[0].text(),
        "{json}: <message type=\"human\">a</message>\n<message type=\"ai\">one</message>"
    );
    let (result, _) = run("{other} {messages}").await;
    assert_eq!(result.unwrap_err().to_string(), "invalid input: 'other'");
    let (result, _) = run("} {messages}").await;
    assert!(result.unwrap_err().to_string().contains("Single '}' encountered in format string"));
}

async fn summarized_twice_result(summarization: Summarization) -> Result<Vec<Message>> {
    let main = fake(vec![says("one"), says("two")]);
    let agent = Agent::builder(main)
        .middleware(summarization)
        .checkpointer(Arc::new(langgraph::InMemorySaver::new()))
        .build()?;
    let thread = RunConfig::thread("t")?;
    let _ = agent.invoke(vec![Message::human("a")], &thread).await?;
    Ok(agent.invoke(vec![Message::human("b")], &thread).await?.messages().to_vec())
}

#[tokio::test]
async fn summarization_checks_the_trigger_before_keep() {
    let agent = Agent::builder(fake(vec![says("x")]))
        .middleware(
            Summarization::with_model(fake(vec![]))
                .trigger(ContextSize::Fraction(2.0))
                .keep(ContextSize::Messages(0)),
        )
        .build()
        .unwrap();
    let error = agent.run("x").await.unwrap_err().to_string();
    assert!(
        error.contains("Fractional trigger values must be between 0 and 1, got 2.0."),
        "{error}"
    );
}

fn with_profile(model: Arc<FakeChatModel>, profile: Value) -> Arc<dyn ChatModel> {
    let profile = language_models::ModelProfile::from_value(profile).unwrap();
    Arc::new(language_models::WithProfile::new(model, profile))
}

fn overflow() -> Result<AiMessage> {
    Err(Error::Provider {
        provider: "anthropic".into(),
        status: Some(400),
        message: "prompt is too long: 300000 tokens > 200000 maximum".into(),
        retryable: false,
        retry_after: None,
    })
}

#[tokio::test]
async fn summarization_reads_max_input_tokens_from_the_profile() {
    // Python's `_get_profile_limits`: the fraction is of the profile's
    // `max_input_tokens`; no override is needed.
    let summarizer = fake(vec![says("SUM")]);
    let summarization =
        Summarization::with_model(with_profile(summarizer.clone(), json!({"max_input_tokens": 6})))
            .trigger(ContextSize::Fraction(0.5))
            .keep(ContextSize::Tokens(2))
            .token_counter(|messages| messages.len());
    let (requests, _) = summarized_twice(summarization).await;
    let texts: Vec<String> = requests[1].messages.iter().map(Message::text).collect();
    assert_eq!(texts[1..], ["one", "b"]);
    assert_eq!(summarizer.requests().len(), 1);

    // The explicit setting overrides the profile: half of 1000 is not reached.
    let summarizer = fake(vec![says("SUM")]);
    let summarization =
        Summarization::with_model(with_profile(summarizer.clone(), json!({"max_input_tokens": 6})))
            .trigger(ContextSize::Fraction(0.5))
            .max_input_tokens(1000)
            .token_counter(|messages| messages.len());
    let _ = summarized_twice(summarization).await;
    assert!(summarizer.requests().is_empty());

    // A fractional keep needs the limit too; a profile without it fails.
    let model = with_profile(fake(vec![]), json!({"tool_calling": true}));
    let agent = Agent::builder(fake(vec![says("x")]))
        .middleware(
            Summarization::with_model(model)
                .trigger(ContextSize::Messages(1))
                .keep(ContextSize::Fraction(0.5)),
        )
        .build()
        .unwrap();
    let Err(Error::Config(message)) = agent.run("x").await else { panic!("expected an error") };
    assert!(message.starts_with("Model profile information is required"), "{message}");
}

#[tokio::test]
async fn an_overflowing_summary_call_is_retried_with_the_middle_cut_out() {
    let summarizer = fake(vec![overflow(), says("SUM")]);
    let summarization = Summarization::with_model(fake(vec![]))
        .summarizer(summarizer.clone())
        .trigger(ContextSize::Messages(3))
        .keep(ContextSize::Messages(1));
    let (requests, _) = summarized_twice(summarization).await;
    assert_eq!(
        requests[1].messages[0].text(),
        "Here is a summary of the conversation to date:

SUM"
    );
    let prompts: Vec<String> = summarizer.requests().iter().map(|r| r.messages[0].text()).collect();
    assert_eq!(prompts.len(), 2);
    assert!(!prompts[0].contains("[... middle of conversation omitted ...]"));
    assert!(prompts[1].contains(
        "

[... middle of conversation omitted ...]

"
    ));
    assert!(prompts[1].len() < prompts[0].len() + 50);

    // With the summary model's profile at no room at all, nothing fits: the
    // error stands.
    let summarizer = with_profile(fake(vec![overflow()]), json!({"max_input_tokens": 0}));
    let summarization = Summarization::with_model(fake(vec![]))
        .summarizer(summarizer)
        .trigger(ContextSize::Messages(1))
        .keep(ContextSize::Messages(1));
    let agent = Agent::builder(fake(vec![says("x")])).middleware(summarization).build().unwrap();
    let input = vec![Message::human("a"), Message::Ai(AiMessage::new("one")), Message::human("b")];
    let error = agent.invoke(input, &RunConfig::default()).await.unwrap_err();
    assert!(error.is_context_overflow(), "{error}");
}

#[tokio::test]
async fn clears_old_results_only_for_the_model() {
    let model = fake(vec![echoes(&["first"]), echoes(&["second"]), says("done")]);
    let agent = Agent::builder(model.clone())
        .tool(echo())
        .middleware(ContextEditing::clear_tool_uses(0, 1))
        .build()
        .unwrap();
    let outcome = agent.run("x").await.unwrap();
    assert_eq!(tool_texts(&model.requests()[2].messages), ["[cleared]", "second"]);
    assert_eq!(tool_texts(outcome.messages()), ["first", "second"]);
}

#[tokio::test]
async fn limits_calls_of_a_tool() {
    let model = fake(vec![echoes(&["a", "b", "c"]), echoes(&["d"]), says("done")]);
    let limit = ToolCallLimit { per_run: Some(2), ..Default::default() };
    let agent = Agent::builder(model).tool(echo()).middleware(limit).build().unwrap();
    let outcome = agent.run("x").await.unwrap();
    let denied = "Tool call limit exceeded. Do not make additional tool calls.";
    // A denied call is answered in the hook's step, before the others run,
    // like a rejection of Python's `HumanInTheLoopMiddleware`.
    assert_eq!(tool_texts(outcome.messages()), [denied, "a", "b", denied]);
}

#[tokio::test]
async fn tool_call_limits_end_or_fail_like_python() {
    let limit = |exit_behavior| ToolCallLimit {
        tool: Some("echo".into()),
        per_run: Some(2),
        exit_behavior,
        ..Default::default()
    };
    let model = fake(vec![echoes(&["a", "b", "c"]), says("never")]);
    let agent = Agent::builder(model.clone())
        .tool(echo())
        .middleware(limit(ExitBehavior::End))
        .build()
        .unwrap();
    let outcome = agent.run("x").await.unwrap();
    assert_eq!(outcome.finish, Finish::Stopped);
    assert_eq!(model.requests().len(), 1);
    let skipped = "Execution stopped before this tool call could run because another tool call \
                   in the same batch exceeded the limit.";
    let blocked = "Tool call limit exceeded. Do not call 'echo' again.";
    assert_eq!(tool_texts(outcome.messages()), [blocked, skipped, skipped]);
    assert_eq!(outcome.text(), "'echo' tool call limit reached: run limit exceeded (3/2 calls).");

    let model = fake(vec![echoes(&["a", "b", "c"]), says("never")]);
    let agent =
        Agent::builder(model).tool(echo()).middleware(limit(ExitBehavior::Error)).build().unwrap();
    let error = agent.run("x").await.unwrap_err();
    assert!(
        matches!(&error, Error::LimitExceeded(text) if text.contains("(3/2 calls)")),
        "{error}"
    );

    // Impossible limits are refused when the agent is built, as Python's
    // constructor refuses them.
    let built =
        Agent::builder(fake(vec![])).tool(echo()).middleware(ToolCallLimit::default()).build();
    assert_eq!(
        built.err().unwrap().to_string(),
        "configuration error: At least one limit must be specified (thread_limit or run_limit)"
    );
    let limit = ToolCallLimit { per_run: Some(3), per_thread: Some(2), ..Default::default() };
    assert_eq!(
        limit.validate().unwrap_err().to_string(),
        "configuration error: run_limit (3) cannot exceed thread_limit (2). The run limit should be less than or equal to the thread limit."
    );
    assert!(Agent::builder(fake(vec![])).middleware(limit).build().is_err());
}

#[tokio::test]
async fn context_editing_takes_python_s_parameters() {
    let model = fake(vec![echoes(&["first"]), echoes(&["second"]), echoes(&["third"]), says("ok")]);
    let edit = ClearToolUsesEdit {
        trigger: 0,
        keep: 0,
        clear_tool_inputs: true,
        exclude_tools: vec![],
        placeholder: "[gone]".into(),
        clear_at_least: 1,
    };
    let agent = Agent::builder(model.clone())
        .tool(echo())
        .middleware(ContextEditing::new([edit]))
        .build()
        .unwrap();
    let _ = agent.run("x").await.unwrap();
    let last = &model.requests()[3].messages;
    // Clearing stops once enough tokens were reclaimed.
    assert_eq!(tool_texts(last), ["[gone]", "second", "third"]);
    let Message::Ai(reply) = &last[1] else { panic!("expected the first reply") };
    assert_eq!(reply.tool_calls().next().unwrap().args, json!({}));
    // Python's markers of what was cleared.
    let call_id = reply.tool_calls().next().unwrap().id.clone();
    assert_eq!(
        reply.response_metadata["context_editing"],
        json!({"cleared_tool_inputs": [call_id]})
    );
    let Message::Tool(result) = &last[2] else { panic!("expected the first result") };
    assert_eq!(
        result.response_metadata["context_editing"],
        json!({"cleared": true, "strategy": "clear_tool_uses"})
    );

    // `token_count_method="model"`: the model's own count, given the
    // system message and the tools.
    let inner = fake(vec![echoes(&["first"]), says("ok")]);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let model = Arc::new(Counting { inner: inner.clone(), seen: seen.clone() });
    let edit = ClearToolUsesEdit { trigger: 50, keep: 0, ..ClearToolUsesEdit::default() };
    let editing = ContextEditing::new([edit]).token_count_method(TokenCountMethod::Model);
    let agent =
        Agent::builder(model).system("sys").tool(echo()).middleware(editing).build().unwrap();
    let _ = agent.run("x").await.unwrap();
    assert_eq!(tool_texts(&inner.requests()[1].messages), ["[cleared]"]);
    let seen = seen.lock().unwrap().clone();
    assert!(matches!(seen[0].0.first(), Some(Message::System { .. })), "{seen:?}");
    assert_eq!(seen[0].1, 1);
    // A token counter takes precedence over it.
    let model = fake(vec![says("ok")]);
    let editing = ContextEditing::default()
        .token_count_method(TokenCountMethod::Model)
        .token_counter(|messages| messages.len());
    let agent = Agent::builder(model).middleware(editing).build().unwrap();
    assert_eq!(agent.run("x").await.unwrap().text(), "ok");

    let model = fake(vec![echoes(&["first"]), echoes(&["second"]), says("ok")]);
    let edit = ClearToolUsesEdit {
        trigger: 0,
        keep: 0,
        exclude_tools: vec!["echo".into()],
        ..ClearToolUsesEdit::default()
    };
    let agent =
        Agent::builder(model.clone()).tool(echo()).middleware(ContextEditing::new([edit])).build();
    let _ = agent.unwrap().run("x").await.unwrap();
    assert_eq!(tool_texts(&model.requests()[2].messages), ["first", "second"]);
}

#[tokio::test(start_paused = true)]
async fn falls_back_and_retries() {
    let overloaded = || Error::Transport { message: "busy".into(), retryable: true };
    let broken = fake(vec![Err(overloaded()), Err(Error::Config("key".into()))]);
    let agent = Agent::builder(broken.clone())
        .middleware(ModelFallback::new([fake(vec![says("backup")]) as Arc<dyn ChatModel>]))
        // Raising once retries are used up, so that the fallback is tried.
        .middleware(
            ModelRetry::default().retry_on(Error::is_retryable).on_failure(OnFailure::Error),
        )
        .build()
        .unwrap();
    assert_eq!(agent.run("x").await.unwrap().text(), "backup");
    assert_eq!(broken.requests().len(), 2);

    for (named, expected) in [("flaky", 3), ("other", 1)] {
        let runs = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&runs);
        let flaky = FnTool::new("flaky", "", move |_: Text| {
            counter.fetch_add(1, Ordering::SeqCst);
            async { Err(Error::Timeout(Duration::ZERO)) }
        });
        let call = ToolCall {
            extras: Default::default(),
            id: "1".into(),
            name: "flaky".into(),
            args: json!({"text": ""}),
        };
        let call = AiMessage { content: vec![ContentBlock::ToolCall(call)], ..Default::default() };
        let agent = Agent::builder(fake(vec![Ok(call), says("ok")]))
            .tool(flaky.unwrap())
            .middleware(ToolRetry::new([named], RetryPolicy::default()))
            .build()
            .unwrap();
        let outcome = agent.run("x").await;
        if expected == 3 {
            let text = "Tool 'flaky' failed after 3 attempts with Timeout: timed out after 0ns. \
                        Please try again.";
            assert_eq!(tool_texts(outcome.unwrap().messages()), [text]);
        } else {
            // Not retried, the error ends the run, as in Python.
            assert!(matches!(outcome, Err(Error::Timeout(_))));
        }
        assert_eq!(runs.load(Ordering::SeqCst), expected);
    }
}

#[tokio::test(start_paused = true)]
async fn model_retry_continues_with_an_error_reply_like_python() {
    // Every error is retried by default, also those that are not transient.
    let broken = fake(vec![
        Err(Error::Config("a".into())),
        Err(Error::Config("b".into())),
        Err(Error::Config("c".into())),
    ]);
    let agent = Agent::builder(broken.clone()).middleware(ModelRetry::new()).build().unwrap();
    let outcome = agent.run("x").await.unwrap();
    assert_eq!(broken.requests().len(), 3);
    assert_eq!(outcome.finish, Finish::Completed);
    assert_eq!(outcome.text(), "Model call failed after 3 attempts with Config: c");

    let broken = fake(vec![Err(Error::Config("a".into()))]);
    let retry = ModelRetry::new().max_retries(0).on_failure(OnFailure::Error);
    let agent = Agent::builder(broken).middleware(retry).build().unwrap();
    assert!(agent.run("x").await.is_err());

    let broken = fake(vec![Err(Error::Config("a".into()))]);
    let retry = ModelRetry::new().max_retries(0).on_failure(OnFailure::message(|_| "sorry".into()));
    let agent = Agent::builder(broken).middleware(retry).build().unwrap();
    assert_eq!(agent.run("x").await.unwrap().text(), "sorry");

    // A provider error that says retrying is pointless is not retried.
    let broken = fake(vec![Err(Error::Provider {
        provider: "p".into(),
        status: Some(400),
        message: "bad".into(),
        retryable: false,
        retry_after: None,
    })]);
    let agent = Agent::builder(broken.clone()).middleware(ModelRetry::new()).build().unwrap();
    assert!(agent.run("x").await.is_err());
    assert_eq!(broken.requests().len(), 1);
}

#[tokio::test(start_paused = true)]
async fn tool_retry_covers_every_tool_and_error_by_default() {
    let runs = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&runs);
    let broken = FnTool::new("broken", "", move |_: Text| {
        let failed = counter.fetch_add(1, Ordering::SeqCst) < 2;
        async move { if failed { Err(Error::Tool("not yet".into())) } else { Ok("fine".into()) } }
    });
    let call = ToolCall {
        extras: Default::default(),
        id: "1".into(),
        name: "broken".into(),
        args: json!({"text": ""}),
    };
    let call = AiMessage { content: vec![ContentBlock::ToolCall(call)], ..Default::default() };
    let agent = Agent::builder(fake(vec![Ok(call.clone()), says("ok")]))
        .tool(broken.unwrap())
        .middleware(ToolRetry::all())
        .build()
        .unwrap();
    let outcome = agent.run("x").await.unwrap();
    assert_eq!(tool_texts(outcome.messages()), ["fine"]);
    assert_eq!(runs.load(Ordering::SeqCst), 3);

    // A tool's own failed answer is not an error and is not retried.
    let runs = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&runs);
    let refuses = FnAgentTool::new("broken", "", move |_: Text, _: ToolRuntime| {
        counter.fetch_add(1, Ordering::SeqCst);
        async { Ok(ToolOutput::error("no")) }
    });
    let agent = Agent::builder(fake(vec![Ok(call.clone()), says("ok")]))
        .agent_tool(Arc::new(refuses.unwrap()))
        .middleware(ToolRetry::all())
        .build()
        .unwrap();
    let outcome = agent.run("x").await.unwrap();
    assert_eq!(tool_texts(outcome.messages()), ["no"]);
    assert_eq!(runs.load(Ordering::SeqCst), 1);

    // `on_failure="error"` ends the run.
    let failing = FnTool::new("broken", "", |_: Text| async { Err(Error::Tool("x".into())) });
    let agent = Agent::builder(fake(vec![Ok(call), says("ok")]))
        .tool(failing.unwrap())
        .middleware(ToolRetry::all().max_retries(1).on_failure(OnFailure::Error))
        .build()
        .unwrap();
    assert!(matches!(agent.run("x").await, Err(Error::Tool(text)) if text == "x"));

    // Used up, the model is told with Python's text and `str(exc)`.
    let failing = FnTool::new("broken", "", |_: Text| async { Err(Error::Tool("x".into())) });
    let agent = Agent::builder(fake(vec![Ok(call_message()), says("ok")]))
        .tool(failing.unwrap())
        .middleware(ToolRetry::all().max_retries(1).initial_delay(Duration::ZERO))
        .build()
        .unwrap();
    let outcome = agent.run("x").await.unwrap();
    assert_eq!(
        tool_texts(outcome.messages()),
        ["Tool 'broken' failed after 2 attempts with Tool: x. Please try again."]
    );
}

fn call_message() -> AiMessage {
    let call = ToolCall {
        extras: Default::default(),
        id: "1".into(),
        name: "broken".into(),
        args: json!({"text": ""}),
    };
    AiMessage { content: vec![ContentBlock::ToolCall(call)], ..Default::default() }
}

/// Counts model calls in the state, as Python middleware can with
/// `ExtendedModelResponse(command=Command(update=...))`.
struct CountCalls(&'static str);

#[async_trait::async_trait]
impl Middleware for CountCalls {
    fn name(&self) -> String {
        format!("CountCalls{}", self.0)
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE
    }

    fn state_schema(&self) -> Result<Option<StateSchema>> {
        let schema = StateSchema::from_json_schema(json!({
            "type": "object",
            "properties": { "calls": {"type": "array"}, "secret": {"type": "string"} }
        }))?;
        Ok(Some(schema.private("secret")))
    }

    async fn wrap_model_call_extended(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<ExtendedModelResponse> {
        // Called twice: only the updates of the last call of the inner
        // middleware count.
        let _ = next.run(request.clone()).await?;
        let reply = next.run(request).await?;
        let update = AgentUpdate::default()
            .with_data("calls", json!([self.0]))
            .with_data("secret", json!("kept inside"));
        Ok(ExtendedModelResponse::new(reply, update))
    }
}

#[tokio::test]
async fn wrap_model_call_can_change_the_state_and_private_fields_stay_inside() {
    let model = fake(vec![says("1"), says("2"), says("3"), says("4")]);
    let agent = Agent::builder(model.clone())
        .middleware(CountCalls("outer"))
        .middleware(CountCalls("inner"))
        .build()
        .unwrap();
    let outcome = agent.run("hi").await.unwrap();
    assert_eq!(model.requests().len(), 4);
    // Outer last; arrays are replaced, so the last update wins.
    assert_eq!(outcome.state.data["calls"], json!(["outer"]));
    // `PrivateStateAttr`: not part of the output.
    assert!(!outcome.state.data.contains_key("secret"));
    assert!(outcome.state.data.keys().all(|key| key != "jump_to"));
    assert!(agent.state_schema().omitted("secret").output);

    // Nor can the input set it.
    let input =
        Agent::input_with_state(vec![Message::human("x")], &json!({"secret": "from outside"}));
    let model = fake(vec![says("1"), says("2")]);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let record = Arc::clone(&seen);
    let agent = Agent::builder(model)
        .middleware(DynamicSystemPrompt::new(move |state, _| {
            record.lock().unwrap().push(state.data.get("secret").cloned());
            Ok("s".into())
        }))
        .middleware(CountCalls("only"))
        .build()
        .unwrap();
    let _ = agent.resume(input.unwrap(), &RunConfig::default()).await.unwrap();
    assert_eq!(seen.lock().unwrap()[0], None);
}

#[tokio::test]
async fn the_system_message_is_a_message_with_blocks() {
    struct Cached;

    #[async_trait::async_trait]
    impl Middleware for Cached {
        fn hooks(&self) -> Hooks {
            Hooks::NONE
        }

        async fn wrap_model_call(
            &self,
            mut request: ModelRequest,
            next: NextModel<'_>,
        ) -> Result<AiMessage> {
            assert_eq!(request.system_prompt().as_deref(), Some("base"));
            request.append_system_prompt("more");
            next.run(request).await
        }
    }

    let model = fake(vec![says("ok")]);
    let agent = Agent::builder(model.clone()).system("base").middleware(Cached).build().unwrap();
    let _ = agent.run("hi").await.unwrap();
    let sent = &model.requests()[0].messages[0];
    // Python's `append_to_system_message`: the old content as blocks, then
    // a block starting with a blank line.
    let Message::System { content_blocks, .. } = sent else { panic!("{sent:?}") };
    assert_eq!(content_blocks.len(), 2);
    assert_eq!(sent.text(), "base\n\nmore");

    // A system message of blocks with `cache_control` reaches the model as it is.
    let mut block = ContentBlock::text("cached");
    if let ContentBlock::Text { extras, .. } = &mut block {
        extras.insert("cache_control".into(), json!({"type": "ephemeral"}));
    }
    let model = fake(vec![says("ok")]);
    let agent = Agent::builder(model.clone())
        .system_message(Message::system_blocks(vec![block.clone()]))
        .build()
        .unwrap();
    let _ = agent.run("hi").await.unwrap();
    assert_eq!(model.requests()[0].messages[0], Message::system_blocks(vec![block]));
}

#[tokio::test]
async fn personal_data_does_not_reach_the_model() {
    let model = fake(vec![echoes(&["reach c@d.org"]), says("done")]);
    let pii = Pii::new(PiiKind::Email, PiiStrategy::Redact).unwrap().apply_to_tool_results(true);
    let agent = Agent::builder(model.clone()).tool(echo()).middleware(pii).build().unwrap();
    let outcome = agent.run("I am a@b.com").await.unwrap();
    assert_eq!(outcome.messages()[0].text(), "I am [REDACTED_EMAIL]");
    assert_eq!(tool_texts(&model.requests()[1].messages), ["reach [REDACTED_EMAIL]"]);
}

#[tokio::test]
async fn keeps_a_todo_list() {
    let args = json!({"todos": [{"content": "plan", "status": "in_progress"}]});
    let call =
        ToolCall { extras: Default::default(), id: "1".into(), name: "write_todos".into(), args };
    let call = AiMessage { content: vec![ContentBlock::ToolCall(call)], ..Default::default() };
    let model = fake(vec![Ok(call), says("ok")]);
    let agent = Agent::builder(model.clone()).middleware(TodoList).build().unwrap();
    let outcome = agent.run("x").await.unwrap();
    let todos = TodoList::read(&outcome.state);
    assert_eq!((todos[0].content.as_str(), todos[0].status), ("plan", TodoStatus::InProgress));
    assert!(model.requests()[0].messages[0].text().contains("write_todos"));
}

#[tokio::test]
async fn tools_can_change_different_fields_at_the_same_time() {
    // As in Python, a key written by parallel tools needs a reducer.
    langchain::agents::register_reducer("map", |left, right| {
        let mut map = left.and_then(|left| left.as_object().cloned()).unwrap_or_default();
        for (key, value) in right.as_object().cloned().unwrap_or_default() {
            if value.is_null() {
                map.remove(&key);
            } else {
                map.insert(key, value);
            }
        }
        Value::Object(map)
    });
    let put = |args: Text, runtime: ToolRuntime| async move {
        let value = if args.text == "x" { Value::Null } else { json!(runtime.call_id) };
        let update = AgentUpdate::default().with_data("map", json!({ args.text: value }));
        Ok(ToolOutput::from(String::new()).with_update(update))
    };
    let tool = FnAgentTool::new("echo", "", put).unwrap();
    let agent = Agent::builder(fake(vec![echoes(&["a", "b", "x"]), says("ok")]))
        .agent_tool(Arc::new(tool))
        .build()
        .unwrap();
    let outcome = agent.run("x").await.unwrap();
    assert_eq!(outcome.state.data["map"], json!({"a": "0", "b": "1"}));
}

#[derive(Debug, PartialEq, Deserialize, JsonSchema)]
struct City {
    name: String,
}

#[tokio::test]
async fn streams_and_parses_structured_answers() {
    let agent = Agent::builder(fake(vec![says(r#"{"name":"Ankara"}"#)]))
        .output_schema(OutputSchema::of::<City>("city").unwrap())
        .build()
        .unwrap();
    let input = Agent::input(vec![Message::human("capital?")]);
    let mut stream = agent.stream(input, &RunConfig::default(), &[StreamMode::Messages]);
    let (mut text, mut answer) = (String::new(), None);
    while let Some(item) = stream.next().await {
        match item.unwrap() {
            StreamItem::Event(event) => {
                if let EventKind::Message { message: StreamMessage::Chunk(chunk), .. } = event.kind
                {
                    text.push_str(&chunk.text());
                }
            }
            StreamItem::Output(output) => answer = Some(AgentOutcome::from(output)),
        }
    }
    assert_eq!(text, r#"{"name":"Ankara"}"#);
    assert_eq!(answer.unwrap().parse::<City>().unwrap(), City { name: "Ankara".into() });
}

#[tokio::test]
async fn model_call_limit_ends_or_fails_the_run() {
    let replies = || vec![echoes(&["a"]), echoes(&["b"]), says("done")];
    let limit = ModelCallLimit { per_run: Some(2), ..ModelCallLimit::default() };
    let model = Arc::new(FakeChatModel::new(replies()));
    let agent =
        Agent::builder(model.clone()).tool(echo()).middleware(limit.clone()).build().unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert_eq!((outcome.finish, model.requests().len()), (Finish::Stopped, 2));

    let failing = ModelCallLimit { error: true, ..limit };
    let model = Arc::new(FakeChatModel::new(replies()));
    let agent = Agent::builder(model).tool(echo()).middleware(failing).build().unwrap();
    assert!(matches!(agent.run("go").await, Err(Error::LimitExceeded(_))));
}

#[tokio::test]
async fn one_stream_reports_nodes_tools_and_tokens() {
    let agent =
        Agent::builder(fake(vec![echoes(&["hi"]), says("done")])).tool(echo()).build().unwrap();
    let input = Agent::input(vec![Message::human("go")]);
    let items: Vec<_> =
        agent.stream(input, &RunConfig::default(), &StreamMode::ALL).collect().await;
    let mut seen = Vec::new();
    for item in items {
        if let StreamItem::Event(event) = item.unwrap() {
            match event.kind {
                EventKind::ToolStarted(call) => {
                    seen.push(format!("start {} {}", call.name, call.args))
                }
                EventKind::ToolEnded(result) => {
                    seen.push(format!("end {} {}", result.name, result.content))
                }
                EventKind::Message { message: StreamMessage::Chunk(chunk), .. }
                    if !chunk.text().is_empty() =>
                {
                    seen.push(format!("token {}", chunk.text()))
                }
                _ => {}
            }
        }
    }
    assert_eq!(seen, [r#"start echo {"text":"hi"}"#, "end echo hi", "token done"]);
}

/// What a [`Counting`] model was asked to count: the messages and the
/// number of tools.
type Seen = (Vec<Message>, usize);

/// A model with its own token count: 100 per message.
struct Counting {
    inner: Arc<FakeChatModel>,
    seen: Arc<Mutex<Vec<Seen>>>,
}

#[async_trait::async_trait]
impl ChatModel for Counting {
    fn provider(&self) -> &str {
        self.inner.provider()
    }

    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        self.inner.generate(request).await
    }

    async fn get_num_tokens_from_messages(
        &self,
        messages: &[Message],
        tools: Option<&[langchain::tools::ToolDefinition]>,
    ) -> Result<u64> {
        let tools = tools.map_or(0, <[_]>::len);
        self.seen.lock().unwrap().push((messages.to_vec(), tools));
        let cleared = messages.iter().any(|m| m.text() == "[cleared]");
        Ok(if cleared { 0 } else { 100 * messages.len() as u64 })
    }
}

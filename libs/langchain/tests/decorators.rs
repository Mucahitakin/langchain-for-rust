//! Middleware from functions (Python's decorators), `can_jump_to` and
//! `jump_to="tools"`, the agent as a `Runnable`, model fallback, tool
//! redirects, and the tool call limit's counting.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use futures::StreamExt;
use langchain::agents::middleware::*;
use langchain::agents::*;
use langchain::runnables::{Runnable, RunnableExt, StreamRunnable};
use langchain::testing::FakeChatModel;
use langchain::tools::FnTool;
use langchain::utils::OutputSchema;
use langchain::*;
use langgraph::{InMemorySaver, RunConfig, StreamItem};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize, JsonSchema)]
struct Ask {
    n: i64,
}

fn fake(replies: Vec<Result<AiMessage>>) -> Arc<FakeChatModel> {
    Arc::new(FakeChatModel::new(replies))
}

fn says(text: &str) -> Result<AiMessage> {
    Ok(AiMessage {
        content: vec![ContentBlock::text(text)],
        stop_reason: Some(StopReason::EndTurn),
        ..Default::default()
    })
}

fn calls(list: &[(&str, &str, i64)]) -> Result<AiMessage> {
    let content = list
        .iter()
        .map(|(id, name, n)| {
            ContentBlock::ToolCall(ToolCall {
                extras: Default::default(),
                id: (*id).into(),
                name: (*name).into(),
                args: json!({ "n": n }),
            })
        })
        .collect();
    Ok(AiMessage { content, stop_reason: Some(StopReason::ToolUse), ..Default::default() })
}

fn counting(name: &str, runs: &Arc<AtomicUsize>) -> FnTool {
    let runs = Arc::clone(runs);
    let prefix = name.to_owned();
    FnTool::new(name, "Counts.", move |x: Ask| {
        runs.fetch_add(1, Ordering::SeqCst);
        let prefix = prefix.clone();
        async move { Ok(format!("{prefix} {}", x.n)) }
    })
    .unwrap()
}

fn tool_results(outcome: &AgentOutcome) -> Vec<(String, String)> {
    outcome
        .messages()
        .iter()
        .filter_map(|m| match m {
            Message::Tool(t) => Some((t.name.clone(), t.content.clone())),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn hook_functions_run_with_their_names_and_declared_jumps() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let first = before_agent(move |state, _| {
        let log = Arc::clone(&log);
        async move {
            log.lock().unwrap().push(format!("before_agent {}", state.messages.len()));
            Ok(Hook::default())
        }
    });
    // A declared jump to the end counts.
    let stop = before_model(|_, _| async { Ok(Hook { jump: Some(Jump::End), ..Hook::default() }) })
        .with_can_jump_to([Jump::End])
        .with_name("Stop");
    assert_eq!(stop.name(), "Stop");
    assert_eq!(first.name(), "BeforeAgentMiddleware");
    assert_eq!(stop.hooks(), Hooks::NONE.with_before_model());
    assert_eq!(stop.can_jump_to(HookKind::BeforeModel), [Jump::End]);
    assert!(stop.can_jump_to(HookKind::AfterModel).is_empty());
    let model = fake(vec![says("never")]);
    let agent = create_agent(model.clone()).middleware(first).middleware(stop).build().unwrap();
    let outcome = agent.run("hi").await.unwrap();
    assert_eq!(outcome.finish, Finish::Stopped);
    assert!(model.requests().is_empty());
    assert_eq!(*seen.lock().unwrap(), ["before_agent 1"]);

    // An undeclared jump is ignored, as in Python, whose graph has no edge for it.
    let ignored =
        before_model(|_, _| async { Ok(Hook { jump: Some(Jump::End), ..Hook::default() }) });
    let model = fake(vec![says("answered")]);
    let agent = create_agent(model.clone()).middleware(ignored).build().unwrap();
    let outcome = agent.run("hi").await.unwrap();
    assert_eq!((outcome.finish, outcome.text().as_str()), (Finish::Completed, "answered"));
}

#[tokio::test]
async fn a_jump_that_is_not_declared_while_others_are_fails() {
    let wrong =
        before_model(|_, _| async { Ok(Hook { jump: Some(Jump::End), ..Hook::default() }) })
            .with_can_jump_to([Jump::Tools]);
    let runs = Arc::new(AtomicUsize::new(0));
    let agent = create_agent(fake(vec![says("x")]))
        .tool(counting("count", &runs))
        .middleware(wrong)
        .build()
        .unwrap();
    let error = agent.run("hi").await.unwrap_err().to_string();
    assert!(error.contains("BeforeModelMiddleware.before_model"), "{error}");
    assert!(error.contains("`end`"), "{error}");
}

#[test]
fn a_jump_to_the_tools_of_an_agent_without_tools_does_not_build() {
    let hook = after_model(|_, _| async { Ok(Hook::default()) }).with_can_jump_to([Jump::Tools]);
    let error = create_agent(fake(vec![])).middleware(hook).build().err().unwrap();
    assert!(error.to_string().contains("Found edge ending at unknown node `tools`"));
}

#[tokio::test]
async fn a_jump_to_the_tools_runs_the_pending_calls() {
    // The inner `after_model` (it runs first) jumps straight to the tools, so
    // the outer one does not run. As Python's `ToolNode` given the whole
    // state, every call of the reply runs, the one the hook answered too.
    let outer_runs = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&outer_runs);
    let outer = after_model(move |_, _| {
        counter.fetch_add(1, Ordering::SeqCst);
        async { Ok(Hook::default()) }
    })
    .with_name("Outer");
    let inner = after_model(|state, _| async move {
        let Some(reply) = state.last_reply() else { return Ok(Hook::default()) };
        if reply.tool_calls().next().is_none() {
            return Ok(Hook::default());
        }
        let answered = ToolMessage::new("2", "count", "answered by the hook");
        Ok(Hook {
            update: AgentUpdate::messages(vec![Message::Tool(answered)]),
            jump: Some(Jump::Tools),
            ..Hook::default()
        })
    })
    .with_can_jump_to([Jump::Tools])
    .with_name("Inner");
    let runs = Arc::new(AtomicUsize::new(0));
    let model = fake(vec![calls(&[("1", "count", 1), ("2", "count", 2)]), says("done")]);
    let agent = create_agent(model)
        .tool(counting("count", &runs))
        .middleware(outer)
        .middleware(inner)
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert_eq!((outcome.finish, outcome.text().as_str()), (Finish::Completed, "done"));
    assert_eq!(runs.load(Ordering::SeqCst), 2);
    // Once after the second reply, which had no calls.
    assert_eq!(outer_runs.load(Ordering::SeqCst), 1);
    let mut results = tool_results(&outcome);
    results.sort();
    assert_eq!(
        results,
        [
            ("count".into(), "answered by the hook".into()),
            ("count".into(), "count 1".into()),
            ("count".into(), "count 2".into())
        ]
    );
}

#[tokio::test]
async fn a_jump_to_the_tools_goes_there_whatever_there_is_to_run() {
    // Python's `_resolve_jump` returns `"tools"` unconditionally; its
    // `ToolNode` fails without a model reply.
    let hook =
        before_model(|_, _| async { Ok(Hook { jump: Some(Jump::Tools), ..Hook::default() }) })
            .with_can_jump_to([Jump::Tools]);
    let runs = Arc::new(AtomicUsize::new(0));
    let model = fake(vec![says("plain")]);
    let agent = create_agent(model.clone())
        .tool(counting("count", &runs))
        .middleware(hook)
        .build()
        .unwrap();
    let error = agent.run("hi").await.unwrap_err().to_string();
    assert!(error.contains("No AIMessage found in input"), "{error}");
    assert!(model.requests().is_empty());

    // After a reply without calls, the tools step runs with nothing to do
    // and the model is called again.
    let jumped = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&jumped);
    let hook = after_model(move |state, _| {
        let first = counter.fetch_add(1, Ordering::SeqCst) == 0;
        let has_reply = state.last_reply().is_some();
        async move {
            let jump = (first && has_reply).then_some(Jump::Tools);
            Ok(Hook { jump, ..Hook::default() })
        }
    })
    .with_can_jump_to([Jump::Tools]);
    let model = fake(vec![says("plain"), says("again")]);
    let agent = create_agent(model.clone())
        .tool(counting("count", &runs))
        .middleware(hook)
        .build()
        .unwrap();
    let outcome = agent.run("hi").await.unwrap();
    assert_eq!((outcome.text().as_str(), model.requests().len()), ("again", 2));
    assert_eq!(runs.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn the_last_after_model_hook_of_an_agent_with_tools_may_always_jump() {
    // Python's `model_to_tools` edge reads `jump_to` whatever was declared.
    let hook = after_model(|_, _| async { Ok(Hook { jump: Some(Jump::End), ..Hook::default() }) });
    let runs = Arc::new(AtomicUsize::new(0));
    let model = fake(vec![calls(&[("1", "count", 1)]), says("never")]);
    let agent =
        create_agent(model).tool(counting("count", &runs)).middleware(hook).build().unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert_eq!((outcome.finish, runs.load(Ordering::SeqCst)), (Finish::Stopped, 0));
}

#[tokio::test]
async fn wrap_functions_and_dynamic_prompts() {
    let prompt = dynamic_prompt(|request| async move {
        Ok(format!("{} messages", request.state.messages.len()))
    });
    let tagged = wrap_model_call(|request, next| {
        Box::pin(async move {
            let reply = next.run(request).await?;
            let update = AgentUpdate::default().with_data("wrapped", json!(true));
            Ok(ExtendedModelResponse::new(reply, update))
        })
    })
    // As in Python, only a declared key is written.
    .with_state_schema(
        StateSchema::from_json_schema(
            json!({"type": "object", "properties": {"wrapped": {"type": "boolean"}}}),
        )
        .unwrap(),
    );
    // Sends calls of `old` to `new`, as Python's `request.override(tool=...)`.
    let redirect = wrap_tool_call(|request, next| {
        Box::pin(async move {
            if request.call.name != "old" {
                return next.run(request).await;
            }
            let tool = next.tool("new");
            assert!(next.tool_names().contains(&"new"));
            let call = ToolCall { name: "new".into(), ..request.call.clone() };
            next.run(request.with_call(call).with_tool(tool)).await
        })
    });
    let (old_runs, new_runs) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let model = fake(vec![calls(&[("1", "old", 5)]), says("done")]);
    let agent = create_agent(model.clone())
        .system("static")
        .tool(counting("old", &old_runs))
        .tool(counting("new", &new_runs))
        .middleware(prompt)
        .middleware(tagged)
        .middleware(redirect)
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert_eq!(outcome.text(), "done");
    assert_eq!((old_runs.load(Ordering::SeqCst), new_runs.load(Ordering::SeqCst)), (0, 1));
    // The result is named after the tool that ran.
    assert_eq!(tool_results(&outcome), [("new".to_owned(), "new 5".to_owned())]);
    assert_eq!(outcome.state.data["wrapped"], json!(true));
    let requests = model.requests();
    assert_eq!(requests[0].messages[0].text(), "1 messages");
    assert_eq!(requests[1].messages[0].text(), "3 messages");
}

#[tokio::test]
async fn function_middleware_brings_tools_and_state() {
    #[derive(serde::Serialize, Deserialize, JsonSchema, Default)]
    struct Seen {
        seen: u32,
    }
    let runs = Arc::new(AtomicUsize::new(0));
    let hook = after_agent(|state, _| async move {
        let seen: Seen = state.extra()?;
        Hook::default().set("seen", seen.seen + 1)
    })
    .with_state::<Seen>()
    .with_tool(counting("count", &runs));
    let model = fake(vec![calls(&[("1", "count", 1)]), says("ok")]);
    let agent = create_agent(model).middleware(hook).build().unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert_eq!(runs.load(Ordering::SeqCst), 1);
    assert_eq!(outcome.extra::<Seen>().unwrap().seen, 1);
}

#[tokio::test]
async fn an_agent_is_a_runnable() {
    let model = fake(vec![says("one"), says("two"), says("three"), says("four")]);
    let agent = create_agent(model).build().unwrap();
    let outcome = Runnable::invoke(&agent, Agent::input(vec![Message::human("a")])).await.unwrap();
    assert_eq!(outcome.text(), "one");
    let outcomes = agent.batch(vec![Agent::input(vec![Message::human("b")]); 2], 1).await;
    let texts: Vec<_> = outcomes.into_iter().map(|outcome| outcome.unwrap().text()).collect();
    assert_eq!(texts, ["two", "three"]);
    let items: Vec<_> = StreamRunnable::stream(&agent, Agent::input(vec![Message::human("c")]))
        .await
        .unwrap()
        .collect()
        .await;
    let Some(Ok(StreamItem::Output(output))) = items.last() else { panic!("expected the output") };
    assert_eq!(AgentOutcome::from(output.clone()).text(), "four");
}

#[tokio::test]
async fn with_config_binds_a_thread() {
    let model = fake(vec![says("first"), says("second")]);
    let agent =
        create_agent(model.clone()).checkpointer(Arc::new(InMemorySaver::new())).build().unwrap();
    let bound = agent.with_config(RunConfig::thread("t").unwrap());
    let _ = bound.invoke(Agent::input(vec![Message::human("a")])).await.unwrap();
    let outcome = bound.invoke(Agent::input(vec![Message::human("b")])).await.unwrap();
    assert_eq!(outcome.text(), "second");
    assert_eq!(outcome.messages().len(), 4);
}

/// A model that always fails, with a provider name.
fn failing(provider: &'static str, error: fn() -> Error) -> Arc<dyn ChatModel> {
    struct Failing(&'static str, fn() -> Error);
    #[async_trait::async_trait]
    impl ChatModel for Failing {
        fn provider(&self) -> &str {
            self.0
        }
        fn model_name(&self) -> &str {
            "failing"
        }
        async fn generate(&self, _: &ChatRequest) -> Result<AiMessage> {
            Err((self.1)())
        }
    }
    Arc::new(Failing(provider, error))
}

#[tokio::test]
async fn model_fallback_tries_the_next_models_like_python() {
    let fallback = fake(vec![says("from the fallback")]);
    let cached = wrap_model_call(|mut request, next| {
        Box::pin(async move {
            let mut block = ContentBlock::text("system");
            if let ContentBlock::Text { extras, .. } = &mut block {
                extras.insert("cache_control".into(), json!({"type": "ephemeral"}));
            }
            request = request.with_system_message(Some(Message::system_blocks(vec![block])));
            next.run(request).await
        })
    });
    let middleware = ModelFallback::of([
        failing("anthropic", || Error::Timeout(std::time::Duration::from_secs(1))),
        fallback.clone() as Arc<dyn ChatModel>,
    ])
    .unwrap();
    let primary = failing("openai", || Error::Timeout(std::time::Duration::from_secs(1)));
    let agent = create_agent(primary).middleware(cached).middleware(middleware).build().unwrap();
    let outcome = agent.run("hi").await.unwrap();
    assert_eq!(outcome.text(), "from the fallback");
    // The fallback is not Anthropic's: the cache marker was removed.
    let sent = serde_json::to_value(&fallback.requests()[0].messages[0]).unwrap();
    assert!(!sent.to_string().contains("cache_control"), "{sent}");

    // An error that should not fall back is returned at once.
    let unused = fake(vec![says("unused")]);
    let middleware = ModelFallback::of([unused.clone() as Arc<dyn ChatModel>])
        .unwrap()
        .fallback_on(|error| matches!(error, Error::Timeout(_)));
    let primary = failing("openai", || Error::InvalidInput("bad".into()));
    let agent = create_agent(primary).middleware(middleware).build().unwrap();
    assert!(matches!(agent.run("hi").await.unwrap_err(), Error::InvalidInput(_)));
    assert!(unused.requests().is_empty());

    // Names go through `init_chat_model`.
    assert!(ModelFallback::of(["no-such-provider:model"]).is_err());
    assert!(ModelFallback::of(Vec::<FallbackModel>::new()).is_err());
}

#[tokio::test]
async fn the_tool_call_limit_counts_attempted_calls_like_python() {
    let runs = Arc::new(AtomicUsize::new(0));
    let limit = ToolCallLimit { per_run: Some(1), per_thread: Some(5), ..Default::default() };
    let model = fake(vec![
        calls(&[("1", "count", 1), ("2", "count", 2)]),
        calls(&[("3", "count", 3)]),
        says("done"),
        calls(&[("4", "count", 4)]),
        says("done again"),
    ]);
    let agent = create_agent(model)
        .tool(counting("count", &runs))
        .middleware(limit)
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    assert_eq!(runs.load(Ordering::SeqCst), 1);
    // The private counts: blocked calls count for the run, not the thread.
    assert!(!outcome.state.data.contains_key(THREAD_COUNT_KEY));
    let state = agent.graph().get_state(&thread).await.unwrap().unwrap();
    assert_eq!(state.state.data[THREAD_COUNT_KEY], json!({"__all__": 1}));
    // The run's count is Python's `UntrackedValue`: used during the run, never
    // saved.
    assert!(!state.state.data.contains_key(RUN_COUNT_KEY));
    // A new run starts its count again.
    let outcome = agent.invoke(vec![Message::human("again")], &thread).await.unwrap();
    assert_eq!((outcome.text().as_str(), runs.load(Ordering::SeqCst)), ("done again", 2));
    let state = agent.graph().get_state(&thread).await.unwrap().unwrap();
    assert_eq!(state.state.data[THREAD_COUNT_KEY], json!({"__all__": 2}));
    assert!(!state.state.data.contains_key(RUN_COUNT_KEY));
}

#[tokio::test]
async fn tools_see_the_config_and_execution_info_and_configs_merge() {
    // LangChain's `runtime.config` and `runtime.execution_info`.
    let seen = Arc::new(Mutex::new(None));
    let sink = Arc::clone(&seen);
    let probe = FnAgentTool::new("probe", "Looks.", move |_: Ask, runtime: ToolRuntime| {
        *sink.lock().unwrap() = Some((runtime.config(), runtime.execution_info()));
        async { Ok("seen".to_owned()) }
    })
    .unwrap();
    let model = fake(vec![calls(&[("1", "probe", 1)]), says("done")]);
    let agent = create_agent(model)
        .agent_tool(Arc::new(probe))
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    // `with_config` merges, as Python's `RunnableBinding.with_config` does
    // with `merge_configs`: the tags bound first come first.
    let bound = agent
        .with_config(RunConfig::thread("t").unwrap().with_tags(["b"]).with_metadata("k", 1))
        .with_config(RunConfig::default().with_tags(["a"]).with_run_id("run-7"));
    assert_eq!(bound.config().tags(), ["b", "a"]);
    assert_eq!(bound.config().thread_id(), Some("t"));
    let _ = bound.invoke(Agent::input(vec![Message::human("go")])).await.unwrap();
    let (config, info) = seen.lock().unwrap().clone().unwrap();
    assert_eq!(config.tags, ["b", "a"]);
    assert_eq!(config.metadata["k"], 1);
    assert_eq!(config.metadata["langgraph_node"], "tools");
    assert_eq!(config.configurable["thread_id"], "t");
    assert_eq!((info.thread_id.as_deref(), info.run_id.as_deref()), (Some("t"), Some("run-7")));
    assert_eq!(info.node_attempt, 1);
}

#[tokio::test]
async fn middleware_that_wraps_tool_calls_gets_a_tools_node_without_tools() {
    // Python's `create_agent` makes a `ToolNode` when middleware defines
    // `wrap_tool_call`, even without tools: the middleware may run tools it
    // adds itself.
    let wrapper = wrap_tool_call(|request, _next| {
        Box::pin(async move { Ok(ToolOutput::from(format!("handled {}", request.call.name))) })
    });
    let model = fake(vec![calls(&[("1", "dynamic", 1)]), says("done")]);
    let agent = create_agent(model).middleware(wrapper).build().unwrap();
    // The agent has a `tools` step.
    let probe = wrap_tool_call(|request, next| Box::pin(next.run(request)));
    let steps = create_agent(fake(vec![])).middleware(probe).interrupt_before(["tools"]).build();
    assert!(steps.is_ok());
    let outcome = agent.run("go").await.unwrap();
    assert_eq!(outcome.text(), "done");
    assert_eq!(tool_results(&outcome), [("dynamic".into(), "handled dynamic".into())]);
}

#[tokio::test]
async fn a_jump_to_the_end_from_after_agent_goes_to_the_exit_node() {
    // Python's `end_destination=exit_node`: the first `after_agent` to run.
    // It runs again and, as its edge reads only its own fresh write
    // (`local_read(fresh=True)`), then goes to the end.
    let runs = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&runs);
    let hook = after_agent(move |_, _| {
        let first = counter.fetch_add(1, Ordering::SeqCst) == 0;
        async move { Ok(Hook { jump: first.then_some(Jump::End), ..Hook::default() }) }
    })
    .with_can_jump_to([Jump::End]);
    let agent = create_agent(fake(vec![says("hi")])).middleware(hook).build().unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert_eq!(outcome.finish, Finish::Completed);
    assert_eq!(runs.load(Ordering::SeqCst), 2);
}

#[test]
fn the_loop_exit_may_declare_tools_with_structured_tools_only() {
    // With structured-output tools, the last `after_model` edge is Python's
    // `model_to_model`, not a middleware edge: the graph compiles.
    let hook = after_model(|_, _| async { Ok(Hook::default()) }).with_can_jump_to([Jump::Tools]);
    let schema = OutputSchema::of::<Ask>("ask").unwrap();
    let built = create_agent(fake(vec![]))
        .middleware(hook)
        .response_format(ToolStrategy::new(schema))
        .build();
    assert!(built.is_ok());
}

#[tokio::test]
async fn a_jump_written_by_wrap_model_call_is_followed_and_then_cleared() {
    // Python's `Command(update={"jump_to": "end"})` from `wrap_model_call`:
    // the edge after the model reads it; the next run does not see it.
    let wrapper = wrap_model_call(|request, next| {
        Box::pin(async move {
            let reply = next.run(request).await?;
            // Only while the reply has calls.
            let jump = if reply.tool_calls().next().is_some() { "end" } else { "" };
            let update = AgentUpdate::default().set("jump_to", jump)?;
            Ok(ExtendedModelResponse::new(reply, update))
        })
    });
    let runs = Arc::new(AtomicUsize::new(0));
    let model = fake(vec![calls(&[("1", "count", 1)]), says("done")]);
    let agent = create_agent(model.clone())
        .tool(counting("count", &runs))
        .middleware(wrapper)
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    assert_eq!(runs.load(Ordering::SeqCst), 0);
    assert_eq!(outcome.finish, Finish::Stopped);
    // Not part of the output, and gone for the next run, as Python's
    // `EphemeralValue` is cleared when the input is applied.
    assert!(!outcome.state.data.contains_key("jump_to"));
    let outcome = agent.invoke(vec![Message::human("again")], &thread).await.unwrap();
    assert_eq!((outcome.finish, outcome.text().as_str()), (Finish::Completed, "done"));
}

#[test]
fn duplicate_middleware_is_refused_with_pythons_text() {
    let first = before_model(|_, _| async { Ok(Hook::default()) });
    let second = before_model(|_, _| async { Ok(Hook::default()) });
    let error = create_agent(fake(vec![])).middleware(first).middleware(second).build();
    assert_eq!(
        error.err().unwrap().to_string(),
        "configuration error: Please remove duplicate middleware instances."
    );
}

#[tokio::test]
async fn tools_keep_pythons_order() {
    // Python's `available_tools = middleware_tools + regular_tools`, in the
    // order given: bound to the model in that order and listed so in the
    // unknown-tool error.
    let runs = Arc::new(AtomicUsize::new(0));
    let with_tool =
        before_model(|_, _| async { Ok(Hook::default()) }).with_tool(counting("zeta", &runs));
    let model = fake(vec![calls(&[("1", "nope", 1)]), says("done")]);
    let agent = create_agent(model.clone())
        .tool(counting("beta", &runs))
        .tool(counting("alpha", &runs))
        .middleware(with_tool)
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    let names: Vec<String> = model.requests()[0].tools.iter().map(|t| t.name.clone()).collect();
    assert_eq!(names, ["zeta", "beta", "alpha"]);
    assert_eq!(
        tool_results(&outcome)[0].1,
        "Error: nope is not a valid tool, try one of [zeta, beta, alpha]."
    );
}

#[tokio::test]
async fn a_hook_edge_follows_only_its_own_jump() {
    // Python's `local_read(fresh=True)`: after an `after_model` jump back to
    // the model, a `before_model` hook that returns nothing does not see that
    // jump again, so the hooks after it still run.
    let jumped = Arc::new(AtomicUsize::new(0));
    let flag = Arc::clone(&jumped);
    let again = after_model(move |_, _| {
        let flag = Arc::clone(&flag);
        async move {
            if flag.fetch_add(1, Ordering::SeqCst) == 0 {
                return Ok(Hook { jump: Some(Jump::Model), ..Hook::default() });
            }
            Ok(Hook::default())
        }
    })
    .with_can_jump_to([Jump::Model])
    .with_name("Again");
    let quiet = before_model(|_, _| async { Ok(Hook::default()) }).with_name("Quiet");
    let later_runs = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&later_runs);
    let later = before_model(move |_, _| {
        let counter = Arc::clone(&counter);
        async move {
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(Hook::default())
        }
    })
    .with_name("Later");
    let model = fake(vec![says("first"), says("second")]);
    let agent = create_agent(model.clone())
        .middleware(quiet)
        .middleware(later)
        .middleware(again)
        .build()
        .unwrap();
    let outcome = agent.run("hi").await.unwrap();
    assert_eq!((outcome.finish, outcome.text().as_str()), (Finish::Completed, "second"));
    assert_eq!(model.requests().len(), 2);
    assert_eq!(later_runs.load(Ordering::SeqCst), 2);
}

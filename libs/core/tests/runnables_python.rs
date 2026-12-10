//! The runnables that mirror LangChain's: passthrough, assign, pick, branch,
//! router, lambda, fallbacks, retry, generator, listeners, and bind.
#![allow(clippy::unwrap_used)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use langchain_core::language_models::{ChatRequest, ModelRunnable};
use langchain_core::messages::{AiMessage, Message};
use langchain_core::runnables::{
    BoxRunnable, Dict, ParallelMap, RouterInput, RouterRunnable, Runnable, RunnableBranch,
    RunnableExt, RunnableGenerator, RunnableLambda, RunnablePassthrough, RunnablePick,
    RunnableRetry, RunnableSequence, StreamRunnable, runnable_fn,
};
use langchain_core::testing::FakeChatModel;
use langchain_core::{Error, Result};
use serde_json::{Value, json};

fn dict(value: Value) -> Dict {
    match value {
        Value::Object(map) => map,
        _ => Dict::new(),
    }
}

fn get(key: &'static str) -> impl Runnable<Input = Dict, Output = Value> {
    RunnableLambda::new(move |d: Dict| Ok(d.get(key).cloned().unwrap_or(Value::Null)))
}

#[tokio::test]
async fn passthrough_assign_and_pick() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = Arc::clone(&seen);
    let passthrough = RunnablePassthrough::with_func(move |x: &i32| log.lock().unwrap().push(*x));
    assert_eq!(passthrough.invoke(3).await.unwrap(), 3);
    assert_eq!(*seen.lock().unwrap(), [3]);
    let chunks: Vec<i32> = passthrough.stream(4).await.unwrap().try_collect().await.unwrap();
    assert_eq!(chunks, [4]);

    let double = RunnableLambda::new(|d: Dict| Ok(json!(d["num"].as_i64().unwrap_or(0) * 2)));
    let assign = RunnablePassthrough::assign(ParallelMap::new().step("mult", double));
    let out = assign.invoke(dict(json!({"num": 1, "mult": 0}))).await.unwrap();
    assert_eq!(Value::Object(out), json!({"num": 1, "mult": 2}));
    let chunks: Vec<Dict> = assign
        .stream(dict(json!({"num": 2, "mult": 0})))
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(chunks, [dict(json!({"num": 2})), dict(json!({"mult": 4}))]);

    let chain = RunnablePassthrough::<Dict>::new()
        .assign(ParallelMap::new().step("copy", get("a")))
        .pick(["copy", "missing"]);
    assert_eq!(chain.invoke(dict(json!({"a": 5}))).await.unwrap(), json!({"copy": 5}));
    assert_eq!(RunnablePick::new("x").invoke(Dict::new()).await.unwrap(), Value::Null);
    assert_eq!(RunnablePick::new(["x", "y"]).invoke(Dict::new()).await.unwrap(), Value::Null);
}

#[tokio::test]
async fn branch_and_router() {
    let branch = RunnableBranch::new(
        RunnableLambda::new(|x: i64| Ok(x > 10)),
        RunnableLambda::new(|x: i64| Ok(format!("big {x}"))),
        RunnableLambda::new(|x: i64| Ok(format!("other {x}"))),
    )
    .branch(
        RunnableLambda::new(|x: i64| Ok(x < 0)),
        RunnableLambda::new(|x: i64| Ok(format!("neg {x}"))),
    );
    assert_eq!(branch.invoke(11).await.unwrap(), "big 11");
    assert_eq!(branch.invoke(-1).await.unwrap(), "neg -1");
    assert_eq!(branch.invoke(5).await.unwrap(), "other 5");
    let results = branch.batch(vec![20, -2, 0], 2).await;
    assert_eq!(
        results.into_iter().map(Result::unwrap).collect::<Vec<_>>(),
        ["big 20", "neg -2", "other 0"]
    );

    let router = RouterRunnable::new()
        .route("add", RunnableLambda::new(|x: i64| Ok(x + 1)))
        .route("square", RunnableLambda::new(|x: i64| Ok(x * x)));
    assert_eq!(router.invoke(RouterInput { key: "square".into(), input: 3 }).await.unwrap(), 9);
    let error = router.invoke(RouterInput { key: "nope".into(), input: 3 }).await.unwrap_err();
    assert_eq!(error.to_string(), "invalid input: No runnable associated with key 'nope'");
}

#[tokio::test]
async fn fallbacks_follow_python() {
    let fail = |message: &'static str| {
        RunnableLambda::new(move |_: i32| -> Result<i32> {
            Err(Error::InvalidInput(message.into()))
        })
    };
    let chain = fail("first").with_fallbacks(vec![
        BoxRunnable::new(fail("second")),
        BoxRunnable::new(RunnableLambda::new(|x: i32| Ok(x + 1))),
    ]);
    assert_eq!(chain.invoke(1).await.unwrap(), 2);
    let all_fail = fail("first").with_fallbacks(vec![BoxRunnable::new(fail("second"))]);
    assert_eq!(all_fail.invoke(1).await.unwrap_err().to_string(), "invalid input: first");
    let filtered = fail("first")
        .with_fallbacks(vec![BoxRunnable::new(RunnableLambda::new(|x: i32| Ok(x)))])
        .with_exceptions_to_handle(|e| matches!(e, Error::Timeout(_)));
    assert!(filtered.invoke(1).await.is_err());
}

#[tokio::test(start_paused = true)]
async fn retry_follows_python() {
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let flaky = RunnableLambda::new(move |x: i32| {
        if counter.fetch_add(1, Ordering::SeqCst) < 2 {
            Err(Error::InvalidInput("not yet".into()))
        } else {
            Ok(x)
        }
    });
    let started = tokio::time::Instant::now();
    assert_eq!(RunnableRetry::new(flaky).invoke(7).await.unwrap(), 7);
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    // Waits of 1..2 s and 2..3 s, as tenacity's wait_exponential_jitter.
    let waited = started.elapsed();
    assert!(waited >= Duration::from_secs(3) && waited < Duration::from_secs(5), "{waited:?}");

    calls.store(0, Ordering::SeqCst);
    let counter = Arc::clone(&calls);
    let always = RunnableLambda::new(move |_: i32| -> Result<i32> {
        counter.fetch_add(1, Ordering::SeqCst);
        Err(Error::InvalidInput("no".into()))
    });
    let retry =
        RunnableRetry::new(always).with_stop_after_attempt(2).with_wait_exponential_jitter(false);
    assert!(retry.invoke(1).await.is_err());
    assert_eq!(calls.load(Ordering::SeqCst), 2);

    // `with_retry()` is Python's: every error, three attempts, and a
    // provider's `Retry-After` is ignored.
    calls.store(0, Ordering::SeqCst);
    let counter = Arc::clone(&calls);
    let limited = RunnableLambda::new(move |_: i32| -> Result<i32> {
        counter.fetch_add(1, Ordering::SeqCst);
        Err(Error::Provider {
            provider: "p".into(),
            status: Some(429),
            message: String::new(),
            retryable: false,
            retry_after: Some(Duration::from_secs(3600)),
        })
    });
    let started = tokio::time::Instant::now();
    assert!(limited.with_retry().invoke(1).await.is_err());
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    assert!(started.elapsed() < Duration::from_secs(5));
}

#[tokio::test]
async fn generator_streams_and_adds_up() {
    let shout = RunnableGenerator::new(|input: BoxStream<'static, String>| {
        input
            .flat_map(|text| {
                futures::stream::iter(
                    text.split(' ').map(|w| Ok(w.to_uppercase())).collect::<Vec<_>>(),
                )
            })
            .boxed()
    });
    let chunks: Vec<String> =
        shout.stream("a b c".into()).await.unwrap().try_collect().await.unwrap();
    assert_eq!(chunks, ["A", "B", "C"]);
    assert_eq!(shout.invoke("a b c".into()).await.unwrap(), "ABC");
    let dicts = RunnableGenerator::new(|_: BoxStream<'static, ()>| {
        futures::stream::iter([
            Ok(json!({"a": "x", "n": 1})),
            Ok(json!({"a": "y", "n": 2, "b": null})),
        ])
        .boxed()
    });
    assert_eq!(dicts.invoke(()).await.unwrap(), json!({"a": "xy", "n": 3, "b": null}));
}

#[tokio::test]
async fn listeners_and_sequences() {
    let events = Arc::new(Mutex::new(Vec::new()));
    let (start, end, error) = (Arc::clone(&events), Arc::clone(&events), Arc::clone(&events));
    let step = runnable_fn(|x: i32| async move {
        if x < 0 { Err(Error::InvalidInput("neg".into())) } else { Ok(x * 2) }
    })
    .with_listeners()
    .on_start(move |x| start.lock().unwrap().push(format!("start {x}")))
    .on_end(move |x| end.lock().unwrap().push(format!("end {x}")))
    .on_error(move |e| error.lock().unwrap().push(format!("error {e}")));
    let chain: RunnableSequence<_, _> = step.pipe(RunnableLambda::new(|x: i32| Ok(x + 1)));
    assert_eq!(chain.invoke(2).await.unwrap(), 5);
    assert!(chain.invoke(-1).await.is_err());
    assert_eq!(
        *events.lock().unwrap(),
        ["start 2", "end 4", "start -1", "error invalid input: neg"]
    );
}

#[tokio::test]
async fn bind_sends_settings_with_every_call() {
    let model = Arc::new(FakeChatModel::new([Ok(AiMessage::new("hi"))]));
    let bound =
        ChatRequest { stop: vec!["\n".into()], temperature: Some(0.0), ..ChatRequest::default() };
    let runnable = ModelRunnable::new(model.clone()).bind(bound);
    runnable.invoke(vec![Message::human("hello")]).await.unwrap();
    let request = &model.requests()[0];
    assert_eq!(request.stop, ["\n"]);
    assert_eq!(request.temperature, Some(0.0));
    assert_eq!(request.messages, [Message::human("hello")]);
}

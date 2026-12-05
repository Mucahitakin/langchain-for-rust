//! Running scripts written by a model, with the Boa JavaScript engine.
//!
//! A script runs on a thread of its own. It has no file system, network,
//! clock, or randomness: the only way out is `task`, which asks the host to
//! run a subagent. Calls made before the script waits are collected and run
//! together, so `Promise.all` gives parallel subagents.
//!
//! Limits: script size, number of `task` calls, loop iterations per function
//! call, recursion depth, and total time. Boa cannot limit memory, and code in
//! a callback of a built-in (such as `map`) cannot be stopped from outside, so
//! a hostile script may keep its thread busy until the loop and recursion
//! limits stop it, even after the host has given up on it.

use std::cell::RefCell;
use std::future::Future;
use std::pin::pin;
use std::sync::mpsc;
use std::task::{Context as Poll, Poll as State, Waker};
use std::time::{Duration, Instant};

use boa_engine::builtins::promise::{PromiseState, ResolvingFunctions};
use boa_engine::native_function::NativeFunction;
use boa_engine::object::builtins::JsPromise;
use boa_engine::property::PropertyDescriptor;
use boa_engine::{Context, JsError, JsNativeError, JsResult, JsString, JsValue, Script, Source};
use tokio::sync::mpsc::UnboundedSender;

/// Limits of one script.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    pub timeout: Duration,
    pub max_source_bytes: usize,
    pub max_calls: usize,
    pub loop_iterations: u64,
    pub recursion: usize,
    pub max_result_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(600),
            max_source_bytes: 32 * 1024,
            max_calls: 64,
            loop_iterations: 100_000,
            recursion: 128,
            max_result_bytes: 100_000,
        }
    }
}

/// A subagent the script wants, numbered in the order of the calls.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Call {
    pub index: usize,
    pub agent: String,
    pub description: String,
}

/// Sent by the script thread.
#[derive(Debug)]
pub(crate) enum Event {
    /// Calls to run before the script can go on; answer with one reply each.
    Calls(Vec<Call>),
    /// The value the script returned, as text, or why it failed.
    Done(Result<String, String>),
}

/// Answer to a [`Call`]: the subagent's answer, or an error the script can catch.
pub(crate) type Reply = (usize, Result<String, String>);

struct Host {
    queued: RefCell<Vec<(Call, ResolvingFunctions)>>,
    calls: RefCell<usize>,
    max_calls: usize,
}

/// Starts a script on its own thread.
pub(crate) fn start(
    code: String,
    limits: Limits,
    events: UnboundedSender<Event>,
    replies: mpsc::Receiver<Vec<Reply>>,
) -> std::io::Result<()> {
    std::thread::Builder::new()
        .name("deepagents-js".into())
        // Deep recursion in the engine needs room before its own limit trips.
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            let result = run(&code, limits, &events, &replies);
            let _ = events.send(Event::Done(result));
        })
        .map(drop)
}

fn run(
    code: &str,
    limits: Limits,
    events: &UnboundedSender<Event>,
    replies: &mpsc::Receiver<Vec<Reply>>,
) -> Result<String, String> {
    if code.len() > limits.max_source_bytes {
        return Err(format!("the script is longer than {} bytes", limits.max_source_bytes));
    }
    let deadline = Instant::now() + limits.timeout;
    let context = &mut Context::default();
    prepare(context, limits).map_err(|e| e.to_string())?;

    // Inside an async function, so the script can use `await` and `return`.
    let source = format!("(async () => {{\n{code}\n}})()");
    let script =
        Script::parse(Source::from_bytes(&source), None, context).map_err(|e| e.to_string())?;
    let value = evaluate(&script, context, deadline)?;
    let promise = value
        .as_object()
        .and_then(|object| JsPromise::from_object(object).ok())
        .ok_or("the script did not start")?;

    loop {
        context.run_jobs().map_err(|e| e.to_string())?;
        match promise.state() {
            PromiseState::Fulfilled(value) => return result(&value, context, limits),
            PromiseState::Rejected(reason) => {
                return Err(JsError::from_opaque(reason).to_string());
            }
            PromiseState::Pending => {}
        }
        if Instant::now() > deadline {
            return Err("the script ran out of time".into());
        }
        let queued = host(context)?.queued.take();
        if queued.is_empty() {
            return Err("the script waits for something that never finishes".into());
        }
        let calls = queued.iter().map(|(call, _)| call.clone()).collect();
        events.send(Event::Calls(calls)).map_err(|_| "the host stopped".to_owned())?;
        let answers = replies
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .map_err(|_| "the script ran out of time".to_owned())?;
        for (call, resolvers) in queued {
            let answer = answers.iter().find(|(index, _)| *index == call.index);
            let (function, value) = match answer {
                Some((_, Ok(text))) => {
                    (&resolvers.resolve, JsValue::from(JsString::from(text.as_str())))
                }
                Some((_, Err(error))) => {
                    let error = JsNativeError::error().with_message(error.clone());
                    (&resolvers.reject, JsValue::from(error.into_opaque(context)))
                }
                None => return Err("a subagent call got no answer".into()),
            };
            function.call(&JsValue::undefined(), &[value], context).map_err(|e| e.to_string())?;
        }
    }
}

/// Runs the first part of the script, checking the time now and then.
fn evaluate(script: &Script, context: &mut Context, deadline: Instant) -> Result<JsValue, String> {
    let mut run = pin!(script.evaluate_async_with_budget(context, 10_000));
    let mut poll = Poll::from_waker(Waker::noop());
    loop {
        if let State::Ready(result) = run.as_mut().poll(&mut poll) {
            return result.map_err(|e| e.to_string());
        }
        if Instant::now() > deadline {
            return Err("the script ran out of time".into());
        }
    }
}

/// Sets limits, removes what would make a rerun differ, and adds `task`.
fn prepare(context: &mut Context, limits: Limits) -> JsResult<()> {
    let runtime = context.runtime_limits_mut();
    runtime.set_loop_iteration_limit(limits.loop_iterations);
    runtime.set_recursion_limit(limits.recursion);

    // A script runs again after an interrupt and must ask for the same calls.
    let global = context.global_object();
    global.delete_property_or_throw(JsString::from("Date"), context)?;
    let math = global.get(JsString::from("Math"), context)?;
    if let Some(math) = math.as_object() {
        math.delete_property_or_throw(JsString::from("random"), context)?;
    }

    context.insert_data(Host {
        queued: RefCell::default(),
        calls: RefCell::new(0),
        max_calls: limits.max_calls,
    });
    context.register_global_callable(
        JsString::from("task"),
        2,
        NativeFunction::from_fn_ptr(task),
    )?;
    // `task` must not be replaced by the script.
    let task = global.get(JsString::from("task"), context)?;
    global.define_property_or_throw(
        JsString::from("task"),
        PropertyDescriptor::builder()
            .value(task)
            .writable(false)
            .enumerable(false)
            .configurable(false)
            .build(),
        context,
    )?;
    Ok(())
}

fn host(context: &Context) -> Result<&Host, String> {
    context.get_data::<Host>().ok_or_else(|| "the script lost its host".to_owned())
}

/// `task(subagent_type, description)`: a promise of the subagent's answer.
fn task(_: &JsValue, args: &[JsValue], context: &mut Context) -> JsResult<JsValue> {
    let text = |index: usize, what: &str| -> JsResult<String> {
        match args.get(index).and_then(JsValue::as_string) {
            Some(text) => Ok(text.to_std_string_escaped()),
            None => {
                Err(JsNativeError::typ().with_message(format!("{what} must be a string")).into())
            }
        }
    };
    let agent = text(0, "the subagent type")?;
    let description = text(1, "the description")?;
    let (promise, resolvers) = JsPromise::new_pending(context);
    let host = context
        .get_data::<Host>()
        .ok_or_else(|| JsNativeError::error().with_message("the script lost its host"))?;
    let index = *host.calls.borrow();
    if index >= host.max_calls {
        let message = format!("a script may start at most {} subagents", host.max_calls);
        return Err(JsNativeError::range().with_message(message).into());
    }
    *host.calls.borrow_mut() += 1;
    host.queued.borrow_mut().push((Call { index, agent, description }, resolvers));
    Ok(promise.into())
}

/// The returned value as text: strings as they are, everything else as JSON.
fn result(value: &JsValue, context: &mut Context, limits: Limits) -> Result<String, String> {
    let mut text = match value.as_string() {
        Some(text) => text.to_std_string_escaped(),
        None => match value.to_json(context).map_err(|e| e.to_string())? {
            Some(json) => json.to_string(),
            None => String::new(),
        },
    };
    if text.len() > limits.max_result_bytes {
        let mut end = limits.max_result_bytes;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
        text.push_str("\n[cut: the result was too long]");
    }
    Ok(text)
}

//! The REPL of a slot, Python's `_ThreadREPL` over `quickjs_rs`'s `Context`:
//! one QuickJS context (a wasm instance, see [`super::wasm`]) on a thread
//! of its own, which keeps its globals from one evaluation to the next and
//! can be saved to bytes and restored, also in another process.

use std::collections::{HashMap, HashSet};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde_json::{Value as Json, json};
use tokio::sync::mpsc::UnboundedSender;

use super::wasm::{
    self, Cx, Fault, HOST_CALL_ERROR, NULL_HANDLE, STATUS_BAD_INPUT, STATUS_JS_ERROR, STATUS_OK,
    TOP_LEVEL_CONST_TO_VAR, Vm, call, free, read, read_i32, read_u64, take_result,
};
use super::{FS_HOST_FUNCTION, TOOLS_CALL, TOOLS_HAS, TOOLS_NAMES};

/// Python's `_TOP_LEVEL_RETURN_HINT`.
const TOP_LEVEL_RETURN_HINT: &str = " Code runs at the top level, not in a function: remove \
     `return` and end with the expression whose value you want.";
/// Python's `_fs_shim.js`.
const FS_SHIM: &str = include_str!("fs_shim.js");
/// What JavaScript sees of a failed host function.
const HOST_ERROR_MESSAGE: &str = "Host function failed";
/// `_MAX_MARSHAL_DEPTH`.
const MAX_DEPTH: usize = 128;
const DEPTH_EXCEEDED: &str =
    "recursion limit of 128 exceeded while marshaling (cycle or deeply nested structure)";
const MAX_SAFE_INT: f64 = 9_007_199_254_740_992.0;
/// `Runtime`'s default `stack_limit`, which `langchain_quickjs` keeps.
const STACK_LIMIT: usize = 1024 * 1024;
/// `DeadlockError` of the drive loop.
const DEADLOCK: &str = "eval_async's top-level promise is pending but no async host calls are \
     in flight. Did you forget to register a function as async (is_async=True)? Or is a JS \
     Promise missing its resolver?";

/// What one evaluation produced, Python's `EvalOutcome`.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Outcome {
    pub stdout: String,
    pub stdout_truncated_chars: usize,
    pub result: Option<String>,
    pub result_kind: Option<String>,
    pub error_type: Option<String>,
    pub error_message: String,
    pub error_stack: Option<String>,
    /// An exception Python's `_aeval_async` does not catch, which fails the
    /// tool call.
    pub raised: Option<String>,
    /// The saved state could not be restored, Python's
    /// `_SnapshotRestoreError`: the code did not run.
    pub restore_failed: bool,
}

impl Outcome {
    pub(crate) fn error(error_type: &str, message: impl Into<String>) -> Self {
        Self {
            error_type: Some(error_type.into()),
            error_message: message.into(),
            ..Self::default()
        }
    }
}

/// Work for the host while code waits.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum HostCall {
    /// `tools.<name>(input)`, after the budget was counted.
    Tool { name: String, input: Json },
    /// `task({...})`, with its dispatch ordinal.
    Task { payload: Json, ordinal: usize },
    /// An `fs` operation; always answered with `{value}` or `{error}`.
    Fs { op: String, args: Json },
}

/// Why a host function failed. JavaScript sees `HostError: Host function
/// failed`; uncaught, the evaluation reports the failure itself, as Python
/// re-raises the original exception.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Failure {
    /// `PTCCallBudgetExceededError`.
    Budget { limit: usize, function: String },
    /// `_TaskBridgeError` of an exception of this type.
    Bridge { error_type: String, message: String },
    /// `ConcurrentEvalError`.
    Concurrent(String),
    /// `MarshalError`: the result could not be given to JavaScript.
    Marshal(String),
    /// Any other exception, which ends the tool call.
    Other(String),
}

/// Sent by the thread.
#[derive(Debug)]
pub(crate) enum Event {
    Host { id: u64, call: HostCall },
    Done(Outcome),
}

/// The host's answer to a call.
pub(crate) type Reply = (u64, Result<Json, Failure>);

/// What an evaluation may use.
#[derive(Debug, Clone, Default)]
pub(crate) struct Bindings {
    /// Whether `ptc` is configured; only then is `globalThis.tools` made.
    pub ptc: bool,
    /// `tools.*` by camel-case name, and whether each is listed.
    pub tools: Vec<(String, bool)>,
    /// A tool's own name for its camel-case name.
    pub aliases: HashMap<String, String>,
    pub fs: bool,
    pub max_ptc_calls: Option<usize>,
}

/// One evaluation.
pub(crate) struct Job {
    pub code: String,
    pub timeout: Option<Duration>,
    pub bindings: Bindings,
    /// Saved state to restore first, once per context.
    pub restore: Option<std::sync::Arc<Vec<u8>>>,
    /// Close the context afterwards: the next evaluation starts afresh.
    pub close_after: bool,
    pub events: UnboundedSender<Event>,
    pub replies: mpsc::Receiver<Reply>,
}

/// Sent to the thread.
pub(crate) enum Command {
    Eval(Job),
    /// Python's `close_context(keep_snapshot=...)`: closes the context
    /// unless it is still the state `keep` holds.
    Close {
        keep: Option<std::sync::Arc<Vec<u8>>>,
    },
    /// Python's `create_snapshot`: the context as bytes, or `None` if there
    /// is none or no evaluation changed it since the last snapshot.
    Snapshot(tokio::sync::oneshot::Sender<Result<Option<Vec<u8>>, String>>),
}

/// Settings of a context.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Settings {
    pub capture_console: bool,
    pub max_stdout_chars: usize,
    /// Python's `memory_limit` of the QuickJS runtime.
    pub memory_limit: Option<usize>,
    /// Python's `subagents_enabled`: `task` is defined.
    pub subagents: bool,
}

/// Python's `_ConsoleBuffer`.
#[derive(Default)]
struct Console {
    max_chars: usize,
    stdout: String,
    dropped: usize,
}

impl Console {
    fn append(&mut self, line: &str) {
        let chunk = if self.stdout.is_empty() { line.to_owned() } else { format!("\n{line}") };
        let used = self.stdout.chars().count();
        let remaining = self.max_chars.saturating_sub(used);
        let length = chunk.chars().count();
        if remaining == 0 {
            self.dropped += length;
            return;
        }
        let kept: String = chunk.chars().take(remaining).collect();
        self.dropped += length - kept.chars().count();
        self.stdout.push_str(&kept);
    }

    fn drain(&mut self) -> (String, usize) {
        (std::mem::take(&mut self.stdout), std::mem::take(&mut self.dropped))
    }
}

/// A host call made by code, not yet given to the host.
enum Queued {
    Call(HostCall),
    Fail(Failure),
}

/// The host side of a context, kept in its store.
#[derive(Default)]
pub(crate) struct Host {
    console: Console,
    capture_console: bool,
    subagents: bool,
    bindings: Bindings,
    /// Python's `Runtime._deadline`, which the interrupt handler reads.
    deadline: Option<Instant>,
    /// Python's `_ptc_state` is set: an evaluation runs.
    active: bool,
    remaining_calls: Option<usize>,
    task_dispatches: usize,
    in_sync_eval: bool,
    sync_hit_async: bool,
    queued: Vec<(u32, Queued)>,
    /// Python's `_last_host_exception`.
    last_failure: Option<Failure>,
}

impl Host {
    /// Python's interrupt handler: the deadline has passed.
    pub(crate) fn interrupted(&self) -> bool {
        self.deadline.is_some_and(|deadline| Instant::now() >= deadline)
    }
}

/// The `env.host_call` import, Python's `_Instance._host_call`: JavaScript
/// called a host function by name.
pub(crate) fn host_call(
    mut cx: Cx<'_>,
    name: i32,
    len: i32,
    _this: i32,
    argc: i32,
    argv: i32,
) -> i32 {
    match dispatch(&mut cx, name, len, argc, argv) {
        Ok(handle) => handle,
        Err(_) => HOST_CALL_ERROR,
    }
}

fn dispatch(cx: &mut Cx<'_>, name: i32, len: i32, argc: i32, argv: i32) -> wasm::Result<i32> {
    let name = String::from_utf8(read(cx, name, len)?)
        .map_err(|_| Fault::Engine("host function name is not UTF-8".into()))?;
    let mut args = Vec::new();
    if argc > 0 {
        let raw = read(cx, argv, argc.saturating_mul(4))?;
        for word in raw.as_chunks::<4>().0 {
            let handle = i32::from_le_bytes(*word);
            args.push(to_python(cx, handle, 0)?);
        }
    }
    let host = &cx.data().host;
    let is_async =
        name == TOOLS_CALL || name == FS_HOST_FUNCTION || (name == "task" && host.subagents);
    let is_sync = matches!(name.as_str(), TOOLS_NAMES | TOOLS_HAS)
        || (host.capture_console
            && matches!(name.as_str(), "__console_log" | "__console_warn" | "__console_error"));
    if is_async {
        if host.in_sync_eval {
            cx.data_mut().host.sync_hit_async = true;
            return Err(Fault::Engine("async host function in a sync eval".into()));
        }
        let work = async_call(&mut cx.data_mut().host, &name, args);
        let (promise, id) = new_deferred(cx)?;
        if promise == NULL_HANDLE {
            return Err(Fault::Engine("new_promise failed".into()));
        }
        cx.data_mut().host.queued.push((id, work));
        return Ok(promise);
    }
    if !is_sync {
        return Err(Fault::Engine(format!("unknown host function {name}")));
    }
    match sync_call(&mut cx.data_mut().host, &name, args) {
        Ok(value) => python_to_handle(cx, &value, 0),
        Err(failure) => {
            cx.data_mut().host.last_failure = Some(failure);
            Err(Fault::Engine(HOST_ERROR_MESSAGE.into()))
        }
    }
}

/// The synchronous host functions: `console.*`, `__tools_names`,
/// `__tools_has`.
fn sync_call(host: &mut Host, name: &str, args: Vec<Py>) -> Result<Json, Failure> {
    match name {
        TOOLS_NAMES => Ok(Json::Array(
            host.bindings
                .tools
                .iter()
                .filter(|(_, listed)| *listed)
                .map(|(name, _)| Json::String(name.clone()))
                .collect(),
        )),
        TOOLS_HAS => match args.first() {
            Some(Py::Str(name)) => Ok(Json::Bool(
                host.bindings.tools.iter().any(|(tool, _)| tool == name)
                    || host.bindings.aliases.contains_key(name),
            )),
            Some(Py::List(_) | Py::Dict(_)) => Err(Failure::Other("unhashable type".into())),
            Some(_) => Ok(Json::Bool(false)),
            None => {
                Err(Failure::Other("_has() missing 1 required positional argument: 'name'".into()))
            }
        },
        _ => {
            let line: Vec<String> = args.iter().map(|arg| arg.format(false)).collect();
            host.console.append(&line.join(" "));
            Ok(Json::Null)
        }
    }
}

/// Starts an async host function, as its Python coroutine does up to its
/// first `await`: checks, the call budget, and the input.
fn async_call(host: &mut Host, name: &str, args: Vec<Py>) -> Queued {
    let mut args = args.into_iter();
    match name {
        TOOLS_CALL => {
            let Some(Py::Str(tool)) = args.next() else {
                return Queued::Fail(Failure::Other("tool name must be a string".into()));
            };
            let camel = host.bindings.aliases.get(&tool).cloned().unwrap_or_else(|| tool.clone());
            if !host.bindings.tools.iter().any(|(name, _)| *name == camel) {
                return Queued::Fail(Failure::Bridge {
                    error_type: "TypeError".into(),
                    message: format!("tools.{tool} is no longer available"),
                });
            }
            if !host.active {
                return Queued::Fail(Failure::Concurrent(
                    "PTC bridge called outside active eval".into(),
                ));
            }
            if let Err(failure) = consume(host, format!("tools.{camel}")) {
                return Queued::Fail(failure);
            }
            Queued::Call(HostCall::Tool { name: camel, input: tool_input(args.next()) })
        }
        "task" => {
            if !host.active {
                return Queued::Fail(Failure::Concurrent(
                    "task bridge called outside active eval".into(),
                ));
            }
            let ordinal = host.task_dispatches;
            host.task_dispatches += 1;
            Queued::Call(HostCall::Task { payload: tool_input(args.next()), ordinal })
        }
        _ => {
            let (Some(Py::Str(op)), Some(raw)) = (args.next(), args.next()) else {
                return Queued::Fail(Failure::Other("fs call needs an op and arguments".into()));
            };
            if !host.active || !host.bindings.fs {
                return Queued::Fail(Failure::Concurrent("fs called outside active eval".into()));
            }
            let public = if op == "rmStat" { "fs.rm".to_owned() } else { format!("fs.{op}") };
            if let Err(failure) = consume(host, public) {
                return Queued::Fail(failure);
            }
            Queued::Call(HostCall::Fs { op, args: raw.to_json() })
        }
    }
}

/// `PTCState.consume_call_budget`.
fn consume(host: &mut Host, function: String) -> Result<(), Failure> {
    match host.remaining_calls {
        None => Ok(()),
        Some(0) => {
            Err(Failure::Budget { limit: host.bindings.max_ptc_calls.unwrap_or(0), function })
        }
        Some(left) => {
            host.remaining_calls = Some(left - 1);
            Ok(())
        }
    }
}

/// Python's `normalize_tool_input`.
fn tool_input(raw: Option<Py>) -> Json {
    match raw {
        None | Some(Py::None | Py::Undefined) => json!({}),
        Some(dict @ Py::Dict(_)) => dict.to_json(),
        Some(other) => json!({ "input": other.to_json() }),
    }
}

/// A context with what Python's `_ThreadREPL` keeps about it.
struct Context {
    vm: Vm,
    /// Python's `_tools_installed`.
    tools_installed: bool,
}

/// The REPL of a slot, Python's `_ThreadREPL`.
struct Repl {
    settings: Settings,
    context: Option<Context>,
    /// Python's `_snapshot`: the state the context is in, if a snapshot of
    /// it was taken and no evaluation ran since.
    snapshot: Option<Vec<u8>>,
    /// Python's `_snapshot_restored`.
    restored: bool,
}

/// Starts the thread of a slot.
pub(crate) fn spawn(settings: Settings) -> std::io::Result<mpsc::Sender<Command>> {
    let (sender, commands) = mpsc::channel::<Command>();
    std::thread::Builder::new().name("deepagents-code-interpreter".into()).spawn(move || {
        let mut repl = Repl { settings, context: None, snapshot: None, restored: false };
        while let Ok(command) = commands.recv() {
            match command {
                Command::Eval(job) => {
                    let events = job.events.clone();
                    let outcome = repl.eval(job);
                    let _ = events.send(Event::Done(outcome));
                }
                Command::Close { keep } => {
                    if keep.is_none() || keep.as_deref() != repl.snapshot.as_ref() {
                        repl.dispose();
                    }
                }
                Command::Snapshot(reply) => {
                    let _ = reply.send(repl.create_snapshot());
                }
            }
        }
    })?;
    Ok(sender)
}

impl Repl {
    fn dispose(&mut self) {
        self.snapshot = None;
        self.context = None;
    }

    /// Python's `_ensure_context`.
    fn ensure(&mut self, timeout: Option<Duration>) -> Result<&mut Context, Stop> {
        if self.context.is_none() {
            let host = Host {
                console: Console {
                    max_chars: self.settings.max_stdout_chars,
                    ..Console::default()
                },
                capture_console: self.settings.capture_console,
                subagents: self.settings.subagents,
                ..Host::default()
            };
            let vm = Vm::new(host, self.settings.memory_limit, STACK_LIMIT).map_err(raised)?;
            let mut context = Context { vm, tools_installed: false };
            self.restored = false;
            install(&mut context, self.settings, timeout)?;
            self.context = Some(context);
        }
        self.context.as_mut().ok_or_else(|| raised(Fault::Engine("no context".into())))
    }

    /// Python's `_acreate_snapshot`.
    fn create_snapshot(&mut self) -> Result<Option<Vec<u8>>, String> {
        let Some(context) = self.context.as_mut() else { return Ok(None) };
        if self.snapshot.is_some() {
            return Ok(None);
        }
        let payload = context.vm.snapshot().map_err(|e| e.to_string())?;
        self.snapshot = Some(payload.clone());
        self.restored = true;
        Ok(Some(payload))
    }

    /// Python's `_aeval_async`, after a restore if there is saved state.
    fn eval(&mut self, job: Job) -> Outcome {
        let close_after = job.close_after;
        let mut outcome = self.eval_inner(job);
        if let Some(context) = self.context.as_mut() {
            let host = context.vm.host_mut();
            host.active = false;
            host.deadline = None;
            host.queued.clear();
            let (stdout, dropped) = host.console.drain();
            outcome.stdout = stdout;
            outcome.stdout_truncated_chars = dropped;
        }
        // A trap leaves the instance unusable.
        if close_after || outcome.raised.as_deref().is_some_and(|e| e.starts_with("wasm trap")) {
            self.dispose();
        }
        outcome
    }

    fn eval_inner(&mut self, job: Job) -> Outcome {
        let Job { code, timeout, bindings, restore, events, replies, .. } = job;
        if let Some(payload) = restore {
            if let Err(outcome) = self.ensure(timeout) {
                return *outcome;
            }
            if !self.restored {
                self.restored = true;
                let restored = self.context.as_mut().map(|context| context.vm.restore(&payload));
                if let Some(Err(e)) = restored {
                    tracing::warn!("Failed to restore QuickJS snapshot: {e}");
                    return Outcome { restore_failed: true, ..Outcome::default() };
                }
            }
        }
        self.snapshot = None;
        let context = match self.ensure(timeout) {
            Ok(context) => context,
            Err(outcome) => return *outcome,
        };
        let host = context.vm.host_mut();
        host.active = true;
        host.remaining_calls = bindings.max_ptc_calls;
        host.task_dispatches = 0;
        host.bindings = bindings;
        let mut evaluation =
            Evaluation { vm: &mut context.vm, timeout, events: &events, replies: &replies };
        let prepared = prepare(&mut evaluation, &mut context.tools_installed);
        let result = prepared.and_then(|()| evaluation.run(&code));
        match result {
            Ok(outcome) => outcome,
            Err(stop) => *stop,
        }
    }
}

/// What `_ensure_context` installs on a new context: `console`, the host
/// functions of `tools`, `task`, and `fs`.
fn install(
    context: &mut Context,
    settings: Settings,
    timeout: Option<Duration>,
) -> Result<(), Stop> {
    let vm = &mut context.vm;
    if settings.capture_console {
        for name in ["__console_log", "__console_warn", "__console_error"] {
            register(vm, name).map_err(raised)?;
        }
        sync_eval(
            vm,
            "globalThis.console = { log: __console_log, warn: __console_warn, error: \
             __console_error, }; undefined",
            timeout,
        )?;
    }
    for name in [TOOLS_NAMES, TOOLS_HAS, TOOLS_CALL] {
        register(vm, name).map_err(raised)?;
    }
    if settings.subagents {
        register(vm, "task").map_err(raised)?;
        sync_eval(
            vm,
            "Object.freeze(globalThis.task);Object.defineProperty(globalThis, 'task', { value: \
             globalThis.task, writable: false, configurable: false, }); undefined",
            timeout,
        )?;
    }
    register(vm, FS_HOST_FUNCTION).map_err(raised)?;
    sync_eval(
        vm,
        &format!(
            "Object.defineProperty(globalThis, '{FS_HOST_FUNCTION}', {{ writable: false, \
             configurable: false }}); undefined"
        ),
        timeout,
    )?;
    Ok(())
}

/// Python's `_aprepare_for_eval`: `tools` and `fs` of this evaluation.
fn prepare(evaluation: &mut Evaluation<'_>, tools_installed: &mut bool) -> Result<(), Stop> {
    let (ptc, fs) = {
        let bindings = &evaluation.vm.host().bindings;
        (bindings.ptc, bindings.fs)
    };
    if ptc && !*tools_installed {
        sync_eval(evaluation.vm, &super::render_tools_namespace(), evaluation.timeout)?;
        *tools_installed = true;
    }
    if fs {
        sync_eval(
            evaluation.vm,
            &format!("({FS_SHIM})({FS_HOST_FUNCTION}); undefined"),
            evaluation.timeout,
        )?;
    }
    Ok(())
}

/// `QjsContext.register_host_function`: a function on `globalThis` that
/// calls the host by name.
fn register(vm: &mut Vm, name: &str) -> wasm::Result<()> {
    let mut cx = vm.cx();
    let ptr = wasm::alloc_write(&mut cx, name.as_bytes())?;
    let function: wasm::Result<i32> = call(&mut cx, "new_function", (ptr, name.len() as i32));
    free(&mut cx, ptr, name.len())?;
    let function = function?;
    let global: i32 = call(&mut cx, "global_object", ())?;
    let set = set_prop(&mut cx, global, name, function);
    free_value(&mut cx, global)?;
    free_value(&mut cx, function)?;
    set.map_err(|_| Fault::js("Error", "install host fn status=1"))
}

/// `Context.eval` of code the REPL itself runs: a script, with the
/// transform and a deadline.
fn sync_eval(vm: &mut Vm, code: &str, timeout: Option<Duration>) -> Result<(), Stop> {
    let deadline = timeout.map(|timeout| Instant::now() + timeout);
    let source =
        vm.transform("<eval>", code, TOP_LEVEL_CONST_TO_VAR).map_err(|e| classify(vm, e))?;
    {
        let host = vm.host_mut();
        host.last_failure = None;
        host.sync_hit_async = false;
        host.in_sync_eval = true;
        host.deadline = deadline;
    }
    let result = (|| {
        let mut cx = vm.cx();
        let (status, handle) = wasm::with_bytes_out(&mut cx, "eval_code", source.as_bytes())?;
        if status == STATUS_JS_ERROR {
            return Err(take_exception(&mut cx));
        }
        if status != STATUS_OK {
            return Err(Fault::js("Error", format!("eval status={status}")));
        }
        let value = to_python(&mut cx, handle, 0);
        free_value(&mut cx, handle)?;
        value.map(|_| ())
    })();
    let host = vm.host_mut();
    host.in_sync_eval = false;
    host.deadline = None;
    if std::mem::take(&mut host.sync_hit_async) {
        return Err(Box::new(Outcome::error(
            "ConcurrentEval",
            "sync ctx.eval dispatched a registered async host function; use ctx.eval_async for \
             code that awaits async host calls",
        )));
    }
    result.map_err(|e| classify(vm, e))
}

/// One evaluation on a context.
struct Evaluation<'a> {
    vm: &'a mut Vm,
    timeout: Option<Duration>,
    events: &'a UnboundedSender<Event>,
    replies: &'a mpsc::Receiver<Reply>,
}

impl Evaluation<'_> {
    fn deadline(&self) -> Option<Instant> {
        self.timeout.map(|timeout| Instant::now() + timeout)
    }

    /// The body of `_aeval_async`.
    fn run(&mut self, code: &str) -> Result<Outcome, Stop> {
        // `eval_handle_async`: the script's promise, driven, gives
        // `{value}` of the last expression.
        let deadline = self.deadline();
        self.vm.host_mut().last_failure = None;
        let source = self
            .vm
            .transform("<eval>", code, TOP_LEVEL_CONST_TO_VAR)
            .map_err(|e| classify(self.vm, e))?;
        // The script runs up to its first `await` here, under the deadline.
        self.vm.host_mut().deadline = deadline;
        let promise = {
            let mut cx = self.vm.cx();
            match wasm::with_bytes_out(&mut cx, "eval_async", source.as_bytes()) {
                Ok((STATUS_OK, handle)) => Ok(handle),
                Ok((STATUS_JS_ERROR, _)) => Err(take_exception(&mut cx)),
                Ok((status, _)) => Err(Fault::js("Error", format!("eval_async status={status}"))),
                Err(e) => Err(e),
            }
        }
        .map_err(|e| classify(self.vm, e))?;
        let settled = self.drive(promise, deadline)?;
        let value = {
            let mut cx = self.vm.cx();
            let value = get_prop(&mut cx, settled, "value");
            free_value(&mut cx, settled).map_err(raised)?;
            value
        }
        .map_err(|e| classify(self.vm, e))?;
        // `await_promise` of a final promise, with a deadline of its own.
        let is_promise = is_promise(&mut self.vm.cx(), value).map_err(raised)?;
        let resolved = if is_promise {
            let deadline = self.deadline();
            let duplicate: i32 = call(&mut self.vm.cx(), "dup_handle", value).map_err(raised)?;
            let resolved = self.drive(duplicate, deadline);
            free_value(&mut self.vm.cx(), value).map_err(raised)?;
            resolved?
        } else {
            value
        };
        // `to_python`, bounded by a deadline as no evaluation runs.
        self.vm.host_mut().deadline = self.deadline();
        let marshaled = to_python(&mut self.vm.cx(), resolved, 0);
        let outcome = match marshaled {
            Ok(value) => Ok(Outcome { result: Some(value.format(false)), ..Outcome::default() }),
            Err(Fault::Marshal(_)) => {
                let text = format_handle(&mut self.vm.cx(), resolved).map_err(raised)?;
                Ok(Outcome {
                    result: Some(text),
                    result_kind: Some("handle".into()),
                    ..Outcome::default()
                })
            }
            Err(e) => Err(classify(self.vm, e)),
        };
        self.vm.host_mut().deadline = None;
        free_value(&mut self.vm.cx(), resolved).map_err(raised)?;
        outcome
    }

    /// `Context._run_inside_task_group`: runs jobs and answers host calls
    /// until the promise settles, and gives what it fulfilled with.
    fn drive(&mut self, promise: i32, deadline: Option<Instant>) -> Result<i32, Stop> {
        let mut deadline = deadline;
        self.vm.host_mut().deadline = deadline;
        let result = self.drive_loop(promise, &mut deadline);
        self.vm.host_mut().deadline = None;
        let _ = free_value(&mut self.vm.cx(), promise);
        result
    }

    fn drive_loop(&mut self, promise: i32, deadline: &mut Option<Instant>) -> Result<i32, Stop> {
        let mut waiting: HashSet<u32> = HashSet::new();
        loop {
            let state = {
                let mut cx = self.vm.cx();
                (|| {
                    call::<(), i32>(&mut cx, "execute_pending_jobs", ())?;
                    let (status, state) =
                        wasm::with_out(&mut cx, "promise_state", promise, 4, read_i32)?;
                    if status != STATUS_OK {
                        return Err(Fault::js("Error", format!("promise_state status={status}")));
                    }
                    Ok(state)
                })()
            }
            .map_err(|e| classify(self.vm, e))?;
            if state == 1 || state == 2 {
                let (_, result) =
                    wasm::with_out(&mut self.vm.cx(), "promise_result", promise, 4, read_i32)
                        .map_err(raised)?;
                if state == 1 {
                    return Ok(result);
                }
                return Err(self.raise_from_reason(result));
            }
            // Host calls made since: failures settle at once, the others go
            // to the host.
            let queued = std::mem::take(&mut self.vm.host_mut().queued);
            let mut failed = false;
            for (id, work) in queued {
                match work {
                    Queued::Call(call) => {
                        if self.events.send(Event::Host { id: u64::from(id), call }).is_err() {
                            return Err(raised(Fault::Engine("the host stopped".into())));
                        }
                        waiting.insert(id);
                    }
                    Queued::Fail(failure) => {
                        failed = true;
                        self.reject(id, failure).map_err(raised)?;
                    }
                }
            }
            if failed {
                continue;
            }
            if waiting.is_empty() {
                return Err(Box::new(Outcome::error("Deadlock", DEADLOCK)));
            }
            let started = Instant::now();
            self.vm.host_mut().deadline = None;
            let mut replies = match self.replies.recv() {
                Ok(reply) => vec![reply],
                Err(_) => return Err(raised(Fault::Engine("the host stopped".into()))),
            };
            replies.extend(self.replies.try_iter());
            if let Some(at) = deadline.as_mut() {
                *at += started.elapsed();
            }
            self.vm.host_mut().deadline = *deadline;
            for (id, answer) in replies {
                let id = id as u32;
                if !waiting.remove(&id) {
                    continue;
                }
                match answer {
                    Ok(value) => self.resolve(id, &value).map_err(raised)?,
                    Err(failure) => self.reject(id, failure).map_err(raised)?,
                }
            }
            if deadline.is_some_and(|at| Instant::now() >= at) {
                return Err(Box::new(Outcome::error(
                    "Timeout",
                    "eval_async exceeded its deadline",
                )));
            }
        }
    }

    /// `_run_async_host_call` on success: resolves, or, if the value cannot
    /// be given to JavaScript, rejects with the `MarshalError` kept.
    fn resolve(&mut self, id: u32, value: &Json) -> wasm::Result<()> {
        let mut cx = self.vm.cx();
        let attempt = |cx: &mut Cx<'_>| -> wasm::Result<()> {
            let handle = python_to_handle(cx, value, 0)?;
            let status: i32 = call(cx, "resolve_deferred", (id as i32, handle))?;
            if status != STATUS_OK {
                return Err(Fault::Engine(format!("resolve_deferred status={status}")));
            }
            Ok(())
        };
        let Err(first) = attempt(&mut cx) else { return Ok(()) };
        call::<(), i32>(&mut cx, "execute_pending_jobs", ())?;
        if attempt(&mut cx).is_ok() {
            return Ok(());
        }
        let message = match first {
            Fault::Marshal(message) | Fault::Engine(message) => message,
            other => other.to_string(),
        };
        self.reject(id, Failure::Marshal(message))
    }

    /// Rejects with `HostError: Host function failed`, keeping the failure
    /// for the end of the evaluation.
    fn reject(&mut self, id: u32, failure: Failure) -> wasm::Result<()> {
        self.vm.host_mut().last_failure = Some(failure);
        let mut cx = self.vm.cx();
        let error = new_error(&mut cx, "HostError", HOST_ERROR_MESSAGE)?;
        call::<(i32, i32), i32>(&mut cx, "reject_deferred", (id as i32, error))?;
        Ok(())
    }

    /// `_raise_from_reason_handle`: name, message, and stack of a rejection.
    fn raise_from_reason(&mut self, reason: i32) -> Stop {
        let mut cx = self.vm.cx();
        let field = |cx: &mut Cx<'_>, key: &str| -> wasm::Result<Py> {
            let handle = get_prop(cx, reason, key)?;
            let value = to_python(cx, handle, 0);
            free_value(cx, handle)?;
            value
        };
        let name = match field(&mut cx, "name") {
            Ok(Py::Str(name)) => name,
            _ => "Error".to_owned(),
        };
        let message = match field(&mut cx, "message") {
            Ok(Py::Str(message)) => message,
            Ok(Py::None) => String::new(),
            Ok(other) => other.python_str(),
            Err(_) => type_name(&mut cx, reason).unwrap_or_default(),
        };
        let stack = match field(&mut cx, "stack") {
            Ok(Py::Str(stack)) => Some(stack),
            _ => None,
        };
        let _ = free_value(&mut cx, reason);
        classify(self.vm, Fault::Js { name, message, stack })
    }
}

/// How an evaluation ends early.
type Stop = Box<Outcome>;

/// An exception of an evaluation that Python lets through.
fn raised(fault: Fault) -> Stop {
    Box::new(Outcome { raised: Some(fault.to_string()), ..Outcome::default() })
}

/// `_raise_classified` and the `except` clauses of `_aeval_async`.
fn classify(vm: &mut Vm, fault: Fault) -> Stop {
    Box::new(classify_outcome(vm, fault))
}

fn classify_outcome(vm: &mut Vm, fault: Fault) -> Outcome {
    let (name, mut message, stack) = match fault {
        Fault::Js { name, message, stack } => (name, message, stack),
        Fault::Marshal(message) => {
            return Outcome::error(
                "MarshalError",
                format!(
                    "a host result could not be passed to JavaScript ({message}); it may be \
                     too large or too deeply nested."
                ),
            );
        }
        other => return *raised(other),
    };
    if name == "HostError"
        && message == HOST_ERROR_MESSAGE
        && let Some(failure) = vm.host_mut().last_failure.take()
    {
        {
            return match failure {
                Failure::Budget { limit, function } => Outcome::error(
                    "PTCCallBudgetExceeded",
                    format!(
                        "PTC call budget exceeded (limit={limit}, attempted={}, \
                         function={function})",
                        limit + 1
                    ),
                ),
                Failure::Bridge { error_type, message } => Outcome::error(&error_type, message),
                Failure::Concurrent(message) => Outcome::error("ConcurrentEval", message),
                Failure::Marshal(message) => classify_outcome(vm, Fault::Marshal(message)),
                Failure::Other(message) => Outcome { raised: Some(message), ..Outcome::default() },
            };
        }
    }
    if name == "InternalError" && message.contains("interrupted") {
        // The only interrupt is the deadline.
        return Outcome::error("Timeout", message);
    }
    if name == "InternalError" && message.contains("out of memory") {
        return Outcome::error("OutOfMemory", message);
    }
    if name == "SyntaxError" && message.contains("'return' statement") {
        message.push_str(TOP_LEVEL_RETURN_HINT);
    }
    Outcome {
        error_type: Some(name),
        error_message: message,
        error_stack: stack,
        ..Outcome::default()
    }
}

// Values across the boundary.

/// A value as Python sees it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Py {
    None,
    Undefined,
    Bool(bool),
    Int(String),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    List(Vec<Py>),
    Dict(Vec<(String, Py)>),
}

impl Py {
    /// A number as `handle_to_python` gives it: whole numbers below 2^53 as
    /// `int`.
    fn number(value: f64) -> Self {
        if value.is_finite() && value.fract() == 0.0 && value.abs() < MAX_SAFE_INT {
            Self::Int(format!("{value:.0}").replace("-0", "0"))
        } else {
            Self::Float(value)
        }
    }

    fn from_json(value: Json) -> Self {
        match value {
            Json::Null => Self::None,
            Json::Bool(flag) => Self::Bool(flag),
            Json::Number(number) if number.is_i64() || number.is_u64() => {
                Self::Int(number.to_string())
            }
            Json::Number(number) => Self::Float(number.as_f64().unwrap_or(f64::NAN)),
            Json::String(text) => Self::Str(text),
            Json::Array(items) => Self::List(items.into_iter().map(Self::from_json).collect()),
            Json::Object(fields) => Self::Dict(
                fields.into_iter().map(|(key, value)| (key, Self::from_json(value))).collect(),
            ),
        }
    }

    /// The value as JSON for the host, Python's `_strip_undefined`: an
    /// `undefined` field is left out, an `undefined` item is `null`.
    fn to_json(&self) -> Json {
        match self {
            Self::None | Self::Undefined => Json::Null,
            Self::Bool(flag) => Json::Bool(*flag),
            Self::Int(text) => {
                serde_json::from_str(text).unwrap_or_else(|_| Json::String(text.clone()))
            }
            Self::Float(number) => {
                serde_json::Number::from_f64(*number).map_or(Json::Null, Json::Number)
            }
            Self::Str(text) => Json::String(text.clone()),
            Self::Bytes(bytes) => Json::Array(bytes.iter().map(|byte| json!(byte)).collect()),
            Self::List(items) => Json::Array(items.iter().map(Self::to_json).collect()),
            Self::Dict(fields) => Json::Object(
                fields
                    .iter()
                    .filter(|(_, value)| *value != Self::Undefined)
                    .map(|(key, value)| (key.clone(), value.to_json()))
                    .collect(),
            ),
        }
    }

    /// Python's `_format_jsvalue`, or `_format_nested` when `nested`.
    pub(crate) fn format(&self, nested: bool) -> String {
        match self {
            Self::None => "null".into(),
            Self::Undefined => "undefined".into(),
            Self::Bool(flag) => if *flag { "true" } else { "false" }.into(),
            Self::Int(text) => text.clone(),
            Self::Float(number) => python_float(*number),
            Self::Str(text) if nested => format!("\"{text}\""),
            Self::Str(text) => text.clone(),
            Self::Bytes(bytes) => wasm::python_bytes(bytes),
            Self::List(items) => {
                let items: Vec<String> = items.iter().map(|item| item.format(true)).collect();
                format!("[{}]", items.join(", "))
            }
            Self::Dict(fields) => {
                let fields: Vec<String> = fields
                    .iter()
                    .map(|(key, value)| format!("{key}: {}", value.format(true)))
                    .collect();
                format!("{{{}}}", fields.join(", "))
            }
        }
    }

    /// Python's `str`.
    fn python_str(&self) -> String {
        match self {
            Self::Str(text) => text.clone(),
            other => other.python_repr(),
        }
    }

    /// Python's `repr`.
    fn python_repr(&self) -> String {
        match self {
            Self::None => "None".into(),
            Self::Undefined => "UNDEFINED".into(),
            Self::Bool(flag) => if *flag { "True" } else { "False" }.into(),
            Self::Int(text) => text.clone(),
            Self::Float(number) => python_float_repr(*number),
            Self::Str(text) => python_str_repr(text),
            Self::Bytes(bytes) => wasm::python_bytes(bytes),
            Self::List(items) => {
                let items: Vec<String> = items.iter().map(Self::python_repr).collect();
                format!("[{}]", items.join(", "))
            }
            Self::Dict(fields) => {
                let fields: Vec<String> = fields
                    .iter()
                    .map(|(key, value)| {
                        format!("{}: {}", python_str_repr(key), value.python_repr())
                    })
                    .collect();
                format!("{{{}}}", fields.join(", "))
            }
        }
    }
}

/// A JavaScript float as `_format_jsvalue` prints it: whole numbers as
/// integers, others with `repr` of a float.
fn python_float(number: f64) -> String {
    if number.is_finite() && number.fract() == 0.0 {
        let text = format!("{number:.0}");
        return if text == "-0" { "0".into() } else { text };
    }
    python_float_repr(number)
}

/// Python's `repr` of a float.
fn python_float_repr(number: f64) -> String {
    if number.is_nan() {
        return "nan".into();
    }
    if number.is_infinite() {
        return if number > 0.0 { "inf" } else { "-inf" }.into();
    }
    let scientific = format!("{number:e}");
    let Some((mantissa, exponent)) = scientific.split_once('e') else { return scientific };
    let exponent: i32 = exponent.parse().unwrap_or_default();
    if (-4..16).contains(&exponent) {
        let text = format!("{number}");
        return if text.contains('.') { text } else { format!("{text}.0") };
    }
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exponent.abs())
}

/// Python's `repr` of a string.
fn python_str_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    let mut out = String::from(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32))
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

fn free_value(cx: &mut Cx<'_>, handle: i32) -> wasm::Result<()> {
    call(cx, "free_value", handle)
}

fn new_string(cx: &mut Cx<'_>, text: &str) -> wasm::Result<i32> {
    let ptr = wasm::alloc_write(cx, text.as_bytes())?;
    let handle = call(cx, "new_string", (ptr, text.len() as i32));
    free(cx, ptr, text.len())?;
    handle
}

fn set_prop(cx: &mut Cx<'_>, object: i32, key: &str, value: i32) -> wasm::Result<()> {
    let ptr = wasm::alloc_write(cx, key.as_bytes())?;
    let status: wasm::Result<i32> = call(cx, "set_prop", (object, ptr, key.len() as i32, value));
    free(cx, ptr, key.len())?;
    match status? {
        STATUS_OK => Ok(()),
        status => {
            Err(Fault::Marshal(format!("set_prop({}) status={status}", python_str_repr(key))))
        }
    }
}

/// `_Instance._get_prop`.
fn get_prop(cx: &mut Cx<'_>, object: i32, key: &str) -> wasm::Result<i32> {
    let ptr = wasm::alloc_write(cx, key.as_bytes())?;
    let out = wasm::alloc_out(cx, 4)?;
    let status: wasm::Result<i32> = call(cx, "get_prop", (object, ptr, key.len() as i32, out));
    let handle = read_i32(cx, out);
    free(cx, ptr, key.len())?;
    free(cx, out, 4)?;
    match status? {
        STATUS_OK => handle,
        status => {
            Err(Fault::js("Error", format!("get_prop({}) status={status}", python_str_repr(key))))
        }
    }
}

fn get_index(cx: &mut Cx<'_>, object: i32, index: usize) -> wasm::Result<i32> {
    let out = wasm::alloc_out(cx, 4)?;
    let status: wasm::Result<i32> = call(cx, "get_index", (object, index as i32, out));
    let handle = read_i32(cx, out);
    free(cx, out, 4)?;
    match status? {
        STATUS_OK => handle,
        status => Err(Fault::js("Error", format!("get_index status={status}"))),
    }
}

/// `_Instance._new_deferred`: a promise and its id.
fn new_deferred(cx: &mut Cx<'_>) -> wasm::Result<(i32, u32)> {
    let out = wasm::alloc_out(cx, 4)?;
    let promise: wasm::Result<i32> = call(cx, "new_promise", out);
    let id = read_i32(cx, out);
    free(cx, out, 4)?;
    Ok((promise?, id? as u32))
}

/// An `Error` with this name and message.
fn new_error(cx: &mut Cx<'_>, name: &str, message: &str) -> wasm::Result<i32> {
    let (status, error) = wasm::with_bytes_out(cx, "new_error", message.as_bytes())?;
    if status != STATUS_OK || error == NULL_HANDLE {
        return Ok(NULL_HANDLE);
    }
    let name = new_string(cx, name)?;
    let _ = set_prop(cx, error, "name", name);
    free_value(cx, name)?;
    Ok(error)
}

fn type_name(cx: &mut Cx<'_>, handle: i32) -> wasm::Result<String> {
    let status: i32 = call(cx, "type_of", handle)?;
    if status != STATUS_OK {
        return Err(Fault::Engine(format!("type_of status={status}")));
    }
    Ok(String::from_utf8_lossy(&take_result(cx)?).into_owned())
}

fn is_promise(cx: &mut Cx<'_>, handle: i32) -> wasm::Result<bool> {
    let (status, flag) = wasm::with_out(cx, "is_promise", handle, 4, read_i32)?;
    Ok(status == STATUS_OK && flag != 0)
}

/// A result-buffer accessor (`get_string`, `get_bigint`, ...).
fn take(cx: &mut Cx<'_>, name: &str, handle: i32) -> wasm::Result<Vec<u8>> {
    let status: i32 = call(cx, name, handle)?;
    if status != STATUS_OK {
        return Err(Fault::Marshal(format!("{name} status={status}")));
    }
    take_result(cx)
}

/// `_Instance.handle_to_python` without opaque values.
fn to_python(cx: &mut Cx<'_>, handle: i32, depth: usize) -> wasm::Result<Py> {
    if depth > MAX_DEPTH {
        return Err(Fault::Marshal(DEPTH_EXCEEDED.into()));
    }
    let name = type_name(cx, handle)?;
    match name.as_str() {
        "undefined" => Ok(if depth == 0 { Py::None } else { Py::Undefined }),
        "null" => Ok(Py::None),
        "boolean" => {
            let (status, flag) = wasm::with_out(cx, "get_bool", handle, 4, read_i32)?;
            if status != STATUS_OK {
                return Err(Fault::Marshal(format!("get_bool status={status}")));
            }
            Ok(Py::Bool(flag != 0))
        }
        "number" => {
            let (status, bits) = wasm::with_out(cx, "get_number", handle, 8, read_u64)?;
            if status != STATUS_OK {
                return Err(Fault::Marshal(format!("get_number status={status}")));
            }
            Ok(Py::number(f64::from_bits(bits)))
        }
        "bigint" => {
            Ok(Py::Int(String::from_utf8_lossy(&take(cx, "get_bigint", handle)?).into_owned()))
        }
        "string" => {
            Ok(Py::Str(String::from_utf8_lossy(&take(cx, "get_string", handle)?).into_owned()))
        }
        "array" => {
            if let Some(value) = from_json(cx, handle, depth)? {
                return Ok(value);
            }
            let length = array_length(cx, handle)?;
            let mut items = Vec::with_capacity(length);
            for index in 0..length {
                let item = get_index(cx, handle, index)?;
                let value = to_python(cx, item, depth + 1);
                free_value(cx, item)?;
                items.push(value?);
            }
            Ok(Py::List(items))
        }
        "object" => {
            if is_promise(cx, handle)? {
                return Err(Fault::Marshal("cannot marshal a JS promise to Python".into()));
            }
            if let Some(bytes) = array_buffer(cx, handle)? {
                return Ok(Py::Bytes(bytes));
            }
            if let Some(value) = from_json(cx, handle, depth)? {
                return Ok(value);
            }
            let out = wasm::alloc_out(cx, 4)?;
            let status: wasm::Result<i32> = call(cx, "get_own_property_names", (handle, out));
            let keys = read_i32(cx, out);
            free(cx, out, 4)?;
            if status? != STATUS_OK {
                return Err(Fault::js("Error", "get_own_property_names status=1"));
            }
            let keys = keys?;
            let walk = (|| {
                let mut fields = Vec::new();
                for index in 0..array_length(cx, keys)? {
                    let key = get_index(cx, keys, index)?;
                    let text = take(cx, "get_string", key);
                    free_value(cx, key)?;
                    let key = String::from_utf8_lossy(&text?).into_owned();
                    let item = get_prop(cx, handle, &key)?;
                    let value = to_python(cx, item, depth + 1);
                    free_value(cx, item)?;
                    fields.push((key, value?));
                }
                Ok(Py::Dict(fields))
            })();
            free_value(cx, keys)?;
            walk
        }
        other => Err(Fault::Marshal(format!("cannot marshal a JS {other} to Python"))),
    }
}

fn array_length(cx: &mut Cx<'_>, array: i32) -> wasm::Result<usize> {
    let length = get_prop(cx, array, "length")?;
    let value = wasm::with_out(cx, "get_number", length, 8, read_u64);
    free_value(cx, length)?;
    let (status, bits) = value?;
    if status != STATUS_OK {
        return Err(Fault::Marshal(format!("get_number status={status}")));
    }
    Ok(f64::from_bits(bits) as usize)
}

/// `_Instance._try_arraybuffer`: a `Uint8Array` or an `ArrayBuffer`.
fn array_buffer(cx: &mut Cx<'_>, handle: i32) -> wasm::Result<Option<Vec<u8>>> {
    let slots = [wasm::alloc_out(cx, 4)?, wasm::alloc_out(cx, 4)?, wasm::alloc_out(cx, 4)?];
    let status: wasm::Result<i32> =
        call(cx, "get_typed_array_buffer", (handle, slots[0], slots[1], slots[2]));
    for slot in slots {
        free(cx, slot, 4)?;
    }
    if status? == STATUS_OK {
        return Ok(Some(take_result(cx)?));
    }
    let status: i32 = call(cx, "get_arraybuffer", handle)?;
    if status == STATUS_OK {
        return Ok(Some(take_result(cx)?));
    }
    Ok(None)
}

/// `_Instance._from_json`: a container through `JSON.stringify`, or `None`
/// when it has no JSON form.
fn from_json(cx: &mut Cx<'_>, handle: i32, depth: usize) -> wasm::Result<Option<Py>> {
    let status: i32 = call(cx, "to_json", handle)?;
    if status == STATUS_BAD_INPUT || status == STATUS_JS_ERROR {
        return Ok(None);
    }
    if status != STATUS_OK {
        return Err(Fault::Marshal(format!("to_json status={status}")));
    }
    let raw = take_result(cx)?;
    let value: Json =
        serde_json::from_slice(&raw).map_err(|_| Fault::Marshal(DEPTH_EXCEEDED.into()))?;
    if depth + json_depth(&value) > MAX_DEPTH {
        return Err(Fault::Marshal(DEPTH_EXCEEDED.into()));
    }
    Ok(Some(Py::from_json(value)))
}

fn json_depth(value: &Json) -> usize {
    match value {
        Json::Array(items) => 1 + items.iter().map(json_depth).max().unwrap_or(0),
        Json::Object(fields) => 1 + fields.values().map(json_depth).max().unwrap_or(0),
        _ => 0,
    }
}

/// `_json_exact`: whether `JSON.parse` builds what the walk would.
fn json_exact(value: &Json, depth: usize) -> bool {
    if depth > MAX_DEPTH {
        return false;
    }
    match value {
        Json::Null | Json::Bool(_) | Json::String(_) => true,
        Json::Number(number) => match number.as_f64() {
            _ if number.is_i64() || number.is_u64() => {
                number.as_f64().is_some_and(|value| value.abs() <= MAX_SAFE_INT)
            }
            Some(value) => value != 0.0 || value.is_sign_positive(),
            None => false,
        },
        Json::Array(items) => items.iter().all(|item| json_exact(item, depth + 1)),
        Json::Object(fields) => {
            fields.iter().all(|(key, value)| key != "__proto__" && json_exact(value, depth + 1))
        }
    }
}

/// `_Instance.python_to_handle` of a JSON value.
fn python_to_handle(cx: &mut Cx<'_>, value: &Json, depth: usize) -> wasm::Result<i32> {
    if depth > MAX_DEPTH {
        return Err(Fault::Marshal("recursion limit exceeded while marshaling".into()));
    }
    match value {
        Json::Null => call(cx, "new_null", ()),
        Json::Bool(flag) => call(cx, "new_bool", i32::from(*flag)),
        Json::Number(number) => {
            let float = number.as_f64().unwrap_or(f64::NAN);
            if (number.is_i64() || number.is_u64()) && float.abs() > MAX_SAFE_INT {
                let digits = number.to_string();
                let (status, handle) = wasm::with_bytes_out(cx, "new_bigint", digits.as_bytes())?;
                if status != STATUS_OK {
                    return Err(Fault::Marshal(format!("new_bigint status={status}")));
                }
                return Ok(handle);
            }
            call(cx, "new_number", float.to_bits() as i64)
        }
        Json::String(text) => new_string(cx, text),
        Json::Array(_) | Json::Object(_) if json_exact(value, depth) => {
            let text = value.to_string();
            let (status, handle) = wasm::with_bytes_out(cx, "new_from_json", text.as_bytes())?;
            match status {
                STATUS_OK => Ok(handle),
                STATUS_BAD_INPUT => walk_to_handle(cx, value, depth),
                status => Err(Fault::Marshal(format!("new_from_json status={status}"))),
            }
        }
        _ => walk_to_handle(cx, value, depth),
    }
}

fn walk_to_handle(cx: &mut Cx<'_>, value: &Json, depth: usize) -> wasm::Result<i32> {
    match value {
        Json::Array(items) => {
            let array: i32 = call(cx, "new_array", ())?;
            for (index, item) in items.iter().enumerate() {
                let handle = python_to_handle(cx, item, depth + 1)?;
                let status: i32 = call(cx, "set_index", (array, index as i32, handle))?;
                free_value(cx, handle)?;
                if status != STATUS_OK {
                    return Err(Fault::Marshal(format!("set_index failed at {index}")));
                }
            }
            Ok(array)
        }
        Json::Object(fields) => {
            let object: i32 = call(cx, "new_object", ())?;
            for (key, item) in fields {
                let handle = python_to_handle(cx, item, depth + 1)?;
                let set = set_prop(cx, object, key, handle);
                free_value(cx, handle)?;
                set?;
            }
            Ok(object)
        }
        other => python_to_handle(cx, other, depth),
    }
}

/// `_Instance.take_exception` after `STATUS_JS_ERROR`.
fn take_exception(cx: &mut Cx<'_>) -> Fault {
    let exception = (|| {
        let out = wasm::alloc_out(cx, 4)?;
        let status: wasm::Result<i32> = call(cx, "last_exception", out);
        let handle = read_i32(cx, out);
        free(cx, out, 4)?;
        if status? != STATUS_OK {
            return Ok(None);
        }
        handle.map(Some)
    })();
    let Ok(Some(exception)) = exception else {
        return Fault::js("Error", "unknown JS error");
    };
    let field = |cx: &mut Cx<'_>, key: &str| -> Option<String> {
        let handle = get_prop(cx, exception, key).ok()?;
        let value = match type_name(cx, handle).ok()?.as_str() {
            "string" => take(cx, "get_string", handle)
                .ok()
                .map(|text| String::from_utf8_lossy(&text).into_owned()),
            "undefined" | "null" => None,
            _ => to_python(cx, handle, 0).ok().map(|value| value.python_str()),
        };
        let _ = free_value(cx, handle);
        value
    };
    let fault = match field(cx, "name") {
        None => {
            let message =
                (|| -> wasm::Result<String> {
                    Ok(match type_name(cx, exception)?.as_str() {
                        "string" => String::from_utf8_lossy(&take(cx, "get_string", exception)?)
                            .into_owned(),
                        "bigint" => String::from_utf8_lossy(&take(cx, "get_bigint", exception)?)
                            .into_owned(),
                        _ => match to_python(cx, exception, 0)? {
                            Py::None => "null".into(),
                            Py::Bool(flag) => if flag { "true" } else { "false" }.into(),
                            other => other.python_str(),
                        },
                    })
                })()
                .unwrap_or_default();
            Fault::Js { name: "Error".into(), message, stack: None }
        }
        Some(name) => {
            let message = field(cx, "message").unwrap_or_default();
            let stack = field(cx, "stack");
            Fault::Js { name, message, stack }
        }
    };
    let _ = free_value(cx, exception);
    fault
}

/// Python's `format_handle`.
fn format_handle(cx: &mut Cx<'_>, handle: i32) -> wasm::Result<String> {
    let kind = type_name(cx, handle)?;
    if kind == "function" {
        let arity = (|| {
            let length = get_prop(cx, handle, "length")?;
            let value = to_python(cx, length, 0);
            free_value(cx, length)?;
            value
        })();
        return Ok(match arity {
            Ok(arity) => format!("[Function] arity={}", arity.python_str()),
            Err(_) => "[Function]".into(),
        });
    }
    Ok(format!("[{kind}]"))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use std::sync::Arc;

    #[test]
    fn numbers_print_as_python_prints_them() {
        assert_eq!(python_float(3.0), "3");
        assert_eq!(python_float(-0.0), "0");
        assert_eq!(python_float(0.1), "0.1");
        assert_eq!(python_float(1e-7), "1e-07");
        assert_eq!(python_float(1.5e-300), "1.5e-300");
        assert_eq!(python_float(1e21), "1000000000000000000000");
        assert_eq!(python_float(f64::NAN), "nan");
        assert_eq!(python_float_repr(1e16), "1e+16");
        assert_eq!(python_float_repr(2.5), "2.5");
        assert_eq!(python_float_repr(1e15), "1000000000000000.0");
        assert_eq!(
            Py::Dict(vec![("a".into(), Py::Str("it's".into()))]).python_str(),
            "{'a': \"it's\"}"
        );
    }

    fn settings() -> Settings {
        Settings {
            capture_console: true,
            max_stdout_chars: 4000,
            memory_limit: Some(64 << 20),
            subagents: true,
        }
    }

    /// Runs code in one fresh slot, without host calls.
    fn eval_all(repl: &mut Repl, codes: &[&str], timeout: Option<Duration>) -> Vec<Outcome> {
        codes.iter().map(|code| eval_one(repl, code, timeout, None)).collect()
    }

    fn eval_one(
        repl: &mut Repl,
        code: &str,
        timeout: Option<Duration>,
        restore: Option<Vec<u8>>,
    ) -> Outcome {
        let (events, _) = tokio::sync::mpsc::unbounded_channel();
        let (_replies_in, replies) = mpsc::channel();
        repl.eval(Job {
            code: code.to_owned(),
            timeout,
            bindings: Bindings::default(),
            restore: restore.map(Arc::new),
            close_after: false,
            events,
            replies,
        })
    }

    fn repl() -> Repl {
        Repl { settings: settings(), context: None, snapshot: None, restored: false }
    }

    fn result(outcome: &Outcome) -> &str {
        assert_eq!(outcome.error_type, None, "{outcome:?}");
        outcome.result.as_deref().unwrap()
    }

    // test_repl_middleware.py and test_snapshot_persistence.py

    #[test]
    fn results_and_names_last_like_python() {
        let found = eval_all(
            &mut repl(),
            &[
                "1 + 1",
                "const greeting = 'hello'; let count = 41;",
                "greeting + (count + 1)",
                "const greeting = 'again'; greeting",
                "function v() { return 2; } v()",
                "Promise.resolve(7)",
                "const v1 = await Promise.resolve(123); v1;",
                "[1, 'a', {b: null, c: undefined}, 0.5, 2.0]",
                "(() => 1)",
                "10n ** 20n",
                "new Uint8Array([104, 105])",
            ],
            None,
        );
        let results: Vec<&str> = found.iter().map(result).collect();
        assert_eq!(
            results,
            [
                "2",
                // `undefined` as the root value is Python's `None`.
                "null",
                "hello42",
                "again",
                "2",
                "7",
                "123",
                "[1, \"a\", {b: null}, 0.5, 2]",
                "[Function] arity=0",
                "100000000000000000000",
                "b'hi'",
            ]
        );
        assert_eq!(found[8].result_kind.as_deref(), Some("handle"));
    }

    #[test]
    fn let_and_class_cannot_be_declared_again() {
        let found = eval_all(&mut repl(), &["let v = 1; v", "let v = 2; v"], None);
        assert_eq!(found[1].error_type.as_deref(), Some("SyntaxError"));
        assert!(found[1].error_message.contains("redeclaration"), "{}", found[1].error_message);
    }

    #[test]
    fn errors_are_reported_like_python() {
        let found = eval_all(
            &mut repl(),
            &[
                "1 +",
                "return 1 + 1",
                "(async () => { throw new Error('iife-rejection'); })();",
                "throw new TypeError('bad')",
                "new Promise(() => {})",
                "console.log('hi', 2); 1 + 1",
                "console.log(() => 1)",
            ],
            None,
        );
        assert_eq!(found[0].error_type.as_deref(), Some("SyntaxError"));
        assert!(found[1].error_message.contains("remove `return`"), "{:?}", found[1]);
        assert_eq!(found[2].result, None);
        assert_eq!(found[2].error_message, "iife-rejection");
        assert_eq!(found[3].error_type.as_deref(), Some("TypeError"));
        assert_eq!(found[3].error_message, "bad");
        assert_eq!(found[4].error_type.as_deref(), Some("Deadlock"));
        assert_eq!((found[5].result.as_deref(), found[5].stdout.as_str()), (Some("2"), "hi 2"));
        assert_eq!(
            (found[6].error_type.as_deref(), found[6].error_message.as_str()),
            (Some("HostError"), "Host function failed")
        );
    }

    #[test]
    fn time_is_up_in_the_first_step() {
        let limit = Some(Duration::from_millis(200));
        let found = eval_all(
            &mut repl(),
            &["while(true){}", "await Promise.resolve(); while(true){}", "'still alive'"],
            limit,
        );
        assert_eq!(found[0].error_type.as_deref(), Some("Timeout"), "{:?}", found[0]);
        assert_eq!(found[0].error_message, "interrupted");
        // A loop in a later job ends uncatchably, so the job leaves the
        // promise pending: `quickjs_rs` 0.3 reports a deadlock there too.
        assert_eq!(found[1].error_type.as_deref(), Some("Deadlock"), "{:?}", found[1]);
        assert_eq!(result(&found[2]), "still alive");
    }

    #[test]
    fn memory_is_limited() {
        let found = eval_all(
            &mut repl(),
            &["const parts = []; while (true) { parts.push('x'.repeat(1 << 20)); }", "1"],
            None,
        );
        assert_eq!(found[0].error_type.as_deref(), Some("OutOfMemory"), "{:?}", found[0]);
        assert_eq!(result(&found[1]), "1");
    }

    // quickjs-rs docs/concepts/snapshots.md and test_snapshot.py

    #[test]
    fn a_snapshot_restores_closures_in_a_fresh_runtime() {
        let mut first = repl();
        let found = eval_one(
            &mut first,
            "const counter = (() => { let n = 0; return () => ++n; })(); const shared = {k: 1}; \
             const alias = shared; class Point { constructor(x) { this.x = x } } const p = new \
             Point(3); counter()",
            None,
            None,
        );
        assert_eq!(result(&found), "1");
        let payload = first.create_snapshot().unwrap().unwrap();
        assert_eq!(&payload[..4], b"QFGS");
        // Unchanged since: no new snapshot.
        assert_eq!(first.create_snapshot().unwrap(), None);
        drop(first);

        let mut second = repl();
        let found = eval_one(
            &mut second,
            "[counter(), alias === shared, p instanceof Point, p.x]",
            None,
            Some(payload.clone()),
        );
        assert_eq!(result(&found), "[2, true, true, 3]");
        // Restored once per context: a later payload is ignored.
        let found = eval_one(&mut second, "counter()", None, Some(payload));
        assert_eq!(result(&found), "3");
    }

    #[test]
    fn a_bad_snapshot_is_not_restored_and_the_code_does_not_run() {
        let mut repl = repl();
        let found = eval_one(
            &mut repl,
            "globalThis.executed = true",
            None,
            Some(b"not-a-snapshot".to_vec()),
        );
        assert!(found.restore_failed);
        let found = eval_one(&mut repl, "typeof executed", None, None);
        assert_eq!(result(&found), "undefined");
    }
}

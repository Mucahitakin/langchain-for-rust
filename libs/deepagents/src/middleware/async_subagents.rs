//! Subagents that work in the background while the main agent goes on.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt::Write;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use langchain::agents::middleware::{Hook, HookKind, Jump, Middleware};
use langchain::agents::{
    Agent, AgentState, AgentTool, AgentUpdate, Finish, ToolOutput, ToolRuntime,
};
use langchain::tools::ToolDefinition;
use langchain::{Error, Message, Result};
use langgraph::{Context, RunConfig};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::broadcast;
use tokio::task::JoinHandle;

/// Most notifications kept per conversation until the main agent sees them.
const MAX_INBOX: usize = 100;

/// Where a background task stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum AsyncStatus {
    /// Further instructions wait until the current run ends.
    Pending,
    /// Working.
    Running,
    /// Finished with an answer.
    Success,
    /// Failed; the result says why.
    Error,
    /// Took longer than allowed and was stopped.
    Timeout,
    /// Stopped by `cancel_async_task`.
    Cancelled,
    /// Ended without an answer, for example at a turn limit; the result says
    /// why. More instructions can continue it.
    Interrupted,
    /// Waiting for a person, for example to approve a tool call. Answer it
    /// with [`Agent::decide`] on [`AsyncTaskInfo::thread_id`].
    Waiting,
}

impl AsyncStatus {
    /// Whether a run is going on or about to.
    pub fn is_active(self) -> bool {
        matches!(self, Self::Pending | Self::Running)
    }

    /// Whether the task is done until it gets more instructions.
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Success | Self::Error | Self::Timeout | Self::Cancelled | Self::Interrupted
        )
    }
}

/// A background task as the tools report it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AsyncTaskInfo {
    /// Identifier given to the model.
    pub task_id: String,
    /// Which subagent works on it.
    pub subagent_type: String,
    /// Where it stands.
    pub status: AsyncStatus,
    /// Last answer or error, once there is one.
    pub result: Option<String>,
    /// Thread of the subagent, in its own checkpointer.
    pub thread_id: String,
}

/// A task changed its status; see [`AsyncSubAgents::subscribe`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskEvent {
    /// The task.
    pub task_id: String,
    /// Which subagent works on it.
    pub subagent_type: String,
    /// The new status.
    pub status: AsyncStatus,
    /// Thread of the main agent that started it, which may want to resume.
    pub parent_thread_id: Option<String>,
}

/// How `update_async_task` treats a task that is still working.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum UpdateStrategy {
    /// Stop the current run and start again with the new instructions.
    #[default]
    Interrupt,
    /// Run the new instructions after the current run.
    Enqueue,
}

struct Entry {
    /// Thread of the main agent that started it; others cannot see it.
    owner: Option<String>,
    info: AsyncTaskInfo,
    handle: Option<JoinHandle<()>>,
    /// Instructions waiting for the current run.
    queue: VecDeque<String>,
    /// Changes whenever a run is replaced, so a stopped run cannot report.
    generation: u64,
    /// Order of creation, for evicting the oldest finished tasks.
    serial: u64,
}

#[derive(Default)]
struct Tasks {
    entries: HashMap<String, Entry>,
    serial: u64,
}

/// What the background work shares with the tools.
struct Shared {
    tasks: Mutex<Tasks>,
    /// Notifications not yet shown, by thread of the main agent.
    inbox: Mutex<HashMap<Option<String>, Vec<TaskEvent>>>,
    events: broadcast::Sender<TaskEvent>,
    notify_parent: bool,
    timeout: Option<Duration>,
}

struct Registry {
    agents: BTreeMap<String, Agent>,
    /// Description of `start_async_task`, naming the subagents.
    start: String,
    shared: Arc<Shared>,
    max_running: usize,
    max_kept: usize,
}

impl Drop for Registry {
    /// Background work does not outlive the agent that started it.
    fn drop(&mut self) {
        for entry in lock(&self.shared.tasks).entries.values_mut() {
            if let Some(handle) = entry.handle.take() {
                handle.abort();
            }
        }
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Gives an agent tools to run subagents in the background:
/// `start_async_task`, `check_async_task`, `update_async_task`,
/// `cancel_async_task`, and `list_async_tasks`.
///
/// Each task runs in this process on a thread of its own in the subagent's
/// checkpointer, so it can be given more instructions. When a task finishes,
/// the main agent is told before its next model call, and subscribers of
/// [`subscribe`](Self::subscribe) are told at once, so that an idle main agent
/// can be resumed. Task records are kept in memory: they are lost when the
/// process ends, and a task can only be seen from the conversation (thread)
/// that started it.
#[derive(Clone)]
pub struct AsyncSubAgents(Arc<Registry>);

impl AsyncSubAgents {
    /// Creates the middleware from name, description, and agent. Every agent
    /// needs a checkpointer.
    pub fn new(agents: impl IntoIterator<Item = (String, String, Agent)>) -> Result<Self> {
        let mut all = BTreeMap::new();
        let mut text = String::from("Starts a subagent in the background and returns its id:");
        for (name, description, agent) in agents {
            if !agent.graph().is_persistent() {
                return Err(Error::Config(format!("async subagent `{name}` needs a checkpointer")));
            }
            let _ = write!(text, "\n- {name}: {description}");
            if all.insert(name.clone(), agent).is_some() {
                return Err(Error::Config(format!("two async subagents are named `{name}`")));
            }
        }
        if all.is_empty() {
            return Err(Error::Config("no async subagents were given".into()));
        }
        let shared = Shared {
            tasks: Mutex::default(),
            inbox: Mutex::default(),
            events: broadcast::channel(64).0,
            notify_parent: true,
            timeout: None,
        };
        let registry = Registry {
            agents: all,
            start: text,
            shared: Arc::new(shared),
            max_running: 8,
            max_kept: 256,
        };
        Ok(Self(Arc::new(registry)))
    }

    /// Limits how many tasks run at once, 8 by default.
    #[must_use]
    pub fn with_max_running(mut self, tasks: usize) -> Self {
        if let Some(registry) = Arc::get_mut(&mut self.0) {
            registry.max_running = tasks.max(1);
        }
        self
    }

    /// Stops runs that take longer, with status `timeout`. No limit by default.
    #[must_use]
    pub fn with_task_timeout(mut self, timeout: Duration) -> Self {
        if let Some(shared) = Arc::get_mut(&mut self.0).and_then(|r| Arc::get_mut(&mut r.shared)) {
            shared.timeout = Some(timeout);
        }
        self
    }

    /// Whether the main agent is told when tasks finish; true by default.
    /// Subscribers are told either way.
    #[must_use]
    pub fn with_notify_parent(mut self, notify: bool) -> Self {
        if let Some(shared) = Arc::get_mut(&mut self.0).and_then(|r| Arc::get_mut(&mut r.shared)) {
            shared.notify_parent = notify;
        }
        self
    }

    /// Receives every change of status after a run, for example to resume an
    /// idle main agent on [`TaskEvent::parent_thread_id`]. Slow receivers miss
    /// events.
    pub fn subscribe(&self) -> broadcast::Receiver<TaskEvent> {
        self.0.shared.events.subscribe()
    }

    /// Tasks started from a thread of the main agent, oldest first.
    pub fn tasks(&self, owner: Option<&str>) -> Vec<AsyncTaskInfo> {
        let tasks = lock(&self.0.shared.tasks);
        let mut mine: Vec<&Entry> =
            tasks.entries.values().filter(|entry| entry.owner.as_deref() == owner).collect();
        mine.sort_by_key(|entry| entry.serial);
        mine.into_iter().map(|entry| entry.info.clone()).collect()
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Start {
    /// Name of the subagent.
    subagent_type: String,
    /// Everything it needs to know, and what to return.
    description: String,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct ById {
    /// Identifier returned by `start_async_task`, in full.
    task_id: String,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Update {
    /// Identifier returned by `start_async_task`, in full.
    task_id: String,
    /// Further instructions; the subagent still knows the earlier ones.
    message: String,
    /// If the task is still working: `interrupt` stops it and starts again
    /// with these instructions, `enqueue` runs them afterwards.
    #[serde(default)]
    strategy: UpdateStrategy,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct List {
    /// Only tasks with this status.
    #[serde(default)]
    status: Option<AsyncStatus>,
}

#[derive(Clone, Copy)]
enum Kind {
    Start,
    Check,
    Update,
    Cancel,
    List,
}

struct AsyncTool {
    kind: Kind,
    definition: ToolDefinition,
    registry: Arc<Registry>,
}

#[async_trait]
impl Middleware for AsyncSubAgents {
    fn name(&self) -> String {
        "AsyncSubAgentMiddleware".into()
    }

    fn hooks(&self) -> langchain::agents::middleware::Hooks {
        langchain::agents::middleware::Hooks::NONE
            .with_before_agent()
            .with_before_model()
            .with_after_model()
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        let descriptions = [
            (Kind::Start, ToolDefinition::of::<Start>("start_async_task", self.0.start.clone())?),
            (
                Kind::Check,
                ToolDefinition::of::<ById>(
                    "check_async_task",
                    "Returns the status of a background task and its result once there is one.",
                )?,
            ),
            (
                Kind::Update,
                ToolDefinition::of::<Update>(
                    "update_async_task",
                    "Gives a background task more instructions; it keeps its id.",
                )?,
            ),
            (
                Kind::Cancel,
                ToolDefinition::of::<ById>("cancel_async_task", "Stops a background task.")?,
            ),
            (
                Kind::List,
                ToolDefinition::of::<List>(
                    "list_async_tasks",
                    "Lists the background tasks of this conversation and their status.",
                )?,
            ),
        ];
        Ok(descriptions
            .into_iter()
            .map(|(kind, definition)| {
                Arc::new(AsyncTool { kind, definition, registry: Arc::clone(&self.0) })
                    as Arc<dyn AgentTool>
            })
            .collect())
    }

    /// Python's `@hook_config(can_jump_to=["model"])` on `aafter_model`.
    fn can_jump_to(&self, hook: HookKind) -> Vec<Jump> {
        if hook == HookKind::AfterModel { vec![Jump::Model] } else { Vec::new() }
    }

    /// Tells the main agent which tasks finished since its last model call.
    async fn before_model(&self, _: &AgentState, context: &Context) -> Result<Hook> {
        let notes = self.pull(context);
        if notes.is_empty() {
            return Ok(Hook::default());
        }
        Ok(Hook::from(AgentUpdate::messages(notes)))
    }

    /// Python's `aafter_model`: after a final answer, checks the tasks once
    /// more and, on news, gives the model another turn. Each extra turn
    /// needs new news, so the tasks bound how many there are.
    async fn after_model(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        let Some(last) = state.messages.last() else { return Ok(Hook::default()) };
        if matches!(last, Message::Ai(reply) if reply.tool_calls().next().is_some()) {
            return Ok(Hook::default());
        }
        let notes = self.pull(context);
        if notes.is_empty() {
            return Ok(Hook::default());
        }
        Ok(Hook { jump: Some(Jump::Model), ..Hook::from(AgentUpdate::messages(notes)) })
    }
}

impl AsyncSubAgents {
    /// One note for each task that changed since the last ones, Python's
    /// `_apull` notifications, marked as added by the harness with
    /// `lc_source="async_subagent"` and the event as `lc_data`.
    fn pull(&self, context: &Context) -> Vec<Message> {
        let owner = context.thread_id().map(str::to_owned);
        let events = lock(&self.0.shared.inbox).remove(&owner).unwrap_or_default();
        events
            .into_iter()
            .map(|event| {
                let status = serde_json::to_value(event.status).unwrap_or_default();
                let status = status.as_str().unwrap_or_default().to_owned();
                let text = format!(
                    "[Background tasks changed]
- task {} ({}): {status}
Use                      `check_async_task` to see a result.",
                    event.task_id, event.subagent_type
                );
                let data = serde_json::to_value(&event).ok();
                super::add_notification_metadata(Message::human(text), NOTIFICATION_SOURCE, data)
            })
            .collect()
    }
}

/// Python's `_NOTIFICATION_SOURCE`, the `lc_source` of a task notification.
const NOTIFICATION_SOURCE: &str = "async_subagent";

fn parse<T: for<'de> Deserialize<'de>>(args: Value) -> Result<T> {
    serde_json::from_value(args)
        .map_err(|e| Error::InvalidInput(format!("arguments do not match the schema: {e}")))
}

fn report(info: &AsyncTaskInfo) -> Result<ToolOutput> {
    let text = serde_json::to_string(info).map_err(|e| Error::Tool(e.to_string()))?;
    Ok(ToolOutput::from(text))
}

#[async_trait]
impl AgentTool for AsyncTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value, runtime: ToolRuntime) -> Result<ToolOutput> {
        // Python answers the model with text when a task or type is unknown.
        ToolOutput::answer_tool_errors(self.run(args, runtime).await)
    }
}

impl AsyncTool {
    async fn run(&self, args: Value, runtime: ToolRuntime) -> Result<ToolOutput> {
        let owner = runtime.context.thread_id().map(str::to_owned);
        let registry = &self.registry;
        match self.kind {
            Kind::Start => {
                let start: Start = parse(args)?;
                let agent = registry.agents.get(&start.subagent_type).ok_or_else(|| {
                    let names: Vec<_> = registry.agents.keys().map(String::as_str).collect();
                    Error::Tool(format!("unknown subagent; available: {}", names.join(", ")))
                })?;
                let task_id = format!("{:032x}", fastrand::u128(..));
                let info = AsyncTaskInfo {
                    thread_id: format!("async-{task_id}"),
                    task_id: task_id.clone(),
                    subagent_type: start.subagent_type,
                    status: AsyncStatus::Running,
                    result: None,
                };
                let mut tasks = lock(&registry.shared.tasks);
                running_below_limit(&tasks, registry.max_running)?;
                evict(&mut tasks, registry.max_kept);
                tasks.serial += 1;
                let serial = tasks.serial;
                let run = Run { agent, info: &info, owner: &owner, generation: 0 };
                let handle = spawn(&registry.shared, run, start.description, None);
                let entry = Entry {
                    owner,
                    info: info.clone(),
                    handle: Some(handle),
                    queue: VecDeque::new(),
                    generation: 0,
                    serial,
                };
                tasks.entries.insert(task_id, entry);
                drop(tasks);
                report(&info)
            }
            Kind::Check => {
                let ById { task_id } = parse(args)?;
                let mut tasks = lock(&registry.shared.tasks);
                report(&find(&mut tasks, &owner, &task_id)?.info)
            }
            Kind::Update => {
                let Update { task_id, message, strategy } = parse(args)?;
                let mut tasks = lock(&registry.shared.tasks);
                let active = find(&mut tasks, &owner, &task_id)?.info.status.is_active();
                if !active {
                    running_below_limit(&tasks, registry.max_running)?;
                }
                let entry = find(&mut tasks, &owner, &task_id)?;
                if active && strategy == UpdateStrategy::Enqueue {
                    entry.queue.push_back(message);
                    entry.info.status = AsyncStatus::Pending;
                    return report(&entry.info);
                }
                let agent = registry
                    .agents
                    .get(&entry.info.subagent_type)
                    .ok_or_else(|| Error::Tool("the subagent is gone".into()))?;
                entry.generation += 1;
                entry.queue.clear();
                entry.info.status = AsyncStatus::Running;
                entry.info.result = None;
                let previous = entry.handle.take();
                let run =
                    Run { agent, info: &entry.info, owner: &owner, generation: entry.generation };
                entry.handle = Some(spawn(&registry.shared, run, message, previous));
                report(&entry.info)
            }
            Kind::Cancel => {
                let ById { task_id } = parse(args)?;
                let mut tasks = lock(&registry.shared.tasks);
                let entry = find(&mut tasks, &owner, &task_id)?;
                if entry.info.status.is_active() || entry.info.status == AsyncStatus::Waiting {
                    if let Some(handle) = entry.handle.take() {
                        handle.abort();
                    }
                    entry.queue.clear();
                    entry.generation += 1;
                    entry.info.status = AsyncStatus::Cancelled;
                }
                report(&entry.info)
            }
            Kind::List => {
                let List { status } = parse(args)?;
                let tasks = lock(&registry.shared.tasks);
                let mut mine: Vec<&Entry> = tasks
                    .entries
                    .values()
                    .filter(|entry| entry.owner == owner)
                    .filter(|entry| status.is_none_or(|status| entry.info.status == status))
                    .collect();
                mine.sort_by_key(|entry| entry.serial);
                let list: Vec<Value> = mine
                    .iter()
                    .map(|entry| {
                        json!({
                            "task_id": entry.info.task_id,
                            "subagent_type": entry.info.subagent_type,
                            "status": entry.info.status,
                        })
                    })
                    .collect();
                Ok(ToolOutput::from(Value::Array(list).to_string()))
            }
        }
    }
}

/// Tasks of another conversation are reported as unknown, not as forbidden,
/// so their ids cannot be probed.
fn find<'a>(tasks: &'a mut Tasks, owner: &Option<String>, task_id: &str) -> Result<&'a mut Entry> {
    tasks
        .entries
        .get_mut(task_id)
        .filter(|entry| entry.owner == *owner)
        .ok_or_else(|| Error::Tool("unknown task id".into()))
}

fn running_below_limit(tasks: &Tasks, limit: usize) -> Result<()> {
    let running = tasks.entries.values().filter(|entry| entry.info.status.is_active()).count();
    if running >= limit {
        return Err(Error::Tool(format!(
            "{running} tasks are already running; check or cancel one first"
        )));
    }
    Ok(())
}

/// Forgets the oldest inactive tasks once too many are kept.
fn evict(tasks: &mut Tasks, max_kept: usize) {
    while tasks.entries.len() >= max_kept {
        let oldest = tasks
            .entries
            .iter()
            .filter(|(_, entry)| !entry.info.status.is_active())
            .min_by_key(|(_, entry)| entry.serial)
            .map(|(id, _)| id.clone());
        match oldest {
            Some(id) => tasks.entries.remove(&id),
            None => return,
        };
    }
}

/// What a background run needs to know.
struct Run<'a> {
    agent: &'a Agent,
    info: &'a AsyncTaskInfo,
    owner: &'a Option<String>,
    generation: u64,
}

/// One run of the subagent and how it ended.
async fn run_once(
    agent: &Agent,
    thread_id: &str,
    message: String,
    timeout: Option<Duration>,
) -> (AsyncStatus, String) {
    let run = async {
        let config = RunConfig::thread(thread_id.to_owned())?;
        agent.invoke(vec![Message::human(message)], &config).await
    };
    let result = match timeout {
        Some(limit) => match tokio::time::timeout(limit, run).await {
            Ok(result) => result,
            Err(_) => {
                let text = format!("the task took longer than {} seconds", limit.as_secs_f64());
                return (AsyncStatus::Timeout, text);
            }
        },
        None => run.await,
    };
    match result {
        Ok(outcome) => match outcome.finish {
            Finish::Completed => (AsyncStatus::Success, outcome.text()),
            Finish::Interrupted => (AsyncStatus::Waiting, outcome.text()),
            other => (
                AsyncStatus::Interrupted,
                format!("did not finish ({other:?}). {}", outcome.text()),
            ),
        },
        Err(error) => (AsyncStatus::Error, langchain::tools::visible_error(error)),
    }
}

/// Starts the work of a task: the message, then queued instructions. A run
/// it replaces is stopped first.
fn spawn(
    shared: &Arc<Shared>,
    run: Run<'_>,
    first: String,
    previous: Option<JoinHandle<()>>,
) -> JoinHandle<()> {
    let agent = run.agent.clone();
    let shared = Arc::clone(shared);
    let (task_id, thread_id) = (run.info.task_id.clone(), run.info.thread_id.clone());
    let (subagent_type, owner) = (run.info.subagent_type.clone(), run.owner.clone());
    let generation = run.generation;
    tokio::spawn(async move {
        if let Some(previous) = previous {
            previous.abort();
            // The thread is free only once the old run is gone.
            let _ = previous.await;
        }
        let mut message = first;
        loop {
            let (status, text) = run_once(&agent, &thread_id, message, shared.timeout).await;
            let mut tasks = lock(&shared.tasks);
            let Some(entry) = tasks.entries.get_mut(&task_id) else { return };
            if entry.generation != generation {
                return;
            }
            entry.info.result = Some(text);
            if let Some(next) = entry.queue.pop_front() {
                entry.info.status = AsyncStatus::Running;
                message = next;
                continue;
            }
            entry.info.status = status;
            entry.handle = None;
            drop(tasks);
            let event = TaskEvent {
                task_id: task_id.clone(),
                subagent_type: subagent_type.clone(),
                status,
                parent_thread_id: owner.clone(),
            };
            if shared.notify_parent {
                let mut inbox = lock(&shared.inbox);
                let events = inbox.entry(owner.clone()).or_default();
                if events.len() < MAX_INBOX {
                    events.push(event.clone());
                }
            }
            // Nobody may be listening.
            let _ = shared.events.send(event);
            return;
        }
    })
}

//! Python's low-level `Pregel` and `NodeBuilder`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::future::Future;
use std::sync::Arc;
use std::task::Poll;

use futures::FutureExt;
use futures::future::BoxFuture;
use futures::stream::{self, BoxStream, StreamExt};
use langchain_core::{Error, Result};
use langgraph_checkpoint::checkpoint::progress::{
    pull_path, pull_task_id_with, push_path, push_task_id,
};
use langgraph_checkpoint::checkpoint::uuid5;
use langgraph_checkpoint::{
    CHECKPOINT_VERSION, ChannelVersions, Checkpoint, CheckpointConfig, CheckpointMetadata,
    CheckpointSaver, NO_WRITES, Source, ThreadKey, iso_now, next_version, uuid6,
};

use super::delta;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio::sync::mpsc;

use crate::channels::{Channel, Topic, python_repr};
use crate::graph::{RetryPolicy, run_with_retry};
use crate::runtime::{RunConfig, StreamMode};

/// Python's `TASKS` channel, where sends wait for the next step.
const TASKS: &str = "__pregel_tasks";
/// Python's `PUSH` trigger of a task started by a send.
const PUSH: &str = "__pregel_push";
/// Python's `INPUT`, which the task of the input's writes derives from.
const INPUT: &str = "__input__";
/// Channel names Python reserves.
const RESERVED: [&str; 2] = [TASKS, PUSH];

/// A node to run in the next step with an argument of its own, Python's
/// `Send`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Send {
    /// The node.
    pub node: String,
    /// Its input.
    pub arg: Value,
}

impl Send {
    /// Runs `node` with `arg` as its input.
    pub fn new(node: impl Into<String>, arg: Value) -> Self {
        Self { node: node.into(), arg }
    }
}

type NodeFn = Arc<dyn Fn(Value) -> BoxFuture<'static, Result<Value>> + std::marker::Send + Sync>;
type Mapper = Arc<dyn Fn(&Value) -> Result<Value> + std::marker::Send + Sync>;
type SendMapper = Arc<dyn Fn(&Value) -> Result<Vec<Send>> + std::marker::Send + Sync>;

/// What a [`Write`] writes, Python's `ChannelWriteEntry.value` and `mapper`.
#[derive(Clone)]
pub enum WriteValue {
    /// The node's output, Python's `PASSTHROUGH`.
    Output,
    /// A fixed value.
    Fixed(Value),
    /// A function of the node's output.
    Mapped(Mapper),
}

impl fmt::Debug for WriteValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Output => f.write_str("Output"),
            Self::Fixed(value) => f.debug_tuple("Fixed").field(value).finish(),
            Self::Mapped(_) => f.write_str("Mapped(..)"),
        }
    }
}

/// A write of a node after it ran, Python's `ChannelWriteEntry`.
#[derive(Clone, Debug)]
pub struct Write {
    /// The channel.
    pub channel: String,
    /// What is written.
    pub value: WriteValue,
    /// Skip the write when the value is `null`, Python's `skip_none`.
    pub skip_none: bool,
}

/// Where a node reads its input from.
#[derive(Debug, Clone)]
enum Read {
    /// The value of one channel; the node does not run while it is empty.
    One(String),
    /// An object with the values of these channels that are not empty.
    Many(Vec<String>),
}

/// A node of a [`Pregel`] graph, made with [`NodeBuilder`]. Python
/// `PregelNode`.
#[derive(Clone)]
pub struct PregelNode {
    read: Read,
    triggers: Vec<String>,
    stages: Vec<NodeFn>,
    writes: Vec<Write>,
    sends: Vec<SendMapper>,
    retry: Vec<RetryPolicy>,
    tags: Vec<String>,
    metadata: Map<String, Value>,
}

impl fmt::Debug for PregelNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PregelNode")
            .field("read", &self.read)
            .field("triggers", &self.triggers)
            .field("writes", &self.writes)
            .field("tags", &self.tags)
            .finish_non_exhaustive()
    }
}

impl PregelNode {
    /// The channels that start this node.
    pub fn triggers(&self) -> &[String] {
        &self.triggers
    }

    /// Tags of the node, Python's `NodeBuilder.meta(*tags)`.
    pub fn tags(&self) -> &[String] {
        &self.tags
    }

    /// Metadata of the node, Python's `NodeBuilder.meta(**metadata)`.
    pub fn metadata(&self) -> &Map<String, Value> {
        &self.metadata
    }
}

/// Builds a [`PregelNode`], Python's `NodeBuilder`.
///
/// ```
/// use langgraph::channels::LastValue;
/// use langgraph::pregel::{NodeBuilder, Pregel};
/// use langgraph::RunConfig;
/// use serde_json::{json, Value};
/// # #[tokio::main(flavor = "current_thread")]
/// # async fn main() -> langchain_core::Result<()> {
/// let add_one = |x: Value| async move { Ok(json!(x.as_i64().unwrap_or(0) + 1)) };
/// let app = Pregel::new()
///     .add_node("one", NodeBuilder::new().subscribe_only("input").call(add_one).write_to(["output"]))
///     .add_channel("input", LastValue::new())
///     .add_channel("output", LastValue::new())
///     .input_channel("input")
///     .output_channel("output");
/// assert_eq!(app.invoke(json!(2), &RunConfig::default()).await?, json!(3));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct NodeBuilder {
    node: PregelNode,
    problem: Option<String>,
}

impl Default for NodeBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl NodeBuilder {
    /// A node that reads nothing and does nothing yet.
    pub fn new() -> Self {
        Self {
            node: PregelNode {
                read: Read::Many(Vec::new()),
                triggers: Vec::new(),
                stages: Vec::new(),
                writes: Vec::new(),
                sends: Vec::new(),
                retry: Vec::new(),
                tags: Vec::new(),
                metadata: Map::new(),
            },
            problem: None,
        }
    }

    /// Runs when `channel` is updated, with its value as input, Python's
    /// `subscribe_only`.
    #[must_use]
    pub fn subscribe_only(mut self, channel: &str) -> Self {
        match &self.node.read {
            Read::Many(channels) if channels.is_empty() => {
                self.node.read = Read::One(channel.to_owned());
            }
            _ => self.report(
                "Cannot subscribe to single channels when other channels are already subscribed to",
            ),
        }
        self.node.triggers.push(channel.to_owned());
        self
    }

    /// Runs when any of `channels` is updated, with an object of their values
    /// as input, Python's `subscribe_to(*channels)`.
    #[must_use]
    pub fn subscribe_to<'a>(self, channels: impl IntoIterator<Item = &'a str>) -> Self {
        self.subscribe(channels, true)
    }

    /// Runs when any of `channels` is updated; with `read` false they are
    /// not part of the input, Python's `subscribe_to(*channels, read=False)`.
    #[must_use]
    pub fn subscribe<'a>(
        mut self,
        channels: impl IntoIterator<Item = &'a str>,
        read: bool,
    ) -> Self {
        let channels: Vec<String> = channels.into_iter().map(str::to_owned).collect();
        match &mut self.node.read {
            Read::One(_) => {
                self.report("Cannot subscribe to channels when subscribed to a single channel");
            }
            Read::Many(reads) => {
                if read {
                    reads.extend(channels.iter().cloned());
                }
            }
        }
        self.node.triggers.extend(channels);
        self
    }

    /// Also reads `channels` into the input, without being started by them,
    /// Python's `read_from`.
    #[must_use]
    pub fn read_from<'a>(mut self, channels: impl IntoIterator<Item = &'a str>) -> Self {
        match &mut self.node.read {
            Read::One(_) => {
                self.report("Cannot read additional channels when subscribed to single channels");
            }
            Read::Many(reads) => reads.extend(channels.into_iter().map(str::to_owned)),
        }
        self
    }

    /// Runs `node` on the input, or on the output of the function before,
    /// Python's `do`.
    #[must_use]
    pub fn call<F, Fut>(mut self, node: F) -> Self
    where
        F: Fn(Value) -> Fut + std::marker::Send + Sync + 'static,
        Fut: Future<Output = Result<Value>> + std::marker::Send + 'static,
    {
        self.node.stages.push(Arc::new(move |input| node(input).boxed()));
        self
    }

    /// Writes the output to each of `channels`, Python's `write_to(*channels)`.
    #[must_use]
    pub fn write_to<'a>(mut self, channels: impl IntoIterator<Item = &'a str>) -> Self {
        self.node.writes.extend(channels.into_iter().map(|channel| Write {
            channel: channel.to_owned(),
            value: WriteValue::Output,
            skip_none: false,
        }));
        self
    }

    /// Writes `value` to `channel`, Python's `write_to(channel=value)`.
    #[must_use]
    pub fn write_value(mut self, channel: &str, value: Value) -> Self {
        self.node.writes.push(Write {
            channel: channel.to_owned(),
            value: WriteValue::Fixed(value),
            skip_none: false,
        });
        self
    }

    /// Writes what `mapper` makes of the output to `channel`, Python's
    /// `write_to(channel=callable)`.
    #[must_use]
    pub fn write_mapped(
        mut self,
        channel: &str,
        mapper: impl Fn(&Value) -> Result<Value> + std::marker::Send + Sync + 'static,
    ) -> Self {
        self.node.writes.push(Write {
            channel: channel.to_owned(),
            value: WriteValue::Mapped(Arc::new(mapper)),
            skip_none: false,
        });
        self
    }

    /// Adds a write, Python's `write_to(ChannelWriteEntry(...))`.
    #[must_use]
    pub fn write(mut self, write: Write) -> Self {
        self.node.writes.push(write);
        self
    }

    /// Sends what `sends` makes of the output, Python's `Send` writes: each
    /// runs its node with its argument in the next step.
    #[must_use]
    pub fn write_sends(
        mut self,
        sends: impl Fn(&Value) -> Result<Vec<Send>> + std::marker::Send + Sync + 'static,
    ) -> Self {
        self.node.sends.push(Arc::new(sends));
        self
    }

    /// Adds tags and metadata, Python's `meta`.
    #[must_use]
    pub fn meta<'a>(
        mut self,
        tags: impl IntoIterator<Item = &'a str>,
        metadata: impl IntoIterator<Item = (String, Value)>,
    ) -> Self {
        self.node.tags.extend(tags.into_iter().map(str::to_owned));
        self.node.metadata.extend(metadata);
        self
    }

    /// Retries failures with these policies, Python's `add_retry_policies`.
    #[must_use]
    pub fn add_retry_policies(mut self, policies: impl IntoIterator<Item = RetryPolicy>) -> Self {
        self.node.retry.extend(policies);
        self
    }

    /// The node, Python's `build`. Fails for the mistakes Python raises on.
    pub fn build(self) -> Result<PregelNode> {
        match self.problem {
            Some(problem) => Err(Error::Value(problem)),
            None => Ok(self.node),
        }
    }

    fn report(&mut self, problem: &str) {
        self.problem.get_or_insert_with(|| problem.to_owned());
    }
}

/// Channels named by a [`Pregel`] for input or output: one channel, whose
/// value is the input or output, or several, as an object.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Keys {
    One(String),
    Many(Vec<String>),
}

impl Default for Keys {
    fn default() -> Self {
        Self::Many(Vec::new())
    }
}

impl Keys {
    fn contains(&self, channel: &str) -> bool {
        match self {
            Self::One(key) => key == channel,
            Self::Many(keys) => keys.iter().any(|key| key == channel),
        }
    }

    fn repr(&self) -> String {
        match self {
            Self::One(key) => key.clone(),
            Self::Many(keys) => {
                python_repr(&Value::Array(keys.iter().cloned().map(Value::String).collect()))
            }
        }
    }
}

/// A chunk of a [`Pregel`] stream.
#[derive(Debug, Clone, PartialEq)]
pub struct PregelOutput {
    /// [`StreamMode::Values`] or [`StreamMode::Updates`].
    pub mode: StreamMode,
    /// The output channels after a step that changed them, or
    /// `{node: what it wrote}` for each task of a step.
    pub data: Value,
}

/// A graph of nodes that communicate through channels, Python's low-level
/// `langgraph.pregel.Pregel`.
///
/// Each step runs every node that one of its subscribed channels started
/// (a newer version than the node saw), and every [`Send`] of the step
/// before. Writes of a step are applied together at its end through the
/// channels' [`update`](Channel::update), in the order of the tasks; the run
/// ends when no node is started. The input is written to the input
/// channels; the output is read from the output channels. With a
/// checkpointer, each step is saved, and a run on a thread starts from its
/// latest checkpoint.
#[derive(Clone, Default)]
pub struct Pregel {
    nodes: BTreeMap<String, PregelNode>,
    channels: BTreeMap<String, Box<dyn Channel>>,
    input: Keys,
    output: Keys,
    checkpointer: Option<Arc<dyn CheckpointSaver>>,
    retry: Vec<RetryPolicy>,
    problem: Option<String>,
}

impl fmt::Debug for Pregel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Pregel")
            .field("nodes", &self.nodes)
            .field("channels", &self.channels)
            .field("input", &self.input)
            .field("output", &self.output)
            .finish_non_exhaustive()
    }
}

/// The state of a run between steps: Python's loop over a checkpoint.
struct Run {
    channels: BTreeMap<String, Box<dyn Channel>>,
    versions: ChannelVersions,
    seen: BTreeMap<String, ChannelVersions>,
    step: i64,
    stop: i64,
    checkpoint_id: Option<String>,
    saved_versions: ChannelVersions,
    /// Python's `counters_since_delta_snapshot` of the delta channels.
    counters: delta::Counters,
    /// Delta channels the next checkpoint snapshots whatever their counters
    /// say.
    forced: BTreeSet<String>,
}

/// A task's name, triggers and writes, as `apply_writes` takes them.
type TaskWrites = (String, Vec<String>, Vec<(String, Value)>);

/// A task of a step.
struct PlannedTask {
    name: String,
    input: Value,
    triggers: Vec<String>,
}

impl Pregel {
    /// An empty graph.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a node, Python's `nodes={name: NodeBuilder}`.
    #[must_use]
    pub fn add_node(mut self, name: impl Into<String>, node: NodeBuilder) -> Self {
        let name = name.into();
        match node.build() {
            Ok(node) => {
                self.nodes.insert(name, node);
            }
            Err(error) => self.report(error.to_string()),
        }
        self
    }

    /// Adds a channel, Python's `channels={name: channel}`.
    #[must_use]
    pub fn add_channel(
        mut self,
        name: impl Into<String>,
        mut channel: impl Channel + 'static,
    ) -> Self {
        let name = name.into();
        channel.set_key(&name);
        self.channels.insert(name, Box::new(channel));
        self
    }

    /// The input is written to this channel, Python's `input_channels="x"`.
    #[must_use]
    pub fn input_channel(mut self, channel: &str) -> Self {
        self.input = Keys::One(channel.to_owned());
        self
    }

    /// The input is an object whose keys are written to these channels,
    /// Python's `input_channels=[...]`.
    #[must_use]
    pub fn input_channels<'a>(mut self, channels: impl IntoIterator<Item = &'a str>) -> Self {
        self.input = Keys::Many(channels.into_iter().map(str::to_owned).collect());
        self
    }

    /// The output is the value of this channel, Python's
    /// `output_channels="x"`.
    #[must_use]
    pub fn output_channel(mut self, channel: &str) -> Self {
        self.output = Keys::One(channel.to_owned());
        self
    }

    /// The output is an object with the values of these channels, Python's
    /// `output_channels=[...]`.
    #[must_use]
    pub fn output_channels<'a>(mut self, channels: impl IntoIterator<Item = &'a str>) -> Self {
        self.output = Keys::Many(channels.into_iter().map(str::to_owned).collect());
        self
    }

    /// Saves each step, Python's `checkpointer=`. Runs then need a thread.
    #[must_use]
    pub fn checkpointer(mut self, saver: Arc<dyn CheckpointSaver>) -> Self {
        self.checkpointer = Some(saver);
        self
    }

    /// Retries failing nodes that have no policy of their own, Python's
    /// `retry_policy=`.
    #[must_use]
    pub fn retry_policy(mut self, policy: RetryPolicy) -> Self {
        self.retry = vec![policy];
        self
    }

    fn report(&mut self, problem: String) {
        self.problem.get_or_insert(problem);
    }

    /// Python's `validate_graph`.
    fn validate(&self) -> Result<()> {
        if let Some(problem) = &self.problem {
            return Err(Error::Value(problem.clone()));
        }
        let known = || {
            let names: Vec<Value> = self.channels.keys().cloned().map(Value::String).collect();
            let repr = python_repr(&Value::Array(names));
            repr.chars().take(100).collect::<String>()
        };
        let invalid = |message: String| Err(Error::Value(message));
        for channel in self.channels.keys() {
            if RESERVED.contains(&channel.as_str()) {
                return invalid(format!("Channel name '{channel}' is reserved"));
            }
        }
        let mut subscribed = BTreeSet::new();
        for (name, node) in &self.nodes {
            if RESERVED.contains(&name.as_str()) {
                return invalid(format!("Node name '{name}' is reserved"));
            }
            subscribed.extend(node.triggers.iter().cloned());
            let reads = match &node.read {
                Read::One(channel) => vec![channel],
                Read::Many(channels) => channels.iter().collect(),
            };
            for channel in reads {
                if !self.channels.contains_key(channel) {
                    return invalid(format!(
                        "Node {name} reads channel '{channel}' not in known channels: '{}'",
                        known()
                    ));
                }
            }
        }
        for channel in &subscribed {
            if !self.channels.contains_key(channel) {
                return invalid(format!(
                    "Subscribed channel '{channel}' not in known channels: '{}'",
                    known()
                ));
            }
        }
        match &self.input {
            Keys::One(channel) => {
                if !self.channels.contains_key(channel) {
                    return invalid(format!(
                        "Input channel '{channel}' not in known channels: '{}'",
                        known()
                    ));
                }
                if !subscribed.contains(channel) {
                    return invalid(format!(
                        "Input channel {channel} is not subscribed to by any node"
                    ));
                }
            }
            Keys::Many(channels) => {
                if let Some(channel) = channels.iter().find(|c| !self.channels.contains_key(*c)) {
                    return invalid(format!("Input channel '{channel}' not in '{}'", known()));
                }
                if channels.iter().all(|channel| !subscribed.contains(channel)) {
                    return invalid(format!(
                        "None of the input channels {} are subscribed to by any node",
                        self.input.repr()
                    ));
                }
            }
        }
        let outputs = match &self.output {
            Keys::One(channel) => vec![channel],
            Keys::Many(channels) => channels.iter().collect(),
        };
        for channel in outputs {
            if !self.channels.contains_key(channel) {
                return invalid(format!(
                    "Output channel '{channel}' not in known channels: '{}'",
                    known()
                ));
            }
        }
        Ok(())
    }

    /// Runs the graph on `input` and returns the value of the output
    /// channels after the last step that changed them (`null` if none did),
    /// Python's `invoke`.
    pub async fn invoke(&self, input: Value, config: &RunConfig) -> Result<Value> {
        self.invoke_with_output(input, config, None).await
    }

    /// Like [`invoke`](Self::invoke), reading these channels as the output,
    /// Python's `invoke(..., output_keys=[...])`.
    pub async fn invoke_with_output_keys<'a>(
        &self,
        input: Value,
        config: &RunConfig,
        output_keys: impl IntoIterator<Item = &'a str>,
    ) -> Result<Value> {
        let keys = Keys::Many(output_keys.into_iter().map(str::to_owned).collect());
        self.invoke_with_output(input, config, Some(keys)).await
    }

    async fn invoke_with_output(
        &self,
        input: Value,
        config: &RunConfig,
        output: Option<Keys>,
    ) -> Result<Value> {
        let mut latest = Value::Null;
        let mut emit = |chunk: PregelOutput| {
            if chunk.mode == StreamMode::Values {
                latest = chunk.data;
            }
        };
        self.execute(input, config, output.as_ref(), &[StreamMode::Values], &mut emit).await?;
        Ok(latest)
    }

    /// Runs the graph once for each input, Python's `batch`.
    pub async fn batch(&self, inputs: Vec<Value>, config: &RunConfig) -> Result<Vec<Value>> {
        futures::future::try_join_all(inputs.into_iter().map(|input| self.invoke(input, config)))
            .await
    }

    /// Runs the graph and yields what `modes` ask for, Python's `stream`:
    /// [`StreamMode::Values`] and [`StreamMode::Updates`].
    pub fn stream(
        &self,
        input: Value,
        config: RunConfig,
        modes: &[StreamMode],
    ) -> BoxStream<'static, Result<PregelOutput>> {
        let (sender, mut chunks) = mpsc::unbounded_channel();
        let graph = self.clone();
        let modes = modes.to_vec();
        let mut run = Some(
            async move {
                let mut emit = |chunk: PregelOutput| {
                    let _ = sender.send(chunk);
                };
                graph.execute(input, &config, None, &modes, &mut emit).await
            }
            .boxed(),
        );
        stream::poll_fn(move |cx| {
            if let Poll::Ready(Some(chunk)) = chunks.poll_recv(cx) {
                return Poll::Ready(Some(Ok(chunk)));
            }
            let Some(running) = run.as_mut() else { return Poll::Ready(None) };
            match running.poll_unpin(cx) {
                Poll::Ready(result) => {
                    run = None;
                    match chunks.try_recv() {
                        // Chunks sent before the end come first; the result
                        // is only an error or nothing.
                        Ok(chunk) => {
                            if let Err(error) = result {
                                return Poll::Ready(Some(Err(error)));
                            }
                            Poll::Ready(Some(Ok(chunk)))
                        }
                        Err(_) => Poll::Ready(result.err().map(Err)),
                    }
                }
                Poll::Pending => Poll::Pending,
            }
        })
        .boxed()
    }

    fn thread<'a>(&self, config: &'a RunConfig) -> Result<Option<&'a ThreadKey>> {
        match (&self.checkpointer, &config.thread) {
            (Some(_), Some(key)) => Ok(Some(key)),
            (Some(_), None) => {
                Err(Error::Config("the graph has a checkpointer, so the run needs a thread".into()))
            }
            (None, _) => Ok(None),
        }
    }

    /// Python's loop: `_first`, then `tick` and `after_tick` until done.
    async fn execute(
        &self,
        input: Value,
        config: &RunConfig,
        output: Option<&Keys>,
        modes: &[StreamMode],
        emit: &mut (dyn FnMut(PregelOutput) + std::marker::Send),
    ) -> Result<()> {
        self.validate()?;
        let output = output.unwrap_or(&self.output);
        let limit = i64::try_from(config.step_limit()?).unwrap_or(i64::MAX);
        let key = self.thread(config)?;
        let mut run = self.load(key).await?;
        run.stop = run.step.saturating_add(limit).saturating_add(1);
        let writes = self.map_input(input)?;
        if !writes.is_empty() {
            // Unfinished tasks of the checkpoint are dropped; their triggers
            // count as seen.
            let discarded = self.prepare(&run)?;
            let mut tasks: Vec<TaskWrites> =
                discarded.into_iter().map(|task| (task.name, task.triggers, Vec::new())).collect();
            // Python: the input's writes to delta channels are stored on
            // the checkpoint the run starts from, under a task of their own;
            // without one, the input checkpoint snapshots them.
            let delta_input: Vec<(String, Value)> =
                writes.iter().filter(|(channel, _)| self.is_delta(channel)).cloned().collect();
            if !delta_input.is_empty() {
                match (&self.checkpointer, key, &run.checkpoint_id) {
                    (Some(saver), Some(key), Some(id)) => {
                        let config = CheckpointConfig::from_key(key, Some(id.clone()));
                        let task_id = uuid5(id, INPUT);
                        saver.put_writes(&config, &delta_input, &task_id, "").await?;
                    }
                    _ => run.forced.extend(delta_input.into_iter().map(|(channel, _)| channel)),
                }
            }
            tasks.push(("__input__".to_owned(), Vec::new(), writes));
            self.apply_writes(&mut run, tasks)?;
            self.save(&mut run, key, Source::Input).await?;
        } else if run.checkpoint_id.is_none() {
            return Err(Error::Value(format!("Received no input for {}", self.input.repr())));
        }
        loop {
            if run.step > run.stop {
                return Err(super::run::recursion_error(
                    usize::try_from(limit).unwrap_or(usize::MAX),
                ));
            }
            let tasks = self.prepare(&run)?;
            if tasks.is_empty() {
                return Ok(());
            }
            let outputs =
                futures::future::try_join_all(tasks.iter().map(|task| self.run_task(task))).await?;
            self.put_task_writes(&run, key, &tasks, &outputs).await?;
            if modes.contains(&StreamMode::Updates) {
                for (task, writes) in tasks.iter().zip(&outputs) {
                    if writes.is_empty() {
                        continue;
                    }
                    let update = update_chunk(output, writes);
                    let data = Value::Object(Map::from_iter([(task.name.clone(), update)]));
                    emit(PregelOutput { mode: StreamMode::Updates, data });
                }
            }
            // Python's `map_output_values`: only after a step that wrote to
            // an output channel and changed one.
            let wrote_output =
                outputs.iter().flatten().any(|(channel, _)| output.contains(channel));
            let applied = tasks
                .into_iter()
                .zip(outputs)
                .map(|(task, writes)| (task.name, task.triggers, writes))
                .collect();
            let updated = self.apply_writes(&mut run, applied)?;
            if modes.contains(&StreamMode::Values)
                && wrote_output
                && updated.iter().any(|c| output.contains(c))
            {
                emit(PregelOutput { mode: StreamMode::Values, data: read(&run.channels, output) });
            }
            self.save(&mut run, key, Source::Loop).await?;
        }
    }

    /// Python's `map_input`.
    fn map_input(&self, input: Value) -> Result<Vec<(String, Value)>> {
        if input.is_null() {
            return Ok(Vec::new());
        }
        match &self.input {
            Keys::One(channel) => Ok(vec![(channel.clone(), input)]),
            Keys::Many(channels) => {
                let Value::Object(map) = input else {
                    return Err(Error::Value(format!(
                        "Expected chunk to be a dict, got {}",
                        json_type(&input)
                    )));
                };
                Ok(map
                    .into_iter()
                    .filter(|(key, _)| {
                        let known = channels.contains(key);
                        if !known {
                            tracing::warn!("Input channel {key} not found in {channels:?}");
                        }
                        known
                    })
                    .collect())
            }
        }
    }

    /// The latest checkpoint of the thread, or empty channels.
    async fn load(&self, key: Option<&ThreadKey>) -> Result<Run> {
        let mut channels: BTreeMap<String, Box<dyn Channel>> = self
            .channels
            .iter()
            .map(|(name, channel)| Ok((name.clone(), channel.from_checkpoint(None)?)))
            .collect::<Result<_>>()?;
        let mut tasks = Topic::new();
        tasks.set_key(TASKS);
        channels.insert(TASKS.to_owned(), Box::new(tasks));
        let mut run = Run {
            channels,
            versions: ChannelVersions::new(),
            seen: BTreeMap::new(),
            step: -1,
            stop: 0,
            checkpoint_id: None,
            saved_versions: ChannelVersions::new(),
            counters: delta::Counters::new(),
            forced: BTreeSet::new(),
        };
        let (Some(saver), Some(key)) = (&self.checkpointer, key) else { return Ok(run) };
        let Some(saved) = saver.get_tuple(&CheckpointConfig::from_key(key, None)).await? else {
            return Ok(run);
        };
        let values = &saved.checkpoint.channel_values;
        // Delta channels with a version and no stored value are rebuilt
        // from the writes stored on the checkpoints before, Python's
        // `channels_from_checkpoint`.
        let replay: Vec<String> = run
            .channels
            .iter()
            .filter(|(name, channel)| {
                channel.replays_writes()
                    && !values.contains_key(*name)
                    && saved.checkpoint.channel_versions.contains_key(*name)
            })
            .map(|(name, _)| name.clone())
            .collect();
        let mut histories = if replay.is_empty() {
            BTreeMap::new()
        } else {
            saver.get_delta_channel_history(&saved.config, &replay).await?
        };
        for (name, channel) in &mut run.channels {
            *channel = match histories.remove(name) {
                Some(history) => channel.replay(
                    history.seed,
                    history.writes.into_iter().map(|(_, _, value)| value).collect(),
                )?,
                None => channel.from_checkpoint(values.get(name).cloned())?,
            };
        }
        run.counters = delta::counters(&saved.metadata);
        run.versions = saved.checkpoint.channel_versions.clone();
        run.saved_versions = run.versions.clone();
        run.seen = saved.checkpoint.versions_seen.clone();
        run.step = saved.metadata.step.unwrap_or(-1) + 1;
        run.checkpoint_id = Some(saved.checkpoint.id);
        Ok(run)
    }

    /// Python's `prepare_next_tasks`: sends of the step before, then nodes
    /// (by name) with a subscribed channel that has a version they have not
    /// seen and a value.
    fn prepare(&self, run: &Run) -> Result<Vec<PlannedTask>> {
        let mut tasks = Vec::new();
        if let Some(Value::Array(sends)) = run.channels.get(TASKS).and_then(|tasks| tasks.get()) {
            for send in sends {
                let Ok(send) = Send::deserialize(&send) else {
                    tracing::warn!("Ignoring invalid packet type in pending sends");
                    continue;
                };
                if !self.nodes.contains_key(&send.node) {
                    tracing::warn!("Ignoring unknown node name {} in pending sends", send.node);
                    continue;
                }
                tasks.push(PlannedTask {
                    name: send.node,
                    input: send.arg,
                    triggers: vec![PUSH.to_owned()],
                });
            }
        }
        if run.versions.is_empty() {
            return Ok(tasks);
        }
        let null = String::new();
        for (name, node) in &self.nodes {
            let seen = run.seen.get(name);
            let triggered = node.triggers.iter().any(|channel| {
                let available = run.channels.get(channel).is_some_and(|c| c.is_available());
                available
                    && match seen {
                        None => true,
                        Some(seen) => {
                            run.versions.get(channel).unwrap_or(&null)
                                > seen.get(channel).unwrap_or(&null)
                        }
                    }
            });
            if !triggered {
                continue;
            }
            let input = match &node.read {
                Read::One(channel) => match run.channels.get(channel).and_then(|c| c.get()) {
                    Some(value) => value,
                    None => continue,
                },
                Read::Many(channels) => Value::Object(
                    channels
                        .iter()
                        .filter_map(|channel| {
                            Some((channel.clone(), run.channels.get(channel)?.get()?))
                        })
                        .collect(),
                ),
            };
            let mut triggers = node.triggers.clone();
            triggers.sort();
            tasks.push(PlannedTask { name: name.clone(), input, triggers });
        }
        Ok(tasks)
    }

    /// Runs a task: its functions in order, with retries, then its writes.
    async fn run_task(&self, task: &PlannedTask) -> Result<Vec<(String, Value)>> {
        let node = self
            .nodes
            .get(&task.name)
            .ok_or_else(|| Error::InvalidInput(format!("unknown node {}", task.name)))?;
        let policies = if node.retry.is_empty() { &self.retry } else { &node.retry };
        let output = run_with_retry(policies, || {
            let stages = node.stages.clone();
            let input = task.input.clone();
            async move {
                let mut value = input;
                for stage in stages {
                    value = stage(value).await?;
                }
                Ok(value)
            }
        })
        .await?;
        let mut writes = Vec::new();
        for write in &node.writes {
            let value = match &write.value {
                WriteValue::Output => output.clone(),
                WriteValue::Fixed(value) => value.clone(),
                WriteValue::Mapped(mapper) => mapper(&output)?,
            };
            if write.skip_none && value.is_null() {
                continue;
            }
            writes.push((write.channel.clone(), value));
        }
        for sends in &node.sends {
            for send in sends(&output)? {
                let send = serde_json::to_value(send)
                    .map_err(|e| Error::InvalidInput(format!("a send is not JSON: {e}")))?;
                writes.push((TASKS.to_owned(), send));
            }
        }
        Ok(writes)
    }

    /// Python's `apply_writes`. Returns the channels that changed and have
    /// a value.
    fn apply_writes(&self, run: &mut Run, mut tasks: Vec<TaskWrites>) -> Result<BTreeSet<String>> {
        // Python sorts the tasks by path: nodes started by channels (by
        // name, as planned) before sends (in their order).
        tasks.sort_by_key(|(_, triggers, _)| triggers.iter().any(|trigger| trigger == PUSH));
        let bump_step = tasks.iter().any(|(_, triggers, _)| !triggers.is_empty());
        for (name, triggers, _) in &tasks {
            let seen = run.seen.entry(name.clone()).or_default();
            for channel in triggers {
                if let Some(version) = run.versions.get(channel) {
                    seen.insert(channel.clone(), version.clone());
                }
            }
        }
        let highest = run.versions.values().max().cloned();
        let next = match &self.checkpointer {
            Some(saver) => saver.get_next_version(highest.as_deref()),
            None => next_version(highest.as_deref()),
        };
        let consumed: BTreeSet<&String> = tasks
            .iter()
            .flat_map(|(_, triggers, _)| triggers)
            .filter(|channel| !RESERVED.contains(&channel.as_str()))
            .collect();
        for channel in consumed {
            if let Some(found) = run.channels.get_mut(channel)
                && found.consume()
            {
                run.versions.insert(channel.clone(), next.clone());
            }
        }
        let mut pending: BTreeMap<String, Vec<Value>> = BTreeMap::new();
        for (name, _, writes) in tasks {
            for (channel, value) in writes {
                if run.channels.contains_key(&channel) {
                    pending.entry(channel).or_default().push(value);
                } else {
                    tracing::warn!("Task {name} wrote to unknown channel {channel}, ignoring it.");
                }
            }
        }
        let mut updated = BTreeSet::new();
        // Python applies the writes in the order the channels were first
        // written; channels are independent, so the order does not matter.
        for (channel, values) in pending {
            if let Some(found) = run.channels.get_mut(&channel)
                && found.update(values)?
            {
                run.versions.insert(channel.clone(), next.clone());
                if found.is_available() {
                    updated.insert(channel);
                }
            }
        }
        if bump_step {
            for (name, channel) in &mut run.channels {
                if channel.is_available() && !updated.contains(name) && channel.update(Vec::new())?
                {
                    run.versions.insert(name.clone(), next.clone());
                    if channel.is_available() {
                        updated.insert(name.clone());
                    }
                }
            }
        }
        // Tentatively the last step: no node is started by a changed channel.
        let triggers: BTreeSet<&String> =
            self.nodes.values().flat_map(|node| &node.triggers).collect();
        if bump_step && updated.iter().all(|channel| !triggers.contains(channel)) {
            for (name, channel) in &mut run.channels {
                if channel.finish() {
                    run.versions.insert(name.clone(), next.clone());
                    if channel.is_available() {
                        updated.insert(name.clone());
                    }
                }
            }
        }
        Ok(updated)
    }

    /// Whether `channel` is a delta channel.
    fn is_delta(&self, channel: &str) -> bool {
        self.channels.get(channel).is_some_and(|channel| channel.snapshot_frequency().is_some())
    }

    /// Python's `put_writes` of each task of a step on the checkpoint it
    /// runs at, under Python's task identifiers and paths; a task that
    /// wrote nothing writes `NO_WRITES`.
    async fn put_task_writes(
        &self,
        run: &Run,
        key: Option<&ThreadKey>,
        tasks: &[PlannedTask],
        outputs: &[Vec<(String, Value)>],
    ) -> Result<()> {
        let (Some(saver), Some(key), Some(id)) = (&self.checkpointer, key, &run.checkpoint_id)
        else {
            return Ok(());
        };
        let config = CheckpointConfig::from_key(key, Some(id.clone()));
        let mut sent = 0;
        for (task, writes) in tasks.iter().zip(outputs) {
            let (task_id, path) = if task.triggers.iter().any(|trigger| trigger == PUSH) {
                sent += 1;
                (
                    push_task_id(id, &key.namespace, run.step, &task.name, sent - 1),
                    push_path(sent - 1),
                )
            } else {
                let id = pull_task_id_with(
                    CHECKPOINT_VERSION,
                    id,
                    &key.namespace,
                    run.step,
                    &task.name,
                    &task.triggers,
                );
                (id, pull_path(&task.name))
            };
            let writes = if writes.is_empty() {
                vec![(NO_WRITES.to_owned(), Value::Null)]
            } else {
                writes.clone()
            };
            saver.put_writes(&config, &writes, &task_id, &path).await?;
        }
        Ok(())
    }

    /// Python's `_put_checkpoint`: saves the channels (with a checkpointer)
    /// and moves to the next step.
    async fn save(&self, run: &mut Run, key: Option<&ThreadKey>, source: Source) -> Result<()> {
        if let (Some(saver), Some(key)) = (&self.checkpointer, key) {
            // Python's counters and cadence of delta channels: one that is
            // due, or forced, stores a snapshot; the others are rebuilt from
            // the writes stored on the checkpoints before.
            let deltas: Vec<(String, usize)> = run
                .channels
                .iter()
                .filter_map(|(name, channel)| Some((name.clone(), channel.snapshot_frequency()?)))
                .collect();
            let updated: BTreeSet<String> = run
                .versions
                .iter()
                .filter(|(name, version)| run.saved_versions.get(*name) != Some(*version))
                .map(|(name, _)| name.clone())
                .collect();
            let mut counters =
                delta::next_counters(&run.counters, deltas.iter().map(|(name, _)| name), &updated);
            let mut snapshots = delta::due(
                deltas.iter().map(|(name, frequency)| (name, *frequency)),
                &counters,
                &run.versions,
            );
            snapshots.extend(std::mem::take(&mut run.forced));
            let next = saver.get_next_version(run.versions.values().max().map(String::as_str));
            for name in &snapshots {
                counters.insert(name.clone(), (0, 0));
                // A snapshot of a channel whose version did not move bumps it,
                // so that `put` stores it.
                if run.versions.get(name) == run.saved_versions.get(name)
                    && run.versions.contains_key(name)
                {
                    run.versions.insert(name.clone(), next.clone());
                }
            }
            run.counters = counters;
            let mut values = Map::new();
            for (name, channel) in &run.channels {
                if channel.snapshot_frequency().is_some() && !snapshots.contains(name) {
                    continue;
                }
                let saved = channel.saved();
                if let Some(value) = saved {
                    values.insert(name.clone(), value);
                }
            }
            let new_versions: ChannelVersions = run
                .versions
                .iter()
                .filter(|(name, version)| run.saved_versions.get(*name) != Some(*version))
                .map(|(name, version)| (name.clone(), version.clone()))
                .collect();
            let checkpoint = Checkpoint {
                v: CHECKPOINT_VERSION,
                id: uuid6(run.step),
                ts: iso_now(),
                channel_values: values,
                channel_versions: run.versions.clone(),
                versions_seen: run.seen.clone(),
                updated_channels: Some(new_versions.keys().cloned().collect()),
            };
            let mut metadata = CheckpointMetadata {
                source: Some(source),
                step: Some(run.step),
                parents: Some(BTreeMap::new()),
                ..CheckpointMetadata::default()
            };
            delta::set_counters(&mut metadata, &run.counters);
            let config = CheckpointConfig::from_key(key, run.checkpoint_id.clone());
            saver.put(&config, &checkpoint, &metadata, &new_versions).await?;
            run.checkpoint_id = Some(checkpoint.id);
            run.saved_versions = run.versions.clone();
        }
        run.step += 1;
        Ok(())
    }
}

/// Python's `read_channels` of the output channels.
fn read(channels: &BTreeMap<String, Box<dyn Channel>>, keys: &Keys) -> Value {
    match keys {
        Keys::One(key) => channels.get(key).and_then(|c| c.get()).unwrap_or(Value::Null),
        Keys::Many(keys) => Value::Object(
            keys.iter().filter_map(|key| Some((key.clone(), channels.get(key)?.get()?))).collect(),
        ),
    }
}

/// Python's `map_output_updates` for one task that wrote something: what
/// it wrote to the output channels, `null` for nothing, a list when one
/// channel was written more than once.
fn update_chunk(output: &Keys, writes: &[(String, Value)]) -> Value {
    let values: Vec<Value> = match output {
        Keys::One(key) => writes
            .iter()
            .filter(|(channel, _)| channel == key)
            .map(|(_, value)| value.clone())
            .collect(),
        Keys::Many(keys) => {
            let written: Vec<&(String, Value)> =
                writes.iter().filter(|(channel, _)| keys.contains(channel)).collect();
            let repeated = written.iter().enumerate().any(|(index, (channel, _))| {
                written[..index].iter().any(|(earlier, _)| earlier == channel)
            });
            if written.is_empty() {
                Vec::new()
            } else if repeated {
                written
                    .into_iter()
                    .map(|(channel, value)| {
                        Value::Object(Map::from_iter([(channel.clone(), value.clone())]))
                    })
                    .collect()
            } else {
                vec![Value::Object(
                    written.into_iter().map(|(c, v)| (c.clone(), v.clone())).collect(),
                )]
            }
        }
    };
    match values.len() {
        0 => Value::Null,
        1 => values.into_iter().next().unwrap_or(Value::Null),
        _ => Value::Array(values),
    }
}

/// Python's `type(value).__name__` of a JSON value.
fn json_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(number) if number.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

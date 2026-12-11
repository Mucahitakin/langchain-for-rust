//! Building and validating.

use std::collections::{BTreeSet, HashMap};
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use futures::FutureExt;
use futures::future::BoxFuture;
use langchain_core::{Error, Result};
use langgraph_checkpoint::{Cache, CheckpointSaver, Store};
use serde::de::DeserializeOwned;

use super::schema::{Resolved, StateSchema, field_names, select};
use super::subgraph::{Persistence, Subgraph};
use super::{END, Graph, Inner, RetryPolicy, START, State, TimeoutPolicy};
use crate::runtime::{Command, Context, NodeError, Route, StreamTransformerFactory, to_json};

pub(crate) type NodeFn<S> = dyn Fn(Arc<S>, Context) -> BoxFuture<'static, Result<Command<<S as State>::Update>>>
    + Send
    + Sync;

/// An error handler as [`StateGraph::on_error`] takes it, made into a node
/// function.
type HandlerFn<S> = Arc<NodeFn<S>>;

/// Python's name of the error handler of a node, `__error_handler__{node}`.
pub(crate) fn error_handler_name(node: &str) -> String {
    format!("__error_handler__{node}")
}

/// Python's `_DEFAULT_ERROR_HANDLER_NODE`.
pub(crate) const DEFAULT_ERROR_HANDLER: &str = "__default_error_handler__";

/// How a node runs. Build it with the methods below.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct NodeOptions {
    /// Retry policies, Python `retry_policy`: the first one whose `retry_on`
    /// accepts an error decides. Empty by default: one attempt.
    pub retry: Vec<RetryPolicy>,
    /// Time limits of one attempt, Python's `timeout=` (a number is a
    /// [`TimeoutPolicy::run_timeout`]).
    pub timeout: Option<TimeoutPolicy>,
    /// Wait until no other node is scheduled, as the last step of a fan-out.
    pub defer: bool,
    /// Reuse the result of an earlier run on the same state and argument.
    pub cache: Option<CachePolicy>,
    /// The nodes a [`Command`] of this node may go to, Python's
    /// `add_node(destinations=...)`: each with the label of its edge, if
    /// any. Only for checks and drawings; the node may go anywhere.
    pub destinations: Vec<(String, Option<String>)>,
    /// Metadata of the node, Python's `add_node(metadata=...)`: shown in
    /// drawings ([`Graph::get_graph`](crate::Graph::get_graph)) and given to
    /// the node when it is invoked on its own ([`Graph::node`](crate::Graph::node)).
    pub metadata: Option<serde_json::Map<String, serde_json::Value>>,
}

impl NodeOptions {
    /// Default options: one attempt, no time limit, no cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Retries failures with `retry`, Python `retry_policy=RetryPolicy(...)`.
    /// A policy of LangChain's core
    /// ([`langchain_core::utils::RetryPolicy`]) is converted; see
    /// [`RetryPolicy`]'s `From` implementation.
    #[must_use]
    pub fn retry(mut self, retry: impl Into<RetryPolicy>) -> Self {
        self.retry = vec![retry.into()];
        self
    }

    /// Retries failures with the first of `policies` whose `retry_on`
    /// accepts the error, Python `retry_policy=[...]`.
    #[must_use]
    pub fn retry_policies(mut self, policies: impl IntoIterator<Item = RetryPolicy>) -> Self {
        self.retry = policies.into_iter().collect();
        self
    }

    /// Limits each attempt, Python's `timeout=`: a [`Duration`] caps the
    /// attempt (`run_timeout`), a [`TimeoutPolicy`] may also limit the time
    /// without progress. A limit of zero fails the compile with Python's
    /// `run_timeout must be greater than 0`.
    #[must_use]
    pub fn timeout(mut self, timeout: impl Into<TimeoutPolicy>) -> Self {
        self.timeout = Some(timeout.into());
        self
    }

    /// Holds the node back while other nodes are still scheduled.
    #[must_use]
    pub fn defer(mut self) -> Self {
        self.defer = true;
        self
    }

    /// Declares where a [`Command`] of this node may go, Python's
    /// `destinations=("a", "b")`. For graph drawings and checks only.
    #[must_use]
    pub fn destinations<'a>(mut self, nodes: impl IntoIterator<Item = &'a str>) -> Self {
        self.destinations = nodes.into_iter().map(|node| (node.to_owned(), None)).collect();
        self
    }

    /// Declares where a [`Command`] of this node may go, with the label of
    /// each edge, Python's `destinations={"a": "label"}`.
    #[must_use]
    pub fn labeled_destinations<'a>(
        mut self,
        nodes: impl IntoIterator<Item = (&'a str, &'a str)>,
    ) -> Self {
        self.destinations = nodes
            .into_iter()
            .map(|(node, label)| (node.to_owned(), Some(label.to_owned())))
            .collect();
        self
    }

    /// Sets the node's metadata, Python's `add_node(metadata={...})`.
    #[must_use]
    pub fn metadata(mut self, metadata: serde_json::Map<String, serde_json::Value>) -> Self {
        self.metadata = Some(metadata);
        self
    }

    /// Caches results in the graph's [`CompileOptions::cache`] (for a task,
    /// in that of its entrypoint). Like Python, nothing is cached when the
    /// graph was compiled without a cache.
    #[must_use]
    pub fn cache(mut self, policy: CachePolicy) -> Self {
        self.cache = Some(policy);
        self
    }
}

/// Computes the cache key of a node's input: the argument of a
/// [`Goto::Send`](crate::Goto::Send), or else the whole state, as JSON.
/// Python `CachePolicy.key_func`.
pub type CacheKeyFunc = Arc<dyn Fn(&serde_json::Value) -> String + Send + Sync>;

/// How node results are reused. Python `CachePolicy`.
///
/// Entries live in the namespace `["__pregel_ns_writes", "__dynamic__", node]`
/// under the SHA-256 (Python: xxHash) of what [`key_func`](Self::key_func)
/// returns for the node's input: its [`Goto::Send`](crate::Goto::Send)
/// argument, or else the whole state. By default that is
/// [`default_cache_key`](langgraph_checkpoint::default_cache_key), so only
/// cache nodes whose result depends on nothing else, or pick the parts that
/// matter with your own function.
#[derive(Clone, Default)]
pub struct CachePolicy {
    /// Lifetime of an entry; `None` keeps it until it is evicted.
    pub ttl: Option<Duration>,
    /// Key of an input; `None` for
    /// [`default_cache_key`](langgraph_checkpoint::default_cache_key).
    pub key_func: Option<CacheKeyFunc>,
}

impl std::fmt::Debug for CachePolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachePolicy")
            .field("ttl", &self.ttl)
            .field("key_func", &self.key_func.as_ref().map(|_| "..."))
            .finish()
    }
}

impl CachePolicy {
    /// Entries that stay until evicted, keyed by the default key.
    pub fn new() -> Self {
        Self::default()
    }

    /// Entries expire after `ttl`.
    #[must_use]
    pub fn with_ttl(mut self, ttl: Duration) -> Self {
        self.ttl = Some(ttl);
        self
    }

    /// Keys inputs with `key_func`. Python `CachePolicy(key_func=...)`.
    #[must_use]
    pub fn with_key_func(
        mut self,
        key_func: impl Fn(&serde_json::Value) -> String + Send + Sync + 'static,
    ) -> Self {
        self.key_func = Some(Arc::new(key_func));
        self
    }

    /// The cache key of `input`.
    pub(crate) fn key(&self, input: &serde_json::Value) -> String {
        let raw = match &self.key_func {
            Some(key_func) => key_func(input),
            None => langgraph_checkpoint::default_cache_key(input),
        };
        langgraph_checkpoint::hash_key(&raw)
    }
}

/// Where a node gets its input from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NodeInput {
    /// The state, or the argument of a [`Goto::Send`](crate::Goto::Send)
    /// read as the state.
    State,
    /// Its own input type, read by the node from the state or the argument.
    Typed,
}

pub(crate) struct Node<S: State> {
    pub run: Box<NodeFn<S>>,
    pub options: NodeOptions,
    pub input: NodeInput,
    /// Whether this is an error handler, which never gets one of its own.
    pub is_error_handler: bool,
    /// The graph this node runs, for a [subgraph node](StateGraph::add_subgraph).
    pub subgraph: Option<Arc<dyn Subgraph>>,
}

/// A route function, run when its node has finished.
pub(crate) type RouteFn<S> =
    dyn Fn(Arc<S>, Context) -> BoxFuture<'static, Result<Route>> + Send + Sync;

pub(crate) enum Edge<S> {
    Direct(String),
    Conditional { route: Arc<RouteFn<S>>, path_map: PathMap },
}

/// Where the values a route returns lead, Python's `path_map` of
/// [`StateGraph::add_conditional_edges`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum PathMap {
    /// The route returns node names, any node of the graph or [`END`].
    /// Python's `path_map=None`.
    #[default]
    Any,
    /// The route returns one of these node names, Python's list `path_map`.
    List(Vec<String>),
    /// The route returns one of these labels, each standing for a node (or
    /// [`END`]), Python's dict `path_map`: `(label, node)` pairs, in order.
    Map(Vec<(String, String)>),
}

impl PathMap {
    /// The route may return any node name.
    pub fn any() -> Self {
        Self::Any
    }

    /// The route returns one of these node names.
    pub fn list<'a>(nodes: impl IntoIterator<Item = &'a str>) -> Self {
        Self::List(nodes.into_iter().map(str::to_owned).collect())
    }

    /// The route returns one of these labels; each leads to its node.
    pub fn map<'a>(labels: impl IntoIterator<Item = (&'a str, &'a str)>) -> Self {
        Self::Map(
            labels.into_iter().map(|(label, node)| (label.to_owned(), node.to_owned())).collect(),
        )
    }

    /// The node a value of the route leads to; `None` for a value the map
    /// does not have.
    pub(crate) fn resolve<'a>(&'a self, value: &'a str) -> Option<&'a str> {
        match self {
            Self::Any => Some(value),
            Self::List(nodes) => nodes.iter().find(|node| *node == value).map(String::as_str),
            Self::Map(labels) => {
                labels.iter().find(|(label, _)| label == value).map(|(_, node)| node.as_str())
            }
        }
    }

    /// The nodes the route may lead to, with labels, for checks and drawings;
    /// `None` for [`PathMap::Any`].
    pub(crate) fn targets(&self) -> Option<Vec<(&str, Option<&str>)>> {
        match self {
            Self::Any => None,
            Self::List(nodes) => Some(nodes.iter().map(|node| (node.as_str(), None)).collect()),
            Self::Map(labels) => Some(
                labels
                    .iter()
                    .map(|(label, node)| {
                        (node.as_str(), Some(label.as_str()).filter(|label| label != node))
                    })
                    .collect(),
            ),
        }
    }
}

/// The error handler node of each node that has one, Python's
/// `node_error_handler_map`.
pub(crate) type Handlers = HashMap<String, String>;

pub(crate) struct Join {
    pub id: String,
    pub from: BTreeSet<String>,
    pub to: String,
}

/// Policies for every node that does not set its own, Python's
/// `set_node_defaults`.
#[derive(Clone, Default)]
#[non_exhaustive]
pub struct NodeDefaults {
    /// Retry policies of nodes without their own, error handlers included.
    pub retry: Vec<RetryPolicy>,
    /// Cache policy of nodes without their own, error handlers excluded.
    pub cache: Option<CachePolicy>,
    /// Time limits of nodes without their own, error handlers included.
    pub timeout: Option<TimeoutPolicy>,
    /// The error handler of nodes without their own, set with
    /// [`error_handler`](Self::error_handler); never of a handler itself.
    error_handler: Option<Arc<dyn std::any::Any + Send + Sync>>,
}

impl std::fmt::Debug for NodeDefaults {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NodeDefaults")
            .field("retry", &self.retry)
            .field("cache", &self.cache)
            .field("timeout", &self.timeout)
            .field("error_handler", &self.error_handler.as_ref().map(|_| "..."))
            .finish()
    }
}

impl NodeDefaults {
    /// No defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Retries nodes with `retry` unless they have their own policy.
    #[must_use]
    pub fn retry(mut self, retry: impl Into<RetryPolicy>) -> Self {
        self.retry = vec![retry.into()];
        self
    }

    /// Retries nodes with the first of `policies` that accepts the error,
    /// unless they have their own.
    #[must_use]
    pub fn retry_policies(mut self, policies: impl IntoIterator<Item = RetryPolicy>) -> Self {
        self.retry = policies.into_iter().collect();
        self
    }

    /// Caches results of nodes without their own policy.
    #[must_use]
    pub fn cache(mut self, policy: CachePolicy) -> Self {
        self.cache = Some(policy);
        self
    }

    /// Limits attempts of nodes without their own limit.
    #[must_use]
    pub fn timeout(mut self, timeout: impl Into<TimeoutPolicy>) -> Self {
        self.timeout = Some(timeout.into());
        self
    }

    /// Handles the errors of nodes without a handler of their own, Python's
    /// `set_node_defaults(error_handler=...)`: the handler becomes the node
    /// `__default_error_handler__`, called as described in
    /// [`StateGraph::on_error`]. The state type of the handler must be that
    /// of the graph, or the compile fails.
    #[must_use]
    pub fn error_handler<S, F, Fut, C>(mut self, handler: F) -> Self
    where
        S: State,
        F: Fn(Arc<S>, Context, NodeError) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<C>> + Send + 'static,
        C: Into<Command<S::Update>> + Send + 'static,
    {
        let handler: HandlerFn<S> = Arc::from(handler_fn(handler));
        self.error_handler = Some(Arc::new(handler));
        self
    }
}

/// An error handler made into a node function: the error comes from the
/// task's context.
fn handler_fn<S, F, Fut, C>(handler: F) -> Box<NodeFn<S>>
where
    S: State,
    F: Fn(Arc<S>, Context, NodeError) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<C>> + Send + 'static,
    C: Into<Command<S::Update>> + Send + 'static,
{
    Box::new(move |state, context| {
        let error = context.node_error().cloned().unwrap_or_default();
        let result = handler(state, context, error);
        async move { Ok(result.await?.into()) }.boxed()
    })
}

/// A node of [`StateGraph::add_sequence`], made from a node function.
pub struct SequenceNode<S: State>(Box<NodeFn<S>>);

impl<S: State> SequenceNode<S> {
    /// Wraps a node function, as [`StateGraph::add_node`] takes it.
    pub fn new<F, Fut, C>(node: F) -> Self
    where
        F: Fn(Arc<S>, Context) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<C>> + Send + 'static,
        C: Into<Command<S::Update>> + Send + 'static,
    {
        Self(boxed(node))
    }
}

fn boxed<S, F, Fut, C>(node: F) -> Box<NodeFn<S>>
where
    S: State,
    F: Fn(Arc<S>, Context) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<C>> + Send + 'static,
    C: Into<Command<S::Update>> + Send + 'static,
{
    Box::new(move |state, context| {
        let result = node(state, context);
        async move { Ok(result.await?.into()) }.boxed()
    })
}

/// What a compiled graph uses.
#[derive(Clone, Default)]
pub struct CompileOptions {
    /// Saves progress. Required for interrupts and for continuing threads.
    pub checkpointer: Option<Arc<dyn CheckpointSaver>>,
    /// Long-term memory offered to nodes.
    pub store: Option<Arc<dyn Store>>,
    /// Keeps results of nodes with a [`CachePolicy`], Python
    /// `compile(cache=...)`. Without it nothing is cached, as in Python. Nested
    /// graphs use their own cache; [tasks](crate::func::Task) use that of the
    /// graph or entrypoint that calls them.
    pub cache: Option<Arc<dyn Cache>>,
    /// Pause before these nodes, Python's `interrupt_before`; `["*"]` for
    /// every node. A graph that runs inside another pauses too, and the run
    /// it is part of stops.
    pub interrupt_before: Vec<String>,
    /// Pause after these nodes, Python's `interrupt_after`; `["*"]` for
    /// every node.
    pub interrupt_after: Vec<String>,
    /// How a graph that runs inside another keeps its checkpoints, Python's
    /// `compile(checkpointer=None | True | False)`; ignored for a graph that
    /// is run on its own. See [`Persistence`].
    pub persistence: Persistence,
    /// Change the events of every run streamed with
    /// [`Graph::stream_events_v3`](crate::Graph::stream_events_v3), in order,
    /// LangGraph's `compile(transformers=...)`; see
    /// [`StreamTransformer`](crate::StreamTransformer). Ignored when the
    /// graph runs inside another, whose own transformers see its events.
    pub transformers: Vec<StreamTransformerFactory>,
}

/// A graph under construction. Mistakes are reported by [`compile`](Self::compile).
pub struct StateGraph<S: State> {
    nodes: HashMap<String, Node<S>>,
    /// Names in the order nodes were added, Python's `nodes` dict order.
    order: Vec<String>,
    /// Keys the input schemas of nodes declare, Python's channels added by
    /// `_add_schema`.
    node_keys: BTreeSet<String>,
    edges: HashMap<String, Vec<Edge<S>>>,
    joins: Vec<Join>,
    /// Error handlers given with [`on_error`](Self::on_error), by node.
    handlers: Vec<(String, HandlerFn<S>)>,
    defaults: NodeDefaults,
    input_keys: Option<Vec<String>>,
    output_keys: Option<Vec<String>>,
    /// Types given for JSON schemas, see [`Graph::get_input_jsonschema`].
    pub(super) schemas: super::jsonschema::Schemas,
    /// Channels declared for this graph, laid over the state's own schema.
    channels: Option<StateSchema>,
    problem: Option<String>,
}

impl<S: State> Default for StateGraph<S> {
    fn default() -> Self {
        Self::new()
    }
}

/// Python's `NS_SEP` and `NS_END`, which node names may not contain.
const RESERVED_CHARACTERS: [char; 2] = ['|', ':'];

impl<S: State> StateGraph<S> {
    /// Creates an empty graph.
    pub fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            order: Vec::new(),
            node_keys: BTreeSet::new(),
            edges: HashMap::new(),
            joins: Vec::new(),
            handlers: Vec::new(),
            defaults: NodeDefaults::default(),
            input_keys: None,
            output_keys: None,
            schemas: super::jsonschema::Schemas::default(),
            channels: None,
            problem: None,
        }
    }

    /// Declares the channels of keys for this graph, laid over the state's
    /// own [`State::schema`] (and declared again, replacing it, if called
    /// again): for a state whose keys depend on how the graph is built, as
    /// Python's state schema made by merging the schemas of the parts of a
    /// graph (`create_agent` merges those of its middleware). Keys declared
    /// here that the state type does not have are part of its JSON form,
    /// which the state must take, such as with `#[serde(flatten)]`.
    #[must_use]
    pub fn channels(mut self, schema: StateSchema) -> Self {
        self.channels = Some(schema);
        self
    }

    /// Takes only the keys of `I` from the input of a run, Python's
    /// `StateGraph(State, input_schema=I)`. `I` must be a struct whose
    /// fields are keys of the state: the state holds every key a graph
    /// uses, private ones included.
    #[must_use]
    pub fn input_schema<I: DeserializeOwned>(mut self) -> Self {
        self.input_keys = self.schema_keys::<I>("input schema");
        self
    }

    /// Returns only the keys of `O` from a run, Python's
    /// `StateGraph(State, output_schema=O)`: see [`Graph::output`]. Keys of
    /// the state not in `O` stay private to the graph. `O` must be a struct
    /// whose fields are keys of the state.
    #[must_use]
    pub fn output_schema<O: DeserializeOwned>(mut self) -> Self {
        self.output_keys = self.schema_keys::<O>("output schema");
        self
    }

    /// The field names of `T`, which must be keys of the state.
    fn schema_keys<T: DeserializeOwned>(&mut self, what: &str) -> Option<Vec<String>> {
        let Some(keys) = field_names::<T>() else {
            self.report(format!("the {what} must be a struct"));
            return None;
        };
        if let Some(missing) = self.missing_key(&keys) {
            self.report(format!("the {what} has key `{missing}`, which the state does not have"));
        }
        Some(keys)
    }

    /// A key of `keys` that the state does not have.
    fn missing_key<'a>(&self, keys: &'a [String]) -> Option<&'a String> {
        let state = to_json(&S::default()).ok()?;
        let state = state.as_object()?;
        let declared = |key: &String| {
            self.channels.as_ref().is_some_and(|schema| schema.keys().any(|k| k == key))
        };
        keys.iter().find(|key| !state.contains_key(*key) && !declared(key))
    }

    /// Sets policies for every node that does not set its own, Python's
    /// `set_node_defaults`; applied when the graph is compiled, and not
    /// inherited by graphs run inside this one. Only the policies `defaults`
    /// sets replace earlier ones.
    #[must_use]
    pub fn set_node_defaults(mut self, defaults: NodeDefaults) -> Self {
        if defaults.error_handler.is_some() {
            self.defaults.error_handler = defaults.error_handler;
        }
        if !defaults.retry.is_empty() {
            self.defaults.retry = defaults.retry;
        }
        if defaults.cache.is_some() {
            self.defaults.cache = defaults.cache;
        }
        if defaults.timeout.is_some() {
            self.defaults.timeout = defaults.timeout;
        }
        self
    }

    /// Adds a node. It returns an update, or a [`Command`] that also picks the
    /// next nodes.
    ///
    /// The node reads the state; when it runs for a
    /// [`Goto::Send`](crate::Goto::Send), it reads the argument of the send
    /// instead, as its state, as in Python. A node that takes something else
    /// from a send is added with [`add_node_with_input`](Self::add_node_with_input).
    #[must_use]
    pub fn add_node<F, Fut, C>(self, name: impl Into<String>, node: F) -> Self
    where
        F: Fn(Arc<S>, Context) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<C>> + Send + 'static,
        C: Into<Command<S::Update>> + Send + 'static,
    {
        self.add_node_with(name, NodeOptions::default(), node)
    }

    /// Adds a node with a timeout or retries.
    #[must_use]
    pub fn add_node_with<F, Fut, C>(
        mut self,
        name: impl Into<String>,
        options: NodeOptions,
        node: F,
    ) -> Self
    where
        F: Fn(Arc<S>, Context) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<C>> + Send + 'static,
        C: Into<Command<S::Update>> + Send + 'static,
    {
        self.insert(name.into(), boxed(node), options, NodeInput::State);
        self
    }

    /// Adds a node that reads `I` instead of the state, Python's
    /// `add_node(..., input_schema=I)`: the keys of the state that are fields
    /// of `I`, or, when it runs for a [`Goto::Send`](crate::Goto::Send), the
    /// argument of the send. Keys of `I` the state does not have are left
    /// out when the node reads the state, as Python leaves out channels
    /// without a value, so they need defaults unless only sends start it.
    #[must_use]
    pub fn add_node_with_input<I, F, Fut, C>(self, name: impl Into<String>, node: F) -> Self
    where
        I: DeserializeOwned + Send + 'static,
        F: Fn(I, Context) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<C>> + Send + 'static,
        C: Into<Command<S::Update>> + Send + 'static,
    {
        self.add_node_with_input_and(name, NodeOptions::default(), node)
    }

    /// Like [`add_node_with_input`](Self::add_node_with_input), with options.
    #[must_use]
    pub fn add_node_with_input_and<I, F, Fut, C>(
        mut self,
        name: impl Into<String>,
        options: NodeOptions,
        node: F,
    ) -> Self
    where
        I: DeserializeOwned + Send + 'static,
        F: Fn(I, Context) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<C>> + Send + 'static,
        C: Into<Command<S::Update>> + Send + 'static,
    {
        let name = name.into();
        let fields = field_names::<I>();
        self.node_keys.extend(fields.iter().flatten().cloned());
        let run: Box<NodeFn<S>> = Box::new(move |state: Arc<S>, context: Context| {
            let input = node_input::<S, I>(&state, &context, fields.as_deref());
            let result = input.map(|input| node(input, context));
            async move { Ok(result?.await?.into()) }.boxed()
        });
        self.insert(name, run, options, NodeInput::Typed);
        self
    }

    /// Adds a node that reads both the state and `I`: the argument of the
    /// [`Goto::Send`](crate::Goto::Send) it runs for, or, when an edge starts
    /// it, the keys of the state that are fields of `I` (see
    /// [`add_node_with_input`](Self::add_node_with_input)). The state is the
    /// one the step started with, as Python's nodes read it from the
    /// channels (`CONFIG_KEY_READ`), such as `ToolNode` for the calls
    /// `create_agent` sends it.
    #[must_use]
    pub fn add_node_with_input_and_state<I, F, Fut, C>(
        mut self,
        name: impl Into<String>,
        options: NodeOptions,
        node: F,
    ) -> Self
    where
        I: DeserializeOwned + Send + 'static,
        F: Fn(I, Arc<S>, Context) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<C>> + Send + 'static,
        C: Into<Command<S::Update>> + Send + 'static,
    {
        let name = name.into();
        let fields = field_names::<I>();
        self.node_keys.extend(fields.iter().flatten().cloned());
        let run: Box<NodeFn<S>> = Box::new(move |state: Arc<S>, context: Context| {
            let input = node_input::<S, I>(&state, &context, fields.as_deref());
            let result = input.map(|input| node(input, state, context));
            async move { Ok(result?.await?.into()) }.boxed()
        });
        self.insert(name, run, options, NodeInput::Typed);
        self
    }

    /// Adds a compiled graph as a node, Python's `add_node(name, subgraph)`.
    ///
    /// The node gives the graph the keys of this graph's state that are
    /// keys of its input (or, for a [`Goto::Send`](crate::Goto::Send), the
    /// argument of the send) as its input, and writes the keys of its
    /// output that are keys of this state, as Python's node does with a
    /// subgraph that shares state keys; keys the graphs do not share stay
    /// private to each. Every output key is written, so a key with a
    /// reducer that appends gets the subgraph's whole value appended, as in
    /// Python.
    ///
    /// The subgraph saves its checkpoints in this graph's checkpointer
    /// under the namespace of its task, as its
    /// [`persistence`](CompileOptions::persistence) says; its interrupts and
    /// pauses stop this graph's run, and a command it sends to
    /// [`Command::PARENT`] is applied here. Its state shows in
    /// [`Graph::get_state_with`] with subgraphs, and its drawing in
    /// [`Graph::get_graph`] with `xray`.
    #[must_use]
    pub fn add_subgraph<T: State>(self, name: impl Into<String>, graph: Graph<T>) -> Self {
        self.add_subgraph_with(name, NodeOptions::default(), graph)
    }

    /// Like [`add_subgraph`](Self::add_subgraph), with retries, a timeout,
    /// or a cache.
    #[must_use]
    pub fn add_subgraph_with<T: State>(
        mut self,
        name: impl Into<String>,
        options: NodeOptions,
        graph: Graph<T>,
    ) -> Self {
        let name = name.into();
        let input_keys = graph.input_keys();
        let parent_keys: Option<Vec<String>> = to_json(&S::default())
            .ok()
            .and_then(|state| state.as_object().map(|keys| keys.keys().cloned().collect()));
        let child = graph.clone();
        let run: Box<NodeFn<S>> = Box::new(move |state: Arc<S>, context: Context| {
            let graph = child.clone();
            let input_keys = input_keys.clone();
            let parent_keys = parent_keys.clone();
            async move {
                // Python reads the channels of the subgraph's input schema.
                let input = match &context.task.arg {
                    Some(arg) => arg.clone(),
                    None => match &input_keys {
                        Some(keys) => select(to_json(&*state)?, keys),
                        None => to_json(&*state)?,
                    },
                };
                let input = <T::Update as serde::Deserialize>::deserialize(input).map_err(|e| {
                    Error::InvalidInput(format!(
                        "the state does not fit the input of subgraph `{}`: {e}",
                        context.node()
                    ))
                })?;
                let node = context.node().to_owned();
                let output = context.run_subgraph(&graph, &node, input).await?;
                // Python's `_get_updates`: the keys of the output that are
                // channels of this graph.
                let output = graph.output(&output)?;
                let update = match &parent_keys {
                    Some(keys) => select(output, keys),
                    None => output,
                };
                let update =
                    <S::Update as serde::Deserialize>::deserialize(update).map_err(|e| {
                        Error::InvalidInput(format!(
                            "the output of subgraph `{node}` does not fit the state: {e}"
                        ))
                    })?;
                Ok(Command::update(update))
            }
            .boxed()
        });
        let subgraph: Arc<dyn Subgraph> = Arc::new(graph);
        self.insert(name.clone(), run, options, NodeInput::State);
        if let Some(node) = self.nodes.get_mut(&name) {
            node.subgraph = Some(subgraph);
        }
        self
    }

    fn insert(
        &mut self,
        name: String,
        run: Box<NodeFn<S>>,
        options: NodeOptions,
        input: NodeInput,
    ) {
        if self.nodes.contains_key(&name) {
            self.report(format!("Node `{name}` already present."));
            return;
        }
        if name == START || name == END {
            self.report(format!("Node `{name}` is reserved."));
        }
        if name.is_empty() {
            self.report("Node name must be provided if action is not a function".into());
        }
        if let Some(character) = RESERVED_CHARACTERS.into_iter().find(|c| name.contains(*c)) {
            self.report(format!(
                "'{character}' is a reserved character and is not allowed in the node names."
            ));
        }
        self.order.push(name.clone());
        let node = Node { run, options, input, is_error_handler: false, subgraph: None };
        self.nodes.insert(name, node);
    }

    /// Adds nodes that run one after the other, in order, Python's
    /// `add_sequence`: each is added as with [`add_node`](Self::add_node),
    /// with an edge from each to the next.
    #[must_use]
    pub fn add_sequence<N: Into<String>>(
        mut self,
        nodes: impl IntoIterator<Item = (N, SequenceNode<S>)>,
    ) -> Self {
        let mut previous: Option<String> = None;
        for (name, node) in nodes {
            let name = name.into();
            if self.nodes.contains_key(&name) {
                self.report(format!(
                    "Node names must be unique: node with the name '{name}' already exists. If \
                     you need to use two different runnables/callables with the same name (for \
                     example, using `lambda`), please provide them as tuples (name, \
                     runnable/callable)."
                ));
            }
            self.insert(name.clone(), node.0, NodeOptions::default(), NodeInput::State);
            if let Some(previous) = &previous {
                self = self.add_edge(previous, &name);
            }
            previous = Some(name);
        }
        if previous.is_none() {
            self.report("Sequence requires at least one node.".into());
        }
        self
    }

    /// Runs `to` after `from`.
    #[must_use]
    pub fn add_edge(mut self, from: &str, to: &str) -> Self {
        if from == END {
            self.report("END cannot be a start node".into());
        }
        if to == START {
            self.report("START cannot be an end node".into());
        }
        self.edges.entry(from.into()).or_default().push(Edge::Direct(to.into()));
        self
    }

    /// Runs `key` first, Python's `set_entry_point`: an edge from [`START`].
    #[must_use]
    pub fn set_entry_point(self, key: &str) -> Self {
        self.add_edge(START, key)
    }

    /// Ends the run after `key`, Python's `set_finish_point`: an edge to
    /// [`END`].
    #[must_use]
    pub fn set_finish_point(self, key: &str) -> Self {
        self.add_edge(key, END)
    }

    /// Runs `to` once, after every node in `from` has run.
    #[must_use]
    pub fn add_join<'a>(mut self, from: impl IntoIterator<Item = &'a str>, to: &str) -> Self {
        let from: BTreeSet<String> = from.into_iter().map(str::to_owned).collect();
        if from.is_empty() {
            self.report(format!("the join into `{to}` waits for nothing"));
        }
        // Python's channel name, under which the join is saved.
        let id = langgraph_checkpoint::checkpoint::progress::join_channel(
            from.iter().map(String::as_str),
            to,
        );
        self.joins.push(Join { id, from, to: to.into() });
        self
    }

    /// Lets `route` pick what runs after `from`, among the nodes in
    /// `targets` (Python's list `path_map`). See
    /// [`add_conditional_edges_with`](Self::add_conditional_edges_with).
    #[must_use]
    pub fn add_conditional_edges<'a, F, R>(
        self,
        from: &str,
        route: F,
        targets: impl IntoIterator<Item = &'a str>,
    ) -> Self
    where
        F: Fn(&S) -> R + Send + Sync + 'static,
        R: Into<Route>,
    {
        self.add_conditional_edges_with(from, move |state, _| route(state), PathMap::list(targets))
    }

    /// Lets `route` pick what runs after `from`, Python's
    /// `add_conditional_edges(source, path, path_map)`. The route also gets
    /// the [`Context`] of the node's task, for the config, the run's context,
    /// the store, and managed values such as
    /// [`remaining_steps`](Context::remaining_steps), as Python's path
    /// functions get `config` or `runtime`.
    ///
    /// As in Python, the route runs as part of the node's task, once the
    /// node has finished, on the state with only that node's update applied
    /// (managed values included). It returns node names, labels of
    /// `path_map`, [`END`], and [`Goto::Send`](crate::Goto::Send)s; a value
    /// that is not in `path_map` fails the task.
    #[must_use]
    pub fn add_conditional_edges_with<F, R>(self, from: &str, route: F, path_map: PathMap) -> Self
    where
        F: Fn(&S, &Context) -> R + Send + Sync + 'static,
        R: Into<Route>,
    {
        let route = Arc::new(route);
        self.add_conditional_edges_async(
            from,
            move |state: Arc<S>, context: Context| {
                let route = Arc::clone(&route);
                async move { Ok(route(&state, &context)) }
            },
            path_map,
        )
    }

    /// Like [`add_conditional_edges_with`](Self::add_conditional_edges_with),
    /// with an async route that may fail, as Python's async path functions.
    #[must_use]
    pub fn add_conditional_edges_async<F, Fut, R>(
        mut self,
        from: &str,
        route: F,
        path_map: PathMap,
    ) -> Self
    where
        F: Fn(Arc<S>, Context) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<R>> + Send + 'static,
        R: Into<Route>,
    {
        let route: Arc<RouteFn<S>> = Arc::new(move |state, context| {
            let result = route(state, context);
            async move { Ok(result.await?.into()) }.boxed()
        });
        self.edges.entry(from.into()).or_default().push(Edge::Conditional { route, path_map });
        self
    }

    /// Lets `route` pick the first nodes, Python's
    /// `set_conditional_entry_point`: conditional edges from [`START`].
    #[must_use]
    pub fn set_conditional_entry_point<F, R>(self, route: F, path_map: PathMap) -> Self
    where
        F: Fn(&S, &Context) -> R + Send + Sync + 'static,
        R: Into<Route>,
    {
        self.add_conditional_edges_with(START, route, path_map)
    }

    /// Handles the error of `node` once its retries are used up instead of
    /// failing the run, Python's `add_node(..., error_handler=handler)`.
    ///
    /// As in Python, the handler is a node of its own,
    /// `__error_handler__{node}`, that runs in the same step as the failed
    /// task: it reads what the failed task read (the state, or the argument
    /// of its send) and gets the [`NodeError`]; what it returns is its own
    /// update, and its [`Command`] picks what runs next. The edges of the
    /// failed node are not followed. Interrupts and handoffs are not errors
    /// and are not handled; a handler that fails fails the run. A handler is
    /// never handled by another one.
    #[must_use]
    pub fn on_error<F, Fut, C>(mut self, node: &str, handler: F) -> Self
    where
        F: Fn(Arc<S>, Context, NodeError) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<C>> + Send + 'static,
        C: Into<Command<S::Update>> + Send + 'static,
    {
        self.handlers.push((node.to_owned(), Arc::from(handler_fn(handler))));
        self
    }

    /// Checks the graph and makes it runnable, without persistence.
    pub fn compile(self) -> Result<Graph<S>> {
        self.compile_with(CompileOptions::default())
    }

    /// Checks the graph and makes it runnable. Mistakes fail with
    /// [`Error::Value`] and Python's message.
    pub fn compile_with(mut self, options: CompileOptions) -> Result<Graph<S>> {
        // A state schema that cannot be resolved fails here, not in a run.
        let schema = Resolved::of_graph::<S>(self.channels.as_ref())?;
        let handlers = self.add_handlers();
        self.apply_defaults(&handlers);
        self.check(&options);
        if let Some(problem) = self.problem {
            return Err(Error::Value(problem));
        }
        let mut interrupt_before = options.interrupt_before.clone();
        let mut interrupt_after = options.interrupt_after.clone();
        for pauses in [&mut interrupt_before, &mut interrupt_after] {
            pauses.retain(|node| !node.is_empty());
        }
        // Keys of node input schemas the state does not have become private
        // channels, as in Python; a state that merges updates itself has no
        // channels to add them to.
        let mut state_keys: BTreeSet<String> = match to_json(&S::default()) {
            Ok(serde_json::Value::Object(fields)) => fields.keys().cloned().collect(),
            _ => BTreeSet::new(),
        };
        if let Some(schema) = &schema {
            state_keys.extend(schema.channels.keys().cloned());
            state_keys.extend(schema.managed.keys().cloned());
        }
        let private: Vec<String> = match &schema {
            Some(_) => self.node_keys.difference(&state_keys).cloned().collect(),
            None => Vec::new(),
        };
        let schema = schema.map(|schema| schema.with_private(&private)).transpose()?;
        let node_metadata: HashMap<String, serde_json::Map<String, serde_json::Value>> = self
            .nodes
            .iter()
            .filter_map(|(name, node)| Some((name.clone(), node.options.metadata.clone()?)))
            .collect();
        Ok(Graph(
            Arc::new(Inner {
                nodes: self.nodes,
                order: self.order,
                private: private.into(),
                schema,
                edges: self.edges,
                joins: self.joins,
                handlers,
                cache: options.cache.clone(),
                options,
                input_values: true,
                input_keys: self.input_keys,
                output_keys: self.output_keys,
                schemas: self.schemas,
                node_metadata: Arc::new(node_metadata),
                name: "LangGraph".to_owned(),
            }),
            None,
        ))
    }

    /// Adds the nodes of the error handlers, Python's `__error_handler__{node}`
    /// and `__default_error_handler__`, and returns which node is handled by
    /// which.
    fn add_handlers(&mut self) -> Handlers {
        let mut handlers = Handlers::new();
        for (node, handler) in std::mem::take(&mut self.handlers) {
            if !self.nodes.contains_key(&node) {
                self.report(format!("Need to add_node `{node}` first"));
                continue;
            }
            let name = error_handler_name(&node);
            let run: Box<NodeFn<S>> = Box::new(move |state, context| handler(state, context));
            self.insert(name.clone(), run, NodeOptions::default(), NodeInput::State);
            if let Some(added) = self.nodes.get_mut(&name) {
                added.is_error_handler = true;
            }
            handlers.insert(node, name);
        }
        let default = self.defaults.error_handler.take();
        if let Some(default) = default {
            let Some(handler) = default.downcast_ref::<HandlerFn<S>>().cloned() else {
                self.report(
                    "the default error handler takes another state than the graph".to_owned(),
                );
                return handlers;
            };
            if self.nodes.contains_key(DEFAULT_ERROR_HANDLER) {
                self.report(format!(
                    "Auto-generated default error handler node `{DEFAULT_ERROR_HANDLER}` already \
                     exists."
                ));
                return handlers;
            }
            let regular: Vec<String> = self
                .order
                .iter()
                .filter(|name| self.nodes.get(*name).is_some_and(|node| !node.is_error_handler))
                .cloned()
                .collect();
            let run: Box<NodeFn<S>> = Box::new(move |state, context| handler(state, context));
            self.insert(
                DEFAULT_ERROR_HANDLER.to_owned(),
                run,
                NodeOptions::default(),
                NodeInput::State,
            );
            if let Some(added) = self.nodes.get_mut(DEFAULT_ERROR_HANDLER) {
                added.is_error_handler = true;
            }
            for name in regular {
                handlers.entry(name).or_insert_with(|| DEFAULT_ERROR_HANDLER.to_owned());
            }
        }
        handlers
    }

    /// Python's defaults of `set_node_defaults`, applied at compile time:
    /// per-node values win; caches are not given to error handlers.
    fn apply_defaults(&mut self, _handlers: &Handlers) {
        let defaults = std::mem::take(&mut self.defaults);
        let mut problem = None;
        for node in self.nodes.values_mut() {
            if node.options.retry.is_empty() {
                node.options.retry.clone_from(&defaults.retry);
            }
            if node.options.timeout.is_none() {
                node.options.timeout = defaults.timeout;
            }
            if node.options.cache.is_none() && !node.is_error_handler {
                node.options.cache.clone_from(&defaults.cache);
            }
            // Python's `TimeoutPolicy.coerce`, eager at `add_node`.
            match node.options.timeout.map(TimeoutPolicy::coerce).transpose() {
                Ok(timeout) => node.options.timeout = timeout.flatten(),
                Err(error) => {
                    problem.get_or_insert(error.to_string());
                }
            }
        }
        if let Some(problem) = problem {
            self.report(problem);
        }
    }

    /// Python's `validate`, in its order: unknown sources, the entry point,
    /// unknown targets, unknown pauses.
    fn check(&mut self, options: &CompileOptions) {
        let known = |name: &str| self.nodes.contains_key(name);
        // Joins are checked when they are added in Python.
        let mut problems = Vec::new();
        for join in &self.joins {
            for name in &join.from {
                if name == END {
                    problems.push("END cannot be a start node".to_owned());
                } else if !known(name) {
                    problems.push(format!("Need to add_node `{name}` first"));
                }
            }
            if join.to == START {
                problems.push("START cannot be an end node".to_owned());
            } else if join.to != END && !known(&join.to) {
                problems.push(format!("Need to add_node `{}` first", join.to));
            }
        }
        let mut sources: BTreeSet<&str> = self.edges.keys().map(String::as_str).collect();
        sources.extend(
            self.nodes
                .iter()
                .filter(|(_, node)| !node.options.destinations.is_empty())
                .map(|(name, _)| name.as_str()),
        );
        for source in &sources {
            if *source != START && !known(source) {
                problems.push(format!("Found edge starting at unknown node '{source}'"));
            }
        }
        if !sources.contains(START) {
            problems.push(
                "Graph must have an entrypoint: add at least one edge from START to another node"
                    .to_owned(),
            );
        }
        let mut targets: BTreeSet<&str> = BTreeSet::new();
        for (from, edges) in &self.edges {
            for edge in edges {
                match edge {
                    Edge::Direct(to) => {
                        targets.insert(to);
                    }
                    Edge::Conditional { path_map, .. } => {
                        for (to, _) in path_map.targets().unwrap_or_default() {
                            if to != END && !known(to) {
                                // Python names a branch after its function, or
                                // `condition`; Rust closures have no name.
                                problems.push(format!(
                                    "At '{from}' node, 'condition' branch found unknown target \
                                     '{to}'"
                                ));
                            }
                            targets.insert(to);
                        }
                    }
                }
            }
        }
        for node in self.nodes.values() {
            targets.extend(node.options.destinations.iter().map(|(to, _)| to.as_str()));
        }
        for target in targets {
            if target != END && !known(target) {
                problems.push(format!("Found edge ending at unknown node `{target}`"));
            }
        }
        for pauses in [&options.interrupt_before, &options.interrupt_after] {
            if pauses.as_slice() == ["*"] {
                continue;
            }
            for name in pauses.iter().filter(|name| !known(name)) {
                problems.push(format!("Interrupt node `{name}` not found"));
            }
        }
        if let Some(problem) = problems.into_iter().next() {
            self.report(problem);
        }
    }

    fn report(&mut self, problem: String) {
        self.problem.get_or_insert(problem);
    }
}

/// The input of a node that reads `I`: the argument of its send, or the keys
/// of the state that are fields of `I`.
fn node_input<S: State, I: DeserializeOwned>(
    state: &S,
    context: &Context,
    fields: Option<&[String]>,
) -> Result<I> {
    let input = match &context.task.arg {
        Some(arg) => arg.clone(),
        None => {
            let mut state = to_json(state)?;
            // Python reads the node's keys from the channels, private ones
            // included.
            if let (Some(private), serde_json::Value::Object(fields)) =
                (&context.private, &mut state)
            {
                fields.extend(private.iter().map(|(k, v)| (k.clone(), v.clone())));
            }
            match fields {
                Some(fields) => select(state, fields),
                None => state,
            }
        }
    };
    I::deserialize(input).map_err(|e| {
        Error::InvalidInput(format!("the input of node `{}` does not fit it: {e}", context.node()))
    })
}

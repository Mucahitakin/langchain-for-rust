//! Building and validating.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use futures::FutureExt;
use futures::future::BoxFuture;
use langchain_core::{Error, Result};
use langgraph_checkpoint::{Cache, CheckpointSaver, Store};

use super::{END, Graph, Inner, RetryPolicy, START, State};
use crate::runtime::{Command, Context, Route, StreamTransformerFactory};

type NodeFn<S> = dyn Fn(Arc<S>, Context) -> BoxFuture<'static, Result<Command<<S as State>::Update>>>
    + Send
    + Sync;

/// How a node runs. Build it with the methods below.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct NodeOptions {
    /// Retry policies, Python `retry_policy`: the first one whose `retry_on`
    /// accepts an error decides. Empty by default: one attempt.
    pub retry: Vec<RetryPolicy>,
    /// Longest one attempt may take.
    pub timeout: Option<Duration>,
    /// Wait until no other node is scheduled, as the last step of a fan-out.
    pub defer: bool,
    /// Reuse the result of an earlier run on the same state and argument.
    pub cache: Option<CachePolicy>,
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

    /// Limits how long one attempt may take.
    #[must_use]
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Holds the node back while other nodes are still scheduled.
    #[must_use]
    pub fn defer(mut self) -> Self {
        self.defer = true;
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

pub(crate) struct Node<S: State> {
    pub run: Box<NodeFn<S>>,
    pub options: NodeOptions,
}

pub(crate) enum Edge<S> {
    Direct(String),
    Conditional { route: Box<dyn Fn(&S) -> Route + Send + Sync>, targets: HashSet<String> },
}

/// Where a node that failed for good sends its error instead of ending the run.
pub(crate) type Handlers = HashMap<String, String>;

pub(crate) struct Join {
    pub id: String,
    pub from: BTreeSet<String>,
    pub to: String,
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
    /// Pause before these nodes. Ignored when the graph runs inside another.
    pub interrupt_before: Vec<String>,
    /// Pause after these nodes. Ignored when the graph runs inside another.
    pub interrupt_after: Vec<String>,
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
    edges: HashMap<String, Vec<Edge<S>>>,
    joins: Vec<Join>,
    handlers: Handlers,
    problem: Option<String>,
}

impl<S: State> Default for StateGraph<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: State> StateGraph<S> {
    /// Creates an empty graph.
    pub fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            edges: HashMap::new(),
            joins: Vec::new(),
            handlers: Handlers::new(),
            problem: None,
        }
    }

    /// Adds a node. It returns an update, or a [`Command`] that also picks the
    /// next nodes.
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
        let name = name.into();
        if name.is_empty() || name == START || name == END {
            self.report(format!("`{name}` cannot be a node name"));
        }
        let run = Box::new(move |state, context| {
            let result = node(state, context);
            async move { Ok(result.await?.into()) }.boxed()
        });
        if self.nodes.insert(name.clone(), Node { run, options }).is_some() {
            self.report(format!("node `{name}` was added twice"));
        }
        self
    }

    /// Runs `to` after `from`.
    #[must_use]
    pub fn add_edge(mut self, from: &str, to: &str) -> Self {
        self.edges.entry(from.into()).or_default().push(Edge::Direct(to.into()));
        self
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

    /// Lets `route` pick what runs after `from`. It sees the state after the
    /// whole step and may only return nodes listed in `targets`.
    #[must_use]
    pub fn add_conditional_edges<'a, F, R>(
        mut self,
        from: &str,
        route: F,
        targets: impl IntoIterator<Item = &'a str>,
    ) -> Self
    where
        F: Fn(&S) -> R + Send + Sync + 'static,
        R: Into<Route>,
    {
        let edge = Edge::Conditional {
            route: Box::new(move |state| route(state).into()),
            targets: targets.into_iter().map(str::to_owned).collect(),
        };
        self.edges.entry(from.into()).or_default().push(edge);
        self
    }

    /// Sends the error of `node` to `handler` once its retries are used up,
    /// instead of failing the run. The edges of `node` are not followed; the
    /// handler gets `{"node": .., "error": ..}` from [`Context::arg`] and picks
    /// what comes next. Interrupts are not errors and are not handled.
    #[must_use]
    pub fn on_error(mut self, node: &str, handler: &str) -> Self {
        if self.handlers.insert(node.into(), handler.into()).is_some() {
            self.report(format!("node `{node}` has two error handlers"));
        }
        self
    }

    /// Checks the graph and makes it runnable, without persistence.
    pub fn compile(self) -> Result<Graph<S>> {
        self.compile_with(CompileOptions::default())
    }

    /// Checks the graph and makes it runnable.
    pub fn compile_with(mut self, options: CompileOptions) -> Result<Graph<S>> {
        self.check(&options);
        match self.problem {
            Some(problem) => Err(Error::Config(format!("invalid graph: {problem}"))),
            None => Ok(Graph(Arc::new(Inner {
                nodes: self.nodes,
                edges: self.edges,
                joins: self.joins,
                handlers: self.handlers,
                cache: options.cache.clone(),
                options,
                input_values: true,
            }))),
        }
    }

    fn check(&mut self, options: &CompileOptions) {
        let mut problems = Vec::new();
        let known = |name: &String| self.nodes.contains_key(name);
        for (from, edges) in &self.edges {
            if from != START && !known(from) {
                problems.push(format!("an edge starts at unknown node `{from}`"));
            }
            for edge in edges {
                let targets: Vec<&String> = match edge {
                    Edge::Direct(to) => vec![to],
                    Edge::Conditional { targets, .. } => targets.iter().collect(),
                };
                for to in targets.into_iter().filter(|to| *to != END && !known(to)) {
                    problems.push(format!("an edge leads to unknown node `{to}`"));
                }
            }
        }
        for join in &self.joins {
            for name in join.from.iter().chain([&join.to]).filter(|name| !known(name)) {
                problems.push(format!("a join uses unknown node `{name}`"));
            }
        }
        for (node, handler) in &self.handlers {
            if !known(node) || !known(handler) {
                problems.push(format!("the error handler `{node}` -> `{handler}` is unknown"));
            }
        }
        let pauses = options.interrupt_before.iter().chain(&options.interrupt_after);
        for name in pauses.filter(|name| !known(name)) {
            problems.push(format!("a pause is set on unknown node `{name}`"));
        }
        if !self.edges.contains_key(START) {
            problems.push("no edge leaves START".into());
        }
        problems.sort();
        if let Some(problem) = problems.into_iter().next() {
            self.report(problem);
        }
    }

    fn report(&mut self, problem: String) {
        self.problem.get_or_insert(problem);
    }
}

//! The drawing of a compiled graph, LangGraph's `Pregel.get_graph` and
//! `langgraph.pregel._draw.draw_graph`.
//!
//! Like Python, the drawing runs the graph's channels without running any
//! node: every node writes what its fixed edges and joins write, and once
//! the routes its conditional edges and `destinations` declare. Which nodes
//! the writes start, step after step, gives the edges.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use serde_json::{Map, Value};

use super::builder::{DEFAULT_ERROR_HANDLER, Edge, PathMap, error_handler_name};
use super::{END, Graph, START, State};
use crate::drawing::{DrawableGraph, NodeData, Xray};

/// Python's `limit` of `draw_graph`.
const LIMIT: i64 = 250;

/// Python's `_CHANNEL_BRANCH_TO`.
fn branch(node: &str) -> String {
    format!("branch:to:{node}")
}

/// The channel a route to `node` writes: `END` itself, or the branch of the
/// node.
fn route_channel(node: &str) -> String {
    if node == END { END.to_owned() } else { branch(node) }
}

#[derive(Debug, Clone)]
enum Kind {
    /// Python's `EphemeralValue`.
    Ephemeral,
    /// Python's `LastValueAfterFinish`, the branch of a deferred node.
    AfterFinish,
    /// Python's `NamedBarrierValue`.
    Barrier(BTreeSet<String>),
    /// Python's `NamedBarrierValueAfterFinish`.
    BarrierAfterFinish(BTreeSet<String>),
}

#[derive(Debug, Clone)]
struct Channel {
    kind: Kind,
    value: bool,
    seen: BTreeSet<String>,
    finished: bool,
}

impl Channel {
    fn new(kind: Kind) -> Self {
        Self { kind, value: false, seen: BTreeSet::new(), finished: false }
    }

    fn update(&mut self, values: &[Option<String>]) -> bool {
        match &self.kind {
            Kind::Ephemeral => {
                if values.is_empty() {
                    let had = self.value;
                    self.value = false;
                    had
                } else {
                    self.value = true;
                    true
                }
            }
            Kind::AfterFinish => {
                if values.is_empty() {
                    return false;
                }
                self.finished = false;
                self.value = true;
                true
            }
            Kind::Barrier(names) | Kind::BarrierAfterFinish(names) => {
                let mut updated = false;
                for value in values.iter().flatten() {
                    if names.contains(value) && self.seen.insert(value.clone()) {
                        updated = true;
                    }
                }
                updated
            }
        }
    }

    fn is_available(&self) -> bool {
        match &self.kind {
            Kind::Ephemeral => self.value,
            Kind::AfterFinish => self.value && self.finished,
            Kind::Barrier(names) => &self.seen == names,
            Kind::BarrierAfterFinish(names) => self.finished && &self.seen == names,
        }
    }

    fn consume(&mut self) -> bool {
        match &self.kind {
            Kind::Ephemeral => false,
            Kind::AfterFinish => {
                if self.finished {
                    self.finished = false;
                    self.value = false;
                    true
                } else {
                    false
                }
            }
            Kind::Barrier(names) => {
                if &self.seen == names {
                    self.seen.clear();
                    true
                } else {
                    false
                }
            }
            Kind::BarrierAfterFinish(names) => {
                if self.finished && &self.seen == names {
                    self.finished = false;
                    self.seen.clear();
                    true
                } else {
                    false
                }
            }
        }
    }

    fn finish(&mut self) -> bool {
        match &self.kind {
            Kind::AfterFinish if !self.finished && self.value => {
                self.finished = true;
                true
            }
            Kind::BarrierAfterFinish(names) if !self.finished && &self.seen == names => {
                self.finished = true;
                true
            }
            _ => false,
        }
    }
}

/// A writer of a node, Python's `ChannelWrite` or branch writer.
#[derive(Debug, Clone, Default)]
struct Writer {
    /// Writes made each time the node runs.
    writes: Vec<(String, Option<String>)>,
    /// Writes declared for static analysis, with their labels, Python's
    /// `get_static_writes`.
    statics: Vec<(String, Option<String>)>,
}

struct SimNode {
    triggers: Vec<String>,
    writers: Vec<Writer>,
}

/// Python's `TriggerEdge`: a channel (or a source) with its condition flag
/// and label.
type TriggerEdge = (String, bool, Option<String>);
/// Python's `Edge` of `_draw.py`.
type DrawEdge = (String, String, bool, Option<String>);

struct Task {
    name: String,
    triggers: Vec<String>,
    writes: Vec<(String, Option<String>)>,
}

struct Sim {
    nodes: Vec<(String, SimNode)>,
    channels: BTreeMap<String, Channel>,
    trigger_to_nodes: HashMap<String, Vec<String>>,
    versions: HashMap<String, u64>,
    versions_seen: HashMap<String, HashMap<String, u64>>,
}

impl Sim {
    /// Python's `apply_writes`.
    fn apply_writes(&mut self, tasks: &[Task]) -> BTreeSet<String> {
        let bump_step = tasks.iter().any(|task| !task.triggers.is_empty());
        for task in tasks {
            let seen = self.versions_seen.entry(task.name.clone()).or_default();
            for channel in &task.triggers {
                if let Some(version) = self.versions.get(channel) {
                    seen.insert(channel.clone(), *version);
                }
            }
        }
        let next = self.versions.values().max().map_or(1, |max| max + 1);
        let read: BTreeSet<&String> = tasks.iter().flat_map(|task| &task.triggers).collect();
        for channel in read {
            if let Some(state) = self.channels.get_mut(channel)
                && state.consume()
            {
                self.versions.insert(channel.clone(), next);
            }
        }
        let mut pending: Vec<(String, Vec<Option<String>>)> = Vec::new();
        for task in tasks {
            for (channel, value) in &task.writes {
                if !self.channels.contains_key(channel) {
                    continue;
                }
                match pending.iter_mut().find(|(name, _)| name == channel) {
                    Some((_, values)) => values.push(value.clone()),
                    None => pending.push((channel.clone(), vec![value.clone()])),
                }
            }
        }
        let mut updated = BTreeSet::new();
        for (channel, values) in pending {
            if let Some(state) = self.channels.get_mut(&channel)
                && state.update(&values)
            {
                self.versions.insert(channel.clone(), next);
                if state.is_available() {
                    updated.insert(channel);
                }
            }
        }
        if bump_step {
            for (channel, state) in &mut self.channels {
                if state.is_available() && !updated.contains(channel) && state.update(&[]) {
                    self.versions.insert(channel.clone(), next);
                    if state.is_available() {
                        updated.insert(channel.clone());
                    }
                }
            }
        }
        if bump_step && updated.iter().all(|channel| !self.trigger_to_nodes.contains_key(channel)) {
            for (channel, state) in &mut self.channels {
                if state.finish() {
                    self.versions.insert(channel.clone(), next);
                    if state.is_available() {
                        updated.insert(channel.clone());
                    }
                }
            }
        }
        updated
    }

    /// Python's `prepare_next_tasks`, for pull tasks.
    fn prepare_next_tasks(&self, updated: &BTreeSet<String>) -> Vec<Task> {
        let candidates: Vec<String> = if !updated.is_empty() && !self.trigger_to_nodes.is_empty() {
            let triggered: BTreeSet<String> = updated
                .iter()
                .filter_map(|channel| self.trigger_to_nodes.get(channel))
                .flatten()
                .cloned()
                .collect();
            triggered.into_iter().collect()
        } else if self.versions.is_empty() {
            Vec::new()
        } else {
            self.nodes.iter().map(|(name, _)| name.clone()).collect()
        };
        let mut tasks = Vec::new();
        for name in candidates {
            let Some((_, node)) = self.nodes.iter().find(|(n, _)| *n == name) else { continue };
            let seen = self.versions_seen.get(&name);
            let available =
                |channel: &String| self.channels.get(channel).is_some_and(Channel::is_available);
            let triggered = match seen {
                None => node.triggers.iter().any(available),
                Some(seen) => node.triggers.iter().any(|channel| {
                    available(channel)
                        && self.versions.get(channel).copied().unwrap_or(0)
                            > seen.get(channel).copied().unwrap_or(0)
                }),
            };
            if triggered {
                let mut triggers = node.triggers.clone();
                triggers.sort();
                tasks.push(Task { name, triggers, writes: Vec::new() });
            }
        }
        tasks
    }
}

/// The node order of Python's compiled graph: `__start__`, then the nodes
/// in the order they were added, each error handler of a node right before
/// it (Python adds it in `add_node`), the default error handler last.
fn python_order<S: State>(graph: &Graph<S>) -> Vec<String> {
    let inner = &graph.0;
    let mut order = vec![START.to_owned()];
    for name in &inner.order {
        let Some(node) = inner.nodes.get(name) else { continue };
        if node.is_error_handler && name != DEFAULT_ERROR_HANDLER {
            continue;
        }
        let handler = error_handler_name(name);
        if inner.handlers.get(name) == Some(&handler) && inner.nodes.contains_key(&handler) {
            order.push(handler);
        }
        order.push(name.clone());
    }
    order
}

/// Python's `_control_static` of a node's `destinations`.
fn destination_statics(destinations: &[(String, Option<String>)]) -> Vec<(String, Option<String>)> {
    let mut out: Vec<(String, Option<String>)> = Vec::new();
    for (node, label) in destinations {
        let channel = route_channel(node);
        // A dict keeps one entry per node, the last label in the first place.
        match out.iter_mut().find(|(c, _)| *c == channel) {
            Some(entry) => entry.1.clone_from(label),
            None => out.push((channel, label.clone())),
        }
    }
    out
}

/// Python's static writes of a branch: one per entry of its `path_map`
/// dict, labeled with the key.
fn branch_statics(path_map: &PathMap) -> Vec<(String, Option<String>)> {
    let entries: Vec<(String, String)> = match path_map {
        PathMap::Any => Vec::new(),
        PathMap::List(nodes) => nodes.iter().map(|node| (node.clone(), node.clone())).collect(),
        PathMap::Map(labels) => labels.clone(),
    };
    let mut dict: Vec<(String, String)> = Vec::new();
    for (label, node) in entries {
        match dict.iter_mut().find(|(l, _)| *l == label) {
            Some(entry) => entry.1 = node,
            None => dict.push((label, node)),
        }
    }
    dict.into_iter().map(|(label, node)| (route_channel(&node), Some(label))).collect()
}

/// Python's `name in interrupt_nodes`, where `["*"]` stands for Python's
/// `"*"`, a string, so the test is a substring test.
fn interrupts_at(nodes: &[String], name: &str) -> bool {
    match nodes {
        [all] if all == "*" => "*".contains(name),
        nodes => nodes.iter().any(|node| node == name),
    }
}

impl<S: State> Graph<S> {
    /// A drawable description of the graph, Python's `get_graph(xray=...)`:
    /// nodes and the edges found by running the channels without running
    /// any node (see [`DrawableGraph`]). With `xray`, subgraph nodes are
    /// replaced by their own drawings, as deep as `xray` says (see
    /// [`Xray`]); subgraphs compiled with
    /// [`Persistence::Disabled`](crate::Persistence::Disabled) are not, as
    /// in Python.
    ///
    /// Routes that only a [`Command`](crate::Command) takes are not known
    /// unless the node declares them with
    /// [`NodeOptions::destinations`](crate::NodeOptions::destinations), as
    /// Python needs a `Command[Literal[...]]` annotation; a conditional
    /// edge without a path map leads nowhere in the drawing, as an
    /// unannotated Python route function.
    pub fn get_graph(&self, xray: impl Into<Xray>) -> DrawableGraph {
        let xray = xray.into();
        let order = python_order(self);
        let subgraphs: Vec<(String, DrawableGraph)> = if xray.enabled() {
            order
                .iter()
                .filter_map(|name| {
                    let subgraph = self.0.nodes.get(name)?.subgraph.as_ref()?;
                    (subgraph.persistence() != super::Persistence::Disabled)
                        .then(|| (name.clone(), subgraph.drawable(xray.nested())))
                })
                .collect()
        } else {
            Vec::new()
        };
        self.draw(&order, subgraphs)
    }

    /// Python's `aget_graph`: the same as [`get_graph`](Self::get_graph).
    pub async fn aget_graph(&self, xray: impl Into<Xray>) -> DrawableGraph {
        self.get_graph(xray)
    }

    /// Python's `draw_graph`.
    fn draw(&self, order: &[String], subgraphs: Vec<(String, DrawableGraph)>) -> DrawableGraph {
        let inner = &self.0;
        // Channels and nodes, Python's `attach_node`, `attach_edge` and
        // `attach_branch`.
        let mut channels = BTreeMap::new();
        channels.insert(START.to_owned(), Channel::new(Kind::Ephemeral));
        let mut nodes: Vec<(String, SimNode)> = Vec::new();
        for name in order {
            let mut triggers = Vec::new();
            let mut writers = Vec::new();
            if name == START {
                triggers.push(START.to_owned());
                writers.push(Writer::default());
            } else {
                let Some(node) = inner.nodes.get(name) else { continue };
                let channel = branch(name);
                let kind = if node.options.defer { Kind::AfterFinish } else { Kind::Ephemeral };
                channels.insert(channel.clone(), Channel::new(kind));
                triggers.push(channel);
                writers.push(Writer {
                    writes: Vec::new(),
                    statics: destination_statics(&node.options.destinations),
                });
            }
            nodes.push((name.clone(), SimNode { triggers, writers }));
        }
        let node_index = |nodes: &[(String, SimNode)], name: &str| {
            nodes.iter().position(|(other, _)| other == name)
        };
        for (from, edges) in &inner.edges {
            for edge in edges {
                if let Edge::Direct(to) = edge
                    && to != END
                    && let Some(index) = node_index(&nodes, from)
                {
                    nodes[index]
                        .1
                        .writers
                        .push(Writer { writes: vec![(branch(to), None)], statics: Vec::new() });
                }
            }
        }
        for join in &inner.joins {
            if join.to == END {
                continue;
            }
            let deferred = inner.nodes.get(&join.to).is_some_and(|node| node.options.defer);
            let kind = if deferred {
                Kind::BarrierAfterFinish(join.from.clone())
            } else {
                Kind::Barrier(join.from.clone())
            };
            channels.insert(join.id.clone(), Channel::new(kind));
            if let Some(index) = node_index(&nodes, &join.to) {
                nodes[index].1.triggers.push(join.id.clone());
            }
            for from in &join.from {
                if let Some(index) = node_index(&nodes, from) {
                    nodes[index].1.writers.push(Writer {
                        writes: vec![(join.id.clone(), Some(from.clone()))],
                        statics: Vec::new(),
                    });
                }
            }
        }
        for (from, edges) in &inner.edges {
            for edge in edges {
                if let Edge::Conditional { path_map, .. } = edge
                    && let Some(index) = node_index(&nodes, from)
                {
                    nodes[index]
                        .1
                        .writers
                        .push(Writer { writes: Vec::new(), statics: branch_statics(path_map) });
                }
            }
        }
        let mut trigger_to_nodes: HashMap<String, Vec<String>> = HashMap::new();
        for (name, node) in &nodes {
            for trigger in &node.triggers {
                trigger_to_nodes.entry(trigger.clone()).or_default().push(name.clone());
            }
        }
        let deferred_nodes: BTreeSet<String> = channels
            .iter()
            .filter(|(_, channel)| matches!(channel.kind, Kind::AfterFinish))
            .map(|(name, _)| name.splitn(3, ':').last().unwrap_or(name).to_owned())
            .collect();
        let mut sim = Sim {
            nodes,
            channels,
            trigger_to_nodes,
            versions: HashMap::new(),
            versions_seen: HashMap::new(),
        };

        // Python's loop.
        let mut edges: BTreeSet<DrawEdge> = BTreeSet::new();
        let mut static_seen: HashSet<(String, usize)> = HashSet::new();
        let mut sources: HashMap<String, BTreeSet<TriggerEdge>> = HashMap::new();
        let mut step_sources: Vec<(String, BTreeSet<TriggerEdge>)> = Vec::new();
        let mut static_declared: HashMap<String, BTreeSet<TriggerEdge>> = HashMap::new();
        // Python's `INPUT` task, which only writes.
        let input = Task {
            name: "__input__".to_owned(),
            triggers: Vec::new(),
            writes: vec![(START.to_owned(), None)],
        };
        let updated = sim.apply_writes(&[input]);
        let mut tasks = sim.prepare_next_tasks(&updated);
        let start_tasks: Vec<String> = tasks.iter().map(|task| task.name.clone()).collect();
        for _step in -1..LIMIT {
            if tasks.is_empty() {
                break;
            }
            let mut conditionals: HashMap<(String, String), Option<String>> = HashMap::new();
            for task in &mut tasks {
                let Some((_, node)) = sim.nodes.iter().find(|(name, _)| *name == task.name) else {
                    continue;
                };
                for (index, writer) in node.writers.iter().enumerate() {
                    task.writes.extend(writer.writes.iter().cloned());
                    if static_seen.insert((task.name.clone(), index)) && !writer.statics.is_empty()
                    {
                        for (channel, label) in &writer.statics {
                            if channel == END {
                                edges.insert((
                                    task.name.clone(),
                                    END.to_owned(),
                                    true,
                                    label.clone(),
                                ));
                            }
                        }
                        let statics: Vec<&(String, Option<String>)> =
                            writer.statics.iter().filter(|(channel, _)| channel != END).collect();
                        for (channel, label) in &statics {
                            conditionals
                                .insert((task.name.clone(), channel.clone()), label.clone());
                            static_declared.entry(task.name.clone()).or_default().insert((
                                channel.clone(),
                                true,
                                label.clone(),
                            ));
                        }
                        task.writes
                            .extend(statics.iter().map(|(channel, _)| (channel.clone(), None)));
                    }
                }
            }
            step_sources = Vec::new();
            for task in &tasks {
                let mut task_edges: BTreeSet<TriggerEdge> = task
                    .writes
                    .iter()
                    .map(|(channel, value)| {
                        // Python's key `(task.name, channel, value or None)`:
                        // statics are keyed without a value.
                        let key = (task.name.clone(), channel.clone());
                        match (value, conditionals.get(&key)) {
                            (None, Some(label)) => (channel.clone(), true, label.clone()),
                            _ => (channel.clone(), false, None),
                        }
                    })
                    .collect();
                if let Some(declared) = static_declared.get(&task.name) {
                    task_edges.extend(declared.iter().cloned());
                }
                match step_sources.iter_mut().find(|(name, _)| *name == task.name) {
                    Some(entry) => entry.1 = task_edges,
                    None => step_sources.push((task.name.clone(), task_edges)),
                }
            }
            for (name, task_edges) in &step_sources {
                sources.insert(name.clone(), task_edges.clone());
            }
            let mut trigger_to_sources: HashMap<String, BTreeSet<TriggerEdge>> = HashMap::new();
            for (source, triggers) in &sources {
                for (trigger, conditional, label) in triggers {
                    trigger_to_sources.entry(trigger.clone()).or_default().insert((
                        source.clone(),
                        *conditional,
                        label.clone(),
                    ));
                }
            }
            let updated = sim.apply_writes(&tasks);
            tasks = sim.prepare_next_tasks(&updated);
            for task in &tasks {
                let mut added = false;
                for trigger in &task.triggers {
                    let Some(found) = trigger_to_sources.get(trigger) else { continue };
                    for (source, conditional, label) in found {
                        edges.insert((
                            source.clone(),
                            task.name.clone(),
                            *conditional,
                            label.clone(),
                        ));
                        let edge = (trigger.clone(), *conditional, label.clone());
                        let from_this_step = step_sources
                            .iter()
                            .find(|(name, _)| name == source)
                            .is_some_and(|(_, edges)| edges.contains(&edge));
                        if from_this_step {
                            added = true;
                        } else if let Some(set) = sources.get_mut(source) {
                            set.remove(&edge);
                        }
                    }
                }
                if !added {
                    for (source, _) in &step_sources {
                        edges.insert((source.clone(), task.name.clone(), true, None));
                    }
                }
            }
        }

        // Python's assembly.
        let mut graph = DrawableGraph::new();
        for name in order {
            let mut metadata = Map::new();
            let data = if name == START {
                Some(NodeData::callable(START))
            } else {
                let Some(node) = inner.nodes.get(name) else { continue };
                if let Some(own) = &node.options.metadata {
                    metadata.extend(own.clone());
                }
                Some(if node.subgraph.is_some() {
                    NodeData::compiled_graph(name.clone())
                } else {
                    NodeData::callable(name.clone())
                })
            };
            if deferred_nodes.contains(name) {
                metadata.insert("defer".into(), Value::Bool(true));
            }
            let before = interrupts_at(&inner.options.interrupt_before, name);
            let after = interrupts_at(&inner.options.interrupt_after, name);
            match (before, after) {
                (true, true) => {
                    metadata.insert("__interrupt".into(), "before,after".into());
                }
                (true, false) => {
                    metadata.insert("__interrupt".into(), "before".into());
                }
                (false, true) => {
                    metadata.insert("__interrupt".into(), "after".into());
                }
                (false, false) => {}
            }
            let metadata = (!metadata.is_empty()).then_some(metadata);
            let _ = graph.add_node(data, Some(name), metadata);
        }
        if !order.iter().any(|name| name == START) {
            let _ = graph.add_node(None, Some(START), None);
            for task in &start_tasks {
                add_edge(&mut graph, START, task, None, false);
            }
        }
        for (source, target, conditional, label) in &edges {
            let data = label.clone().filter(|label| label != target);
            add_edge(&mut graph, source, target, data, *conditional);
        }
        let termini: BTreeSet<&String> = {
            let targets: BTreeSet<&String> =
                edges.iter().map(|(_, target, _, _)| target).filter(|t| *t != END).collect();
            let sources: BTreeSet<&String> = edges.iter().map(|(source, _, _, _)| source).collect();
            targets.difference(&sources).copied().collect()
        };
        let end_edge_exists = edges.iter().any(|(_, target, _, _)| target == END);
        if !termini.is_empty() {
            for source in termini {
                add_edge(&mut graph, source, END, None, false);
            }
        } else if step_sources.len() == 1 && !end_edge_exists {
            let mut names: Vec<&String> = step_sources.iter().map(|(name, _)| name).collect();
            names.sort();
            for source in names {
                add_edge(&mut graph, source, END, None, true);
            }
        }
        // Subgraphs replace their nodes.
        for (name, mut subgraph) in subgraphs {
            if subgraph.nodes.len() > 1
                && graph.contains(&name)
                && subgraph.first_node().is_some()
                && subgraph.last_node().is_some()
            {
                subgraph.trim_first_node();
                subgraph.trim_last_node();
                graph.pop_node(&name);
                let (first, last) = graph.extend(&subgraph, &name);
                for edge in &mut graph.edges {
                    if edge.source == name
                        && let Some(last) = &last
                    {
                        *edge = edge.copy(Some(&last.id), None);
                    }
                    if edge.target == name
                        && let Some(first) = &first
                    {
                        *edge = edge.copy(None, Some(&first.id));
                    }
                }
            }
        }
        graph
    }
}

/// Python's `add_edge` of `_draw.py`: one edge per pair of nodes, and the
/// `__end__` node added with the first edge to it.
fn add_edge(
    graph: &mut DrawableGraph,
    source: &str,
    target: &str,
    data: Option<String>,
    conditional: bool,
) {
    if graph.edges.iter().any(|edge| edge.source == source && edge.target == target) {
        return;
    }
    if !graph.contains(target) && target == END {
        let _ = graph.add_node(None, Some(END), None);
    }
    let _ = graph.add_edge(source, target, data, conditional);
}

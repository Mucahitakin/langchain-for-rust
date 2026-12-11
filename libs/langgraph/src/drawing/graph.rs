//! The drawable graph, LangChain's `langchain_core.runnables.graph.Graph`.

use serde_json::{Map, Value};

use langchain_core::Result;

use super::mermaid::{self, MermaidOptions};
use super::png::{self, MermaidPngOptions};

/// What a node of a drawing stands for, Python's `Node.data`: a runnable or
/// a schema (a pydantic model class).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum NodeData {
    /// A runnable, Python's `Runnable` node data.
    Runnable {
        /// Python's `lc_id()` of a serializable runnable, or the module path
        /// and class name of another one: for a node function
        /// `["langgraph", "_internal", "_runnable", "RunnableCallable"]`,
        /// for a compiled graph `["langgraph", "graph", "state",
        /// "CompiledStateGraph"]`.
        id: Vec<String>,
        /// Python's `get_name()` of the runnable.
        name: String,
    },
    /// A schema, Python's pydantic model class as node data.
    Schema {
        /// The class name, Python's `__name__`.
        name: String,
        /// Its JSON schema, Python's `model_json_schema()`, shown by
        /// [`DrawableGraph::to_json`] with schemas.
        schema: Option<Value>,
    },
}

impl NodeData {
    /// Data of a node function, Python's `RunnableCallable`.
    pub fn callable(name: impl Into<String>) -> Self {
        Self::Runnable {
            id: ["langgraph", "_internal", "_runnable", "RunnableCallable"]
                .map(str::to_owned)
                .to_vec(),
            name: name.into(),
        }
    }

    /// Data of a compiled graph, Python's `CompiledStateGraph`.
    pub fn compiled_graph(name: impl Into<String>) -> Self {
        Self::Runnable {
            id: ["langgraph", "graph", "state", "CompiledStateGraph"].map(str::to_owned).to_vec(),
            name: name.into(),
        }
    }

    /// Python's name of the data: `get_name()` of a runnable, `__name__`
    /// of a schema.
    fn name(&self) -> &str {
        match self {
            Self::Runnable { name, .. } | Self::Schema { name, .. } => name,
        }
    }
}

/// A node of a drawing, Python's `Node`.
#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    /// The unique identifier of the node.
    pub id: String,
    /// The name of the node, shown in drawings.
    pub name: String,
    /// What the node stands for.
    pub data: Option<NodeData>,
    /// Metadata, shown under the name in Mermaid drawings.
    pub metadata: Option<Map<String, Value>>,
}

impl Node {
    /// Python's `Node.copy(id=..., name=...)`: an empty value keeps the old one.
    #[must_use]
    pub fn copy(&self, id: Option<&str>, name: Option<&str>) -> Self {
        Self {
            id: id.filter(|id| !id.is_empty()).unwrap_or(&self.id).to_owned(),
            name: name.filter(|name| !name.is_empty()).unwrap_or(&self.name).to_owned(),
            data: self.data.clone(),
            metadata: self.metadata.clone(),
        }
    }
}

/// An edge of a drawing, Python's `Edge`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Edge {
    /// The id of the source node.
    pub source: String,
    /// The id of the target node.
    pub target: String,
    /// The label of the edge.
    pub data: Option<String>,
    /// Whether the edge is conditional, drawn dashed.
    pub conditional: bool,
}

impl Edge {
    /// Python's `Edge.copy(source=..., target=...)`: an empty value keeps the
    /// old one.
    #[must_use]
    pub fn copy(&self, source: Option<&str>, target: Option<&str>) -> Self {
        Self {
            source: source.filter(|s| !s.is_empty()).unwrap_or(&self.source).to_owned(),
            target: target.filter(|t| !t.is_empty()).unwrap_or(&self.target).to_owned(),
            data: self.data.clone(),
            conditional: self.conditional,
        }
    }
}

/// Python's `is_uuid`: whether `value` parses as a UUID, as `uuid.UUID(value)`
/// accepts it (with or without hyphens, braces and a `urn:uuid:` prefix).
pub fn is_uuid(value: &str) -> bool {
    let hex = value.replace("urn:", "").replace("uuid:", "");
    let hex = hex.trim_matches(|c| c == '{' || c == '}').replace('-', "");
    hex.len() == 32 && hex.chars().all(|c| c.is_ascii_hexdigit())
}

/// Python's `node_data_str`: the id, unless it is a UUID and there is data,
/// then the name of the data without a `Runnable` prefix.
pub fn node_data_str(id: &str, data: Option<&NodeData>) -> String {
    match data {
        Some(data) if is_uuid(id) => {
            let name = data.name();
            name.strip_prefix("Runnable").unwrap_or(name).to_owned()
        }
        _ => id.to_owned(),
    }
}

/// A graph to draw, Python's `langchain_core.runnables.graph.Graph`, as
/// [`Graph::get_graph`](crate::Graph::get_graph) returns it.
///
/// Nodes keep the order they were added in, as Python's dict does.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DrawableGraph {
    /// The nodes, in order.
    pub nodes: Vec<Node>,
    /// The edges, in order.
    pub edges: Vec<Edge>,
}

impl DrawableGraph {
    /// An empty graph.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether the graph has any nodes, Python's `__bool__`.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// The node with this id.
    pub fn node(&self, id: &str) -> Option<&Node> {
        self.nodes.iter().find(|node| node.id == id)
    }

    /// Whether a node has this id, Python's `id in graph.nodes`.
    pub fn contains(&self, id: &str) -> bool {
        self.node(id).is_some()
    }

    /// Python's `to_json`: nodes and edges as JSON. Nodes whose id is a
    /// UUID get their position instead.
    pub fn to_json(&self, with_schemas: bool) -> Value {
        let stable = |id: &str| -> Value {
            match self.nodes.iter().position(|node| node.id == id) {
                Some(index) if is_uuid(id) => Value::from(index),
                _ => Value::from(id),
            }
        };
        let edges: Vec<Value> = self
            .edges
            .iter()
            .map(|edge| {
                let mut out = Map::new();
                out.insert("source".into(), stable(&edge.source));
                out.insert("target".into(), stable(&edge.target));
                if let Some(data) = &edge.data {
                    out.insert("data".into(), Value::from(data.as_str()));
                }
                if edge.conditional {
                    out.insert("conditional".into(), Value::Bool(true));
                }
                Value::Object(out)
            })
            .collect();
        let nodes: Vec<Value> = self
            .nodes
            .iter()
            .map(|node| {
                let mut out = Map::new();
                out.insert("id".into(), stable(&node.id));
                out.extend(node_data_json(node, with_schemas));
                Value::Object(out)
            })
            .collect();
        let mut out = Map::new();
        out.insert("nodes".into(), Value::Array(nodes));
        out.insert("edges".into(), Value::Array(edges));
        Value::Object(out)
    }

    /// A new unique node id, Python's `uuid4().hex`.
    pub fn next_id(&self) -> String {
        langchain_core::utils::uuid4().replace('-', "")
    }

    /// Adds a node and returns it, Python's `add_node`: without an id, a
    /// new one. Fails with Python's `ValueError` message if the id is taken.
    pub fn add_node(
        &mut self,
        data: Option<NodeData>,
        id: Option<&str>,
        metadata: Option<Map<String, Value>>,
    ) -> Result<Node> {
        if let Some(id) = id
            && self.contains(id)
        {
            return Err(langchain_core::Error::Value(format!("Node with id {id} already exists")));
        }
        let id = match id {
            Some(id) if !id.is_empty() => id.to_owned(),
            _ => self.next_id(),
        };
        let name = node_data_str(&id, data.as_ref());
        let node = Node { id, name, data, metadata };
        self.nodes.push(node.clone());
        Ok(node)
    }

    /// Removes a node and its edges, Python's `remove_node`.
    pub fn remove_node(&mut self, id: &str) {
        self.nodes.retain(|node| node.id != id);
        self.edges.retain(|edge| edge.source != id && edge.target != id);
    }

    /// Removes a node only, Python's `graph.nodes.pop(id)`.
    pub(crate) fn pop_node(&mut self, id: &str) -> Option<Node> {
        let index = self.nodes.iter().position(|node| node.id == id)?;
        Some(self.nodes.remove(index))
    }

    /// Adds an edge and returns it, Python's `add_edge`: both nodes must be
    /// in the graph.
    pub fn add_edge(
        &mut self,
        source: &str,
        target: &str,
        data: Option<String>,
        conditional: bool,
    ) -> Result<Edge> {
        if !self.contains(source) {
            return Err(langchain_core::Error::Value(format!("Source node {source} not in graph")));
        }
        if !self.contains(target) {
            return Err(langchain_core::Error::Value(format!("Target node {target} not in graph")));
        }
        let edge = Edge { source: source.to_owned(), target: target.to_owned(), data, conditional };
        self.edges.push(edge.clone());
        Ok(edge)
    }

    /// Python's `dict.update` of the nodes: a node whose id is taken
    /// replaces the old one in its place.
    fn upsert(&mut self, node: Node) {
        match self.nodes.iter_mut().find(|old| old.id == node.id) {
            Some(old) => *old = node,
            None => self.nodes.push(node),
        }
    }

    /// Adds the nodes and edges of `graph`, with ids prefixed by
    /// `{prefix}:`, and returns its (prefixed) first and last nodes, Python's
    /// `extend`. Without a prefix, or when every id of `graph` is a UUID,
    /// ids stay as they are.
    pub fn extend(&mut self, graph: &Self, prefix: &str) -> (Option<Node>, Option<Node>) {
        let prefix = if graph.nodes.iter().all(|node| is_uuid(&node.id)) { "" } else { prefix };
        let prefixed =
            |id: &str| if prefix.is_empty() { id.to_owned() } else { format!("{prefix}:{id}") };
        for node in &graph.nodes {
            self.upsert(node.copy(Some(&prefixed(&node.id)), None));
        }
        for edge in &graph.edges {
            self.edges
                .push(edge.copy(Some(&prefixed(&edge.source)), Some(&prefixed(&edge.target))));
        }
        let first = graph.first_node().map(|node| node.copy(Some(&prefixed(&node.id)), None));
        let last = graph.last_node().map(|node| node.copy(Some(&prefixed(&node.id)), None));
        (first, last)
    }

    /// The same graph with nodes whose id is a UUID named by their unique
    /// readable names, Python's `reid`: a name shared by several nodes gets
    /// `_1`, `_2`, ...
    #[must_use]
    pub fn reid(&self) -> Self {
        let mut by_name: Vec<(&str, Vec<&str>)> = Vec::new();
        for node in &self.nodes {
            match by_name.iter_mut().find(|(name, _)| *name == node.name) {
                Some((_, ids)) => ids.push(&node.id),
                None => by_name.push((&node.name, vec![&node.id])),
            }
        }
        let label = |id: &str| -> String {
            if !is_uuid(id) {
                return id.to_owned();
            }
            for (name, ids) in &by_name {
                if let Some(index) = ids.iter().position(|other| *other == id) {
                    return if ids.len() == 1 {
                        (*name).to_owned()
                    } else {
                        format!("{name}_{}", index + 1)
                    };
                }
            }
            id.to_owned()
        };
        let mut out = Self::new();
        for node in &self.nodes {
            out.upsert(node.copy(Some(&label(&node.id)), None));
        }
        out.edges = self
            .edges
            .iter()
            .map(|edge| edge.copy(Some(&label(&edge.source)), Some(&label(&edge.target))))
            .collect();
        out
    }

    /// The single node that no edge leads to, Python's `first_node`.
    pub fn first_node(&self) -> Option<&Node> {
        first_node(self, &[])
    }

    /// The single node that no edge leaves, Python's `last_node`.
    pub fn last_node(&self) -> Option<&Node> {
        last_node(self, &[])
    }

    /// Removes the first node if another would take its place and it has a
    /// single outgoing edge, Python's `trim_first_node`.
    pub fn trim_first_node(&mut self) {
        let Some(first) = self.first_node().map(|node| node.id.clone()) else { return };
        let outgoing: std::collections::HashSet<&Edge> =
            self.edges.iter().filter(|edge| edge.source == first).collect();
        if first_node(self, &[first.as_str()]).is_some() && outgoing.len() == 1 {
            self.remove_node(&first);
        }
    }

    /// Removes the last node if another would take its place and it has a
    /// single incoming edge, Python's `trim_last_node`.
    pub fn trim_last_node(&mut self) {
        let Some(last) = self.last_node().map(|node| node.id.clone()) else { return };
        let incoming: std::collections::HashSet<&Edge> =
            self.edges.iter().filter(|edge| edge.target == last).collect();
        if last_node(self, &[last.as_str()]).is_some() && incoming.len() == 1 {
            self.remove_node(&last);
        }
    }

    /// The graph as Mermaid syntax, Python's `draw_mermaid`, with Python's
    /// defaults: see [`MermaidOptions`].
    pub fn draw_mermaid(&self) -> Result<String> {
        self.draw_mermaid_with(&MermaidOptions::default())
    }

    /// The graph as Mermaid syntax, Python's `draw_mermaid(...)` with
    /// arguments. Fails as Python does when two subgraphs share a name.
    pub fn draw_mermaid_with(&self, options: &MermaidOptions) -> Result<String> {
        let graph = self.reid();
        let first = graph.first_node().map(|node| node.id.clone());
        let last = graph.last_node().map(|node| node.id.clone());
        mermaid::draw_mermaid(
            &graph.nodes,
            &graph.edges,
            first.as_deref(),
            last.as_deref(),
            options,
        )
    }

    /// The graph as ASCII art, Python's `draw_ascii`, laid out by a port of
    /// grandalf's Sugiyama layout. Only the connected part Python draws is
    /// drawn; fails where Python raises (for example on an edge from a node
    /// to itself).
    pub fn draw_ascii(&self) -> Result<String> {
        let vertices: Vec<(String, String)> =
            self.nodes.iter().map(|node| (node.id.clone(), node.name.clone())).collect();
        super::ascii::draw_ascii(&vertices, &self.edges)
    }

    /// Prints [`draw_ascii`](Self::draw_ascii), Python's `print_ascii`.
    pub fn print_ascii(&self) -> Result<()> {
        println!("{}", self.draw_ascii()?);
        Ok(())
    }

    /// Renders the Mermaid drawing as a PNG image, Python's
    /// `draw_mermaid_png`: by default with the Mermaid.INK API
    /// (`https://mermaid.ink`), as Python does. See [`MermaidPngOptions`].
    pub async fn draw_mermaid_png(&self, options: &MermaidPngOptions) -> Result<Vec<u8>> {
        let syntax = self.draw_mermaid_with(&MermaidOptions {
            with_styles: true,
            curve_style: options.curve_style,
            node_colors: options.node_colors.clone(),
            wrap_label_n_words: options.wrap_label_n_words,
            frontmatter_config: options.frontmatter_config.clone(),
        })?;
        png::draw_mermaid_png(&syntax, options).await
    }
}

/// Python's `node_data_json`.
fn node_data_json(node: &Node, with_schemas: bool) -> Map<String, Value> {
    let mut out = Map::new();
    match &node.data {
        None => {}
        Some(NodeData::Runnable { id, .. }) => {
            out.insert("type".into(), "runnable".into());
            let mut data = Map::new();
            data.insert("id".into(), Value::from(id.clone()));
            data.insert("name".into(), node_data_str(&node.id, node.data.as_ref()).into());
            out.insert("data".into(), Value::Object(data));
        }
        Some(NodeData::Schema { schema, .. }) => {
            out.insert("type".into(), "schema".into());
            let data = match schema {
                Some(schema) if with_schemas => schema.clone(),
                _ => node_data_str(&node.id, node.data.as_ref()).into(),
            };
            out.insert("data".into(), data);
        }
    }
    if let Some(metadata) = &node.metadata {
        out.insert("metadata".into(), Value::Object(metadata.clone()));
    }
    out
}

/// Python's `_first_node`.
fn first_node<'a>(graph: &'a DrawableGraph, exclude: &[&str]) -> Option<&'a Node> {
    let targets: std::collections::HashSet<&str> = graph
        .edges
        .iter()
        .filter(|edge| !exclude.contains(&edge.source.as_str()))
        .map(|edge| edge.target.as_str())
        .collect();
    let found: Vec<&Node> = graph
        .nodes
        .iter()
        .filter(|node| !exclude.contains(&node.id.as_str()) && !targets.contains(node.id.as_str()))
        .collect();
    if found.len() == 1 { found.first().copied() } else { None }
}

/// Python's `_last_node`.
fn last_node<'a>(graph: &'a DrawableGraph, exclude: &[&str]) -> Option<&'a Node> {
    let sources: std::collections::HashSet<&str> = graph
        .edges
        .iter()
        .filter(|edge| !exclude.contains(&edge.target.as_str()))
        .map(|edge| edge.source.as_str())
        .collect();
    let found: Vec<&Node> = graph
        .nodes
        .iter()
        .filter(|node| !exclude.contains(&node.id.as_str()) && !sources.contains(node.id.as_str()))
        .collect();
    if found.len() == 1 { found.first().copied() } else { None }
}

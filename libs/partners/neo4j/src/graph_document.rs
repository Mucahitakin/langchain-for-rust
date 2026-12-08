//! Graph documents: nodes and relationships extracted from a source
//! document, as Python's `langchain_neo4j.graphs.graph_document`.

use langchain_core::Document;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// A node of a graph document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Node {
    /// Identifier, a string or a number.
    pub id: Value,
    /// The label, `Node` by default.
    #[serde(rename = "type")]
    pub node_type: String,
    /// Properties.
    #[serde(default)]
    pub properties: Map<String, Value>,
}

impl Node {
    /// A node with the identifier `id` and the label `node_type`.
    pub fn new(id: impl Into<Value>, node_type: impl Into<String>) -> Self {
        Self { id: id.into(), node_type: node_type.into(), properties: Map::new() }
    }

    /// Adds a property.
    #[must_use]
    pub fn with_property(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.properties.insert(key.into(), value.into());
        self
    }
}

/// A directed relationship between two nodes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Relationship {
    /// The start node.
    pub source: Node,
    /// The end node.
    pub target: Node,
    /// The type, such as `KNOWS`; spaces become `_` and letters are upper-cased
    /// when it is stored.
    #[serde(rename = "type")]
    pub rel_type: String,
    /// Properties.
    #[serde(default)]
    pub properties: Map<String, Value>,
}

impl Relationship {
    /// A relationship of type `rel_type` from `source` to `target`.
    pub fn new(source: Node, target: Node, rel_type: impl Into<String>) -> Self {
        Self { source, target, rel_type: rel_type.into(), properties: Map::new() }
    }

    /// Adds a property.
    #[must_use]
    pub fn with_property(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.properties.insert(key.into(), value.into());
        self
    }
}

/// Nodes and relationships, with the document they came from.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct GraphDocument {
    /// The nodes.
    pub nodes: Vec<Node>,
    /// The relationships.
    pub relationships: Vec<Relationship>,
    /// The source document, linked to the nodes with `MENTIONS` when
    /// `include_source` is set.
    pub source: Option<Document>,
}

impl GraphDocument {
    /// A graph document.
    pub fn new(
        nodes: Vec<Node>,
        relationships: Vec<Relationship>,
        source: Option<Document>,
    ) -> Self {
        Self { nodes, relationships, source }
    }
}

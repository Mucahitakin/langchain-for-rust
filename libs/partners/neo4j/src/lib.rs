//! Neo4j integration, as Python's `langchain-neo4j`:
//!
//! - [`Neo4jGraph`]: Cypher queries, the graph schema for prompts
//!   (optionally with property statistics) and imports of
//!   [`GraphDocument`]s;
//! - [`Neo4jVector`]: a vector store on a Neo4j vector index, with hybrid
//!   (vector and full-text) search, metadata [`filters`], custom retrieval
//!   queries, index creation and checks, and indexing of existing nodes;
//!   [`Neo4jTranslator`] turns a self-query filter into such a filter;
//! - [`Neo4jChatMessageHistory`]: chat history as a linked list of
//!   `Message` nodes;
//! - [`GraphCypherQAChain`]: answers questions by having a chat model write
//!   Cypher, with the prompts of Python, [`extract_cypher`] and the optional
//!   [`CypherQueryCorrector`].
//!
//! # Connection
//!
//! Everything runs through a [`Neo4jClient`], which speaks the Neo4j HTTP
//! Query API (Neo4j 5.19 or later, and Aura) through `langchain-http`
//! instead of the Bolt protocol of the Python driver: TLS through rustls,
//! no redirects, deadlines, response size limits, and credentials kept out
//! of errors and `Debug` output. Python reads `NEO4J_URI`, `NEO4J_USERNAME`,
//! `NEO4J_PASSWORD` and `NEO4J_DATABASE`; so does
//! [`Neo4jClient::from_env`], mapping Bolt URLs to HTTP ones (see
//! [`Neo4jClient`]).
//!
//! Query results have the shape of the Python driver's `Record.data()`,
//! except that a relationship returned on its own becomes `[{}, type, {}]`:
//! the Query API does not send the properties of its end nodes.
//!
//! # Security
//!
//! Generated Cypher can read or change anything the credentials allow.
//! Use narrowly scoped credentials; [`GraphCypherQAChain`] requires
//! `allow_dangerous_requests` and runs generated queries in read access
//! mode by default.

mod chain;
mod client;
pub mod cypher_utils;
pub mod filters;
mod graph;
mod graph_document;
mod history;
pub mod prompts;
pub mod schema;
mod translator;
mod value;
mod vector;

pub use chain::{
    EXAMPLE_KEY, GraphCypherQAChain, GraphCypherQAChainBuilder, GraphCypherQAOutput, INPUT_KEY,
    construct_schema,
};
pub use client::{
    AccessMode, DATABASE_VARIABLE, DEFAULT_DATABASE, Neo4jAuth, Neo4jClient, PASSWORD_VARIABLE,
    QueryResult, URI_VARIABLE, URL_VARIABLE, USERNAME_VARIABLE, error_code,
};
pub use cypher_utils::{CypherQueryCorrector, CypherSchema, extract_cypher};
pub use graph::{GraphStore, Neo4jGraph};
pub use graph_document::{GraphDocument, Node, Relationship};
pub use history::Neo4jChatMessageHistory;
pub use langchain_http::HttpConfig;
pub use translator::{FilteredNeo4jVector, Neo4jTranslator};
pub use value::py_repr;
pub use vector::{
    DistanceStrategy, IndexType, Neo4jVector, Neo4jVectorConfig, SearchOptions, SearchType,
    dict_to_yaml_str, remove_lucene_chars,
};

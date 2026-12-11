//! Question answering over a graph, as Python's `GraphCypherQAChain`.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use langchain_core::messages::{ContentBlock, ToolCall, ToolMessage};
use langchain_core::prompts::{PromptArgs, PromptTemplate};
use langchain_core::runnables::Runnable;
use langchain_core::{AiMessage, ChatModel, ChatRequest, Error, Message, Result};
use serde_json::{Map, Value, json};

use crate::client::AccessMode;
use crate::cypher_utils::{CypherQueryCorrector, CypherSchema, extract_cypher};
use crate::graph::GraphStore;
use crate::prompts::{CYPHER_GENERATION_TEMPLATE, CYPHER_QA_TEMPLATE, FUNCTION_RESPONSE_SYSTEM};
use crate::schema::{format_schema, py_str};
use crate::value::py_repr_rows;

/// Key of the question among the inputs (Python's `input_key`).
pub const INPUT_KEY: &str = "query";
/// Key of the few-shot examples among the inputs (Python's `example_key`).
pub const EXAMPLE_KEY: &str = "examples";
/// The tool call id Python's function response uses.
const TOOL_ID: &str = "call_H7fABDuzEau48T10Qn0Lsh0D";

const DANGEROUS_REQUESTS: &str = "In order to use this chain, you must acknowledge that it can make \
dangerous requests by setting `allow_dangerous_requests` to `True`.You must narrowly scope the \
permissions of the database connection to only include necessary permissions. Failure to do so \
may result in data corruption or loss or reading sensitive data if such data is present in the \
database.Only use this chain if you understand the risks and have taken the necessary \
precautions. See https://docs.langchain.com/oss/python/security-policy for more information.";

/// Python's `construct_schema`: the schema text restricted to
/// `include_types`, or without `exclude_types`.
pub fn construct_schema(
    structured_schema: &Value,
    include_types: &[String],
    exclude_types: &[String],
    is_enhanced: bool,
) -> String {
    let keep = |name: &str| {
        if include_types.is_empty() {
            !exclude_types.iter().any(|t| t == name)
        } else {
            include_types.iter().any(|t| t == name)
        }
    };
    let filter_props = |key: &str| -> Map<String, Value> {
        structured_schema
            .get(key)
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
            .filter(|(name, _)| keep(name))
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect()
    };
    let relationships: Vec<Value> = structured_schema
        .get("relationships")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|rel| {
            ["start", "end", "type"]
                .iter()
                .all(|key| keep(&rel.get(*key).map(py_str).unwrap_or_default()))
        })
        .cloned()
        .collect();
    let filtered = json!({
        "node_props": filter_props("node_props"),
        "rel_props": filter_props("rel_props"),
        "relationships": relationships,
    });
    format_schema(&filtered, is_enhanced)
}

/// What [`GraphCypherQAChain`] returns.
#[derive(Debug, Clone, PartialEq)]
pub struct GraphCypherQAOutput {
    /// The answer (Python's `result`): text, or with `return_direct` the
    /// rows of the query as a JSON list.
    pub result: Value,
    /// With `return_intermediate_steps`: `[{"query": cypher}, {"context":
    /// rows}]` (no context with `return_direct`).
    pub intermediate_steps: Option<Vec<Value>>,
}

/// Answers questions about a graph: a chat model writes a Cypher query from
/// the schema and the question, the query runs, and a chat model (the same
/// or another) answers from the first `top_k` rows.
///
/// # Security
///
/// The model writes the queries. Building the chain fails unless
/// [`allow_dangerous_requests`](GraphCypherQAChainBuilder::allow_dangerous_requests)
/// is set, as in Python. In addition, generated queries run in read access
/// mode by default, so Neo4j refuses writes; turn that off with
/// [`read_only(false)`](GraphCypherQAChainBuilder::read_only) to run them
/// as Python does. Either way, connect with credentials scoped to what the
/// application needs.
///
/// ```no_run
/// # async fn demo(model: std::sync::Arc<dyn langchain_core::ChatModel>) -> langchain_core::Result<()> {
/// use std::sync::Arc;
/// use langchain_neo4j::{GraphCypherQAChain, Neo4jClient, Neo4jGraph};
///
/// let graph = Arc::new(Neo4jGraph::connect(Neo4jClient::from_env()?).await?);
/// let chain = GraphCypherQAChain::builder(graph)
///     .llm(model)
///     .allow_dangerous_requests(true)
///     .build()?;
/// let answer = chain.invoke("Who acted in Top Gun?").await?;
/// println!("{}", answer.result);
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct GraphCypherQAChain {
    graph: Arc<dyn GraphStore>,
    cypher_llm: Arc<dyn ChatModel>,
    qa_llm: Arc<dyn ChatModel>,
    cypher_prompt: PromptTemplate,
    qa_prompt: PromptTemplate,
    graph_schema: String,
    top_k: usize,
    return_intermediate_steps: bool,
    return_direct: bool,
    cypher_query_corrector: Option<CypherQueryCorrector>,
    use_function_response: bool,
    function_response_system: String,
    access_mode: AccessMode,
}

impl fmt::Debug for GraphCypherQAChain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GraphCypherQAChain")
            .field("cypher_llm", &self.cypher_llm.model_name())
            .field("qa_llm", &self.qa_llm.model_name())
            .field("top_k", &self.top_k)
            .field("return_direct", &self.return_direct)
            .field("access_mode", &self.access_mode)
            .finish_non_exhaustive()
    }
}

/// Builds a [`GraphCypherQAChain`], as Python's `from_llm`.
#[must_use]
pub struct GraphCypherQAChainBuilder {
    graph: Arc<dyn GraphStore>,
    llm: Option<Arc<dyn ChatModel>>,
    cypher_llm: Option<Arc<dyn ChatModel>>,
    qa_llm: Option<Arc<dyn ChatModel>>,
    cypher_prompt: Option<PromptTemplate>,
    qa_prompt: Option<PromptTemplate>,
    include_types: Vec<String>,
    exclude_types: Vec<String>,
    validate_cypher: bool,
    top_k: usize,
    return_intermediate_steps: bool,
    return_direct: bool,
    use_function_response: bool,
    function_response_system: String,
    allow_dangerous_requests: bool,
    read_only: bool,
}

impl GraphCypherQAChainBuilder {
    /// The model for both steps, unless [`cypher_llm`](Self::cypher_llm) or
    /// [`qa_llm`](Self::qa_llm) replaces it for one.
    pub fn llm(mut self, model: Arc<dyn ChatModel>) -> Self {
        self.llm = Some(model);
        self
    }

    /// The model that writes Cypher.
    pub fn cypher_llm(mut self, model: Arc<dyn ChatModel>) -> Self {
        self.cypher_llm = Some(model);
        self
    }

    /// The model that answers.
    pub fn qa_llm(mut self, model: Arc<dyn ChatModel>) -> Self {
        self.qa_llm = Some(model);
        self
    }

    /// Replaces [`CYPHER_GENERATION_TEMPLATE`]; it may use `schema`,
    /// `examples`, `question` and any other input.
    pub fn cypher_prompt(mut self, prompt: PromptTemplate) -> Self {
        self.cypher_prompt = Some(prompt);
        self
    }

    /// Replaces [`CYPHER_QA_TEMPLATE`]; it may use `context` and `question`.
    pub fn qa_prompt(mut self, prompt: PromptTemplate) -> Self {
        self.qa_prompt = Some(prompt);
        self
    }

    /// Only these node labels and relationship types go in the schema.
    pub fn include_types(mut self, types: Vec<String>) -> Self {
        self.include_types = types;
        self
    }

    /// These node labels and relationship types stay out of the schema.
    pub fn exclude_types(mut self, types: Vec<String>) -> Self {
        self.exclude_types = types;
        self
    }

    /// Fixes relationship directions of generated queries against the
    /// schema with [`CypherQueryCorrector`]; queries that cannot fit are not
    /// run.
    pub fn validate_cypher(mut self, validate: bool) -> Self {
        self.validate_cypher = validate;
        self
    }

    /// Rows of the query given to the answering model (10).
    pub fn top_k(mut self, top_k: usize) -> Self {
        self.top_k = top_k;
        self
    }

    /// Returns the query and its rows with the answer.
    pub fn return_intermediate_steps(mut self, enabled: bool) -> Self {
        self.return_intermediate_steps = enabled;
        self
    }

    /// Returns the rows of the query instead of an answer.
    pub fn return_direct(mut self, enabled: bool) -> Self {
        self.return_direct = enabled;
        self
    }

    /// Gives the rows to the answering model as the result of a tool call
    /// (`GetInformation`) after a system message, instead of the QA prompt.
    pub fn use_function_response(mut self, enabled: bool) -> Self {
        self.use_function_response = enabled;
        self
    }

    /// Replaces [`FUNCTION_RESPONSE_SYSTEM`].
    pub fn function_response_system(mut self, system: impl Into<String>) -> Self {
        self.function_response_system = system.into();
        self
    }

    /// Acknowledges that the model writes the queries that run on the
    /// database. Required.
    pub fn allow_dangerous_requests(mut self, allow: bool) -> Self {
        self.allow_dangerous_requests = allow;
        self
    }

    /// Runs generated queries in read access mode (`true` by default), so
    /// the database refuses writes. `false` runs them as Python does.
    pub fn read_only(mut self, read_only: bool) -> Self {
        self.read_only = read_only;
        self
    }

    /// Checks the settings as Python's `from_llm` and constructor do, and
    /// takes the schema of the graph as it is now.
    pub fn build(self) -> Result<GraphCypherQAChain> {
        let invalid = |message: &str| Err(Error::InvalidInput(message.to_owned()));
        if self.llm.is_none() && self.qa_llm.is_none() && self.cypher_llm.is_none() {
            return invalid("At least one LLM must be provided");
        }
        if self.llm.is_some() && self.qa_llm.is_some() && self.cypher_llm.is_some() {
            return invalid(
                "You can specify up to two of 'cypher_llm', 'qa_llm', and 'llm', but not all \
                 three simultaneously.",
            );
        }
        let (Some(qa_llm), Some(cypher_llm)) = (
            self.qa_llm.or_else(|| self.llm.clone()),
            self.cypher_llm.or_else(|| self.llm.clone()),
        ) else {
            return invalid(
                "If `llm` is not provided, both `qa_llm` and `cypher_llm` must be provided.",
            );
        };
        if !self.exclude_types.is_empty() && !self.include_types.is_empty() {
            return invalid(
                "Either `exclude_types` or `include_types` can be provided, but not both",
            );
        }
        let structured = self.graph.get_structured_schema();
        let graph_schema = construct_schema(
            &structured,
            &self.include_types,
            &self.exclude_types,
            self.graph.is_enhanced_schema(),
        );
        let cypher_query_corrector = self.validate_cypher.then(|| {
            CypherQueryCorrector::new(
                structured
                    .get("relationships")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .map(|rel| {
                        let part = |key: &str| rel.get(key).map(py_str).unwrap_or_default();
                        CypherSchema::new(part("start"), part("type"), part("end"))
                    })
                    .collect(),
            )
        });
        if !self.allow_dangerous_requests {
            return Err(Error::Config(DANGEROUS_REQUESTS.into()));
        }
        Ok(GraphCypherQAChain {
            graph: self.graph,
            cypher_llm,
            qa_llm,
            cypher_prompt: match self.cypher_prompt {
                Some(prompt) => prompt,
                None => PromptTemplate::new(CYPHER_GENERATION_TEMPLATE)?,
            },
            qa_prompt: match self.qa_prompt {
                Some(prompt) => prompt,
                None => PromptTemplate::new(CYPHER_QA_TEMPLATE)?,
            },
            graph_schema,
            top_k: self.top_k,
            return_intermediate_steps: self.return_intermediate_steps,
            return_direct: self.return_direct,
            cypher_query_corrector,
            use_function_response: self.use_function_response,
            function_response_system: self.function_response_system,
            access_mode: if self.read_only { AccessMode::Read } else { AccessMode::Write },
        })
    }
}

impl GraphCypherQAChain {
    /// Starts building a chain on `graph`.
    pub fn builder(graph: Arc<dyn GraphStore>) -> GraphCypherQAChainBuilder {
        GraphCypherQAChainBuilder {
            graph,
            llm: None,
            cypher_llm: None,
            qa_llm: None,
            cypher_prompt: None,
            qa_prompt: None,
            include_types: Vec::new(),
            exclude_types: Vec::new(),
            validate_cypher: false,
            top_k: 10,
            return_intermediate_steps: false,
            return_direct: false,
            use_function_response: false,
            function_response_system: FUNCTION_RESPONSE_SYSTEM.to_owned(),
            allow_dangerous_requests: false,
            read_only: true,
        }
    }

    /// The schema text given to the Cypher prompt.
    pub fn graph_schema(&self) -> &str {
        &self.graph_schema
    }

    /// Answers `question`.
    pub async fn invoke(&self, question: &str) -> Result<GraphCypherQAOutput> {
        let mut inputs = HashMap::new();
        inputs.insert(INPUT_KEY.to_owned(), question.to_owned());
        self.call(&inputs).await
    }

    /// Runs the chain on Python-style inputs: `query` (required),
    /// `examples` (optional) and any other variable of a custom Cypher
    /// prompt. A missing `examples` reads `None` in the prompt, as in
    /// Python.
    pub async fn call(&self, inputs: &HashMap<String, String>) -> Result<GraphCypherQAOutput> {
        let question = inputs
            .get(INPUT_KEY)
            .ok_or_else(|| {
                Error::InvalidInput(format!("Missing some input keys: {{'{INPUT_KEY}'}}"))
            })?
            .clone();
        let mut args = PromptArgs::new()
            .text("question", question.clone())
            .text("examples", inputs.get(EXAMPLE_KEY).cloned().unwrap_or_else(|| "None".into()))
            .text("schema", self.graph_schema.clone());
        for (name, value) in inputs {
            args = args.text(name.clone(), value.clone());
        }
        let prompt = self.cypher_prompt.format(&args)?;
        let reply =
            self.cypher_llm.generate(&ChatRequest::new(vec![Message::human(prompt)])).await?;
        let mut cypher = extract_cypher(&reply.text());
        if let Some(corrector) = &self.cypher_query_corrector {
            cypher = corrector.correct_query(&cypher);
        }
        let mut steps = vec![json!({"query": cypher})];
        let (fields, rows) = if cypher.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            let mut result = self.graph.run(&cypher, &Map::new(), self.access_mode).await?;
            result.rows.truncate(self.top_k);
            (result.fields, result.rows)
        };
        let context = Value::Array(rows.iter().cloned().map(Value::Object).collect());
        let result = if self.return_direct {
            context
        } else {
            steps.push(json!({"context": context}));
            let context_text = py_repr_rows(&fields, &rows);
            let answer = if self.use_function_response {
                let mut call = AiMessage::new("");
                call.content = vec![ContentBlock::ToolCall(ToolCall {
                    extras: Default::default(),
                    id: TOOL_ID.into(),
                    name: "GetInformation".into(),
                    args: json!({"question": question}),
                })];
                let messages = vec![
                    Message::system(self.function_response_system.clone()),
                    Message::human(question.clone()),
                    Message::Ai(call),
                    Message::Tool(ToolMessage {
                        tool_call_id: TOOL_ID.into(),
                        name: "GetInformation".into(),
                        content: context_text,
                        ..ToolMessage::default()
                    }),
                ];
                self.qa_llm.generate(&ChatRequest::new(messages)).await?
            } else {
                let args = PromptArgs::new()
                    .text("question", question.clone())
                    .text("context", context_text);
                let prompt = self.qa_prompt.format(&args)?;
                self.qa_llm.generate(&ChatRequest::new(vec![Message::human(prompt)])).await?
            };
            Value::String(answer.text())
        };
        Ok(GraphCypherQAOutput {
            result,
            intermediate_steps: self.return_intermediate_steps.then_some(steps),
        })
    }
}

impl Runnable for GraphCypherQAChain {
    type Input = String;
    type Output = GraphCypherQAOutput;

    async fn invoke(&self, input: String) -> Result<GraphCypherQAOutput> {
        GraphCypherQAChain::invoke(self, &input).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_schema_types() {
        let schema = json!({
            "node_props": {"Person": [{"property": "name", "type": "STRING"}],
                           "Movie": [{"property": "title", "type": "STRING"}]},
            "rel_props": {},
            "relationships": [{"start": "Person", "type": "ACTED_IN", "end": "Movie"}]
        });
        assert_eq!(
            construct_schema(&schema, &[], &["Movie".into()], false),
            "Node properties:\nPerson {name: STRING}\nRelationship properties:\n\nThe relationships:\n"
        );
        assert!(
            construct_schema(
                &schema,
                &["Person".into(), "Movie".into(), "ACTED_IN".into()],
                &[],
                false
            )
            .ends_with("(:Person)-[:ACTED_IN]->(:Movie)")
        );
    }
}

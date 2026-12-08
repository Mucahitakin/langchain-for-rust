//! The prompts of [`GraphCypherQAChain`](crate::GraphCypherQAChain), word
//! for word those of `langchain_neo4j.chains.graph_qa.prompts`.

/// Asks for a Cypher statement; variables `schema`, `examples` and
/// `question`.
pub const CYPHER_GENERATION_TEMPLATE: &str = "Task:Generate Cypher statement to query a graph database.
Instructions:
Use only the provided relationship types and properties in the schema.
Do not use any other relationship types or properties that are not provided.
Schema:
{schema}
Note: Do not include any explanations or apologies in your responses.
Do not respond to any questions that might ask anything else than for you to construct a Cypher statement.
Do not include any text except the generated Cypher statement.

Examples (optional):
{examples}

The question is:
{question}";

/// Asks for an answer from the query results; variables `context` and
/// `question`.
pub const CYPHER_QA_TEMPLATE: &str = "You are an assistant that helps to form nice and human understandable answers.
The information part contains the provided information that you must use to construct an answer.
The provided information is authoritative, you must never doubt it or try to use your internal knowledge to correct it.
Make the answer sound as a response to the question. Do not mention that you based the result on the given information.
Here is an example:

Question: Which managers own Neo4j stocks?
Context:[manager:CTL LLC, manager:JANE STREET GROUP LLC]
Helpful Answer: CTL LLC, JANE STREET GROUP LLC owns Neo4j stocks.

Follow this example when generating answers.
If the provided information is empty, say that you don't know the answer.
Information:
{context}

Question: {question}
Helpful Answer:";

/// The system message used with `use_function_response`.
pub const FUNCTION_RESPONSE_SYSTEM: &str = "You are an assistant that helps to form nice and human
understandable answers based on the provided information from tools.
Do not add any other information that wasn't present in the tools, and use
very concise style in interpreting results!
";

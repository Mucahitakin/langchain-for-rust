//! Tools over a SQL database, LangChain's `QuerySQLDatabaseTool`,
//! `InfoSQLDatabaseTool`, `ListSQLDatabaseTool` and `QuerySQLCheckerTool`,
//! and the `SQLDatabaseToolkit` that bundles them, over
//! [`SQLDatabase`].
//!
//! `sql_db_query` runs whatever the model writes, as in Python: give it a
//! database user with only the rights the agent should have.

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::Result;
use langchain_core::language_models::{ChatModel, ChatRequest};
use langchain_core::messages::Message;
use langchain_core::tools::{Tool, ToolDefinition};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use super::common::{definition, parse_args};
use crate::utilities::SQLDatabase;

/// The prompt of [`QuerySQLCheckerTool`], Python's `QUERY_CHECKER`.
pub const QUERY_CHECKER: &str = "
{query}
Double check the {dialect} query above for common mistakes, including:
- Using NOT IN with NULL values
- Using UNION when UNION ALL should have been used
- Using BETWEEN for exclusive ranges
- Data type mismatch in predicates
- Properly quoting identifiers
- Using the correct number of arguments for functions
- Casting to the correct data type
- Using the proper columns for joins

If there are any of the above mistakes, rewrite the query. If there are no mistakes, just reproduce the original query.

Output the final SQL query only.

SQL Query: ";

const QUERY_DESCRIPTION: &str = "
    Execute a SQL query against the database and get back the result..
    If the query is not correct, an error message will be returned.
    If an error is returned, rewrite the query, check the query, and try again.
    ";

const INFO_DESCRIPTION: &str = "Get the schema and sample rows for the specified SQL tables.";

const LIST_DESCRIPTION: &str =
    "Input is an empty string, output is a comma-separated list of tables in the database.";

const CHECKER_DESCRIPTION: &str = "
    Use this tool to double check if your query is correct before executing it.
    Always use this tool before executing a query with sql_db_query!
    ";

/// Arguments of [`QuerySQLDatabaseTool`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct QuerySQLDatabaseInput {
    /// A detailed and correct SQL query.
    pub query: String,
}

/// Arguments of [`InfoSQLDatabaseTool`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct InfoSQLDatabaseInput {
    /// A comma-separated list of the table names for which to return the
    /// schema. Example input: 'table1, table2, table3'
    pub table_names: String,
}

/// Arguments of [`ListSQLDatabaseTool`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct ListSQLDatabaseInput {
    /// An empty string
    #[serde(default)]
    pub tool_input: String,
}

/// Arguments of [`QuerySQLCheckerTool`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct QuerySQLCheckerInput {
    /// A detailed and SQL query to be checked.
    pub query: String,
}

macro_rules! sql_tool {
    ($name:ident, $python:literal) => {
        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_struct($python).field("name", &self.definition.name).finish_non_exhaustive()
            }
        }

        impl $name {
            /// Replaces the description the model reads.
            #[must_use]
            pub fn with_description(mut self, description: impl Into<String>) -> Self {
                self.definition.description = description.into();
                self
            }
        }
    };
}

/// Runs a query and returns the rows, or `Error: …`, LangChain's
/// `QuerySQLDatabaseTool` (`sql_db_query`).
#[derive(Clone)]
pub struct QuerySQLDatabaseTool {
    definition: ToolDefinition,
    db: SQLDatabase,
}

sql_tool!(QuerySQLDatabaseTool, "QuerySQLDatabaseTool");

impl QuerySQLDatabaseTool {
    /// The tool over `db`.
    pub fn new(db: SQLDatabase) -> Self {
        Self {
            definition: definition::<QuerySQLDatabaseInput>("sql_db_query", QUERY_DESCRIPTION),
            db,
        }
    }
}

#[async_trait]
impl Tool for QuerySQLDatabaseTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let QuerySQLDatabaseInput { query } = parse_args(args)?;
        self.db.run_no_throw(&query).await
    }
}

/// Returns the schema and sample rows of tables, LangChain's
/// `InfoSQLDatabaseTool` (`sql_db_schema`).
#[derive(Clone)]
pub struct InfoSQLDatabaseTool {
    definition: ToolDefinition,
    db: SQLDatabase,
}

sql_tool!(InfoSQLDatabaseTool, "InfoSQLDatabaseTool");

impl InfoSQLDatabaseTool {
    /// The tool over `db`.
    pub fn new(db: SQLDatabase) -> Self {
        Self {
            definition: definition::<InfoSQLDatabaseInput>("sql_db_schema", INFO_DESCRIPTION),
            db,
        }
    }
}

#[async_trait]
impl Tool for InfoSQLDatabaseTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let InfoSQLDatabaseInput { table_names } = parse_args(args)?;
        let names: Vec<String> = table_names.split(',').map(|t| t.trim().to_owned()).collect();
        self.db.get_table_info_no_throw(Some(&names)).await
    }
}

/// Lists the usable tables, LangChain's `ListSQLDatabaseTool`
/// (`sql_db_list_tables`).
#[derive(Clone)]
pub struct ListSQLDatabaseTool {
    definition: ToolDefinition,
    db: SQLDatabase,
}

sql_tool!(ListSQLDatabaseTool, "ListSQLDatabaseTool");

impl ListSQLDatabaseTool {
    /// The tool over `db`.
    pub fn new(db: SQLDatabase) -> Self {
        Self {
            definition: definition::<ListSQLDatabaseInput>("sql_db_list_tables", LIST_DESCRIPTION),
            db,
        }
    }
}

#[async_trait]
impl Tool for ListSQLDatabaseTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let _: ListSQLDatabaseInput = parse_args(args)?;
        Ok(self.db.get_usable_table_names().join(", "))
    }
}

/// Asks a model to check a query, LangChain's `QuerySQLCheckerTool`
/// (`sql_db_query_checker`): [`QUERY_CHECKER`] filled with the query and the
/// dialect, sent as one human message, and the reply's text returned.
#[derive(Clone)]
pub struct QuerySQLCheckerTool {
    definition: ToolDefinition,
    db: SQLDatabase,
    llm: Arc<dyn ChatModel>,
    template: String,
}

sql_tool!(QuerySQLCheckerTool, "QuerySQLCheckerTool");

impl QuerySQLCheckerTool {
    /// The tool over `db`, checking with `llm`.
    pub fn new(db: SQLDatabase, llm: Arc<dyn ChatModel>) -> Self {
        Self {
            definition: definition::<QuerySQLCheckerInput>(
                "sql_db_query_checker",
                CHECKER_DESCRIPTION,
            ),
            db,
            llm,
            template: QUERY_CHECKER.into(),
        }
    }
}

#[async_trait]
impl Tool for QuerySQLCheckerTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let QuerySQLCheckerInput { query } = parse_args(args)?;
        // `PromptTemplate.format`: each variable replaced once, in one pass.
        let mut prompt = String::new();
        let mut rest = self.template.as_str();
        while let Some(start) = rest.find('{') {
            prompt.push_str(&rest[..start]);
            let after = &rest[start..];
            if let Some(value) = after.strip_prefix("{query}") {
                prompt.push_str(&query);
                rest = value;
            } else if let Some(value) = after.strip_prefix("{dialect}") {
                prompt.push_str(self.db.dialect());
                rest = value;
            } else {
                prompt.push('{');
                rest = &after[1..];
            }
        }
        prompt.push_str(rest);
        let reply = self.llm.generate(&ChatRequest::new(vec![Message::human(prompt)])).await?;
        Ok(reply.text())
    }
}

/// The SQL tools over one database, LangChain's `SQLDatabaseToolkit`.
#[derive(Clone)]
pub struct SQLDatabaseToolkit {
    db: SQLDatabase,
    llm: Arc<dyn ChatModel>,
}

impl fmt::Debug for SQLDatabaseToolkit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SQLDatabaseToolkit").field("db", &self.db).finish_non_exhaustive()
    }
}

impl SQLDatabaseToolkit {
    /// The toolkit over `db`, checking queries with `llm`.
    pub fn new(db: SQLDatabase, llm: Arc<dyn ChatModel>) -> Self {
        Self { db, llm }
    }

    /// The database's dialect, `dialect`.
    pub fn dialect(&self) -> &'static str {
        self.db.dialect()
    }

    /// `sql_db_query`, `sql_db_schema`, `sql_db_list_tables` and
    /// `sql_db_query_checker`, in that order, with the toolkit's
    /// descriptions, `get_tools()`.
    pub fn get_tools(&self) -> Vec<Arc<dyn Tool>> {
        let list = ListSQLDatabaseTool::new(self.db.clone());
        let info = InfoSQLDatabaseTool::new(self.db.clone()).with_description(format!(
            "Input to this tool is a comma-separated list of tables, output is the schema and \
             sample rows for those tables. Be sure that the tables actually exist by calling {} \
             first! Example Input: table1, table2, table3",
            list.definition.name
        ));
        let query = QuerySQLDatabaseTool::new(self.db.clone()).with_description(format!(
            "Input to this tool is a detailed and correct SQL query, output is a result from the \
             database. If the query is not correct, an error message will be returned. If an \
             error is returned, rewrite the query, check the query, and try again. If you \
             encounter an issue with Unknown column 'xxxx' in 'field list', use {} to query the \
             correct table fields.",
            info.definition.name
        ));
        let checker = QuerySQLCheckerTool::new(self.db.clone(), Arc::clone(&self.llm))
            .with_description(format!(
                "Use this tool to double check if your query is correct before executing it. \
                 Always use this tool before executing a query with {}!",
                query.definition.name
            ));
        vec![Arc::new(query), Arc::new(info), Arc::new(list), Arc::new(checker)]
    }

    /// `table_info` and `table_names` of the database, `get_context()`.
    ///
    /// # Errors
    ///
    /// A database error.
    pub async fn get_context(&self) -> Result<std::collections::BTreeMap<String, String>> {
        self.db.get_context().await
    }
}

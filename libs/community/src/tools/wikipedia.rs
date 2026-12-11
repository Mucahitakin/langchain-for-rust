//! Wikipedia lookups, LangChain's `WikipediaQueryRun`, over the
//! [`WikipediaAPIWrapper`] of the Wikipedia retriever: a search, then the
//! summary of each of the top pages.
//!
//! No key is needed.

use std::fmt;

use async_trait::async_trait;
use langchain_core::Result;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_http::HttpConfig;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use super::common::{definition, parse_args};
use crate::retrievers::WikipediaAPIWrapper;

const DESCRIPTION: &str = "A wrapper around Wikipedia. Useful for when you need to answer \
     general questions about people, places, companies, facts, historical events, or other \
     subjects. Input should be a search query.";

/// Arguments of [`WikipediaQueryRun`].
#[derive(Debug, Deserialize, JsonSchema)]
pub struct WikipediaInput {
    /// query to look up on wikipedia
    pub query: String,
}

/// Searches Wikipedia and returns `Page: {title}\nSummary: {summary}` for
/// each of the top 3 pages (`top_k_results`), separated by blank lines, cut
/// to 4000 characters (`doc_content_chars_max`), as LangChain's
/// `WikipediaQueryRun` (`WikipediaAPIWrapper.run`).
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::tools::WikipediaQueryRun;
/// use langchain_core::Tool;
/// use serde_json::json;
///
/// let tool = WikipediaQueryRun::with_language("de")?.with_top_k_results(1);
/// let text = tool.call(json!({"query": "Rust (Programmiersprache)"})).await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct WikipediaQueryRun {
    definition: ToolDefinition,
    api_wrapper: WikipediaAPIWrapper,
}

impl fmt::Debug for WikipediaQueryRun {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WikipediaQueryRun")
            .field("name", &self.definition.name)
            .field("api_wrapper", &self.api_wrapper)
            .finish()
    }
}

impl WikipediaQueryRun {
    /// The tool `wikipedia` for English Wikipedia.
    pub fn new() -> Result<Self> {
        Ok(Self::with_api_wrapper(WikipediaAPIWrapper::new()?))
    }

    /// The tool for the Wikipedia in `language`, such as `de` or `pt-br`
    /// (2 to 20 lowercase letters and `-`).
    pub fn with_language(language: &str) -> Result<Self> {
        Ok(Self::with_api_wrapper(WikipediaAPIWrapper::with_language(language)?))
    }

    /// Uses another MediaWiki site or limits; `config.base_url` is the full
    /// URL of its `api.php`.
    pub fn with_config(config: HttpConfig) -> Result<Self> {
        Ok(Self::with_api_wrapper(WikipediaAPIWrapper::with_config(config)?))
    }

    /// The tool over this wrapper, Python's `api_wrapper`.
    pub fn with_api_wrapper(api_wrapper: WikipediaAPIWrapper) -> Self {
        Self { definition: definition::<WikipediaInput>("wikipedia", DESCRIPTION), api_wrapper }
    }

    /// Reads the top `k` pages (3 by default).
    #[must_use]
    pub fn with_top_k_results(mut self, k: usize) -> Self {
        self.api_wrapper = self.api_wrapper.with_top_k_results(k);
        self
    }

    /// Cuts the returned text to `max` characters (4000 by default).
    #[must_use]
    pub fn with_max_doc_content_length(mut self, max: usize) -> Self {
        self.api_wrapper = self.api_wrapper.with_doc_content_chars_max(max);
        self
    }

    /// Renames the tool. Names are 1 to 64 ASCII letters, digits, `_` or `-`.
    pub fn with_name(mut self, name: &str) -> Result<Self> {
        self.definition.name = name.to_owned();
        self.definition.validate()?;
        Ok(self)
    }

    /// Replaces the description the model reads.
    #[must_use]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.definition.description = description.into();
        self
    }
}

#[async_trait]
impl Tool for WikipediaQueryRun {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let WikipediaInput { query } = parse_args(args)?;
        self.api_wrapper.run(&query).await
    }
}

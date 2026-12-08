//! Google Scholar through SerpApi, like `GoogleScholarAPIWrapper` and
//! `GoogleScholarQueryRun` of LangChain Python.
//!
//! The key (`SERP_API_KEY` for [`GoogleScholarAPIWrapper::from_env`], the
//! variable LangChain Python reads for this wrapper) travels as the
//! `api_key` query parameter, as SerpApi requires; it is removed from
//! errors and never appears in `Debug` output.
//!
//! Results are fetched 20 at a time (`start`, `num`, `hl` and `lr`), with
//! the same paging as Python, and printed as `Title`, `Authors`, `Summary`
//! and `Total-Citations` blocks separated by blank lines.

use langchain_core::{Result, SecretString};
use langchain_http::HttpConfig;

use super::common::{default_config, query_run_tool};
use super::serpapi_engine::{ENDPOINT, SerpApiEngine};
use crate::pyjson::PyJson;

/// Environment variable read by [`GoogleScholarAPIWrapper::from_env`].
pub const SERP_API_KEY_VARIABLE: &str = "SERP_API_KEY";
const NO_RESULT: &str = "No good Google Scholar Result was found";
/// Results of one SerpApi page.
const PAGE_SIZE: usize = 20;

/// Searches Google Scholar through SerpApi (`engine=google_scholar`).
#[derive(Debug, Clone)]
pub struct GoogleScholarAPIWrapper {
    engine: SerpApiEngine,
    top_k_results: usize,
    hl: String,
    lr: String,
}

impl GoogleScholarAPIWrapper {
    /// A wrapper with this key: 10 results, `hl=en`, `lr=lang_en`.
    pub fn new(serp_api_key: &SecretString) -> Result<Self> {
        Self::with_config(serp_api_key, default_config(ENDPOINT))
    }

    /// Reads the key from `SERP_API_KEY`.
    pub fn from_env() -> Result<Self> {
        Self::new(&SecretString::from_env(SERP_API_KEY_VARIABLE)?)
    }

    /// Uses another endpoint or limits, for example a test server.
    pub fn with_config(serp_api_key: &SecretString, config: HttpConfig) -> Result<Self> {
        Ok(Self {
            engine: SerpApiEngine::new("google_scholar", serp_api_key, config)?,
            top_k_results: 10,
            hl: "en".into(),
            lr: "lang_en".into(),
        })
    }

    /// How many results to return (`top_k_results`, 10 by default).
    #[must_use]
    pub fn with_top_k_results(mut self, top_k_results: usize) -> Self {
        self.top_k_results = top_k_results;
        self
    }

    /// The interface language (`hl`, `en` by default).
    #[must_use]
    pub fn with_hl(mut self, hl: impl Into<String>) -> Self {
        self.hl = hl.into();
        self
    }

    /// The languages of the results (`lr`, `lang_en` by default).
    #[must_use]
    pub fn with_lr(mut self, lr: impl Into<String>) -> Self {
        self.lr = lr.into();
        self
    }

    async fn page(&self, query: &str, start: usize, num: usize) -> Result<Vec<PyJson>> {
        let (start, num) = (start.to_string(), num.to_string());
        let reply = self
            .engine
            .search(&[
                ("q", query),
                ("start", &start),
                ("hl", &self.hl),
                ("num", &num),
                ("lr", &self.lr),
            ])
            .await?;
        Ok(reply.get("organic_results").and_then(PyJson::as_list).unwrap_or_default().to_vec())
    }

    /// Searches Google Scholar and prints the results as Python does.
    pub async fn run(&self, query: &str) -> Result<String> {
        let k = self.top_k_results;
        let mut total = Vec::new();
        let mut page = 0;
        // Python: `while page < max(top_k_results - 20, 1)`.
        let bound = k.saturating_sub(PAGE_SIZE).max(1);
        while page < bound {
            let results = self.page(query, page, k.min(PAGE_SIZE)).await?;
            let empty = results.is_empty();
            total.extend(results);
            if empty {
                break;
            }
            page += PAGE_SIZE;
        }
        if !k.is_multiple_of(PAGE_SIZE) && page > PAGE_SIZE && !total.is_empty() {
            total.extend(self.page(query, page, k % PAGE_SIZE).await?);
        }
        if total.is_empty() {
            return Ok(NO_RESULT.into());
        }
        let docs: Vec<String> = total.iter().map(format_result).collect();
        Ok(self.engine.redact(docs.join("\n\n")))
    }
}

fn format_result(result: &PyJson) -> String {
    let text = |value: Option<&PyJson>| value.map(PyJson::py_str).unwrap_or_default();
    let info = result.get("publication_info");
    let authors: Vec<String> = info
        .and_then(|info| info.get("authors"))
        .and_then(PyJson::as_list)
        .unwrap_or_default()
        .iter()
        .map(|author| text(author.get("name")))
        .collect();
    format!(
        "Title: {}\nAuthors: {}\nSummary: {}\nTotal-Citations: {}",
        text(result.get("title")),
        authors.join(","),
        text(info.and_then(|info| info.get("summary"))),
        text(
            result.get("inline_links").and_then(|l| l.get("cited_by")).and_then(|c| c.get("total"))
        ),
    )
}

query_run_tool!(
    /// Searches Google Scholar, like `GoogleScholarQueryRun` of LangChain
    /// Python (name `google_scholar`).
    GoogleScholarQueryRun,
    GoogleScholarAPIWrapper,
    "google_scholar",
    "A wrapper around Google Scholar Search. Useful for when you need to get information \
     aboutresearch papers from Google ScholarInput should be a search query."
);

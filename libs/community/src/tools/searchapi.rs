//! SearchApi.io, like `SearchApiAPIWrapper`, `SearchAPIRun` and
//! `SearchAPIResults` of LangChain Python.
//!
//! Requests go to `GET /api/v1/search` with the engine (`google` by
//! default), the query `q` and any extra parameters; the key
//! (`SEARCHAPI_API_KEY` for [`SearchApiAPIWrapper::from_env`]) travels as a
//! bearer token, is removed from errors and never appears in `Debug`
//! output.
//!
//! [`SearchApiRun`] boils the reply down to text as Python does: the answer
//! box's answer or snippet, the knowledge graph's description, or the
//! snippets of the organic results, the descriptions of the jobs, or the
//! titles and links of the videos or images. [`SearchApiResults`] returns
//! the whole reply as Python prints a `dict`.

use std::fmt;

use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};

use super::common::{default_config, query_run_tool, query_string};
use crate::pyjson::PyJson;

const PROVIDER: &str = "searchapi";
const ENDPOINT: &str = "https://www.searchapi.io";
/// Environment variable read by [`SearchApiAPIWrapper::from_env`].
pub const SEARCHAPI_API_KEY_VARIABLE: &str = "SEARCHAPI_API_KEY";
const NO_RESULT: &str = "No good search result found";

/// A client of the SearchApi.io search API.
#[derive(Clone)]
pub struct SearchApiAPIWrapper {
    http: HttpClient,
    engine: String,
}

impl fmt::Debug for SearchApiAPIWrapper {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SearchApiAPIWrapper").field("engine", &self.engine).finish_non_exhaustive()
    }
}

impl SearchApiAPIWrapper {
    /// A wrapper with this key, searching Google.
    pub fn new(searchapi_api_key: &SecretString) -> Result<Self> {
        Self::with_config(searchapi_api_key, default_config(ENDPOINT))
    }

    /// Reads the key from `SEARCHAPI_API_KEY`.
    pub fn from_env() -> Result<Self> {
        Self::new(&SecretString::from_env(SEARCHAPI_API_KEY_VARIABLE)?)
    }

    /// Uses another endpoint or limits, for example a test server.
    pub fn with_config(searchapi_api_key: &SecretString, config: HttpConfig) -> Result<Self> {
        if searchapi_api_key.expose().trim().is_empty() {
            return Err(Error::Config("the SearchApi key is empty".into()));
        }
        let http = HttpClient::new(PROVIDER, config)?.with_secret(
            "authorization",
            "Bearer ",
            searchapi_api_key,
        )?;
        Ok(Self { http, engine: "google".into() })
    }

    /// The search engine (`engine`, `google` by default), such as
    /// `google_news`, `google_jobs`, `youtube` or `bing`.
    #[must_use]
    pub fn with_engine(mut self, engine: impl Into<String>) -> Self {
        self.engine = engine.into();
        self
    }

    /// The engine searched.
    pub fn engine(&self) -> &str {
        &self.engine
    }

    /// The reply to a search for `query` with extra parameters, such as
    /// `("num", "5")` or `("gl", "us")`.
    pub async fn results(&self, query: &str, params: &[(&str, &str)]) -> Result<serde_json::Value> {
        Ok(self.fetch(query, params).await?.to_value())
    }

    async fn fetch(&self, query: &str, params: &[(&str, &str)]) -> Result<PyJson> {
        let mut pairs: Vec<(&str, &str)> = vec![("engine", &self.engine), ("q", query)];
        for (name, value) in params {
            pairs.retain(|(n, _)| n != name);
            pairs.push((name, value));
        }
        self.http.get_json(&format!("/api/v1/search?{}", query_string(&pairs))).await
    }

    /// The reply to a search, as Python prints a `dict`.
    pub async fn results_text(&self, query: &str, params: &[(&str, &str)]) -> Result<String> {
        Ok(self.fetch(query, params).await?.py_repr())
    }

    /// The reply to a search for `query`, as Python prints a `dict`; what
    /// [`SearchApiResults`] returns.
    pub async fn results_json(&self, query: &str) -> Result<String> {
        self.results_text(query, &[]).await
    }

    /// A search for `query`, boiled down to text as Python does.
    pub async fn run(&self, query: &str) -> Result<String> {
        self.run_with(query, &[]).await
    }

    /// [`run`](Self::run) with extra parameters.
    pub async fn run_with(&self, query: &str, params: &[(&str, &str)]) -> Result<String> {
        result_as_string(&self.fetch(query, params).await?)
    }
}

/// `_result_as_string` of Python.
fn result_as_string(result: &PyJson) -> Result<String> {
    let missing = |key: &str| Error::Tool(format!("the reply has no `{key}`"));
    let text = |value: &PyJson, key: &str| value.get(key).map(PyJson::py_str);
    let lines = |key: &str, line: &dyn Fn(&PyJson) -> Option<Result<String>>| -> Result<String> {
        let items = result.get(key).and_then(PyJson::as_list).unwrap_or_default();
        Ok(items.iter().filter_map(line).collect::<Result<Vec<_>>>()?.join("\n"))
    };
    if let Some(answer_box) = result.get("answer_box") {
        if let Some(answer) = text(answer_box, "answer") {
            return Ok(answer);
        }
        if let Some(snippet) = text(answer_box, "snippet") {
            return Ok(snippet);
        }
    }
    if let Some(graph) = result.get("knowledge_graph") {
        return text(graph, "description").ok_or_else(|| missing("description"));
    }
    if result.get("organic_results").is_some() {
        return lines("organic_results", &|r| text(r, "snippet").map(Ok));
    }
    if result.get("jobs").is_some() {
        return lines("jobs", &|r| text(r, "description").map(Ok));
    }
    if result.get("videos").is_some() {
        return lines("videos", &|r| {
            let title = text(r, "title")?;
            Some(
                text(r, "link")
                    .map(|link| format!("Title: \"{title}\" Link: {link}"))
                    .ok_or_else(|| missing("link")),
            )
        });
    }
    if result.get("images").is_some() {
        return lines("images", &|r| {
            let original = r.get("original")?;
            Some(match (text(r, "title"), text(original, "link")) {
                (Some(title), Some(link)) => Ok(format!("Title: \"{title}\" Link: {link}")),
                (None, _) => Err(missing("title")),
                (_, None) => Err(missing("link")),
            })
        });
    }
    Ok(NO_RESULT.into())
}

query_run_tool!(
    /// Searches through SearchApi.io and returns text, like `SearchAPIRun`
    /// of LangChain Python (name `searchapi`).
    SearchApiRun,
    SearchApiAPIWrapper,
    "searchapi",
    "Google search API provided by SearchApi.io.This tool is handy when you need to answer \
     questions about current events.Input should be a search query."
);

query_run_tool!(
    /// Searches through SearchApi.io and returns the whole reply as Python
    /// prints a `dict`, like `SearchAPIResults` of LangChain Python (name
    /// `searchapi_results_json`).
    SearchApiResults,
    SearchApiAPIWrapper,
    "searchapi_results_json",
    "Google search API provided by SearchApi.io.This tool is handy when you need to answer \
     questions about current events.The input should be a search query and the output is a \
     JSON object with the query results.",
    results_json
);

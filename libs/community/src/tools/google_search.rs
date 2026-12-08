//! Google Search through the Custom Search JSON API, like
//! `GoogleSearchAPIWrapper`, `GoogleSearchRun` and `GoogleSearchResults` of
//! `langchain-google-community`.
//!
//! Requests go to `GET /customsearch/v1` (or `/customsearch/v1/siterestrict`
//! with [`GoogleSearchAPIWrapper::with_siterestrict`]) with the query `q`,
//! the search engine id `cx`, `num` and the key `key`. The key and engine id
//! come from `GOOGLE_API_KEY` and `GOOGLE_CSE_ID` for
//! [`GoogleSearchAPIWrapper::from_env`]; the key is removed from errors and
//! never appears in `Debug` output.
//!
//! [`GoogleSearchRun`] returns the snippets of the `k` (10) first results
//! joined by spaces; [`GoogleSearchResults`] returns the title, link,
//! snippet, image and thumbnail of the 4 first results, as Python prints a
//! list of `dict`s.

use std::fmt;

use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};

use super::common::{default_config, query_run_tool, query_string};
use crate::pyjson::PyJson;

const PROVIDER: &str = "google-search";
const ENDPOINT: &str = "https://customsearch.googleapis.com";
/// Environment variable of the API key read by
/// [`GoogleSearchAPIWrapper::from_env`].
pub const GOOGLE_API_KEY_VARIABLE: &str = "GOOGLE_API_KEY";
/// Environment variable of the search engine id read by
/// [`GoogleSearchAPIWrapper::from_env`].
pub const GOOGLE_CSE_ID_VARIABLE: &str = "GOOGLE_CSE_ID";
const NO_RESULT: &str = "No good Google Search Result was found";

/// A client of the Custom Search JSON API.
#[derive(Clone)]
pub struct GoogleSearchAPIWrapper {
    http: HttpClient,
    api_key: SecretString,
    cse_id: String,
    k: usize,
    siterestrict: bool,
}

impl fmt::Debug for GoogleSearchAPIWrapper {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GoogleSearchAPIWrapper")
            .field("google_cse_id", &self.cse_id)
            .field("k", &self.k)
            .field("siterestrict", &self.siterestrict)
            .finish_non_exhaustive()
    }
}

impl GoogleSearchAPIWrapper {
    /// A wrapper with this key and Programmable Search Engine id, returning
    /// 10 results.
    pub fn new(google_api_key: &SecretString, google_cse_id: &str) -> Result<Self> {
        Self::with_config(google_api_key, google_cse_id, default_config(ENDPOINT))
    }

    /// Reads the key from `GOOGLE_API_KEY` and the engine id from
    /// `GOOGLE_CSE_ID`.
    pub fn from_env() -> Result<Self> {
        let cse_id = SecretString::from_env(GOOGLE_CSE_ID_VARIABLE)?;
        Self::new(&SecretString::from_env(GOOGLE_API_KEY_VARIABLE)?, cse_id.expose())
    }

    /// Uses another endpoint or limits, for example a test server.
    pub fn with_config(
        google_api_key: &SecretString,
        google_cse_id: &str,
        config: HttpConfig,
    ) -> Result<Self> {
        let api_key = SecretString::new(google_api_key.expose().trim());
        if api_key.expose().is_empty() {
            return Err(Error::Config("the Google API key is empty".into()));
        }
        if google_cse_id.trim().is_empty() {
            return Err(Error::Config("the Google search engine id is empty".into()));
        }
        let http = HttpClient::new(PROVIDER, config)?.with_redacted(&api_key);
        Ok(Self {
            http,
            api_key,
            cse_id: google_cse_id.trim().to_owned(),
            k: 10,
            siterestrict: false,
        })
    }

    /// Results of [`run`](Self::run) (`k`, 10 by default; the API returns
    /// at most 10).
    #[must_use]
    pub fn with_k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }

    /// Uses the Site Restricted JSON API (`siterestrict`).
    #[must_use]
    pub fn with_siterestrict(mut self, siterestrict: bool) -> Self {
        self.siterestrict = siterestrict;
        self
    }

    /// The `items` of a search for `query` with extra parameters of the
    /// API, such as `("dateRestrict", "d7")`.
    pub async fn search(
        &self,
        query: &str,
        params: &[(&str, &str)],
    ) -> Result<Vec<serde_json::Value>> {
        Ok(self.items(query, params).await?.iter().map(PyJson::to_value).collect())
    }

    async fn items(&self, query: &str, params: &[(&str, &str)]) -> Result<Vec<PyJson>> {
        let mut pairs: Vec<(&str, &str)> = vec![("q", query), ("cx", &self.cse_id)];
        for (name, value) in params {
            pairs.retain(|(n, _)| n != name);
            pairs.push((name, value));
        }
        pairs.push(("key", self.api_key.expose()));
        let path =
            if self.siterestrict { "/customsearch/v1/siterestrict" } else { "/customsearch/v1" };
        let reply: PyJson = self.http.get_json(&format!("{path}?{}", query_string(&pairs))).await?;
        Ok(reply.get("items").and_then(PyJson::as_list).unwrap_or_default().to_vec())
    }

    /// The snippets of the first `k` results, joined by spaces.
    pub async fn run(&self, query: &str) -> Result<String> {
        let k = self.k.to_string();
        let results = self.items(query, &[("num", &k)]).await?;
        if results.is_empty() {
            return Ok(NO_RESULT.into());
        }
        let snippets: Vec<String> =
            results.iter().filter_map(|r| r.get("snippet")).map(PyJson::py_str).collect();
        Ok(snippets.join(" "))
    }

    /// The title, link and, when present, snippet, image and thumbnail of
    /// the first `num_results` results, as Python's `results` (or
    /// `[{"Result": "No good Google Search Result was found"}]`).
    pub async fn results(
        &self,
        query: &str,
        num_results: usize,
        search_params: &[(&str, &str)],
    ) -> Result<serde_json::Value> {
        Ok(self.metadata(query, num_results, search_params).await?.to_value())
    }

    async fn metadata(
        &self,
        query: &str,
        num_results: usize,
        search_params: &[(&str, &str)],
    ) -> Result<PyJson> {
        let num = num_results.to_string();
        let mut params = vec![("num", num.as_str())];
        params.extend_from_slice(search_params);
        let results = self.items(query, &params).await?;
        if results.is_empty() {
            return Ok(PyJson::List(vec![PyJson::Dict(vec![(
                "Result".into(),
                PyJson::Str(NO_RESULT.into()),
            )])]));
        }
        let missing = |key: &str| Error::Tool(format!("a result has no `{key}`"));
        let mut metadata = Vec::new();
        for result in &results {
            let mut entry = vec![
                ("title".to_owned(), result.get("title").cloned().ok_or_else(|| missing("title"))?),
                ("link".to_owned(), result.get("link").cloned().ok_or_else(|| missing("link"))?),
            ];
            if let Some(snippet) = result.get("snippet") {
                entry.push(("snippet".into(), snippet.clone()));
            }
            let pagemap = result.get("pagemap");
            for (key, name) in [("cse_image", "image"), ("cse_thumbnail", "thumbnail")] {
                let first = pagemap.and_then(|p| p.get(key)).and_then(|l| l.at(0));
                if let Some(first) = first {
                    entry.push((name.into(), first.get("src").cloned().unwrap_or_default()));
                }
            }
            metadata.push(PyJson::Dict(entry));
        }
        Ok(PyJson::List(metadata))
    }

    /// [`results`](Self::results) of the 4 first results as Python prints
    /// them; what [`GoogleSearchResults`] returns.
    pub async fn results_text(&self, query: &str) -> Result<String> {
        Ok(self.metadata(query, 4, &[]).await?.py_repr())
    }
}

query_run_tool!(
    /// Searches Google and returns the snippets, like `GoogleSearchRun` of
    /// `langchain-google-community` (name `google_search`).
    GoogleSearchRun,
    GoogleSearchAPIWrapper,
    "google_search",
    "A wrapper around Google Search. Useful for when you need to answer questions about \
     current events. Input should be a search query."
);

query_run_tool!(
    /// Searches Google and returns the 4 first results with their
    /// metadata, like `GoogleSearchResults` of `langchain-google-community`
    /// (name `google_search_results_json`).
    GoogleSearchResults,
    GoogleSearchAPIWrapper,
    "google_search_results_json",
    "A wrapper around Google Search. Useful for when you need to answer questions about \
     current events. Input should be a search query. Output is a JSON array of the query \
     results",
    results_text
);

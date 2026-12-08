//! Google Jobs through SerpApi, like `GoogleJobsAPIWrapper` and
//! `GoogleJobsQueryRun` of LangChain Python: the reply describes the first
//! job found (title, company, location and description), framed by lines
//! of underscores as in Python.
//!
//! The key (`SERPAPI_API_KEY` for [`GoogleJobsAPIWrapper::from_env`])
//! travels as the `api_key` query parameter, as SerpApi requires; it is
//! removed from errors and never appears in `Debug` output.

use langchain_core::{Result, SecretString};
use langchain_http::HttpConfig;

use super::common::{default_config, query_run_tool};
use super::serpapi_engine::{ENDPOINT, SerpApiEngine, field, item, nth};

/// Environment variable read by [`GoogleJobsAPIWrapper::from_env`].
pub const SERPAPI_API_KEY_VARIABLE: &str = "SERPAPI_API_KEY";
const RULE: &str = "_______________________________________________";

/// Searches Google Jobs through SerpApi.
#[derive(Debug, Clone)]
pub struct GoogleJobsAPIWrapper {
    engine: SerpApiEngine,
}

impl GoogleJobsAPIWrapper {
    /// A wrapper with this key.
    pub fn new(serp_api_key: &SecretString) -> Result<Self> {
        Self::with_config(serp_api_key, default_config(ENDPOINT))
    }

    /// Reads the key from `SERPAPI_API_KEY`.
    pub fn from_env() -> Result<Self> {
        Self::new(&SecretString::from_env(SERPAPI_API_KEY_VARIABLE)?)
    }

    /// Uses another endpoint or limits, for example a test server.
    pub fn with_config(serp_api_key: &SecretString, config: HttpConfig) -> Result<Self> {
        Ok(Self { engine: SerpApiEngine::new("google_jobs", serp_api_key, config)? })
    }

    /// Searches Google Jobs and describes the first job as Python does. A
    /// reply without jobs is an error, as in Python.
    pub async fn run(&self, query: &str) -> Result<String> {
        let reply = self.engine.search(&[("q", query)]).await?;
        let job = nth(item(&reply, "jobs_results")?, "jobs_results", 0)?;
        let text = format!(
            "\n{RULE}\nJob Title: {}\nCompany Name: {}\nLocation: {}\nDescription: {}\n{RULE}\n\n",
            field(job, "title")?,
            field(job, "company_name")?,
            field(job, "location")?,
            field(job, "description")?,
        );
        Ok(self.engine.redact(text))
    }
}

query_run_tool!(
    /// Searches Google Jobs, like `GoogleJobsQueryRun` of LangChain Python
    /// (name `google_jobs`).
    GoogleJobsQueryRun,
    GoogleJobsAPIWrapper,
    "google_jobs",
    "A wrapper around Google Jobs Search. Useful for when you need to get information \
     aboutgoogle search Jobs from Google JobsInput should be a search query."
);

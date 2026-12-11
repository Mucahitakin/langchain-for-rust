//! Apify integration, like the Python package `langchain-apify`.
//!
//! - [`ApifyWrapper`] runs an Actor ([`call_actor`](ApifyWrapper::call_actor))
//!   or a saved Actor task ([`call_actor_task`](ApifyWrapper::call_actor_task)),
//!   waits for the run to finish and returns an [`ApifyDatasetLoader`] over
//!   the run's default dataset.
//! - [`ApifyDatasetLoader`] turns the items of a dataset into documents with
//!   a mapping function, page by page.
//! - [`ApifyActorsTool`] offers one Actor to a model as a tool. Its argument
//!   schema and description come from the input schema and description of
//!   the Actor's default build, as in Python.
//! - The ready-made tools of Python's `langchain_apify.tools` (core, search
//!   and social media tools such as [`ApifyRunActorTool`],
//!   [`ApifyGoogleSearchTool`] or [`ApifyTwitterScraperTool`]) return a JSON
//!   envelope of the run and its items.
//! - [`ApifyCrawlLoader`] crawls a website into documents, and
//!   [`ApifySearchRetriever`] searches the web with the RAG Web Browser.
//!
//! # Auth
//!
//! The token (`APIFY_TOKEN`, or the older `APIFY_API_TOKEN`, for the
//! `from_env` constructors) is sent as `Authorization: Bearer <token>`. It is
//! a [`SecretString`](langchain_core::SecretString): it is removed from
//! errors and left out of `Debug` output. Requests also carry
//! `x-apify-integration-platform: langchain`, as the Python client sends.
//!
//! # Safety
//!
//! Requests go through `langchain-http`: TLS, no redirects, deadlines and
//! bounded replies. Starting a run is never retried, so one call never
//! starts (and pays for) two runs; reads (run status, dataset pages) retry
//! transient failures. Ids that go into URL paths are percent-encoded.
//!
//! As in Python, no tool needs approval by default, although Actors run on
//! paid infrastructure and may act on the world: add it per tool with
//! `with_approval(true)` or for the agent with its human-in-the-loop
//! middleware. Like Python, [`ApifyActorsTool`] returns
//! the dataset items as JSON wrapped in untrusted-content markers with a
//! random id, so the model treats scraped text as data; fake markers inside
//! the content are removed.
//!
//! # Differences from Python
//!
//! - Tool names are cut to 64 characters, the longest name models accept.
//! - The JSON schema property order in the tool description follows the
//!   Actor's input schema, but objects nested inside `default`, `prefill`
//!   or `enum` values have their keys sorted.
//! - Runs that end as `FAILED`, `ABORTED` or `TIMED-OUT` are treated as in
//!   Python: their dataset is still read. [`ApifyWrapper::run_actor`] and
//!   [`ApifyWrapper::run_actor_task`] return the [`ActorRun`] with its status
//!   for callers that want to check it.
//! - `APIFY_CORE_TOOLS`, `APIFY_SEARCH_TOOLS` and `APIFY_SOCIAL_TOOLS` are
//!   functions here ([`apify_core_tools`], [`apify_search_tools`],
//!   [`apify_social_tools`]) that build the tools, in the same order.

mod client;
mod json;
mod loader;
mod search;
mod tool;
mod tools;
mod tools_client;
mod wrapper;

pub use client::{ActorRun, RunOptions};
pub use langchain_http::HttpConfig;
pub use loader::{ApifyDatasetLoader, DatasetMappingFunction};
pub use search::{ApifyCrawlLoader, ApifySearchRetriever};
pub use tool::ApifyActorsTool;
pub use tools::{
    ApifyEcommerceScraperTool, ApifyFacebookPostsScraperTool, ApifyGetDatasetItemsTool,
    ApifyGoogleMapsTool, ApifyGoogleSearchTool, ApifyInstagramScraperTool,
    ApifyLinkedInProfileDetailTool, ApifyLinkedInProfilePostsTool, ApifyLinkedInProfileSearchTool,
    ApifyRagWebBrowserTool, ApifyRunActorAndGetDatasetTool, ApifyRunActorTool,
    ApifyRunTaskAndGetDatasetTool, ApifyRunTaskTool, ApifyScrapeUrlTool, ApifyTikTokScraperTool,
    ApifyTwitterScraperTool, ApifyWebCrawlerTool, ApifyYouTubeScraperTool, apify_core_tools,
    apify_search_tools, apify_social_tools,
};
pub use wrapper::ApifyWrapper;

/// The Apify API endpoint (API version 2 lives under `/v2`).
pub const API_URL: &str = "https://api.apify.com";

/// Environment variable read by the `from_env` constructors.
pub const TOKEN_VARIABLE: &str = "APIFY_TOKEN";

/// Older environment variable, read when [`TOKEN_VARIABLE`] is not set.
pub const LEGACY_TOKEN_VARIABLE: &str = "APIFY_API_TOKEN";

/// Reads the token from [`TOKEN_VARIABLE`], else [`LEGACY_TOKEN_VARIABLE`].
pub(crate) fn token_from_env() -> langchain_core::Result<langchain_core::SecretString> {
    use langchain_core::SecretString;
    match SecretString::from_env(TOKEN_VARIABLE) {
        Ok(token) if !token.expose().trim().is_empty() => Ok(token),
        _ => SecretString::from_env(LEGACY_TOKEN_VARIABLE)
            .ok()
            .filter(|token| !token.expose().trim().is_empty())
            .ok_or_else(|| langchain_core::Error::Config(client::TOKEN_NOT_SET.into())),
    }
}

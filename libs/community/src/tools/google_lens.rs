//! Google Lens through SerpApi, like `GoogleLensAPIWrapper` and
//! `GoogleLensQueryRun` of LangChain Python: the input is the URL of an
//! image, and the reply lists the subject Google recognized, the visually
//! matching images, and the link of a reverse image search.
//!
//! As in Python, a failed search (an error status, or a reply whose
//! `search_metadata.status` is not `Success`) returns the text
//! `Google Lens search failed` rather than an error. Unlike Python, the
//! image URL is percent-encoded in the request.
//!
//! The key (`SERPAPI_API_KEY` for [`GoogleLensAPIWrapper::from_env`])
//! travels as the `api_key` query parameter, as SerpApi requires; it is
//! removed from errors and never appears in `Debug` output.

use langchain_core::{Result, SecretString};
use langchain_http::HttpConfig;

use super::common::{default_config, query_run_tool};
use super::serpapi_engine::{ENDPOINT, SerpApiEngine, field, item, nth};

/// Environment variable read by [`GoogleLensAPIWrapper::from_env`].
pub const SERPAPI_API_KEY_VARIABLE: &str = "SERPAPI_API_KEY";
const FAILED: &str = "Google Lens search failed";

/// Searches Google Lens through SerpApi.
#[derive(Debug, Clone)]
pub struct GoogleLensAPIWrapper {
    engine: SerpApiEngine,
}

impl GoogleLensAPIWrapper {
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
        Ok(Self { engine: SerpApiEngine::new("google_lens", serp_api_key, config)? })
    }

    /// Searches Google Lens for the image at `url` and prints the matches
    /// as Python does.
    pub async fn run(&self, url: &str) -> Result<String> {
        let Some(reply) = self.engine.search_raw(&[("url", url)]).await? else {
            return Ok(FAILED.into());
        };
        let status = item(&reply, "search_metadata")?;
        if field(status, "status")? != "Success" {
            return Ok(FAILED.into());
        }
        let mut xs = String::new();
        if let Some(subject) = reply.get("knowledge_graph").filter(|g| g.is_truthy()) {
            let subject = nth(subject, "knowledge_graph", 0)?;
            xs +=
                &format!("Subject:{}({})\n", field(subject, "title")?, field(subject, "subtitle")?);
            xs += &format!("Link to subject:{}\n\n", field(subject, "link")?);
        }
        xs += "Related Images:\n\n";
        for image in item(&reply, "visual_matches")?.as_list().unwrap_or_default() {
            xs += &format!("Title: {}\n", field(image, "title")?);
            xs += &format!("Source({}): {}\n", field(image, "source")?, field(image, "link")?);
            xs += &format!("Image: {}\n\n", field(image, "thumbnail")?);
        }
        if let Some(reverse) = reply.get("reverse_image_search") {
            xs += &format!("Reverse Image SearchLink: {}\n", field(reverse, "link")?);
        }
        Ok(self.engine.redact(xs))
    }
}

query_run_tool!(
    /// Searches Google Lens with an image URL, like `GoogleLensQueryRun` of
    /// LangChain Python (name `google_lens`).
    GoogleLensQueryRun,
    GoogleLensAPIWrapper,
    "google_lens",
    "A wrapper around Google Lens Search. Useful for when you need to get information \
     relatedto an image from Google LensInput should be a url to an image."
);

//! Google Places, like `GooglePlacesAPIWrapper` and `GooglePlacesTool` of
//! `langchain-google-community`, over the Places API's text search
//! (`/maps/api/place/textsearch/json`) and place details
//! (`/maps/api/place/details/json`), the endpoints `googlemaps.Client`
//! calls.
//!
//! For each place found (all of them, or `top_k_results`), the details are
//! fetched and printed as a numbered entry with the name, address, place
//! id, phone number and website (`Unknown` when missing). As in Python, a
//! place whose details cannot be fetched is left out, and a text search
//! whose `status` is neither `OK` nor `ZERO_RESULTS` is an error.
//!
//! The key (`GPLACES_API_KEY` for [`GooglePlacesAPIWrapper::from_env`])
//! travels as the `key` query parameter, as the API requires; it is removed
//! from errors and never appears in `Debug` output.

use std::fmt;

use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};

use super::common::{default_config, query_run_tool, query_string};
use crate::pyjson::PyJson;

const PROVIDER: &str = "google-places";
const ENDPOINT: &str = "https://maps.googleapis.com";
/// Environment variable read by [`GooglePlacesAPIWrapper::from_env`].
pub const GPLACES_API_KEY_VARIABLE: &str = "GPLACES_API_KEY";
const NO_RESULT: &str = "Google Places did not find any places that match the description";

/// A client of the Google Places API.
#[derive(Clone)]
pub struct GooglePlacesAPIWrapper {
    http: HttpClient,
    api_key: SecretString,
    top_k_results: Option<usize>,
}

impl fmt::Debug for GooglePlacesAPIWrapper {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GooglePlacesAPIWrapper")
            .field("top_k_results", &self.top_k_results)
            .finish_non_exhaustive()
    }
}

impl GooglePlacesAPIWrapper {
    /// A wrapper with this Google Maps Platform key, returning every place
    /// found.
    pub fn new(gplaces_api_key: &SecretString) -> Result<Self> {
        Self::with_config(gplaces_api_key, default_config(ENDPOINT))
    }

    /// Reads the key from `GPLACES_API_KEY`.
    pub fn from_env() -> Result<Self> {
        Self::new(&SecretString::from_env(GPLACES_API_KEY_VARIABLE)?)
    }

    /// Uses another endpoint or limits, for example a test server.
    pub fn with_config(gplaces_api_key: &SecretString, config: HttpConfig) -> Result<Self> {
        let api_key = SecretString::new(gplaces_api_key.expose().trim());
        if api_key.expose().is_empty() {
            return Err(Error::Config("the Google Places key is empty".into()));
        }
        let http = HttpClient::new(PROVIDER, config)?.with_redacted(&api_key);
        Ok(Self { http, api_key, top_k_results: None })
    }

    /// Returns at most `top_k_results` places (all by default).
    #[must_use]
    pub fn with_top_k_results(mut self, top_k_results: usize) -> Self {
        self.top_k_results = Some(top_k_results);
        self
    }

    async fn get(&self, path: &str, pairs: &[(&str, &str)]) -> Result<PyJson> {
        let mut pairs = pairs.to_vec();
        pairs.push(("key", self.api_key.expose()));
        let reply: PyJson = self.http.get_json(&format!("{path}?{}", query_string(&pairs))).await?;
        let status = reply.get("status").and_then(PyJson::as_str).unwrap_or("OK");
        if status != "OK" && status != "ZERO_RESULTS" {
            let detail = reply.get("error_message").and_then(PyJson::as_str).unwrap_or_default();
            let message =
                format!("{status}: {detail}").replace(self.api_key.expose(), "[REDACTED]");
            return Err(Error::Provider {
                provider: PROVIDER.into(),
                status: None,
                message: message.trim_end_matches([':', ' ']).to_owned(),
                retryable: status == "OVER_QUERY_LIMIT",
                retry_after: None,
            });
        }
        Ok(reply)
    }

    /// Searches places matching `query` and prints their details as Python
    /// does.
    pub async fn run(&self, query: &str) -> Result<String> {
        let reply = self.get("/maps/api/place/textsearch/json", &[("query", query)]).await?;
        let results = reply.get("results").and_then(PyJson::as_list).unwrap_or_default();
        if results.is_empty() {
            return Ok(NO_RESULT.into());
        }
        let count = self.top_k_results.map_or(results.len(), |k| k.min(results.len()));
        let mut places = Vec::new();
        for result in &results[..count] {
            let place_id = result
                .get("place_id")
                .map(PyJson::py_str)
                .ok_or_else(|| Error::Tool("a place has no `place_id`".into()))?;
            if let Some(details) = self.fetch_place_details(&place_id).await {
                places.push(details);
            }
        }
        let lines: Vec<String> =
            places.iter().enumerate().map(|(i, item)| format!("{}. {item}", i + 1)).collect();
        Ok(lines.join("\n"))
    }

    /// The details of one place, printed; `None` when they cannot be
    /// fetched (as in Python, which logs the error and skips the place).
    pub async fn fetch_place_details(&self, place_id: &str) -> Option<String> {
        let details =
            self.get("/maps/api/place/details/json", &[("placeid", place_id)]).await.ok()?;
        Some(format_place_details(&details))
    }
}

/// `format_place_details` of Python.
fn format_place_details(details: &PyJson) -> String {
    let result = details.get("result");
    let text = |key: &str| {
        result.and_then(|r| r.get(key)).map_or_else(|| "Unknown".to_owned(), PyJson::py_str)
    };
    format!(
        "{}\nAddress: {}\nGoogle place ID: {}\nPhone: {}\nWebsite: {}\n\n",
        text("name"),
        text("formatted_address"),
        text("place_id"),
        text("formatted_phone_number"),
        text("website"),
    )
}

query_run_tool!(
    /// Finds places, like `GooglePlacesTool` of `langchain-google-community`
    /// (name `google_places`).
    GooglePlacesTool,
    GooglePlacesAPIWrapper,
    "google_places",
    "A wrapper around Google Places. Useful for when you need to validate or discover \
     addresses from ambiguous text. Input should be a search query."
);

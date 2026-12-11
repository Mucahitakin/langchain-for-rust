//! Moderation endpoint.

use std::collections::BTreeMap;

use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::{Deserialize, Serialize};

use crate::{API_KEY_VARIABLE, BASE_URL, Compatibility, client};

const PATH: &str = "/moderations";
const DEFAULT_MODEL: &str = "omni-moderation-latest";

/// Client of the `/moderations` endpoint, which says whether text breaks
/// OpenAI's usage policies. The endpoint is free to use.
#[derive(Clone)]
pub struct ModerationClient {
    http: HttpClient,
    model: String,
}

/// The verdict on one input.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModerationResult {
    /// Whether any category was flagged.
    pub flagged: bool,
    /// Whether each category, such as `harassment` or `self-harm/intent`, was flagged.
    #[serde(default)]
    pub categories: BTreeMap<String, bool>,
    /// The model's confidence for each category, from 0 to 1.
    #[serde(default)]
    pub category_scores: BTreeMap<String, f64>,
}

impl ModerationResult {
    /// Names of the flagged categories, in alphabetical order.
    pub fn flagged_categories(&self) -> Vec<&str> {
        self.categories
            .iter()
            .filter(|(_, flagged)| **flagged)
            .map(|(name, _)| name.as_str())
            .collect()
    }
}

#[derive(Serialize)]
struct WireRequest<'a> {
    model: &'a str,
    input: &'a [String],
}

#[derive(Deserialize)]
struct WireResponse {
    results: Vec<ModerationResult>,
}

impl ModerationClient {
    /// Creates a client for `omni-moderation-latest`.
    pub fn new(api_key: &SecretString) -> Result<Self> {
        Self::with_config(
            api_key,
            // `OpenAI()`: the SDK's `DEFAULT_TIMEOUT` (600 s, 5 s to connect).
            HttpConfig {
                connect_timeout: std::time::Duration::from_secs(5),
                retry: langchain_core::utils::RetryPolicy::openai_sdk(),
                ..HttpConfig::new(BASE_URL)
            },
        )
    }

    /// Creates a client with the key from `OPENAI_API_KEY`.
    pub fn from_env() -> Result<Self> {
        Self::new(&SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates a client with a custom endpoint or limits.
    pub fn with_config(api_key: &SecretString, config: HttpConfig) -> Result<Self> {
        let http = client(Compatibility::openai().provider, api_key, config)?;
        Ok(Self { http, model: DEFAULT_MODEL.into() })
    }

    /// Uses another moderation model, such as `text-moderation-latest`.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// The moderation model.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Checks texts; one result per input, in order.
    pub async fn moderate(&self, inputs: &[String]) -> Result<Vec<ModerationResult>> {
        if inputs.is_empty() {
            return Ok(Vec::new());
        }
        let body = WireRequest { model: &self.model, input: inputs };
        let response: WireResponse = self.http.post_json(PATH, &body).await?;
        if response.results.len() != inputs.len() {
            return Err(Error::Parse("the response does not cover every input".into()));
        }
        Ok(response.results)
    }
}

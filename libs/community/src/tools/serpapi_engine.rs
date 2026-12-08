//! The SerpApi client shared by the Google Scholar, Trends, Lens, Jobs and
//! Finance wrappers: `GET /search` with the engine's parameters and the key
//! as the `api_key` query parameter, as SerpApi requires.

// Each helper is compiled only for the wrappers that use it.
#![cfg_attr(not(feature = "all"), allow(dead_code))]

use std::fmt;

use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};

use super::common::query_string;
use crate::pyjson::PyJson;

const PROVIDER: &str = "serpapi";
/// SerpApi's endpoint.
pub(crate) const ENDPOINT: &str = "https://serpapi.com";

/// A SerpApi client for one engine. Cloning is cheap.
#[derive(Clone)]
pub(crate) struct SerpApiEngine {
    http: HttpClient,
    api_key: SecretString,
    engine: &'static str,
}

impl fmt::Debug for SerpApiEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SerpApiEngine").field("engine", &self.engine).finish_non_exhaustive()
    }
}

impl SerpApiEngine {
    /// A client of `engine` with this key and endpoint.
    pub(crate) fn new(
        engine: &'static str,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        let api_key = SecretString::new(api_key.expose().trim());
        if api_key.expose().is_empty() {
            return Err(Error::Config("the SerpApi key is empty".into()));
        }
        let http = HttpClient::new(PROVIDER, config)?.with_redacted(&api_key);
        Ok(Self { http, api_key, engine })
    }

    /// The query string of a search with `params`, the engine and the key.
    fn path(&self, params: &[(&str, &str)]) -> String {
        let mut pairs: Vec<(&str, &str)> = vec![("engine", self.engine)];
        pairs.extend_from_slice(params);
        pairs.push(("api_key", self.api_key.expose()));
        format!("/search?{}", query_string(&pairs))
    }

    /// Runs a search and reads the JSON reply. Failed replies (such as an
    /// invalid key) become errors.
    pub(crate) async fn search(&self, params: &[(&str, &str)]) -> Result<PyJson> {
        self.http.get_json(&self.path(params)).await
    }

    /// Runs a search and returns the status and body, also of failed
    /// replies, for wrappers that turn failures into text.
    pub(crate) async fn search_raw(&self, params: &[(&str, &str)]) -> Result<Option<PyJson>> {
        match self.http.get_json(&self.path(params)).await {
            Ok(reply) => Ok(Some(reply)),
            Err(Error::Provider { status: Some(_), .. }) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Removes the key from text built from a reply.
    pub(crate) fn redact(&self, text: String) -> String {
        text.replace(self.api_key.expose(), "[REDACTED]")
    }
}

/// `value` as Python's `str`, or an error naming the missing `key` (where
/// Python raises `KeyError`).
pub(crate) fn field(value: &PyJson, key: &str) -> Result<String> {
    value
        .get(key)
        .map(PyJson::py_str)
        .ok_or_else(|| Error::Tool(format!("the reply has no `{key}`")))
}

/// `value[key]`, or an error naming the missing key.
pub(crate) fn item<'a>(value: &'a PyJson, key: &str) -> Result<&'a PyJson> {
    value.get(key).ok_or_else(|| Error::Tool(format!("the reply has no `{key}`")))
}

/// `value[index]`, or an error saying the list is too short.
pub(crate) fn nth<'a>(value: &'a PyJson, what: &str, index: usize) -> Result<&'a PyJson> {
    value.at(index).ok_or_else(|| Error::Tool(format!("the reply's `{what}` is empty")))
}

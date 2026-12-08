//! Google Finance through SerpApi, like `GoogleFinanceAPIWrapper` and
//! `GoogleFinanceQueryRun` of LangChain Python: the reply gives the stock,
//! price and movement of the first futures chain entry, then the first
//! market of the US, Europe and Asia, in the order of the reply.
//!
//! The key (`SERPAPI_API_KEY` for [`GoogleFinanceAPIWrapper::from_env`])
//! travels as the `api_key` query parameter, as SerpApi requires; it is
//! removed from errors and never appears in `Debug` output.

use langchain_core::{Result, SecretString};
use langchain_http::HttpConfig;

use super::common::{default_config, query_run_tool};
use super::serpapi_engine::{ENDPOINT, SerpApiEngine, field, item, nth};

/// Environment variable read by [`GoogleFinanceAPIWrapper::from_env`].
pub const SERPAPI_API_KEY_VARIABLE: &str = "SERPAPI_API_KEY";

/// Searches Google Finance through SerpApi.
#[derive(Debug, Clone)]
pub struct GoogleFinanceAPIWrapper {
    engine: SerpApiEngine,
}

impl GoogleFinanceAPIWrapper {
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
        Ok(Self { engine: SerpApiEngine::new("google_finance", serp_api_key, config)? })
    }

    /// Searches Google Finance and summarizes the reply as Python does.
    pub async fn run(&self, query: &str) -> Result<String> {
        let reply = self.engine.search(&[("q", query)]).await?;
        if !reply.is_truthy() {
            return Ok(format!("Nothing was found from the query: {query}"));
        }
        let mut res = format!("\nQuery: {query}\n");
        if let Some(chain) = reply.get("futures_chain") {
            let first = nth(chain, "futures_chain", 0)?;
            let movement = item(first, "price_movement")?;
            res += &format!(
                "stock: {}\nprice: {}\npercentage: {}\nmovement: {}\n",
                field(first, "stock")?,
                field(first, "price")?,
                field(movement, "percentage")?,
                field(movement, "movement")?,
            );
        } else {
            res += "No summary information\n";
        }
        let markets = reply.get("markets").and_then(|m| m.as_dict()).unwrap_or_default();
        for (key, market) in markets {
            if matches!(key.as_str(), "us" | "asia" | "europe") {
                let first = nth(market, key, 0)?;
                res += &format!(
                    "{key}: price = {}, movement = {}\n",
                    field(first, "price")?,
                    field(item(first, "price_movement")?, "movement")?,
                );
            }
        }
        Ok(self.engine.redact(res))
    }
}

query_run_tool!(
    /// Searches Google Finance, like `GoogleFinanceQueryRun` of LangChain
    /// Python (name `google_finance`).
    GoogleFinanceQueryRun,
    GoogleFinanceAPIWrapper,
    "google_finance",
    "A wrapper around Google Finance Search. Useful for when you need to get information \
     aboutgoogle search Finance from Google FinanceInput should be a search query."
);

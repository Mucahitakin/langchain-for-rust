//! Python's `genai_prices.update_prices`: a background thread that fetches
//! the catalog every hour and puts it in use.

use std::sync::Arc;
use std::time::{Duration, Instant};

use super::snapshot::{DataSnapshot, set_custom_snapshot};
use super::types::providers_from_raw;

/// Python's `_USER_AGENT` for genai-prices 0.3.0.
pub const USER_AGENT: &str = "genai-prices-python/0.3.0";

/// Python's `UpdatePrices.update_interval`.
pub const UPDATE_INTERVAL: Duration = Duration::from_secs(3600);

/// Checks a fetched catalog before it is used, Python's `fetch` override
/// of `_GuardedUpdatePrices`.
pub type Guard = Box<dyn Fn(&DataSnapshot) -> Result<(), String> + Send>;

/// Python's `UpdatePrices`: what one fetch does.
pub struct UpdatePrices {
    url: String,
    client: reqwest::Client,
    last_fetch: Option<(String, String, Arc<DataSnapshot>)>,
    guard: Option<Guard>,
}

impl UpdatePrices {
    /// An updater for `url`, with Python's timeouts (10 seconds, 5 to
    /// connect).
    ///
    /// # Errors
    ///
    /// When the HTTP client cannot be built.
    pub fn new(url: impl Into<String>, guard: Option<Guard>) -> Result<Self, String> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(10))
            .connect_timeout(Duration::from_secs(5))
            .build()
            .map_err(|e| e.to_string())?;
        Ok(Self { url: url.into(), client, last_fetch: None, guard })
    }

    /// Python's `fetch`: the catalog at the URL, or the last one when the
    /// server answers `304 Not Modified` to its ETag.
    ///
    /// # Errors
    ///
    /// HTTP errors, and payloads that are not a valid provider array.
    pub async fn fetch(&mut self) -> Result<Arc<DataSnapshot>, String> {
        let last = self.last_fetch.as_ref().filter(|(url, _, _)| *url == self.url);
        let mut request = self.client.get(&self.url).header("User-Agent", USER_AGENT);
        if let Some((_, etag, _)) = last {
            request = request.header("If-None-Match", etag.as_str());
        }
        let response = request.send().await.map_err(|e| e.to_string())?;
        if response.status() == reqwest::StatusCode::NOT_MODIFIED
            && let Some((_, _, snapshot)) = last
        {
            return Ok(Arc::clone(snapshot));
        }
        let response = response.error_for_status().map_err(|e| e.to_string())?;
        let etag = response
            .headers()
            .get("ETag")
            .and_then(|value| value.to_str().ok())
            .filter(|etag| !etag.is_empty())
            .map(str::to_owned);
        let body = response.bytes().await.map_err(|e| e.to_string())?;
        let raw: serde_json::Value = serde_json::from_slice(&body).map_err(|e| e.to_string())?;
        if !raw.is_array() {
            return Err("Expected fetched prices payload to be a provider array".into());
        }
        let providers = providers_from_raw(&raw)?;
        let snapshot = Arc::new(DataSnapshot::new(providers, true));
        if let Some(etag) = etag {
            self.last_fetch = Some((self.url.clone(), etag, Arc::clone(&snapshot)));
        }
        if let Some(guard) = &self.guard {
            guard(&snapshot)?;
        }
        Ok(snapshot)
    }

    /// Python's `start(wait=False)`: fetches now and then every hour on a
    /// thread of its own, putting each catalog in use; a failed fetch is
    /// logged and the catalog in use stays.
    ///
    /// # Errors
    ///
    /// When the thread cannot be started.
    pub fn start(mut self) -> Result<(), String> {
        std::thread::Builder::new()
            .name("genai_prices:update".into())
            .spawn(move || {
                let runtime = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(runtime) => runtime,
                    Err(error) => {
                        tracing::error!(
                            target: "genai-prices",
                            "Error updating genai-prices in the background (RuntimeError): {error}"
                        );
                        return;
                    }
                };
                tracing::info!(target: "genai-prices", "Starting genai-prices background task");
                loop {
                    let start = Instant::now();
                    match runtime.block_on(self.fetch()) {
                        Ok(snapshot) => {
                            tracing::info!(
                                target: "genai-prices",
                                "Successfully fetched {} providers in {:.2} seconds",
                                snapshot.providers.len(),
                                start.elapsed().as_secs_f64()
                            );
                            set_custom_snapshot(Some(snapshot));
                        }
                        Err(error) => tracing::error!(
                            target: "genai-prices",
                            "Error updating genai-prices in the background: {error}"
                        ),
                    }
                    std::thread::sleep(UPDATE_INTERVAL);
                }
            })
            .map(|_| ())
            .map_err(|e| e.to_string())
    }
}

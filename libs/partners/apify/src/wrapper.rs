//! Running Actors and tasks, like Python's `ApifyWrapper`.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use langchain_core::{Document, Error, Result, SecretString};
use langchain_http::HttpConfig;
use serde_json::Value;

use crate::client::{ActorRun, ApifyClient, RunOptions};
use crate::loader::ApifyDatasetLoader;
use crate::{API_URL, token_from_env};

/// Runs Actors and saved Actor tasks on Apify and loads their results.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_apify::{ApifyWrapper, RunOptions};
/// use langchain_core::{BaseLoader, Document};
/// use serde_json::json;
///
/// let apify = ApifyWrapper::from_env()?;
/// let loader = apify
///     .call_actor(
///         "apify/website-content-crawler",
///         &json!({
///             "startUrls": [{"url": "https://python.langchain.com/docs/introduction/"}],
///             "maxCrawlPages": 10,
///             "crawlerType": "cheerio",
///         }),
///         |item| {
///             let text = item.get("text").and_then(|t| t.as_str()).unwrap_or_default();
///             Ok(Document::new(text))
///         },
///         &RunOptions::default(),
///     )
///     .await?;
/// let documents = loader.load().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct ApifyWrapper {
    client: ApifyClient,
}

impl fmt::Debug for ApifyWrapper {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ApifyWrapper").finish_non_exhaustive()
    }
}

impl ApifyWrapper {
    /// A wrapper with this token.
    pub fn new(token: &SecretString) -> Result<Self> {
        Self::with_config(token, HttpConfig::new(API_URL))
    }

    /// Reads the token from `APIFY_TOKEN` (or `APIFY_API_TOKEN`).
    pub fn from_env() -> Result<Self> {
        Self::new(&token_from_env()?)
    }

    /// Uses another endpoint or limits, for example a test server. Starting
    /// a run never retries, whatever `config.retry` says.
    pub fn with_config(token: &SecretString, config: HttpConfig) -> Result<Self> {
        Ok(Self { client: ApifyClient::new(token, config)? })
    }

    /// Gives up waiting for a run after `max_wait` with
    /// [`Error::Timeout`]; the run keeps going on Apify. Unbounded by
    /// default, as in Python (the run's own time limit still applies).
    #[must_use]
    pub fn with_max_wait(mut self, max_wait: Duration) -> Self {
        self.client.set_max_wait(Some(max_wait));
        self
    }

    /// Runs the Actor `actor_id` (an id or `username/actor-name`) with
    /// `run_input`, waits for the run to end and returns it.
    pub async fn run_actor(
        &self,
        actor_id: &str,
        run_input: &Value,
        options: &RunOptions,
    ) -> Result<ActorRun> {
        check_input(run_input)?;
        self.client.call_actor(actor_id, run_input, options).await
    }

    /// Runs the saved task `task_id` (an id or `username/task-name`) with
    /// `task_input`, which overrides the task's saved input, waits for the
    /// run to end and returns it.
    pub async fn run_actor_task(
        &self,
        task_id: &str,
        task_input: &Value,
        options: &RunOptions,
    ) -> Result<ActorRun> {
        check_input(task_input)?;
        self.client.call_task(task_id, task_input, options).await
    }

    /// Runs an Actor and waits for it, like Python's `call_actor`, and
    /// returns a loader of the run's default dataset whose items become
    /// documents through `dataset_mapping_function`.
    pub async fn call_actor(
        &self,
        actor_id: &str,
        run_input: &Value,
        dataset_mapping_function: impl Fn(&Value) -> Result<Document> + Send + Sync + 'static,
        options: &RunOptions,
    ) -> Result<ApifyDatasetLoader> {
        let run = self.run_actor(actor_id, run_input, options).await?;
        self.loader(run, Arc::new(dataset_mapping_function), "Actor", actor_id)
    }

    /// Runs a saved Actor task and waits for it, like Python's
    /// `call_actor_task`, and returns a loader of the run's default dataset.
    pub async fn call_actor_task(
        &self,
        task_id: &str,
        task_input: &Value,
        dataset_mapping_function: impl Fn(&Value) -> Result<Document> + Send + Sync + 'static,
        options: &RunOptions,
    ) -> Result<ApifyDatasetLoader> {
        let run = self.run_actor_task(task_id, task_input, options).await?;
        self.loader(run, Arc::new(dataset_mapping_function), "task", task_id)
    }

    fn loader(
        &self,
        run: ActorRun,
        mapping: crate::DatasetMappingFunction,
        what: &str,
        id: &str,
    ) -> Result<ApifyDatasetLoader> {
        if run.default_dataset_id.is_empty() {
            return Err(Error::Parse(format!("Failed to call {what} {id}.")));
        }
        ApifyDatasetLoader::from_client(self.client.clone(), run.default_dataset_id, mapping)
    }
}

fn check_input(input: &Value) -> Result<()> {
    if input.is_object() {
        Ok(())
    } else {
        Err(Error::InvalidInput("the run input must be a JSON object".into()))
    }
}

//! The few calls of the Apify API v2 this crate makes.

use std::fmt::Write as _;
use std::time::{Duration, Instant};

use bytes::Bytes;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde_json::Value;

const PROVIDER: &str = "apify";

/// Message of the error when no token is given or set.
pub(crate) const TOKEN_NOT_SET: &str = "APIFY_TOKEN environment variable is not set. Create an \
     Apify API token at https://console.apify.com/settings/integrations\
     ?createApiToken=true&for=LangChain&utm_source=langchain&utm_medium=integrations (it is \
     shown only once). Please set it to your Apify API token by using \
     `os.environ[\"APIFY_TOKEN\"] = \"YOUR_APIFY_TOKEN\"` in your code or pass it as \
     environment variable. To pass it as environment variable, you can use the following \
     command: `APIFY_TOKEN=\"YOUR_APIFY_TOKEN\" python your_script.py` (`APIFY_API_TOKEN` is \
     also accepted for backwards compatibility).";

/// Longest wait the API grants for one status request, in seconds.
const WAIT_FOR_FINISH_SECS: u64 = 60;

/// Options of a run, as `call_actor` of Python's `ApifyWrapper` takes them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RunOptions {
    /// The build to run: a tag such as `latest`, or a build number. The
    /// Actor's default build when `None`.
    pub build: Option<String>,
    /// Memory limit of the run, in megabytes.
    pub memory_mbytes: Option<u32>,
    /// Time limit of the run, in seconds.
    pub timeout_secs: Option<u64>,
    /// Most the run may cost, in USD; a limit below the Actor's own minimum
    /// makes the run fail. Must be positive and finite.
    pub max_total_charge_usd: Option<f64>,
}

impl RunOptions {
    /// The query string of a "run Actor" or "run task" request.
    pub(crate) fn query(&self) -> Result<String> {
        let mut pairs: Vec<(&str, String)> = Vec::new();
        if let Some(build) = &self.build {
            pairs.push(("build", build.clone()));
        }
        if let Some(memory) = self.memory_mbytes {
            pairs.push(("memory", memory.to_string()));
        }
        if let Some(timeout) = self.timeout_secs {
            pairs.push(("timeout", timeout.to_string()));
        }
        if let Some(limit) = charge_limit(self.max_total_charge_usd)? {
            pairs.push(("maxTotalChargeUsd", limit));
        }
        let mut query = String::new();
        for (name, value) in pairs {
            query.push(if query.is_empty() { '?' } else { '&' });
            query.push_str(name);
            query.push('=');
            query.push_str(&percent_encode(&value));
        }
        Ok(query)
    }
}

/// Checks a charge limit and formats it for the API.
pub(crate) fn charge_limit(limit: Option<f64>) -> Result<Option<String>> {
    match limit {
        None => Ok(None),
        Some(limit) if limit.is_finite() && limit > 0.0 => Ok(Some(limit.to_string())),
        Some(limit) => Err(Error::InvalidInput(format!(
            "max_total_charge_usd must be a positive, finite number of USD, got {limit}."
        ))),
    }
}

/// A run of an Actor or task, as the API describes it.
#[derive(Debug, Clone, PartialEq)]
pub struct ActorRun {
    /// The run id.
    pub id: String,
    /// `READY`, `RUNNING`, `SUCCEEDED`, `FAILED`, `TIMING-OUT`, `TIMED-OUT`,
    /// `ABORTING` or `ABORTED`.
    pub status: String,
    /// The id of the run's default dataset.
    pub default_dataset_id: String,
    /// The whole run object.
    pub raw: Value,
}

impl ActorRun {
    /// Whether the run has ended.
    pub fn is_finished(&self) -> bool {
        matches!(self.status.as_str(), "SUCCEEDED" | "FAILED" | "TIMED-OUT" | "ABORTED")
    }

    fn from_reply(reply: &Value) -> Result<Self> {
        let data = reply
            .get("data")
            .filter(|data| data.is_object())
            .ok_or_else(|| Error::Parse("the Apify reply has no run".into()))?;
        let text = |name: &str| data.get(name).and_then(Value::as_str).unwrap_or_default();
        let run = Self {
            id: text("id").to_owned(),
            status: text("status").to_owned(),
            default_dataset_id: text("defaultDatasetId").to_owned(),
            raw: data.clone(),
        };
        if run.id.is_empty() {
            return Err(Error::Parse("the Apify run has no id".into()));
        }
        Ok(run)
    }
}

/// A client of the Apify API with a token.
#[derive(Clone)]
pub(crate) struct ApifyClient {
    /// Reads, which retry transient failures.
    http: HttpClient,
    /// Starting runs, which never retries.
    start: HttpClient,
    /// Most time spent waiting for a run, if bounded.
    max_wait: Option<Duration>,
}

impl ApifyClient {
    pub(crate) fn new(token: &SecretString, config: HttpConfig) -> Result<Self> {
        let token = SecretString::new(token.expose().trim());
        if token.expose().is_empty() {
            return Err(Error::Config(TOKEN_NOT_SET.into()));
        }
        let build = |config: HttpConfig| -> Result<HttpClient> {
            HttpClient::new(PROVIDER, config)?
                .with_secret("authorization", "Bearer ", &token)?
                .with_header("x-apify-integration-platform", "langchain")
        };
        let mut start_config = config.clone();
        start_config.retry = RetryPolicy::none();
        Ok(Self { http: build(config)?, start: build(start_config)?, max_wait: None })
    }

    pub(crate) fn set_max_wait(&mut self, max_wait: Option<Duration>) {
        self.max_wait = max_wait;
    }

    /// Starts a run of `actor_id` with `input` and waits for it to end.
    pub(crate) async fn call_actor(
        &self,
        actor_id: &str,
        input: &Value,
        options: &RunOptions,
    ) -> Result<ActorRun> {
        let path = format!("/v2/acts/{}/runs{}", resource_id("Actor", actor_id)?, options.query()?);
        let run = self.start_run(&path, Some(input)).await?;
        self.wait_for_run(run).await
    }

    /// Like [`call_actor`](Self::call_actor), but without input sends no
    /// body, as Python's client does for `run_input=None`.
    pub(crate) async fn call_actor_opt(
        &self,
        actor_id: &str,
        input: Option<&Value>,
        options: &RunOptions,
    ) -> Result<ActorRun> {
        let path = format!("/v2/acts/{}/runs{}", resource_id("Actor", actor_id)?, options.query()?);
        let run = self.start_run(&path, input).await?;
        self.wait_for_run(run).await
    }

    /// Like [`call_task`](Self::call_task), but without input sends no body.
    pub(crate) async fn call_task_opt(
        &self,
        task_id: &str,
        input: Option<&Value>,
        options: &RunOptions,
    ) -> Result<ActorRun> {
        let path =
            format!("/v2/actor-tasks/{}/runs{}", resource_id("task", task_id)?, options.query()?);
        let run = self.start_run(&path, input).await?;
        self.wait_for_run(run).await
    }

    /// Starts a run of the task `task_id` with `input` and waits for it to
    /// end.
    pub(crate) async fn call_task(
        &self,
        task_id: &str,
        input: &Value,
        options: &RunOptions,
    ) -> Result<ActorRun> {
        let path =
            format!("/v2/actor-tasks/{}/runs{}", resource_id("task", task_id)?, options.query()?);
        let run = self.start_run(&path, Some(input)).await?;
        self.wait_for_run(run).await
    }

    async fn start_run(&self, path: &str, input: Option<&Value>) -> Result<ActorRun> {
        let body = match input {
            Some(input) => Some((
                "application/json",
                serde_json::to_vec(input)
                    .map_err(|e| Error::InvalidInput(format!("the input cannot be encoded: {e}")))?
                    .into(),
            )),
            None => None,
        };
        let reply = self.start.send_raw("POST", path, body).await?;
        ActorRun::from_reply(&parse(&reply.body)?)
    }

    /// Asks for the run's status until it ends, each request waiting up to a
    /// minute on the server.
    async fn wait_for_run(&self, mut run: ActorRun) -> Result<ActorRun> {
        let started = Instant::now();
        let path = format!(
            "/v2/actor-runs/{}?waitForFinish={WAIT_FOR_FINISH_SECS}",
            resource_id("run", &run.id)?
        );
        while !run.is_finished() {
            if let Some(max_wait) = self.max_wait
                && started.elapsed() >= max_wait
            {
                return Err(Error::Timeout(max_wait));
            }
            let reply: Value = self.http.get_json(&path).await?;
            run = ActorRun::from_reply(&reply)?;
        }
        Ok(run)
    }

    /// The default build of `actor_id`, as the raw reply (whose key order
    /// the tool keeps).
    pub(crate) async fn default_build(&self, actor_id: &str) -> Result<Bytes> {
        let path = format!("/v2/acts/{}/builds/default", resource_id("Actor", actor_id)?);
        match self.http.get_bytes(&path).await {
            Err(Error::Provider { status: Some(404), .. }) => {
                Err(Error::InvalidInput(format!("Actor {actor_id} not found.")))
            }
            other => other,
        }
    }

    /// The items of a run's default dataset, as the raw JSON array.
    pub(crate) async fn run_dataset_items(&self, run_id: &str) -> Result<Bytes> {
        let path =
            format!("/v2/actor-runs/{}/dataset/items?clean=true", resource_id("run", run_id)?);
        self.http.get_bytes(&path).await
    }

    /// One page of a dataset's items, and the total from the pagination
    /// header when the API sends it.
    pub(crate) async fn dataset_page(
        &self,
        dataset_id: &str,
        offset: u64,
        limit: u64,
    ) -> Result<(Vec<Value>, Option<u64>)> {
        let mut path =
            format!("/v2/datasets/{}/items?clean=true", resource_id("dataset", dataset_id)?);
        let _ = write!(path, "&offset={offset}&limit={limit}");
        let reply = self.http.send_raw("GET", &path, None).await?;
        let total = reply.header("x-apify-pagination-total").and_then(|t| t.trim().parse().ok());
        match parse(&reply.body)? {
            Value::Array(items) => Ok((items, total)),
            _ => Err(Error::Parse("the Apify dataset items are not a list".into())),
        }
    }
}

/// Parses a JSON reply.
pub(crate) fn parse(body: &[u8]) -> Result<Value> {
    serde_json::from_slice(body)
        .map_err(|e| Error::Parse(format!("unexpected apify response: {e}")))
}

/// An Actor, task, run or dataset id as one URL path segment: `/` (between
/// user name and Actor name) becomes `~`, as the API wants, and the rest is
/// percent-encoded.
pub(crate) fn resource_id(what: &str, id: &str) -> Result<String> {
    let id = id.trim();
    if id.is_empty() || id == "." || id == ".." || id.len() > 512 {
        return Err(Error::InvalidInput(format!("the {what} id `{id}` is not valid")));
    }
    Ok(percent_encode(&id.replace('/', "~")))
}

/// Percent-encodes everything but ASCII letters, digits and `-._~`.
pub(crate) fn percent_encode(text: &str) -> String {
    let mut encoded = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            encoded.push(char::from(byte));
        } else {
            let _ = write!(encoded, "%{byte:02X}");
        }
    }
    encoded
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn builds_queries_and_ids() {
        let options = RunOptions {
            build: Some("beta 1".into()),
            memory_mbytes: Some(1024),
            timeout_secs: Some(60),
            max_total_charge_usd: Some(0.1),
        };
        assert_eq!(
            options.query().unwrap(),
            "?build=beta%201&memory=1024&timeout=60&maxTotalChargeUsd=0.1"
        );
        assert_eq!(RunOptions::default().query().unwrap(), "");
        let bad = RunOptions { max_total_charge_usd: Some(-1.0), ..RunOptions::default() };
        assert!(bad.query().is_err());
        assert!(charge_limit(Some(f64::NAN)).is_err());
        assert_eq!(resource_id("Actor", "apify/rag-web-browser").unwrap(), "apify~rag-web-browser");
        assert_eq!(resource_id("run", "a/../b?x").unwrap(), "a~..~b%3Fx");
        assert!(resource_id("run", "..").is_err());
        assert!(resource_id("run", " ").is_err());
    }
}

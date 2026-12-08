//! The connection: Cypher over the Neo4j HTTP Query API.

use std::fmt;
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use bytes_body::json_body;
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;
use serde_json::{Map, Value};
use url::Url;

use crate::value::from_typed;

const PROVIDER: &str = "neo4j";
/// Variables read by [`Neo4jClient::from_env`], as in Python.
pub const URI_VARIABLE: &str = "NEO4J_URI";
/// Older name of [`URI_VARIABLE`], still read by Python's `Neo4jVector`.
pub const URL_VARIABLE: &str = "NEO4J_URL";
/// User name variable.
pub const USERNAME_VARIABLE: &str = "NEO4J_USERNAME";
/// Password variable.
pub const PASSWORD_VARIABLE: &str = "NEO4J_PASSWORD";
/// Database variable; `neo4j` when unset.
pub const DATABASE_VARIABLE: &str = "NEO4J_DATABASE";
/// The default database.
pub const DEFAULT_DATABASE: &str = "neo4j";

/// How the client authenticates.
#[derive(Clone)]
pub enum Neo4jAuth {
    /// User name and password (HTTP Basic).
    Basic {
        /// The user.
        username: String,
        /// The password.
        password: SecretString,
    },
    /// A bearer token, such as an SSO token (Python's `token`).
    Bearer(SecretString),
    /// No credentials, for servers with authentication turned off (Python's
    /// empty user name and password).
    None,
}

impl fmt::Debug for Neo4jAuth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Basic { username, .. } => {
                f.debug_struct("Basic").field("username", username).finish_non_exhaustive()
            }
            Self::Bearer(_) => f.write_str("Bearer(..)"),
            Self::None => f.write_str("None"),
        }
    }
}

impl Neo4jAuth {
    /// User name and password.
    pub fn basic(username: impl Into<String>, password: &SecretString) -> Self {
        Self::Basic { username: username.into(), password: password.clone() }
    }

    /// As Python decides: no credentials when both are empty.
    fn from_parts(username: String, password: SecretString) -> Self {
        if username.is_empty() && password.expose().is_empty() {
            Self::None
        } else {
            Self::Basic { username, password }
        }
    }
}

/// Whether a query may write. The Query API routes reads to any cluster
/// member and refuses writes in read mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AccessMode {
    /// Reads and writes (the default, as with the Python driver).
    #[default]
    Write,
    /// Reads only: the server rejects any write.
    Read,
}

/// The result of one query: column names and rows, in the shape of the
/// Python driver's `Record.data()` (see [`Neo4jClient::run`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct QueryResult {
    /// Column names, in order.
    pub fields: Vec<String>,
    /// One map per row, from column name to value.
    pub rows: Vec<Map<String, Value>>,
}

/// Runs Cypher on one database of a Neo4j server (5.19 or later, or Aura)
/// through the HTTP Query API (`POST /db/{database}/query/v2`). Cloning is
/// cheap and shares the connection pool.
///
/// Neo4j drivers speak Bolt; this client speaks HTTP instead, through
/// `langchain-http` (TLS through rustls, deadlines, size limits, secrets
/// removed from errors). Every statement runs in its own implicit
/// transaction, as `session.run` does in Python, so `CALL { … } IN
/// TRANSACTIONS` works.
///
/// # URLs
///
/// Give the HTTP address: `http://localhost:7474`, or
/// `https://<id>.databases.neo4j.io` for Aura. Bolt addresses are mapped:
/// `neo4j+s://host` and `bolt+s://host` become `https://host`, and
/// `neo4j://host` and `bolt://host` become `http://host:7474`. A Bolt port
/// (7687) cannot be mapped and is refused. Plain HTTP is only allowed to this
/// machine unless [`HttpConfig::allow_insecure_http`] is set.
#[derive(Clone)]
pub struct Neo4jClient {
    http: HttpClient,
    database: String,
    path: String,
    timeout: Option<Duration>,
}

impl fmt::Debug for Neo4jClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Neo4jClient")
            .field("database", &self.database)
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
struct QueryResponse {
    #[serde(default)]
    data: Option<QueryData>,
    #[serde(default)]
    errors: Vec<ServerError>,
}

#[derive(Deserialize)]
struct QueryData {
    #[serde(default)]
    fields: Vec<String>,
    #[serde(default)]
    values: Vec<Vec<Value>>,
}

#[derive(Deserialize)]
struct ServerError {
    #[serde(default)]
    code: String,
    #[serde(default)]
    message: String,
}

impl Neo4jClient {
    /// Connects to `database` at `url` (see [URLs](#urls)).
    pub fn new(url: &str, auth: Neo4jAuth, database: &str) -> Result<Self> {
        Self::with_config(HttpConfig::new(http_url(url)?), auth, database)
    }

    /// Reads `NEO4J_URI` (else `NEO4J_URL`), `NEO4J_USERNAME`,
    /// `NEO4J_PASSWORD` and `NEO4J_DATABASE` (default `neo4j`), as Python
    /// does. Empty user name and password mean no authentication.
    pub fn from_env() -> Result<Self> {
        let url = std::env::var(URI_VARIABLE)
            .or_else(|_| std::env::var(URL_VARIABLE))
            .map_err(|_| Error::Config(format!("`{URI_VARIABLE}` is not set")))?;
        let username = std::env::var(USERNAME_VARIABLE)
            .map_err(|_| Error::Config(format!("`{USERNAME_VARIABLE}` is not set")))?;
        let password = std::env::var(PASSWORD_VARIABLE)
            .map_err(|_| Error::Config(format!("`{PASSWORD_VARIABLE}` is not set")))?;
        let database =
            std::env::var(DATABASE_VARIABLE).unwrap_or_else(|_| DEFAULT_DATABASE.to_owned());
        Self::new(&url, Neo4jAuth::from_parts(username, SecretString::new(password)), &database)
    }

    /// Uses another endpoint or limits; `config.base_url` is the server's
    /// HTTP address, without `/db/...`.
    pub fn with_config(mut config: HttpConfig, auth: Neo4jAuth, database: &str) -> Result<Self> {
        if database.is_empty()
            || database.len() > 63
            || !database
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
        {
            return Err(Error::Config(format!("`{database}` is not a valid database name")));
        }
        config.base_url = config.base_url.trim_end_matches('/').to_owned();
        let mut http = HttpClient::new(PROVIDER, config)?
            .with_header("accept", "application/vnd.neo4j.query")?;
        match &auth {
            Neo4jAuth::Basic { username, password } => {
                let encoded = STANDARD.encode(format!("{username}:{}", password.expose()));
                http = http
                    .with_secret("authorization", "Basic ", &SecretString::new(encoded))?
                    .with_redacted(password);
            }
            Neo4jAuth::Bearer(token) => {
                http = http.with_secret("authorization", "Bearer ", token)?;
            }
            Neo4jAuth::None => {}
        }
        Ok(Self {
            http,
            path: format!("/db/{database}/query/v2"),
            database: database.to_owned(),
            timeout: None,
        })
    }

    /// Asks the server to stop each query after `timeout` (Python's
    /// `timeout`), through the Query API's `maxExecutionTime`. Servers older
    /// than Neo4j 2026.04 ignore it; the deadline of the HTTP client
    /// (10 minutes by default) still applies.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.timeout = timeout;
        self
    }

    /// The database queries run on.
    pub fn database(&self) -> &str {
        &self.database
    }

    /// Runs `statement` with `params`, returning every row as plain data, as
    /// the Python driver's `Record.data()` does: nodes become their property
    /// maps, relationships `[{}, type, {}]` (the Query API does not send the
    /// properties of their end nodes), paths alternate node properties and
    /// relationship types, and temporal values, points and durations become
    /// text.
    ///
    /// Errors of the server (syntax, constraints, missing procedures)
    /// become [`Error::Provider`] whose message starts with the Neo4j code,
    /// such as `Neo.ClientError.Statement.SyntaxError: …`.
    pub async fn run(
        &self,
        statement: &str,
        params: &Map<String, Value>,
        mode: AccessMode,
    ) -> Result<QueryResult> {
        let mut body = Map::new();
        body.insert("statement".into(), Value::String(statement.to_owned()));
        if !params.is_empty() {
            body.insert("parameters".into(), Value::Object(params.clone()));
        }
        if mode == AccessMode::Read {
            body.insert("accessMode".into(), Value::String("Read".into()));
        }
        if let Some(timeout) = self.timeout {
            body.insert("maxExecutionTime".into(), Value::from(timeout.as_secs().max(1)));
        }
        let reply = self
            .http
            .send_raw("POST", &self.path, Some(("application/json", json_body(&body)?)))
            .await
            .map_err(server_error)?;
        let response: QueryResponse = serde_json::from_slice(&reply.body)
            .map_err(|e| Error::Parse(format!("unexpected neo4j response: {e}")))?;
        if let Some(error) = response.errors.first() {
            return Err(provider_error(Some(reply.status), &error.code, &error.message));
        }
        let data = response.data.unwrap_or(QueryData { fields: Vec::new(), values: Vec::new() });
        let rows = data
            .values
            .iter()
            .map(|row| {
                data.fields.iter().cloned().zip(row.iter().map(from_typed)).collect::<Map<_, _>>()
            })
            .collect();
        Ok(QueryResult { fields: data.fields, rows })
    }

    /// Runs `statement` and returns its rows (see [`run`](Self::run)).
    pub async fn query(
        &self,
        statement: &str,
        params: &Map<String, Value>,
    ) -> Result<Vec<Map<String, Value>>> {
        Ok(self.run(statement, params, AccessMode::Write).await?.rows)
    }
}

/// The Neo4j status code at the start of an error from [`Neo4jClient::run`],
/// such as `Neo.ClientError.Procedure.ProcedureNotFound`.
pub fn error_code(error: &Error) -> Option<&str> {
    match error {
        Error::Provider { provider, message, .. } if provider == PROVIDER => {
            let code = message.split(':').next()?;
            code.starts_with("Neo.").then_some(code)
        }
        _ => None,
    }
}

fn provider_error(status: Option<u16>, code: &str, message: &str) -> Error {
    let retryable = code.starts_with("Neo.TransientError");
    Error::Provider {
        provider: PROVIDER.to_owned(),
        status,
        message: if code.is_empty() { message.to_owned() } else { format!("{code}: {message}") },
        retryable,
        retry_after: None,
    }
}

/// Unwraps `{"errors": [{"code", "message"}]}` replies with a failure
/// status.
fn server_error(error: Error) -> Error {
    if let Error::Provider { status, message, provider, .. } = &error
        && provider == PROVIDER
        && let Ok(response) = serde_json::from_str::<QueryResponse>(message)
        && let Some(first) = response.errors.first()
    {
        return provider_error(*status, &first.code, &first.message);
    }
    error
}

/// The HTTP address for a URL that may use a Bolt scheme.
fn http_url(url: &str) -> Result<String> {
    let parsed = Url::parse(url.trim())
        .map_err(|e| Error::Config(format!("the Neo4j URL is not valid: {e}")))?;
    let secure = match parsed.scheme() {
        "http" | "https" => return Ok(url.trim().trim_end_matches('/').to_owned()),
        "neo4j+s" | "bolt+s" | "neo4j+ssc" | "bolt+ssc" => true,
        "neo4j" | "bolt" => false,
        other => return Err(Error::Config(format!("unsupported Neo4j URL scheme `{other}`"))),
    };
    let host =
        parsed.host_str().ok_or_else(|| Error::Config("the Neo4j URL has no host".into()))?;
    let host = if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]")
    } else {
        host.to_owned()
    };
    match (secure, parsed.port()) {
        (_, Some(7687)) => Err(Error::Config(
            "the Neo4j client speaks the HTTP Query API: give the HTTP address (such as \
             http://localhost:7474), not the Bolt port 7687"
                .into(),
        )),
        (true, Some(port)) => Ok(format!("https://{host}:{port}")),
        (true, None) => Ok(format!("https://{host}")),
        (false, Some(port)) => Ok(format!("http://{host}:{port}")),
        (false, None) => Ok(format!("http://{host}:7474")),
    }
}

mod bytes_body {
    use langchain_core::{Error, Result};
    use serde::Serialize;

    /// Encodes a request body.
    pub(super) fn json_body(body: &impl Serialize) -> Result<bytes::Bytes> {
        serde_json::to_vec(body)
            .map(bytes::Bytes::from)
            .map_err(|e| Error::InvalidInput(format!("the query cannot be encoded: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_bolt_urls() {
        assert_eq!(
            http_url("neo4j+s://abc.databases.neo4j.io").ok().as_deref(),
            Some("https://abc.databases.neo4j.io")
        );
        assert_eq!(http_url("bolt://localhost").ok().as_deref(), Some("http://localhost:7474"));
        assert_eq!(
            http_url("http://localhost:7474/").ok().as_deref(),
            Some("http://localhost:7474")
        );
        assert!(http_url("bolt://localhost:7687").is_err());
        assert!(http_url("ftp://x").is_err());
    }

    #[test]
    fn reads_codes() {
        let error = provider_error(Some(202), "Neo.ClientError.Statement.SyntaxError", "bad");
        assert_eq!(error_code(&error), Some("Neo.ClientError.Statement.SyntaxError"));
        assert!(!error.is_retryable());
        assert!(provider_error(None, "Neo.TransientError.General.Busy", "x").is_retryable());
        assert!(Neo4jClient::new("http://localhost:1", Neo4jAuth::None, "a/b").is_err());
    }
}

//! A Cloudflare D1 database over its REST query API.
//!
//! Python's `CloudflareVectorize` reaches D1 through the SQLAlchemy dialect
//! `sqlalchemy-cloudflare-d1`, which sends each statement to
//! `POST /accounts/{account_id}/d1/database/{database_id}/query` as
//! `{"sql", "params"}`. [`D1Database`] sends the same requests, always with
//! `?` placeholders and bound parameters.

use std::fmt;

use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde_json::{Map, Value, json};

use crate::API_BASE_URL;
use crate::common::{check_account_id, check_segment, check_token, envelope_result};

const PROVIDER: &str = "cloudflare-d1";

/// One D1 database.
#[derive(Clone)]
pub struct D1Database {
    http: HttpClient,
    path: String,
}

impl fmt::Debug for D1Database {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("D1Database").field("path", &self.path).finish_non_exhaustive()
    }
}

impl D1Database {
    /// The database `database_id` of the account `account_id`.
    pub fn new(account_id: &str, database_id: &str, api_token: &SecretString) -> Result<Self> {
        Self::with_config(account_id, database_id, api_token, HttpConfig::new(API_BASE_URL))
    }

    /// Uses another API root (`config.base_url`) or other limits.
    pub fn with_config(
        account_id: &str,
        database_id: &str,
        api_token: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        let account_id = check_account_id(account_id)?;
        let database_id = check_segment("D1 database id", database_id.trim())
            .map_err(|e| Error::Config(e.to_string()))?;
        let token = check_token(api_token, "a D1 API token must be given")?;
        let http =
            HttpClient::new(PROVIDER, config)?.with_secret("authorization", "Bearer ", &token)?;
        Ok(Self { http, path: format!("/accounts/{account_id}/d1/database/{database_id}/query") })
    }

    /// Runs one statement with `?` placeholders bound to `params` and
    /// returns its rows as objects (none for statements without rows).
    pub async fn query(&self, sql: &str, params: &[Value]) -> Result<Vec<Map<String, Value>>> {
        let reply: Value =
            self.http.post_json(&self.path, &json!({"sql": sql, "params": params})).await?;
        let result = envelope_result(PROVIDER, reply)?;
        let mut rows = Vec::new();
        for statement in result.as_array().into_iter().flatten() {
            if statement.get("success").and_then(Value::as_bool) == Some(false) {
                return Err(Error::Provider {
                    provider: PROVIDER.into(),
                    status: None,
                    message: statement
                        .get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("the statement failed")
                        .to_owned(),
                    retryable: false,
                    retry_after: None,
                });
            }
            for row in statement.get("results").and_then(Value::as_array).into_iter().flatten() {
                if let Value::Object(row) = row {
                    rows.push(row.clone());
                }
            }
        }
        Ok(rows)
    }
}

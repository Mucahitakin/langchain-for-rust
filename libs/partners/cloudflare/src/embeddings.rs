//! Workers AI embeddings, like Python's `CloudflareWorkersAIEmbeddings`.
//!
//! Texts go in batches of 50 (by default) to
//! `POST /accounts/{account_id}/ai/run/{model}` as `{"text": [...]}`;
//! `@cf/google/embeddinggemma-2` takes `{"input": [...], "encoding_format":
//! "float", "dimensions"?}` instead. New lines are replaced by spaces unless
//! turned off, and queries are embedded like documents, without a prefix.

use std::fmt;

use async_trait::async_trait;
use langchain_core::{Embeddings, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde_json::{Map, Value, json};

use crate::common::{
    account_from_env, apply_reject_if_busy, check_account_id, check_model, check_token, env,
    envelope_result,
};
use crate::{AI_API_TOKEN_VARIABLE, AI_GATEWAY_VARIABLE, API_BASE_URL};

const PROVIDER: &str = "cloudflare";
/// Model used unless set otherwise.
const DEFAULT_MODEL: &str = "@cf/baai/bge-base-en-v1.5";
const EMBEDDING_GEMMA: &str = "@cf/google/embeddinggemma-2";
const DEFAULT_BATCH_SIZE: usize = 50;

/// Embeds texts with a Workers AI model (`@cf/baai/bge-base-en-v1.5` by
/// default).
#[derive(Clone)]
pub struct CloudflareWorkersAIEmbeddings {
    http: HttpClient,
    account_id: String,
    model: String,
    dimensions: Option<u32>,
    batch_size: usize,
    strip_new_lines: bool,
    reject_if_busy: bool,
}

impl fmt::Debug for CloudflareWorkersAIEmbeddings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CloudflareWorkersAIEmbeddings")
            .field("account_id", &self.account_id)
            .field("model", &self.model)
            .field("batch_size", &self.batch_size)
            .finish_non_exhaustive()
    }
}

impl CloudflareWorkersAIEmbeddings {
    /// Embeddings of the account `account_id` with the API token `api_token`.
    pub fn new(account_id: &str, api_token: &SecretString) -> Result<Self> {
        Self::with_config(account_id, api_token, HttpConfig::new(API_BASE_URL))
    }

    /// Reads `CF_ACCOUNT_ID`, `CF_AI_API_TOKEN` and, when set, `AI_GATEWAY`.
    pub fn from_env() -> Result<Self> {
        let token = SecretString::from_env(AI_API_TOKEN_VARIABLE)?;
        let embeddings = Self::new(&account_from_env()?, &token)?;
        match env(AI_GATEWAY_VARIABLE) {
            Some(id) => embeddings.with_ai_gateway(&id),
            None => Ok(embeddings),
        }
    }

    /// Uses another API root (`config.base_url`) or other limits.
    pub fn with_config(
        account_id: &str,
        api_token: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        let token = check_token(
            api_token,
            "a Cloudflare API token must be given, or set in CF_AI_API_TOKEN",
        )?;
        let http =
            HttpClient::new(PROVIDER, config)?.with_secret("authorization", "Bearer ", &token)?;
        Ok(Self {
            http,
            account_id: check_account_id(account_id)?,
            model: DEFAULT_MODEL.to_owned(),
            dimensions: None,
            batch_size: DEFAULT_BATCH_SIZE,
            strip_new_lines: true,
            reject_if_busy: false,
        })
    }

    /// Uses another model, such as `@cf/baai/bge-large-en-v1.5`.
    pub fn with_model(mut self, model: &str) -> Result<Self> {
        self.model = check_model(model)?;
        Ok(self)
    }

    /// Sets `dimensions` (EmbeddingGemma 2 only).
    pub fn with_dimensions(mut self, dimensions: u32) -> Result<Self> {
        if dimensions == 0 {
            return Err(Error::Config("dimensions must be greater than 0".into()));
        }
        self.dimensions = Some(dimensions);
        Ok(self)
    }

    /// Texts per request (50 by default).
    #[must_use]
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self
    }

    /// Whether new lines become spaces before embedding (on by default).
    #[must_use]
    pub fn with_strip_new_lines(mut self, strip: bool) -> Self {
        self.strip_new_lines = strip;
        self
    }

    /// Asks Workers AI to reject requests with HTTP 429 instead of queueing
    /// them (`options.rejectIfBusy`).
    #[must_use]
    pub fn with_reject_if_busy(mut self, reject: bool) -> Self {
        self.reject_if_busy = reject;
        self
    }

    /// Routes requests through an AI Gateway (`cf-aig-gateway-id`).
    pub fn with_ai_gateway(mut self, gateway_id: &str) -> Result<Self> {
        self.http = self.http.with_header("cf-aig-gateway-id", gateway_id)?;
        Ok(self)
    }

    fn payload(&self, texts: &[String]) -> Value {
        let mut body = Map::new();
        if self.model == EMBEDDING_GEMMA {
            body.insert("input".into(), json!(texts));
            body.insert("encoding_format".into(), json!("float"));
            if let Some(dimensions) = self.dimensions {
                body.insert("dimensions".into(), json!(dimensions));
            }
        } else {
            body.insert("text".into(), json!(texts));
        }
        apply_reject_if_busy(&mut body, self.reject_if_busy);
        Value::Object(body)
    }

    fn vectors(&self, result: Value) -> Result<Vec<Vec<f32>>> {
        let data = match result {
            Value::Object(mut object) => object.remove("data").unwrap_or(Value::Null),
            other => other,
        };
        let items = match data {
            Value::Array(items) => items,
            _ => return Err(Error::Parse("the Workers AI reply has no embeddings".into())),
        };
        items
            .into_iter()
            .map(|item| {
                let vector = if self.model == EMBEDDING_GEMMA {
                    item.get("embedding").cloned().unwrap_or(Value::Null)
                } else {
                    item
                };
                serde_json::from_value(vector)
                    .map_err(|e| Error::Parse(format!("unexpected embedding: {e}")))
            })
            .collect()
    }
}

#[async_trait]
impl Embeddings for CloudflareWorkersAIEmbeddings {
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let texts: Vec<String> = if self.strip_new_lines {
            texts.iter().map(|t| t.replace('\n', " ")).collect()
        } else {
            texts.to_vec()
        };
        let path = format!("/accounts/{}/ai/run/{}", self.account_id, self.model);
        let mut vectors = Vec::with_capacity(texts.len());
        for batch in texts.chunks(self.batch_size) {
            let reply: Value = self.http.post_json(&path, &self.payload(batch)).await?;
            let batch_vectors = self.vectors(envelope_result(PROVIDER, reply)?)?;
            if batch_vectors.len() != batch.len() {
                return Err(Error::Parse(format!(
                    "Workers AI returned {} embeddings for {} texts",
                    batch_vectors.len(),
                    batch.len()
                )));
            }
            vectors.extend(batch_vectors);
        }
        Ok(vectors)
    }
}

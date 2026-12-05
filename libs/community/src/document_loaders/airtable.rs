//! The records of an Airtable table, like `AirtableLoader` of LangChain JS,
//! over the Airtable Web API (`GET /v0/{base}/{table}`).

use std::fmt;

use async_trait::async_trait;
use futures::stream::{BoxStream, StreamExt};
use langchain_core::{BaseLoader, Document, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;
use serde_json::Value;

use super::common::{DEFAULT_MAX_DOCUMENTS, finish, paginate, path_segment, query_string};

const PROVIDER: &str = "airtable";
const ENDPOINT: &str = "https://api.airtable.com";
const TOKEN_VARIABLE: &str = "AIRTABLE_API_TOKEN";

/// Loads the records of one Airtable table, one document per record whose
/// text is the record as JSON (`id`, `createdTime` and `fields`), as
/// LangChain JS does.
///
/// Records are listed 100 at a time with `offset` and streamed by
/// [`lazy_load`](BaseLoader::lazy_load); a view, a formula
/// (`filterByFormula`), the fields to return and a record limit can be set.
/// Metadata: `source` (`{base_id}/{table}`), `base_id`, `table_id` and `id`
/// (of the record).
///
/// The base id is checked (`app` and 14 letters or digits); the table, an id
/// or a name, is percent-encoded as one path segment. The token comes from
/// `AIRTABLE_API_TOKEN` (a personal access token with `data.records:read`).
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::document_loaders::AirtableLoader;
/// use langchain_core::BaseLoader;
///
/// let loader = AirtableLoader::new("appABCDEFGHIJKLMN", "Tasks")?.with_view("Grid view");
/// let documents = loader.load().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct AirtableLoader {
    http: HttpClient,
    base_id: String,
    table: String,
    view: Option<String>,
    formula: Option<String>,
    fields: Vec<String>,
    max_records: Option<usize>,
    max_documents: usize,
}

impl fmt::Debug for AirtableLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AirtableLoader")
            .field("base_id", &self.base_id)
            .field("table", &self.table)
            .field("view", &self.view)
            .field("filter_by_formula", &self.formula)
            .field("fields", &self.fields)
            .finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
struct Listing {
    #[serde(default)]
    records: Vec<Value>,
    offset: Option<String>,
}

impl AirtableLoader {
    /// Loads the table `table` (an id such as `tblXXXXXXXXXXXXXX` or a
    /// name) of the base `base_id`, with the token in `AIRTABLE_API_TOKEN`.
    pub fn new(base_id: &str, table: &str) -> Result<Self> {
        let token = SecretString::from_env(TOKEN_VARIABLE)?;
        Self::with_config(base_id, table, HttpConfig::new(ENDPOINT), &token)
    }

    /// Uses another endpoint or limits (`config.base_url` is the host,
    /// such as `https://api.airtable.com`) and `token`.
    pub fn with_config(
        base_id: &str,
        table: &str,
        config: HttpConfig,
        token: &SecretString,
    ) -> Result<Self> {
        let valid_base = base_id.len() == 17
            && base_id.starts_with("app")
            && base_id.bytes().all(|b| b.is_ascii_alphanumeric());
        if !valid_base {
            return Err(Error::InvalidInput("the Airtable base id is not valid".into()));
        }
        path_segment("Airtable table", table)?;
        let http =
            HttpClient::new(PROVIDER, config)?.with_secret("authorization", "Bearer ", token)?;
        Ok(Self {
            http,
            base_id: base_id.to_owned(),
            table: table.to_owned(),
            view: None,
            formula: None,
            fields: Vec::new(),
            max_records: None,
            max_documents: DEFAULT_MAX_DOCUMENTS,
        })
    }

    /// Lists the records of this view, in its order and with its filters.
    #[must_use]
    pub fn with_view(mut self, view: impl Into<String>) -> Self {
        self.view = Some(view.into());
        self
    }

    /// Lists only records for which this formula is true
    /// (`filterByFormula`).
    #[must_use]
    pub fn with_filter_by_formula(mut self, formula: impl Into<String>) -> Self {
        self.formula = Some(formula.into());
        self
    }

    /// Returns only these fields of each record.
    #[must_use]
    pub fn with_fields<I, S>(mut self, fields: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.fields = fields.into_iter().map(Into::into).collect();
        self
    }

    /// Asks Airtable for at most `max` records (`maxRecords`).
    #[must_use]
    pub fn with_max_records(mut self, max: usize) -> Self {
        self.max_records = Some(max);
        self
    }

    /// Returns at most `max` documents (10 000 by default).
    #[must_use]
    pub fn with_max_documents(mut self, max: usize) -> Self {
        self.max_documents = max;
        self
    }

    async fn list(&self, offset: Option<String>) -> Result<(Vec<Document>, Option<String>)> {
        let max_records = self.max_records.map(|m| m.to_string());
        let mut pairs: Vec<(&str, &str)> = vec![("pageSize", "100")];
        if let Some(view) = &self.view {
            pairs.push(("view", view));
        }
        if let Some(formula) = &self.formula {
            pairs.push(("filterByFormula", formula));
        }
        for field in &self.fields {
            pairs.push(("fields[]", field));
        }
        if let Some(max) = &max_records {
            pairs.push(("maxRecords", max));
        }
        if let Some(offset) = &offset {
            pairs.push(("offset", offset));
        }
        let path = format!(
            "/v0/{}/{}?{}",
            self.base_id,
            path_segment("Airtable table", &self.table)?,
            query_string(&pairs)
        );
        let listing: Listing = self.http.get_json(&path).await?;
        let source = format!("{}/{}", self.base_id, self.table);
        let documents = listing
            .records
            .into_iter()
            .map(|record| {
                let id = record.get("id").and_then(Value::as_str).unwrap_or_default().to_owned();
                Document::new(record.to_string())
                    .with_metadata("source", source.clone())
                    .with_metadata("base_id", self.base_id.clone())
                    .with_metadata("table_id", self.table.clone())
                    .with_metadata("id", id.clone())
                    .with_id(id)
            })
            .collect();
        Ok((documents, listing.offset))
    }
}

#[async_trait]
impl BaseLoader for AirtableLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        langchain_core::document_loaders::collect(self.lazy_load()).await
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        let documents = paginate(move |offset| self.list(offset));
        finish(documents.boxed(), self.max_documents)
    }
}

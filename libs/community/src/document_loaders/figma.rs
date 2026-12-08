//! The nodes of a Figma file, like `FigmaFileLoader` of LangChain Python,
//! over the Figma REST API (`GET /v1/files/{key}/nodes?ids={ids}`).

use std::fmt;

use async_trait::async_trait;
use langchain_core::{BaseLoader, Document, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};

use super::common::{path_segment, percent_encode};
use crate::pyjson::PyJson;

const PROVIDER: &str = "figma";
const ENDPOINT: &str = "https://api.figma.com";

/// Loads nodes of a Figma file as one document, as LangChain Python does:
/// the text is the API's reply flattened by `stringify_dict` (`key: value`
/// lines, nested objects on the following lines, list items one per line,
/// in the order of the reply), and the metadata `source` is the request
/// URL.
///
/// The access token travels in `X-Figma-Token`; it is removed from errors
/// and never appears in `Debug` output. The file key is percent-encoded as
/// one path segment.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::document_loaders::FigmaFileLoader;
/// use langchain_core::{BaseLoader, SecretString};
///
/// let token = SecretString::from_env("FIGMA_ACCESS_TOKEN")?;
/// let loader = FigmaFileLoader::new(&token, "0:1,1:2", "FILE_KEY")?;
/// let documents = loader.load().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct FigmaFileLoader {
    http: HttpClient,
    base_url: String,
    ids: String,
    key: String,
}

impl fmt::Debug for FigmaFileLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FigmaFileLoader")
            .field("ids", &self.ids)
            .field("key", &self.key)
            .finish_non_exhaustive()
    }
}

impl FigmaFileLoader {
    /// Loads the nodes `ids` (comma-separated, such as `0:1,1:2`) of the
    /// file `key` with a personal access token.
    pub fn new(access_token: &SecretString, ids: &str, key: &str) -> Result<Self> {
        Self::with_config(access_token, ids, key, HttpConfig::new(ENDPOINT))
    }

    /// Uses another endpoint or limits, for example a test server.
    pub fn with_config(
        access_token: &SecretString,
        ids: &str,
        key: &str,
        config: HttpConfig,
    ) -> Result<Self> {
        if access_token.expose().trim().is_empty() {
            return Err(Error::Config("the Figma access token is empty".into()));
        }
        path_segment("file key", key)?;
        let base_url = config.base_url.trim_end_matches('/').to_owned();
        let http =
            HttpClient::new(PROVIDER, config)?.with_secret("x-figma-token", "", access_token)?;
        Ok(Self { http, base_url, ids: ids.to_owned(), key: key.to_owned() })
    }

    /// The path and query of the request. Node ids keep their `:` and `,`,
    /// so the URL is the one LangChain Python builds.
    fn path(&self) -> Result<String> {
        let ids: String = self
            .ids
            .split(',')
            .map(|id| id.split(':').map(|part| percent_encode(part, false)).collect::<Vec<_>>())
            .map(|parts| parts.join(":"))
            .collect::<Vec<_>>()
            .join(",");
        Ok(format!("/v1/files/{}/nodes?ids={ids}", path_segment("file key", &self.key)?))
    }
}

#[async_trait]
impl BaseLoader for FigmaFileLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        let path = self.path()?;
        let data: PyJson = self.http.get_json(&path).await?;
        let entries = data
            .as_dict()
            .ok_or_else(|| Error::Parse("the Figma reply is not an object".into()))?;
        let text = PyJson::stringify_dict(entries);
        let source = format!("{}{path}", self.base_url);
        Ok(vec![Document::new(text).with_metadata("source", source)])
    }
}

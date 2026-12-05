//! Request signing, for APIs that authenticate each request by a signature
//! over its contents rather than by a fixed key.

use async_trait::async_trait;
use langchain_core::Result;
use url::Url;

/// What a [`RequestSigner`] sees of a request about to be sent.
#[derive(Debug, Clone, Copy)]
pub struct SignableRequest<'a> {
    /// The method, such as `POST`.
    pub method: &'a str,
    /// The complete URL.
    pub url: &'a Url,
    /// The headers set by the client, with lowercase names, including
    /// `content-type` when there is a body. `host`, `user-agent` and
    /// `content-length` are added later by the transport and are not listed.
    pub headers: &'a [(String, String)],
    /// The body; empty when there is none.
    pub body: &'a [u8],
}

/// Signs requests; see [`HttpClient::with_signer`](crate::HttpClient::with_signer).
#[async_trait]
pub trait RequestSigner: Send + Sync {
    /// Headers to add to `request`, with lowercase names.
    async fn sign(&self, request: &SignableRequest<'_>) -> Result<Vec<(String, String)>>;
}

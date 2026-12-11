//! Hardened HTTP client and stream decoding shared by the provider crates.
//!
//! Defaults: TLS is required except for loopback addresses, redirects are not
//! followed (so credentials never reach another host), every request has a
//! deadline, response sizes are bounded, and keys are removed from error text.

#[cfg(feature = "aws-sigv4")]
pub mod aws_sigv4;
mod client;
mod config;
mod error;
mod lines;
mod multipart;
mod signer;
mod sse;
pub mod ssrf;
mod stream;
mod token;

pub use client::{ByteStream, HttpClient, RawResponse, download};
pub use config::HttpConfig;
pub use error::stream_error;
pub use lines::decode_lines;
pub use multipart::MultipartPart;
pub use signer::{RequestSigner, SignableRequest};
pub use sse::{SseEvent, decode_sse};
pub use stream::{ChunkDecoder, chunk_stream};
pub use token::{StaticToken, TokenCache, TokenSource};

//! Retrievers, one module per integration. Each module is behind the
//! feature of the same name.

#[cfg(feature = "arxiv")]
pub mod arxiv;
#[cfg(feature = "bm25")]
pub mod bm25;
#[cfg(feature = "elasticsearch")]
pub mod elasticsearch;
#[cfg(feature = "tavily")]
pub mod tavily;
#[cfg(feature = "vespa")]
pub mod vespa;
#[cfg(feature = "wikipedia")]
pub mod wikipedia;

#[cfg(feature = "arxiv")]
pub use arxiv::ArxivRetriever;
#[cfg(feature = "bm25")]
pub use bm25::Bm25Retriever;
#[cfg(feature = "elasticsearch")]
pub use elasticsearch::{BodyFunc, DocumentMapper, ElasticContent, ElasticsearchRetriever};
#[cfg(feature = "tavily")]
pub use tavily::{TavilySearchApiRetriever, TavilySearchDepth};
#[cfg(feature = "vespa")]
pub use vespa::VespaRetriever;
#[cfg(feature = "wikipedia")]
pub use wikipedia::{WikipediaAPIWrapper, WikipediaRetriever};

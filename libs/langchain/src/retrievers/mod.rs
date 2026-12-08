//! Retrievers: everything in [`langchain_core::retrievers`], plus those that
//! need a chat model or a text splitter.
//!
//! - [`MultiQueryRetriever`] rewrites the question several ways with a chat
//!   model and merges what each version finds.
//! - [`ParentDocumentRetriever`] (feature `text-splitters`) searches small
//!   chunks but returns the larger documents they came from.
//! - [`SelfQueryRetriever`] lets a chat model write the metadata filter.
//! - [`MultiVectorRetriever`] searches several vectors per document.
//! - [`TimeWeightedVectorStoreRetriever`] also ranks by recency.
//! - [`MergerRetriever`] interleaves several retrievers.
//! - [`RePhraseQueryRetriever`] rewrites the question before searching.
//! - [`document_compressors`] has the compressors for
//!   [`ContextualCompressionRetriever`], and [`LLMListwiseRerank`] reranks
//!   with a chat model.

pub mod document_compressors;
mod listwise_rerank;
mod merger;
mod multi_query;
mod multi_vector;
#[cfg(feature = "text-splitters")]
mod parent_document;
mod re_phraser;
mod self_query;
mod time_weighted;

pub use langchain_core::retrievers::*;
pub use listwise_rerank::{LISTWISE_RERANK_SYSTEM_TEMPLATE, LLMListwiseRerank};
pub use merger::MergerRetriever;
pub use multi_query::{DEFAULT_MULTI_QUERY_PROMPT, MultiQueryRetriever};
pub use multi_vector::MultiVectorRetriever;
#[cfg(feature = "text-splitters")]
pub use parent_document::{DEFAULT_PARENT_ID_KEY, ParentDocumentRetriever};
pub use re_phraser::{DEFAULT_REPHRASE_TEMPLATE, RePhraseQueryRetriever};
pub use self_query::SelfQueryRetriever;
pub use time_weighted::{
    BUFFER_IDX, CREATED_AT, LAST_ACCESSED_AT, TimeWeightedVectorStoreRetriever, now_timestamp,
};

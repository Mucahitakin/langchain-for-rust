//! Retrievers: everything in [`langchain_core::retrievers`], plus those that
//! need a chat model or a text splitter.
//!
//! - [`MultiQueryRetriever`] rewrites the question several ways with a chat
//!   model and merges what each version finds.
//! - [`ParentDocumentRetriever`] (feature `text-splitters`) searches small
//!   chunks but returns the larger documents they came from.

mod multi_query;
#[cfg(feature = "text-splitters")]
mod parent_document;

pub use langchain_core::retrievers::*;
pub use multi_query::{DEFAULT_MULTI_QUERY_PROMPT, MultiQueryRetriever};
#[cfg(feature = "text-splitters")]
pub use parent_document::{DEFAULT_PARENT_ID_KEY, ParentDocumentRetriever};

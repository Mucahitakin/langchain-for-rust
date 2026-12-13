//! Document transformers of `langchain_community.document_transformers`:
//! they change a list of documents without a query. `langchain`'s
//! `DocumentTransformer` trait is implemented for them there.

#[cfg(feature = "beautiful-soup")]
mod beautiful_soup;
#[cfg(feature = "long-context-reorder")]
mod long_context_reorder;

#[cfg(feature = "beautiful-soup")]
pub use beautiful_soup::{BeautifulSoupOptions, BeautifulSoupTransformer, get_navigable_strings};
#[cfg(feature = "long-context-reorder")]
pub use long_context_reorder::LongContextReorder;

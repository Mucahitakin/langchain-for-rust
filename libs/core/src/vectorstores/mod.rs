//! Similarity search over embedded documents.

mod base;
mod in_memory;
mod utils;

pub use base::{Filter, ScoredDocument, ScoredVector, VectorCandidates, VectorStore};
pub use in_memory::InMemoryVectorStore;
pub use utils::{cosine_similarity, maximal_marginal_relevance};

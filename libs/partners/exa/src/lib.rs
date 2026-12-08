//! Exa search, like the Python package `langchain-exa`.
//!
//! - [`ExaSearchRetriever`] searches with `/search` and returns one document
//!   per result: the page text as content, and `title`, `url`, `id`,
//!   `score`, `published_date` and `author` (plus `highlights`,
//!   `highlight_scores` and `summary` when present) as metadata.
//! - [`ExaSearchResults`] (`exa_search_results_json`) and
//!   [`ExaFindSimilarResults`] (`exa_find_similar_results_json`) are tools
//!   with the arguments of the Python tools; they return the results as the
//!   text the Python tools return (the `str` of `exa_py`'s response).
//!
//! Request bodies are built like `exa_py`'s `search_and_contents` and
//! `find_similar_and_contents`: options left unset are not sent, content
//! options (`text`, `highlights`, `summary`, `livecrawl`) go into
//! `contents`, keys become camelCase (also inside option objects, so
//! `{"max_characters": 500}` becomes `{"maxCharacters": 500}`), and when
//! neither `text` nor `summary` is asked for, the text of each page is
//! requested, up to 10 000 characters.
//!
//! # Auth
//!
//! The key (`EXA_API_KEY` for the `from_env` constructors, which also read
//! an optional `EXA_BASE_URL`) is sent in the `x-api-key` header, removed
//! from errors and left out of `Debug` output.
//!
//! # Differences from Python
//!
//! - The Python tools return the text of an exception (`repr(e)`) when a
//!   request fails; these tools fail with
//!   [`Error::Tool`](langchain_core::Error::Tool), whose text the model sees
//!   in the same way.
//! - Nested values of the response (such as `extras` or `costDollars`) are
//!   written as Python would write the dictionaries the API sent, not as
//!   `exa_py`'s classes print themselves; `entities` are left out.
//! - `use_autoprompt` is sent as `useAutoprompt` when set, as older
//!   `exa_py` releases did (current ones refuse the option); the API treats
//!   it as deprecated.

mod client;
mod format;
mod retriever;
mod tools;

pub use langchain_http::HttpConfig;
pub use retriever::ExaSearchRetriever;
pub use tools::{
    ContentOption, ExaFindSimilarInput, ExaFindSimilarResults, ExaSearchInput, ExaSearchResults,
    Livecrawl, SearchType,
};

/// The Exa API endpoint.
pub const BASE_URL: &str = "https://api.exa.ai";

/// Environment variable read by the `from_env` constructors.
pub const API_KEY_VARIABLE: &str = "EXA_API_KEY";

/// Optional environment variable with another endpoint, read by the
/// `from_env` constructors.
pub const BASE_URL_VARIABLE: &str = "EXA_BASE_URL";

/// Characters of page text requested when neither text nor a summary is
/// asked for, as `exa_py` does.
pub const DEFAULT_MAX_CHARACTERS: u64 = 10_000;

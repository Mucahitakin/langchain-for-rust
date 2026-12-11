//! Vector indexes and their query options, langchain-postgres's
//! `langchain_postgres.v2.indexes`.

use std::fmt::Debug;

use langchain_core::{Error, Result};

/// How vectors are compared, langchain-postgres's `DistanceStrategy`: the
/// operator ordering the rows, the function computing the returned
/// `distance` and the operator class of the index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DistanceStrategy {
    /// `EUCLIDEAN`: `<->`, `l2_distance`, `vector_l2_ops`.
    Euclidean,
    /// `COSINE_DISTANCE` (the default): `<=>`, `cosine_distance`,
    /// `vector_cosine_ops`.
    #[default]
    CosineDistance,
    /// `INNER_PRODUCT`: `<#>`, `inner_product`, `vector_ip_ops`. The
    /// returned `distance` is the inner product itself (higher is closer).
    InnerProduct,
}

impl DistanceStrategy {
    /// The ordering operator.
    pub fn operator(self) -> &'static str {
        match self {
            Self::Euclidean => "<->",
            Self::CosineDistance => "<=>",
            Self::InnerProduct => "<#>",
        }
    }

    /// The SQL function whose value is returned as `distance`.
    pub fn search_function(self) -> &'static str {
        match self {
            Self::Euclidean => "l2_distance",
            Self::CosineDistance => "cosine_distance",
            Self::InnerProduct => "inner_product",
        }
    }

    /// The operator class of a pgvector index.
    pub fn index_function(self) -> &'static str {
        match self {
            Self::Euclidean => "vector_l2_ops",
            Self::CosineDistance => "vector_cosine_ops",
            Self::InnerProduct => "vector_ip_ops",
        }
    }
}

/// `DEFAULT_INDEX_NAME_SUFFIX`: the default index of table `t` is
/// `tlangchainvectorindex`.
pub const DEFAULT_INDEX_NAME_SUFFIX: &str = "langchainvectorindex";

/// langchain-postgres's `validate_identifier`:
/// `^[a-zA-Z_][a-zA-Z0-9_]*$`.
pub fn validate_identifier(identifier: &str) -> Result<()> {
    let mut bytes = identifier.bytes();
    let ok = bytes.next().is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_');
    if ok {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!(
            "Invalid identifier: {identifier}. Identifiers must start with a letter or \
             underscore, and subsequent characters can be letters, digits, or underscores."
        )))
    }
}

/// The fields every index shares, langchain-postgres's `BaseIndex`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct IndexBase {
    /// `name`; `None` names the index `<table>langchainvectorindex`.
    pub name: Option<String>,
    /// `distance_strategy` (cosine distance).
    pub distance_strategy: DistanceStrategy,
    /// `partial_indexes`: the condition of a partial index, written as
    /// `WHERE (<condition>)`.
    pub partial_indexes: Option<String>,
    /// `extension_name`: an extension created before the index.
    pub extension_name: Option<String>,
}

/// A vector index, langchain-postgres's `BaseIndex` subclasses.
pub trait VectorIndex: Debug + Send + Sync {
    /// The shared fields.
    fn base(&self) -> &IndexBase;
    /// `index_type`, the access method (`hnsw`, `ivfflat`, ...).
    fn index_type(&self) -> &str;
    /// `index_options()`: the parenthesized `WITH` options.
    fn index_options(&self) -> String;
    /// `get_index_function()`: the operator class (or function) of the
    /// embedding column in the index.
    fn get_index_function(&self) -> String {
        self.base().distance_strategy.index_function().to_owned()
    }
    /// Whether this is `ExactNearestNeighbor`, which drops the index
    /// instead of creating one.
    fn is_exact(&self) -> bool {
        false
    }
}

/// Index query options, langchain-postgres's `QueryOptions`: each entry of
/// [`to_parameter`](Self::to_parameter) is run as `SET LOCAL <entry>;`
/// before a search, in the search's transaction.
pub trait QueryOptions: Debug + Send + Sync {
    /// `to_parameter()`.
    fn to_parameter(&self) -> Vec<String>;
    /// `to_string()` (deprecated in Python): the entries joined.
    fn to_string(&self) -> String {
        self.to_parameter().join(", ")
    }
}

fn checked(base: IndexBase, index_type: &str) -> Result<IndexBase> {
    if let Some(extension) = &base.extension_name
        && !extension.is_empty()
    {
        validate_identifier(extension)?;
    }
    validate_identifier(index_type)?;
    Ok(base)
}

/// `ExactNearestNeighbor`: no index; applying it drops the vector index.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ExactNearestNeighbor {
    /// Shared fields.
    pub base: IndexBase,
}

impl VectorIndex for ExactNearestNeighbor {
    fn base(&self) -> &IndexBase {
        &self.base
    }
    fn index_type(&self) -> &str {
        "exactnearestneighbor"
    }
    /// Python leaves `index_options` abstract here; it is never called.
    fn index_options(&self) -> String {
        String::new()
    }
    fn is_exact(&self) -> bool {
        true
    }
}

/// `HNSWIndex`: `m = 16`, `ef_construction = 64` by default.
#[derive(Debug, Clone, PartialEq)]
pub struct HNSWIndex {
    /// Shared fields.
    pub base: IndexBase,
    /// `m`.
    pub m: i64,
    /// `ef_construction`.
    pub ef_construction: i64,
}

impl HNSWIndex {
    /// An HNSW index with these fields, validated as in `__post_init__`.
    pub fn new(base: IndexBase, m: i64, ef_construction: i64) -> Result<Self> {
        Ok(Self { base: checked(base, "hnsw")?, m, ef_construction })
    }
}

impl Default for HNSWIndex {
    fn default() -> Self {
        Self { base: IndexBase::default(), m: 16, ef_construction: 64 }
    }
}

impl VectorIndex for HNSWIndex {
    fn base(&self) -> &IndexBase {
        &self.base
    }
    fn index_type(&self) -> &str {
        "hnsw"
    }
    fn index_options(&self) -> String {
        format!("(m = {}, ef_construction = {})", self.m, self.ef_construction)
    }
}

/// `HNSWQueryOptions`: `SET LOCAL hnsw.ef_search = 40` by default.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HNSWQueryOptions {
    /// `ef_search`.
    pub ef_search: i64,
}

impl Default for HNSWQueryOptions {
    fn default() -> Self {
        Self { ef_search: 40 }
    }
}

impl QueryOptions for HNSWQueryOptions {
    fn to_parameter(&self) -> Vec<String> {
        vec![format!("hnsw.ef_search = {}", self.ef_search)]
    }
}

/// `IVFFlatIndex`: `lists = 100` by default.
#[derive(Debug, Clone, PartialEq)]
pub struct IVFFlatIndex {
    /// Shared fields.
    pub base: IndexBase,
    /// `lists`.
    pub lists: i64,
}

impl IVFFlatIndex {
    /// An IVFFlat index with these fields, validated as in `__post_init__`.
    pub fn new(base: IndexBase, lists: i64) -> Result<Self> {
        Ok(Self { base: checked(base, "ivfflat")?, lists })
    }
}

impl Default for IVFFlatIndex {
    fn default() -> Self {
        Self { base: IndexBase::default(), lists: 100 }
    }
}

impl VectorIndex for IVFFlatIndex {
    fn base(&self) -> &IndexBase {
        &self.base
    }
    fn index_type(&self) -> &str {
        "ivfflat"
    }
    fn index_options(&self) -> String {
        format!("(lists = {})", self.lists)
    }
}

/// `IVFFlatQueryOptions`: `SET LOCAL ivfflat.probes = 1` by default.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IVFFlatQueryOptions {
    /// `probes`.
    pub probes: i64,
}

impl Default for IVFFlatQueryOptions {
    fn default() -> Self {
        Self { probes: 1 }
    }
}

impl QueryOptions for IVFFlatQueryOptions {
    fn to_parameter(&self) -> Vec<String> {
        vec![format!("ivfflat.probes = {}", self.probes)]
    }
}

/// Validates an index built by a caller, as Python's `__post_init__` does
/// for every `BaseIndex`.
pub(crate) fn validate_index(index: &dyn VectorIndex) -> Result<()> {
    checked(index.base().clone(), index.index_type()).map(|_| ())
}

//! Vector stores, one module per integration. Each module is behind the
//! feature of the same name.
//!
//! All of them implement `langchain_core::VectorStore`,
//! including `similarity_search_with_vectors`, so maximal marginal relevance
//! search works. Each store documents its scores: most report a similarity
//! (higher is closer); the langchain-postgres and BigQuery stores report
//! the distance their Python counterparts return.

#[cfg(feature = "alloydb")]
pub mod alloydb;
#[cfg(feature = "alloydb")]
mod alloydb_connector;
#[cfg(feature = "astradb")]
pub mod astradb;
#[cfg(feature = "astradb")]
mod astradb_translator;
#[cfg(feature = "azure-aisearch")]
pub mod azure_aisearch;
#[cfg(feature = "azure-cosmosdb")]
pub mod azure_cosmos_db_no_sql;
#[cfg(feature = "bigquery")]
pub mod bigquery;
#[cfg(feature = "cassandra")]
pub mod cassandra;
#[cfg(feature = "chroma")]
pub mod chroma;
#[cfg(feature = "chroma")]
mod chroma_translator;
#[cfg(feature = "clickhouse")]
pub mod clickhouse;
#[cfg(any(
    feature = "astradb",
    feature = "azure-aisearch",
    feature = "azure-cosmosdb",
    feature = "bigquery",
    feature = "cassandra",
    feature = "chroma",
    feature = "clickhouse",
    feature = "elasticsearch",
    feature = "milvus",
    feature = "opensearch",
    feature = "pgvector",
    feature = "supabase",
    feature = "turbopuffer",
    feature = "upstash"
))]
mod common;
#[cfg(feature = "elasticsearch")]
pub mod elasticsearch;
#[cfg(feature = "elasticsearch")]
mod elasticsearch_translator;
#[cfg(feature = "faiss")]
pub mod faiss;
#[cfg(feature = "hnsw")]
pub mod hnsw;
#[cfg(feature = "milvus")]
pub mod milvus;
#[cfg(feature = "milvus")]
mod milvus_translator;
#[cfg(feature = "opensearch")]
pub mod opensearch;
#[cfg(feature = "opensearch")]
mod opensearch_translator;
#[cfg(feature = "pgvector")]
pub mod pgvector;
#[cfg(any(feature = "milvus", feature = "pgvector", feature = "supabase"))]
mod python_repr;
#[cfg(any(feature = "elasticsearch", feature = "opensearch"))]
mod search_common;
#[cfg(feature = "supabase")]
pub mod supabase;
#[cfg(feature = "supabase")]
mod supabase_translator;
#[cfg(feature = "turbopuffer")]
pub mod turbopuffer;
#[cfg(feature = "upstash")]
pub mod upstash;
#[cfg(feature = "bigquery")]
pub mod vertex_fs;

#[cfg(feature = "astradb")]
pub use astradb::{AstraDBFilter, AstraDBMetric, AstraDBVectorStore};
#[cfg(feature = "astradb")]
pub use astradb_translator::AstraDBTranslator;
#[cfg(feature = "azure-aisearch")]
pub use azure_aisearch::{
    AzureAISearchFieldType, AzureAISearchFilter, AzureAISearchMetric, AzureAISearchType,
    AzureAISearchVectorStore,
};
#[cfg(feature = "cassandra")]
pub use cassandra::{
    CassandraConnectOptions, CassandraFilter, CassandraSession, CassandraSimilarity, CassandraStore,
};
#[cfg(feature = "chroma")]
pub use chroma::{ChromaAuth, ChromaDistance, ChromaFilter, ChromaVectorStore};
#[cfg(feature = "chroma")]
pub use chroma_translator::ChromaTranslator;
#[cfg(feature = "clickhouse")]
pub use clickhouse::{ClickHouseFilter, ClickHouseMetric, ClickHouseStore, ClickHouseWhere};
#[cfg(feature = "elasticsearch")]
pub use elasticsearch::{
    ElasticAuth, ElasticHybrid, ElasticIndexOptions, ElasticIndexType, ElasticSimilarity,
    ElasticVectorSearch,
};
#[cfg(feature = "elasticsearch")]
pub use elasticsearch_translator::ElasticsearchTranslator;
#[cfg(feature = "faiss")]
pub use faiss::{DistanceStrategy, FaissVectorStore};
#[cfg(feature = "hnsw")]
pub use hnsw::{Distance, HnswConfig, HnswVectorStore};
#[cfg(feature = "milvus")]
pub use milvus::{MilvusFields, MilvusFilter, MilvusMetric, MilvusVectorStore};
#[cfg(feature = "milvus")]
pub use milvus_translator::MilvusTranslator;
#[cfg(feature = "opensearch")]
pub use opensearch::{
    OpenSearchAuth, OpenSearchEngine, OpenSearchFilter, OpenSearchSpace, OpenSearchVectorStore,
};
#[cfg(feature = "opensearch")]
pub use opensearch_translator::OpenSearchTranslator;
#[cfg(feature = "pgvector")]
pub use pgvector::{PGVector, PGVectorOptions, PGVectorTranslator, PgFilter};
#[cfg(any(feature = "elasticsearch", feature = "opensearch"))]
pub use search_common::ElasticFilter;
#[cfg(feature = "supabase")]
pub use supabase::{SupabaseFilter, SupabaseVectorStore};
#[cfg(feature = "supabase")]
pub use supabase_translator::SupabaseVectorTranslator;
#[cfg(feature = "turbopuffer")]
pub use turbopuffer::{TurbopufferDistance, TurbopufferFilter, TurbopufferVectorStore};
#[cfg(feature = "upstash")]
pub use upstash::{UpstashFilter, UpstashVectorStore};

//! Atlas Search retrievers, langchain-mongodb's
//! `MongoDBAtlasFullTextSearchRetriever` and
//! `MongoDBAtlasHybridSearchRetriever`, with the pipeline stages they are
//! built from (`langchain_mongodb.pipelines` and `pymongo_search_utils`).
//!
//! Each result becomes a document whose text is taken out of the searched
//! field and whose metadata is the rest of the result, with `_id` and other
//! object ids as strings and dates as ISO text (Python's
//! `make_serializable`); scores are in `score` (and `vector_score`,
//! `fulltext_score` and `rank` for hybrid search).

use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures::TryStreamExt;
use langchain_core::retrievers::Retriever;
use langchain_core::{Document, Error, Result};
use mongodb::bson::{Bson, Document as BsonDocument, doc};
use mongodb::{Collection, SearchIndexModel, SearchIndexType};
use serde_json::{Map, Value};
use tokio::sync::OnceCell;

use crate::MongoDBAtlasVectorSearch;
use crate::store::convert_error;

/// One field, or several, as the `path` of a stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SearchPath {
    /// One field.
    Field(String),
    /// Several fields; the first holds the text of a document.
    Fields(Vec<String>),
}

impl SearchPath {
    fn bson(&self) -> Bson {
        match self {
            Self::Field(f) => Bson::String(f.clone()),
            Self::Fields(fs) => Bson::Array(fs.iter().cloned().map(Bson::String).collect()),
        }
    }

    fn first(&self) -> &str {
        match self {
            Self::Field(f) => f,
            Self::Fields(fs) => fs.first().map_or("", String::as_str),
        }
    }
}

impl From<&str> for SearchPath {
    fn from(field: &str) -> Self {
        Self::Field(field.to_owned())
    }
}

fn int(n: usize) -> Bson {
    Bson::Int64(i64::try_from(n).unwrap_or(i64::MAX))
}

/// `text_search_stage`: `$search` with a `text` operator, then the filter,
/// the score and the limit.
pub fn text_search_stage(
    query: &str,
    search_field: &SearchPath,
    index_name: &str,
    limit: Option<usize>,
    filter: Option<&BsonDocument>,
    include_scores: bool,
) -> Vec<BsonDocument> {
    let mut pipeline = vec![doc! {"$search": {
        "index": index_name,
        "text": {"query": query, "path": search_field.bson()},
    }}];
    if let Some(filter) = filter.filter(|f| !f.is_empty()) {
        pipeline.push(doc! {"$match": filter.clone()});
    }
    if include_scores {
        pipeline.push(doc! {"$set": {"score": {"$meta": "searchScore"}}});
    }
    if let Some(limit) = limit.filter(|l| *l > 0) {
        pipeline.push(doc! {"$limit": int(limit)});
    }
    pipeline
}

/// `rerank_stage`: `$rerank` (MongoDB 8.3+ with native reranking) and the
/// stage that keeps its score in `score` and `rerankScore`.
pub fn rerank_stage(
    query: &str,
    path: &SearchPath,
    num_docs_to_rerank: usize,
    model: Option<&str>,
) -> Vec<BsonDocument> {
    let mut spec = doc! {
        "query": {"text": query},
        "path": path.bson(),
        "numDocsToRerank": int(num_docs_to_rerank),
    };
    if let Some(model) = model {
        spec.insert("model", model);
    }
    vec![
        doc! {"$rerank": spec},
        doc! {"$set": {"score": {"$meta": "score"}, "rerankScore": {"$meta": "score"}}},
    ]
}

/// `vector_search_stage`: `$vectorSearch` with `top_k * oversampling_factor`
/// candidates.
pub fn vector_search_stage(
    query_vector: &[f32],
    search_field: &str,
    index_name: &str,
    top_k: usize,
    filter: Option<&BsonDocument>,
    oversampling_factor: usize,
) -> BsonDocument {
    let vector: Vec<Bson> = query_vector.iter().map(|x| Bson::Double(f64::from(*x))).collect();
    let mut stage = doc! {
        "index": index_name,
        "path": search_field,
        "queryVector": vector,
        "numCandidates": int(top_k.saturating_mul(oversampling_factor)),
        "limit": int(top_k),
    };
    if let Some(filter) = filter.filter(|f| !f.is_empty()) {
        stage.insert("filter", filter.clone());
    }
    doc! {"$vectorSearch": stage}
}

/// pymongo-search-utils' `autoembedding_vector_search_stage`: a
/// `$vectorSearch` of the text `query` on an `autoEmbed` index, which
/// embeds it with `model`.
pub fn autoembedding_vector_search_stage(
    query: &str,
    search_field: &str,
    index_name: &str,
    model: &str,
    top_k: usize,
    filter: Option<&BsonDocument>,
    oversampling_factor: usize,
) -> BsonDocument {
    let mut stage = doc! {
        "index": index_name,
        "path": search_field,
        "query": {"text": query},
        "numCandidates": int(top_k.saturating_mul(oversampling_factor)),
        "limit": int(top_k),
        "model": model,
    };
    if let Some(filter) = filter.filter(|f| !f.is_empty()) {
        stage.insert("filter", filter.clone());
    }
    doc! {"$vectorSearch": stage}
}

/// `reciprocal_rank_stage`: ranks the results and scores each
/// `weight / (rank + penalty + 1)` into `score_field`.
pub fn reciprocal_rank_stage(score_field: &str, penalty: f64, weight: f64) -> Vec<BsonDocument> {
    vec![
        doc! {"$group": {"_id": Bson::Null, "docs": {"$push": "$$ROOT"}}},
        doc! {"$unwind": {"path": "$docs", "includeArrayIndex": "rank"}},
        doc! {"$addFields": {
            format!("docs.{score_field}"): {"$multiply": [
                weight, {"$divide": [1.0, {"$add": ["$rank", penalty, 1_i32]}]}
            ]},
            "docs.rank": "$rank",
            "_id": "$docs._id",
        }},
        doc! {"$replaceRoot": {"newRoot": "$docs"}},
    ]
}

/// `combine_pipelines`: the first pipeline as it is, later ones through
/// `$unionWith` on the collection.
pub fn combine_pipelines(
    pipeline: &mut Vec<BsonDocument>,
    stage: Vec<BsonDocument>,
    collection_name: &str,
) {
    if pipeline.is_empty() {
        pipeline.extend(stage);
    } else {
        pipeline.push(doc! {"$unionWith": {"coll": collection_name, "pipeline": stage}});
    }
}

/// `final_hybrid_stage`: merges results by `_id`, sums the score fields
/// into `score`, sorts and limits.
pub fn final_hybrid_stage(scores_fields: &[&str], limit: usize) -> Vec<BsonDocument> {
    let mut defaults = BsonDocument::new();
    for field in scores_fields {
        defaults.insert(*field, doc! {"$ifNull": [format!("${field}"), 0_i32]});
    }
    let sum: Vec<Bson> = scores_fields.iter().map(|f| Bson::String(format!("${f}"))).collect();
    vec![
        doc! {"$group": {"_id": "$_id", "docs": {"$mergeObjects": "$$ROOT"}}},
        doc! {"$replaceRoot": {"newRoot": "$docs"}},
        doc! {"$set": defaults},
        doc! {"$addFields": {"score": {"$add": sum}}},
        doc! {"$sort": {"score": -1_i32}},
        doc! {"$limit": int(limit)},
    ]
}

/// The definition `create_fulltext_search_index` gives an Atlas Search
/// index: the fields as `string`, without dynamic mapping.
pub fn fulltext_index_definition(fields: &[&str]) -> BsonDocument {
    let mut definitions = BsonDocument::new();
    for field in fields {
        definitions.insert(*field, vec![doc! {"type": "string"}]);
    }
    doc! {"mappings": {"dynamic": false, "fields": definitions}}
}

/// `create_fulltext_search_index`: creates the collection if needed and an
/// Atlas Search index on `field`, then, with `wait_until_complete`, waits
/// until its status is `READY` (polling every half second).
///
/// # Errors
///
/// A database error, or [`Error::Timeout`] when the index is not ready in
/// time.
pub async fn create_fulltext_search_index(
    collection: &Collection<BsonDocument>,
    index_name: &str,
    field: &str,
    wait_until_complete: Option<Duration>,
) -> Result<()> {
    let database = collection.client().database(&collection.namespace().db);
    let names = database.list_collection_names().await.map_err(|e| convert_error(e, &[]))?;
    if !names.iter().any(|n| n == collection.name()) {
        database.create_collection(collection.name()).await.map_err(|e| convert_error(e, &[]))?;
    }
    let model = SearchIndexModel::builder()
        .definition(fulltext_index_definition(&[field]))
        .name(index_name.to_owned())
        .index_type(SearchIndexType::Search)
        .build();
    collection.create_search_index(model).await.map_err(|e| convert_error(e, &[]))?;
    let Some(timeout) = wait_until_complete.filter(|w| !w.is_zero()) else { return Ok(()) };
    let start = Instant::now();
    loop {
        let mut cursor = collection
            .list_search_indexes()
            .name(index_name)
            .await
            .map_err(|e| convert_error(e, &[]))?;
        while let Some(index) = cursor.try_next().await.map_err(|e| convert_error(e, &[]))? {
            if index.get_str("status").ok() == Some("READY") {
                return Ok(());
            }
        }
        if start.elapsed() > timeout {
            return Err(Error::Timeout(timeout));
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}

async fn index_exists(collection: &Collection<BsonDocument>, name: &str) -> Result<bool> {
    let mut cursor = collection.list_search_indexes().await.map_err(|e| convert_error(e, &[]))?;
    while let Some(index) = cursor.try_next().await.map_err(|e| convert_error(e, &[]))? {
        if index.get_str("name").ok() == Some(name) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Python's `make_serializable` on a result, as JSON.
fn serializable(value: Bson) -> Value {
    match value {
        Bson::ObjectId(id) => Value::String(id.to_hex()),
        Bson::DateTime(date) => {
            let millis = date.timestamp_millis();
            Value::String(isoformat(millis))
        }
        Bson::Document(document) => Value::Object(
            document.into_iter().map(|(k, v)| (k, serializable(v))).collect::<Map<_, _>>(),
        ),
        Bson::Array(items) => Value::Array(items.into_iter().map(serializable).collect()),
        other => other.into_relaxed_extjson(),
    }
}

/// `datetime.isoformat()` of a naive UTC time, as pymongo returns dates.
fn isoformat(millis: i64) -> String {
    let days = millis.div_euclid(86_400_000);
    let rest = millis.rem_euclid(86_400_000);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let (h, m, s, ms) = (rest / 3_600_000, rest / 60_000 % 60, rest / 1000 % 60, rest % 1000);
    let mut text = format!("{year:04}-{month:02}-{day:02}T{h:02}:{m:02}:{s:02}");
    if ms != 0 {
        text.push_str(&format!(".{:06}", ms * 1000));
    }
    text
}

/// A result as a document: the text taken out of `text_field`, the rest as
/// metadata.
fn to_document(mut result: BsonDocument, text_field: &str) -> Result<Document> {
    let text = match result.remove(text_field) {
        Some(Bson::String(text)) => text,
        Some(_) => {
            return Err(Error::Parse(format!("the field `{text_field}` of a result is not text")));
        }
        None => return Err(Error::Parse(format!("a result has no `{text_field}`"))),
    };
    let mut document = Document::new(text);
    if let Value::Object(metadata) = serializable(Bson::Document(result)) {
        document.metadata = metadata;
    }
    Ok(document)
}

async fn run(
    collection: &Collection<BsonDocument>,
    pipeline: Vec<BsonDocument>,
    text: &str,
) -> Result<Vec<Document>> {
    let mut cursor = collection.aggregate(pipeline).await.map_err(|e| convert_error(e, &[]))?;
    let mut documents = Vec::new();
    while let Some(result) = cursor.try_next().await.map_err(|e| convert_error(e, &[]))? {
        documents.push(to_document(result, text)?);
    }
    Ok(documents)
}

/// Full-text search with Atlas Search (Lucene's BM25),
/// `MongoDBAtlasFullTextSearchRetriever`.
///
/// As in Python, the index is created on first use when it does not exist
/// (`auto_create_index`, waiting up to 15 seconds), on the first field.
#[derive(Clone)]
pub struct MongoDBAtlasFullTextSearchRetriever {
    collection: Collection<BsonDocument>,
    search_index_name: String,
    search_field: SearchPath,
    k: Option<usize>,
    filter: Option<BsonDocument>,
    include_scores: bool,
    rerank_path: Option<SearchPath>,
    rerank_model: Option<String>,
    num_docs_to_rerank: Option<usize>,
    auto_create_index: bool,
    auto_index_timeout: Duration,
    index_checked: Arc<OnceCell<()>>,
}

impl fmt::Debug for MongoDBAtlasFullTextSearchRetriever {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MongoDBAtlasFullTextSearchRetriever")
            .field("search_index_name", &self.search_index_name)
            .field("search_field", &self.search_field)
            .field("k", &self.k)
            .finish_non_exhaustive()
    }
}

impl MongoDBAtlasFullTextSearchRetriever {
    /// Searches `search_field` of `collection` with the Atlas Search index
    /// `search_index_name`, returning every match with its score.
    pub fn new(
        collection: Collection<BsonDocument>,
        search_index_name: impl Into<String>,
        search_field: impl Into<SearchPath>,
    ) -> Self {
        Self {
            collection,
            search_index_name: search_index_name.into(),
            search_field: search_field.into(),
            k: None,
            filter: None,
            include_scores: true,
            rerank_path: None,
            rerank_model: None,
            num_docs_to_rerank: None,
            auto_create_index: true,
            auto_index_timeout: Duration::from_secs(15),
            index_checked: Arc::new(OnceCell::new()),
        }
    }

    /// Returns at most `k` documents, `k`.
    #[must_use]
    pub fn with_k(mut self, k: usize) -> Self {
        self.k = Some(k);
        self
    }

    /// Keeps results matching this MQL expression, `filter`.
    #[must_use]
    pub fn with_filter(mut self, filter: BsonDocument) -> Self {
        self.filter = Some(filter);
        self
    }

    /// Whether to add `score`, `include_scores` (true by default).
    #[must_use]
    pub fn with_include_scores(mut self, include: bool) -> Self {
        self.include_scores = include;
        self
    }

    /// Reranks on these fields with `$rerank`, `rerank_path`, with an
    /// optional Voyage AI model and number of candidates.
    #[must_use]
    pub fn with_rerank(
        mut self,
        path: impl Into<SearchPath>,
        model: Option<String>,
        num_docs_to_rerank: Option<usize>,
    ) -> Self {
        self.rerank_path = Some(path.into());
        self.rerank_model = model;
        self.num_docs_to_rerank = num_docs_to_rerank;
        self
    }

    /// Whether to create the index when it is missing, and how long to wait
    /// for it, `auto_create_index` and `auto_index_timeout`.
    #[must_use]
    pub fn with_auto_create_index(mut self, create: bool, timeout: Duration) -> Self {
        self.auto_create_index = create;
        self.auto_index_timeout = timeout;
        self
    }

    /// The pipeline of a search for `query`.
    pub fn pipeline(&self, query: &str) -> Vec<BsonDocument> {
        let k = self.k;
        let n_to_rerank = self.num_docs_to_rerank.or(k).unwrap_or(1000);
        let text_limit = if self.rerank_path.is_some() { Some(n_to_rerank) } else { k };
        let mut pipeline = text_search_stage(
            query,
            &self.search_field,
            &self.search_index_name,
            text_limit,
            self.filter.as_ref(),
            self.include_scores,
        );
        if let Some(path) = &self.rerank_path {
            pipeline.extend(rerank_stage(query, path, n_to_rerank, self.rerank_model.as_deref()));
            if let Some(k) = k.filter(|k| n_to_rerank > *k) {
                pipeline.push(doc! {"$limit": int(k)});
            }
        }
        pipeline
    }
}

#[async_trait]
impl Retriever for MongoDBAtlasFullTextSearchRetriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        if self.auto_create_index {
            self.index_checked
                .get_or_try_init(|| async {
                    if !index_exists(&self.collection, &self.search_index_name).await? {
                        create_fulltext_search_index(
                            &self.collection,
                            &self.search_index_name,
                            self.search_field.first(),
                            Some(self.auto_index_timeout),
                        )
                        .await?;
                    }
                    Ok::<(), Error>(())
                })
                .await?;
        }
        run(&self.collection, self.pipeline(query), self.search_field.first()).await
    }
}

/// Vector and full-text search fused by reciprocal rank,
/// `MongoDBAtlasHybridSearchRetriever`, over a vector store as in Python:
/// the store's collection, embeddings, vector index, text field and
/// embedding field. As in Python, the full-text index is created on first
/// use when it does not exist.
#[derive(Clone)]
pub struct MongoDBAtlasHybridSearchRetriever {
    vectorstore: MongoDBAtlasVectorSearch,
    search_index_name: String,
    k: usize,
    oversampling_factor: usize,
    pre_filter: Option<BsonDocument>,
    post_filter: Option<Vec<BsonDocument>>,
    vector_penalty: f64,
    fulltext_penalty: f64,
    vector_weight: f64,
    fulltext_weight: f64,
    show_embeddings: bool,
    rerank_path: Option<SearchPath>,
    rerank_model: Option<String>,
    num_docs_to_rerank: Option<usize>,
    auto_create_index: bool,
    auto_index_timeout: Duration,
    index_checked: Arc<OnceCell<()>>,
}

impl fmt::Debug for MongoDBAtlasHybridSearchRetriever {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MongoDBAtlasHybridSearchRetriever")
            .field("search_index_name", &self.search_index_name)
            .field("vector_index_name", &self.vectorstore.index_name())
            .field("k", &self.k)
            .finish_non_exhaustive()
    }
}

impl MongoDBAtlasHybridSearchRetriever {
    /// Hybrid search of `vectorstore`'s collection with the Atlas Search
    /// index `search_index_name`; Python's defaults (`k` 4, oversampling
    /// 10, penalties 60, weights 1).
    pub fn new(
        vectorstore: MongoDBAtlasVectorSearch,
        search_index_name: impl Into<String>,
    ) -> Self {
        Self {
            vectorstore,
            search_index_name: search_index_name.into(),
            k: 4,
            oversampling_factor: 10,
            pre_filter: None,
            post_filter: None,
            vector_penalty: 60.0,
            fulltext_penalty: 60.0,
            vector_weight: 1.0,
            fulltext_weight: 1.0,
            show_embeddings: false,
            rerank_path: None,
            rerank_model: None,
            num_docs_to_rerank: None,
            auto_create_index: true,
            auto_index_timeout: Duration::from_secs(15),
            index_checked: Arc::new(OnceCell::new()),
        }
    }

    /// The vector store searched, `vectorstore`.
    pub fn vectorstore(&self) -> &MongoDBAtlasVectorSearch {
        &self.vectorstore
    }

    /// The collection searched, Python's `collection` property.
    pub fn collection(&self) -> &Collection<BsonDocument> {
        self.vectorstore.collection()
    }

    /// Returns `k` documents, `k`.
    #[must_use]
    pub fn with_k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }

    /// Candidates per step are `k` times this, `oversampling_factor`.
    #[must_use]
    pub fn with_oversampling_factor(mut self, factor: usize) -> Self {
        self.oversampling_factor = factor;
        self
    }

    /// An MQL expression both searches apply, `pre_filter`.
    #[must_use]
    pub fn with_pre_filter(mut self, filter: BsonDocument) -> Self {
        self.pre_filter = Some(filter);
        self
    }

    /// Stages appended to the pipeline, `post_filter`.
    #[must_use]
    pub fn with_post_filter(mut self, stages: Vec<BsonDocument>) -> Self {
        self.post_filter = Some(stages);
        self
    }

    /// The penalties of the vector and full-text ranks, `vector_penalty`
    /// and `fulltext_penalty`.
    #[must_use]
    pub fn with_penalties(mut self, vector: f64, fulltext: f64) -> Self {
        self.vector_penalty = vector;
        self.fulltext_penalty = fulltext;
        self
    }

    /// The weights of the vector and full-text scores, `vector_weight` and
    /// `fulltext_weight`.
    #[must_use]
    pub fn with_weights(mut self, vector: f64, fulltext: f64) -> Self {
        self.vector_weight = vector;
        self.fulltext_weight = fulltext;
        self
    }

    /// Whether to keep the embeddings in the metadata, `show_embeddings`.
    #[must_use]
    pub fn with_show_embeddings(mut self, show: bool) -> Self {
        self.show_embeddings = show;
        self
    }

    /// Reranks on these fields with `$rerank`, `rerank_path`, with an
    /// optional Voyage AI model and number of candidates.
    #[must_use]
    pub fn with_rerank(
        mut self,
        path: impl Into<SearchPath>,
        model: Option<String>,
        num_docs_to_rerank: Option<usize>,
    ) -> Self {
        self.rerank_path = Some(path.into());
        self.rerank_model = model;
        self.num_docs_to_rerank = num_docs_to_rerank;
        self
    }

    /// Whether to create the full-text index when it is missing, and how
    /// long to wait for it, `auto_create_index` and `auto_index_timeout`.
    #[must_use]
    pub fn with_auto_create_index(mut self, create: bool, timeout: Duration) -> Self {
        self.auto_create_index = create;
        self.auto_index_timeout = timeout;
        self
    }

    /// The pipeline of a search for `query`, whose embedding is
    /// `query_vector`. With an auto-embedding store the vector search sends
    /// the text instead (`query_vector` is ignored) and nothing is
    /// projected away.
    pub fn pipeline(&self, query: &str, query_vector: &[f32]) -> Vec<BsonDocument> {
        let k = self.k;
        let auto_model = self.vectorstore.auto_embedding_model();
        let mut pipeline = Vec::new();
        let vector_stage = match auto_model {
            Some(model) => autoembedding_vector_search_stage(
                query,
                self.vectorstore.text_key(),
                self.vectorstore.index_name(),
                model,
                k,
                self.pre_filter.as_ref(),
                self.oversampling_factor,
            ),
            None => vector_search_stage(
                query_vector,
                self.vectorstore.embedding_key(),
                self.vectorstore.index_name(),
                k,
                self.pre_filter.as_ref(),
                self.oversampling_factor,
            ),
        };
        let mut vector_pipeline = vec![vector_stage];
        vector_pipeline.extend(reciprocal_rank_stage(
            "vector_score",
            self.vector_penalty,
            self.vector_weight,
        ));
        combine_pipelines(&mut pipeline, vector_pipeline, self.collection().name());
        let mut text_pipeline = text_search_stage(
            query,
            &SearchPath::Field(self.vectorstore.text_key().to_owned()),
            &self.search_index_name,
            Some(k),
            self.pre_filter.as_ref(),
            true,
        );
        text_pipeline.extend(reciprocal_rank_stage(
            "fulltext_score",
            self.fulltext_penalty,
            self.fulltext_weight,
        ));
        combine_pipelines(&mut pipeline, text_pipeline, self.collection().name());
        let n_to_rerank = self.num_docs_to_rerank.unwrap_or(k);
        let limit = if self.rerank_path.is_some() { n_to_rerank } else { k };
        pipeline.extend(final_hybrid_stage(&["vector_score", "fulltext_score"], limit));
        if !self.show_embeddings && auto_model.is_none() {
            pipeline.push(doc! {"$project": {self.vectorstore.embedding_key(): 0_i32}});
        }
        if let Some(path) = &self.rerank_path {
            pipeline.extend(rerank_stage(query, path, n_to_rerank, self.rerank_model.as_deref()));
            if n_to_rerank > k {
                pipeline.push(doc! {"$limit": int(k)});
            }
        }
        if let Some(stages) = &self.post_filter {
            pipeline.extend(stages.iter().cloned());
        }
        pipeline
    }
}

#[async_trait]
impl Retriever for MongoDBAtlasHybridSearchRetriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        if self.auto_create_index {
            self.index_checked
                .get_or_try_init(|| async {
                    if !index_exists(self.collection(), &self.search_index_name).await? {
                        create_fulltext_search_index(
                            self.collection(),
                            &self.search_index_name,
                            self.vectorstore.text_key(),
                            Some(self.auto_index_timeout),
                        )
                        .await?;
                    }
                    Ok::<(), Error>(())
                })
                .await?;
        }
        // `prepare_query_for_vector_search`: no embedding for auto-embedding.
        let vector = match self.vectorstore.auto_embedding_model() {
            Some(_) => Vec::new(),
            None => self.vectorstore.embeddings().embed_query(query).await?,
        };
        run(self.collection(), self.pipeline(query, &vector), self.vectorstore.text_key()).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_python_s_stages() {
        let stages = text_search_stage("q", &"text".into(), "idx", Some(3), None, true);
        assert_eq!(stages.len(), 3);
        assert_eq!(
            stages[0],
            doc! {"$search": {"index": "idx", "text": {"query": "q", "path": "text"}}}
        );
        let rrf = reciprocal_rank_stage("vector_score", 60.0, 1.0);
        assert_eq!(
            rrf[2],
            doc! {"$addFields": {
                "docs.vector_score": {"$multiply": [1.0, {"$divide": [1.0, {"$add": ["$rank", 60.0, 1_i32]}]}]},
                "docs.rank": "$rank", "_id": "$docs._id",
            }}
        );
        let mut pipeline = Vec::new();
        combine_pipelines(&mut pipeline, vec![doc! {"$a": 1}], "c");
        combine_pipelines(&mut pipeline, vec![doc! {"$b": 1}], "c");
        assert_eq!(pipeline[1], doc! {"$unionWith": {"coll": "c", "pipeline": [{"$b": 1}]}});
        assert_eq!(isoformat(1_577_836_800_500), "2020-01-01T00:00:00.500000");
    }

    fn collection() -> Collection<BsonDocument> {
        let options = mongodb::options::ClientOptions::builder()
            .hosts(vec![mongodb::options::ServerAddress::Tcp {
                host: "127.0.0.1".into(),
                port: Some(1),
            }])
            .build();
        mongodb::Client::with_options(options).unwrap().database("db").collection("docs")
    }

    #[tokio::test]
    async fn hybrid_search_sends_text_to_auto_embedding_indexes() {
        let store = MongoDBAtlasVectorSearch::with_auto_embeddings(
            collection(),
            crate::AutoEmbeddings::new("voyage-3.5"),
        );
        let retriever = MongoDBAtlasHybridSearchRetriever::new(store, "search")
            .with_pre_filter(doc! {"lang": "en"});
        let pipeline = retriever.pipeline("q", &[]);
        assert_eq!(
            pipeline[0],
            doc! {"$vectorSearch": {
                "index": "default",
                "path": "text",
                "query": {"text": "q"},
                "numCandidates": 40_i64,
                "limit": 4_i64,
                "model": "voyage-3.5",
                "filter": {"lang": "en"},
            }}
        );
        assert!(!pipeline.iter().any(|stage| stage.contains_key("$project")));

        let plain = MongoDBAtlasVectorSearch::new(
            collection(),
            Arc::new(langchain_core::testing::HashEmbeddings::new(2)),
        );
        let pipeline =
            MongoDBAtlasHybridSearchRetriever::new(plain, "search").pipeline("q", &[1.0, 0.0]);
        assert_eq!(pipeline.last(), Some(&doc! {"$project": {"embedding": 0_i32}}));
    }

    #[test]
    fn results_become_documents_like_python() {
        let id = mongodb::bson::oid::ObjectId::new();
        let doc = to_document(doc! {"_id": id, "text": "t", "score": 1.5, "lang": "en"}, "text")
            .unwrap_or_else(|_| Document::new(""));
        assert_eq!(doc.page_content, "t");
        assert_eq!(doc.metadata["_id"], Value::String(id.to_hex()));
        assert_eq!(doc.metadata["score"], serde_json::json!(1.5));
    }
}

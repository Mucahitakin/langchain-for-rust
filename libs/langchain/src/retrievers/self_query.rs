//! Letting a model write the metadata filter of a vector search.

use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::retrievers::{SearchType, VectorStoreRetriever};
use langchain_core::structured_query::{SelfQueryVectorStore, StructuredQuery};
use langchain_core::{ChatModel, Document, Result, Retriever, VectorStore};

use crate::query_constructor::{
    AttributeInfo, QueryConstructor, QueryConstructorOptions, load_query_constructor_runnable,
};

/// Asks a chat model to turn the question into a search string and a
/// metadata filter, then searches a vector store with that filter applied in
/// the store's own filter language. Python's `SelfQueryRetriever`.
///
/// The store translates the filter through [`SelfQueryVectorStore`], which
/// the vector stores of this workspace implement with the same translators
/// as Python (and [`InMemoryVectorStore`](langchain_core::InMemoryVectorStore)
/// by evaluating the filter itself). Searches return 4 documents by default
/// (Python's `search_kwargs` default `k`); a limit the model sets replaces
/// `k`.
#[derive(Clone)]
pub struct SelfQueryRetriever {
    store: Arc<dyn SelfQueryVectorStore>,
    query_constructor: QueryConstructor,
    search_type: SearchType,
    k: usize,
    use_original_query: bool,
}

impl SelfQueryRetriever {
    /// Searches `store` with what `query_constructor` writes.
    pub fn new(query_constructor: QueryConstructor, store: Arc<dyn SelfQueryVectorStore>) -> Self {
        Self {
            store,
            query_constructor,
            search_type: SearchType::Similarity,
            k: 4,
            use_original_query: false,
        }
    }

    /// Builds the query constructor for `store`: its prompt describes the
    /// documents and their metadata, and allows only the comparators and
    /// operators the store's translator accepts unless `options` sets them.
    /// Python's `SelfQueryRetriever.from_llm`; `options.enable_limit` is
    /// Python's `enable_limit`.
    pub fn from_llm(
        model: Arc<dyn ChatModel>,
        store: Arc<dyn SelfQueryVectorStore>,
        document_contents: &str,
        metadata_field_info: &[AttributeInfo],
        options: QueryConstructorOptions,
    ) -> Result<Self> {
        let mut options = options;
        if options.allowed_comparators.is_none() {
            options.allowed_comparators = store.allowed_comparators().map(<[_]>::to_vec);
        }
        if options.allowed_operators.is_none() {
            options.allowed_operators = store.allowed_operators().map(<[_]>::to_vec);
        }
        let constructor = load_query_constructor_runnable(
            model,
            document_contents,
            metadata_field_info,
            &options,
        )?;
        Ok(Self::new(constructor, store))
    }

    /// Searches by similarity (the default), with a score threshold, or by
    /// maximal marginal relevance. Python's `search_type` and the matching
    /// `search_kwargs`.
    #[must_use]
    pub fn with_search_type(mut self, search_type: SearchType) -> Self {
        self.search_type = search_type;
        self
    }

    /// Returns `k` documents unless the model sets a limit. Python's
    /// `search_kwargs["k"]`.
    #[must_use]
    pub fn with_k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }

    /// Searches for the question as asked instead of the model's search
    /// string. Python's `use_original_query`.
    #[must_use]
    pub fn with_original_query(mut self, use_original_query: bool) -> Self {
        self.use_original_query = use_original_query;
        self
    }

    /// The query constructor.
    pub fn query_constructor(&self) -> &QueryConstructor {
        &self.query_constructor
    }

    /// Searches with an already structured query. Python's `_prepare_query`
    /// followed by `_get_docs_with_query`.
    pub async fn retrieve_structured(
        &self,
        query: &str,
        structured_query: &StructuredQuery,
    ) -> Result<Vec<Document>> {
        let store: Arc<dyn VectorStore> = match &structured_query.filter {
            Some(filter) => self.store.clone().with_structured_filter(filter)?,
            None => self.store.clone(),
        };
        let search = if self.use_original_query { query } else { structured_query.query.as_str() };
        let k = structured_query.limit.unwrap_or(self.k);
        VectorStoreRetriever::new(store)
            .with_k(k)
            .with_search_type(self.search_type)
            .retrieve(search)
            .await
    }
}

#[async_trait]
impl Retriever for SelfQueryRetriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        let structured_query = self.query_constructor.invoke(query).await?;
        tracing::info!(?structured_query, "Generated Query");
        self.retrieve_structured(query, &structured_query).await
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::structured_query::{Comparator, Operator};
    use langchain_core::testing::{FakeChatModel, HashEmbeddings};
    use langchain_core::{AiMessage, InMemoryVectorStore};
    use serde_json::json;

    use super::*;

    async fn store() -> Arc<InMemoryVectorStore> {
        let store = Arc::new(InMemoryVectorStore::new(Arc::new(HashEmbeddings::new(32))));
        let docs = vec![
            Document::new("a movie about dinosaurs")
                .with_metadata("year", 1993)
                .with_metadata("genre", "science fiction"),
            Document::new("a movie about toys")
                .with_metadata("year", 1995)
                .with_metadata("genre", "animated"),
            Document::new("a movie about dreams")
                .with_metadata("year", 2010)
                .with_metadata("genre", "thriller"),
        ];
        store.add_documents(docs).await.unwrap();
        store
    }

    #[tokio::test]
    async fn filters_with_what_the_model_writes() {
        let reply = "```json\n{\"query\": \"movie\", \"filter\": \"and(gt(\\\"year\\\", 1994), ne(\\\"genre\\\", \\\"thriller\\\"))\"}\n```";
        let model = Arc::new(FakeChatModel::new([Ok(AiMessage::new(reply))]));
        let info = [
            AttributeInfo::new("year", "The year", "integer"),
            AttributeInfo::new("genre", "The genre", "string"),
        ];
        let retriever = SelfQueryRetriever::from_llm(
            model.clone(),
            store().await,
            "Brief summary of a movie",
            &info,
            QueryConstructorOptions::default(),
        )
        .unwrap();
        let found = retriever.retrieve("animated movies after 1994").await.unwrap();
        let texts: Vec<_> = found.iter().map(|d| d.page_content.as_str()).collect();
        assert_eq!(texts, ["a movie about toys"]);
        let sent = model.requests()[0].messages[0].text();
        assert!(sent.ends_with("User Query:\nanimated movies after 1994\n\nStructured Request:\n"));
        assert!(sent.contains("\"year\": {\n        \"description\": \"The year\""));
    }

    #[tokio::test]
    async fn limit_and_no_filter() {
        let reply = "{\"query\": \"movie\", \"filter\": \"NO_FILTER\", \"limit\": 2}";
        let model = Arc::new(FakeChatModel::new([Ok(AiMessage::new(reply))]));
        let retriever = SelfQueryRetriever::from_llm(
            model,
            store().await,
            "movies",
            &[],
            QueryConstructorOptions { enable_limit: true, ..Default::default() },
        )
        .unwrap();
        assert_eq!(retriever.retrieve("two movies").await.unwrap().len(), 2);

        let structured = StructuredQuery::new(
            "x",
            Some(
                langchain_core::structured_query::Operation::new(
                    Operator::Or,
                    vec![
                        langchain_core::structured_query::Comparison::new(
                            Comparator::Eq,
                            "year",
                            json!(1993),
                        )
                        .into(),
                        langchain_core::structured_query::Comparison::new(
                            Comparator::Eq,
                            "year",
                            json!(2010),
                        )
                        .into(),
                    ],
                )
                .into(),
            ),
            None,
        );
        let found = retriever.retrieve_structured("x", &structured).await.unwrap();
        assert_eq!(found.len(), 2);
        assert!(found.iter().all(|d| d.metadata["year"] != json!(1995)));
    }
}

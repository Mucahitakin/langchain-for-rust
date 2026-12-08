//! Compressors for
//! [`ContextualCompressionRetriever`](langchain_core::ContextualCompressionRetriever)
//! that need a chat model or embeddings. Python's
//! `langchain.retrievers.document_compressors` and
//! `langchain_community.document_transformers.EmbeddingsRedundantFilter`.

use std::sync::Arc;

use async_trait::async_trait;
use futures::future::try_join_all;
use langchain_core::output_parsers::{BaseOutputParser, BooleanOutputParser};
use langchain_core::{
    ChatModel, ChatRequest, Document, DocumentCompressor, Embeddings, Error, Message, Result,
};

pub use super::listwise_rerank::{LISTWISE_RERANK_SYSTEM_TEMPLATE, LLMListwiseRerank};
use crate::query_constructor::py_format;

/// Changes a list of documents without a query. Python's
/// `BaseDocumentTransformer`.
#[async_trait]
pub trait DocumentTransformer: Send + Sync {
    /// Transforms the documents.
    async fn transform_documents(&self, documents: Vec<Document>) -> Result<Vec<Document>>;
}

#[cfg(feature = "text-splitters")]
#[async_trait]
impl<T: langchain_text_splitters::TextSplitter> DocumentTransformer for T {
    async fn transform_documents(&self, documents: Vec<Document>) -> Result<Vec<Document>> {
        langchain_text_splitters::TextSplitter::transform_documents(self, &documents)
    }
}

/// Python's `prompt_template` of `LLMChainExtractor`, after formatting
/// `no_output_str`; variables `question` and `context`.
pub const EXTRACT_PROMPT: &str = "Given the following question and context, extract any part of the context *AS IS* that is relevant to answer the question. If none of the context is relevant return NO_OUTPUT.

Remember, *DO NOT* edit the extracted parts of the context.

> Question: {question}
> Context:
>>>
{context}
>>>
Extracted relevant parts:";

/// Python's `prompt_template` of `LLMChainFilter`; variables `question` and
/// `context`.
pub const FILTER_PROMPT: &str = "Given the following question and context, return YES if the context is relevant to the question and NO if it isn't.

> Question: {question}
> Context:
>>>
{context}
>>>
> Relevant (YES / NO):";

async fn ask(model: &dyn ChatModel, template: &str, query: &str, doc: &Document) -> Result<String> {
    let prompt = py_format(template, &[("question", query), ("context", &doc.page_content)])?;
    let reply = model.generate(&ChatRequest::new(vec![Message::human(prompt)])).await?;
    Ok(reply.text())
}

fn check_prompt(template: &str) -> Result<()> {
    py_format(template, &[("question", ""), ("context", "")]).map(drop)
}

/// Keeps only the parts of each document a chat model extracts as relevant.
/// Python's `LLMChainExtractor`.
///
/// Each document is sent with the question (concurrently, as Python's
/// async path does); the trimmed reply replaces its text, and documents
/// whose reply is empty or `NO_OUTPUT` are dropped (Python's
/// `NoOutputParser`). The metadata is kept; the id is not.
#[derive(Clone)]
pub struct LLMChainExtractor {
    model: Arc<dyn ChatModel>,
    template: String,
    no_output_str: String,
}

impl LLMChainExtractor {
    /// Uses [`EXTRACT_PROMPT`]. Python's `from_llm`.
    pub fn from_llm(model: Arc<dyn ChatModel>) -> Self {
        Self { model, template: EXTRACT_PROMPT.into(), no_output_str: "NO_OUTPUT".into() }
    }

    /// Replaces the prompt, a Python format string with `question` and
    /// `context`. As in Python, a custom prompt's reply is used as is
    /// (Python's `StrOutputParser`), only empty replies drop the document.
    pub fn with_prompt(mut self, template: impl Into<String>) -> Result<Self> {
        let template = template.into();
        check_prompt(&template)?;
        self.template = template;
        self.no_output_str.clear();
        Ok(self)
    }
}

#[async_trait]
impl DocumentCompressor for LLMChainExtractor {
    async fn compress(&self, documents: Vec<Document>, query: &str) -> Result<Vec<Document>> {
        let replies = try_join_all(
            documents.iter().map(|doc| ask(self.model.as_ref(), &self.template, query, doc)),
        )
        .await?;
        Ok(documents
            .into_iter()
            .zip(replies)
            .filter_map(|(doc, reply)| {
                let text = if self.no_output_str.is_empty() {
                    reply
                } else {
                    let cleaned = reply.trim();
                    if cleaned == self.no_output_str { String::new() } else { cleaned.to_owned() }
                };
                (!text.is_empty()).then_some(Document {
                    id: None,
                    page_content: text,
                    metadata: doc.metadata,
                })
            })
            .collect())
    }
}

/// Drops documents a chat model judges irrelevant to the question. Python's
/// `LLMChainFilter`.
///
/// Each document is sent with the question, concurrently; the reply is read
/// with [`BooleanOutputParser`] (`YES` / `NO`), and a reply it cannot read
/// fails the whole call, as in Python.
#[derive(Clone)]
pub struct LLMChainFilter {
    model: Arc<dyn ChatModel>,
    template: String,
    parser: BooleanOutputParser,
}

impl LLMChainFilter {
    /// Uses [`FILTER_PROMPT`]. Python's `from_llm`.
    pub fn from_llm(model: Arc<dyn ChatModel>) -> Self {
        Self { model, template: FILTER_PROMPT.into(), parser: BooleanOutputParser::new() }
    }

    /// Replaces the prompt, a Python format string with `question` and
    /// `context`; replies are still read as yes or no.
    pub fn with_prompt(mut self, template: impl Into<String>) -> Result<Self> {
        let template = template.into();
        check_prompt(&template)?;
        self.template = template;
        Ok(self)
    }
}

#[async_trait]
impl DocumentCompressor for LLMChainFilter {
    async fn compress(&self, documents: Vec<Document>, query: &str) -> Result<Vec<Document>> {
        let replies = try_join_all(
            documents.iter().map(|doc| ask(self.model.as_ref(), &self.template, query, doc)),
        )
        .await?;
        let mut kept = Vec::new();
        for (doc, reply) in documents.into_iter().zip(replies) {
            if self.parser.parse(&reply)? {
                kept.push(doc);
            }
        }
        Ok(kept)
    }
}

/// Cosine similarity as `langchain_community.utils.math.cosine_similarity`
/// computes it: NaN and infinities become 0.
fn cosine(a: &[f32], b: &[f32]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(Error::InvalidInput(format!(
            "Number of columns in X and Y must be the same. X has shape (1, {}) and Y has shape (1, {}).",
            a.len(),
            b.len()
        )));
    }
    let (mut dot, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        dot += x * y;
        aa += x * x;
        bb += y * y;
    }
    let similarity = dot / (aa.sqrt() * bb.sqrt());
    Ok(if similarity.is_finite() { similarity } else { 0.0 })
}

/// Indices ordered like numpy's `np.argsort(values)[::-1]` for short
/// arrays: by value descending, equal values by index descending.
fn argsort_descending(values: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    order.reverse();
    order
}

/// Keeps the documents whose embedding is most similar to the query's.
/// Python's `EmbeddingsFilter`.
///
/// With `k` (20 by default) the `k` most similar are kept, most similar
/// first; with a threshold only those scoring above it (strictly). Python
/// also records the score in the document's `state`, which documents here
/// do not have.
#[derive(Clone)]
pub struct EmbeddingsFilter {
    embeddings: Arc<dyn Embeddings>,
    k: Option<usize>,
    similarity_threshold: Option<f64>,
}

impl EmbeddingsFilter {
    /// Keeps the 20 most similar documents.
    pub fn new(embeddings: Arc<dyn Embeddings>) -> Self {
        Self { embeddings, k: Some(20), similarity_threshold: None }
    }

    /// Sets `k` and the threshold. One of them must be set, as Python
    /// requires.
    pub fn with_limits(
        mut self,
        k: Option<usize>,
        similarity_threshold: Option<f64>,
    ) -> Result<Self> {
        if k.is_none() && similarity_threshold.is_none() {
            return Err(Error::InvalidInput(
                "Must specify one of `k` or `similarity_threshold`.".into(),
            ));
        }
        self.k = k;
        self.similarity_threshold = similarity_threshold;
        Ok(self)
    }
}

#[async_trait]
impl DocumentCompressor for EmbeddingsFilter {
    async fn compress(&self, documents: Vec<Document>, query: &str) -> Result<Vec<Document>> {
        let texts: Vec<String> = documents.iter().map(|d| d.page_content.clone()).collect();
        let vectors = self.embeddings.embed_documents(&texts).await?;
        let query_vector = self.embeddings.embed_query(query).await?;
        let similarity =
            vectors.iter().map(|v| cosine(&query_vector, v)).collect::<Result<Vec<f64>>>()?;
        let mut included: Vec<usize> = (0..similarity.len()).collect();
        if let Some(k) = self.k {
            included = argsort_descending(&similarity);
            included.truncate(k);
        }
        if let Some(threshold) = self.similarity_threshold {
            included.retain(|&i| similarity[i] > threshold);
        }
        let mut slots: Vec<Option<Document>> = documents.into_iter().map(Some).collect();
        Ok(included.into_iter().filter_map(|i| slots.get_mut(i).and_then(Option::take)).collect())
    }
}

/// Drops documents whose embedding nearly equals another's. Python's
/// `EmbeddingsRedundantFilter` (threshold 0.95).
///
/// Pairs above the threshold are visited from the most similar; of each
/// pair still complete, the earlier document is dropped, as in Python. The
/// rest keep their order.
#[derive(Clone)]
pub struct EmbeddingsRedundantFilter {
    embeddings: Arc<dyn Embeddings>,
    similarity_threshold: f64,
}

impl EmbeddingsRedundantFilter {
    /// Drops documents more than 0.95 similar to another.
    pub fn new(embeddings: Arc<dyn Embeddings>) -> Self {
        Self { embeddings, similarity_threshold: 0.95 }
    }

    /// Sets the threshold.
    #[must_use]
    pub fn with_similarity_threshold(mut self, threshold: f64) -> Self {
        self.similarity_threshold = threshold;
        self
    }
}

/// Python's `_filter_similar_embeddings`.
fn filter_similar_embeddings(vectors: &[Vec<f32>], threshold: f64) -> Result<Vec<usize>> {
    let n = vectors.len();
    // np.tril(..., k=-1): only pairs below the diagonal keep their value.
    let mut pairs = Vec::new();
    let mut values = Vec::new();
    for i in 0..n {
        for j in 0..n {
            let value = if j < i { cosine(&vectors[i], &vectors[j])? } else { 0.0 };
            if value > threshold {
                pairs.push((i, j));
                values.push(value);
            }
        }
    }
    let mut included = vec![true; n];
    for index in argsort_descending(&values) {
        let (first, second) = pairs[index];
        if included[first] && included[second] {
            included[second] = false;
        }
    }
    Ok((0..n).filter(|&i| included[i]).collect())
}

#[async_trait]
impl DocumentTransformer for EmbeddingsRedundantFilter {
    async fn transform_documents(&self, documents: Vec<Document>) -> Result<Vec<Document>> {
        let texts: Vec<String> = documents.iter().map(|d| d.page_content.clone()).collect();
        let vectors = self.embeddings.embed_documents(&texts).await?;
        let keep = filter_similar_embeddings(&vectors, self.similarity_threshold)?;
        let mut slots: Vec<Option<Document>> = documents.into_iter().map(Some).collect();
        Ok(keep.into_iter().filter_map(|i| slots.get_mut(i).and_then(Option::take)).collect())
    }
}

#[async_trait]
impl DocumentCompressor for EmbeddingsRedundantFilter {
    async fn compress(&self, documents: Vec<Document>, _query: &str) -> Result<Vec<Document>> {
        self.transform_documents(documents).await
    }
}

/// A step of a [`DocumentCompressorPipeline`].
#[derive(Clone)]
pub enum PipelineStep {
    /// A compressor, given the query.
    Compressor(Arc<dyn DocumentCompressor>),
    /// A transformer, such as a text splitter.
    Transformer(Arc<dyn DocumentTransformer>),
}

/// Runs compressors and transformers in sequence. Python's
/// `DocumentCompressorPipeline`.
#[derive(Clone)]
pub struct DocumentCompressorPipeline {
    steps: Vec<PipelineStep>,
}

impl DocumentCompressorPipeline {
    /// Runs `steps` in order. Python's `transformers`.
    pub fn new(steps: Vec<PipelineStep>) -> Self {
        Self { steps }
    }
}

#[async_trait]
impl DocumentCompressor for DocumentCompressorPipeline {
    async fn compress(&self, documents: Vec<Document>, query: &str) -> Result<Vec<Document>> {
        let mut documents = documents;
        for step in &self.steps {
            documents = match step {
                PipelineStep::Compressor(compressor) => {
                    compressor.compress(documents, query).await?
                }
                PipelineStep::Transformer(transformer) => {
                    transformer.transform_documents(documents).await?
                }
            };
        }
        Ok(documents)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::AiMessage;
    use langchain_core::testing::FakeChatModel;

    use super::*;

    /// Embeds by counting the letters a, b and c.
    struct Letters;

    #[async_trait]
    impl Embeddings for Letters {
        async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
            Ok(texts
                .iter()
                .map(|t| ['a', 'b', 'c'].iter().map(|c| t.matches(*c).count() as f32).collect())
                .collect())
        }
    }

    fn texts(docs: &[Document]) -> Vec<&str> {
        docs.iter().map(|d| d.page_content.as_str()).collect()
    }

    #[tokio::test]
    async fn extractor_keeps_extracted_text() {
        let model = Arc::new(FakeChatModel::new([
            Ok(AiMessage::new("  relevant part ")),
            Ok(AiMessage::new("NO_OUTPUT")),
        ]));
        let extractor = LLMChainExtractor::from_llm(model.clone());
        let docs = vec![
            Document::new("one").with_metadata("n", 1),
            Document::new("two").with_metadata("n", 2),
        ];
        let out = extractor.compress(docs, "q?").await.unwrap();
        assert_eq!(out, vec![Document::new("relevant part").with_metadata("n", 1)]);
        let sent = model.requests()[0].messages[0].text();
        assert!(sent.contains("return NO_OUTPUT.\n\nRemember"));
        assert!(sent.contains("> Question: q?\n> Context:\n>>>\n"));
    }

    #[tokio::test]
    async fn filter_reads_yes_and_no() {
        let model =
            Arc::new(FakeChatModel::new([Ok(AiMessage::new("YES")), Ok(AiMessage::new("no"))]));
        let filter = LLMChainFilter::from_llm(model);
        let out = filter.compress(vec![Document::new("a"), Document::new("b")], "q").await.unwrap();
        assert_eq!(texts(&out), ["a"]);
        let model = Arc::new(FakeChatModel::new([Ok(AiMessage::new("maybe"))]));
        assert!(
            LLMChainFilter::from_llm(model).compress(vec![Document::new("a")], "q").await.is_err()
        );
    }

    #[tokio::test]
    async fn embeddings_filter_orders_and_thresholds() {
        let docs = vec![Document::new("bbb"), Document::new("aab"), Document::new("aaa")];
        let filter = EmbeddingsFilter::new(Arc::new(Letters)).with_limits(Some(2), None).unwrap();
        assert_eq!(texts(&filter.compress(docs.clone(), "a").await.unwrap()), ["aaa", "aab"]);
        let filter = EmbeddingsFilter::new(Arc::new(Letters)).with_limits(None, Some(0.5)).unwrap();
        assert_eq!(texts(&filter.compress(docs, "a").await.unwrap()), ["aab", "aaa"]);
        assert!(EmbeddingsFilter::new(Arc::new(Letters)).with_limits(None, None).is_err());
    }

    #[tokio::test]
    async fn redundant_filter_drops_the_earlier_duplicate() {
        let filter = EmbeddingsRedundantFilter::new(Arc::new(Letters));
        let docs = vec![Document::new("aab"), Document::new("ccc"), Document::new("baa")];
        let out = filter.transform_documents(docs).await.unwrap();
        assert_eq!(texts(&out), ["ccc", "baa"]);
        let pipeline = DocumentCompressorPipeline::new(vec![
            PipelineStep::Transformer(Arc::new(filter)),
            PipelineStep::Compressor(Arc::new(
                EmbeddingsFilter::new(Arc::new(Letters)).with_limits(Some(1), None).unwrap(),
            )),
        ]);
        let docs = vec![Document::new("aab"), Document::new("ccc"), Document::new("baa")];
        assert_eq!(texts(&pipeline.compress(docs, "c").await.unwrap()), ["ccc"]);
    }
}

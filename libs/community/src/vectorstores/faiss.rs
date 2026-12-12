//! LangChain's `FAISS` vector store with flat (exact) indexes, reading and
//! writing the files of Python's `save_local`: `{index_name}.faiss` (the
//! FAISS index, as `faiss.write_index` writes `IndexFlatL2` and
//! `IndexFlatIP`) and `{index_name}.pkl` (a pickle of the
//! `InMemoryDocstore` and the `index_to_docstore_id` dictionary).
//!
//! Search is FAISS's exact search: squared L2 distances (lower is closer)
//! or inner products (higher is closer) for
//! [`DistanceStrategy::MaxInnerProduct`]. With a filter, `fetch_k`
//! candidates are searched and the first `k` that pass are kept.
//!
//! Not supported: other FAISS index types (IVF, HNSW, PQ, ID maps), whose
//! files are refused with their four-character code, and pickles holding
//! objects other than the docstore, documents and plain values. Reading a
//! pickle runs no code: only these classes are rebuilt, which is why
//! Python's `allow_dangerous_deserialization` has no counterpart here.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, PoisonError, RwLock};

use async_trait::async_trait;
use langchain_core::vectorstores::{
    Filter, ScoredDocument, ScoredVector, VectorCandidates, VectorStore,
};
use langchain_core::{Document, Embeddings, Error, Result};
use serde_json::{Map, Value};

/// `DistanceStrategy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DistanceStrategy {
    /// `EUCLIDEAN_DISTANCE` (`IndexFlatL2`).
    #[default]
    EuclideanDistance,
    /// `MAX_INNER_PRODUCT` (`IndexFlatIP`).
    MaxInnerProduct,
    /// `COSINE`: an `IndexFlatL2` whose relevance is `1 - distance`.
    Cosine,
}

/// FAISS's `METRIC_INNER_PRODUCT` and `METRIC_L2`.
const METRIC_IP: i32 = 0;
const METRIC_L2: i32 = 1;

struct Index {
    dimension: Option<usize>,
    metric: i32,
    vectors: Vec<Vec<f32>>,
    /// `index_to_docstore_id`, by position.
    ids: Vec<String>,
    docstore: HashMap<String, Document>,
}

/// LangChain's `FAISS` with a flat index.
pub struct FaissVectorStore {
    embeddings: Arc<dyn Embeddings>,
    index: RwLock<Index>,
    strategy: DistanceStrategy,
    normalize_l2: bool,
    fetch_k: usize,
}

impl std::fmt::Debug for FaissVectorStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FaissVectorStore")
            .field("strategy", &self.strategy)
            .field("normalize_l2", &self.normalize_l2)
            .finish_non_exhaustive()
    }
}

/// `faiss.normalize_L2` of one vector.
fn normalize(vector: &mut [f32]) {
    let norm = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in vector {
            *x /= norm;
        }
    }
}

impl FaissVectorStore {
    /// An empty store (`FAISS.from_texts` with no texts makes the index on
    /// the first add). `normalize_l2` is `normalize_L2`.
    pub fn new(
        embeddings: Arc<dyn Embeddings>,
        strategy: DistanceStrategy,
        normalize_l2: bool,
    ) -> Self {
        if strategy != DistanceStrategy::EuclideanDistance && normalize_l2 {
            tracing::warn!("Normalizing L2 is not applicable for metric type: {strategy:?}");
        }
        let metric =
            if strategy == DistanceStrategy::MaxInnerProduct { METRIC_IP } else { METRIC_L2 };
        Self {
            embeddings,
            index: RwLock::new(Index {
                dimension: None,
                metric,
                vectors: Vec::new(),
                ids: Vec::new(),
                docstore: HashMap::new(),
            }),
            strategy,
            normalize_l2,
            fetch_k: 20,
        }
    }

    /// `fetch_k` of filtered searches (default 20).
    #[must_use]
    pub fn with_fetch_k(mut self, fetch_k: usize) -> Self {
        self.fetch_k = fetch_k;
        self
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, Index> {
        self.index.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, Index> {
        self.index.write().unwrap_or_else(PoisonError::into_inner)
    }

    /// The number of vectors (`index.ntotal`).
    pub fn len(&self) -> usize {
        self.read().vectors.len()
    }

    /// Whether the index is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// `__add`: documents with their embeddings.
    pub fn add_embeddings(
        &self,
        documents: Vec<Document>,
        mut vectors: Vec<Vec<f32>>,
    ) -> Result<Vec<String>> {
        if documents.len() != vectors.len() {
            return Err(Error::InvalidInput(
                "the number of embeddings must match the number of documents".into(),
            ));
        }
        let ids: Vec<String> = documents
            .iter()
            .map(|d| {
                d.id.clone().filter(|i| !i.is_empty()).unwrap_or_else(langchain_core::utils::uuid4)
            })
            .collect();
        let mut index = self.write();
        let overlapping: Vec<&String> =
            ids.iter().filter(|id| index.docstore.contains_key(*id)).collect();
        if !overlapping.is_empty() {
            let listed: Vec<String> = overlapping.iter().map(|i| format!("'{i}'")).collect();
            return Err(Error::InvalidInput(format!(
                "Tried to add ids that already exist: {{{}}}",
                listed.join(", ")
            )));
        }
        for vector in &mut vectors {
            match index.dimension {
                None => index.dimension = Some(vector.len()),
                Some(d) if d != vector.len() => {
                    return Err(Error::InvalidInput(format!(
                        "the embedding has {} dimensions; the index has {d}",
                        vector.len()
                    )));
                }
                Some(_) => {}
            }
            if self.normalize_l2 {
                normalize(vector);
            }
        }
        for ((mut document, vector), id) in documents.into_iter().zip(vectors).zip(&ids) {
            document.id = Some(id.clone());
            index.docstore.insert(id.clone(), document);
            index.ids.push(id.clone());
            index.vectors.push(vector);
        }
        Ok(ids)
    }

    /// `similarity_search_with_score_by_vector`: the raw FAISS scores.
    pub fn search_with_vectors(
        &self,
        embedding: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredVector>> {
        let mut query = embedding.to_vec();
        if self.normalize_l2 {
            normalize(&mut query);
        }
        let index = self.read();
        if let Some(d) = index.dimension
            && d != query.len()
        {
            return Err(Error::InvalidInput(format!(
                "the query has {} dimensions; the index has {d}",
                query.len()
            )));
        }
        let ip = index.metric == METRIC_IP;
        let mut scored: Vec<(f32, usize)> = index
            .vectors
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let score = if ip {
                    v.iter().zip(&query).map(|(a, b)| a * b).sum()
                } else {
                    v.iter().zip(&query).map(|(a, b)| (a - b) * (a - b)).sum()
                };
                (score, i)
            })
            .collect();
        scored.sort_by(|a, b| {
            let order = if ip { b.0.total_cmp(&a.0) } else { a.0.total_cmp(&b.0) };
            order.then(a.1.cmp(&b.1))
        });
        let searched = if filter.is_some() { self.fetch_k } else { k };
        let mut out = Vec::new();
        for (score, i) in scored.into_iter().take(searched) {
            let id = &index.ids[i];
            let document = index.docstore.get(id).ok_or_else(|| {
                Error::InvalidInput(format!("Could not find document for id {id}, got {id}"))
            })?;
            if filter.is_some_and(|f| !f(document)) {
                continue;
            }
            out.push(ScoredVector {
                document: document.clone(),
                score,
                vector: index.vectors[i].clone(),
            });
        }
        out.truncate(k);
        Ok(out)
    }

    /// `save_local(folder_path, index_name)`.
    pub fn save_local(&self, folder: impl AsRef<Path>, index_name: &str) -> Result<()> {
        let folder = folder.as_ref();
        std::fs::create_dir_all(folder)
            .map_err(|e| Error::InvalidInput(format!("cannot create {}: {e}", folder.display())))?;
        let index = self.read();
        let faiss = write_flat_index(&index);
        let pickle = pickle::dump_docstore(&index.ids, &index.docstore);
        let write = |name: String, data: Vec<u8>| {
            let path = folder.join(name);
            std::fs::write(&path, data)
                .map_err(|e| Error::InvalidInput(format!("cannot write {}: {e}", path.display())))
        };
        write(format!("{index_name}.faiss"), faiss)?;
        write(format!("{index_name}.pkl"), pickle)
    }

    /// `load_local(folder_path, embeddings, index_name)`.
    pub fn load_local(
        folder: impl AsRef<Path>,
        embeddings: Arc<dyn Embeddings>,
        index_name: &str,
        strategy: DistanceStrategy,
        normalize_l2: bool,
    ) -> Result<Self> {
        let folder = folder.as_ref();
        let read = |name: String| {
            let path = folder.join(name);
            std::fs::read(&path)
                .map_err(|e| Error::InvalidInput(format!("cannot read {}: {e}", path.display())))
        };
        let (dimension, metric, vectors) = read_flat_index(&read(format!("{index_name}.faiss"))?)?;
        let (docstore, positions) = pickle::load_docstore(&read(format!("{index_name}.pkl"))?)?;
        let mut ids = vec![String::new(); vectors.len()];
        for (position, id) in positions {
            if let Some(slot) = ids.get_mut(position) {
                *slot = id;
            }
        }
        let store = Self::new(embeddings, strategy, normalize_l2);
        {
            let mut index = store.write();
            index.dimension = (dimension > 0 || !vectors.is_empty()).then_some(dimension);
            index.metric = metric;
            index.vectors = vectors;
            index.ids = ids;
            index.docstore = docstore;
        }
        Ok(store)
    }
}

/// `faiss.write_index` of an `IndexFlatL2` / `IndexFlatIP`.
fn write_flat_index(index: &Index) -> Vec<u8> {
    let d = index.dimension.unwrap_or(0);
    let mut out = Vec::new();
    out.extend_from_slice(if index.metric == METRIC_IP { b"IxFI" } else { b"IxF2" });
    out.extend_from_slice(&i32::try_from(d).unwrap_or(i32::MAX).to_le_bytes());
    out.extend_from_slice(&(index.vectors.len() as i64).to_le_bytes());
    out.extend_from_slice(&(1i64 << 20).to_le_bytes());
    out.extend_from_slice(&(1i64 << 20).to_le_bytes());
    out.push(1);
    out.extend_from_slice(&index.metric.to_le_bytes());
    let floats = index.vectors.len() * d;
    out.extend_from_slice(&(floats as u64).to_le_bytes());
    for vector in &index.vectors {
        for x in vector {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
    out
}

/// The dimension, metric and vectors of a flat FAISS index file.
fn read_flat_index(data: &[u8]) -> Result<(usize, i32, Vec<Vec<f32>>)> {
    let bad = |what: &str| Error::Parse(format!("invalid FAISS index file: {what}"));
    let mut at = 0usize;
    let mut take = |n: usize| -> Result<&[u8]> {
        let slice = data.get(at..at + n).ok_or_else(|| bad("truncated"))?;
        at += n;
        Ok(slice)
    };
    let fourcc = take(4)?.to_vec();
    let metric_from_code = match &fourcc[..] {
        b"IxF2" => Some(METRIC_L2),
        b"IxFI" => Some(METRIC_IP),
        b"IxFl" => None,
        other => {
            return Err(Error::Parse(format!(
                "the FAISS index type {:?} is not supported; only flat indexes (IndexFlatL2, \
                 IndexFlatIP) are",
                String::from_utf8_lossy(other)
            )));
        }
    };
    let int = |b: &[u8]| i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let long = |b: &[u8]| i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
    let d = int(take(4)?);
    let ntotal = long(take(8)?);
    take(16)?;
    take(1)?;
    let metric = int(take(4)?);
    if metric > 1 {
        take(4)?;
    }
    let metric = metric_from_code.unwrap_or(metric);
    let floats = long(take(8)?);
    let d = usize::try_from(d).map_err(|_| bad("negative dimension"))?;
    let ntotal = usize::try_from(ntotal).map_err(|_| bad("negative count"))?;
    let floats = usize::try_from(floats).map_err(|_| bad("negative size"))?;
    if floats != d.saturating_mul(ntotal) {
        return Err(bad("the vector data does not match the dimension and count"));
    }
    let raw = take(floats.saturating_mul(4))?;
    let values: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    let vectors = if d == 0 { Vec::new() } else { values.chunks(d).map(<[f32]>::to_vec).collect() };
    Ok((d, metric, vectors))
}

#[async_trait]
impl VectorStore for FaissVectorStore {
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let texts: Vec<String> = documents.iter().map(|d| d.page_content.clone()).collect();
        let vectors = self.embeddings.embed_documents(&texts).await?;
        self.add_embeddings(documents, vectors)
    }

    async fn delete(&self, ids: &[String]) -> Result<()> {
        if ids.is_empty() {
            return Err(Error::InvalidInput("No ids provided to delete.".into()));
        }
        let mut index = self.write();
        let missing: Vec<&String> = ids.iter().filter(|id| !index.ids.contains(id)).collect();
        if !missing.is_empty() {
            let listed: Vec<String> = missing.iter().map(|i| format!("'{i}'")).collect();
            return Err(Error::InvalidInput(format!(
                "Some specified ids do not exist in the current store. Ids not found: {{{}}}",
                listed.join(", ")
            )));
        }
        let index = &mut *index;
        let mut kept_ids = Vec::new();
        let mut kept_vectors = Vec::new();
        for (id, vector) in index.ids.drain(..).zip(index.vectors.drain(..)) {
            if ids.contains(&id) {
                index.docstore.remove(&id);
            } else {
                kept_ids.push(id);
                kept_vectors.push(vector);
            }
        }
        index.ids = kept_ids;
        index.vectors = kept_vectors;
        Ok(())
    }

    async fn get_by_ids(&self, ids: &[String]) -> Result<Vec<Document>> {
        let index = self.read();
        Ok(ids.iter().filter_map(|id| index.docstore.get(id).cloned()).collect())
    }

    async fn similarity_search_by_vector(
        &self,
        embedding: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        Ok(self
            .search_with_vectors(embedding, k, filter)?
            .into_iter()
            .map(|h| ScoredDocument { document: h.document, score: h.score })
            .collect())
    }

    /// `_select_relevance_score_fn`.
    fn relevance_score(&self, score: f32) -> f32 {
        match self.strategy {
            DistanceStrategy::MaxInnerProduct => {
                if score > 0.0 {
                    1.0 - score
                } else {
                    -score
                }
            }
            DistanceStrategy::EuclideanDistance => 1.0 - score / 2f32.sqrt(),
            DistanceStrategy::Cosine => 1.0 - score,
        }
    }

    async fn similarity_search(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let vector = self.embeddings.embed_query(query).await?;
        self.similarity_search_by_vector(&vector, k, filter).await
    }

    async fn similarity_search_with_vectors(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<VectorCandidates> {
        let query_vector = self.embeddings.embed_query(query).await?;
        let hits = self.search_with_vectors(&query_vector, k, filter)?;
        Ok(VectorCandidates { query_vector, hits })
    }
}

/// The pickle of `(InMemoryDocstore, index_to_docstore_id)`.
mod pickle {
    use super::{Document, Error, HashMap, Map, Result, Value};

    const DOCSTORE: (&str, &str) = ("langchain_community.docstore.in_memory", "InMemoryDocstore");
    const DOCUMENT: (&str, &str) = ("langchain_core.documents.base", "Document");

    fn text(out: &mut Vec<u8>, s: &str) {
        let bytes = s.as_bytes();
        if let Ok(n) = u8::try_from(bytes.len()) {
            out.push(0x8c); // SHORT_BINUNICODE
            out.push(n);
        } else {
            out.push(b'X'); // BINUNICODE
            out.extend_from_slice(&u32::try_from(bytes.len()).unwrap_or(u32::MAX).to_le_bytes());
        }
        out.extend_from_slice(bytes);
    }

    fn int(out: &mut Vec<u8>, n: i64) {
        if let Ok(n) = u8::try_from(n) {
            out.push(b'K');
            out.push(n);
        } else if let Ok(n) = u16::try_from(n) {
            out.push(b'M');
            out.extend_from_slice(&n.to_le_bytes());
        } else if let Ok(n) = i32::try_from(n) {
            out.push(b'J');
            out.extend_from_slice(&n.to_le_bytes());
        } else {
            out.push(0x8a); // LONG1
            out.push(8);
            out.extend_from_slice(&n.to_le_bytes());
        }
    }

    fn value(out: &mut Vec<u8>, v: &Value) {
        match v {
            Value::Null => out.push(b'N'),
            Value::Bool(true) => out.push(0x88),
            Value::Bool(false) => out.push(0x89),
            Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    int(out, i);
                } else {
                    out.push(b'G'); // BINFLOAT, big-endian
                    out.extend_from_slice(&n.as_f64().unwrap_or(0.0).to_be_bytes());
                }
            }
            Value::String(s) => text(out, s),
            Value::Array(items) => {
                out.push(b']');
                if !items.is_empty() {
                    out.push(b'(');
                    for item in items {
                        value(out, item);
                    }
                    out.push(b'e'); // APPENDS
                }
            }
            Value::Object(map) => match langchain_core::utils::python::non_finite_float(v) {
                Some(float) => {
                    out.push(b'G');
                    out.extend_from_slice(&float.to_be_bytes());
                }
                None => dict(out, map.iter()),
            },
        }
    }

    fn dict<'a>(out: &mut Vec<u8>, entries: impl Iterator<Item = (&'a String, &'a Value)>) {
        out.push(b'}');
        let mut entries = entries.peekable();
        if entries.peek().is_some() {
            out.push(b'(');
            for (k, v) in entries {
                text(out, k);
                value(out, v);
            }
            out.push(b'u'); // SETITEMS
        }
    }

    fn global(out: &mut Vec<u8>, (module, name): (&str, &str)) {
        text(out, module);
        text(out, name);
        out.push(0x93); // STACK_GLOBAL
    }

    fn document(out: &mut Vec<u8>, document: &Document) {
        global(out, DOCUMENT);
        out.push(b')'); // EMPTY_TUPLE
        out.push(0x81); // NEWOBJ
        out.push(b'}');
        out.push(b'(');
        text(out, "__dict__");
        out.push(b'}');
        out.push(b'(');
        text(out, "id");
        match &document.id {
            Some(id) => text(out, id),
            None => out.push(b'N'),
        }
        text(out, "metadata");
        value(out, &Value::Object(document.metadata.clone()));
        text(out, "page_content");
        text(out, &document.page_content);
        text(out, "type");
        text(out, "Document");
        out.push(b'u');
        text(out, "__pydantic_extra__");
        out.push(b'N');
        text(out, "__pydantic_fields_set__");
        out.push(0x8f); // EMPTY_SET
        out.push(b'(');
        if document.id.is_some() {
            text(out, "id");
        }
        text(out, "metadata");
        text(out, "page_content");
        out.push(0x90); // ADDITEMS
        text(out, "__pydantic_private__");
        out.push(b'N');
        out.push(b'u');
        out.push(b'b'); // BUILD
    }

    /// `pickle.dumps((docstore, index_to_docstore_id))`, protocol 4.
    pub(super) fn dump_docstore(ids: &[String], docstore: &HashMap<String, Document>) -> Vec<u8> {
        let mut out = vec![0x80, 4]; // PROTO 4
        global(&mut out, DOCSTORE);
        out.push(b')');
        out.push(0x81);
        out.push(b'}');
        text(&mut out, "_dict");
        out.push(b'}');
        if !ids.is_empty() {
            out.push(b'(');
            for id in ids {
                if let Some(doc) = docstore.get(id) {
                    text(&mut out, id);
                    document(&mut out, doc);
                }
            }
            out.push(b'u');
        }
        out.push(b's'); // SETITEM
        out.push(b'b'); // BUILD
        out.push(b'}');
        if !ids.is_empty() {
            out.push(b'(');
            for (i, id) in ids.iter().enumerate() {
                int(&mut out, i64::try_from(i).unwrap_or(i64::MAX));
                text(&mut out, id);
            }
            out.push(b'u');
        }
        out.push(0x86); // TUPLE2
        out.push(b'.'); // STOP
        out
    }

    /// A value of the unpickler's stack.
    #[derive(Debug, Clone)]
    enum Py {
        None,
        Bool(bool),
        Int(i64),
        Float(f64),
        Str(String),
        Bytes,
        List(Vec<Py>),
        Tuple(Vec<Py>),
        Set(Vec<Py>),
        Dict(Vec<(Py, Py)>),
        Global(String, String),
        Object { class: (String, String), state: Box<Py> },
        Mark,
    }

    fn to_json(py: &Py) -> Result<Value> {
        Ok(match py {
            Py::None => Value::Null,
            Py::Bool(b) => Value::Bool(*b),
            Py::Int(i) => Value::from(*i),
            Py::Float(f) => langchain_core::utils::python::float_value(*f),
            Py::Str(s) => Value::String(s.clone()),
            Py::List(items) | Py::Tuple(items) | Py::Set(items) => {
                Value::Array(items.iter().map(to_json).collect::<Result<_>>()?)
            }
            Py::Dict(entries) => {
                let mut map = Map::new();
                for (k, v) in entries {
                    let key = match k {
                        Py::Str(s) => s.clone(),
                        Py::Int(i) => i.to_string(),
                        other => return Err(unsupported(&format!("a dictionary key {other:?}"))),
                    };
                    map.insert(key, to_json(v)?);
                }
                Value::Object(map)
            }
            other => return Err(unsupported(&format!("the value {other:?}"))),
        })
    }

    fn unsupported(what: &str) -> Error {
        Error::Parse(format!("the FAISS docstore pickle holds {what}, which is not supported"))
    }

    fn get<'a>(entries: &'a [(Py, Py)], key: &str) -> Option<&'a Py> {
        entries.iter().find(|(k, _)| matches!(k, Py::Str(s) if s == key)).map(|(_, v)| v)
    }

    fn to_document(py: &Py) -> Result<Document> {
        let Py::Object { class, state } = py else {
            return Err(unsupported("a docstore entry that is not a Document"));
        };
        if class.1 != "Document" {
            return Err(unsupported(&format!("an object of class {}.{}", class.0, class.1)));
        }
        let fields = match &**state {
            // pydantic v2: `{"__dict__": {...}, ...}`; v1: `{"__dict__": ..., "__fields_set__": ...}`.
            Py::Dict(entries) => match get(entries, "__dict__") {
                Some(Py::Dict(fields)) => fields.clone(),
                _ => entries.clone(),
            },
            Py::Tuple(items) => match items.first() {
                Some(Py::Dict(fields)) => fields.clone(),
                _ => return Err(unsupported("a Document state that is not a dictionary")),
            },
            _ => return Err(unsupported("a Document state that is not a dictionary")),
        };
        let page_content = match get(&fields, "page_content") {
            Some(Py::Str(s)) => s.clone(),
            _ => String::new(),
        };
        let metadata = match get(&fields, "metadata").map(to_json).transpose()? {
            Some(Value::Object(map)) => map,
            _ => Map::new(),
        };
        let id = match get(&fields, "id") {
            Some(Py::Str(s)) => Some(s.clone()),
            _ => None,
        };
        Ok(Document { id, page_content, metadata })
    }

    /// The docstore's documents and `index_to_docstore_id` of
    /// `pickle.loads(data)`.
    #[allow(clippy::type_complexity)]
    pub(super) fn load_docstore(
        data: &[u8],
    ) -> Result<(HashMap<String, Document>, Vec<(usize, String)>)> {
        let root = unpickle(data)?;
        let Py::Tuple(items) = root else {
            return Err(unsupported("a value that is not a (docstore, ids) tuple"));
        };
        let [docstore, ids] = items.as_slice() else {
            return Err(unsupported("a tuple that is not (docstore, ids)"));
        };
        let Py::Object { class, state } = docstore else {
            return Err(unsupported("a docstore that is not an object"));
        };
        if class.1 != "InMemoryDocstore" {
            return Err(unsupported(&format!("a docstore of class {}.{}", class.0, class.1)));
        }
        let entries = match &**state {
            Py::Dict(entries) => match get(entries, "_dict") {
                Some(Py::Dict(entries)) => entries.clone(),
                _ => return Err(unsupported("a docstore without _dict")),
            },
            _ => return Err(unsupported("a docstore state that is not a dictionary")),
        };
        let mut documents = HashMap::new();
        for (key, doc) in &entries {
            let Py::Str(key) = key else {
                return Err(unsupported("a docstore key that is not text"));
            };
            documents.insert(key.clone(), to_document(doc)?);
        }
        let Py::Dict(ids) = ids else {
            return Err(unsupported("index_to_docstore_id that is not a dictionary"));
        };
        let mut positions = Vec::new();
        for (k, v) in ids {
            match (k, v) {
                (Py::Int(i), Py::Str(id)) => {
                    let i = usize::try_from(*i).map_err(|_| unsupported("a negative position"))?;
                    positions.push((i, id.clone()));
                }
                _ => return Err(unsupported("an index_to_docstore_id entry")),
            }
        }
        Ok((documents, positions))
    }

    /// A pickle machine for plain values, globals, `NEWOBJ`/`REDUCE` and
    /// `BUILD`, with no code run.
    fn unpickle(data: &[u8]) -> Result<Py> {
        let bad = |what: &str| Error::Parse(format!("invalid pickle: {what}"));
        let mut stack: Vec<Py> = Vec::new();
        let mut memo: HashMap<u32, Py> = HashMap::new();
        let mut at = 0usize;
        let take = |at: &mut usize, n: usize| -> Result<&[u8]> {
            let slice = data.get(*at..*at + n).ok_or_else(|| bad("truncated"))?;
            *at += n;
            Ok(slice)
        };
        let pop_mark = |stack: &mut Vec<Py>| -> Result<Vec<Py>> {
            let mark =
                stack.iter().rposition(|p| matches!(p, Py::Mark)).ok_or_else(|| bad("no mark"))?;
            let items = stack.split_off(mark + 1);
            stack.pop();
            Ok(items)
        };
        let utf8 = |bytes: &[u8]| {
            String::from_utf8(bytes.to_vec()).map_err(|_| bad("text that is not UTF-8"))
        };
        loop {
            let op = *take(&mut at, 1)?.first().ok_or_else(|| bad("truncated"))?;
            match op {
                0x80 => {
                    take(&mut at, 1)?;
                }
                0x95 => {
                    take(&mut at, 8)?;
                }
                b'.' => return stack.pop().ok_or_else(|| bad("empty stack")),
                b'N' => stack.push(Py::None),
                0x88 => stack.push(Py::Bool(true)),
                0x89 => stack.push(Py::Bool(false)),
                b'K' => stack.push(Py::Int(i64::from(take(&mut at, 1)?[0]))),
                b'M' => {
                    let b = take(&mut at, 2)?;
                    stack.push(Py::Int(i64::from(u16::from_le_bytes([b[0], b[1]]))));
                }
                b'J' => {
                    let b = take(&mut at, 4)?;
                    stack.push(Py::Int(i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))));
                }
                0x8a => {
                    let n = usize::from(take(&mut at, 1)?[0]);
                    let b = take(&mut at, n)?;
                    if n > 8 {
                        return Err(unsupported("an integer larger than 64 bits"));
                    }
                    let negative = b.last().is_some_and(|x| x & 0x80 != 0);
                    let mut bytes = [if negative { 0xff } else { 0 }; 8];
                    bytes[..n].copy_from_slice(b);
                    stack.push(Py::Int(i64::from_le_bytes(bytes)));
                }
                b'G' => {
                    let b = take(&mut at, 8)?;
                    let mut bytes = [0u8; 8];
                    bytes.copy_from_slice(b);
                    stack.push(Py::Float(f64::from_be_bytes(bytes)));
                }
                0x8c => {
                    let n = usize::from(take(&mut at, 1)?[0]);
                    stack.push(Py::Str(utf8(take(&mut at, n)?)?));
                }
                b'X' => {
                    let b = take(&mut at, 4)?;
                    let n = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
                    stack.push(Py::Str(utf8(take(&mut at, n)?)?));
                }
                0x8d => {
                    let b = take(&mut at, 8)?;
                    let n = usize::try_from(u64::from_le_bytes([
                        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                    ]))
                    .map_err(|_| bad("text too long"))?;
                    stack.push(Py::Str(utf8(take(&mut at, n)?)?));
                }
                b'C' => {
                    let n = usize::from(take(&mut at, 1)?[0]);
                    take(&mut at, n)?;
                    stack.push(Py::Bytes);
                }
                b'B' => {
                    let b = take(&mut at, 4)?;
                    let n = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
                    take(&mut at, n)?;
                    stack.push(Py::Bytes);
                }
                b']' => stack.push(Py::List(Vec::new())),
                b')' => stack.push(Py::Tuple(Vec::new())),
                b'}' => stack.push(Py::Dict(Vec::new())),
                0x8f => stack.push(Py::Set(Vec::new())),
                b'(' => stack.push(Py::Mark),
                b'a' => {
                    let item = stack.pop().ok_or_else(|| bad("empty stack"))?;
                    match stack.last_mut() {
                        Some(Py::List(list)) => list.push(item),
                        _ => return Err(bad("APPEND without a list")),
                    }
                }
                b'e' => {
                    let items = pop_mark(&mut stack)?;
                    match stack.last_mut() {
                        Some(Py::List(list)) => list.extend(items),
                        _ => return Err(bad("APPENDS without a list")),
                    }
                }
                0x90 => {
                    let items = pop_mark(&mut stack)?;
                    match stack.last_mut() {
                        Some(Py::Set(set)) => set.extend(items),
                        _ => return Err(bad("ADDITEMS without a set")),
                    }
                }
                0x91 => {
                    let items = pop_mark(&mut stack)?;
                    stack.push(Py::Set(items));
                }
                b's' => {
                    let v = stack.pop().ok_or_else(|| bad("empty stack"))?;
                    let k = stack.pop().ok_or_else(|| bad("empty stack"))?;
                    match stack.last_mut() {
                        Some(Py::Dict(d)) => d.push((k, v)),
                        _ => return Err(bad("SETITEM without a dictionary")),
                    }
                }
                b'u' => {
                    let items = pop_mark(&mut stack)?;
                    let Some(Py::Dict(d)) = stack.last_mut() else {
                        return Err(bad("SETITEMS without a dictionary"));
                    };
                    let mut items = items.into_iter();
                    while let (Some(k), Some(v)) = (items.next(), items.next()) {
                        d.push((k, v));
                    }
                }
                b't' => {
                    let items = pop_mark(&mut stack)?;
                    stack.push(Py::Tuple(items));
                }
                0x85..=0x87 => {
                    let n = usize::from(op - 0x84);
                    if stack.len() < n {
                        return Err(bad("empty stack"));
                    }
                    let items = stack.split_off(stack.len() - n);
                    stack.push(Py::Tuple(items));
                }
                0x93 => {
                    let name = stack.pop().ok_or_else(|| bad("empty stack"))?;
                    let module = stack.pop().ok_or_else(|| bad("empty stack"))?;
                    match (module, name) {
                        (Py::Str(m), Py::Str(n)) => stack.push(Py::Global(m, n)),
                        _ => return Err(bad("STACK_GLOBAL without names")),
                    }
                }
                b'c' => {
                    let line = |at: &mut usize| -> Result<String> {
                        let rest = data.get(*at..).ok_or_else(|| bad("truncated"))?;
                        let end = rest
                            .iter()
                            .position(|b| *b == b'\n')
                            .ok_or_else(|| bad("truncated"))?;
                        let s = utf8(&rest[..end])?;
                        *at += end + 1;
                        Ok(s)
                    };
                    let module = line(&mut at)?;
                    let name = line(&mut at)?;
                    stack.push(Py::Global(module, name));
                }
                0x81 | b'R' => {
                    // NEWOBJ (cls, args) or REDUCE (callable, args).
                    let _args = stack.pop().ok_or_else(|| bad("empty stack"))?;
                    let callable = stack.pop().ok_or_else(|| bad("empty stack"))?;
                    match callable {
                        Py::Global(m, n)
                            if (m.as_str(), n.as_str()) == DOCSTORE
                                || (m.as_str(), n.as_str()) == DOCUMENT
                                || n == "Document"
                                || n == "InMemoryDocstore" =>
                        {
                            stack.push(Py::Object { class: (m, n), state: Box::new(Py::None) });
                        }
                        Py::Global(m, n) => {
                            return Err(unsupported(&format!("a call of {m}.{n}")));
                        }
                        _ => return Err(bad("NEWOBJ without a class")),
                    }
                }
                b'b' => {
                    let state = stack.pop().ok_or_else(|| bad("empty stack"))?;
                    match stack.last_mut() {
                        Some(Py::Object { state: slot, .. }) => **slot = state,
                        _ => return Err(bad("BUILD without an object")),
                    }
                }
                0x94 => {
                    let top = stack.last().cloned().ok_or_else(|| bad("empty stack"))?;
                    let n = u32::try_from(memo.len()).unwrap_or(u32::MAX);
                    memo.insert(n, top);
                }
                b'q' => {
                    let n = u32::from(take(&mut at, 1)?[0]);
                    let top = stack.last().cloned().ok_or_else(|| bad("empty stack"))?;
                    memo.insert(n, top);
                }
                b'r' => {
                    let b = take(&mut at, 4)?;
                    let n = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    let top = stack.last().cloned().ok_or_else(|| bad("empty stack"))?;
                    memo.insert(n, top);
                }
                b'h' => {
                    let n = u32::from(take(&mut at, 1)?[0]);
                    stack.push(memo.get(&n).cloned().ok_or_else(|| bad("unknown memo"))?);
                }
                b'j' => {
                    let b = take(&mut at, 4)?;
                    let n = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    stack.push(memo.get(&n).cloned().ok_or_else(|| bad("unknown memo"))?);
                }
                other => return Err(unsupported(&format!("the pickle opcode 0x{other:02x}"))),
            }
        }
    }

    #[cfg(test)]
    mod tests {
        #![allow(clippy::unwrap_used)]

        use super::*;

        #[test]
        fn round_trips_documents() {
            let mut docstore = HashMap::new();
            let mut metadata = Map::new();
            metadata.insert("n".into(), Value::from(300_000_000_000i64));
            metadata.insert("f".into(), Value::from(1.5));
            metadata.insert("l".into(), serde_json::json!([1, "a", null, true]));
            let document = Document { id: Some("a".into()), page_content: "hi".into(), metadata };
            docstore.insert("a".to_owned(), document.clone());
            let data = dump_docstore(&["a".to_owned()], &docstore);
            let (loaded, positions) = load_docstore(&data).unwrap();
            assert_eq!(loaded["a"], document);
            assert_eq!(positions, vec![(0, "a".to_owned())]);
        }
    }
}

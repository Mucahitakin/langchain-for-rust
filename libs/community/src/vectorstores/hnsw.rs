//! An approximate nearest-neighbor index (HNSW) in process memory, with
//! optional persistence to a file.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, PoisonError, RwLock};

use async_trait::async_trait;
use langchain_core::vectorstores::{
    Filter, ScoredDocument, ScoredVector, VectorCandidates, VectorStore,
};
use langchain_core::{Document, Embeddings, Error, Result};
use serde::{Deserialize, Serialize};

const FORMAT: &str = "langchain-hnsw";
const VERSION: u32 = 1;
/// Levels above this are never drawn, which bounds the graph's height.
const MAX_LEVEL: usize = 16;

/// How distance between vectors is measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Distance {
    /// Cosine distance. Vectors are normalized when stored; the score is the
    /// cosine similarity.
    #[default]
    Cosine,
    /// Euclidean distance. The score is `1 / (1 + distance)`.
    L2,
    /// Negative dot product, for embeddings meant to be compared by inner
    /// product. The score is the dot product.
    InnerProduct,
}

/// Parameters of an [`HnswVectorStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HnswConfig {
    /// Links per node and level (twice as many on the bottom level). Higher
    /// values raise recall and memory use; 16 is typical. At least 2.
    pub m: usize,
    /// Candidate list size while inserting. Higher values build a better
    /// graph, more slowly. At least 1.
    pub ef_construction: usize,
    /// Candidate list size while searching, raised to `k` when smaller.
    /// Higher values raise recall and cost. At least 1.
    pub ef_search: usize,
    /// The distance measure.
    pub distance: Distance,
    /// Seed of the random levels, so that builds are reproducible.
    pub seed: u64,
}

impl Default for HnswConfig {
    fn default() -> Self {
        Self { m: 16, ef_construction: 200, ef_search: 64, distance: Distance::Cosine, seed: 42 }
    }
}

impl HnswConfig {
    fn validate(&self) -> Result<()> {
        if self.m < 2 || self.ef_construction == 0 || self.ef_search == 0 {
            return Err(Error::Config(
                "HNSW needs m of at least 2 and ef values of at least 1".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Node {
    /// The document, with its id set.
    document: Document,
    /// Normalized for cosine distance.
    vector: Vec<f32>,
    /// Neighbors on each level from 0 up to the node's level.
    links: Vec<Vec<u32>>,
    /// Deleted nodes stay in the graph as waypoints until compaction.
    deleted: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Graph {
    dimension: usize,
    nodes: Vec<Node>,
    entry: Option<u32>,
    next_id: u64,
}

/// The file layout, versioned.
#[derive(Serialize, Deserialize)]
struct Persisted {
    format: String,
    version: u32,
    config: HnswConfig,
    graph: Graph,
}

struct Index {
    config: HnswConfig,
    graph: Graph,
    /// Live documents by id.
    ids: HashMap<String, u32>,
    rng: fastrand::Rng,
    /// Distance evaluations, counted in tests to show searches are sublinear.
    #[cfg(test)]
    evaluations: std::sync::atomic::AtomicUsize,
}

/// A vector store backed by a Hierarchical Navigable Small World graph
/// (Malkov and Yashunin, 2016), implemented here without dependencies.
///
/// Searches are approximate: they visit a small part of the graph, so cost
/// grows roughly with the logarithm of the store size, and recall depends on
/// [`HnswConfig`]. With the defaults, recall@10 on random vectors is well
/// above 0.9.
///
/// - Adding a document whose id exists replaces it.
/// - Deleting marks nodes deleted; they keep guiding searches until more
///   than half of the graph is deleted, when the graph is rebuilt from the
///   live nodes (or on [`compact`](Self::compact)).
/// - Filters are applied after the search: the search fetches more
///   candidates until `k` documents pass, and falls back to an exact scan
///   when the filter is very selective.
/// - [`save`](Self::save) writes the whole store to a JSON file (atomically,
///   through a temporary file), and [`load`](Self::load) reads and checks it.
/// - Stored vectors are returned, so maximal marginal relevance works.
pub struct HnswVectorStore {
    embeddings: Arc<dyn Embeddings>,
    index: RwLock<Index>,
}

impl HnswVectorStore {
    /// Creates an empty store with the default [`HnswConfig`].
    pub fn new(embeddings: Arc<dyn Embeddings>) -> Self {
        let config = HnswConfig::default();
        Self { embeddings, index: RwLock::new(Index::new(config, Graph::default())) }
    }

    /// Creates an empty store. Fails if `config` is out of range.
    pub fn with_config(embeddings: Arc<dyn Embeddings>, config: HnswConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { embeddings, index: RwLock::new(Index::new(config, Graph::default())) })
    }

    /// The configuration.
    pub fn config(&self) -> HnswConfig {
        self.read().config
    }

    /// Changes `ef_search`, which can be tuned without rebuilding.
    pub fn set_ef_search(&self, ef_search: usize) {
        self.write().config.ef_search = ef_search.max(1);
    }

    /// Number of live documents.
    pub fn len(&self) -> usize {
        self.read().ids.len()
    }

    /// Whether the store has no live documents.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Stores documents with vectors computed elsewhere. Nothing is stored
    /// if any vector is invalid.
    pub fn add_vectors(
        &self,
        documents: Vec<Document>,
        mut vectors: Vec<Vec<f32>>,
    ) -> Result<Vec<String>> {
        if documents.len() != vectors.len() {
            return Err(Error::InvalidInput(format!(
                "got {} vectors for {} documents",
                vectors.len(),
                documents.len()
            )));
        }
        let mut index = self.write();
        let distance = index.config.distance;
        vectors.iter_mut().try_for_each(|v| prepare(v, distance))?;
        let Some(first) = vectors.first() else { return Ok(Vec::new()) };
        let dimension =
            if index.graph.nodes.is_empty() { first.len() } else { index.graph.dimension };
        if let Some(bad) = vectors.iter().find(|v| v.len() != dimension) {
            return Err(dimension_error(dimension, bad.len()));
        }
        index.graph.dimension = dimension;
        Ok(documents.into_iter().zip(vectors).map(|(d, v)| index.upsert(d, v)).collect())
    }

    /// The `k` documents closest to a vector computed elsewhere, best first.
    pub fn search_by_vector(
        &self,
        query: Vec<f32>,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let index = self.read();
        let hits = index.query(query, k, filter)?;
        let distance = index.config.distance;
        Ok(hits
            .into_iter()
            .map(|Candidate(d, node)| ScoredDocument {
                document: index.graph.nodes[node as usize].document.clone(),
                score: score(distance, d),
            })
            .collect())
    }

    /// Rebuilds the graph from the live documents, dropping deleted ones.
    pub fn compact(&self) {
        self.write().compact();
    }

    /// Writes the store to `path`, replacing the file atomically: the data
    /// goes to a temporary file in the same directory, which is synced and
    /// then renamed. Blocks while writing.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let bytes = {
            let index = self.read();
            let persisted = Persisted {
                format: FORMAT.into(),
                version: VERSION,
                config: index.config,
                graph: index.graph.clone(),
            };
            serde_json::to_vec(&persisted)
                .map_err(|e| Error::InvalidInput(format!("the index could not be encoded: {e}")))?
        };
        let parent = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent,
            _ => Path::new("."),
        };
        let name = path.file_name().map_or_else(|| "index".into(), |n| n.to_string_lossy());
        let temp = parent.join(format!(".{name}.tmp-{:016x}", fastrand::u64(..)));
        let written =
            OpenOptions::new().write(true).create_new(true).open(&temp).and_then(|mut file| {
                file.write_all(&bytes)?;
                file.sync_all()
            });
        if let Err(e) = written.and_then(|()| fs::rename(&temp, path)) {
            let _ = fs::remove_file(&temp);
            return Err(io_error("could not write the index", &e));
        }
        Ok(())
    }

    /// Reads a store written by [`save`](Self::save). Fails with
    /// [`Error::Parse`] if the file is not a valid index of a supported
    /// version. `embeddings` must be the model the index was built with.
    pub fn load(path: impl AsRef<Path>, embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        let bytes = fs::read(path).map_err(|e| io_error("could not read the index", &e))?;
        let persisted: Persisted = serde_json::from_slice(&bytes)
            .map_err(|e| Error::Parse(format!("the index file is not valid: {e}")))?;
        if persisted.format != FORMAT {
            return Err(Error::Parse("the file is not an HNSW index".into()));
        }
        if persisted.version != VERSION {
            return Err(Error::Parse(format!(
                "the index has format version {}, this build reads version {VERSION}",
                persisted.version
            )));
        }
        persisted.config.validate().map_err(|e| Error::Parse(e.to_string()))?;
        let ids = validate(&persisted.graph)?;
        let mut index = Index::new(persisted.config, persisted.graph);
        index.ids = ids;
        Ok(Self { embeddings, index: RwLock::new(index) })
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, Index> {
        self.index.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn write(&self) -> std::sync::RwLockWriteGuard<'_, Index> {
        self.index.write().unwrap_or_else(PoisonError::into_inner)
    }
}

#[async_trait]
impl VectorStore for HnswVectorStore {
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let texts: Vec<String> = documents.iter().map(|d| d.page_content.clone()).collect();
        let vectors = self.embeddings.embed_documents(&texts).await?;
        self.add_vectors(documents, vectors)
    }

    async fn delete(&self, ids: &[String]) -> Result<()> {
        let mut index = self.write();
        for id in ids {
            index.remove(id);
        }
        index.compact_if_sparse();
        Ok(())
    }

    async fn similarity_search(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let vector = self.embeddings.embed_query(query).await?;
        self.search_by_vector(vector, k, filter)
    }

    async fn similarity_search_with_vectors(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<VectorCandidates> {
        let query_vector = self.embeddings.embed_query(query).await?;
        let index = self.read();
        let hits = index.query(query_vector.clone(), k, filter)?;
        let distance = index.config.distance;
        let hits = hits
            .into_iter()
            .map(|Candidate(d, node)| {
                let node = &index.graph.nodes[node as usize];
                ScoredVector {
                    document: node.document.clone(),
                    score: score(distance, d),
                    vector: node.vector.clone(),
                }
            })
            .collect();
        Ok(VectorCandidates { query_vector, hits })
    }
}

/// A distance and a node, ordered by distance then node.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Candidate(f32, u32);

impl Eq for Candidate {}

impl PartialOrd for Candidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Candidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0).then(self.1.cmp(&other.1))
    }
}

impl Index {
    fn new(config: HnswConfig, graph: Graph) -> Self {
        let seed = config.seed ^ (graph.nodes.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        Self {
            config,
            graph,
            ids: HashMap::new(),
            rng: fastrand::Rng::with_seed(seed),
            #[cfg(test)]
            evaluations: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn distance(&self, a: &[f32], b: &[f32]) -> f32 {
        match self.config.distance {
            Distance::Cosine => 1.0 - dot(a, b),
            Distance::L2 => a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum(),
            Distance::InnerProduct => -dot(a, b),
        }
    }

    fn node_distance(&self, query: &[f32], node: u32) -> f32 {
        #[cfg(test)]
        self.evaluations.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.distance(query, &self.graph.nodes[node as usize].vector)
    }

    fn max_links(&self, level: usize) -> usize {
        if level == 0 { self.config.m * 2 } else { self.config.m }
    }

    fn random_level(&mut self) -> usize {
        let scale = 1.0 / (self.config.m as f64).ln();
        let uniform = self.rng.f64().max(f64::MIN_POSITIVE);
        ((-uniform.ln() * scale) as usize).min(MAX_LEVEL)
    }

    fn top_level(&self) -> usize {
        self.graph
            .entry
            .map_or(0, |entry| self.graph.nodes[entry as usize].links.len().saturating_sub(1))
    }

    fn upsert(&mut self, mut document: Document, vector: Vec<f32>) -> String {
        let id = match document.id.take() {
            Some(id) => id,
            None => self.fresh_id(),
        };
        self.remove(&id);
        document.id = Some(id.clone());
        let node = u32::try_from(self.graph.nodes.len()).unwrap_or(u32::MAX);
        let level = self.random_level();
        self.graph.nodes.push(Node {
            document,
            vector,
            links: vec![Vec::new(); level + 1],
            deleted: false,
        });
        self.ids.insert(id.clone(), node);
        self.link(node);
        id
    }

    fn fresh_id(&mut self) -> String {
        loop {
            let id = format!("doc-{}", self.graph.next_id);
            self.graph.next_id += 1;
            if !self.ids.contains_key(&id) {
                return id;
            }
        }
    }

    /// Connects a node that was just pushed into the graph.
    fn link(&mut self, node: u32) {
        let level = self.graph.nodes[node as usize].links.len() - 1;
        let Some(mut entry) = self.graph.entry else {
            self.graph.entry = Some(node);
            return;
        };
        let top = self.top_level();
        let query = self.graph.nodes[node as usize].vector.clone();
        for layer in (level + 1..=top).rev() {
            entry = self.greedy(&query, entry, layer);
        }
        let mut entries = vec![entry];
        for layer in (0..=level.min(top)).rev() {
            let found = self.search_layer(&query, &entries, self.config.ef_construction, layer);
            let neighbors = self.select(&found, self.config.m);
            self.graph.nodes[node as usize].links[layer] = neighbors.clone();
            for neighbor in neighbors {
                self.connect(neighbor, node, layer);
            }
            entries = found.iter().map(|c| c.1).collect();
        }
        if level > top {
            self.graph.entry = Some(node);
        }
    }

    /// Adds a link from `from` to `to`, pruning `from`'s links if full.
    fn connect(&mut self, from: u32, to: u32, layer: usize) {
        let limit = self.max_links(layer);
        let links = &mut self.graph.nodes[from as usize].links[layer];
        links.push(to);
        if links.len() <= limit {
            return;
        }
        let base = self.graph.nodes[from as usize].vector.clone();
        let mut candidates: Vec<Candidate> = self.graph.nodes[from as usize].links[layer]
            .iter()
            .map(|&other| Candidate(self.node_distance(&base, other), other))
            .collect();
        candidates.sort();
        let kept = self.select(&candidates, limit);
        self.graph.nodes[from as usize].links[layer] = kept;
    }

    /// The neighbor selection heuristic: a candidate is kept when it is
    /// closer to the base than to every kept one, which spreads links in all
    /// directions. Remaining slots are filled with the closest discarded
    /// candidates. `candidates` must be sorted, closest first.
    fn select(&self, candidates: &[Candidate], m: usize) -> Vec<u32> {
        let mut kept: Vec<u32> = Vec::with_capacity(m);
        let mut discarded = Vec::new();
        for &Candidate(distance, candidate) in candidates {
            if kept.len() >= m {
                break;
            }
            let vector = &self.graph.nodes[candidate as usize].vector;
            if kept.iter().all(|&other| self.node_distance(vector, other) > distance) {
                kept.push(candidate);
            } else {
                discarded.push(candidate);
            }
        }
        let missing = m.saturating_sub(kept.len());
        kept.extend(discarded.into_iter().take(missing));
        kept
    }

    /// Walks to the closest node on one level.
    fn greedy(&self, query: &[f32], mut current: u32, layer: usize) -> u32 {
        let mut best = self.node_distance(query, current);
        loop {
            let mut moved = false;
            for &neighbor in &self.graph.nodes[current as usize].links[layer] {
                let distance = self.node_distance(query, neighbor);
                if distance < best {
                    best = distance;
                    current = neighbor;
                    moved = true;
                }
            }
            if !moved {
                return current;
            }
        }
    }

    /// Best-first search on one level; returns up to `ef` nodes, closest
    /// first, deleted ones included.
    fn search_layer(
        &self,
        query: &[f32],
        entries: &[u32],
        ef: usize,
        layer: usize,
    ) -> Vec<Candidate> {
        let mut visited: HashSet<u32> = HashSet::with_capacity(ef * self.config.m * 2);
        let mut frontier = BinaryHeap::new();
        let mut found: BinaryHeap<Candidate> = BinaryHeap::new();
        for &entry in entries {
            if visited.insert(entry) {
                let candidate = Candidate(self.node_distance(query, entry), entry);
                frontier.push(Reverse(candidate));
                found.push(candidate);
            }
        }
        while found.len() > ef {
            found.pop();
        }
        while let Some(Reverse(nearest)) = frontier.pop() {
            if found.len() >= ef && found.peek().is_some_and(|worst| nearest.0 > worst.0) {
                break;
            }
            for &neighbor in &self.graph.nodes[nearest.1 as usize].links[layer] {
                if !visited.insert(neighbor) {
                    continue;
                }
                let candidate = Candidate(self.node_distance(query, neighbor), neighbor);
                if found.len() < ef || found.peek().is_some_and(|worst| candidate < *worst) {
                    frontier.push(Reverse(candidate));
                    found.push(candidate);
                    if found.len() > ef {
                        found.pop();
                    }
                }
            }
        }
        found.into_sorted_vec()
    }

    /// The `k` closest live nodes passing `filter`, closest first.
    fn query(
        &self,
        mut query: Vec<f32>,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<Candidate>> {
        prepare(&mut query, self.config.distance)?;
        let Some(mut entry) = self.graph.entry else { return Ok(Vec::new()) };
        if k == 0 || self.ids.is_empty() {
            return Ok(Vec::new());
        }
        if query.len() != self.graph.dimension {
            return Err(dimension_error(self.graph.dimension, query.len()));
        }
        let keep = |c: &Candidate| {
            let node = &self.graph.nodes[c.1 as usize];
            !node.deleted && filter.is_none_or(|f| f(&node.document))
        };
        for layer in (1..=self.top_level()).rev() {
            entry = self.greedy(&query, entry, layer);
        }
        let total = self.graph.nodes.len();
        // Fetch more candidates while deleted or filtered nodes crowd out
        // the results, then fall back to an exact scan.
        let mut ef = self.config.ef_search.max(k);
        while ef < total {
            let hits: Vec<Candidate> = self
                .search_layer(&query, &[entry], ef, 0)
                .into_iter()
                .filter(keep)
                .take(k)
                .collect();
            if hits.len() >= k.min(self.ids.len()) {
                return Ok(hits);
            }
            ef = ef.saturating_mul(4);
        }
        let mut all: Vec<Candidate> = (0..total)
            .map(|node| {
                let node = u32::try_from(node).unwrap_or(u32::MAX);
                Candidate(self.node_distance(&query, node), node)
            })
            .filter(keep)
            .collect();
        all.sort();
        all.truncate(k);
        Ok(all)
    }

    fn remove(&mut self, id: &str) {
        if let Some(node) = self.ids.remove(id) {
            self.graph.nodes[node as usize].deleted = true;
        }
    }

    fn compact_if_sparse(&mut self) {
        let deleted = self.graph.nodes.len() - self.ids.len();
        if deleted >= 32 && deleted > self.ids.len() {
            self.compact();
        }
    }

    fn compact(&mut self) {
        let old = std::mem::take(&mut self.graph);
        self.graph = Graph {
            dimension: old.dimension,
            nodes: Vec::new(),
            entry: None,
            next_id: old.next_id,
        };
        self.ids.clear();
        for node in old.nodes.into_iter().filter(|node| !node.deleted) {
            self.upsert(node.document, node.vector);
        }
    }
}

/// Checks a loaded graph so that searches cannot index out of bounds, and
/// returns the live ids.
fn validate(graph: &Graph) -> Result<HashMap<String, u32>> {
    let corrupt = |what: &str| Error::Parse(format!("the index file is corrupt: {what}"));
    let count = graph.nodes.len();
    if u32::try_from(count).is_err() {
        return Err(corrupt("too many nodes"));
    }
    match graph.entry {
        None if count > 0 => return Err(corrupt("no entry point")),
        Some(entry) if entry as usize >= count => return Err(corrupt("entry point out of range")),
        _ => {}
    }
    let mut ids = HashMap::new();
    for (index, node) in graph.nodes.iter().enumerate() {
        if node.vector.len() != graph.dimension || !node.vector.iter().all(|x| x.is_finite()) {
            return Err(corrupt("a vector has the wrong length or is not finite"));
        }
        if node.links.is_empty() || node.links.len() > MAX_LEVEL + 1 {
            return Err(corrupt("a node has no levels or too many"));
        }
        for (layer, links) in node.links.iter().enumerate() {
            let valid = links.iter().all(|&other| {
                graph.nodes.get(other as usize).is_some_and(|n| n.links.len() > layer)
            });
            if !valid {
                return Err(corrupt("a link points to a missing node"));
            }
        }
        if !node.deleted {
            let Some(id) = node.document.id.clone() else {
                return Err(corrupt("a document has no id"));
            };
            let index = u32::try_from(index).unwrap_or(u32::MAX);
            if ids.insert(id, index).is_some() {
                return Err(corrupt("two live documents share an id"));
            }
        }
    }
    Ok(ids)
}

/// Checks a vector and normalizes it for cosine distance.
fn prepare(vector: &mut [f32], distance: Distance) -> Result<()> {
    if vector.is_empty() || !vector.iter().all(|x| x.is_finite()) {
        return Err(Error::InvalidInput("vector is empty or not finite".into()));
    }
    if distance == Distance::Cosine {
        let norm = vector.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
        if norm > 0.0 {
            vector.iter_mut().for_each(|x| *x = (f64::from(*x) / norm) as f32);
        }
    }
    Ok(())
}

fn score(distance: Distance, d: f32) -> f32 {
    match distance {
        Distance::Cosine => 1.0 - d,
        Distance::L2 => 1.0 / (1.0 + d.max(0.0).sqrt()),
        Distance::InnerProduct => -d,
    }
}

/// Dot product with independent lanes so the compiler can vectorize it.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 8;
    let (a_lanes, a_rest) = a.as_chunks::<LANES>();
    let (b_lanes, b_rest) = b.as_chunks::<LANES>();
    let mut sums = [0.0f32; LANES];
    for (x, y) in a_lanes.iter().zip(b_lanes) {
        for i in 0..LANES {
            sums[i] += x[i] * y[i];
        }
    }
    let rest: f32 = a_rest.iter().zip(b_rest).map(|(x, y)| x * y).sum();
    sums.iter().sum::<f32>() + rest
}

fn dimension_error(expected: usize, got: usize) -> Error {
    Error::InvalidInput(format!("expected a vector of {expected} dimensions, got {got}"))
}

fn io_error(what: &str, error: &std::io::Error) -> Error {
    Error::Transport { message: format!("{what}: {}", error.kind()), retryable: false }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::time::Instant;

    use langchain_core::testing::HashEmbeddings;
    use serde_json::json;

    use super::*;

    fn random_vectors(rng: &mut fastrand::Rng, count: usize, dimension: usize) -> Vec<Vec<f32>> {
        (0..count).map(|_| (0..dimension).map(|_| rng.f32() * 2.0 - 1.0).collect()).collect()
    }

    fn store(distance: Distance) -> HnswVectorStore {
        let config = HnswConfig { distance, ef_construction: 100, ..HnswConfig::default() };
        HnswVectorStore::with_config(Arc::new(HashEmbeddings::new(32)), config).unwrap()
    }

    fn texts(hits: &[ScoredDocument]) -> Vec<&str> {
        hits.iter().map(|h| h.document.page_content.as_str()).collect()
    }

    /// Exact top 10 by scanning everything.
    fn brute_force(store: &HnswVectorStore, query: &[f32], k: usize) -> HashSet<String> {
        let index = store.read();
        let mut q = query.to_vec();
        prepare(&mut q, index.config.distance).unwrap();
        let mut all: Vec<Candidate> = (0..index.graph.nodes.len() as u32)
            .filter(|&n| !index.graph.nodes[n as usize].deleted)
            .map(|n| Candidate(index.node_distance(&q, n), n))
            .collect();
        all.sort();
        all.iter()
            .take(k)
            .map(|c| index.graph.nodes[c.1 as usize].document.page_content.clone())
            .collect()
    }

    #[test]
    fn recall_at_10_beats_0_9_against_brute_force() {
        let mut rng = fastrand::Rng::with_seed(1);
        // A modest graph and a small candidate list, so the search is far from exhaustive.
        let config =
            HnswConfig { m: 12, ef_construction: 64, ef_search: 40, ..HnswConfig::default() };
        let cases = [(Distance::Cosine, 2000), (Distance::L2, 500), (Distance::InnerProduct, 500)];
        for (distance, count) in cases {
            let store = HnswVectorStore::with_config(
                Arc::new(HashEmbeddings::new(4)),
                HnswConfig { distance, ..config },
            )
            .unwrap();
            let vectors = random_vectors(&mut rng, count, 24);
            let docs = (0..count).map(|i| Document::new(i.to_string())).collect();
            let built = Instant::now();
            store.add_vectors(docs, vectors).unwrap();
            let build_time = built.elapsed();
            let queries = random_vectors(&mut rng, 50, 24);
            let index = store.read();
            let before = index.evaluations.load(std::sync::atomic::Ordering::Relaxed);
            drop(index);
            let searched = Instant::now();
            let found: Vec<_> = queries
                .iter()
                .map(|q| store.search_by_vector(q.clone(), 10, None).unwrap())
                .collect();
            let search_time = searched.elapsed();
            let per_query = (store.read().evaluations.load(std::sync::atomic::Ordering::Relaxed)
                - before)
                / queries.len();
            let mut hits = 0;
            for (query, found) in queries.iter().zip(&found) {
                let exact = brute_force(&store, query, 10);
                hits += found.iter().filter(|h| exact.contains(&h.document.page_content)).count();
            }
            let recall = hits as f64 / (queries.len() * 10) as f64;
            eprintln!(
                "{distance:?} n={count}: recall@10 {recall:.3}, {per_query} distances per query, build {build_time:?}, 50 searches {search_time:?}"
            );
            assert!(recall > 0.9, "{distance:?} recall@10 was {recall}");
            if count == 2000 {
                assert!(per_query < count / 2, "a search computed {per_query} distances");
            }
        }
    }

    #[tokio::test]
    async fn upserts_deletes_filters_and_compacts() {
        let store = store(Distance::Cosine);
        let mut rng = fastrand::Rng::with_seed(3);
        let vectors = random_vectors(&mut rng, 200, 8);
        let docs = (0..200)
            .map(|i| {
                Document::new(format!("d{i}"))
                    .with_id(format!("{i}"))
                    .with_metadata("even", i % 2 == 0)
            })
            .collect();
        store.add_vectors(docs, vectors.clone()).unwrap();
        assert_eq!(store.len(), 200);

        // The document's own vector finds it first.
        let hits = store.search_by_vector(vectors[7].clone(), 3, None).unwrap();
        assert_eq!(hits[0].document.page_content, "d7");
        assert!((hits[0].score - 1.0).abs() < 1e-5);

        // Replacing keeps the count and changes the content.
        store
            .add_vectors(vec![Document::new("new 7").with_id("7")], vec![vectors[7].clone()])
            .unwrap();
        assert_eq!(store.len(), 200);
        let hits = store.search_by_vector(vectors[7].clone(), 1, None).unwrap();
        assert_eq!(texts(&hits), ["new 7"]);

        // A selective filter still returns k documents.
        let only = |d: &Document| d.metadata.get("even") == Some(&json!(true));
        let hits = store.search_by_vector(vectors[7].clone(), 50, Some(&only)).unwrap();
        assert_eq!(hits.len(), 50);
        assert!(hits.iter().all(|h| only(&h.document)));
        let rare = |d: &Document| d.page_content == "d100";
        assert_eq!(
            texts(&store.search_by_vector(vectors[0].clone(), 5, Some(&rare)).unwrap()),
            ["d100"]
        );

        // Deleting most documents compacts the graph.
        let gone: Vec<String> = (0..150).map(|i| i.to_string()).collect();
        store.delete(&gone).await.unwrap();
        assert_eq!(store.len(), 50);
        assert_eq!(store.read().graph.nodes.len(), 50);
        let hits = store.search_by_vector(vectors[3].clone(), 100, None).unwrap();
        assert_eq!(hits.len(), 50);
        assert!(store.search_by_vector(vec![1.0], 1, None).is_err());
    }

    #[tokio::test]
    async fn saves_and_loads_atomically() {
        let dir = std::env::temp_dir().join(format!("hnsw-test-{:016x}", fastrand::u64(..)));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("index.json");
        let embeddings: Arc<dyn Embeddings> = Arc::new(HashEmbeddings::new(32));
        let store = HnswVectorStore::new(embeddings.clone());
        store
            .add_documents(vec![
                Document::new("rust ownership"),
                Document::new("python lists"),
                Document::new("rust borrow checker").with_metadata("k", 1),
            ])
            .await
            .unwrap();
        store.delete(&["doc-1".into()]).await.unwrap();
        store.save(&path).unwrap();
        store.save(&path).unwrap();
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1, "no temporary file is left");

        let loaded = HnswVectorStore::load(&path, embeddings.clone()).unwrap();
        assert_eq!(loaded.len(), 2);
        let hits = loaded.similarity_search("rust", 5, None).await.unwrap();
        assert_eq!(hits.len(), 2);
        assert_eq!(hits, store.similarity_search("rust", 5, None).await.unwrap());
        // New ids do not collide with the saved ones.
        let ids = loaded.add_documents(vec![Document::new("more")]).await.unwrap();
        assert_eq!(ids, ["doc-3"]);

        let text = fs::read_to_string(&path).unwrap();
        fs::write(&path, text.replace("\"version\":1", "\"version\":99")).unwrap();
        assert!(matches!(HnswVectorStore::load(&path, embeddings.clone()), Err(Error::Parse(_))));
        let mut value: serde_json::Value = serde_json::from_str(&text).unwrap();
        value["graph"]["entry"] = json!(77);
        fs::write(&path, value.to_string()).unwrap();
        assert!(matches!(HnswVectorStore::load(&path, embeddings.clone()), Err(Error::Parse(_))));
        value["graph"]["entry"] = json!(0);
        value["graph"]["nodes"][0]["links"][0] = json!([5000]);
        fs::write(&path, value.to_string()).unwrap();
        assert!(matches!(HnswVectorStore::load(&path, embeddings.clone()), Err(Error::Parse(_))));
        fs::write(&path, b"not json").unwrap();
        assert!(matches!(HnswVectorStore::load(&path, embeddings.clone()), Err(Error::Parse(_))));
        fs::remove_dir_all(&dir).unwrap();
        assert!(HnswVectorStore::load(&path, embeddings).is_err());
    }

    #[tokio::test]
    async fn supports_mmr() {
        let store = HnswVectorStore::new(Arc::new(HashEmbeddings::new(64)));
        store
            .add_documents(vec![
                Document::new("rust ownership borrow"),
                Document::new("rust ownership borrow checker"),
                Document::new("rust cargo crates"),
            ])
            .await
            .unwrap();
        let hits =
            store.max_marginal_relevance_search("rust ownership", 2, 3, 0.3, None).await.unwrap();
        assert_eq!(texts(&hits), ["rust ownership borrow", "rust cargo crates"]);
        assert!(
            HnswVectorStore::with_config(
                Arc::new(HashEmbeddings::new(4)),
                HnswConfig { m: 1, ..HnswConfig::default() }
            )
            .is_err()
        );
    }
}

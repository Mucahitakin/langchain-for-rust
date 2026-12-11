//! langchain-postgres v2's `hybrid_search_config`: the configuration and
//! the two fusion functions.

use std::collections::HashMap;
use std::sync::Arc;

use langchain_core::Document;
use serde_json::{Map, Value};

use super::DistanceStrategy;

/// A row given to and returned by a custom fusion function: the document,
/// its `distance` (or full-text rank), and the embedding as PostgreSQL
/// prints it.
#[derive(Debug, Clone, PartialEq)]
pub struct FusionRow {
    /// The document.
    pub document: Document,
    /// `distance`.
    pub distance: f64,
    /// The embedding column's text.
    pub embedding: String,
}

/// A custom `fusion_function(primary, secondary, **parameters,
/// distance_strategy=...)`; the parameters carry `fetch_top_k`.
pub type CustomFusionFn = dyn Fn(Vec<FusionRow>, Vec<FusionRow>, &Map<String, Value>, DistanceStrategy) -> Vec<FusionRow>
    + Send
    + Sync;

/// `fusion_function` with its `fusion_function_parameters`.
#[derive(Clone)]
pub enum FusionFunction {
    /// `weighted_sum_ranking` (the default): scores min-max normalized to
    /// `[0, 1]` (distances inverted), weighted and summed.
    WeightedSumRanking {
        /// `primary_results_weight` (0.5), for the dense results.
        primary_results_weight: f64,
        /// `secondary_results_weight` (0.5), for the full-text results.
        secondary_results_weight: f64,
    },
    /// `reciprocal_rank_fusion`: `1 / (rank + rrf_k)` summed over both
    /// lists.
    ReciprocalRankFusion {
        /// `rrf_k` (60).
        rrf_k: f64,
    },
    /// Any other function, with its `fusion_function_parameters`.
    Custom {
        /// The function.
        function: Arc<CustomFusionFn>,
        /// `fusion_function_parameters` (`fetch_top_k` is set per query).
        parameters: Map<String, Value>,
    },
}

impl std::fmt::Debug for FusionFunction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WeightedSumRanking { primary_results_weight, secondary_results_weight } => f
                .debug_struct("WeightedSumRanking")
                .field("primary_results_weight", primary_results_weight)
                .field("secondary_results_weight", secondary_results_weight)
                .finish(),
            Self::ReciprocalRankFusion { rrf_k } => {
                f.debug_struct("ReciprocalRankFusion").field("rrf_k", rrf_k).finish()
            }
            Self::Custom { parameters, .. } => {
                f.debug_struct("Custom").field("parameters", parameters).finish_non_exhaustive()
            }
        }
    }
}

impl PartialEq for FusionFunction {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::WeightedSumRanking { primary_results_weight: a, secondary_results_weight: b },
                Self::WeightedSumRanking { primary_results_weight: c, secondary_results_weight: d },
            ) => a == c && b == d,
            (Self::ReciprocalRankFusion { rrf_k: a }, Self::ReciprocalRankFusion { rrf_k: b }) => {
                a == b
            }
            (
                Self::Custom { function: f, parameters: p },
                Self::Custom { function: g, parameters: q },
            ) => Arc::ptr_eq(f, g) && p == q,
            _ => false,
        }
    }
}

impl Default for FusionFunction {
    fn default() -> Self {
        Self::WeightedSumRanking { primary_results_weight: 0.5, secondary_results_weight: 0.5 }
    }
}

/// `HybridSearchConfig`: dense search fused with PostgreSQL full-text
/// search.
#[derive(Debug, Clone, PartialEq)]
pub struct HybridSearchConfig {
    /// `tsv_column` (`""`): a `TSVECTOR` column; empty computes
    /// `to_tsvector(lang, content)` in each query.
    pub tsv_column: String,
    /// `tsv_lang` (`pg_catalog.english`); `None` (or empty) leaves the
    /// configuration out of `to_tsvector` and `plainto_tsquery`.
    pub tsv_lang: Option<String>,
    /// `fts_query` (`""`): the full-text query. Empty uses the query text,
    /// and, as in Python, the first query then stays in the store's
    /// configuration.
    pub fts_query: String,
    /// `fusion_function` and its parameters.
    pub fusion_function: FusionFunction,
    /// `primary_top_k` (4): rows of the dense search.
    pub primary_top_k: i64,
    /// `secondary_top_k` (4): rows of the full-text search.
    pub secondary_top_k: i64,
    /// `index_name` (`langchain_tsv_index`).
    pub index_name: String,
    /// `index_type` (`GIN`).
    pub index_type: String,
}

impl Default for HybridSearchConfig {
    fn default() -> Self {
        Self {
            tsv_column: String::new(),
            tsv_lang: Some("pg_catalog.english".into()),
            fts_query: String::new(),
            fusion_function: FusionFunction::default(),
            primary_top_k: 4,
            secondary_top_k: 4,
            index_name: "langchain_tsv_index".into(),
            index_type: "GIN".into(),
        }
    }
}

impl HybridSearchConfig {
    /// `'lang',` or nothing, as Python writes it before the text argument.
    pub(crate) fn lang_prefix(&self) -> String {
        match self.tsv_lang.as_deref() {
            Some(lang) if !lang.is_empty() => format!("'{lang}',"),
            _ => String::new(),
        }
    }
}

/// `weighted_sum_ranking` / `reciprocal_rank_fusion` over rows keyed by
/// `key`, each with its `distance`; keeps `fetch_top_k`. Python's sorts
/// are stable, and so are these.
pub(crate) fn fuse<T>(
    fusion: &FusionFunction,
    primary: Vec<(T, f64)>,
    secondary: Vec<(T, f64)>,
    fetch_top_k: usize,
    inner_product: bool,
    key: impl Fn(&T) -> String,
) -> Vec<(T, f64)> {
    let mut order: Vec<String> = Vec::new();
    let mut fused: HashMap<String, (T, f64)> = HashMap::new();
    match *fusion {
        // Run by the store, which has the rows.
        FusionFunction::Custom { .. } => {
            let mut primary = primary;
            primary.truncate(fetch_top_k);
            return primary;
        }
        FusionFunction::ReciprocalRankFusion { rrf_k } => {
            let mut primary = primary;
            if inner_product {
                primary.sort_by(|a, b| b.1.total_cmp(&a.1));
            } else {
                primary.sort_by(|a, b| a.1.total_cmp(&b.1));
            }
            let mut secondary = secondary;
            secondary.sort_by(|a, b| b.1.total_cmp(&a.1));
            for list in [primary, secondary] {
                for (rank, (row, _)) in list.into_iter().enumerate() {
                    let id = key(&row);
                    let entry = fused.entry(id.clone()).or_insert_with(|| {
                        order.push(id);
                        (row, 0.0)
                    });
                    #[allow(clippy::cast_precision_loss)]
                    let add = 1.0 / (rank as f64 + rrf_k);
                    entry.1 += add;
                }
            }
        }
        FusionFunction::WeightedSumRanking { primary_results_weight, secondary_results_weight } => {
            let normalize = |rows: Vec<(T, f64)>, is_distance: bool| {
                let min = rows.iter().map(|r| r.1).fold(f64::INFINITY, f64::min);
                let max = rows.iter().map(|r| r.1).fold(f64::NEG_INFINITY, f64::max);
                let range = max - min;
                rows.into_iter()
                    .map(|(d, v)| {
                        let n = if range == 0.0 { 1.0 } else { (v - min) / range };
                        let n = if is_distance && range != 0.0 { 1.0 - n } else { n };
                        (d, n)
                    })
                    .collect::<Vec<_>>()
            };
            for (row, n) in normalize(primary, !inner_product) {
                let id = key(&row);
                if !fused.contains_key(&id) {
                    order.push(id.clone());
                }
                fused.insert(id, (row, n * primary_results_weight));
            }
            for (row, n) in normalize(secondary, false) {
                let id = key(&row);
                let weighted = n * secondary_results_weight;
                match fused.get_mut(&id) {
                    Some(entry) => entry.1 += weighted,
                    None => {
                        order.push(id.clone());
                        fused.insert(id, (row, weighted));
                    }
                }
            }
        }
    }
    let mut ranked: Vec<(T, f64)> = order.into_iter().filter_map(|id| fused.remove(&id)).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(fetch_top_k);
    ranked
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_fusion_functions_compare_by_identity() {
        let function: Arc<CustomFusionFn> = Arc::new(|primary, _, params, _| {
            let k = params.get("fetch_top_k").and_then(Value::as_u64).unwrap_or(0) as usize;
            primary.into_iter().take(k).collect()
        });
        let a = FusionFunction::Custom { function: function.clone(), parameters: Map::new() };
        let b = FusionFunction::Custom { function, parameters: Map::new() };
        assert_eq!(a, b);
        assert_ne!(a, FusionFunction::default());
        assert!(format!("{a:?}").starts_with("Custom"));
    }

    #[test]
    fn fuses_like_langchain_postgres() {
        let primary = vec![("a", 0.1), ("b", 0.3), ("c", 0.5)];
        let secondary = vec![("c", 0.9), ("d", 0.4)];
        let key = |s: &&str| (*s).to_owned();
        let w = fuse(&FusionFunction::default(), primary.clone(), secondary.clone(), 3, false, key);
        assert_eq!(w.iter().map(|r| r.0).collect::<Vec<_>>(), ["a", "c", "b"]);
        let r = fuse(
            &FusionFunction::ReciprocalRankFusion { rrf_k: 60.0 },
            primary,
            secondary,
            4,
            false,
            key,
        );
        assert_eq!(r.iter().map(|r| r.0).collect::<Vec<_>>(), ["c", "a", "b", "d"]);
        assert!((r[0].1 - (1.0 / 62.0 + 1.0 / 60.0)).abs() < 1e-12);
    }
}

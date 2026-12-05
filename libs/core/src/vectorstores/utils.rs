//! Vector math shared by vector stores.

/// Cosine similarity of two vectors, in `[-1, 1]`. Returns 0 when either
/// vector is all zeros or their lengths differ.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }
    let (mut dot, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        dot += x * y;
        aa += x * x;
        bb += y * y;
    }
    let norm = (aa * bb).sqrt();
    if norm > 0.0 && norm.is_finite() { (dot / norm) as f32 } else { 0.0 }
}

/// Selects up to `k` candidates by maximal marginal relevance and returns
/// their indices in the order they were picked.
///
/// The first pick is the candidate most similar to `query`. Each next pick
/// maximizes `lambda * sim(query, c) - (1 - lambda) * max sim(c, picked)`,
/// with cosine similarity, so `lambda = 1` ranks by relevance only and
/// `lambda = 0` by diversity only. `lambda` is clamped to `[0, 1]`. Ties go to
/// the earlier candidate. Runs in `O(k * n * d)` for `n` candidates of `d`
/// dimensions.
pub fn maximal_marginal_relevance<V: AsRef<[f32]>>(
    query: &[f32],
    candidates: &[V],
    k: usize,
    lambda: f32,
) -> Vec<usize> {
    let lambda = if lambda.is_nan() { 0.5 } else { lambda.clamp(0.0, 1.0) };
    let k = k.min(candidates.len());
    let relevance: Vec<f32> =
        candidates.iter().map(|c| cosine_similarity(query, c.as_ref())).collect();
    // Highest similarity of each candidate to anything picked so far.
    let mut redundancy = vec![f32::NEG_INFINITY; candidates.len()];
    let mut picked = vec![false; candidates.len()];
    let mut order = Vec::with_capacity(k);
    while order.len() < k {
        let mut best: Option<(usize, f32)> = None;
        for (index, &rel) in relevance.iter().enumerate() {
            if picked[index] {
                continue;
            }
            let score = if order.is_empty() {
                rel
            } else {
                lambda * rel - (1.0 - lambda) * redundancy[index]
            };
            if best.is_none_or(|(_, top)| score > top) {
                best = Some((index, score));
            }
        }
        let Some((chosen, _)) = best else { break };
        picked[chosen] = true;
        order.push(chosen);
        let chosen_vector = candidates[chosen].as_ref();
        for (index, candidate) in candidates.iter().enumerate() {
            if !picked[index] {
                let similarity = cosine_similarity(chosen_vector, candidate.as_ref());
                redundancy[index] = redundancy[index].max(similarity);
            }
        }
    }
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_handles_edge_cases() {
        assert!((cosine_similarity(&[1.0, 0.0], &[2.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!(cosine_similarity(&[1.0, 0.0], &[0.0, 3.0]).abs() < 1e-6);
        assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]), 0.0);
        assert_eq!(cosine_similarity(&[1.0], &[1.0, 0.0]), 0.0);
    }

    #[test]
    fn mmr_trades_relevance_for_diversity() {
        let query = [1.0, 0.0];
        // Two near-duplicates close to the query, and one different document.
        let candidates = [vec![1.0, 0.01], vec![1.0, 0.02], vec![0.6, 0.8]];
        assert_eq!(maximal_marginal_relevance(&query, &candidates, 2, 1.0), [0, 1]);
        assert_eq!(maximal_marginal_relevance(&query, &candidates, 2, 0.3), [0, 2]);
        assert_eq!(maximal_marginal_relevance(&query, &candidates, 9, 0.5).len(), 3);
        assert!(maximal_marginal_relevance(&query, &candidates, 0, 0.5).is_empty());
        let none: [Vec<f32>; 0] = [];
        assert!(maximal_marginal_relevance(&query, &none, 3, 0.5).is_empty());
    }
}

use std::collections::HashMap;

/// Reciprocal Rank Fusion. Each input list is a ranked `(chunk_id, score)` list;
/// lists are sorted descending by score internally, then fused with `1 / (k + rank)`
/// where rank is 1-based. Returns fused `(chunk_id, rrf_score)` sorted best first.
pub fn rrf_fuse(rankings: &[Vec<(usize, f64)>], k: f64) -> Vec<(usize, f64)> {
    let mut fused: HashMap<usize, f64> = HashMap::new();
    for ranking in rankings {
        if ranking.is_empty() {
            continue;
        }
        let mut sorted: Vec<(usize, f64)> = ranking.clone();
        sorted.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        for (idx, (id, _)) in sorted.iter().enumerate() {
            *fused.entry(*id).or_insert(0.0) += 1.0 / (k + (idx + 1) as f64);
        }
    }

    let mut out: Vec<(usize, f64)> = fused.into_iter().collect();
    out.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rrf_rewards_documents_ranked_in_both_lists() {
        let bm25 = vec![(1, 9.0), (2, 5.0), (3, 1.0)];
        let dense = vec![(2, 0.95), (3, 0.80), (4, 0.20)];
        let fused = rrf_fuse(&[bm25, dense], 60.0);
        assert_eq!(fused[0].0, 2);
        assert_eq!(fused[1].0, 3);
        assert_eq!(fused[2].0, 1);
        assert!(fused[0].1 > fused[1].1);
    }

    #[test]
    fn rrf_ignores_empty_lists() {
        let fused = rrf_fuse(&[vec![], vec![(7, 1.0)]], 60.0);
        assert_eq!(fused.len(), 1);
        assert_eq!(fused[0].0, 7);
        assert!((fused[0].1 - 1.0 / 61.0).abs() < 1e-12);
    }
}

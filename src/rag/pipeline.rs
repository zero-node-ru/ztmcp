use super::bm25::{tokenize, Bm25Index};
use super::chunker::{chunk_text, ChunkConfig};
use super::rrf::rrf_fuse;
use super::{ArenaTextExtractor, ChunkEmbedder};
use std::collections::HashSet;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio::time::{timeout, Duration};

#[derive(Debug, Clone)]
pub struct StreamConfig {
    pub chunk: ChunkConfig,
    pub embed_batch: usize,
    pub flush_ms: u64,
    pub channel_capacity: usize,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            chunk: ChunkConfig::default(),
            embed_batch: 8,
            flush_ms: 25,
            channel_capacity: 64,
        }
    }
}

#[derive(Debug, Clone)]
pub struct RagChunk {
    pub id: usize,
    pub text: String,
    pub embedding: Option<Vec<f32>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RankedChunk {
    pub id: usize,
    pub text: String,
    pub fusion_score: f64,
    pub bm25_score: f64,
    pub dense_score: f64,
}

#[derive(Debug, Clone)]
pub struct RagIndex {
    chunks: Vec<RagChunk>,
    bm25: Bm25Index,
}

/// Adaptive dense-embedding cascade parameters.
pub const DENSE_CANDIDATE_SMALL_LIMIT: usize = 32;
pub const DENSE_CANDIDATE_LEAD_CHUNKS: usize = 8;
pub const DENSE_CANDIDATE_MIN: usize = 40;
pub const DENSE_CANDIDATE_MAX: usize = 96;

/// Floating budget of chunks that receive a neural embedding.
///
/// Small pages (`<= 32` chunks) are embedded completely. Larger pages embed
/// only a bounded candidate window so a 700-chunk article does not trigger
/// hundreds of BGE-M3 forward passes; all remaining chunks still participate
/// in RRF through their BM25 score.
pub fn dense_candidate_cap(total_chunks: usize) -> usize {
    if total_chunks <= DENSE_CANDIDATE_SMALL_LIMIT {
        total_chunks
    } else {
        (32 + total_chunks / 10).clamp(DENSE_CANDIDATE_MIN, DENSE_CANDIDATE_MAX)
    }
}

/// Pick chunk ids to embed: always the first 8 chunks (lead/infobox/summary),
/// then the best BM25 chunks with a light positional bonus favouring the
/// beginning of the document.
pub fn select_dense_candidates(chunks: &[RagChunk], query: &str) -> Vec<usize> {
    let texts: Vec<String> = chunks.iter().map(|c| c.text.clone()).collect();
    let bm25 = Bm25Index::new(&texts);
    select_dense_candidates_with_bm25(chunks.len(), &bm25, query)
}

fn select_dense_candidates_with_bm25(
    total_chunks: usize,
    bm25: &Bm25Index,
    query: &str,
) -> Vec<usize> {
    if total_chunks == 0 {
        return Vec::new();
    }
    if total_chunks <= DENSE_CANDIDATE_SMALL_LIMIT {
        return (0..total_chunks).collect();
    }
    let cap = dense_candidate_cap(total_chunks).min(total_chunks);
    let mut chosen = vec![false; total_chunks];
    let mut ids = Vec::with_capacity(cap);
    for id in 0..DENSE_CANDIDATE_LEAD_CHUNKS.min(total_chunks) {
        chosen[id] = true;
        ids.push(id);
    }
    let mut scored: Vec<(usize, f64)> = bm25
        .search(query)
        .into_iter()
        .filter(|(id, _)| *id < total_chunks && !chosen[*id])
        .map(|(id, score)| {
            let positional_bonus = 1.0 + 0.15 / (1.0 + id as f64 / 20.0);
            (id, score * positional_bonus)
        })
        .collect();
    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    for (id, _) in scored {
        if ids.len() >= cap {
            break;
        }
        chosen[id] = true;
        ids.push(id);
    }
    // If BM25 had fewer positive hits than the cap, fill remaining slots with
    // the earliest unselected chunks so the candidate window stays stable.
    for id in 0..total_chunks {
        if ids.len() >= cap {
            break;
        }
        if !chosen[id] {
            chosen[id] = true;
            ids.push(id);
        }
    }
    ids.sort_unstable();
    ids
}

/// Embed only the adaptive candidate subset of `index.chunks`, reusing any
/// embeddings already present on chunks (for example from the RAM page cache).
/// Returns the number of newly embedded chunks.
pub fn embed_dense_candidates(
    index: &mut RagIndex,
    embedder: &dyn ChunkEmbedder,
    query: &str,
) -> Result<usize, String> {
    let candidate_ids = select_dense_candidates(&index.chunks, query);
    let mut missing_ids = Vec::new();
    let mut missing_texts = Vec::new();
    for id in candidate_ids {
        if index.chunks.get(id).map(|c| c.embedding.is_none()).unwrap_or(false) {
            missing_ids.push(id);
            missing_texts.push(index.chunks[id].text.clone());
        }
    }
    if missing_texts.is_empty() {
        return Ok(0);
    }
    let embeddings = embedder.embed_batch(&missing_texts)?;
    if embeddings.len() != missing_texts.len() {
        return Err(format!(
            "embedder returned {} vectors for {} candidate chunks",
            embeddings.len(),
            missing_texts.len()
        ));
    }
    for (id, embedding) in missing_ids.into_iter().zip(embeddings.into_iter()) {
        if let Some(chunk) = index.chunks.get_mut(id) {
            chunk.embedding = Some(embedding);
        }
    }
    Ok(missing_texts.len())
}

/// Markers that almost always signal navigation, aggregator chrome or legal
/// boilerplate rather than the article body.
const BOILERPLATE_MARKERS: &[&str] = &[
    "view all stories",
    "points by",
    "vote?id=",
    "user?id=",
    "sign up for our newsletter",
    "all rights reserved",
    // Author bios / footers at the end of articles.
    "is a news writer covering",
    "is a senior reporter",
    "is a staff writer",
    "follow him on",
    "follow her on",
    // Skip-links and navigation chrome.
    "jump to content",
    "skip to content",
    "skip to main content",
    "move to sidebar",
    "toggle navigation",
];

/// Short labels that are pure navigation are dropped from the ranking
/// entirely: a demotion is not enough when the whole chunk is `Jump to content`.
fn is_navigation_only_chunk(text: &str) -> bool {
    super::is_navigation_label(text)
}

/// Soft demotion factor applied to BM25 scores of boilerplate chunks. The
/// chunk is not removed (it may still contain a real headline), but it should
/// not outrank clean article text for the same query.
fn boilerplate_penalty(text: &str) -> f64 {
    let lower = text.to_ascii_lowercase();
    if BOILERPLATE_MARKERS.iter().any(|marker| lower.contains(marker)) {
        0.25
    } else {
        1.0
    }
}

const DEDUP_OVERLAP_THRESHOLD: f64 = 0.8;

fn normalize_for_dedup(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn word_overlap(a: &str, b: &str) -> f64 {
    let a: HashSet<&str> = a.split_whitespace().collect();
    let b: HashSet<&str> = b.split_whitespace().collect();
    // Short chunks (headings, labels) are too ambiguous for set overlap.
    if a.len() < 4 || b.len() < 4 {
        return 0.0;
    }
    let intersection = a.intersection(&b).count();
    intersection as f64 / a.len().min(b.len()) as f64
}

fn char_bigram_overlap(a: &str, b: &str) -> f64 {
    if a.chars().count() < 40 || b.chars().count() < 40 {
        return 0.0;
    }
    let grams = |text: &str| -> HashSet<(char, char)> {
        let chars: Vec<char> = text
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect();
        chars.windows(2).map(|w| (w[0], w[1])).collect()
    };
    let a = grams(a);
    let b = grams(b);
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    a.intersection(&b).count() as f64 / a.len().min(b.len()) as f64
}

/// A candidate is a duplicate when it is identical to, contained in, or
/// heavily overlaps an already selected chunk.
fn is_duplicate_chunk(candidate: &str, selected: &[String]) -> bool {
    let candidate = normalize_for_dedup(candidate);
    if candidate.is_empty() {
        return true;
    }
    selected.iter().any(|previous| {
        candidate == *previous
            || previous.contains(&candidate)
            || word_overlap(&candidate, previous) > DEDUP_OVERLAP_THRESHOLD
            || char_bigram_overlap(&candidate, previous) > DEDUP_OVERLAP_THRESHOLD
    })
}

impl RagIndex {
    pub fn from_chunks(chunks: Vec<RagChunk>) -> Self {
        let texts: Vec<String> = chunks.iter().map(|c| c.text.clone()).collect();
        let bm25 = Bm25Index::new(&texts);
        Self { chunks, bm25 }
    }

    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    pub fn chunks(&self) -> &[RagChunk] {
        &self.chunks
    }

    /// Hybrid BM25 + dense retrieval fused with Reciprocal Rank Fusion.
    /// `query_embedding` may be `None`, in which case lexical BM25 ranking is used.
    pub fn rank(
        &self,
        query: &str,
        query_embedding: Option<&[f32]>,
        top_k: usize,
        rrf_k: f64,
    ) -> Vec<RankedChunk> {
        self.rank_impl(query, query_embedding, top_k, usize::MAX, rrf_k, false)
    }

    /// Query-aware ranking with an explicit rep budget and aspect coverage.
    ///
    /// Greedy selection over the RRF-fused candidates: each step applies a
    /// light bonus to candidates that contain query tokens not yet covered by
    /// already selected chunks, so multi-aspect queries (`ownership stack heap
    /// move borrow checker`) are not monopolised by their first two words.
    /// Selection stops at `max_chunks` chunks or when the next chunk would
    /// exceed `max_bytes` (the first chunk is always allowed; pass
    /// `usize::MAX` for no byte cap).
    pub fn rank_with_budget(
        &self,
        query: &str,
        query_embedding: Option<&[f32]>,
        max_chunks: usize,
        max_bytes: usize,
        rrf_k: f64,
    ) -> Vec<RankedChunk> {
        self.rank_impl(query, query_embedding, max_chunks, max_bytes, rrf_k, true)
    }

    fn rank_impl(
        &self,
        query: &str,
        query_embedding: Option<&[f32]>,
        max_chunks: usize,
        max_bytes: usize,
        rrf_k: f64,
        query_coverage: bool,
    ) -> Vec<RankedChunk> {
        if self.chunks.is_empty() || max_chunks == 0 {
            return Vec::new();
        }

        let mut bm25_ranked = self.bm25.search(query);
        for (id, score) in bm25_ranked.iter_mut() {
            *score *= boilerplate_penalty(&self.chunks[*id].text);
        }
        bm25_ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let mut bm25_scores = vec![0.0f64; self.chunks.len()];
        for &(id, score) in &bm25_ranked {
            bm25_scores[id] = score;
        }

        let mut dense_ranked: Vec<(usize, f64)> = Vec::new();
        let mut dense_scores = vec![0.0f64; self.chunks.len()];
        if let Some(q_emb) = query_embedding {
            if !q_emb.is_empty() {
                for chunk in &self.chunks {
                    if let Some(emb) = &chunk.embedding {
                        if emb.len() == q_emb.len() {
                            let sim = cosine_similarity(q_emb, emb);
                            if sim > 0.0 {
                                dense_scores[chunk.id] = sim;
                                dense_ranked.push((chunk.id, sim));
                            }
                        }
                    }
                }
                dense_ranked.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                });
            }
        }

        let mut fusion_inputs = Vec::with_capacity(2);
        if !bm25_ranked.is_empty() {
            fusion_inputs.push(bm25_ranked);
        }
        if !dense_ranked.is_empty() {
            fusion_inputs.push(dense_ranked);
        }
        if fusion_inputs.is_empty() {
            return Vec::new();
        }

        let fused = rrf_fuse(&fusion_inputs, rrf_k);
        let query_terms: HashSet<String> = tokenize(query).into_iter().collect();
        let mut covered: HashSet<String> = HashSet::new();
        let mut remaining: Vec<(usize, f64)> = fused
            .into_iter()
            .filter(|(id, _)| *id < self.chunks.len())
            .collect();
        let mut selected = Vec::with_capacity(max_chunks);
        let mut selected_texts: Vec<String> = Vec::new();
        let mut used_bytes = 0usize;
        let has_byte_cap = max_bytes != usize::MAX;

        while selected.len() < max_chunks && !remaining.is_empty() {
            let mut best: Option<(usize, f64, f64, usize)> = None;
            for (pos, &(id, fusion_score)) in remaining.iter().enumerate() {
                let chunk = &self.chunks[id];
                if is_navigation_only_chunk(&chunk.text) {
                    continue;
                }
                if is_duplicate_chunk(&chunk.text, &selected_texts) {
                    continue;
                }
                if has_byte_cap
                    && !selected.is_empty()
                    && used_bytes + chunk.text.len() > max_bytes
                {
                    continue;
                }
                let novel = if query_coverage {
                    novel_query_terms(&chunk.text, &query_terms, &covered)
                } else {
                    0
                };
                let adjusted = fusion_score * (1.0 + QUERY_NOVELTY_BONUS * novel as f64);
                let better = match best {
                    None => true,
                    Some((_, best_adj, best_fusion, best_id)) => {
                        adjusted > best_adj
                            || (adjusted == best_adj && fusion_score > best_fusion)
                            || (adjusted == best_adj
                                && fusion_score == best_fusion
                                && id < best_id)
                    }
                };
                if better {
                    best = Some((pos, adjusted, fusion_score, id));
                }
            }
            let Some((pos, _, fusion_score, id)) = best else {
                break;
            };
            remaining.remove(pos);
            let chunk = &self.chunks[id];
            used_bytes += chunk.text.len();
            for token in tokenize(&chunk.text) {
                if query_terms.contains(&token) {
                    covered.insert(token);
                }
            }
            selected_texts.push(normalize_for_dedup(&chunk.text));
            selected.push(RankedChunk {
                id,
                text: chunk.text.clone(),
                fusion_score,
                bm25_score: bm25_scores[id],
                dense_score: dense_scores[id],
            });
        }
        selected
    }
}

/// Light multiplicative bonus per freshly covered query token.
const QUERY_NOVELTY_BONUS: f64 = 0.15;

fn novel_query_terms(
    text: &str,
    query_terms: &HashSet<String>,
    covered: &HashSet<String>,
) -> usize {
    tokenize(text)
        .into_iter()
        .filter(|token| query_terms.contains(token) && !covered.contains(token))
        .collect::<HashSet<_>>()
        .len()
}

/// Deterministic pure-Rust hashing embedder used as an embedded fallback
/// until the lazy `bge-m3` ONNX/Candle implementation is plugged in.
#[derive(Debug, Clone)]
pub struct HashingEmbedder {
    dimensions: usize,
}

impl HashingEmbedder {
    pub fn new(dimensions: usize) -> Self {
        Self {
            dimensions: dimensions.max(1),
        }
    }
}

impl Default for HashingEmbedder {
    fn default() -> Self {
        Self::new(128)
    }
}

impl ChunkEmbedder for HashingEmbedder {
    fn model_id(&self) -> &str {
        "hashing-fallback-v1"
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }

    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, String> {
        let mut out = Vec::with_capacity(texts.len());
        for text in texts {
            let mut vec = vec![0.0f32; self.dimensions];
            for token in tokenize(text) {
                let h = fnv1a64(token.as_bytes());
                let idx = (h as usize) % self.dimensions;
                let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
                vec[idx] += sign;
            }
            let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
            if norm > 0.0 {
                for v in &mut vec {
                    *v /= norm;
                }
            }
            out.push(vec);
        }
        Ok(out)
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in bytes {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (x, y) in a.iter().zip(b.iter()) {
        let xf = *x as f64;
        let yf = *y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

/// Streaming in-memory pipeline:
/// `source_rx -> extractor -> chunker -> BM25 candidate cascade -> embedder -> RagIndex`.
/// All chunks are collected first, then only the adaptive dense candidate
/// subset (lead 8 + BM25 top up to `dense_candidate_cap(total_chunks)`) is
/// passed to `embedder.embed_batch`.
pub async fn build_index_from_stream(
    extractor: Arc<dyn ArenaTextExtractor>,
    embedder: Arc<dyn ChunkEmbedder>,
    mut source_rx: mpsc::Receiver<String>,
    query: &str,
    cfg: StreamConfig,
) -> Result<RagIndex, String> {
    let chunk_cfg = cfg.chunk.clone();
    let capacity = cfg.channel_capacity.max(1);
    let (chunk_tx, mut chunk_rx) = mpsc::channel::<String>(capacity);

    let producer = tokio::spawn(async move {
        'outer: while let Some(document) = source_rx.recv().await {
            for block in extractor.extract_text(&document) {
                for chunk in chunk_text(&block, &chunk_cfg) {
                    if chunk_tx.send(chunk).await.is_err() {
                        break 'outer;
                    }
                }
            }
        }
    });

    let mut chunks: Vec<RagChunk> = Vec::new();
    let mut next_id = 0usize;
    while let Some(text) = chunk_rx.recv().await {
        chunks.push(RagChunk {
            id: next_id,
            text,
            embedding: None,
        });
        next_id += 1;
    }

    producer
        .await
        .map_err(|e| format!("extractor task join error: {}", e))?;

    let mut index = RagIndex::from_chunks(chunks);
    embed_dense_candidates(&mut index, &*embedder, query)?;
    Ok(index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct MockExtractor;

    impl ArenaTextExtractor for MockExtractor {
        fn extract_text(&self, raw: &str) -> Vec<String> {
            raw.split("||").map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()
        }
    }

    struct CountingEmbedder {
        inner: HashingEmbedder,
        batches: AtomicUsize,
        embedded: AtomicUsize,
    }

    impl CountingEmbedder {
        fn new() -> Self {
            Self {
                inner: HashingEmbedder::default(),
                batches: AtomicUsize::new(0),
                embedded: AtomicUsize::new(0),
            }
        }
    }

    impl ChunkEmbedder for CountingEmbedder {
        fn model_id(&self) -> &str {
            self.inner.model_id()
        }

        fn dimensions(&self) -> usize {
            self.inner.dimensions()
        }

        fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, String> {
            self.batches.fetch_add(1, Ordering::SeqCst);
            self.embedded.fetch_add(texts.len(), Ordering::SeqCst);
            self.inner.embed_batch(texts)
        }
    }

    #[test]
    fn demotes_boilerplate_chunks() {
        assert_eq!(boilerplate_penalty("View all stories"), 0.25);
        assert_eq!(boilerplate_penalty("Points by alice"), 0.25);
        assert_eq!(boilerplate_penalty("upvote (vote?id=1)"), 0.25);
        assert_eq!(boilerplate_penalty("normal article body"), 1.0);

        let index = RagIndex::from_chunks(vec![
            RagChunk {
                id: 0,
                text: "Rust browser extraction View all stories".to_string(),
                embedding: None,
            },
            RagChunk {
                id: 1,
                text: "Rust browser extraction article body".to_string(),
                embedding: None,
            },
        ]);
        let ranked = index.rank("Rust browser extraction", None, 2, 60.0);
        assert_eq!(ranked[0].id, 1);
        let boilerplate = ranked.iter().find(|r| r.id == 0).unwrap();
        let clean = ranked.iter().find(|r| r.id == 1).unwrap();
        assert!(boilerplate.bm25_score < clean.bm25_score);
    }

    #[test]
    fn deduplicates_ranked_chunks() {
        let duplicate =
            "Wikimedia says its hardware costs have tripled and AI bot traffic is not helping (/ai/1)";
        let near_duplicate =
            "Verge card headline about artificial intelligence policy and technology today";
        let near_original =
            "Verge card headline about artificial intelligence policy and technology";
        let index = RagIndex::from_chunks(vec![
            RagChunk {
                id: 0,
                text: duplicate.to_string(),
                embedding: None,
            },
            RagChunk {
                id: 1,
                text: duplicate.to_string(),
                embedding: None,
            },
            RagChunk {
                id: 2,
                text: near_original.to_string(),
                embedding: None,
            },
            RagChunk {
                id: 3,
                text: near_duplicate.to_string(),
                embedding: None,
            },
        ]);
        let ranked = index.rank(
            "Wikimedia hardware costs AI bot traffic artificial intelligence policy technology",
            None,
            4,
            60.0,
        );
        let texts: Vec<&str> = ranked.iter().map(|r| r.text.as_str()).collect();
        assert_eq!(texts.iter().filter(|t| **t == duplicate).count(), 1);
        let near_count = texts
            .iter()
            .filter(|t| **t == near_original || **t == near_duplicate)
            .count();
        assert_eq!(near_count, 1);
        assert_eq!(ranked.len(), 2);
    }

    #[test]
    fn dedup_keeps_paragraph_after_short_heading() {
        let index = RagIndex::from_chunks(vec![
            RagChunk {
                id: 0,
                text: "## Safety".to_string(),
                embedding: None,
            },
            RagChunk {
                id: 1,
                text: "Safety properties guaranteed by Rust include memory safety and data race freedom."
                    .to_string(),
                embedding: None,
            },
        ]);
        let ranked = index.rank("safety", None, 2, 60.0);
        assert_eq!(ranked.len(), 2);
    }

    #[test]
    fn demotes_author_bio_chunks() {
        let index = RagIndex::from_chunks(vec![
            RagChunk {
                id: 0,
                text: "Jane Doe is a senior reporter covering AI technology policy for The Verge."
                    .to_string(),
                embedding: None,
            },
            RagChunk {
                id: 1,
                text: "AI technology policy: the new rules shaping artificial intelligence."
                    .to_string(),
                embedding: None,
            },
        ]);
        let ranked = index.rank("AI technology policy", None, 2, 60.0);
        assert_eq!(ranked[0].id, 1);
        let bio = ranked.iter().find(|r| r.id == 0).unwrap();
        let article = ranked.iter().find(|r| r.id == 1).unwrap();
        assert!(bio.bm25_score < article.bm25_score);
    }

    #[test]
    fn filters_navigation_only_chunks() {
        let index = RagIndex::from_chunks(vec![
            RagChunk {
                id: 0,
                text: "Jump to content".to_string(),
                embedding: None,
            },
            RagChunk {
                id: 1,
                text: "Content Feed".to_string(),
                embedding: None,
            },
            RagChunk {
                id: 2,
                text: "Rust content: the compiler and ownership model explained in detail."
                    .to_string(),
                embedding: None,
            },
        ]);
        let ranked = index.rank("jump to content feed rust compiler", None, 3, 60.0);
        assert!(ranked.iter().any(|r| r.id == 2));
        assert!(ranked.iter().all(|r| r.id != 0 && r.id != 1), "{ranked:?}");
    }

    #[test]
    fn rank_with_budget_covers_all_query_aspects() {
        let chunk = |id: usize, text: &str| RagChunk {
            id,
            text: text.to_string(),
            embedding: None,
        };
        let index = RagIndex::from_chunks(vec![
            chunk(0, "ownership ownership ownership ownership ownership rules"),
            chunk(1, "ownership and move semantics explained for the ownership model"),
            chunk(2, "the stack stores values in order and is fast"),
            chunk(3, "the heap is less organized and allocated at runtime"),
            chunk(4, "a move invalidates the original variable binding"),
            chunk(5, "the borrow checker enforces borrowing rules"),
            chunk(6, "ownership ownership stack stack move move ownership"),
        ]);
        let query = "ownership stack heap move borrow checker";
        let ranked = index.rank_with_budget(query, None, 5, usize::MAX, 60.0);
        assert_eq!(ranked.len(), 5);
        let joined = ranked
            .iter()
            .map(|r| r.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase();
        for term in query.split_whitespace() {
            assert!(joined.contains(term), "missing aspect {term} in {joined}");
        }

        // Byte budget caps the selected chunks (the first chunk always fits).
        let capped = index.rank_with_budget(query, None, 9, 120, 60.0);
        assert!(!capped.is_empty());
        let total: usize = capped.iter().map(|r| r.text.len()).sum();
        assert!(total <= 120, "byte budget exceeded: {total}");
    }

    #[tokio::test]
    async fn streaming_pipeline_indexes_and_filters_noise() {
        let embedder = Arc::new(CountingEmbedder::new());
        let (tx, rx) = mpsc::channel::<String>(4);
        tokio::spawn(async move {
            let _ = tx
                .send(
                    "Rust async tokio mpsc pipeline with BM25 reciprocal rank fusion || \
                     Cookies and advertisements about shopping discounts || \
                     Headless browser DOM arena text extraction in Rust"
                        .to_string(),
                )
                .await;
        });

        let cfg = StreamConfig {
            chunk: ChunkConfig { max_chars: 200, overlap_chars: 20 },
            embed_batch: 2,
            flush_ms: 5,
            channel_capacity: 8,
        };
        let extractor: Arc<dyn ArenaTextExtractor> = Arc::new(MockExtractor);
        let embedder_dyn: Arc<dyn ChunkEmbedder> = embedder.clone();
        let query = "rust browser text extraction";
        let index = build_index_from_stream(extractor, embedder_dyn, rx, query, cfg)
            .await
            .unwrap();

        assert_eq!(index.len(), 3);
        assert!(embedder.batches.load(Ordering::SeqCst) >= 1);
        assert_eq!(embedder.embedded.load(Ordering::SeqCst), 3);

        let q_emb = embedder.embed_batch(&[query.to_string()]).unwrap().remove(0);
        let ranked = index.rank(query, Some(&q_emb), 2, 60.0);
        assert!(!ranked.is_empty());
        assert_ne!(ranked[0].text, "Cookies and advertisements about shopping discounts");
        assert!(ranked[0].text.contains("Rust") || ranked[0].text.contains("browser"));
        assert!(ranked[0].fusion_score > 0.0);
    }

    #[tokio::test]
    async fn empty_stream_produces_empty_index() {
        let (tx, rx) = mpsc::channel::<String>(1);
        drop(tx);
        let extractor: Arc<dyn ArenaTextExtractor> = Arc::new(MockExtractor);
        let embedder: Arc<dyn ChunkEmbedder> = Arc::new(HashingEmbedder::default());
        let index = build_index_from_stream(
            extractor,
            embedder,
            rx,
            "anything",
            StreamConfig::default(),
        )
        .await
        .unwrap();
        assert!(index.is_empty());
        assert!(index.rank("anything", None, 5, 60.0).is_empty());
    }

    #[test]
    fn dense_candidate_cap_is_floating_and_bounded() {
        assert_eq!(dense_candidate_cap(0), 0);
        assert_eq!(dense_candidate_cap(1), 1);
        assert_eq!(dense_candidate_cap(32), 32);
        // Above 32 chunks the cap floats with page size and clamps to [40, 96].
        assert_eq!(dense_candidate_cap(33), 40);
        assert_eq!(dense_candidate_cap(80), 40);
        assert_eq!(dense_candidate_cap(100), 42);
        assert_eq!(dense_candidate_cap(400), 72);
        assert_eq!(dense_candidate_cap(600), 92);
        assert_eq!(dense_candidate_cap(640), 96);
        assert_eq!(dense_candidate_cap(1000), 96);
        assert_eq!(dense_candidate_cap(100_000), 96);
    }

    #[test]
    fn dense_candidates_always_keep_first_eight_chunks() {
        let mut chunks: Vec<RagChunk> = (0..100)
            .map(|id| RagChunk {
                id,
                text: if id < 8 {
                    format!("lead summary infobox chunk {id}")
                } else if id == 50 {
                    "needle rare exact fact 1642".to_string()
                } else {
                    format!("filler body chunk {id} with unrelated words")
                },
                embedding: None,
            })
            .collect();
        chunks[50].text = "needle rare exact fact 1642".to_string();
        let selected = select_dense_candidates(&chunks, "needle");
        assert_eq!(selected.len(), dense_candidate_cap(100));
        for id in 0..8 {
            assert!(selected.contains(&id), "lead chunk {id} was dropped: {selected:?}");
        }
        assert!(selected.contains(&50), "BM25 hit 50 was dropped: {selected:?}");
        assert!(selected.iter().any(|id| *id >= 8));
    }

    #[test]
    fn embed_dense_candidates_reuses_existing_embeddings() {
        let chunks: Vec<RagChunk> = (0..60)
            .map(|id| RagChunk {
                id,
                text: if id == 40 {
                    "needle rare fact".to_string()
                } else {
                    format!("body chunk {id} filler")
                },
                embedding: None,
            })
            .collect();
        let mut index = RagIndex::from_chunks(chunks);
        let embedder = CountingEmbedder::new();
        let first = embed_dense_candidates(&mut index, &embedder, "needle").unwrap();
        let expected = dense_candidate_cap(60);
        assert_eq!(first, expected);
        assert_eq!(embedder.embedded.load(Ordering::SeqCst), expected);
        let second = embed_dense_candidates(&mut index, &embedder, "needle").unwrap();
        assert_eq!(second, 0, "cached chunk embeddings must not be recomputed");
        assert_eq!(embedder.embedded.load(Ordering::SeqCst), expected);
    }

    #[tokio::test]
    async fn streaming_pipeline_embeds_only_adaptive_candidates() {
        let mut docs = Vec::new();
        for id in 0..100 {
            if id < 8 {
                docs.push(format!("lead infobox summary {id}"));
            } else if id == 75 {
                docs.push("needle rare exact fact".to_string());
            } else {
                docs.push(format!("filler chunk {id} body"));
            }
        }
        let (tx, rx) = mpsc::channel::<String>(4);
        let payload = docs.join(" || ");
        tokio::spawn(async move {
            let _ = tx.send(payload).await;
        });
        let cfg = StreamConfig {
            chunk: ChunkConfig { max_chars: 200, overlap_chars: 20 },
            embed_batch: 2,
            flush_ms: 5,
            channel_capacity: 8,
        };
        let embedder = Arc::new(CountingEmbedder::new());
        let extractor: Arc<dyn ArenaTextExtractor> = Arc::new(MockExtractor);
        let embedder_dyn: Arc<dyn ChunkEmbedder> = embedder.clone();
        let index = build_index_from_stream(extractor, embedder_dyn, rx, "needle", cfg)
            .await
            .unwrap();
        assert_eq!(index.len(), 100);
        let expected = dense_candidate_cap(100);
        assert_eq!(embedder.embedded.load(Ordering::SeqCst), expected);
        for id in 0..8 {
            assert!(index.chunks()[id].embedding.is_some(), "lead {id} not embedded");
        }
        assert!(index.chunks()[75].embedding.is_some(), "BM25 hit not embedded");
        assert!(
            index.chunks().iter().filter(|c| c.embedding.is_none()).count() >= 50,
            "most of a 100-chunk page must stay lexical-only"
        );
    }
}

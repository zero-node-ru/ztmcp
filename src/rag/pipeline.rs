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
        if self.chunks.is_empty() || top_k == 0 {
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
        let mut selected = Vec::with_capacity(top_k);
        let mut selected_texts: Vec<String> = Vec::new();
        for (id, fusion_score) in fused {
            let Some(chunk) = self.chunks.get(id) else {
                continue;
            };
            if is_navigation_only_chunk(&chunk.text) {
                continue;
            }
            if is_duplicate_chunk(&chunk.text, &selected_texts) {
                continue;
            }
            selected_texts.push(normalize_for_dedup(&chunk.text));
            selected.push(RankedChunk {
                id,
                text: chunk.text.clone(),
                fusion_score,
                bm25_score: bm25_scores[id],
                dense_score: dense_scores[id],
            });
            if selected.len() == top_k {
                break;
            }
        }
        selected
    }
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
/// `source_rx -> extractor -> chunker -> micro-batch embedder -> RagIndex`.
/// All stages are connected through bounded `tokio::sync::mpsc` channels.
pub async fn build_index_from_stream(
    extractor: Arc<dyn ArenaTextExtractor>,
    embedder: Arc<dyn ChunkEmbedder>,
    mut source_rx: mpsc::Receiver<String>,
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

    let batch_size = cfg.embed_batch.max(1);
    let flush_delay = Duration::from_millis(cfg.flush_ms.max(1));
    let mut chunks: Vec<RagChunk> = Vec::new();
    let mut buffer: Vec<String> = Vec::with_capacity(batch_size);
    let mut next_id = 0usize;

    loop {
        let next = if buffer.is_empty() {
            chunk_rx.recv().await
        } else {
            match timeout(flush_delay, chunk_rx.recv()).await {
                Ok(v) => v,
                Err(_) => {
                    flush_batch(&*embedder, &mut buffer, &mut next_id, &mut chunks)?;
                    continue;
                }
            }
        };

        match next {
            Some(chunk) => {
                buffer.push(chunk);
                if buffer.len() >= batch_size {
                    while buffer.len() < batch_size {
                        match chunk_rx.try_recv() {
                            Ok(c) => buffer.push(c),
                            Err(_) => break,
                        }
                    }
                    flush_batch(&*embedder, &mut buffer, &mut next_id, &mut chunks)?;
                }
            }
            None => {
                if !buffer.is_empty() {
                    flush_batch(&*embedder, &mut buffer, &mut next_id, &mut chunks)?;
                }
                break;
            }
        }
    }

    producer
        .await
        .map_err(|e| format!("extractor task join error: {}", e))?;

    Ok(RagIndex::from_chunks(chunks))
}

fn flush_batch(
    embedder: &dyn ChunkEmbedder,
    buffer: &mut Vec<String>,
    next_id: &mut usize,
    out: &mut Vec<RagChunk>,
) -> Result<(), String> {
    if buffer.is_empty() {
        return Ok(());
    }
    let batch = std::mem::take(buffer);
    let embeddings = embedder.embed_batch(&batch)?;
    if embeddings.len() != batch.len() {
        return Err(format!(
            "embedder returned {} vectors for {} chunks",
            embeddings.len(),
            batch.len()
        ));
    }
    for (text, embedding) in batch.into_iter().zip(embeddings.into_iter()) {
        out.push(RagChunk {
            id: *next_id,
            text,
            embedding: Some(embedding),
        });
        *next_id += 1;
    }
    Ok(())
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
    }

    impl CountingEmbedder {
        fn new() -> Self {
            Self {
                inner: HashingEmbedder::default(),
                batches: AtomicUsize::new(0),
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
        let index = build_index_from_stream(extractor, embedder_dyn, rx, cfg)
            .await
            .unwrap();

        assert_eq!(index.len(), 3);
        assert!(embedder.batches.load(Ordering::SeqCst) >= 1);

        let query = "rust browser text extraction";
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
        let index = build_index_from_stream(extractor, embedder, rx, StreamConfig::default())
            .await
            .unwrap();
        assert!(index.is_empty());
        assert!(index.rank("anything", None, 5, 60.0).is_empty());
    }
}

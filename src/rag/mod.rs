//! Embedded Obscura RAG scaffolding (Milestone 2 / v0.2.0).
//!
//! Compiled only with `--features web-rag`. Keeps the v0.1.0 default build
//! dependency-free from browser/ML crates while providing clean seams for:
//! - Obscura core crates (`browser`, `dom`, `net`, `js`) behind `ArenaTextExtractor`.
//! - lazy `bge-m3` ONNX/Candle embedding behind `ChunkEmbedder`.
//! - pure-Rust chunking, BM25, and RRF fused filtering in RAM.
#![allow(unused_imports)]
#![allow(dead_code)]

pub mod bm25;
pub mod chunker;
pub mod pipeline;
pub mod rrf;
#[cfg(feature = "bge-m3")]
pub mod bge_m3;

pub use bm25::{tokenize, Bm25Index};
pub use chunker::{chunk_text, ChunkConfig};
pub use pipeline::{
    build_index_from_stream, cosine_similarity, HashingEmbedder, RagChunk, RagIndex,
    RankedChunk, StreamConfig,
};
pub use rrf::rrf_fuse;
#[cfg(feature = "bge-m3")]
pub use bge_m3::{BgeM3Config, BgeM3Embedder};

/// Pure navigation labels that carry no content. Shared by the DOM extractor
/// (to drop the block) and the RAG ranker (to drop embedded/JS chunks).
pub const NAVIGATION_LABELS: &[&str] = &[
    "jump to content",
    "skip to content",
    "skip to main content",
    "skip links",
    "move to sidebar",
    "toggle navigation",
    "content feed",
];

/// Strip markdown/heading punctuation, collapse whitespace and lowercase.
fn normalized_label(text: &str) -> String {
    text.chars()
        .filter(|c| !matches!(c, '#' | '>' | '-' | '*' | '|' | ':' | '.' | '…'))
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

/// True when a short label is nothing but navigation chrome (`Jump to content`,
/// `Content Feed`, `Skip to main content`, ...).
pub fn is_navigation_label(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.chars().count() >= 45 {
        return false;
    }
    let normalized = normalized_label(trimmed);
    NAVIGATION_LABELS
        .iter()
        .any(|phrase| normalized == *phrase)
}

/// Text extraction seam for Obscura's zero-copy DOM arena traversal.
/// Future implementation will stream text nodes directly from the DOM arena
/// without intermediate string allocations.
pub trait ArenaTextExtractor: Send + Sync {
    /// Extract clean text blocks from a raw fetched document/arena payload.
    fn extract_text(&self, raw: &str) -> Vec<String>;
}

/// Embedding seam for a lazily loaded `bge-m3` (or alternative) model.
/// Implementations are expected to micro-batch calls from the streaming pipeline.
pub trait ChunkEmbedder: Send + Sync {
    fn model_id(&self) -> &str;
    fn dimensions(&self) -> usize;
    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, String>;
}

//! Lazy `BAAI/bge-m3` embedder behind the optional `bge-m3` Cargo feature.
//!
//! The ONNX Runtime session (CPU, INT8 `model_quantized.onnx`) is created on
//! the first `embed_batch` call and kept in a process-wide `OnceLock`, so the
//! default build, the phone build and every run that does not touch semantic
//! retrieval stay completely free of ONNX Runtime / model memory.
//!
//! If the model files (`model_quantized.onnx` + `tokenizer.json`) are missing
//! or fail to load, the embedder degrades gracefully to a 1024-dimensional
//! [`HashingEmbedder`] instead of failing the fetch pipeline. Set
//! `ZTMCP_BGE_M3_DIR` to override the model directory and
//! `ZTMCP_BGE_M3_DOWNLOAD=1` to allow an automatic download from HuggingFace
//! into `~/.cache/ztmcp/models/bge-m3`.

use super::pipeline::HashingEmbedder;
use super::ChunkEmbedder;
use ort::execution_providers::CPUExecutionProvider;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use std::fs::File;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;
use tokenizers::Tokenizer;

/// Dense embedding size of `BAAI/bge-m3` (CLS pooling, L2-normalized).
pub const BGE_M3_DIMENSIONS: usize = 1024;
pub const BGE_M3_MODEL_ID: &str = "BAAI/bge-m3";
pub const BGE_M3_HF_REPO: &str = "Xenova/bge-m3";
pub const BGE_M3_MODEL_FILE: &str = "model_quantized.onnx";
pub const BGE_M3_TOKENIZER_FILE: &str = "tokenizer.json";
const FALLBACK_MODEL_ID: &str = "hashing-fallback-v1";
const INTERNAL_MICRO_BATCH: usize = 8;

#[derive(Debug, Clone)]
pub struct BgeM3Config {
    pub model_dir: PathBuf,
    pub max_seq_len: usize,
    pub intra_threads: usize,
    pub auto_download: bool,
}

impl Default for BgeM3Config {
    fn default() -> Self {
        Self {
            model_dir: default_model_dir(),
            max_seq_len: 512,
            intra_threads: default_threads(),
            auto_download: false,
        }
    }
}

impl BgeM3Config {
    pub fn from_env() -> Self {
        let model_dir = env_non_empty("ZTMCP_BGE_M3_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(default_model_dir);
        let max_seq_len = env_non_empty("ZTMCP_BGE_M3_MAX_LEN")
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v >= 8)
            .unwrap_or(512);
        let intra_threads = env_non_empty("ZTMCP_BGE_M3_THREADS")
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v > 0)
            .unwrap_or_else(default_threads);
        let auto_download = env_non_empty("ZTMCP_BGE_M3_DOWNLOAD")
            .map(|v| !matches!(v.to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
            .unwrap_or(false);
        Self {
            model_dir,
            max_seq_len,
            intra_threads,
            auto_download,
        }
    }
}

fn env_non_empty(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 4)
}

pub fn default_model_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".cache")
        .join("ztmcp")
        .join("models")
        .join("bge-m3")
}

pub fn resolve_model_dir() -> PathBuf {
    env_non_empty("ZTMCP_BGE_M3_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(default_model_dir)
}

pub fn find_model_file(dir: &Path) -> Option<PathBuf> {
    for name in [BGE_M3_MODEL_FILE, "model_int8.onnx", "model.onnx"] {
        let path = dir.join(name);
        if path.metadata().map(|m| m.is_file() && m.len() > 0).unwrap_or(false) {
            return Some(path);
        }
    }
    None
}

/// True when both the tokenizer and an ONNX model file are present locally.
pub fn model_files_available(dir: &Path) -> bool {
    let tokenizer = dir.join(BGE_M3_TOKENIZER_FILE);
    let tokenizer_ok = tokenizer
        .metadata()
        .map(|m| m.is_file() && m.len() > 0)
        .unwrap_or(false);
    tokenizer_ok && find_model_file(dir).is_some()
}

/// Download `model_quantized.onnx` and `tokenizer.json` into `dir`.
/// Runs on a dedicated thread so it is safe to call from async contexts.
pub fn download_model_files(dir: &Path) -> Result<(), String> {
    let dir = dir.to_path_buf();
    std::thread::spawn(move || download_model_files_blocking(&dir))
        .join()
        .map_err(|_| "bge-m3 download thread panicked".to_string())?
}

fn download_model_files_blocking(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("create model dir {}: {e}", dir.display()))?;
    let files = [
        (
            BGE_M3_TOKENIZER_FILE,
            format!("https://huggingface.co/{BGE_M3_HF_REPO}/resolve/main/{BGE_M3_TOKENIZER_FILE}"),
        ),
        (
            BGE_M3_MODEL_FILE,
            format!(
                "https://huggingface.co/{BGE_M3_HF_REPO}/resolve/main/onnx/{BGE_M3_MODEL_FILE}"
            ),
        ),
    ];
    let client = reqwest::blocking::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(1800))
        .user_agent("ztmcp/bge-m3")
        .build()
        .map_err(|e| format!("http client: {e}"))?;
    for (name, url) in files {
        let target = dir.join(name);
        if target
            .metadata()
            .map(|m| m.is_file() && m.len() > 0)
            .unwrap_or(false)
        {
            continue;
        }
        let part = dir.join(format!("{name}.part"));
        let mut response = client
            .get(&url)
            .send()
            .and_then(|r| r.error_for_status())
            .map_err(|e| format!("download {url}: {e}"))?;
        let mut file = File::create(&part).map_err(|e| format!("create {}: {e}", part.display()))?;
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = response
                .read(&mut buf)
                .map_err(|e| format!("read {url}: {e}"))?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n])
                .map_err(|e| format!("write {}: {e}", part.display()))?;
        }
        file.flush()
            .map_err(|e| format!("flush {}: {e}", part.display()))?;
        drop(file);
        std::fs::rename(&part, &target)
            .map_err(|e| format!("rename {}: {e}", target.display()))?;
    }
    if model_files_available(dir) {
        Ok(())
    } else {
        Err(format!(
            "bge-m3 model files are incomplete in {}",
            dir.display()
        ))
    }
}

struct LoadedModel {
    tokenizer: Tokenizer,
    session: Mutex<Session>,
    max_seq_len: usize,
    pad_id: i64,
}

enum LoadedState {
    Ready(LoadedModel),
    Fallback(HashingEmbedder),
}

/// Lazy `ChunkEmbedder` backed by `BAAI/bge-m3` (ONNX Runtime CPU INT8).
pub struct BgeM3Embedder {
    config: BgeM3Config,
    has_weights: AtomicBool,
    state: OnceLock<LoadedState>,
}

impl BgeM3Embedder {
    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        let mut config = BgeM3Config::from_env();
        config.model_dir = model_dir.into();
        Self::with_config(config)
    }

    pub fn with_config(config: BgeM3Config) -> Self {
        let has_weights = model_files_available(&config.model_dir);
        Self {
            config,
            has_weights: AtomicBool::new(has_weights),
            state: OnceLock::new(),
        }
    }

    pub fn from_env() -> Self {
        Self::with_config(BgeM3Config::from_env())
    }

    /// Returns `None` when local weights are missing (and auto-download is
    /// disabled or failed), allowing the caller to fall back to
    /// [`HashingEmbedder`] without constructing an ONNX embedder.
    pub fn from_env_if_available() -> Option<Self> {
        let config = BgeM3Config::from_env();
        if !model_files_available(&config.model_dir) && config.auto_download {
            if let Err(err) = download_model_files(&config.model_dir) {
                eprintln!("[ztmcp bge-m3] auto-download failed: {err}");
                return None;
            }
        }
        if model_files_available(&config.model_dir) {
            Some(Self::with_config(config))
        } else {
            None
        }
    }

    /// Process-wide lazy embedder shared by all `BrowserSession`s. The ONNX
    /// session is created once on the first `embed_batch` call.
    ///
    /// The `SHARED` OnceLock only reads local metadata (no network, no other
    /// OnceLock initializer). Optional model download and ONNX loading happen
    /// inside the per-embedder `state` cell on demand, avoiding nested reverse
    /// lock order between the shared embedder and the HTTP client.
    pub fn shared_default() -> Option<Arc<Self>> {
        static SHARED: OnceLock<Option<Arc<BgeM3Embedder>>> = OnceLock::new();
        SHARED
            .get_or_init(|| {
                let config = BgeM3Config::from_env();
                if model_files_available(&config.model_dir) || config.auto_download {
                    Some(Arc::new(Self::with_config(config)))
                } else {
                    None
                }
            })
            .clone()
    }

    pub fn model_dir(&self) -> &Path {
        &self.config.model_dir
    }

    pub fn weights_available(&self) -> bool {
        self.has_weights.load(Ordering::Relaxed)
    }

    /// True when an explicit env opt-in allows downloading missing weights.
    pub fn auto_download_enabled(&self) -> bool {
        self.config.auto_download
    }

    /// True once the ONNX session (or the hashing fallback) was initialized.
    pub fn is_initialized(&self) -> bool {
        self.state.get().is_some()
    }

    /// True only when the ONNX model itself was loaded (not the fallback).
    pub fn is_model_loaded(&self) -> bool {
        matches!(self.state.get(), Some(LoadedState::Ready(_)))
    }

    fn loaded_state(&self) -> &LoadedState {
        self.state.get_or_init(|| {
            if !self.weights_available() && self.config.auto_download {
                if let Err(err) = download_model_files(&self.config.model_dir) {
                    eprintln!("[ztmcp bge-m3] auto-download failed: {err}");
                } else if model_files_available(&self.config.model_dir) {
                    self.has_weights.store(true, Ordering::Relaxed);
                }
            }
            if !self.weights_available() {
                eprintln!(
                    "[ztmcp bge-m3] weights not found in {}; using hashing fallback",
                    self.config.model_dir.display()
                );
                return LoadedState::Fallback(HashingEmbedder::new(BGE_M3_DIMENSIONS));
            }
            match load_model(&self.config) {
                Ok(model) => LoadedState::Ready(model),
                Err(err) => {
                    eprintln!(
                        "[ztmcp bge-m3] failed to load model from {}: {err}; using hashing fallback",
                        self.config.model_dir.display()
                    );
                    LoadedState::Fallback(HashingEmbedder::new(BGE_M3_DIMENSIONS))
                }
            }
        })
    }
}

fn load_model(config: &BgeM3Config) -> Result<LoadedModel, String> {
    let tokenizer_path = config.model_dir.join(BGE_M3_TOKENIZER_FILE);
    let tokenizer = Tokenizer::from_file(&tokenizer_path)
        .map_err(|e| format!("tokenizer load {}: {e}", tokenizer_path.display()))?;
    let model_path = find_model_file(&config.model_dir)
        .ok_or_else(|| format!("no ONNX model file in {}", config.model_dir.display()))?;
    let session = Session::builder()
        .map_err(|e| format!("ort builder: {e}"))?
        .with_execution_providers([CPUExecutionProvider::default().build()])
        .map_err(|e| format!("ort CPU provider: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("ort optimization level: {e}"))?
        .with_intra_threads(config.intra_threads)
        .map_err(|e| format!("ort intra threads: {e}"))?
        .with_inter_threads(1)
        .map_err(|e| format!("ort inter threads: {e}"))?
        .commit_from_file(&model_path)
        .map_err(|e| format!("onnx session {}: {e}", model_path.display()))?;
    let pad_id = tokenizer
        .token_to_id("<pad>")
        .map(|id| id as i64)
        .unwrap_or(1);
    Ok(LoadedModel {
        tokenizer,
        session: Mutex::new(session),
        max_seq_len: config.max_seq_len.max(8),
        pad_id,
    })
}

impl LoadedModel {
    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, String> {
        let mut out = Vec::with_capacity(texts.len());
        let mut session = self
            .session
            .lock()
            .map_err(|_| "bge-m3 session mutex poisoned".to_string())?;
        for chunk in texts.chunks(INTERNAL_MICRO_BATCH) {
            let mut ids_batch: Vec<Vec<i64>> = Vec::with_capacity(chunk.len());
            let mut max_len = 0usize;
            for text in chunk {
                let encoding = self
                    .tokenizer
                    .encode(text.as_str(), true)
                    .map_err(|e| format!("tokenize failed: {e}"))?;
                let mut ids: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
                if ids.is_empty() {
                    ids.push(self.pad_id);
                }
                if ids.len() > self.max_seq_len {
                    let last = *ids.last().unwrap_or(&self.pad_id);
                    ids.truncate(self.max_seq_len);
                    if let Some(slot) = ids.last_mut() {
                        *slot = last;
                    }
                }
                max_len = max_len.max(ids.len());
                ids_batch.push(ids);
            }
            let batch = ids_batch.len();
            let seq_len = max_len.max(1);
            let mut input_ids = vec![self.pad_id; batch * seq_len];
            let mut attention_mask = vec![0i64; batch * seq_len];
            for (b, ids) in ids_batch.iter().enumerate() {
                let offset = b * seq_len;
                for (i, id) in ids.iter().enumerate() {
                    input_ids[offset + i] = *id;
                    attention_mask[offset + i] = 1;
                }
            }
            let ids_tensor = Tensor::from_array(([batch, seq_len], input_ids))
                .map_err(|e| format!("input_ids tensor: {e}"))?;
            let mask_tensor = Tensor::from_array(([batch, seq_len], attention_mask))
                .map_err(|e| format!("attention_mask tensor: {e}"))?;
            let outputs = session
                .run(ort::inputs! {
                    "input_ids" => ids_tensor,
                    "attention_mask" => mask_tensor
                })
                .map_err(|e| format!("onnx inference failed: {e}"))?;
            let (_shape, data) = outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("output extract: {e}"))?;
            let expected = batch * seq_len * BGE_M3_DIMENSIONS;
            if data.len() < expected {
                return Err(format!(
                    "unexpected bge-m3 output length {} (expected >= {expected})",
                    data.len()
                ));
            }
            for b in 0..batch {
                let start = b * seq_len * BGE_M3_DIMENSIONS;
                let mut vector = data[start..start + BGE_M3_DIMENSIONS].to_vec();
                l2_normalize(&mut vector);
                out.push(vector);
            }
        }
        Ok(out)
    }
}

fn l2_normalize(vector: &mut [f32]) {
    let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        for value in vector.iter_mut() {
            *value /= norm;
        }
    }
}

impl ChunkEmbedder for BgeM3Embedder {
    fn model_id(&self) -> &str {
        if self.weights_available() {
            BGE_M3_MODEL_ID
        } else {
            FALLBACK_MODEL_ID
        }
    }

    fn dimensions(&self) -> usize {
        BGE_M3_DIMENSIONS
    }

    fn embed_batch(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, String> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        match self.loaded_state() {
            LoadedState::Fallback(fallback) => fallback.embed_batch(texts),
            LoadedState::Ready(model) => model.embed_batch(texts),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rag::pipeline::{cosine_similarity, RagChunk, RagIndex};
    use std::time::Instant;

    fn current_rss_kb() -> Option<u64> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                return rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<u64>().ok());
            }
        }
        None
    }

    #[test]
    fn missing_weights_fall_back_to_hashing_1024() {
        let missing = std::env::temp_dir().join(format!(
            "ztmcp-bge-m3-missing-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&missing);
        let embedder = BgeM3Embedder::new(&missing);
        assert!(!embedder.weights_available());
        assert_eq!(embedder.model_id(), FALLBACK_MODEL_ID);
        assert_eq!(embedder.dimensions(), BGE_M3_DIMENSIONS);
        let vectors = embedder
            .embed_batch(&["semantic fallback check".to_string()])
            .unwrap();
        assert_eq!(vectors.len(), 1);
        assert_eq!(vectors[0].len(), BGE_M3_DIMENSIONS);
        let norm = vectors[0].iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "norm={norm}");
    }

    #[test]
    fn bge_m3_semantic_ranking_synonyms_ru_en() {
        let dir = resolve_model_dir();
        if !model_files_available(&dir) {
            if env_non_empty("ZTMCP_BGE_M3_REQUIRE").is_some() {
                panic!(
                    "ZTMCP_BGE_M3_REQUIRE is set but model files are missing in {}",
                    dir.display()
                );
            }
            eprintln!(
                "skip bge_m3_semantic_ranking_synonyms_ru_en: model files missing in {}",
                dir.display()
            );
            return;
        }
        let embedder = BgeM3Embedder::new(&dir);
        assert!(embedder.weights_available());
        assert!(!embedder.is_initialized(), "model must load lazily");

        let rss_before = current_rss_kb();
        let chunks = vec![
            // 0: relevant English chunk (no literal overlap with the query).
            "Patch the punctured inner tube, reinstall the wheel and inflate it after replacing the valve."
                .to_string(),
            // 1: unrelated English chunk.
            "The central bank raised interest rates and the stock market fell sharply."
                .to_string(),
            // 2: relevant Russian chunk (no literal overlap with the query).
            "Нарежьте овощи, добавьте томатную пасту и варите бульон на медленном огне."
                .to_string(),
            // 3: unrelated Russian chunk.
            "Центральный банк повысил ключевую ставку, фондовый рынок упал."
                .to_string(),
        ];

        let started = Instant::now();
        let vectors = embedder.embed_batch(&chunks).unwrap();
        let batch_elapsed = started.elapsed();
        let rss_after = current_rss_kb();
        assert!(embedder.is_model_loaded(), "ONNX model should be loaded");
        assert_eq!(vectors.len(), chunks.len());
        for vector in &vectors {
            assert_eq!(vector.len(), BGE_M3_DIMENSIONS);
            let norm = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-3, "norm={norm}");
        }
        let warm_started = Instant::now();
        let warm_vectors = embedder.embed_batch(&chunks).unwrap();
        let warm_batch_elapsed = warm_started.elapsed();
        assert_eq!(warm_vectors.len(), chunks.len());

        let chunks_with_embeddings: Vec<RagChunk> = chunks
            .iter()
            .zip(vectors.iter())
            .enumerate()
            .map(|(id, (text, embedding))| RagChunk {
                id,
                text: text.clone(),
                embedding: Some(embedding.clone()),
            })
            .collect();
        let index = RagIndex::from_chunks(chunks_with_embeddings);

        let cases = [
            ("how to fix a flat bicycle tire", 0usize, 1usize),
            ("как сварить наваристый суп из свёклы, капусты", 2usize, 3usize),
        ];
        for (query, expected_id, irrelevant_id) in cases {
            let query_tokens: std::collections::HashSet<String> =
                crate::rag::tokenize(query).into_iter().collect();
            let relevant_tokens: std::collections::HashSet<String> =
                crate::rag::tokenize(&chunks[expected_id]).into_iter().collect();
            assert!(
                query_tokens.is_disjoint(&relevant_tokens),
                "query and relevant chunk must not share literal tokens: query={query_tokens:?} chunk={relevant_tokens:?}"
            );
            let query_started = Instant::now();
            let query_vector = embedder
                .embed_batch(&[query.to_string()])
                .unwrap()
                .remove(0);
            let query_elapsed = query_started.elapsed();
            let relevant_cos =
                cosine_similarity(&query_vector, vectors[expected_id].as_slice());
            let irrelevant_cos =
                cosine_similarity(&query_vector, vectors[irrelevant_id].as_slice());
            let ranked = index.rank(query, Some(&query_vector), 2, 60.0);
            assert_eq!(
                ranked[0].id, expected_id,
                "query={query:?} expected chunk {expected_id}, got {:?}",
                ranked
            );
            assert!(
                relevant_cos > irrelevant_cos,
                "query={query:?} relevant_cos={relevant_cos:.4} irrelevant_cos={irrelevant_cos:.4}"
            );
            eprintln!(
                "bge-m3 semantic query={query:?} top={} relevant_cos={relevant_cos:.4} irrelevant_cos={irrelevant_cos:.4} query_ms={:.1}",
                ranked[0].id,
                query_elapsed.as_secs_f64() * 1000.0
            );
        }
        let rss_delta_mb = rss_before
            .zip(rss_after)
            .map(|(b, a)| (a.saturating_sub(b)) as f64 / 1024.0);
        eprintln!(
            "bge-m3 loaded: dims={} batch={} batch_ms={:.1} warm_batch_ms={:.1} rss_before_kb={:?} rss_after_kb={:?} rss_delta_mb={:?}",
            BGE_M3_DIMENSIONS,
            chunks.len(),
            batch_elapsed.as_secs_f64() * 1000.0,
            warm_batch_elapsed.as_secs_f64() * 1000.0,
            rss_before,
            rss_after,
            rss_delta_mb
        );
    }
}

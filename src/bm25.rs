use std::collections::{HashMap, HashSet};

const BM25_K1: f64 = 1.2;
const BM25_B: f64 = 0.75;

/// Lexical tokenizer: unicode alphanumeric terms, lowercase, length >= 2.
pub fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.chars().count() >= 2)
        .map(|t| t.to_lowercase())
        .collect()
}

/// In-memory BM25 index over a fixed set of documents (chunks/fragments).
///
/// Tokens are stored as compact `u32` term ids (shared vocabulary + postings
/// lists) instead of owned `String`s per token; this keeps large cached
/// repository indexes memory-feasible and lets `search` visit only matching
/// documents via postings.
#[derive(Debug, Clone)]
pub struct Bm25Index {
    vocab: HashMap<String, u32>,
    postings: Vec<Vec<u32>>,
    doc_terms: Vec<Vec<u32>>,
    doc_lens: Vec<usize>,
    avgdl: f64,
}

impl Bm25Index {
    pub fn new(documents: &[String]) -> Self {
        Self::from_documents(documents.iter().cloned())
    }

    /// Build an index lazily from an iterator of documents without keeping a
    /// separate `Vec<String>` of all tokenized texts alive.
    pub fn from_documents<I>(documents: I) -> Self
    where
        I: IntoIterator<Item = String>,
    {
        let mut vocab: HashMap<String, u32> = HashMap::new();
        let mut postings: Vec<Vec<u32>> = Vec::new();
        let mut doc_terms: Vec<Vec<u32>> = Vec::new();
        let mut doc_lens: Vec<usize> = Vec::new();
        let mut total_len = 0usize;

        for (doc_idx, doc) in documents.into_iter().enumerate() {
            let terms = tokenize(&doc);
            let len = terms.len();
            total_len += len;
            doc_lens.push(len);
            let mut ids = Vec::with_capacity(len);
            let mut unique: HashSet<u32> = HashSet::new();
            for term in terms {
                let id = if let Some(&id) = vocab.get(&term) {
                    id
                } else {
                    let id = postings.len() as u32;
                    vocab.insert(term, id);
                    postings.push(Vec::new());
                    id
                };
                ids.push(id);
                if unique.insert(id) {
                    postings[id as usize].push(doc_idx as u32);
                }
            }
            doc_terms.push(ids);
        }

        let avgdl = if doc_lens.is_empty() {
            0.0
        } else {
            total_len as f64 / doc_lens.len() as f64
        };

        Self {
            vocab,
            postings,
            doc_terms,
            doc_lens,
            avgdl,
        }
    }

    pub fn len(&self) -> usize {
        self.doc_terms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.doc_terms.is_empty()
    }

    pub fn score(&self, query: &str, doc_idx: usize) -> f64 {
        if doc_idx >= self.doc_terms.len() || self.avgdl == 0.0 {
            return 0.0;
        }
        let terms = &self.doc_terms[doc_idx];
        let dl = self.doc_lens[doc_idx] as f64;
        let n = self.doc_terms.len() as f64;

        let mut tf_cache: HashMap<u32, f64> = HashMap::new();
        let mut score = 0.0;
        for q in tokenize(query) {
            let Some(&id) = self.vocab.get(&q) else {
                continue;
            };
            let tf = *tf_cache
                .entry(id)
                .or_insert_with(|| terms.iter().filter(|&&t| t == id).count() as f64);
            if tf == 0.0 {
                continue;
            }
            let df = self.postings[id as usize].len() as f64;
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            let denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * dl / self.avgdl);
            score += idf * (tf * (BM25_K1 + 1.0)) / denom;
        }
        score
    }

    /// Returns all documents with a positive score, best first.
    pub fn search(&self, query: &str) -> Vec<(usize, f64)> {
        if self.avgdl == 0.0 {
            return Vec::new();
        }
        let tokens = tokenize(query);
        if tokens.is_empty() {
            return Vec::new();
        }
        let n = self.doc_terms.len() as f64;
        let mut scores: HashMap<usize, f64> = HashMap::new();
        for q in tokens {
            let Some(&id) = self.vocab.get(&q) else {
                continue;
            };
            let df = self.postings[id as usize].len() as f64;
            if df == 0.0 {
                continue;
            }
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            for &doc in &self.postings[id as usize] {
                let doc_idx = doc as usize;
                let tf = self.doc_terms[doc_idx]
                    .iter()
                    .filter(|&&t| t == id)
                    .count() as f64;
                let dl = self.doc_lens[doc_idx] as f64;
                let denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * dl / self.avgdl);
                *scores.entry(doc_idx).or_insert(0.0) +=
                    idf * (tf * (BM25_K1 + 1.0)) / denom;
            }
        }
        let mut ranked: Vec<(usize, f64)> = scores
            .into_iter()
            .filter(|(_, score)| *score > 0.0)
            .collect();
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        ranked
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bm25_ranks_relevant_document_first() {
        let docs = vec![
            "Rust async runtime tokio channels".to_string(),
            "Cooking recipe with tomatoes and basil".to_string(),
            "Headless browser dom arena extraction in Rust".to_string(),
        ];
        let index = Bm25Index::new(&docs);
        let ranked = index.search("rust arena browser");
        assert_eq!(ranked[0].0, 2);
        assert!(ranked[0].1 > 0.0);
        assert!(!index.search("nonexistentterm").iter().any(|(i, _)| *i == 1));
    }

    #[test]
    fn bm25_empty_index_is_safe() {
        let index = Bm25Index::new(&[]);
        assert!(index.is_empty());
        assert!(index.search("rust").is_empty());
        assert_eq!(index.score("rust", 0), 0.0);
    }

    #[test]
    fn bm25_from_documents_matches_new_and_handles_duplicate_terms() {
        let docs = vec![
            "cache cache page ttl".to_string(),
            "unrelated text".to_string(),
        ];
        let a = Bm25Index::new(&docs);
        let b = Bm25Index::from_documents(docs.clone());
        assert_eq!(a.search("cache page"), b.search("cache page"));
        assert_eq!(a.score("cache cache", 0), b.score("cache cache", 0));
        assert_eq!(a.len(), 2);
    }
}

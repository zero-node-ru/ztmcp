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

/// In-memory BM25 index over a fixed set of documents (chunks).
#[derive(Debug, Clone)]
pub struct Bm25Index {
    doc_terms: Vec<Vec<String>>,
    doc_freq: HashMap<String, usize>,
    doc_lens: Vec<usize>,
    avgdl: f64,
}

impl Bm25Index {
    pub fn new(documents: &[String]) -> Self {
        let mut doc_terms = Vec::with_capacity(documents.len());
        let mut doc_freq: HashMap<String, usize> = HashMap::new();
        let mut doc_lens = Vec::with_capacity(documents.len());
        let mut total_len = 0usize;

        for doc in documents {
            let terms = tokenize(doc);
            let len = terms.len();
            total_len += len;
            doc_lens.push(len);
            let unique: HashSet<&String> = terms.iter().collect();
            for term in unique {
                *doc_freq.entry(term.clone()).or_insert(0) += 1;
            }
            doc_terms.push(terms);
        }

        let avgdl = if documents.is_empty() {
            0.0
        } else {
            total_len as f64 / documents.len() as f64
        };

        Self {
            doc_terms,
            doc_freq,
            doc_lens,
            avgdl,
        }
    }

    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.doc_terms.len()
    }

    #[allow(dead_code)]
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

        let mut term_freq: HashMap<&str, f64> = HashMap::new();
        for t in terms {
            *term_freq.entry(t.as_str()).or_insert(0.0) += 1.0;
        }

        let mut score = 0.0;
        for q in tokenize(query) {
            let tf = match term_freq.get(q.as_str()) {
                Some(v) => *v,
                None => continue,
            };
            let df = self.doc_freq.get(&q).copied().unwrap_or(0) as f64;
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            let denom = tf + BM25_K1 * (1.0 - BM25_B + BM25_B * dl / self.avgdl);
            score += idf * (tf * (BM25_K1 + 1.0)) / denom;
        }
        score
    }

    /// Returns all documents with a positive score, best first.
    pub fn search(&self, query: &str) -> Vec<(usize, f64)> {
        let mut ranked: Vec<(usize, f64)> = (0..self.doc_terms.len())
            .map(|i| (i, self.score(query, i)))
            .filter(|(_, s)| *s > 0.0)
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
}

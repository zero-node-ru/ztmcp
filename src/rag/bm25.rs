//! Re-export of the dependency-free BM25 index shared between the web RAG
//! pipeline (`web-rag`) and the in-RAM source code search (`fs_rag`).

pub use crate::bm25::{tokenize, Bm25Index};

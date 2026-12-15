use super::pipeline::{build_index_from_stream, HashingEmbedder, RagIndex, StreamConfig};
use super::{ArenaTextExtractor, ChunkEmbedder};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;

/// Pure-Rust fallback extractor until Obscura's zero-copy `dom` arena extractor
/// is linked behind the `web-rag` feature.
#[derive(Debug, Default, Clone)]
pub struct SimpleHtmlExtractor;

impl ArenaTextExtractor for SimpleHtmlExtractor {
    fn extract_text(&self, raw: &str) -> Vec<String> {
        let without_blocks = strip_tag_blocks(raw, "script");
        let without_blocks = strip_tag_blocks(&without_blocks, "style");
        let without_blocks = strip_tag_blocks(&without_blocks, "noscript");

        let mut text = String::with_capacity(without_blocks.len() / 2);
        let mut in_tag = false;
        for ch in without_blocks.chars() {
            match ch {
                '<' => in_tag = true,
                '>' => {
                    in_tag = false;
                    text.push(' ');
                }
                _ if !in_tag => text.push(ch),
                _ => {}
            }
        }
        let decoded = decode_entities(&text);
        let collapsed = decoded.split_whitespace().collect::<Vec<_>>().join(" ");
        if collapsed.is_empty() {
            Vec::new()
        } else {
            vec![collapsed]
        }
    }
}

fn strip_tag_blocks(input: &str, tag: &str) -> String {
    let lower = input.to_ascii_lowercase();
    let open = format!("<{}", tag);
    let close = format!("</{}", tag);
    let mut out = String::with_capacity(input.len());
    let mut cursor = 0usize;
    while let Some(rel_start) = lower[cursor..].find(&open) {
        let start = cursor + rel_start;
        out.push_str(&input[cursor..start]);
        let end = lower[start..]
            .find(&close)
            .and_then(|rel| lower[start + rel..].find('>').map(|gt| start + rel + gt + 1))
            .unwrap_or(input.len());
        cursor = end;
        if cursor >= input.len() {
            break;
        }
    }
    if cursor < input.len() {
        out.push_str(&input[cursor..]);
    }
    out
}

fn decode_entities(text: &str) -> String {
    text.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
}

/// Fetch a web page and filter its content in RAM with BM25 + embedding RRF.
/// Returns a compact, token-efficient summary of the top matching chunks.
pub fn fetch_and_filter(url: &str, query: &str) -> Result<String, String> {
    let url = url.to_string();
    let query = query.to_string();
    let fut = async move { fetch_and_filter_async(&url, &query).await };
    block_on(fut)?
}

async fn fetch_and_filter_async(url: &str, query: &str) -> Result<String, String> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(20))
        .build()
        .map_err(|e| format!("http client init failed: {}", e))?;
    let response = client
        .get(url)
        .send()
        .await
        .map_err(|e| format!("web_fetch request failed: {}", e))?;
    if !response.status().is_success() {
        return Err(format!("web_fetch HTTP {}", response.status()));
    }
    let body = response
        .text()
        .await
        .map_err(|e| format!("web_fetch body read failed: {}", e))?;
    let body_bytes = body.len();

    let extractor: Arc<dyn ArenaTextExtractor> = Arc::new(SimpleHtmlExtractor);
    let embedder: Arc<dyn ChunkEmbedder> = Arc::new(HashingEmbedder::default());
    let (tx, rx) = mpsc::channel::<String>(4);
    let body_for_stream = body;
    tokio::spawn(async move {
        let _ = tx.send(body_for_stream).await;
    });

    let cfg = StreamConfig::default();
    let index = build_index_from_stream(extractor, embedder.clone(), rx, cfg).await?;
    if index.is_empty() {
        return Err("web_fetch: no readable text extracted".to_string());
    }

    let effective_query = if query.trim().is_empty() { "main content" } else { query.trim() };
    let query_embedding = embedder
        .embed_batch(&[effective_query.to_string()])?
        .into_iter()
        .next();
    let mut ranked = index.rank(effective_query, query_embedding.as_deref(), 5, 60.0);
    if ranked.is_empty() {
        ranked = fallback_top_chunks(&index, 5);
    }

    Ok(format_web_results(url, body_bytes, effective_query, &ranked))
}

fn fallback_top_chunks(index: &RagIndex, top_k: usize) -> Vec<super::pipeline::RankedChunk> {
    index
        .chunks()
        .iter()
        .take(top_k)
        .map(|c| super::pipeline::RankedChunk {
            id: c.id,
            text: c.text.clone(),
            fusion_score: 0.0,
            bm25_score: 0.0,
            dense_score: 0.0,
        })
        .collect()
}

fn format_web_results(
    url: &str,
    body_bytes: usize,
    query: &str,
    ranked: &[super::pipeline::RankedChunk],
) -> String {
    let mut out = format!(
        "web_fetch {} ({} bytes fetched) query=\"{}\" top={}:\n",
        url,
        body_bytes,
        query,
        ranked.len()
    );
    for (i, item) in ranked.iter().enumerate() {
        let snippet: String = item.text.chars().take(600).collect();
        out.push_str(&format!(
            "{}. [rrf={:.4} bm25={:.2} dense={:.2}] {}\n",
            i + 1,
            item.fusion_score,
            item.bm25_score,
            item.dense_score,
            snippet
        ));
    }
    out
}

pub(crate) fn block_on<F>(fut: F) -> Result<F::Output, String>
where
    F: std::future::Future + Send + 'static,
    F::Output: Send + 'static,
{
    match tokio::runtime::Handle::try_current() {
        Ok(handle) => {
            if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread {
                Ok(tokio::task::block_in_place(|| handle.block_on(fut)))
            } else {
                std::thread::spawn(move || {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .expect("failed to build tokio runtime");
                    rt.block_on(fut)
                })
                .join()
                .map_err(|_| "web_fetch worker thread panicked".to_string())
            }
        }
        Err(_) => {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| e.to_string())?;
            Ok(rt.block_on(fut))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn html_extractor_strips_tags_scripts_and_entities() {
        let html = "<html><head><style>body{color:red}</style><script>alert(1)</script></head>\
                    <body><h1>Hello &amp; Rust</h1><p>Clean   text&nbsp;here</p></body></html>";
        let blocks = SimpleHtmlExtractor.extract_text(html);
        assert_eq!(blocks.len(), 1);
        assert!(blocks[0].contains("Hello & Rust"));
        assert!(blocks[0].contains("Clean text here"));
        assert!(!blocks[0].contains("alert"));
        assert!(!blocks[0].contains("color:red"));
    }
}

use super::dom::{parse_html, TextBlock};
use super::js::{extract_embedded_data_from_arena, EmbeddedData, EmbeddedKind};
use super::net::{HttpClient, NetConfig};
use crate::rag::pipeline::{
    build_index_from_stream, HashingEmbedder, RagIndex, RankedChunk, StreamConfig,
};
use crate::rag::{ArenaTextExtractor, ChunkEmbedder};
use std::collections::BTreeMap;
use std::sync::Arc;
use tokio::sync::mpsc;

pub struct BrowserSession {
    client: HttpClient,
    cookies: BTreeMap<String, String>,
    history: Vec<String>,
    embedder: Arc<dyn ChunkEmbedder>,
}

#[derive(Debug, Clone)]
pub struct ParsedPage {
    pub final_url: String,
    pub fetched_bytes: usize,
    pub truncated: bool,
    pub blocks: Vec<TextBlock>,
    pub embedded: Vec<EmbeddedData>,
}

impl ParsedPage {
    /// Parse an in-memory HTML document through Obscura DOM/JS extraction.
    pub fn from_html(url: &str, html: &str) -> Self {
        let arena = parse_html(html);
        let blocks = arena.extract_blocks();
        let embedded = extract_embedded_data_from_arena(&arena);
        Self {
            final_url: url.to_string(),
            fetched_bytes: html.len(),
            truncated: false,
            blocks,
            embedded,
        }
    }

    pub fn stream_items(&self) -> Vec<String> {
        let mut items: Vec<String> = self
            .blocks
            .iter()
            .map(TextBlock::render)
            .filter(|s| !s.trim().is_empty())
            .collect();
        // JSON-LD mirrors article metadata that is already present in the DOM.
        // Once real text blocks exist, feeding the raw `ld+json` dump into RAG
        // only adds boilerplate (`@type`, `headline`, ...) to `<REP>`.
        let has_text_blocks = !items.is_empty();
        for data in &self.embedded {
            if has_text_blocks && data.kind == EmbeddedKind::JsonLd {
                continue;
            }
            let text = data.searchable_text();
            if !text.trim().is_empty() {
                items.push(text);
            }
        }
        items
    }
}

#[derive(Debug, Clone, Default)]
pub struct PageStats {
    pub final_url: String,
    pub fetched_bytes: usize,
    pub blocks: usize,
    pub embedded: usize,
    pub truncated: bool,
}

#[derive(Debug, Default, Clone)]
struct PassthroughTextExtractor;

impl ArenaTextExtractor for PassthroughTextExtractor {
    fn extract_text(&self, raw: &str) -> Vec<String> {
        if raw.trim().is_empty() {
            Vec::new()
        } else {
            vec![raw.to_string()]
        }
    }
}

impl BrowserSession {
    pub fn new() -> Result<Self, String> {
        Self::with_config(NetConfig::default())
    }

    pub fn with_config(cfg: NetConfig) -> Result<Self, String> {
        Self::with_config_and_embedder(cfg, Arc::new(HashingEmbedder::default()))
    }

    /// Inject a custom embedder (for example a lazy-loaded `bge-m3`) without
    /// touching the browser/filtering logic.
    pub fn with_embedder(embedder: Arc<dyn ChunkEmbedder>) -> Result<Self, String> {
        Self::with_config_and_embedder(NetConfig::default(), embedder)
    }

    pub fn with_config_and_embedder(
        cfg: NetConfig,
        embedder: Arc<dyn ChunkEmbedder>,
    ) -> Result<Self, String> {
        Ok(Self {
            client: HttpClient::new(cfg)?,
            cookies: BTreeMap::new(),
            history: Vec::new(),
            embedder,
        })
    }

    pub fn cookies(&self) -> &BTreeMap<String, String> {
        &self.cookies
    }

    pub fn history(&self) -> &[String] {
        &self.history
    }

    pub fn clear_state(&mut self) {
        self.cookies.clear();
        self.history.clear();
    }

    fn cookie_header(&self) -> Option<String> {
        if self.cookies.is_empty() {
            return None;
        }
        Some(
            self.cookies
                .iter()
                .map(|(k, v)| format!("{}={}", k, v))
                .collect::<Vec<_>>()
                .join("; "),
        )
    }

    fn store_cookies(&mut self, set_cookies: &[String]) {
        for raw in set_cookies {
            let first = raw.split(';').next().unwrap_or("").trim();
            if let Some((name, value)) = first.split_once('=') {
                let name = name.trim();
                let value = value.trim();
                if !name.is_empty() {
                    if value.is_empty() {
                        self.cookies.remove(name);
                    } else {
                        self.cookies.insert(name.to_string(), value.to_string());
                    }
                }
            }
        }
    }

    /// Fetch, parse DOM/JS and return a parsed page without filtering.
    pub async fn fetch_page(&mut self, url: &str) -> Result<ParsedPage, String> {
        let cookie_header = self.cookie_header();
        let response = self.client.fetch(url, cookie_header.as_deref()).await?;
        self.store_cookies(&response.set_cookies);

        if !(200..300).contains(&response.status) {
            return Err(format!(
                "web_fetch HTTP {} for {}",
                response.status, response.final_url
            ));
        }

        self.history.push(response.final_url.clone());
        let arena = parse_html(&response.body);
        let blocks = arena.extract_blocks();
        let embedded = extract_embedded_data_from_arena(&arena);
        Ok(ParsedPage {
            final_url: response.final_url,
            fetched_bytes: response.bytes_received,
            truncated: response.truncated,
            blocks,
            embedded,
        })
    }

    /// Fetch a page and stream extracted text/JS nodes into the RAG channel.
    pub async fn fetch_and_stream(
        &mut self,
        url: &str,
        tx: mpsc::Sender<String>,
    ) -> Result<PageStats, String> {
        let page = self.fetch_page(url).await?;
        let stats = PageStats {
            final_url: page.final_url.clone(),
            fetched_bytes: page.fetched_bytes,
            blocks: page.blocks.len(),
            embedded: page.embedded.len(),
            truncated: page.truncated,
        };
        for item in page.stream_items() {
            if tx.send(item).await.is_err() {
                break;
            }
        }
        Ok(stats)
    }

    pub async fn fetch_and_filter(
        &mut self,
        url: &str,
        query: &str,
        top_k: usize,
    ) -> Result<String, String> {
        let page = self.fetch_page(url).await?;
        filter_page_with_embedder(&page, query, top_k, self.embedder.clone()).await
    }
}

/// Blocking helper used by the synchronous `<CMD>` tool dispatcher.
pub fn fetch_and_filter_blocking(url: &str, query: &str) -> Result<String, String> {
    let url = url.to_string();
    let query = query.to_string();
    block_on(async move {
        let mut session = BrowserSession::new()?;
        session.fetch_and_filter(&url, &query, 5).await
    })?
}

/// Stream parsed blocks/embedded JS data via mpsc into the BM25+RRF RAG filter.
pub async fn filter_page(
    page: &ParsedPage,
    query: &str,
    top_k: usize,
) -> Result<String, String> {
    filter_page_with_embedder(
        page,
        query,
        top_k,
        Arc::new(HashingEmbedder::default()),
    )
    .await
}

async fn rank_page(
    page: &ParsedPage,
    query: &str,
    top_k: usize,
    embedder: Arc<dyn ChunkEmbedder>,
) -> Result<(usize, String, Vec<RankedChunk>), String> {
    let items = page.stream_items();
    let item_count = items.len();
    if items.is_empty() {
        return Err("web_fetch: no readable text extracted".to_string());
    }

    let (tx, rx) = mpsc::channel::<String>(64);
    tokio::spawn(async move {
        for item in items {
            if tx.send(item).await.is_err() {
                break;
            }
        }
    });

    let extractor: Arc<dyn ArenaTextExtractor> = Arc::new(PassthroughTextExtractor);
    let index = build_index_from_stream(extractor, embedder.clone(), rx, StreamConfig::default())
        .await?;
    if index.is_empty() {
        return Err("web_fetch: no readable text extracted".to_string());
    }

    let effective_query = if query.trim().is_empty() {
        "main content"
    } else {
        query.trim()
    };
    let query_embedding = embedder
        .embed_batch(&[effective_query.to_string()])?
        .into_iter()
        .next();
    let top_k = top_k.max(1);
    let mut ranked = index.rank(effective_query, query_embedding.as_deref(), top_k, 60.0);
    if ranked.is_empty() {
        ranked = fallback_top_chunks(&index, top_k);
    }
    Ok((item_count, effective_query.to_string(), ranked))
}

pub async fn filter_page_with_embedder(
    page: &ParsedPage,
    query: &str,
    top_k: usize,
    embedder: Arc<dyn ChunkEmbedder>,
) -> Result<String, String> {
    let (item_count, effective_query, ranked) = rank_page(page, query, top_k, embedder).await?;
    Ok(format_results(page, item_count, &effective_query, &ranked))
}

/// Return only the top-ranked clean chunk texts after in-RAM BM25+RRF filtering.
pub async fn filter_page_facts(
    page: &ParsedPage,
    query: &str,
    top_k: usize,
    embedder: Arc<dyn ChunkEmbedder>,
) -> Result<Vec<String>, String> {
    let (_, _, ranked) = rank_page(page, query, top_k, embedder).await?;
    Ok(ranked.into_iter().map(|chunk| chunk.text).collect())
}

pub fn filter_page_facts_blocking(
    page: &ParsedPage,
    query: &str,
    top_k: usize,
) -> Result<Vec<String>, String> {
    let page = page.clone();
    let query = query.to_string();
    block_on(async move {
        filter_page_facts(
            &page,
            &query,
            top_k,
            Arc::new(HashingEmbedder::default()),
        )
        .await
    })?
}

/// Offline helper: parse noisy HTML with Obscura and return only clean facts.
pub fn filter_html_facts_blocking(
    html: &str,
    query: &str,
    top_k: usize,
) -> Result<Vec<String>, String> {
    let page = ParsedPage::from_html("inline://html", html);
    filter_page_facts_blocking(&page, query, top_k)
}

/// Sync helper for harness/FFI paths: network fetch + Obscura filter -> facts.
pub fn fetch_facts_blocking(
    url: &str,
    query: &str,
    top_k: usize,
) -> Result<Vec<String>, String> {
    let url = url.to_string();
    let query = query.to_string();
    block_on(async move {
        let mut session = BrowserSession::new()?;
        let page = session.fetch_page(&url).await?;
        filter_page_facts(
            &page,
            &query,
            top_k,
            Arc::new(HashingEmbedder::default()),
        )
        .await
    })?
}

fn fallback_top_chunks(index: &RagIndex, top_k: usize) -> Vec<RankedChunk> {
    index
        .chunks()
        .iter()
        .take(top_k)
        .map(|chunk| RankedChunk {
            id: chunk.id,
            text: chunk.text.clone(),
            fusion_score: 0.0,
            bm25_score: 0.0,
            dense_score: 0.0,
        })
        .collect()
}

fn format_results(
    page: &ParsedPage,
    item_count: usize,
    query: &str,
    ranked: &[RankedChunk],
) -> String {
    let mut out = format!(
        "web_fetch {} ({} bytes, {} text/js blocks, top={}) query=\"{}\":\n",
        page.final_url,
        page.fetched_bytes,
        item_count,
        ranked.len(),
        query
    );
    for (i, item) in ranked.iter().enumerate() {
        let snippet: String = item.text.chars().take(700).collect();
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

fn block_on<F>(fut: F) -> Result<F::Output, String>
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
    use crate::obscura::dom::parse_html;
    use crate::obscura::js::extract_embedded_data_from_arena;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn parsed_from_html(url: &str, html: &str) -> ParsedPage {
        let arena = parse_html(html);
        let blocks = arena.extract_blocks();
        let embedded = extract_embedded_data_from_arena(&arena);
        ParsedPage {
            final_url: url.to_string(),
            fetched_bytes: html.len(),
            truncated: false,
            blocks,
            embedded,
        }
    }

    #[tokio::test]
    async fn filter_page_removes_noise_and_keeps_relevant_chunk() {
        let html = r#"
        <html><head>
          <script id="__NEXT_DATA__" type="application/json">
            {"props":{"pageProps":{"product":"Solar Powered Sensor","price":99}}}
          </script>
          <style>.x { display: none; }</style>
        </head><body>
          <nav><a href="/">Home Menu Noise</a></nav>
          <main>
            <h1>Solar Powered Sensor Review</h1>
            <p>This sensor measures sunlight intensity and reports over the network.</p>
            <div class="advert banner">Buy cheap shoes now!</div>
            <p>Battery life reaches two years in low power mode.</p>
          </main>
          <footer>Copyright notice</footer>
          <script>window.__INITIAL_STATE__ = {"stock": 7, "warehouse": "Berlin"};</script>
        </body></html>
        "#;
        let page = parsed_from_html("https://example.test/sensor", html);
        let answer = filter_page(&page, "solar sensor sunlight", 2).await.unwrap();
        assert!(answer.contains("Solar Powered Sensor"));
        assert!(answer.contains("sunlight"));
        assert!(answer.contains("web_fetch https://example.test/sensor"));
        assert!(!answer.contains("Home Menu Noise"));
        assert!(!answer.contains("cheap shoes"));
        assert!(!answer.contains("Copyright"));
        assert!(!answer.contains("display: none"));
    }

    #[test]
    fn suppresses_json_ld_when_text_blocks_exist() {
        let html = r#"
        <html><head>
          <script type="application/ld+json">
            {"@type":"NewsArticle","headline":"JSON-LD headline","author":"Jane Doe"}
          </script>
        </head><body>
          <article>
            <h1>Wikimedia hardware costs</h1>
            <p>Real article body about hardware and AI bot traffic.</p>
          </article>
        </body></html>
        "#;
        let page = parsed_from_html("https://example.test/article", html);
        let joined = page.stream_items().join("\n");
        assert!(joined.contains("Real article body"));
        assert!(!joined.contains("JSON-LD headline"));
        assert!(!joined.contains("@type"));
        assert!(!joined.contains("NewsArticle"));
    }

    #[test]
    fn keeps_json_ld_when_page_has_no_text_blocks() {
        let html = r#"
        <html><head>
          <script type="application/ld+json">
            {"@type":"NewsArticle","headline":"JSON-LD only headline"}
          </script>
        </head><body><div id="root"></div></body></html>
        "#;
        let page = parsed_from_html("https://example.test/spa", html);
        let joined = page.stream_items().join("\n");
        assert!(joined.contains("JSON-LD only headline"));
    }

    #[tokio::test]
    async fn browser_session_accepts_custom_embedder() {
        let embedder: Arc<dyn ChunkEmbedder> = Arc::new(HashingEmbedder::new(32));
        let session = BrowserSession::with_embedder(embedder).unwrap();
        let page = parsed_from_html(
            "https://example.test/custom",
            "<html><body><h1>Custom Embedder</h1><p>Rust sensor pipeline works with injected embedding model.</p></body></html>",
        );
        let answer = filter_page_with_embedder(
            &page,
            "custom embedder",
            1,
            session.embedder.clone(),
        )
        .await
        .unwrap();
        assert!(answer.contains("Custom Embedder"));

        let second = filter_page_with_embedder(
            &page,
            "injected embedding model",
            1,
            session.embedder.clone(),
        )
        .await
        .unwrap();
        assert!(second.contains("injected embedding model"));
    }

    #[tokio::test]
    async fn browser_session_fetches_keeps_cookies_and_streams_blocks() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            for _ in 0..2 {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = Vec::new();
                let mut buf = [0u8; 1024];
                loop {
                    let n = socket.read(&mut buf).await.unwrap();
                    if n == 0 {
                        break;
                    }
                    request.extend_from_slice(&buf[..n]);
                    if request.windows(4).any(|w| w == b"\r\n\r\n") {
                        break;
                    }
                }
                let req = String::from_utf8_lossy(&request).to_string();
                let lower = req.to_ascii_lowercase();
                assert!(lower.contains("user-agent: mozilla/5.0"));
                let body = if lower.contains("cookie: sid=abc123") {
                    "<html><body><h1>Cookie Page</h1><p>Session persisted in RAM.</p></body></html>"
                } else {
                    "<html><body><h1>First Page</h1><p>No cookie yet.</p></body></html>"
                };
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nSet-Cookie: sid=abc123; Path=/; HttpOnly\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                socket.write_all(response.as_bytes()).await.unwrap();
                let _ = socket.shutdown().await;
            }
        });

        let url = format!("http://{}/page", addr);
        let mut session = BrowserSession::new().unwrap();
        let first = session.fetch_page(&url).await.unwrap();
        assert_eq!(session.cookies().get("sid").map(String::as_str), Some("abc123"));
        assert!(first.stream_items().join(" ").contains("First Page"));

        let (tx, mut rx) = mpsc::channel::<String>(8);
        let stats = session.fetch_and_stream(&url, tx).await.unwrap();
        // Heading and its paragraph are folded into one block.
        assert_eq!(stats.blocks, 1);
        let mut streamed = Vec::new();
        while let Some(item) = rx.recv().await {
            streamed.push(item);
        }
        assert!(streamed.join(" ").contains("Cookie Page"));
        assert!(streamed.join(" ").contains("Session persisted in RAM"));
        assert_eq!(session.history().len(), 2);
        server.await.unwrap();
    }
}

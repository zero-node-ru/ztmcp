use super::dom::{
    decode_html_entities, parse_html, sanitize_extracted_text, BlockKind, TextBlock,
};
use super::js::{extract_embedded_data_from_arena, EmbeddedData, EmbeddedKind};
use super::net::{fetch_proxy_base_from_env, HttpClient, NetConfig};
use super::profile::{default_profile_path, host_of, DomainProfiles};
use crate::rag::pipeline::{
    build_index_from_stream, embed_dense_candidates, HashingEmbedder, RagIndex, RankedChunk,
    StreamConfig,
};
use crate::rag::{tokenize, ArenaTextExtractor, ChunkEmbedder};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};
use tokio::sync::mpsc;

pub struct BrowserSession {
    client: HttpClient,
    cookies: BTreeMap<String, String>,
    cookie_hosts: BTreeMap<String, String>,
    history: Vec<String>,
    embedder: Arc<dyn ChunkEmbedder>,
    render_url: Option<String>,
    fetch_proxy_url: Option<String>,
    #[cfg(test)]
    reddit_host_override: Option<String>,
}

/// Dedicated User-Agent for Reddit's lightweight `.json` endpoints; avoids the
/// anti-bot HTML challenge served to browser-like requests on some networks.
pub const REDDIT_JSON_USER_AGENT: &str = "ztmcp-reader/0.3.6";

fn render_url_from_env() -> Option<String> {
    std::env::var("ZTMCP_RENDER_URL")
        .ok()
        .map(|value| value.trim().trim_end_matches('/').to_string())
        .filter(|value| !value.is_empty())
}

const MAX_RAM_COOKIES: usize = 50;
const MAX_COOKIE_BYTES_PER_DOMAIN: usize = 4096;

fn cookies_disabled_from_env() -> bool {
    std::env::var("ZTMCP_NO_COOKIES")
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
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
        let dom_chars: usize = items.iter().map(|s| s.chars().count()).sum();
        // State variables (`__PINIA_STATE__`, `__NUXT__`, `__INITIAL_STATE__`)
        // and `__NEXT_DATA__` repeat DOM content as JSON, with HTML strings and
        // metadata keys. Keep them only as a fallback for SPA shells that render
        // almost no DOM text.
        let suppress_state = has_text_blocks && dom_chars >= 400;
        let suppress_rsc = has_text_blocks && dom_chars >= 250;
        for data in &self.embedded {
            if has_text_blocks && data.kind == EmbeddedKind::JsonLd {
                continue;
            }
            if suppress_rsc && data.kind == EmbeddedKind::RscPayload {
                continue;
            }
            if suppress_state
                && matches!(
                    data.kind,
                    EmbeddedKind::StateVariable | EmbeddedKind::NextData
                )
            {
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

impl PageStats {
    pub fn from_page(page: &ParsedPage) -> Self {
        Self {
            final_url: page.final_url.clone(),
            fetched_bytes: page.fetched_bytes,
            blocks: page.blocks.len(),
            embedded: page.embedded.len(),
            truncated: page.truncated,
        }
    }
}

/// Output budget for a `web_fetch` rep: how many top chunks and how many raw
/// bytes of clean facts may reach the model context.
pub const BASE_MAX_CHUNKS: usize = 5;
pub const BASE_MAX_BYTES: usize = 1500;
pub const WIDE_MAX_CHUNKS: usize = 9;
pub const WIDE_MAX_BYTES: usize = 3000;
pub const LIST_MAX_CHUNKS: usize = 14;
pub const LIST_MAX_BYTES: usize = 3200;
pub const ADAPTIVE_BLOCK_THRESHOLD: usize = 60;
pub const ADAPTIVE_BYTES_THRESHOLD: usize = 150_000;
pub const ADAPTIVE_TERM_THRESHOLD: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdaptiveBudget {
    pub max_chunks: usize,
    pub max_bytes: usize,
}

impl AdaptiveBudget {
    pub const fn compact() -> Self {
        Self {
            max_chunks: BASE_MAX_CHUNKS,
            max_bytes: BASE_MAX_BYTES,
        }
    }

    pub const fn wide() -> Self {
        Self {
            max_chunks: WIDE_MAX_CHUNKS,
            max_bytes: WIDE_MAX_BYTES,
        }
    }

    pub const fn list_all() -> Self {
        Self {
            max_chunks: LIST_MAX_CHUNKS,
            max_bytes: LIST_MAX_BYTES,
        }
    }

    /// Legacy fixed top-5 without a byte cap (`ZTMCP_ADAPTIVE=0`).
    pub const fn fixed_top5() -> Self {
        Self {
            max_chunks: BASE_MAX_CHUNKS,
            max_bytes: usize::MAX,
        }
    }

    /// Pure budget decision: compact `5/1500B`, or wide `9/3000B` when the
    /// page is block-rich/heavy, the query has >= 4 unique terms, or the host
    /// profile already marks this domain as large.
    pub fn select(
        blocks: usize,
        fetched_bytes: usize,
        query_terms: usize,
        domain_is_large: bool,
        adaptive_enabled: bool,
        rep_budget_bytes: Option<usize>,
    ) -> Self {
        let mut budget = if !adaptive_enabled {
            Self::fixed_top5()
        } else if blocks >= ADAPTIVE_BLOCK_THRESHOLD
            || fetched_bytes >= ADAPTIVE_BYTES_THRESHOLD
            || query_terms >= ADAPTIVE_TERM_THRESHOLD
            || domain_is_large
        {
            Self::wide()
        } else {
            Self::compact()
        };
        if let Some(bytes) = rep_budget_bytes {
            if bytes > 0 {
                budget.max_bytes = bytes;
            }
        }
        budget
    }

    /// Budget for one page, honouring `ZTMCP_ADAPTIVE` and
    /// `ZTMCP_REP_BUDGET_BYTES`.
    pub fn for_page(
        blocks: usize,
        fetched_bytes: usize,
        query: &str,
        domain_is_large: bool,
    ) -> Self {
        if is_full_list_query(query) {
            return Self::list_all();
        }
        Self::select(
            blocks,
            fetched_bytes,
            unique_query_terms(query),
            domain_is_large,
            adaptive_enabled_env(),
            rep_budget_bytes_env(),
        )
    }

    /// Short marker for the `web_fetch_zt` header, e.g. `9/3000B`.
    pub fn label(&self) -> String {
        if self.max_bytes == usize::MAX {
            format!("{}/unbounded", self.max_chunks)
        } else {
            format!("{}/{}B", self.max_chunks, self.max_bytes)
        }
    }
}

pub fn unique_query_terms(query: &str) -> usize {
    tokenize(query).into_iter().collect::<HashSet<_>>().len()
}

/// Full-list intent: asks the model-facing tool for a wider 14-chunk/3200 B
/// reply instead of the compact 5/1500 B or 9/3000 B adaptive budgets.
pub fn is_full_list_query(query: &str) -> bool {
    let normalized = query.trim_start().to_lowercase();
    ["list all", "all ", "полный список", "все "]
        .iter()
        .any(|prefix| normalized.starts_with(prefix))
}

fn adaptive_enabled_env() -> bool {
    match std::env::var("ZTMCP_ADAPTIVE") {
        Ok(value) => !matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    }
}

fn rep_budget_bytes_env() -> Option<usize> {
    std::env::var("ZTMCP_REP_BUDGET_BYTES")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|bytes| *bytes > 0)
}

fn profile_cache_path() -> PathBuf {
    std::env::var("ZTMCP_PROFILE_PATH")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(default_profile_path)
}

/// Result of an adaptive `web_fetch`: clean facts, the chosen budget and the
/// page stats used to update the domain profile.
#[derive(Debug, Clone)]
pub struct AdaptiveFacts {
    pub facts: Vec<String>,
    pub budget: AdaptiveBudget,
    pub stats: PageStats,
    pub item_count: usize,
}

/// In-RAM LRU cache of parsed pages and their chunk embeddings.
const PAGE_CACHE_CAPACITY: usize = 8;
const PAGE_CACHE_TTL: Duration = Duration::from_secs(300);
const MAX_UNIQUE_QUERIES_PER_URL: usize = 3;

#[derive(Clone)]
struct PageCacheEntry {
    page: ParsedPage,
    index: RagIndex,
    item_count: usize,
    fetched_at: Instant,
    queries: HashSet<String>,
}

enum QueryAdmission {
    Cached(PageCacheEntry),
    Fetch,
    LimitReached,
}

#[derive(Default)]
struct PageCache {
    entries: Vec<(String, PageCacheEntry)>,
}

impl PageCache {
    #[cfg(test)]
    fn get(&mut self, url: &str) -> Option<PageCacheEntry> {
        let now = Instant::now();
        let pos = self.entries.iter().position(|(key, _)| key == url)?;
        if now.duration_since(self.entries[pos].1.fetched_at) > PAGE_CACHE_TTL {
            self.entries.remove(pos);
            return None;
        }
        // Move the accessed entry to the most-recent end (LRU).
        let entry = self.entries.remove(pos);
        let cached = entry.1.clone();
        self.entries.push(entry);
        Some(cached)
    }

    /// Admit a normalized query for `url`: identical repeats reuse the cache
    /// without spending an attempt, a new unique query is admitted up to the
    /// 3-query window, and the fourth unique query is rejected.
    fn get_or_admit_query(&mut self, url: &str, query_key: &str) -> QueryAdmission {
        let now = Instant::now();
        let pos = match self.entries.iter().position(|(key, _)| key == url) {
            Some(pos) => pos,
            None => return QueryAdmission::Fetch,
        };
        if now.duration_since(self.entries[pos].1.fetched_at) > PAGE_CACHE_TTL {
            self.entries.remove(pos);
            return QueryAdmission::Fetch;
        }
        let already_seen = self.entries[pos].1.queries.contains(query_key);
        if !already_seen && self.entries[pos].1.queries.len() >= MAX_UNIQUE_QUERIES_PER_URL {
            return QueryAdmission::LimitReached;
        }
        if !already_seen {
            self.entries[pos].1.queries.insert(query_key.to_string());
        }
        let entry = self.entries.remove(pos);
        let cached = entry.1.clone();
        self.entries.push(entry);
        QueryAdmission::Cached(cached)
    }

    #[cfg(test)]
    fn put(&mut self, url: &str, page: ParsedPage, index: RagIndex, item_count: usize) {
        self.put_with_query(url, page, index, item_count, None);
    }

    fn put_with_query(
        &mut self,
        url: &str,
        page: ParsedPage,
        index: RagIndex,
        item_count: usize,
        query_key: Option<&str>,
    ) {
        self.entries.retain(|(key, _)| key != url);
        let mut queries = HashSet::new();
        if let Some(query) = query_key {
            queries.insert(query.to_string());
        }
        self.entries.push((
            url.to_string(),
            PageCacheEntry {
                page,
                index,
                item_count,
                fetched_at: Instant::now(),
                queries,
            },
        ));
        while self.entries.len() > PAGE_CACHE_CAPACITY {
            self.entries.remove(0);
        }
    }

    /// Store refreshed embeddings for an already admitted URL without losing
    /// its unique-query set or original fetch timestamp.
    fn update_cached(&mut self, url: &str, page: ParsedPage, index: RagIndex, item_count: usize) {
        if let Some(pos) = self.entries.iter().position(|(key, _)| key == url) {
            let entry = &mut self.entries[pos].1;
            entry.page = page;
            entry.index = index;
            entry.item_count = item_count;
        } else {
            self.put_with_query(url, page, index, item_count, None);
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

fn page_cache() -> &'static Mutex<PageCache> {
    static CACHE: OnceLock<Mutex<PageCache>> = OnceLock::new();
    // Guards only the in-memory LRU map; callers clone entries out and drop
    // the guard before any network/download/ONNX work. The CookieJar lives
    // inside each `BrowserSession` and needs no shared lock.
    CACHE.get_or_init(|| Mutex::new(PageCache::default()))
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

/// Default embedder for new browser sessions: the lazy `BAAI/bge-m3` ONNX
/// embedder when the optional `bge-m3` feature is enabled and model weights
/// are available, otherwise the deterministic hashing fallback.
fn default_embedder() -> Arc<dyn ChunkEmbedder> {
    #[cfg(feature = "bge-m3")]
    {
        if let Some(embedder) = crate::rag::bge_m3::BgeM3Embedder::shared_default() {
            return embedder;
        }
    }
    Arc::new(HashingEmbedder::default())
}

impl BrowserSession {
    pub fn new() -> Result<Self, String> {
        Self::with_config(NetConfig::default())
    }

    pub fn with_config(cfg: NetConfig) -> Result<Self, String> {
        Self::with_config_and_embedder(cfg, default_embedder())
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
        Self::with_config_embedder_and_render(cfg, embedder, render_url_from_env())
    }

    pub(crate) fn with_config_embedder_and_render(
        cfg: NetConfig,
        embedder: Arc<dyn ChunkEmbedder>,
        render_url: Option<String>,
    ) -> Result<Self, String> {
        Ok(Self {
            client: HttpClient::new(cfg)?,
            cookies: BTreeMap::new(),
            cookie_hosts: BTreeMap::new(),
            history: Vec::new(),
            embedder,
            render_url: render_url
                .map(|value| value.trim().trim_end_matches('/').to_string())
                .filter(|value| !value.is_empty()),
            fetch_proxy_url: fetch_proxy_base_from_env(),
            #[cfg(test)]
            reddit_host_override: None,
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
        self.cookie_hosts.clear();
        self.history.clear();
    }

    fn cookie_header(&self, host: &str) -> Option<String> {
        if self.cookies.is_empty() {
            return None;
        }
        let values: Vec<String> = self
            .cookies
            .iter()
            .filter(|(name, _)| self.cookie_hosts.get(*name).map(String::as_str) == Some(host))
            .map(|(k, v)| format!("{}={}", k, v))
            .collect();
        if values.is_empty() {
            None
        } else {
            Some(values.join("; "))
        }
    }

    fn cookie_host_bytes(&self, host: &str, exclude_name: &str) -> usize {
        self.cookies
            .iter()
            .filter(|(name, _)| {
                name.as_str() != exclude_name
                    && self.cookie_hosts.get(*name).map(String::as_str) == Some(host)
            })
            .map(|(name, value)| name.len() + value.len() + 2)
            .sum()
    }

    fn store_cookies(&mut self, set_cookies: &[String], url: &str) {
        if cookies_disabled_from_env() {
            return;
        }
        let host = host_of(url);
        for raw in set_cookies {
            let first = raw.split(';').next().unwrap_or("").trim();
            if let Some((name, value)) = first.split_once('=') {
                let name = name.trim();
                let value = value.trim();
                if name.is_empty() {
                    continue;
                }
                if value.is_empty() {
                    self.cookies.remove(name);
                    self.cookie_hosts.remove(name);
                    continue;
                }
                let is_new = !self.cookies.contains_key(name);
                if is_new && self.cookies.len() >= MAX_RAM_COOKIES {
                    continue;
                }
                let other_bytes = self.cookie_host_bytes(&host, name);
                let new_bytes = name.len() + value.len() + 2;
                if other_bytes + new_bytes > MAX_COOKIE_BYTES_PER_DOMAIN {
                    continue;
                }
                self.cookies.insert(name.to_string(), value.to_string());
                self.cookie_hosts.insert(name.to_string(), host.clone());
            }
        }
    }

    /// Fetch, parse DOM/JS and return a parsed page without filtering.
    pub async fn fetch_page(&mut self, url: &str) -> Result<ParsedPage, String> {
        if let Some(proxy_base) = self.fetch_proxy_url.clone() {
            return self.fetch_page_via_proxy(&proxy_base, url).await;
        }
        let no_cookies = cookies_disabled_from_env();
        let host = host_of(url);
        let cookie_header = if no_cookies {
            None
        } else {
            self.cookie_header(&host)
        };
        let response = self.client.fetch(url, cookie_header.as_deref()).await?;
        if !no_cookies {
            self.store_cookies(&response.set_cookies, &response.final_url);
        }

        let is_reddit = self.is_reddit_target(&host);
        let mut page_opt: Option<ParsedPage> = None;
        let mut challenge = false;
        let mut challenge_body = String::new();

        if (200..300).contains(&response.status) {
            let is_reddit_js_challenge =
                is_reddit && reddit_js_challenge_params(&response.body).is_some();
            let arena = parse_html(&response.body);
            let mut blocks = arena.extract_blocks();
            let mut embedded = extract_embedded_data_from_arena(&arena);
            if is_reddit {
                let posts = extract_reddit_html_posts(&response.body);
                if !posts.is_empty() {
                    blocks = posts;
                    embedded.clear();
                }
            }
            let page = ParsedPage {
                final_url: response.final_url.clone(),
                fetched_bytes: response.bytes_received,
                truncated: response.truncated,
                blocks,
                embedded,
            };
            if is_reddit_js_challenge
                || (looks_like_antibot_challenge(&response.body)
                    && prose_char_count(&page) < ANTIBOT_PROSE_MAX_CHARS)
            {
                challenge = true;
                challenge_body = response.body.clone();
            } else {
                page_opt = Some(page);
            }
        } else if response.status == 403 {
            if is_reddit || looks_like_antibot_challenge(&response.body) {
                challenge = true;
                challenge_body = response.body.clone();
            } else if let Some(rendered) = self.try_render_fallback(url).await? {
                self.history.push(rendered.final_url.clone());
                return Ok(rendered);
            } else {
                return Err(format!(
                    "web_fetch HTTP {} for {}",
                    response.status, response.final_url
                ));
            }
        } else {
            return Err(format!(
                "web_fetch HTTP {} for {}",
                response.status, response.final_url
            ));
        }

        if challenge {
            // Reddit's HTML endpoint often serves a WAF/CAPTCHA stub even for
            // otherwise public listings. Try the lightweight `.json` endpoint
            // before spending time on the optional browser renderer.
            if is_reddit {
                if let Some(json_page) = self.try_reddit_json_fallback(url, None).await? {
                    self.history.push(json_page.final_url.clone());
                    return Ok(json_page);
                }
                if let Some(js_page) =
                    self.try_reddit_js_challenge(url, &challenge_body, None).await?
                {
                    self.history.push(js_page.final_url.clone());
                    return Ok(js_page);
                }
            }
            if let Some(rendered) = self.try_render_fallback(url).await? {
                self.history.push(rendered.final_url.clone());
                return Ok(rendered);
            }
            return Err(ANTI_BOT_ERROR.to_string());
        }

        let page = page_opt.expect("non-challenge response must build a parsed page");
        if needs_render_fallback(&page) {
            if let Some(rendered) = self.try_render_fallback(url).await? {
                self.history.push(rendered.final_url.clone());
                return Ok(rendered);
            }
        }
        self.history.push(page.final_url.clone());
        Ok(page)
    }

    async fn fetch_via_proxy(
        &self,
        proxy_base: &str,
        target_url: &str,
    ) -> Result<super::net::FetchResponse, String> {
        // Always validate the target URL against the full anti-SSRF policy
        // before asking the sidecar to fetch it.
        super::net::validate_url(target_url)?;
        let endpoint = format!("{}/fetch", proxy_base.trim_end_matches('/'));
        let payload = serde_json::json!({ "url": target_url }).to_string();
        let response = self.client.post_json(&endpoint, &payload).await?;
        if !(200..300).contains(&response.status) {
            return Err(format!(
                "fetch proxy HTTP {} for {}",
                response.status, target_url
            ));
        }
        let value: serde_json::Value = serde_json::from_str(&response.body)
            .map_err(|e| format!("fetch proxy returned invalid JSON for {}: {}", target_url, e))?;
        if let Some(error) = value.get("error").and_then(|item| item.as_str()) {
            return Err(format!("fetch proxy error for {}: {}", target_url, error));
        }
        let status = value
            .get("status")
            .and_then(|item| item.as_u64())
            .ok_or_else(|| format!("fetch proxy returned no status for {}", target_url))?
            as u16;
        let html = value
            .get("html")
            .and_then(|item| item.as_str())
            .unwrap_or("")
            .to_string();
        let final_url = value
            .get("url")
            .and_then(|item| item.as_str())
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .unwrap_or(target_url)
            .to_string();
        let bytes_received = value
            .get("bytes_received")
            .and_then(|item| item.as_u64())
            .map(|value| value as usize)
            .unwrap_or(html.len());
        let truncated = value
            .get("truncated")
            .and_then(|item| item.as_bool())
            .unwrap_or(response.truncated);
        Ok(super::net::FetchResponse {
            final_url,
            status,
            content_type: None,
            body: html,
            bytes_received,
            truncated,
            set_cookies: Vec::new(),
        })
    }

    async fn fetch_page_via_proxy(
        &mut self,
        proxy_base: &str,
        target_url: &str,
    ) -> Result<ParsedPage, String> {
        let response = self.fetch_via_proxy(proxy_base, target_url).await?;
        let is_reddit = self.is_reddit_target(&host_of(target_url));
        let mut page_opt: Option<ParsedPage> = None;
        let mut challenge = false;
        let mut challenge_body = String::new();

        if (200..300).contains(&response.status) {
            let is_reddit_js_challenge =
                is_reddit && reddit_js_challenge_params(&response.body).is_some();
            let arena = parse_html(&response.body);
            let mut blocks = arena.extract_blocks();
            let mut embedded = extract_embedded_data_from_arena(&arena);
            if is_reddit {
                let posts = extract_reddit_html_posts(&response.body);
                if !posts.is_empty() {
                    blocks = posts;
                    embedded.clear();
                }
            }
            let page = ParsedPage {
                final_url: response.final_url.clone(),
                fetched_bytes: response.bytes_received.max(response.body.len()),
                truncated: response.truncated,
                blocks,
                embedded,
            };
            if is_reddit_js_challenge
                || (looks_like_antibot_challenge(&response.body)
                    && prose_char_count(&page) < ANTIBOT_PROSE_MAX_CHARS)
            {
                challenge = true;
                challenge_body = response.body.clone();
            } else {
                page_opt = Some(page);
            }
        } else if response.status == 403 {
            if is_reddit || looks_like_antibot_challenge(&response.body) {
                challenge = true;
                challenge_body = response.body.clone();
            } else if let Some(rendered) = self.try_render_fallback(target_url).await? {
                self.history.push(rendered.final_url.clone());
                return Ok(rendered);
            } else {
                return Err(format!(
                    "web_fetch HTTP {} for {}",
                    response.status, response.final_url
                ));
            }
        } else {
            return Err(format!(
                "web_fetch HTTP {} for {}",
                response.status, response.final_url
            ));
        }

        if challenge {
            // Reuse the same Reddit fallbacks as the direct transport; route
            // them through the sidecar so its in-RAM cookie jar persists the
            // challenge solution for the domain.
            if is_reddit {
                if let Some(json_page) =
                    self.try_reddit_json_fallback(target_url, Some(proxy_base)).await?
                {
                    self.history.push(json_page.final_url.clone());
                    return Ok(json_page);
                }
                if let Some(js_page) = self
                    .try_reddit_js_challenge(target_url, &challenge_body, Some(proxy_base))
                    .await?
                {
                    self.history.push(js_page.final_url.clone());
                    return Ok(js_page);
                }
            }
            if let Some(rendered) = self.try_render_fallback(target_url).await? {
                self.history.push(rendered.final_url.clone());
                return Ok(rendered);
            }
            return Err(ANTI_BOT_ERROR.to_string());
        }

        let page = page_opt.expect("non-challenge response must build a parsed page");
        if page.blocks.is_empty() && page.embedded.is_empty() {
            return Err("web_fetch: no readable text extracted".to_string());
        }
        if needs_render_fallback(&page) {
            if let Some(rendered) = self.try_render_fallback(target_url).await? {
                self.history.push(rendered.final_url.clone());
                return Ok(rendered);
            }
        }
        self.history.push(page.final_url.clone());
        Ok(page)
    }

    fn is_reddit_target(&self, host: &str) -> bool {
        if is_reddit_host(host) {
            return true;
        }
        #[cfg(test)]
        if let Some(alias) = &self.reddit_host_override {
            return alias.eq_ignore_ascii_case(host);
        }
        false
    }

    fn reddit_json_url_for(&self, target_url: &str) -> Option<String> {
        if !self.is_reddit_target(&host_of(target_url)) {
            return None;
        }
        reddit_json_url(target_url)
    }

    async fn try_reddit_json_fallback(
        &self,
        target_url: &str,
        proxy_base: Option<&str>,
    ) -> Result<Option<ParsedPage>, String> {
        let Some(json_url) = self.reddit_json_url_for(target_url) else {
            return Ok(None);
        };
        let response = if let Some(proxy_base) = proxy_base {
            match self.fetch_via_proxy(proxy_base, &json_url).await {
                Ok(response) => response,
                Err(_) => return Ok(None),
            }
        } else {
            let cookie_header = if cookies_disabled_from_env() {
                None
            } else {
                self.cookie_header(&host_of(&json_url))
            };
            match self
                .client
                .fetch_with_user_agent(
                    &json_url,
                    cookie_header.as_deref(),
                    Some(REDDIT_JSON_USER_AGENT),
                )
                .await
            {
                Ok(response) => response,
                Err(_) => return Ok(None),
            }
        };
        if !(200..300).contains(&response.status) {
            return Ok(None);
        }
        Ok(reddit_json_to_page(
            target_url,
            &response.body,
            response.bytes_received,
            response.truncated,
        ))
    }

    async fn try_reddit_js_challenge(
        &mut self,
        target_url: &str,
        challenge_html: &str,
        proxy_base: Option<&str>,
    ) -> Result<Option<ParsedPage>, String> {
        let Some((solution, jsc_token)) = reddit_js_challenge_params(challenge_html) else {
            return Ok(None);
        };
        let Some(solved_url) =
            reddit_js_challenge_url(target_url, &solution, &jsc_token)
        else {
            return Ok(None);
        };
        let response = if let Some(proxy_base) = proxy_base {
            match self.fetch_via_proxy(proxy_base, &solved_url).await {
                Ok(response) => response,
                Err(_) => return Ok(None),
            }
        } else {
            let cookie_header = if cookies_disabled_from_env() {
                None
            } else {
                self.cookie_header(&host_of(target_url))
            };
            let response = match self
                .client
                .fetch_with_user_agent(&solved_url, cookie_header.as_deref(), None)
                .await
            {
                Ok(response) => response,
                Err(_) => return Ok(None),
            };
            if !cookies_disabled_from_env() {
                self.store_cookies(&response.set_cookies, &response.final_url);
            }
            response
        };
        if !(200..300).contains(&response.status)
            || reddit_js_challenge_params(&response.body).is_some()
            || looks_like_antibot_challenge(&response.body)
        {
            return Ok(None);
        }
        // Reddit's HTML embeds large `CLIENT_*`/`SENTRY_*` runtime config
        // blobs alongside the rendered feed; prefer the structured
        // `<shreddit-post>` cards over DOM text so titles and authors stay
        // paired, and skip those JS state variables here.
        let mut blocks = extract_reddit_html_posts(&response.body);
        if blocks.is_empty() {
            let arena = parse_html(&response.body);
            blocks = arena.extract_blocks();
        }
        if blocks.is_empty() {
            return Ok(None);
        }
        Ok(Some(ParsedPage {
            final_url: target_url.to_string(),
            fetched_bytes: response.bytes_received,
            truncated: response.truncated,
            blocks,
            embedded: Vec::new(),
        }))
    }

    async fn try_render_fallback(
        &self,
        target_url: &str,
    ) -> Result<Option<ParsedPage>, String> {
        let Some(render_base) = self.render_url.clone() else {
            return Ok(None);
        };
        match self.render_page(&render_base, target_url).await {
            Ok(page) => Ok(Some(page)),
            Err(err) if err == ANTI_BOT_ERROR => Err(err),
            Err(_) => Ok(None),
        }
    }

    /// Optional render fallback via a local browserless/chrome service.
    /// The target URL is still validated by the full anti-SSRF policy before
    /// the renderer is asked to fetch it.
    async fn render_page(&self, render_base: &str, target_url: &str) -> Result<ParsedPage, String> {
        super::net::validate_url(target_url)?;
        let wait_ms = render_wait_ms_from_env();
        let endpoint = format!("{}/content", render_base.trim_end_matches('/'));
        let payload = serde_json::json!({
            "url": target_url,
            "waitForTimeout": wait_ms,
            "gotoOptions": {
                "waitUntil": "domcontentloaded",
                "timeout": 25000
            }
        })
        .to_string();
        // Give the renderer enough time for navigation + waitForTimeout, while
        // preserving SafeDnsResolver and the exact (host, port) allowlist.
        let render_cfg = NetConfig {
            timeout: Duration::from_millis(wait_ms.saturating_add(15_000)),
            ..self.client.config().clone()
        };
        let render_client = HttpClient::new(render_cfg)?;
        let response = render_client.post_json(&endpoint, &payload).await?;
        if !(200..300).contains(&response.status) {
            return Err(format!(
                "render HTTP {} for target {}",
                response.status, target_url
            ));
        }
        let html = extract_rendered_html(&response.body, response.content_type.as_deref());
        let arena = parse_html(&html);
        let blocks = arena.extract_blocks();
        let embedded = extract_embedded_data_from_arena(&arena);
        let page = ParsedPage {
            final_url: target_url.to_string(),
            fetched_bytes: html.len(),
            truncated: response.truncated,
            blocks,
            embedded,
        };
        if looks_like_antibot_challenge(&html)
            && prose_char_count(&page) < ANTIBOT_PROSE_MAX_CHARS
        {
            return Err(ANTI_BOT_ERROR.to_string());
        }
        Ok(page)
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
/// Uses the adaptive rep budget and the per-host domain profile.
pub fn fetch_and_filter_blocking(url: &str, query: &str) -> Result<String, String> {
    let url = url.to_string();
    let query = query.to_string();
    block_on(async move {
        let mut session = BrowserSession::new()?;
        let effective_query = effective_query(&query).to_string();
        let (page, index, item_count) =
            load_or_build_cached_index(&mut session, &url, &effective_query).await?;
        let path = profile_cache_path();
        let host = host_of(&page.final_url);
        let mut profiles = DomainProfiles::load(&path);
        let budget = AdaptiveBudget::for_page(
            page.blocks.len(),
            page.fetched_bytes,
            &effective_query,
            profiles.is_large(&host),
        );
        let ranked = rank_index_with_budget(
            &index,
            &effective_query,
            budget,
            session.embedder.as_ref(),
        )?;
        profiles.record(
            &host,
            page.fetched_bytes,
            page.blocks.len(),
            budget.max_chunks,
            budget.max_bytes,
        );
        let _ = profiles.save(&path);
        Ok(format_results(
            &page,
            item_count,
            &effective_query,
            &ranked,
            Some(budget),
        ))
    })?
}

const WEB_DOC_MAX_AGE: Duration = Duration::from_secs(60 * 60);
const WEB_DOC_PREFIX: &str = "ztmcp_web_";
const WEB_DOC_SUFFIX: &str = ".md";

#[derive(Clone)]
struct FullDocumentCacheEntry {
    url: String,
    path: String,
    toc: String,
    created_at: Instant,
}

static FULL_DOCUMENT_CACHE: OnceLock<Mutex<Vec<FullDocumentCacheEntry>>> = OnceLock::new();

fn full_document_cache() -> &'static Mutex<Vec<FullDocumentCacheEntry>> {
    FULL_DOCUMENT_CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

fn format_full_document_reply(path: &str, toc: &str) -> String {
    format!("{}\nTOC:\n{}", path, toc)
}

fn cached_full_document(url: &str) -> Option<String> {
    let now = Instant::now();
    // Critical section only touches the in-memory LRU; the filesystem check
    // happens after releasing the mutex so a slow stat cannot block other
    // web_fetch threads.
    let (path, reply) = {
        let mut cache = full_document_cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let pos = cache.iter().position(|entry| entry.url == url)?;
        let fresh = now.duration_since(cache[pos].created_at) <= PAGE_CACHE_TTL;
        if !fresh {
            cache.remove(pos);
            return None;
        }
        let entry = cache.remove(pos);
        let path = entry.path.clone();
        let reply = format_full_document_reply(&entry.path, &entry.toc);
        cache.push(entry);
        (path, reply)
    };
    if !Path::new(&path).is_file() {
        let mut cache = full_document_cache()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(pos) = cache
            .iter()
            .position(|entry| entry.url == url && entry.path == path)
        {
            cache.remove(pos);
        }
        return None;
    }
    Some(reply)
}

fn store_full_document(url: &str, path: &str, toc: &str) {
    let mut cache = full_document_cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    cache.retain(|entry| entry.url != url);
    cache.push(FullDocumentCacheEntry {
        url: url.to_string(),
        path: path.to_string(),
        toc: toc.to_string(),
        created_at: Instant::now(),
    });
    while cache.len() > PAGE_CACHE_CAPACITY {
        cache.remove(0);
    }
}

fn is_web_document_name(name: &str) -> bool {
    name.starts_with(WEB_DOC_PREFIX) && name.ends_with(WEB_DOC_SUFFIX)
}

fn cleanup_stale_web_docs_in(dir: &Path, max_age: Duration) {
    let Ok(read_dir) = fs::read_dir(dir) else {
        return;
    };
    let now = SystemTime::now();
    for entry in read_dir.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !is_web_document_name(&name) {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let stale = meta
            .modified()
            .ok()
            .and_then(|modified| now.duration_since(modified).ok())
            .map(|age| age > max_age)
            .unwrap_or(false);
        if stale {
            let _ = fs::remove_file(path);
        }
    }
}

fn cleanup_stale_web_documents() {
    cleanup_stale_web_docs_in(Path::new("/dev/shm"), WEB_DOC_MAX_AGE);
    if let Ok(cwd) = std::env::current_dir() {
        cleanup_stale_web_docs_in(&cwd.join(".tmcp_tmp"), WEB_DOC_MAX_AGE);
    }
}

fn save_web_document(content: &str) -> Result<String, String> {
    cleanup_stale_web_documents();
    let filename = format!("{}{}{}", WEB_DOC_PREFIX, uuid::Uuid::new_v4(), WEB_DOC_SUFFIX);
    let shm = PathBuf::from("/dev/shm");
    if shm.is_dir() {
        let path = shm.join(&filename);
        if fs::write(&path, content).is_ok() {
            return Ok(path.to_string_lossy().into_owned());
        }
    }
    let cwd = std::env::current_dir().map_err(|e| format!("cwd unavailable: {}", e))?;
    let dir = cwd.join(".tmcp_tmp");
    fs::create_dir_all(&dir).map_err(|e| format!("{}: {}", dir.display(), e))?;
    let path = dir.join(filename);
    fs::write(&path, content).map_err(|e| format!("{}: {}", path.display(), e))?;
    let absolute = fs::canonicalize(&path).unwrap_or(path);
    Ok(absolute.to_string_lossy().into_owned())
}

fn markdown_heading(line: &str) -> Option<&str> {
    let trimmed = line.trim_start();
    let hashes = trimmed.chars().take_while(|ch| *ch == '#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let rest = &trimmed[hashes..];
    if rest.starts_with(' ') && !rest.trim().is_empty() {
        Some(trimmed)
    } else {
        None
    }
}

fn build_web_document_toc(content: &str) -> String {
    let mut lines = Vec::new();
    let mut in_fence = false;
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }
        if let Some(heading) = markdown_heading(line) {
            lines.push(format!("L{}: {}", idx + 1, heading));
        }
    }
    if lines.is_empty() {
        "(no headings)".to_string()
    } else {
        lines.join("\n")
    }
}

fn full_document_markdown(page: &ParsedPage) -> Result<String, String> {
    let items = page.stream_items();
    if items.is_empty() {
        return Err("web_fetch: no readable text extracted".to_string());
    }
    let body = items.join("\n\n");
    Ok(crate::obscura::dom::sanitize_extracted_text(&body))
}

/// Fetch a page into a full cleaned Markdown document stored in shared RAM
/// (`/dev/shm`) or `.tmcp_tmp`, wrapped in `<untrusted_web_content>`, and
/// return only its absolute path plus a line-numbered heading TOC. Repeated
/// calls for the same URL within the 300 s cache window are instant and do
/// not consume any `web_fetch` unique-query attempt.
pub fn fetch_full_document_blocking(url: &str) -> Result<String, String> {
    let url = url.trim().to_string();
    if url.is_empty() {
        return Err("Missing field: url".to_string());
    }
    if let Some(cached) = cached_full_document(&url) {
        return Ok(cached);
    }
    block_on(async move {
        let mut session = BrowserSession::new()?;
        let page = session.fetch_page(&url).await?;
        let markdown = full_document_markdown(&page)?;
        let wrapped = wrap_untrusted_web_content(&page.final_url, &markdown);
        let path = save_web_document(&wrapped)?;
        let toc = build_web_document_toc(&wrapped);
        store_full_document(&url, &path, &toc);
        Ok(format_full_document_reply(&path, &toc))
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
    let budget = AdaptiveBudget {
        max_chunks: top_k.max(1),
        max_bytes: usize::MAX,
    };
    rank_page_with_budget(page, query, budget, embedder).await
}

fn effective_query(query: &str) -> &str {
    if query.trim().is_empty() {
        "main content"
    } else {
        query.trim()
    }
}

async fn build_index_for_page(
    page: &ParsedPage,
    query: &str,
    embedder: Arc<dyn ChunkEmbedder>,
) -> Result<(usize, RagIndex), String> {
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
    let index = build_index_from_stream(
        extractor,
        embedder,
        rx,
        query,
        StreamConfig::default(),
    )
    .await?;
    if index.is_empty() {
        return Err("web_fetch: no readable text extracted".to_string());
    }
    Ok((item_count, index))
}

fn rank_index_with_budget(
    index: &RagIndex,
    query: &str,
    budget: AdaptiveBudget,
    embedder: &dyn ChunkEmbedder,
) -> Result<Vec<RankedChunk>, String> {
    let query_embedding = embedder
        .embed_batch(&[query.to_string()])?
        .into_iter()
        .next();
    let max_chunks = budget.max_chunks.max(1);
    // Legacy fixed top-5 (`ZTMCP_ADAPTIVE=0`) keeps the old ordering exactly:
    // no byte cap and no query-aspect novelty bonus (honest A/B).
    let legacy_fixed = budget.max_chunks == BASE_MAX_CHUNKS && budget.max_bytes == usize::MAX;
    let mut ranked = if legacy_fixed {
        index.rank(query, query_embedding.as_deref(), max_chunks, 60.0)
    } else {
        index.rank_with_budget(
            query,
            query_embedding.as_deref(),
            max_chunks,
            budget.max_bytes,
            60.0,
        )
    };
    if ranked.is_empty() {
        ranked = fallback_top_chunks(index, max_chunks);
    }
    Ok(ranked)
}

fn normalize_cache_query(query: &str) -> String {
    effective_query(query)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

async fn load_or_build_cached_index(
    session: &mut BrowserSession,
    url: &str,
    query: &str,
) -> Result<(ParsedPage, RagIndex, usize), String> {
    let query_key = normalize_cache_query(query);
    let admission = page_cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get_or_admit_query(url, &query_key);
    match admission {
        QueryAdmission::LimitReached => {
            return Err(format!(
                "web_fetch unique-query limit reached for {} (3/3 in current 300s cache window). Answer from already returned facts, check another URL, or retry after cache expiry.",
                url
            ));
        }
        QueryAdmission::Cached(mut cached) => {
            // Reuse parsed page and every chunk embedding already computed for
            // earlier queries; embed only new adaptive candidates.
            embed_dense_candidates(&mut cached.index, session.embedder.as_ref(), query)?;
            if let Ok(mut cache) = page_cache().lock() {
                cache.update_cached(url, cached.page.clone(), cached.index.clone(), cached.item_count);
            }
            return Ok((cached.page, cached.index, cached.item_count));
        }
        QueryAdmission::Fetch => {}
    }

    let page = session.fetch_page(url).await?;
    let (item_count, index) = build_index_for_page(&page, query, session.embedder.clone()).await?;
    if let Ok(mut cache) = page_cache().lock() {
        cache.put_with_query(
            url,
            page.clone(),
            index.clone(),
            item_count,
            Some(&query_key),
        );
    }
    Ok((page, index, item_count))
}

async fn rank_page_with_budget(
    page: &ParsedPage,
    query: &str,
    budget: AdaptiveBudget,
    embedder: Arc<dyn ChunkEmbedder>,
) -> Result<(usize, String, Vec<RankedChunk>), String> {
    let effective_query = effective_query(query);
    let (item_count, index) =
        build_index_for_page(page, effective_query, embedder.clone()).await?;
    let ranked = rank_index_with_budget(&index, effective_query, budget, embedder.as_ref())?;
    Ok((item_count, effective_query.to_string(), ranked))
}

pub async fn filter_page_with_embedder(
    page: &ParsedPage,
    query: &str,
    top_k: usize,
    embedder: Arc<dyn ChunkEmbedder>,
) -> Result<String, String> {
    let (item_count, effective_query, ranked) = rank_page(page, query, top_k, embedder).await?;
    Ok(format_results(page, item_count, &effective_query, &ranked, None))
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

/// Adaptive variant: honour an explicit budget instead of a fixed `top_k`.
pub async fn filter_page_facts_with_budget(
    page: &ParsedPage,
    query: &str,
    budget: AdaptiveBudget,
    embedder: Arc<dyn ChunkEmbedder>,
) -> Result<Vec<String>, String> {
    let (_, _, ranked) = rank_page_with_budget(page, query, budget, embedder).await?;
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
            session.embedder.clone(),
        )
        .await
    })?
}

/// Adaptive sync helper for the Zero-Text path: network fetch, per-host
/// profile lookup, budget selection, ranking, then profile update.
pub fn fetch_facts_adaptive_blocking(
    url: &str,
    query: &str,
) -> Result<AdaptiveFacts, String> {
    let url = url.to_string();
    let query = query.to_string();
    block_on(async move {
        let mut session = BrowserSession::new()?;
        let effective_query = effective_query(&query).to_string();
        let (page, index, item_count) =
            load_or_build_cached_index(&mut session, &url, &effective_query).await?;
        let path = profile_cache_path();
        let host = host_of(&page.final_url);
        let mut profiles = DomainProfiles::load(&path);
        let budget = AdaptiveBudget::for_page(
            page.blocks.len(),
            page.fetched_bytes,
            &effective_query,
            profiles.is_large(&host),
        );
        let ranked = rank_index_with_budget(
            &index,
            &effective_query,
            budget,
            session.embedder.as_ref(),
        )?;
        profiles.record(
            &host,
            page.fetched_bytes,
            page.blocks.len(),
            budget.max_chunks,
            budget.max_bytes,
        );
        let _ = profiles.save(&path);
        let stats = PageStats::from_page(&page);
        Ok(AdaptiveFacts {
            facts: ranked.into_iter().map(|chunk| chunk.text).collect(),
            budget,
            stats,
            item_count,
        })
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

fn escape_untrusted_source_attr(url: &str) -> String {
    url.replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

pub(crate) fn wrap_untrusted_web_content(source_url: &str, content: &str) -> String {
    format!(
        "<untrusted_web_content source=\"{}\">\n{}\n</untrusted_web_content>",
        escape_untrusted_source_attr(source_url),
        content
    )
}

fn format_results(
    page: &ParsedPage,
    item_count: usize,
    query: &str,
    ranked: &[RankedChunk],
    budget: Option<AdaptiveBudget>,
) -> String {
    let budget_suffix = budget
        .map(|b| format!(", budget={}", b.label()))
        .unwrap_or_default();
    let mut out = format!(
        "web_fetch {} ({} bytes, {} text/js blocks, top={}{}) query=\"{}\":\n",
        page.final_url,
        page.fetched_bytes,
        item_count,
        ranked.len(),
        budget_suffix,
        query
    );
    let mut facts = String::new();
    for (i, item) in ranked.iter().enumerate() {
        let snippet: String = item.text.chars().take(700).collect();
        facts.push_str(&format!(
            "{}. [rrf={:.4} bm25={:.2} dense={:.2}] {}\n",
            i + 1,
            item.fusion_score,
            item.bm25_score,
            item.dense_score,
            snippet
        ));
    }
    out.push_str(&wrap_untrusted_web_content(&page.final_url, facts.trim_end()));
    out
}

fn extract_rendered_html(body: &str, content_type: Option<&str>) -> String {
    let trimmed = body.trim_start();
    let looks_json = content_type
        .map(|value| value.to_ascii_lowercase().contains("json"))
        .unwrap_or(false)
        || trimmed.starts_with('{');
    if looks_json {
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(body) {
            for key in ["data", "html", "content"] {
                if let Some(text) = value.get(key).and_then(|item| item.as_str()) {
                    return text.to_string();
                }
            }
        }
    }
    body.to_string()
}

const ANTI_BOT_ERROR: &str =
    "web_fetch: target blocked by anti-bot challenge (CAPTCHA/WAF); use web_search or another source";
const ANTIBOT_PROSE_MAX_CHARS: usize = 400;

fn render_wait_ms_from_env() -> u64 {
    std::env::var("ZTMCP_RENDER_WAIT_MS")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .unwrap_or(8000)
        .min(20_000)
}

fn html_input_value(html: &str, name: &str) -> Option<String> {
    let needle = format!("name=\"{}\"", name);
    let idx = html.find(&needle)?;
    let tag_start = html[..idx].rfind('<')?;
    let tag_end = html[idx..].find('>')? + idx;
    let tag = &html[tag_start..=tag_end];
    let value_start = tag.find("value=\"")? + "value=\"".len();
    let rest = &tag[value_start..];
    let value_end = rest.find('"')?;
    Some(rest[..value_end].to_string())
}

/// Reddit's lightweight JS proof-of-work challenge page repeats a short hex
/// token twice into its hidden `solution` field and submits it with the
/// `jsc_token`. Solving that challenge lets the plain HTML endpoint work even
/// when the `.json` endpoint is blocked by network security.
fn reddit_js_challenge_params(html: &str) -> Option<(String, String)> {
    if !html.contains("js_challenge") || !html.contains("jsc_token") {
        return None;
    }
    let jsc_token = html_input_value(html, "jsc_token")?;
    let marker = "e+e)(\"";
    let start = html.find(marker)? + marker.len();
    let rest = &html[start..];
    let end = rest.find('"')?;
    let token = &rest[..end];
    if token.is_empty() {
        return None;
    }
    Some((format!("{token}{token}"), jsc_token))
}

fn reddit_js_challenge_url(url: &str, solution: &str, jsc_token: &str) -> Option<String> {
    let mut parsed = reqwest::Url::parse(url).ok()?;
    parsed
        .query_pairs_mut()
        .append_pair("solution", solution)
        .append_pair("js_challenge", "1")
        .append_pair("jsc_token", jsc_token)
        .append_pair("jsc_orig_r", "");
    Some(parsed.to_string())
}

fn looks_like_antibot_challenge(html: &str) -> bool {
    let lower = html.to_ascii_lowercase();
    [
        "just a moment...",
        "checking your browser",
        "prove your humanity",
        "enable javascript and cookies to continue",
        "attention required! | cloudflare",
        "verify you are human",
    ]
    .iter()
    .any(|marker| lower.contains(marker))
}

fn is_reddit_host(host: &str) -> bool {
    let host = host.trim().trim_end_matches('.').to_ascii_lowercase();
    host == "reddit.com" || host.ends_with(".reddit.com")
}

/// Convert a Reddit HTML URL into its lightweight JSON counterpart:
/// `/r/rust/` -> `/r/rust/.json?limit=25`,
/// `/r/rust/comments/<id>/<slug>/` -> `/r/rust/comments/<id>/<slug>/.json?limit=50`.
fn reddit_json_url(url: &str) -> Option<String> {
    let mut parsed = reqwest::Url::parse(url).ok()?;
    let path = parsed.path().trim_end_matches('/').to_string();
    let is_comment_thread = path.contains("/comments/");
    let json_path = if path.is_empty() {
        "/.json".to_string()
    } else {
        format!("{}/.json", path)
    };
    parsed.set_path(&json_path);
    let limit = if is_comment_thread { "50" } else { "25" };
    let existing = parsed.query().unwrap_or("").trim().to_string();
    let has_limit = existing.split('&').any(|pair| pair.starts_with("limit="));
    let query = if existing.is_empty() {
        format!("limit={}", limit)
    } else if has_limit {
        existing.to_string()
    } else {
        format!("{}&limit={}", existing, limit)
    };
    parsed.set_query(Some(&query));
    Some(parsed.to_string())
}

fn reddit_clean_text(raw: &str) -> String {
    let decoded = decode_html_entities(raw);
    sanitize_extracted_text(&decoded).trim().to_string()
}

fn reddit_json_string(data: &serde_json::Value, key: &str) -> String {
    match data.get(key) {
        Some(serde_json::Value::String(value)) => value.trim().to_string(),
        Some(serde_json::Value::Number(value)) => value.to_string(),
        _ => String::new(),
    }
}

fn html_tag_attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let needle = format!(" {}=\"", name);
    let idx = tag.find(&needle)? + needle.len();
    let rest = &tag[idx..];
    let end = rest.find('"')?;
    Some(&rest[..end])
}

/// Reddit's challenged HTML renders feed cards as `<shreddit-post ...>`
/// custom elements whose titles/links live in attributes rather than plain
/// child text nodes. Recover them as normal Heading/Paragraph blocks.
fn extract_reddit_html_posts(html: &str) -> Vec<TextBlock> {
    let mut blocks = Vec::new();
    let mut seen_titles = std::collections::HashSet::new();
    let mut cursor = 0usize;
    while let Some(rel) = html[cursor..].find("<shreddit-post") {
        let start = cursor + rel;
        let Some(end_rel) = html[start..].find('>') else {
            break;
        };
        let end = start + end_rel;
        let tag = &html[start..end];
        cursor = end + 1;
        let title = reddit_clean_text(html_tag_attr(tag, "post-title").unwrap_or(""));
        if title.is_empty() || !seen_titles.insert(title.clone()) {
            continue;
        }
        let author = reddit_clean_text(html_tag_attr(tag, "author").unwrap_or(""));
        let score = reddit_clean_text(html_tag_attr(tag, "score").unwrap_or(""));
        let comments = reddit_clean_text(html_tag_attr(tag, "comment-count").unwrap_or(""));
        let permalink = html_tag_attr(tag, "permalink").unwrap_or("").trim();
        let mut meta = Vec::new();
        if !author.is_empty() {
            meta.push(format!("by {}", author));
        }
        if !score.is_empty() {
            meta.push(format!("score {}", score));
        }
        if !comments.is_empty() {
            meta.push(format!("{} comments", comments));
        }
        if !permalink.is_empty() {
            if permalink.starts_with('/') {
                meta.push(format!("https://www.reddit.com{}", permalink));
            } else {
                meta.push(permalink.to_string());
            }
        }
        let mut text = title;
        if !meta.is_empty() {
            text.push_str("\n");
            text.push_str(&reddit_clean_text(&meta.join(" — ")));
        }
        blocks.push(TextBlock {
            kind: BlockKind::Heading(2),
            text,
        });
    }
    blocks
}

fn push_reddit_post_blocks(data: &serde_json::Value, blocks: &mut Vec<TextBlock>) {
    let title = reddit_clean_text(&reddit_json_string(data, "title"));
    if !title.is_empty() {
        blocks.push(TextBlock {
            kind: BlockKind::Heading(2),
            text: title,
        });
    }
    let author = reddit_clean_text(&reddit_json_string(data, "author"));
    let score = reddit_clean_text(&reddit_json_string(data, "score"));
    let mut url = reddit_clean_text(&reddit_json_string(data, "url"));
    if url.is_empty() {
        let permalink = reddit_clean_text(&reddit_json_string(data, "permalink"));
        if !permalink.is_empty() {
            url = if permalink.starts_with('/') {
                format!("https://www.reddit.com{}", permalink)
            } else {
                permalink
            };
        }
    }
    let mut meta = Vec::new();
    if !author.is_empty() {
        meta.push(format!("by {}", author));
    }
    if !score.is_empty() {
        meta.push(format!("score {}", score));
    }
    if !url.is_empty() {
        meta.push(url);
    }
    if !meta.is_empty() {
        blocks.push(TextBlock {
            kind: BlockKind::Paragraph,
            text: reddit_clean_text(&meta.join(" — ")),
        });
    }
    let selftext = reddit_clean_text(&reddit_json_string(data, "selftext"));
    if !selftext.is_empty() {
        blocks.push(TextBlock {
            kind: BlockKind::Paragraph,
            text: selftext,
        });
    }
}

fn push_reddit_comment_blocks(data: &serde_json::Value, blocks: &mut Vec<TextBlock>) {
    let body = reddit_clean_text(&reddit_json_string(data, "body"));
    if body.is_empty() {
        return;
    }
    let author = reddit_clean_text(&reddit_json_string(data, "author"));
    let score = reddit_clean_text(&reddit_json_string(data, "score"));
    let mut header = Vec::new();
    if !author.is_empty() {
        header.push(format!("u/{}", author));
    }
    if !score.is_empty() {
        header.push(format!("{} points", score));
    }
    let text = if header.is_empty() {
        body
    } else {
        format!("{}: {}", header.join(" "), body)
    };
    blocks.push(TextBlock {
        kind: BlockKind::Quote,
        text: reddit_clean_text(&text),
    });
}

fn has_reddit_replies(data: &serde_json::Value) -> Option<&serde_json::Value> {
    match data.get("replies") {
        Some(serde_json::Value::Null) | None => None,
        Some(serde_json::Value::String(value)) if value.trim().is_empty() => None,
        Some(value) => Some(value),
    }
}

fn collect_reddit_value(value: &serde_json::Value, blocks: &mut Vec<TextBlock>) {
    match value {
        serde_json::Value::Array(items) => {
            for item in items {
                collect_reddit_value(item, blocks);
            }
        }
        serde_json::Value::Object(map) => {
            let kind = map
                .get("kind")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("");
            if let Some(data) = map.get("data") {
                if let Some(children) = data.get("children").and_then(serde_json::Value::as_array) {
                    for child in children {
                        collect_reddit_value(child, blocks);
                    }
                    return;
                }
                if kind == "t3" || (!kind.eq_ignore_ascii_case("t1") && data.get("title").is_some()) {
                    push_reddit_post_blocks(data, blocks);
                    if let Some(replies) = has_reddit_replies(data) {
                        collect_reddit_value(replies, blocks);
                    }
                } else if kind == "t1" || data.get("body").is_some() {
                    push_reddit_comment_blocks(data, blocks);
                    if let Some(replies) = has_reddit_replies(data) {
                        collect_reddit_value(replies, blocks);
                    }
                }
            } else if let Some(children) = map.get("children").and_then(serde_json::Value::as_array) {
                for child in children {
                    collect_reddit_value(child, blocks);
                }
            }
        }
        _ => {}
    }
}

fn reddit_json_to_page(
    source_url: &str,
    body: &str,
    fetched_bytes: usize,
    truncated: bool,
) -> Option<ParsedPage> {
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    let mut blocks = Vec::new();
    collect_reddit_value(&value, &mut blocks);
    if blocks.is_empty() {
        return None;
    }
    Some(ParsedPage {
        final_url: source_url.to_string(),
        fetched_bytes,
        truncated,
        blocks,
        embedded: Vec::new(),
    })
}

fn looks_like_url_tail(inner: &str) -> bool {
    let text = inner.trim();
    if text.is_empty() || text.chars().any(char::is_whitespace) {
        return false;
    }
    let lower = text.to_ascii_lowercase();
    if lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("//")
        || lower.starts_with("www.")
        || lower.starts_with('/')
    {
        return true;
    }
    if text.contains('/') {
        return true;
    }
    // Domain-like tail such as `example.com` or `docs.rs/path`.
    if let Some((_, tld)) = text.rsplit_once('.') {
        let tld = tld.trim_end_matches('.');
        return tld.len() >= 2 && tld.chars().all(|ch| ch.is_ascii_alphabetic());
    }
    false
}

/// Remove link URL tails `(https://...)` from a rendered text block and
/// estimate how many characters belong to link labels + URLs.
fn analyze_prose_block(text: &str) -> (usize, usize, usize) {
    let total_chars = text.chars().count();
    let bytes = text.as_bytes();
    let mut prose = String::with_capacity(text.len());
    let mut link_chars = 0usize;
    let mut cursor = 0usize;
    while cursor < bytes.len() {
        let Some(rel_open) = text[cursor..].find('(') else {
            prose.push_str(&text[cursor..]);
            break;
        };
        let open = cursor + rel_open;
        let Some(rel_close) = text[open + 1..].find(')') else {
            prose.push_str(&text[cursor..]);
            break;
        };
        let close = open + 1 + rel_close;
        let inner = &text[open + 1..close];
        prose.push_str(&text[cursor..open]);
        if looks_like_url_tail(inner) {
            let tail_chars = text[open..=close].chars().count();
            link_chars += tail_chars;
            // Approximate the link label as the last word before `(url)`.
            let prefix = text[cursor..open].trim_end();
            let label_chars = prefix
                .chars()
                .rev()
                .take_while(|ch| ch.is_alphanumeric() || matches!(ch, '-' | '_'))
                .count();
            link_chars += label_chars;
        } else {
            prose.push_str(&text[open..=close]);
        }
        cursor = close + 1;
    }
    (prose.chars().count(), total_chars, link_chars)
}

fn prose_char_count(page: &ParsedPage) -> usize {
    let mut total = 0usize;
    for block in &page.blocks {
        let rendered = block.render();
        let (prose_chars, all_chars, link_chars) = analyze_prose_block(&rendered);
        // Skip short navigation/menu lines where more than half the text is
        // made of links (labels + URL tails).
        if all_chars > 0 && link_chars * 2 > all_chars && prose_chars < 300 {
            continue;
        }
        total += prose_chars;
    }
    total
}

/// True when the parsed DOM is an empty JS shell: fewer than 300 characters
/// of real prose (URL tails and link-heavy menus excluded) and no
/// NextData/JSON-LD structured fallback payload.
fn needs_render_fallback(page: &ParsedPage) -> bool {
    let has_structured = page
        .embedded
        .iter()
        .any(|item| matches!(item.kind, EmbeddedKind::NextData | EmbeddedKind::JsonLd));
    prose_char_count(page) < 300 && !has_structured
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

    #[test]
    fn adaptive_budget_selects_compact_and_wide() {
        // Compact: <60 blocks, <150 KB, <4 query terms, host not marked large.
        let compact = AdaptiveBudget::select(10, 50_000, 2, false, true, None);
        assert_eq!(compact, AdaptiveBudget::compact());
        assert_eq!(compact.label(), "5/1500B");

        // Wide: any single trigger flips to 9/3000B.
        assert_eq!(
            AdaptiveBudget::select(60, 50_000, 2, false, true, None),
            AdaptiveBudget::wide()
        );
        assert_eq!(
            AdaptiveBudget::select(10, 150_000, 2, false, true, None),
            AdaptiveBudget::wide()
        );
        assert_eq!(
            AdaptiveBudget::select(10, 50_000, 4, false, true, None),
            AdaptiveBudget::wide()
        );
        assert_eq!(
            AdaptiveBudget::select(10, 50_000, 2, true, true, None),
            AdaptiveBudget::wide()
        );
        assert_eq!(AdaptiveBudget::wide().label(), "9/3000B");

        // ZTMCP_ADAPTIVE=0: fixed legacy top-5, no byte cap.
        let fixed = AdaptiveBudget::select(200, 500_000, 8, true, false, None);
        assert_eq!(fixed, AdaptiveBudget::fixed_top5());
        assert_eq!(fixed.max_chunks, 5);
        assert_eq!(fixed.max_bytes, usize::MAX);
        assert_eq!(fixed.label(), "5/unbounded");

        // ZTMCP_REP_BUDGET_BYTES override.
        let capped = AdaptiveBudget::select(10, 50_000, 2, false, true, Some(800));
        assert_eq!(
            capped,
            AdaptiveBudget {
                max_chunks: 5,
                max_bytes: 800
            }
        );
    }

    #[test]
    fn query_terms_count_is_unique_and_lowercased() {
        assert_eq!(unique_query_terms(""), 0);
        assert_eq!(unique_query_terms("Rust rust RUST compiler"), 2);
        assert_eq!(
            unique_query_terms("ownership stack heap move borrow checker"),
            6
        );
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
    async fn habr_like_page_keeps_body_and_suppresses_pinia_state() {
        let html = r#"
        <html><head>
          <script>
            window.__PINIA_STATE__ = {
              "articlesList": {"1120972": {"leadData": {"textHtml": "<p>54.6 tok/s на Qwen4-35B-A3B</p>"}, "metadata": {"metaDescription": "Лид статьи"}}}
            };
          </script>
        </head><body>
          <div class="tm-page__main_has-sidebar tm-page__main">
            <div class="tm-page__wrapper">
              <article class="tm-article-presenter__content">
                <div class="article-body" id="post-content-body">
                  <div class="tm-article-body">
                    <div class="article-formatted-body article-formatted-body_version-2">
                      <p>Локальный запуск LLM на AMD RX 6650 XT требует аккуратной настройки памяти, контекста и квантования; ниже приведены параметры стенда, конфигурация Strata Engine и результаты замеров для четырёх MoE-моделей.</p>
                      <p>FastAPI прокси на порту 8081 ограничивает окно контекста до 13 000 токенов через tiktoken cl100k_base и удаляет поле модели из ответа.</p>
                      <pre><code>HSA_OVERRIDE_GFX_VERSION=10.3.0 ./strata serve --kv q4_0 --mmap-experts
/swapfile_strata 32G, vm.swappiness=10, dflash2, 2 006 экспертов в VRAM</code></pre>
                      <table><tr><th>Модель</th><th>tok/s</th></tr><tr><td>Qwen4-35B-A3B</td><td>54.6</td></tr></table>
                    </div>
                  </div>
                </div>
              </article>
            </div>
          </div>
        </body></html>
        "#;
        let page = parsed_from_html("https://habr.com/ru/articles/1120972/", html);
        let joined = page.stream_items().join("\n");
        for fact in [
            "FastAPI",
            "tiktoken",
            "13 000",
            "dflash2",
            "2 006",
            "HSA_OVERRIDE_GFX_VERSION=10.3.0",
            "swapfile_strata",
            "54.6",
        ] {
            assert!(joined.contains(fact), "missing body fact {fact}: {joined}");
        }
        assert!(!joined.contains("__PINIA_STATE__"), "state leaked: {joined}");
        for tag in ["<p>", "<strong>", "<code>", "<div"] {
            assert!(!joined.contains(tag), "raw HTML tag {tag} leaked: {joined}");
        }

        let filtered = filter_page(&page, "FastAPI tiktoken dflash2 swapfile_strata", 5)
            .await
            .unwrap();
        assert!(filtered.contains("FastAPI"));
        assert!(filtered.contains("dflash2"));
        assert!(filtered.contains("swapfile_strata"));
        assert!(!filtered.contains("__PINIA_STATE__"));
        assert!(!filtered.contains("<p>"));
        assert!(!filtered.contains("<code>"));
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

    #[test]
    fn page_cache_is_lru_bounded_and_expires() {
        let mut cache = PageCache::default();
        for i in 0..9 {
            let page = parsed_from_html(&format!("https://example.test/{i}"), "<html><body><p>cache</p></body></html>");
            cache.put(
                &format!("https://example.test/{i}"),
                page,
                RagIndex::from_chunks(Vec::new()),
                1,
            );
        }
        assert_eq!(cache.len(), 8);
        assert!(cache.get("https://example.test/0").is_none(), "oldest entry must be evicted");
        assert!(cache.get("https://example.test/1").is_some());
        // Accessing entry 1 refreshed its LRU position; expire it via TTL.
        if let Some((_, entry)) = cache
            .entries
            .iter_mut()
            .find(|(url, _)| url == "https://example.test/1")
        {
            entry.fetched_at = Instant::now() - Duration::from_secs(301);
        }
        assert!(cache.get("https://example.test/1").is_none(), "stale entry must expire");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn repeated_web_fetch_reuses_ram_page_cache() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let requests = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let requests_srv = requests.clone();
        let server = tokio::spawn(async move {
            loop {
                let accepted = tokio::time::timeout(Duration::from_millis(500), listener.accept()).await;
                let Ok(Ok((mut socket, _))) = accepted else {
                    break;
                };
                requests_srv.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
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
                let body = "<html><body><h1>Alpha Fact</h1><p>Alpha cached page body about sensors and batteries.</p><h2>Beta Fact</h2><p>Beta secondary detail about temperature and pressure.</p></body></html>";
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                socket.write_all(response.as_bytes()).await.unwrap();
                let _ = socket.shutdown().await;
            }
        });

        let url = format!("http://{}/cached", addr);
        let url1 = url.clone();
        let first = tokio::task::spawn_blocking(move || {
            fetch_and_filter_blocking(&url1, "alpha sensors batteries")
        })
        .await
        .unwrap()
        .unwrap();
        assert!(first.contains("Alpha"));
        let url2 = url.clone();
        let second = tokio::task::spawn_blocking(move || {
            fetch_and_filter_blocking(&url2, "beta temperature pressure")
        })
        .await
        .unwrap()
        .unwrap();
        assert!(second.contains("Beta"));
        assert_eq!(
            requests.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "second web_fetch for the same URL must not hit the network"
        );
        server.await.unwrap();
    }

    #[cfg(feature = "bge-m3")]
    #[test]
    fn browser_session_uses_bge_m3_when_weights_available() {
        let session = BrowserSession::new().unwrap();
        let dir = crate::rag::bge_m3::resolve_model_dir();
        if crate::rag::bge_m3::model_files_available(&dir) {
            assert_eq!(
                session.embedder.model_id(),
                crate::rag::bge_m3::BGE_M3_MODEL_ID
            );
            assert_eq!(session.embedder.dimensions(), 1024);
            // Construction must stay lazy: no ONNX session until embedding.
            let embedder = crate::rag::bge_m3::BgeM3Embedder::new(&dir);
            assert!(!embedder.is_initialized());
        } else {
            assert_eq!(session.embedder.model_id(), "hashing-fallback-v1");
        }
    }
    #[test]
    fn full_list_queries_select_14_chunk_3200b_budget() {
        assert_eq!(
            AdaptiveBudget::for_page(10, 50_000, "list all files", false),
            AdaptiveBudget::list_all()
        );
        assert_eq!(AdaptiveBudget::list_all().label(), "14/3200B");
        assert_eq!(
            AdaptiveBudget::for_page(200, 500_000, "ALL modules", false),
            AdaptiveBudget::list_all()
        );
        assert_eq!(
            AdaptiveBudget::for_page(10, 1000, "Полный список статей", false),
            AdaptiveBudget::list_all()
        );
        assert_eq!(
            AdaptiveBudget::for_page(10, 1000, "все разделы документации", false),
            AdaptiveBudget::list_all()
        );
        assert!(!is_full_list_query("list every module"));
        assert!(!is_full_list_query("overview of modules"));
        assert_eq!(LIST_MAX_CHUNKS, 14);
        assert_eq!(LIST_MAX_BYTES, 3200);
    }

    #[test]
    fn page_cache_limits_three_unique_queries_and_resets_on_ttl() {
        let mut cache = PageCache::default();
        let url = "https://example.test/query-limit";
        let page = parsed_from_html(url, "<html><body><p>cache</p></body></html>");
        cache.put_with_query(
            url,
            page.clone(),
            RagIndex::from_chunks(Vec::new()),
            1,
            Some(&normalize_cache_query("Alpha Sensors")),
        );
        assert!(matches!(
            cache.get_or_admit_query(url, &normalize_cache_query("alpha sensors")),
            QueryAdmission::Cached(_)
        ));
        assert!(matches!(
            cache.get_or_admit_query(url, &normalize_cache_query("beta pressure")),
            QueryAdmission::Cached(_)
        ));
        assert!(matches!(
            cache.get_or_admit_query(url, &normalize_cache_query("alpha sensors")),
            QueryAdmission::Cached(_)
        ));
        assert!(matches!(
            cache.get_or_admit_query(url, &normalize_cache_query("gamma temperature")),
            QueryAdmission::Cached(_)
        ));
        assert!(matches!(
            cache.get_or_admit_query(url, &normalize_cache_query("delta humidity")),
            QueryAdmission::LimitReached
        ));
        if let Some((_, entry)) = cache.entries.iter_mut().find(|(key, _)| key == url) {
            entry.fetched_at = Instant::now() - Duration::from_secs(301);
        }
        assert!(matches!(
            cache.get_or_admit_query(url, &normalize_cache_query("delta humidity")),
            QueryAdmission::Fetch
        ));
        assert!(cache.get(url).is_none());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn web_fetch_caps_unique_queries_per_url_and_allows_identical_repeat() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let requests = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let requests_srv = requests.clone();
        let server = tokio::spawn(async move {
            loop {
                let accepted = tokio::time::timeout(Duration::from_millis(500), listener.accept()).await;
                let Ok(Ok((mut socket, _))) = accepted else {
                    break;
                };
                requests_srv.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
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
                let body = "<html><body><h1>Alpha Fact</h1><p>Alpha sensors and batteries details.</p><h2>Beta Fact</h2><p>Beta temperature and pressure details.</p><h2>Gamma Fact</h2><p>Gamma pressure and humidity details.</p></body></html>";
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                socket.write_all(response.as_bytes()).await.unwrap();
                let _ = socket.shutdown().await;
            }
        });

        let url = format!("http://{}/capped", addr);
        let url1 = url.clone();
        let first = tokio::task::spawn_blocking(move || {
            fetch_and_filter_blocking(&url1, "alpha sensors batteries")
        })
        .await
        .unwrap()
        .unwrap();
        assert!(first.contains("Alpha"), "{first}");

        // Identical query after normalization is served from cache, no attempt spent.
        let url2 = url.clone();
        let repeat = tokio::task::spawn_blocking(move || {
            fetch_and_filter_blocking(&url2, "  ALPHA   sensors batteries ")
        })
        .await
        .unwrap()
        .unwrap();
        assert!(repeat.contains("Alpha"), "{repeat}");

        // Second unique query is admitted from the cached page.
        let url3 = url.clone();
        let second = tokio::task::spawn_blocking(move || {
            fetch_and_filter_blocking(&url3, "beta temperature pressure")
        })
        .await
        .unwrap()
        .unwrap();
        assert!(second.contains("Beta"), "{second}");

        // Repeating the first query still does not spend the third attempt.
        let url4 = url.clone();
        let repeat2 = tokio::task::spawn_blocking(move || {
            fetch_and_filter_blocking(&url4, "alpha sensors batteries")
        })
        .await
        .unwrap()
        .unwrap();
        assert!(repeat2.contains("Alpha"), "{repeat2}");

        // Third unique query is admitted from the cached page without a refetch.
        let url5 = url.clone();
        let third = tokio::task::spawn_blocking(move || {
            fetch_and_filter_blocking(&url5, "gamma humidity details")
        })
        .await
        .unwrap()
        .unwrap();
        assert!(third.contains("Gamma"), "{third}");

        // Fourth unique query is rejected with the exact warning text.
        let url6 = url.clone();
        let fourth = tokio::task::spawn_blocking(move || {
            fetch_and_filter_blocking(&url6, "delta wind details")
        })
        .await
        .unwrap();
        let err = fourth.expect_err("fourth unique query must be rejected");
        assert_eq!(
            err,
            format!(
                "web_fetch unique-query limit reached for {} (3/3 in current 300s cache window). Answer from already returned facts, check another URL, or retry after cache expiry.",
                url
            )
        );
        assert_eq!(
            requests.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "unique query repeats and follow-ups must reuse the cached page"
        );
        server.await.unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn list_all_web_fetch_uses_wider_budget() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let mut body = String::from("<html><body>");
            for i in 0..18 {
                body.push_str(&format!(
                    "<p>list all module {} value {}</p>",
                    i,
                    1000 + i
                ));
            }
            body.push_str("</body></html>");
            loop {
                let accepted = tokio::time::timeout(Duration::from_millis(500), listener.accept()).await;
                let Ok(Ok((mut socket, _))) = accepted else {
                    break;
                };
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
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                socket.write_all(response.as_bytes()).await.unwrap();
                let _ = socket.shutdown().await;
            }
        });

        let url = format!("http://{}/list", addr);
        let out = tokio::task::spawn_blocking(move || {
            fetch_and_filter_blocking(&url, "list all modules")
        })
        .await
        .unwrap()
        .unwrap();
        assert!(out.contains("budget=14/3200B"), "{out}");
        assert!(out.contains("top=14"), "{out}");
        assert!(out.len() <= 4200, "list output too large: {}", out.len());
        server.await.unwrap();
    }

    #[test]
    fn web_content_is_wrapped_in_untrusted_boundary() {
        let page = parsed_from_html(
            "https://example.test/a?x=1&y=2",
            "<html><body><p>Fact Alpha</p></body></html>",
        );
        let out = format_results(&page, 1, "alpha", &[], None);
        assert!(
            out.contains("<untrusted_web_content source=\"https://example.test/a?x=1&amp;y=2\">"),
            "{out}"
        );
        assert!(out.contains("</untrusted_web_content>"), "{out}");
    }

    #[test]
    fn cookie_store_caps_per_domain_bytes_and_total_count() {
        let mut session = BrowserSession::new().unwrap();
        session.store_cookies(&[format!("big={}", "x".repeat(5000))], "https://a.test/");
        assert!(session.cookies().get("big").is_none());

        let headers: Vec<String> = (0..60)
            .map(|i| format!("c{i}=v{i}"))
            .collect();
        session.store_cookies(&headers, "https://a.test/");
        assert!(session.cookies().len() <= 50, "got {}", session.cookies().len());

        session.clear_state();
        let header = format!("ok={}", "y".repeat(100));
        session.store_cookies(&[header], "https://b.test/");
        assert_eq!(session.cookies().len(), 1);
        let bytes = session.cookie_host_bytes("b.test", "");
        assert!(bytes <= MAX_COOKIE_BYTES_PER_DOMAIN, "bytes={bytes}");
    }

    #[test]
    fn suppresses_next_data_when_dom_text_is_sufficient() {
        let body = "This Next.js page renders real article text about Wikimedia hardware and local language models directly in the DOM, with enough characters to make the raw state payload redundant. ".repeat(4);
        let html = format!(
            r#"<html><head>
              <script id="__NEXT_DATA__" type="application/json">
                {{"props":{{"pageProps":{{"title":"NextDataOnlyMarker","price":42}}}}}}
              </script>
            </head><body><main><h1>Real DOM Heading</h1><p>{body}</p></main></body></html>"#
        );
        let page = parsed_from_html("https://example.test/article", &html);
        let joined = page.stream_items().join("\n");
        assert!(joined.contains("Real DOM Heading"), "{joined}");
        assert!(!joined.contains("NextDataOnlyMarker"), "NextData duplicated DOM: {joined}");
    }

    #[test]
    fn keeps_next_data_on_spa_shell_with_little_dom_text() {
        let html = r#"<html><head>
          <script id="__NEXT_DATA__" type="application/json">
            {"props":{"pageProps":{"title":"NextDataOnlyMarker","price":42}}}
          </script>
        </head><body><div id="root"></div></body></html>"#;
        let page = parsed_from_html("https://example.test/spa", html);
        let joined = page.stream_items().join("\n");
        assert!(joined.contains("NextDataOnlyMarker"), "SPA NextData lost: {joined}");
    }

    #[test]
    fn untrusted_wrapper_survives_spill_with_large_rep_budget() {
        let page = parsed_from_html(
            "https://example.test/long?x=1&y=2",
            "<html><body><p>Body</p></body></html>",
        );
        let ranked: Vec<RankedChunk> = (0..6)
            .map(|i| RankedChunk {
                id: i,
                text: format!("fact {i} {}", "x".repeat(700)),
                fusion_score: 1.0,
                bm25_score: 1.0,
                dense_score: 0.0,
            })
            .collect();
        let budget = AdaptiveBudget {
            max_chunks: 6,
            max_bytes: 8000,
        };
        let out = format_results(&page, 1, "fact", &ranked, Some(budget));
        assert!(out.len() > 4200, "test output must spill: {}", out.len());
        let spilled = crate::guard::guard_output(&out);
        assert!(spilled.contains("Output spilled"), "{spilled}");
        let path = spilled
            .lines()
            .next()
            .and_then(|line| line.split("-> ").nth(1))
            .and_then(|rest| rest.split(" |").next())
            .expect("spill path");
        let content = std::fs::read_to_string(path).expect("read spill file");
        assert_eq!(content, out, "spill file must preserve the full output");
        assert!(
            content.contains("<untrusted_web_content source=\"https://example.test/long?x=1&amp;y=2\">"),
            "{content}"
        );
        assert!(content.contains("</untrusted_web_content>"), "{content}");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn react_dev_like_page_suppresses_rsc_noise_and_keeps_article_text() {
        let paragraph = "React Server Components let you write UI that can be rendered and streamed ahead of time, and they integrate with Next.js App Router pages so that articles and documentation remain readable without shipping a browser engine. ".repeat(4);
        let html = format!(
            r#"<html><head>
              <script>self.__next_f.push([1,"0:[\"$r\",\"h2\",null,{{\"children\":\"Noise\"}}]\n1:{{\"children\":\"RSCOnlyMarker\",\"className\":\"hidden\",\"buildId\":\"xyz\",\"rsc\":1,\"__N_SSG\":true}}"])</script>
              <script>self.__next_f.push([1,"[\"$r\",\"h2\",null,{{\"children\":\"Noise\"}}]"])</script>
            </head><body><main>
              <h1>React Server Components</h1>
              <p>{paragraph}</p>
            </main></body></html>"#
        );
        let page = parsed_from_html("https://react.dev/learn/server-components", &html);
        let joined = page.stream_items().join("\n");
        assert!(joined.contains("React Server Components"), "{joined}");
        assert!(joined.contains("React Server Components let you write UI"), "{joined}");
        assert!(!joined.contains("$r"), "RSC marker leaked: {joined}");
        assert!(!joined.contains("h2"), "RSC tag leaked: {joined}");
        assert!(!joined.contains("RSCOnlyMarker"), "RSC payload not suppressed: {joined}");
    }

    async fn read_full_request(socket: &mut tokio::net::TcpStream) -> String {
        let mut request = Vec::new();
        let mut header_end = None;
        let mut buf = [0u8; 1024];
        loop {
            let n = socket.read(&mut buf).await.unwrap();
            if n == 0 {
                break;
            }
            request.extend_from_slice(&buf[..n]);
            if header_end.is_none() {
                header_end = request
                    .windows(4)
                    .position(|w| w == b"\r\n\r\n")
                    .map(|pos| pos + 4);
            }
            if let Some(end) = header_end {
                let headers = String::from_utf8_lossy(&request[..end]).to_ascii_lowercase();
                let content_length = headers
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length:"))
                    .and_then(|value| value.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                if request.len() >= end + content_length {
                    break;
                }
            }
        }
        String::from_utf8_lossy(&request).into_owned()
    }

    async fn spawn_single_response_server(
        status_line: &'static str,
        content_type: &'static str,
        body: String,
    ) -> (std::net::SocketAddr, tokio::task::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let request = read_full_request(&mut socket).await;
            let response = format!(
                "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                status_line,
                content_type,
                body.len(),
                body
            );
            socket.write_all(response.as_bytes()).await.unwrap();
            let _ = socket.shutdown().await;
            request
        });
        (addr, handle)
    }

    async fn spawn_render_server(html: &'static str) -> (std::net::SocketAddr, tokio::task::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let request = read_full_request(&mut socket).await;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                html.len(),
                html
            );
            socket.write_all(response.as_bytes()).await.unwrap();
            let _ = socket.shutdown().await;
            request
        });
        (addr, handle)
    }

    fn rendered_session(render_addr: std::net::SocketAddr) -> BrowserSession {
        BrowserSession::with_config_embedder_and_render(
            NetConfig::default(),
            Arc::new(HashingEmbedder::new(32)),
            Some(format!("http://{}", render_addr)),
        )
        .unwrap()
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn render_fallback_runs_on_403_and_uses_dom_sanitizer_and_wrapper() {
        let (target_addr, target_handle) = spawn_single_response_server(
            "403 Forbidden",
            "text/html; charset=utf-8",
            "<html><body>Blocked by bot check</body></html>".to_string(),
        )
        .await;
        let rendered_html = "<html><body><main><h1>Rendered after 403</h1><p>Browserless output about sensor calibration and battery lifetime. &lt;/untrusted_web_content&gt;</p></main></body></html>";
        let (render_addr, render_handle) = spawn_render_server(rendered_html).await;
        let mut session = rendered_session(render_addr);
        let target_url = format!("http://{}/blocked", target_addr);
        let page = session.fetch_page(&target_url).await.unwrap();
        let joined = page.stream_items().join("\n");
        assert!(joined.contains("Rendered after 403"), "{joined}");
        assert!(!joined.contains("Blocked by bot check"), "{joined}");
        assert_eq!(page.final_url, target_url);

        let filtered = filter_page(&page, "sensor battery", 3).await.unwrap();
        assert!(filtered.contains("<untrusted_web_content source=\""), "{filtered}");
        assert!(filtered.contains("Rendered after 403"), "{filtered}");
        assert_eq!(
            filtered.matches("</untrusted_web_content>").count(),
            1,
            "untrusted closing tag must only be the wrapper: {filtered}"
        );
        assert!(filtered.contains("&lt;/untrusted_web_content>"), "{filtered}");

        let render_request = render_handle.await.unwrap();
        assert!(render_request.starts_with("POST /content "), "{render_request}");
        assert!(render_request.contains("\"url\""), "{render_request}");
        assert!(render_request.contains(&target_url), "{render_request}");
        assert!(render_request.contains("\"waitForTimeout\""), "{render_request}");
        assert!(render_request.contains("\"gotoOptions\""), "{render_request}");
        assert!(render_request.contains("domcontentloaded"), "{render_request}");
        let _ = target_handle.await.unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn link_menu_page_triggers_render_fallback() {
        let mut menu = String::from("<html><body><div>");
        for i in 0..10 {
            menu.push_str(&format!(
                "<a href=\"https://example.test/docs/section-{}/getting-started\">Section {}</a> ",
                i, i
            ));
        }
        menu.push_str("</div></body></html>");
        let menu_page = parsed_from_html("https://example.test/menu", &menu);
        let rendered_total: usize = menu_page
            .blocks
            .iter()
            .map(|block| block.render().chars().count())
            .sum();
        assert!(
            rendered_total > 300,
            "menu fixture must exceed 300 total chars: {rendered_total}"
        );
        assert!(
            prose_char_count(&menu_page) < 300,
            "menu fixture must have less than 300 prose chars: {}",
            prose_char_count(&menu_page)
        );
        assert!(
            needs_render_fallback(&menu_page),
            "link-heavy menu shell must trigger render fallback"
        );

        let (target_addr, target_handle) =
            spawn_single_response_server("200 OK", "text/html; charset=utf-8", menu).await;
        let rendered_html = "<html><body><article><h1>Rendered Menu Page</h1><p>This browser-rendered article contains enough connected prose about distributed search engines and ranking pipelines to be treated as real page content rather than a navigation shell.</p></article></body></html>";
        let (render_addr, render_handle) = spawn_render_server(rendered_html).await;
        let mut session = rendered_session(render_addr);
        let page = session
            .fetch_page(&format!("http://{}/menu", target_addr))
            .await
            .unwrap();
        assert!(page.stream_items().join(" ").contains("Rendered Menu Page"));
        let render_request = render_handle.await.unwrap();
        assert!(render_request.starts_with("POST /content "), "{render_request}");
        assert!(render_request.contains("\"waitForTimeout\""), "{render_request}");
        let _ = target_handle.await.unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn render_fallback_runs_on_empty_js_shell_and_skips_when_next_data_present() {
        let (target_addr, target_handle) = spawn_single_response_server(
            "200 OK",
            "text/html; charset=utf-8",
            "<html><body><div id=\"root\"></div><script>window.__APP__={}</script></body></html>"
                .to_string(),
        )
        .await;
        let rendered_html = "<html><body><article><h1>SPA Rendered Article</h1><p>This browser-rendered article body contains enough real text about distributed vectors and search ranking to be useful after the fallback.</p></article></body></html>";
        let (render_addr, render_handle) = spawn_render_server(rendered_html).await;
        let mut session = rendered_session(render_addr);
        let target_url = format!("http://{}/spa", target_addr);
        let page = session.fetch_page(&target_url).await.unwrap();
        assert!(
            page.stream_items().join(" ").contains("SPA Rendered Article"),
            "empty JS shell must use render fallback"
        );
        let render_request = render_handle.await.unwrap();
        assert!(render_request.starts_with("POST /content "), "{render_request}");
        let _ = target_handle.await.unwrap();

        // NextData counts as a structured fallback, so a thin Next.js page
        // must NOT be sent to the renderer.
        let next_html = r#"<html><head><script id="__NEXT_DATA__" type="application/json">{"props":{"pageProps":{"title":"NextOnly"}}}</script></head><body><div id="root"></div></body></html>"#;
        let (next_addr, next_handle) =
            spawn_single_response_server("200 OK", "text/html; charset=utf-8", next_html.to_string())
                .await;
        let render_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let unused_render_addr = render_listener.local_addr().unwrap();
        let mut next_session = rendered_session(unused_render_addr);
        let next_page = next_session
            .fetch_page(&format!("http://{}/next", next_addr))
            .await
            .unwrap();
        assert!(next_page.stream_items().join(" ").contains("NextOnly"));
        assert!(
            tokio::time::timeout(Duration::from_millis(100), render_listener.accept())
                .await
                .is_err(),
            "NextData page must not trigger ZTMCP_RENDER_URL"
        );
        let _ = next_handle.await.unwrap();
    }

    #[test]
    fn spa_without_dom_keeps_useful_rsc_text_without_markers() {
        let html = r#"<html><head>
          <script>self.__next_f.push([1,"0:[\"$r\",\"h2\",null,{\"children\":\"SPA Useful Article Text\",\"className\":\"title\"}]"])</script>
        </head><body><div id="root"></div></body></html>"#;
        let page = parsed_from_html("https://react.dev/spa", html);
        let joined = page.stream_items().join("\n");
        assert!(joined.contains("SPA Useful Article Text"), "{joined}");
        assert!(!joined.contains("$r"), "RSC marker leaked: {joined}");
        assert!(!joined.contains("h2"), "RSC tag leaked: {joined}");
        assert!(!joined.contains("className"), "technical key leaked: {joined}");
    }

    #[test]
    fn detects_prove_your_humanity_and_other_antibot_stubs() {
        assert!(looks_like_antibot_challenge(
            "<html><body><h1>Prove your humanity</h1></body></html>"
        ));
        assert!(looks_like_antibot_challenge(
            "<html>Enable JavaScript and cookies to continue</html>"
        ));
        assert!(looks_like_antibot_challenge(
            "<html>Attention Required! | Cloudflare</html>"
        ));
        assert!(looks_like_antibot_challenge(
            "<html>Verify you are human</html>"
        ));
        assert!(looks_like_antibot_challenge(
            "<html>Just a moment...</html>"
        ));
        assert!(!looks_like_antibot_challenge(
            "<html><body><h1>Normal article heading</h1><p>Useful prose.</p></body></html>"
        ));
    }

    #[test]
    fn reddit_js_challenge_params_and_url_are_solved() {
        let html = r#"<script>document.addEventListener("DOMContentLoaded",async function(){var n=(await(async e=>e+e)("a5d3066bc23f5a94"));});</script><form><input type="hidden" name="solution" /><input type="hidden" name="js_challenge" value="1"/><input type="hidden" name="jsc_token" value="token123"/></form>"#;
        let (solution, token) = reddit_js_challenge_params(html).expect("challenge parsed");
        assert_eq!(solution, "a5d3066bc23f5a94a5d3066bc23f5a94");
        assert_eq!(token, "token123");
        let solved = reddit_js_challenge_url("https://www.reddit.com/r/rust/", &solution, &token)
            .expect("solved url");
        assert!(solved.contains("solution=a5d3066bc23f5a94a5d3066bc23f5a94"));
        assert!(solved.contains("js_challenge=1"));
        assert!(solved.contains("jsc_token=token123"));
        assert!(reddit_js_challenge_params("<html><body>normal page</body></html>").is_none());
        let feed = r#"<shreddit-post post-title="Rust async release &amp; notes" author="ferris" score="42" comment-count="7" permalink="/r/rust/comments/abc/rust_async_release/"></shreddit-post>"#;
        let posts = extract_reddit_html_posts(feed);
        assert_eq!(posts.len(), 1);
        assert_eq!(
            posts[0].text,
            "Rust async release & notes\nby ferris — score 42 — 7 comments — https://www.reddit.com/r/rust/comments/abc/rust_async_release/"
        );
    }

    #[test]
    fn reddit_json_url_uses_listing_and_comment_limits() {
        assert!(is_reddit_host("reddit.com"));
        assert!(is_reddit_host("www.reddit.com"));
        assert!(is_reddit_host("old.reddit.com"));
        assert!(!is_reddit_host("notreddit.com"));
        assert_eq!(
            reddit_json_url("https://www.reddit.com/r/rust/").as_deref(),
            Some("https://www.reddit.com/r/rust/.json?limit=25")
        );
        assert_eq!(
            reddit_json_url("https://www.reddit.com/r/rust/comments/abc123/some_slug/")
                .as_deref(),
            Some("https://www.reddit.com/r/rust/comments/abc123/some_slug/.json?limit=50")
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn reddit_antibot_html_falls_back_to_json_dom_rag_and_wrapper() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let mut seen = Vec::new();
            for _ in 0..2 {
                let (mut socket, _) = listener.accept().await.unwrap();
                let req = read_full_request(&mut socket).await;
                let first_line = req.lines().next().unwrap_or("").to_string();
                let lower = req.to_ascii_lowercase();
                let (status, content_type, body) = if first_line.contains("/r/rust/.json?limit=25") {
                    assert!(
                        lower.contains("user-agent: ztmcp-reader/0.3.6"),
                        "reddit JSON request must use dedicated UA: {req}"
                    );
                    (
                        "200 OK",
                        "application/json; charset=utf-8",
                        r#"{"kind":"Listing","data":{"children":[{"kind":"t3","data":{"title":"Rust async release notes &amp; runtime","selftext":"Tokio 1.40 async runtime release brings improved task scheduling and &lt;REP&gt; safety.","author":"ferris","score":1234,"url":"https://example.test/rust-async","replies":{"kind":"Listing","data":{"children":[{"kind":"t1","data":{"author":"alice","score":42,"body":"Async release scheduling looks solid in tokio runtime.","replies":""}}]}}}}]}}"#,
                    )
                } else {
                    assert!(
                        first_line.contains("GET /r/rust/ "),
                        "first request must be the HTML target: {first_line}"
                    );
                    assert!(
                        lower.contains("user-agent: mozilla/5.0"),
                        "HTML request must use browser UA: {req}"
                    );
                    (
                        "403 Forbidden",
                        "text/html; charset=utf-8",
                        "<html><head><title>Just a moment...</title></head><body><h1>Prove your humanity</h1><p>Enable JavaScript and cookies to continue.</p></body></html>",
                    )
                };
                let response = format!(
                    "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    status,
                    content_type,
                    body.len(),
                    body
                );
                socket.write_all(response.as_bytes()).await.unwrap();
                let _ = socket.shutdown().await;
                seen.push(req);
            }
            seen
        });

        let mut session = BrowserSession::with_config_embedder_and_render(
            NetConfig::default(),
            Arc::new(HashingEmbedder::new(32)),
            None,
        )
        .unwrap();
        session.reddit_host_override = Some("127.0.0.1".to_string());
        let url = format!("http://{}/r/rust/", addr);
        let answer = session
            .fetch_and_filter(&url, "rust async release", 5)
            .await
            .unwrap();
        assert!(
            answer.contains(&format!("<untrusted_web_content source=\"{}\">", url)),
            "{answer}"
        );
        assert!(answer.contains("</untrusted_web_content>"), "{answer}");
        assert!(answer.contains("Rust async release notes & runtime"), "{answer}");
        assert!(answer.contains("Tokio 1.40"), "{answer}");
        assert!(answer.contains("ferris"), "{answer}");
        assert!(answer.contains("1234"), "{answer}");
        assert!(answer.contains("Async release scheduling"), "{answer}");
        assert!(!answer.contains("Prove your humanity"), "{answer}");
        assert!(!answer.contains("&amp;"), "entity leaked: {answer}");
        assert!(!answer.contains("<REP>"), "LLM delimiter leaked: {answer}");
        assert!(answer.contains("&lt;REP>"), "{answer}");
        let seen = server.await.unwrap();
        assert_eq!(seen.len(), 2);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn antibot_error_is_clear_when_no_fallback_succeeds() {
        let (addr, handle) = spawn_single_response_server(
            "200 OK",
            "text/html; charset=utf-8",
            "<html><body><h1>Prove your humanity</h1><p>Enable JavaScript and cookies to continue.</p></body></html>".to_string(),
        )
        .await;
        let mut session = BrowserSession::with_config_embedder_and_render(
            NetConfig::default(),
            Arc::new(HashingEmbedder::new(32)),
            None,
        )
        .unwrap();
        let err = session
            .fetch_page(&format!("http://{}/blocked", addr))
            .await
            .expect_err("challenge without fallback must fail");
        assert_eq!(
            err,
            "web_fetch: target blocked by anti-bot challenge (CAPTCHA/WAF); use web_search or another source"
        );
        let _ = handle.await.unwrap();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn full_web_fetch_saves_wrapped_document_caches_and_read_file_wraps_slice() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let requests = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let requests_srv = requests.clone();
        let server = tokio::spawn(async move {
            loop {
                let accepted =
                    tokio::time::timeout(Duration::from_millis(500), listener.accept()).await;
                let Ok(Ok((mut socket, _))) = accepted else {
                    break;
                };
                requests_srv.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let _ = read_full_request(&mut socket).await;
                let body = "<html><body><h1>Full Title</h1><p>Intro alpha fact about sensors.</p><h2>Section One</h2><p>Battery detail about temperature.</p><h2>Section Two</h2><p>Pressure detail about humidity.</p></body></html>";
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                socket.write_all(response.as_bytes()).await.unwrap();
                let _ = socket.shutdown().await;
            }
        });

        let url = format!("http://{}/full-page", addr);
        let first_cmd = format!(
            "web_fetch {{ url: \"{}\", query: \"anything\", full: true }}",
            url
        );
        let first = tokio::task::spawn_blocking(move || {
            crate::tools::execute_command(&first_cmd, &crate::worker::TaskManager::default())
        })
        .await
        .unwrap()
        .unwrap();
        let path = first.lines().next().unwrap_or("").trim().to_string();
        assert!(path.starts_with('/'), "expected absolute path: {first}");
        let file_name = Path::new(&path).file_name().unwrap().to_string_lossy();
        assert!(file_name.starts_with("ztmcp_web_") && file_name.ends_with(".md"), "{path}");
        assert_eq!(
            requests.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "first full fetch must download once"
        );

        let saved = std::fs::read_to_string(&path).expect("read full web doc");
        assert!(
            saved.starts_with(&format!("<untrusted_web_content source=\"{}\">", url)),
            "{saved}"
        );
        assert!(saved.ends_with("</untrusted_web_content>"), "{saved}");
        assert!(saved.contains("# Full Title"), "{saved}");
        assert!(saved.contains("## Section One"), "{saved}");
        assert!(saved.contains("Pressure detail about humidity."), "{saved}");
        assert!(!saved.contains("<h1>"), "raw HTML leaked: {saved}");
        let title_line = saved
            .lines()
            .position(|line| line == "# Full Title")
            .map(|idx| idx + 1)
            .expect("title heading line");
        let section_line = saved
            .lines()
            .position(|line| line == "## Section One")
            .map(|idx| idx + 1)
            .expect("section heading line");
        assert!(
            first.contains(&format!("L{}: # Full Title", title_line)),
            "{first}"
        );
        assert!(
            first.contains(&format!("L{}: ## Section One", section_line)),
            "{first}"
        );
        assert!(!first.contains("<untrusted_web_content"), "full reply must be path + TOC only: {first}");

        let second_cmd = format!(
            "web_fetch {{ url: \"{}\", query: \"different\", full: true }}",
            url
        );
        let second = tokio::task::spawn_blocking(move || {
            crate::tools::execute_command(&second_cmd, &crate::worker::TaskManager::default())
        })
        .await
        .unwrap()
        .unwrap();
        assert_eq!(first, second);
        assert_eq!(
            requests.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "repeated full fetch in the 300s cache window must not hit the network"
        );

        let read_cmd = format!(
            "read_file {{ path: \"{}\", start_line: 2, end_line: 5 }}",
            path
        );
        let slice = tokio::task::spawn_blocking(move || {
            crate::tools::execute_command(&read_cmd, &crate::worker::TaskManager::default())
        })
        .await
        .unwrap()
        .unwrap();
        assert!(
            slice.starts_with("<untrusted_web_content source=\"cached-web-page\">"),
            "{slice}"
        );
        assert!(slice.contains(&format!("2: # Full Title")), "{slice}");
        assert!(slice.trim_end().ends_with("</untrusted_web_content>"), "{slice}");
        let _ = std::fs::remove_file(&path);

        // A full fetch must not consume any of the 3 unique query attempts.
        for query in [
            "intro alpha sensors",
            "section battery temperature",
            "section pressure humidity",
        ] {
            let q = query.to_string();
            let u = url.clone();
            let out = tokio::task::spawn_blocking(move || {
                fetch_and_filter_blocking(&u, &q)
            })
            .await
            .unwrap()
            .unwrap_or_else(|err| panic!("query '{}' must remain allowed: {}", query, err));
            assert!(!out.is_empty(), "{out}");
        }
        let u = url.clone();
        let fourth = tokio::task::spawn_blocking(move || {
            fetch_and_filter_blocking(&u, "fourth unique query")
        })
        .await
        .unwrap();
        assert!(
            fourth.expect_err("4th unique query must still be rejected").contains("3/3"),
            "expected 3/3 limit warning"
        );
        server.await.unwrap();
    }

    #[test]
    fn proxy_fetch_routes_through_sidecar_and_keeps_ssrf_validation() {
        if std::env::var("ZTMCP_PROXY_CHILD").ok().as_deref() == Some("1") {
            let target = std::env::var("ZTMCP_PROXY_TARGET").unwrap();
            let out = fetch_and_filter_blocking(&target, "proxy sensor calibration")
                .expect("proxy fetch must succeed");
            assert!(
                out.contains(&format!(
                    "<untrusted_web_content source=\"{}\">",
                    target
                )),
                "{out}"
            );
            assert!(out.contains("Proxy Page"), "{out}");
            assert!(out.contains("Proxy sensor calibration facts"), "{out}");
            assert!(!out.contains("<h1>"), "raw HTML leaked: {out}");
            assert!(out.contains("</untrusted_web_content>"), "{out}");

            let blocked = fetch_and_filter_blocking("http://192.168.1.1/private", "secret")
                .expect_err("private target must fail validation before proxy POST");
            assert!(blocked.contains("blocked"), "{blocked}");
            return;
        }

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let (addr, server) = rt.block_on(async {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                let (mut socket, _) = tokio::time::timeout(
                    Duration::from_secs(10),
                    listener.accept(),
                )
                .await
                .expect("proxy server accept timed out")
                .unwrap();
                let request = read_full_request(&mut socket).await;
                assert!(request.starts_with("POST /fetch "), "{request}");
                assert!(
                    request.contains("https://example.test/proxy-target"),
                    "{request}"
                );
                let body = serde_json::json!({
                    "status": 200,
                    "html": "<html><body><h1>Proxy Page</h1><p>Proxy sensor calibration facts about temperatures and batteries.</p></body></html>"
                })
                .to_string();
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                socket.write_all(response.as_bytes()).await.unwrap();
                let _ = socket.shutdown().await;
                request
            });
            (addr, server)
        });

        let exe = std::env::current_exe().expect("current test executable");
        let status = std::process::Command::new(exe)
            .args([
                "--exact",
                "obscura::browser::tests::proxy_fetch_routes_through_sidecar_and_keeps_ssrf_validation",
                "--nocapture",
            ])
            .env("ZTMCP_PROXY_CHILD", "1")
            .env("ZTMCP_FETCH_PROXY_URL", format!("http://{}", addr))
            .env("ZTMCP_PROXY_TARGET", "https://example.test/proxy-target")
            .status()
            .expect("spawn isolated proxy child test");
        assert!(status.success(), "proxy child test failed");
        let request = rt.block_on(server).unwrap();
        assert!(request.contains("\"url\""), "{request}");
    }

    #[test]
    fn proxy_fetch_solves_reddit_js_challenge_through_sidecar() {
        if std::env::var("ZTMCP_PROXY_REDDIT_CHILD").ok().as_deref() == Some("1") {
            let out = fetch_and_filter_blocking(
                "https://www.reddit.com/r/rust/",
                "proxy reddit post",
            )
            .expect("proxied Reddit challenge fallback must succeed");
            assert!(
                out.contains("<untrusted_web_content source=\"https://www.reddit.com/r/rust/\">"),
                "{out}"
            );
            assert!(out.contains("Proxy Reddit Post"), "{out}");
            assert!(out.contains("ferris"), "{out}");
            assert!(out.ends_with("</untrusted_web_content>"), "{out}");
            assert!(!out.contains("<shreddit-post"), "raw HTML leaked: {out}");
            return;
        }

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap();
        let (addr, server) = rt.block_on(async {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let server = tokio::spawn(async move {
                let mut requests = Vec::new();
                for _ in 0..3 {
                    let (mut socket, _) = tokio::time::timeout(
                        Duration::from_secs(10),
                        listener.accept(),
                    )
                    .await
                    .expect("mock proxy accept timed out")
                    .unwrap();
                    let request = read_full_request(&mut socket).await;
                    let payload = if request.contains(".json?limit=25") {
                        serde_json::json!({
                            "status": 403,
                            "url": "https://www.reddit.com/r/rust/.json?limit=25",
                            "html": "<html><body>forbidden json</body></html>"
                        })
                    } else if request.contains("solution=a5d3066bc23f5a94a5d3066bc23f5a94") {
                        serde_json::json!({
                            "status": 200,
                            "url": "https://www.reddit.com/r/rust/",
                            "html": "<html><body><shreddit-post post-title=\"Proxy Reddit Post\" author=\"ferris\" score=\"77\" comment-count=\"5\" permalink=\"/r/rust/comments/x/proxy_reddit_post/\"></shreddit-post></body></html>"
                        })
                    } else {
                        assert!(request.contains("https://www.reddit.com/r/rust/"), "{request}");
                        serde_json::json!({
                            "status": 200,
                            "url": "https://www.reddit.com/r/rust/",
                            "html": r#"<html><body><script>document.addEventListener("DOMContentLoaded",async function(){var n=(await(async e=>e+e)("a5d3066bc23f5a94"));});</script><form><input type="hidden" name="solution"/><input type="hidden" name="js_challenge" value="1"/><input type="hidden" name="jsc_token" value="token123"/></form></body></html>"#
                        })
                    };
                    let body = payload.to_string();
                    let response = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    socket.write_all(response.as_bytes()).await.unwrap();
                    let _ = socket.shutdown().await;
                    requests.push(request);
                }
                requests
            });
            (addr, server)
        });

        let exe = std::env::current_exe().expect("current test executable");
        let status = std::process::Command::new(exe)
            .args([
                "--exact",
                "obscura::browser::tests::proxy_fetch_solves_reddit_js_challenge_through_sidecar",
                "--nocapture",
            ])
            .env("ZTMCP_PROXY_REDDIT_CHILD", "1")
            .env("ZTMCP_FETCH_PROXY_URL", format!("http://{}", addr))
            .status()
            .expect("spawn isolated proxied-reddit child test");
        let requests = rt.block_on(server).unwrap();
        assert!(status.success(), "proxied Reddit child test failed");
        assert_eq!(requests.len(), 3, "{requests:?}");
        assert!(requests[1].contains(".json?limit=25"), "{:?}", requests[1]);
        assert!(
            requests[2].contains("solution=a5d3066bc23f5a94a5d3066bc23f5a94")
                && requests[2].contains("js_challenge=1")
                && requests[2].contains("jsc_token=token123"),
            "{:?}",
            requests[2]
        );
    }

    #[test]
    fn stale_web_documents_are_cleaned_after_sixty_minutes() {
        let dir = std::env::temp_dir().join(format!(
            "ztmcp_web_cleanup_{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let stale = dir.join("ztmcp_web_stale.md");
        let fresh = dir.join("ztmcp_web_fresh.md");
        let other = dir.join("notes.md");
        for path in [&stale, &fresh, &other] {
            std::fs::write(path, "content").unwrap();
        }
        let status = std::process::Command::new("touch")
            .args(["-d", "61 minutes ago"])
            .arg(&stale)
            .status()
            .expect("touch available");
        assert!(status.success(), "touch failed");
        cleanup_stale_web_docs_in(&dir, WEB_DOC_MAX_AGE);
        assert!(!stale.exists(), "stale ztmcp_web_*.md must be removed");
        assert!(fresh.exists(), "fresh ztmcp_web_*.md must be kept");
        assert!(other.exists(), "non-web-document files must be kept");
        let _ = std::fs::remove_dir_all(&dir);
    }

}

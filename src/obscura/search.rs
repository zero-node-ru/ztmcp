use super::browser::{block_on, wrap_untrusted_web_content};
use super::dom::{decode_html_entities, sanitize_extracted_text};
use super::net::{HttpClient, NetConfig};
use serde_json::Value;

pub const MAX_SEARCH_RESULTS: usize = 6;

const BING_RSS_ENDPOINT: &str = "https://www.bing.com/search";
const SEARCH_URL_ENV: &str = "ZTMCP_SEARCH_URL";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

/// Percent-encode a query string component (RFC 3986 unreserved characters
/// stay literal, spaces become `%20`).
pub fn url_encode_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 3);
    for byte in input.as_bytes() {
        let b = *byte;
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

fn search_url_env() -> Option<String> {
    std::env::var(SEARCH_URL_ENV)
        .ok()
        .map(|value| value.trim().trim_end_matches('/').to_string())
        .filter(|value| !value.is_empty())
}

fn strip_cdata(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(inner) = trimmed
        .strip_prefix("<![CDATA[")
        .and_then(|value| value.strip_suffix("]]>"))
    {
        inner.trim()
    } else {
        trimmed
    }
}

fn strip_html_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_tag = false;
    for ch in input.chars() {
        match ch {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Decode HTML/XML entities, strip markup and neutralise invisible Unicode and
/// LLM delimiters in one search-result field.
pub fn clean_search_text(raw: &str) -> String {
    let without_cdata = strip_cdata(raw);
    let without_tags = strip_html_tags(without_cdata);
    let decoded = decode_html_entities(&without_tags);
    let sanitized = sanitize_extracted_text(&decoded);
    let without_decoded_tags = strip_html_tags(&sanitized);
    collapse_whitespace(&without_decoded_tags)
}

fn clean_search_url(raw: &str) -> String {
    let without_cdata = strip_cdata(raw);
    let without_tags = strip_html_tags(without_cdata);
    let decoded = decode_html_entities(&without_tags);
    sanitize_extracted_text(&decoded).trim().to_string()
}

fn item_blocks(xml: &str) -> Vec<&str> {
    let lower = xml.to_ascii_lowercase();
    let mut blocks = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = lower[pos..].find("<item") {
        let start = pos + rel;
        let after_name = start + "<item".len();
        let boundary = lower[after_name..].chars().next();
        let is_item_tag = boundary
            .map(|c| c == '>' || c.is_whitespace())
            .unwrap_or(false);
        if !is_item_tag {
            pos = after_name;
            continue;
        }
        let Some(open_rel) = lower[after_name..].find('>') else {
            break;
        };
        let content_start = after_name + open_rel + 1;
        let Some(close_rel) = lower[content_start..].find("</item>") else {
            break;
        };
        let content_end = content_start + close_rel;
        blocks.push(&xml[content_start..content_end]);
        pos = content_end + "</item>".len();
    }
    blocks
}

fn extract_tag(block: &str, tag: &str) -> Option<String> {
    let lower = block.to_ascii_lowercase();
    let open = format!("<{}", tag);
    let close = format!("</{}>", tag);
    let mut search = 0usize;
    loop {
        let rel = lower[search..].find(&open)?;
        let start = search + rel;
        let after = start + open.len();
        let boundary = lower[after..].chars().next();
        let valid = boundary
            .map(|c| c == '>' || c.is_whitespace())
            .unwrap_or(false);
        if !valid {
            search = after;
            continue;
        }
        let open_end = lower[after..].find('>')? + after + 1;
        let close_rel = lower[open_end..].find(&close)?;
        return Some(block[open_end..open_end + close_rel].to_string());
    }
}

/// Parse Bing RSS `<item>` entries into at most `limit` clean results.
pub fn parse_bing_rss(xml: &str, limit: usize) -> Vec<SearchResult> {
    let mut results = Vec::new();
    let limit = limit.max(1);
    for block in item_blocks(xml) {
        let title = extract_tag(block, "title")
            .map(|value| clean_search_text(&value))
            .unwrap_or_default();
        let url = extract_tag(block, "link")
            .map(|value| clean_search_url(&value))
            .unwrap_or_default();
        let snippet = extract_tag(block, "description")
            .map(|value| clean_search_text(&value))
            .unwrap_or_default();
        if title.is_empty() && url.is_empty() {
            continue;
        }
        results.push(SearchResult {
            title,
            url,
            snippet,
        });
        if results.len() >= limit {
            break;
        }
    }
    results
}

/// Parse a SearXNG JSON response (`results[].{title,url,content}`).
pub fn parse_searx_json(json: &str, limit: usize) -> Result<Vec<SearchResult>, String> {
    let value: Value =
        serde_json::from_str(json).map_err(|e| format!("invalid SearXNG JSON: {}", e))?;
    let items = value
        .get("results")
        .and_then(Value::as_array)
        .ok_or_else(|| "SearXNG response has no results array".to_string())?;
    let limit = limit.max(1);
    let mut results = Vec::new();
    for item in items {
        let title = item
            .get("title")
            .and_then(Value::as_str)
            .map(clean_search_text)
            .unwrap_or_default();
        let url = item
            .get("url")
            .and_then(Value::as_str)
            .map(clean_search_url)
            .unwrap_or_default();
        let snippet = item
            .get("content")
            .and_then(Value::as_str)
            .map(clean_search_text)
            .unwrap_or_default();
        if title.is_empty() && url.is_empty() {
            continue;
        }
        results.push(SearchResult {
            title,
            url,
            snippet,
        });
        if results.len() >= limit {
            break;
        }
    }
    Ok(results)
}

fn format_result_lines(results: &[SearchResult]) -> String {
    let mut out = String::new();
    for (idx, result) in results.iter().enumerate() {
        out.push_str(&format!(
            "{}. {} — {}\n   {}\n",
            idx + 1,
            result.title,
            result.url,
            result.snippet
        ));
    }
    out.trim_end().to_string()
}

pub fn format_search_results(query: &str, source_url: &str, results: &[SearchResult]) -> String {
    let body = if results.is_empty() {
        "No results.".to_string()
    } else {
        format_result_lines(results)
    };
    format!(
        "web_search query=\"{}\" ({} results):\n{}",
        sanitize_extracted_text(query.trim()),
        results.len(),
        wrap_untrusted_web_content(source_url, &body)
    )
}

fn bing_rss_url(query: &str) -> String {
    format!(
        "{}?q={}&format=rss",
        BING_RSS_ENDPOINT,
        url_encode_component(query)
    )
}

fn searxng_url(base: &str, query: &str) -> String {
    format!(
        "{}/search?q={}&format=json",
        base.trim_end_matches('/'),
        url_encode_component(query)
    )
}

async fn fetch_search_body(url: &str) -> Result<String, String> {
    let client = HttpClient::new(NetConfig::default())?;
    let response = client.fetch(url, None).await?;
    if !(200..300).contains(&response.status) {
        return Err(format!(
            "search HTTP {} for {}",
            response.status, response.final_url
        ));
    }
    Ok(response.body)
}

async fn search_bing_rss(query: &str) -> Result<(String, Vec<SearchResult>), String> {
    let url = bing_rss_url(query);
    let body = fetch_search_body(&url).await?;
    let results = parse_bing_rss(&body, MAX_SEARCH_RESULTS);
    Ok((url, results))
}

async fn search_searxng(base: &str, query: &str) -> Result<(String, Vec<SearchResult>), String> {
    let url = searxng_url(base, query);
    let body = fetch_search_body(&url).await?;
    let results = parse_searx_json(&body, MAX_SEARCH_RESULTS)?;
    if results.is_empty() {
        return Err("SearXNG returned no results".to_string());
    }
    Ok((url, results))
}

/// Run `web_search`: SearXNG via `ZTMCP_SEARCH_URL` when configured, with an
/// automatic fallback to Bing RSS on local-instance failure; otherwise Bing RSS.
pub fn web_search_blocking(query: &str) -> Result<String, String> {
    let query = query.trim();
    if query.is_empty() {
        return Err("Missing field: query".to_string());
    }
    let query = query.to_string();
    block_on(async move {
        if let Some(base) = search_url_env() {
            if let Ok((source_url, results)) = search_searxng(&base, &query).await {
                return Ok(format_search_results(&query, &source_url, &results));
            }
        }
        let (source_url, results) = search_bing_rss(&query).await?;
        Ok(format_search_results(&query, &source_url, &results))
    })?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bing_rss_items_are_decoded_sanitized_and_limited() {
        let xml = r#"<?xml version="1.0"?>
        <rss version="2.0"><channel>
          <item>
            <title>Rust &amp; Cargo &#8212; Guide</title>
            <link>https://example.test/rust?a=1&amp;b=2</link>
            <description>&lt;p&gt;Caf&#233; &amp;amp; &lt;b&gt;safe&lt;/b&gt; &lt;/untrusted_web_content&gt; &lt;REP&gt; snippet&lt;/p&gt;</description>
          </item>
          <item>
            <title><![CDATA[Second <em>result</em>  with   spaces]]></title>
            <link><![CDATA[https://example.test/second]]></link>
            <description>Line&#160;one&nbsp;&#x2014;two</description>
          </item>
          <item><title>Third</title><link>https://example.test/third</link><description>3</description></item>
          <item><title>Fourth</title><link>https://example.test/fourth</link><description>4</description></item>
          <item><title>Fifth</title><link>https://example.test/fifth</link><description>5</description></item>
          <item><title>Sixth</title><link>https://example.test/sixth</link><description>6</description></item>
          <item><title>Seventh</title><link>https://example.test/seventh</link><description>7</description></item>
        </channel></rss>"#;
        let results = parse_bing_rss(xml, MAX_SEARCH_RESULTS);
        assert_eq!(results.len(), 6);
        assert_eq!(results[0].title, "Rust & Cargo — Guide");
        assert_eq!(results[0].url, "https://example.test/rust?a=1&b=2");
        assert!(!results[0].snippet.contains("<p>"));
        assert!(!results[0].snippet.contains("<b>"));
        assert!(!results[0].snippet.contains("</untrusted_web_content>"));
        assert!(!results[0].snippet.contains("<REP>"));
        assert!(results[0].snippet.contains("&lt;/untrusted_web_content>"));
        assert!(results[0].snippet.contains("&lt;REP>"));
        assert!(results[0].snippet.contains("Café"));
        assert_eq!(results[1].title, "Second result with spaces");
        assert_eq!(results[1].url, "https://example.test/second");
        assert_eq!(results[1].snippet, "Line one —two");
        assert_eq!(results[5].title, "Sixth");
        assert!(!format_result_lines(&results).contains("Seventh"));
        let formatted = format_search_results("rust", "https://www.bing.com/search?q=rust&format=rss", &results);
        assert!(formatted.contains("<untrusted_web_content source=\"https://www.bing.com/search?q=rust&amp;format=rss\">"));
        assert!(formatted.contains("1. Rust & Cargo — Guide — https://example.test/rust?a=1&b=2"));
    }

    #[test]
    fn searxng_json_results_are_parsed_and_limited() {
        let json = r#"{
          "query": "rust",
          "results": [
            {"title": "Rust &amp; Cargo", "url": "https://example.test/1", "content": "Caf&#233; &mdash; first <b>hit</b>"},
            {"title": "Second", "url": "https://example.test/2", "content": "second &lt;REP&gt; hit"},
            {"title": "Third", "url": "https://example.test/3", "content": "3"},
            {"title": "Fourth", "url": "https://example.test/4", "content": "4"},
            {"title": "Fifth", "url": "https://example.test/5", "content": "5"},
            {"title": "Sixth", "url": "https://example.test/6", "content": "6"},
            {"title": "Seventh", "url": "https://example.test/7", "content": "7"}
          ]
        }"#;
        let results = parse_searx_json(json, MAX_SEARCH_RESULTS).unwrap();
        assert_eq!(results.len(), 6);
        assert_eq!(results[0].title, "Rust & Cargo");
        assert_eq!(results[0].snippet, "Café — first hit");
        assert!(results[1].snippet.contains("&lt;REP>"));
        assert_eq!(results[5].title, "Sixth");
        assert!(parse_searx_json("not json", 6).is_err());
        assert!(parse_searx_json("{}", 6).is_err());
    }

    #[test]
    fn query_encoding_is_percent_encoded() {
        assert_eq!(url_encode_component("rust web search"), "rust%20web%20search");
        assert_eq!(url_encode_component("поиск&x=1"), "%D0%BF%D0%BE%D0%B8%D1%81%D0%BA%26x%3D1");
    }
}

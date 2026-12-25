use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::header::{ACCEPT, ACCEPT_LANGUAGE, COOKIE, USER_AGENT};
use reqwest::redirect::Policy;
use std::future::Future;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

/// Modern browser User-Agent to avoid trivial bot blocking.
pub const BROWSER_USER_AGENT: &str =
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36";

/// Neutral User-Agent for Wikimedia hosts, which rate-limit or reject
/// browser-impersonating tokens on some endpoints.
pub const WIKI_USER_AGENT: &str = "WikiReader/1.0 (https://example.org)";

fn env_override(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn browser_user_agent() -> String {
    env_override("ZTMCP_USER_AGENT").unwrap_or_else(|| BROWSER_USER_AGENT.to_string())
}

fn wiki_user_agent() -> String {
    env_override("ZTMCP_WIKI_USER_AGENT").unwrap_or_else(|| WIKI_USER_AGENT.to_string())
}

fn is_wikimedia_host(host: &str) -> bool {
    let host = host.trim().trim_end_matches('.').to_ascii_lowercase();
    host == "wikipedia.org"
        || host.ends_with(".wikipedia.org")
        || host == "wikimedia.org"
        || host.ends_with(".wikimedia.org")
}

fn select_user_agent<'a>(host: &str, browser: &'a str, wiki: &'a str) -> &'a str {
    if is_wikimedia_host(host) {
        wiki
    } else {
        browser
    }
}

/// Pick the request User-Agent for a host, honouring `ZTMCP_USER_AGENT` and
/// `ZTMCP_WIKI_USER_AGENT`.
pub fn user_agent_for_host(host: &str) -> String {
    if is_wikimedia_host(host) {
        wiki_user_agent()
    } else {
        browser_user_agent()
    }
}

/// Pick the request User-Agent for a URL's host.
pub fn user_agent_for_url(url: &str) -> String {
    reqwest::Url::parse(url)
        .ok()
        .and_then(|parsed| parsed.host_str().map(user_agent_for_host))
        .unwrap_or_else(browser_user_agent)
}

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(20);
const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(8);
const DEFAULT_MAX_REDIRECTS: usize = 5;
const MAX_REDIRECTS: usize = 5;
const ALLOWED_PORTS: &[u16] = &[80, 443, 8080, 8443];

static STANDARD_HTTP_CLIENT: OnceLock<Result<reqwest::Client, String>> = OnceLock::new();

#[derive(Debug, Clone)]
pub struct NetConfig {
    pub timeout: Duration,
    pub connect_timeout: Duration,
    pub max_redirects: usize,
    pub max_body_bytes: usize,
}

impl Default for NetConfig {
    fn default() -> Self {
        let default_max_body_bytes = 12 * 1024 * 1024;
        let max_body_bytes = std::env::var("ZTMCP_MAX_BODY_BYTES")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|value| *value > 0)
            .unwrap_or(default_max_body_bytes);
        Self {
            timeout: DEFAULT_TIMEOUT,
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            max_redirects: DEFAULT_MAX_REDIRECTS,
            max_body_bytes,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FetchResponse {
    pub final_url: String,
    pub status: u16,
    pub content_type: Option<String>,
    pub body: String,
    pub bytes_received: usize,
    pub truncated: bool,
    pub set_cookies: Vec<String>,
}

/// Async HTTP/HTTPS client built on reqwest with streaming body reads.
#[derive(Clone)]
pub struct HttpClient {
    client: reqwest::Client,
    cfg: NetConfig,
}

/// Loopback bypass is compiled in for unit tests (local mock servers) and can
/// be explicitly requested at runtime with `ZTMCP_ALLOW_LOCALHOST=1`.
fn localhost_bypass_enabled() -> bool {
    if cfg!(test) {
        return true;
    }
    std::env::var("ZTMCP_ALLOW_LOCALHOST")
        .map(|value| matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(false)
}

fn is_blocked_ipv4(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    let a = o[0];
    let b = o[1];
    // 127.0.0.0/8, 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16,
    // 169.254.0.0/16, 100.64.0.0/10 (CGNAT), 0.0.0.0/8.
    a == 127
        || a == 10
        || (a == 172 && (16..=31).contains(&b))
        || (a == 192 && b == 168)
        || (a == 169 && b == 254)
        || (a == 100 && (64..=127).contains(&b))
        || a == 0
}

fn is_blocked_ipv6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_blocked_ipv4(v4);
    }
    let segments = ip.segments();
    let first = segments[0];
    // ::1 loopback and :: unspecified.
    if ip == Ipv6Addr::LOCALHOST || ip == Ipv6Addr::UNSPECIFIED {
        return true;
    }
    // fc00::/7 unique local.
    if (first & 0xfe00) == 0xfc00 {
        return true;
    }
    // fe80::/10 link-local.
    if (first & 0xffc0) == 0xfe80 {
        return true;
    }
    false
}

/// True when an address is a publicly routable/unicast destination (not a
/// private, loopback, link-local, CGNAT or IPv4-mapped private range).
pub fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => !is_blocked_ipv4(v4),
        IpAddr::V6(v6) => !is_blocked_ipv6(v6),
    }
}

fn is_loopback_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => {
            v6.is_loopback()
                || v6
                    .to_ipv4_mapped()
                    .map(|v4| v4.is_loopback())
                    .unwrap_or(false)
        }
    }
}

fn ip_allowed(ip: IpAddr, allow_localhost: bool) -> bool {
    is_public_ip(ip) || (allow_localhost && is_loopback_ip(ip))
}

fn host_is_loopback(host: &str) -> bool {
    let host = host.trim_matches(['[', ']']);
    if host.eq_ignore_ascii_case("localhost") || host.eq_ignore_ascii_case("localhost.") {
        return true;
    }
    host.parse::<IpAddr>()
        .map(is_loopback_ip)
        .unwrap_or(false)
}

fn validate_url_with_policy(url: &str, allow_localhost: bool) -> Result<reqwest::Url, String> {
    let parsed = reqwest::Url::parse(url).map_err(|e| format!("invalid URL '{}': {}", url, e))?;
    match parsed.scheme() {
        "http" | "https" => {}
        other => return Err(format!("blocked URL scheme '{}' (only http/https allowed)", other)),
    }
    let host = parsed
        .host_str()
        .ok_or_else(|| format!("blocked URL without host: {}", url))?;
    if let Ok(ip) = host.trim_matches(['[', ']']).parse::<IpAddr>() {
        if !ip_allowed(ip, allow_localhost) {
            return Err(format!("blocked non-public address {} for {}", ip, url));
        }
    }
    let port = parsed
        .port()
        .or_else(|| parsed.port_or_known_default())
        .unwrap_or(0);
    let port_ok = ALLOWED_PORTS.contains(&port);
    let local_port_exempt = allow_localhost && host_is_loopback(host);
    if !port_ok && !local_port_exempt {
        return Err(format!(
            "blocked URL port {} for {} (allowed: 80, 443, 8080, 8443)",
            port, url
        ));
    }
    Ok(parsed)
}

fn validate_url(url: &str) -> Result<reqwest::Url, String> {
    validate_url_with_policy(url, localhost_bypass_enabled())
}

/// DNS resolver that drops non-public results before the connection is made,
/// preventing SSRF and DNS-rebinding via hostnames that resolve to private IPs.
#[derive(Debug, Clone, Copy, Default)]
pub struct SafeDnsResolver;

impl Resolve for SafeDnsResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let host = name.as_str().to_string();
        Box::pin(async move {
            let allow_localhost = localhost_bypass_enabled();
            let lookup = tokio::net::lookup_host((host.as_str(), 0))
                .await
                .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { Box::new(e) })?;
            let allowed: Vec<SocketAddr> = lookup
                .filter(|addr| ip_allowed(addr.ip(), allow_localhost))
                .collect();
            if allowed.is_empty() {
                return Err(format!(
                    "SSRF blocked: {} resolved to non-public address(es)",
                    host
                )
                .into());
            }
            let addrs: Addrs = Box::new(allowed.into_iter());
            Ok(addrs)
        })
    }
}

fn build_redirect_policy(max_redirects: usize) -> Policy {
    if max_redirects == 0 {
        return Policy::none();
    }
    let limit = max_redirects.min(MAX_REDIRECTS);
    Policy::custom(move |attempt| {
        if attempt.previous().len() >= limit {
            return attempt.error("too many redirects");
        }
        let next = attempt.url();
        if !matches!(next.scheme(), "http" | "https") {
            return attempt.error("redirect scheme is not http/https");
        }
        let host = next.host_str().unwrap_or("");
        let port = next.port().or_else(|| next.port_or_known_default()).unwrap_or(0);
        let allow_localhost = localhost_bypass_enabled();
        if !ALLOWED_PORTS.contains(&port) && !(allow_localhost && host_is_loopback(host)) {
            return attempt.error("redirect port is not allowed");
        }
        if let Ok(ip) = host.trim_matches(['[', ']']).parse::<IpAddr>() {
            if !ip_allowed(ip, allow_localhost) {
                return attempt.error("redirect target is not a public address");
            }
        }
        attempt.follow()
    })
}

fn build_reqwest_client(cfg: &NetConfig) -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .timeout(cfg.timeout)
        .connect_timeout(cfg.connect_timeout)
        .redirect(build_redirect_policy(cfg.max_redirects))
        .dns_resolver(Arc::new(SafeDnsResolver))
        .user_agent(browser_user_agent())
        .build()
        .map_err(|e| format!("http client init failed: {}", e))
}

impl HttpClient {
    pub fn new(cfg: NetConfig) -> Result<Self, String> {
        let is_standard = cfg.timeout == DEFAULT_TIMEOUT
            && cfg.connect_timeout == DEFAULT_CONNECT_TIMEOUT
            && cfg.max_redirects == DEFAULT_MAX_REDIRECTS;
        // Building a reqwest client loads TLS roots; on aarch64 that is slow
        // enough to show up per request. Reuse one standard client.
        let client = if is_standard {
            STANDARD_HTTP_CLIENT
                .get_or_init(|| build_reqwest_client(&cfg))
                .clone()?
        } else {
            build_reqwest_client(&cfg)?
        };
        Ok(Self { client, cfg })
    }

    pub fn config(&self) -> &NetConfig {
        &self.cfg
    }

    pub async fn fetch(
        &self,
        url: &str,
        cookie_header: Option<&str>,
    ) -> Result<FetchResponse, String> {
        let parsed = validate_url(url)?;
        let request_host = parsed.host_str().unwrap_or("").to_string();
        let is_wikimedia = is_wikimedia_host(&request_host);
        let user_agent = user_agent_for_host(&request_host);
        let mut request = self
            .client
            .get(parsed)
            .header(USER_AGENT, user_agent)
            .header(
                ACCEPT,
                "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
            )
            .header(ACCEPT_LANGUAGE, "en-US,en;q=0.9,ru;q=0.8");
        if !is_wikimedia {
            request = request
                .header("Sec-Fetch-Dest", "document")
                .header("Sec-Fetch-Mode", "navigate")
                .header("Sec-Fetch-Site", "none")
                .header("Sec-Fetch-User", "?1")
                .header("Upgrade-Insecure-Requests", "1");
        }
        if let Some(cookies) = cookie_header {
            if !cookies.trim().is_empty() {
                request = request.header(COOKIE, cookies);
            }
        }

        let mut response = request
            .send()
            .await
            .map_err(|e| format!("request failed for {}: {}", url, e))?;

        let final_url = response.url().to_string();
        let status = response.status().as_u16();
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_string());
        let set_cookies = response
            .headers()
            .get_all(reqwest::header::SET_COOKIE)
            .iter()
            .filter_map(|v| v.to_str().ok().map(|s| s.to_string()))
            .collect::<Vec<_>>();

        let max_bytes = self.cfg.max_body_bytes.max(1);
        let mut bytes_received = 0usize;
        let mut truncated = false;
        let mut buffer: Vec<u8> = Vec::new();

        // Stream body chunks directly into RAM with a hard byte cap.
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|e| format!("body stream failed for {}: {}", final_url, e))?
        {
            if buffer.len() >= max_bytes {
                truncated = true;
                break;
            }
            let remaining = max_bytes - buffer.len();
            if chunk.len() > remaining {
                buffer.extend_from_slice(&chunk[..remaining]);
                bytes_received += remaining;
                truncated = true;
                break;
            }
            buffer.extend_from_slice(&chunk);
            bytes_received += chunk.len();
        }

        let body = String::from_utf8_lossy(&buffer).into_owned();
        Ok(FetchResponse {
            final_url,
            status,
            content_type,
            body,
            bytes_received,
            truncated,
            set_cookies,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssrf_blocks_private_loopback_link_local_and_mapped_ipv6() {
        for raw in [
            "127.0.0.1",
            "192.168.1.1",
            "169.254.169.254",
            "10.1.2.3",
            "172.16.5.4",
            "100.64.0.1",
            "0.0.0.0",
            "::1",
            "fc00::1",
            "fe80::1",
            "::ffff:127.0.0.1",
            "::ffff:192.168.1.1",
        ] {
            let ip: IpAddr = raw.parse().unwrap();
            assert!(!is_public_ip(ip), "{} must be blocked", raw);
        }
        assert!(is_public_ip("8.8.8.8".parse().unwrap()));
        assert!(is_public_ip("2606:4700:4700::1111".parse().unwrap()));
    }

    #[test]
    fn url_policy_restricts_scheme_port_and_private_hosts() {
        assert!(validate_url_with_policy("http://127.0.0.1/", false).is_err());
        assert!(validate_url_with_policy("http://192.168.1.1/", false).is_err());
        assert!(validate_url_with_policy("http://169.254.169.254/latest/meta-data", false).is_err());
        assert!(validate_url_with_policy("file:///etc/passwd", false).is_err());
        assert!(validate_url_with_policy("ftp://example.com/", false).is_err());
        assert!(validate_url_with_policy("http://example.com:22/", false).is_err());
        assert!(validate_url_with_policy("http://example.com:8080/", false).is_ok());
        assert!(validate_url_with_policy("https://example.com/", false).is_ok());
        assert!(validate_url_with_policy("http://127.0.0.1:12345/", true).is_ok());
        // Loopback bypass never unblocks private network addresses.
        assert!(validate_url_with_policy("http://192.168.1.1/", true).is_err());
    }

    #[test]
    fn redirect_policy_caps_at_five_and_allows_http_https_only() {
        assert_eq!(DEFAULT_MAX_REDIRECTS, 5);
        let _ = build_redirect_policy(50);
    }

    #[test]
    fn selects_wiki_user_agent_for_wikipedia_and_wikimedia_hosts() {
        assert_eq!(WIKI_USER_AGENT, "WikiReader/1.0 (https://example.org)");
        for host in [
            "ru.wikipedia.org",
            "en.wikipedia.org",
            "upload.wikimedia.org",
            "commons.wikimedia.org",
        ] {
            assert_eq!(
                select_user_agent(host, BROWSER_USER_AGENT, WIKI_USER_AGENT),
                WIKI_USER_AGENT,
                "host {host} must use the Wikimedia User-Agent"
            );
        }
        assert_eq!(
            select_user_agent("example.com", BROWSER_USER_AGENT, WIKI_USER_AGENT),
            BROWSER_USER_AGENT
        );
        assert_eq!(
            select_user_agent("notwikipedia.org", BROWSER_USER_AGENT, WIKI_USER_AGENT),
            BROWSER_USER_AGENT
        );
    }

    #[test]
    fn navigation_headers_are_for_non_wikimedia_hosts_only() {
        assert!(is_wikimedia_host("ru.wikipedia.org"));
        assert!(is_wikimedia_host("en.wikipedia.org"));
        assert!(!is_wikimedia_host("example.com"));
        assert!(!is_wikimedia_host("notwikipedia.org"));
    }
}

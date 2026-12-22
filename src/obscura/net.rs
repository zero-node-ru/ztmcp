use reqwest::header::{ACCEPT, ACCEPT_LANGUAGE, COOKIE, USER_AGENT};
use reqwest::redirect::Policy;
use std::sync::OnceLock;
use std::time::Duration;

/// Modern browser User-Agent to avoid trivial bot blocking.
pub const BROWSER_USER_AGENT: &str =
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36";

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(20);
const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(8);
const DEFAULT_MAX_REDIRECTS: usize = 10;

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

fn build_reqwest_client(cfg: &NetConfig) -> Result<reqwest::Client, String> {
    let redirect = if cfg.max_redirects == 0 {
        Policy::none()
    } else {
        Policy::limited(cfg.max_redirects)
    };
    reqwest::Client::builder()
        .timeout(cfg.timeout)
        .connect_timeout(cfg.connect_timeout)
        .redirect(redirect)
        .user_agent(BROWSER_USER_AGENT)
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
        let mut request = self
            .client
            .get(url)
            .header(USER_AGENT, BROWSER_USER_AGENT)
            .header(
                ACCEPT,
                "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
            )
            .header(ACCEPT_LANGUAGE, "en-US,en;q=0.9,ru;q=0.8");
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

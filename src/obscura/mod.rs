//! Embedded lean headless browser core (Obscura) for Milestone 2.
//! Compiled only with `--features web-rag`; no CLI and no CDP server.
#![allow(dead_code)]
#![allow(unused_imports)]

pub mod browser;
pub mod dom;
pub mod js;
pub mod net;
pub mod profile;
pub mod search;

pub use browser::{
    fetch_and_filter_blocking, fetch_facts_adaptive_blocking, fetch_facts_blocking,
    filter_html_facts_blocking, AdaptiveBudget, AdaptiveFacts, BrowserSession, ParsedPage,
};
pub use profile::{DomainProfile, DomainProfiles};
pub use dom::{parse_html, DomArena, ObscuraDomExtractor, TextBlock};
pub use js::{extract_embedded_data, EmbeddedData, EmbeddedKind};
pub use net::{HttpClient, NetConfig};
pub use search::{
    format_search_results, parse_bing_rss, parse_searx_json, web_search_blocking, SearchResult,
};

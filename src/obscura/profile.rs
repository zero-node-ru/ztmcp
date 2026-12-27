//! Lightweight per-host statistics ("reverse cookies"): remember how heavy a
//! domain usually is so the next fetch can pick a larger rep budget up front.
//!
//! Stored as JSON in `~/.cache/ztmcp/domain_profiles.json` with `0600`
//! permissions on Unix (override with `ZTMCP_PROFILE_PATH`).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const DEFAULT_PROFILE_PATH: &str = ".cache/ztmcp/domain_profiles.json";
/// Resolve the default profile cache path under `$HOME`.
pub fn default_profile_path() -> PathBuf {
    match std::env::var_os("HOME") {
        Some(home) if !home.is_empty() => PathBuf::from(home).join(DEFAULT_PROFILE_PATH),
        _ => PathBuf::from(DEFAULT_PROFILE_PATH),
    }
}

pub const LARGE_BLOCK_THRESHOLD: usize = 60;
pub const LARGE_BYTES_THRESHOLD: usize = 150_000;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomainProfile {
    #[serde(default)]
    pub requests: u64,
    #[serde(default)]
    pub last_fetched_bytes: usize,
    #[serde(default)]
    pub avg_fetched_bytes: usize,
    #[serde(default)]
    pub last_blocks: usize,
    #[serde(default)]
    pub avg_blocks: usize,
    #[serde(default)]
    pub max_chunks: usize,
    #[serde(default)]
    pub max_bytes: usize,
}

impl DomainProfile {
    /// A host counts as "large" when its average or most recent page is heavy
    /// or block-rich.
    pub fn is_large(&self) -> bool {
        self.avg_blocks >= LARGE_BLOCK_THRESHOLD
            || self.avg_fetched_bytes >= LARGE_BYTES_THRESHOLD
            || self.last_blocks >= LARGE_BLOCK_THRESHOLD
            || self.last_fetched_bytes >= LARGE_BYTES_THRESHOLD
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct DomainProfiles {
    hosts: BTreeMap<String, DomainProfile>,
}

impl DomainProfiles {
    /// Load the cache; a missing or corrupt file yields an empty profile set
    /// (the cache is an optimization, never a hard dependency).
    pub fn load(path: &Path) -> Self {
        fs::read_to_string(path)
            .ok()
            .and_then(|raw| serde_json::from_str(&raw).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("profile dir {}: {}", parent.display(), e))?;
            }
        }
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("profile serialize: {}", e))?;
        #[cfg(unix)]
        {
            use std::io::Write;
            use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
            use std::sync::atomic::{AtomicU64, Ordering};
            static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let file_name = path
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("domain_profiles.json");
            let tmp = path.with_file_name(format!(
                ".{}.tmp.{}.{}",
                file_name,
                std::process::id(),
                seq
            ));
            let write_result = (|| -> Result<(), String> {
                let mut file = fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(&tmp)
                    .map_err(|e| format!("profile open {}: {}", tmp.display(), e))?;
                file.write_all(json.as_bytes())
                    .map_err(|e| format!("profile write {}: {}", tmp.display(), e))?;
                file.flush()
                    .map_err(|e| format!("profile flush {}: {}", tmp.display(), e))?;
                let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
                fs::rename(&tmp, path)
                    .map_err(|e| format!("profile rename {}: {}", path.display(), e))?;
                Ok(())
            })();
            if write_result.is_err() {
                let _ = fs::remove_file(&tmp);
            }
            write_result
        }
        #[cfg(not(unix))]
        {
            fs::write(path, json).map_err(|e| format!("profile write {}: {}", path.display(), e))
        }
    }

    pub fn get(&self, host: &str) -> Option<&DomainProfile> {
        self.hosts.get(host)
    }

    pub fn hosts(&self) -> &BTreeMap<String, DomainProfile> {
        &self.hosts
    }

    pub fn is_large(&self, host: &str) -> bool {
        self.get(host).map(DomainProfile::is_large).unwrap_or(false)
    }

    /// Record one fetch and update running averages and the last budget.
    pub fn record(
        &mut self,
        host: &str,
        fetched_bytes: usize,
        blocks: usize,
        max_chunks: usize,
        max_bytes: usize,
    ) -> &DomainProfile {
        let entry = self.hosts.entry(host.to_string()).or_default();
        let previous = entry.requests as u128;
        let next = previous + 1;
        entry.avg_fetched_bytes =
            ((entry.avg_fetched_bytes as u128 * previous + fetched_bytes as u128) / next)
                as usize;
        entry.avg_blocks =
            ((entry.avg_blocks as u128 * previous + blocks as u128) / next) as usize;
        entry.requests += 1;
        entry.last_fetched_bytes = fetched_bytes;
        entry.last_blocks = blocks;
        entry.max_chunks = max_chunks;
        entry.max_bytes = max_bytes;
        entry
    }
}

/// Extract a lowercase host (without port/userinfo) from a URL.
pub fn host_of(url: &str) -> String {
    let rest = url
        .split_once("://")
        .map(|(_, r)| r)
        .unwrap_or(url);
    let authority = rest
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default();
    let host_port = authority
        .rsplit_once('@')
        .map(|(_, h)| h)
        .unwrap_or(authority);
    if let Some(stripped) = host_port.strip_prefix('[') {
        if let Some((v6, _)) = stripped.split_once(']') {
            return v6.to_ascii_lowercase();
        }
    }
    host_port
        .split(':')
        .next()
        .unwrap_or(host_port)
        .to_ascii_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_path(tag: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "ztmcp_profile_test_{}_{}.json",
            std::process::id(),
            tag
        ));
        let _ = fs::remove_file(&p);
        p
    }

    #[test]
    fn profile_save_and_load_roundtrip() {
        let path = temp_path("roundtrip");
        let mut profiles = DomainProfiles::default();
        profiles.record("example.com", 100_000, 40, 9, 3000);
        profiles.record("example.com", 300_000, 80, 9, 3000);
        profiles.record("small.test", 20_000, 12, 5, 1500);
        profiles.save(&path).unwrap();

        let loaded = DomainProfiles::load(&path);
        assert_eq!(loaded, profiles);
        let ex = loaded.get("example.com").unwrap();
        assert_eq!(ex.requests, 2);
        assert_eq!(ex.last_fetched_bytes, 300_000);
        assert_eq!(ex.avg_fetched_bytes, 200_000);
        assert_eq!(ex.last_blocks, 80);
        assert_eq!(ex.avg_blocks, 60);
        assert_eq!(ex.max_chunks, 9);
        assert_eq!(ex.max_bytes, 3000);
        assert!(loaded.is_large("example.com"));
        assert!(!loaded.is_large("small.test"));
        assert!(!loaded.is_large("unknown.test"));

        // A heavy most-recent page marks the host large even if the average is low.
        let mut mixed = DomainProfiles::default();
        mixed.record("mixed.test", 10_000, 5, 5, 1500);
        mixed.record("mixed.test", 10_000, 5, 5, 1500);
        mixed.record("mixed.test", 10_000, 80, 9, 3000);
        assert_eq!(mixed.get("mixed.test").unwrap().avg_blocks, 30);
        assert!(mixed.is_large("mixed.test")); // last page is block-rich
        mixed.record("mixed.test", 10_000, 5, 9, 3000);
        assert!(!mixed.is_large("mixed.test")); // avg 26, last 5

        // Corrupt cache must degrade to an empty profile set, not panic.
        fs::write(&path, "{not json").unwrap();
        assert!(DomainProfiles::load(&path).hosts().is_empty());
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn host_extraction_strips_scheme_port_and_userinfo() {
        assert_eq!(host_of("https://Example.COM:8443/a?b=1"), "example.com");
        assert_eq!(host_of("http://user:pw@127.0.0.2:8080/x"), "127.0.0.2");
        assert_eq!(host_of("http://[::1]:9000/"), "::1");
    }
    #[test]
    fn default_profile_path_uses_home_cache_directory() {
        let path = default_profile_path();
        assert!(
            path.ends_with(".cache/ztmcp/domain_profiles.json"),
            "unexpected default profile path: {}",
            path.display()
        );
        assert!(!path.to_string_lossy().contains(".tmcp_tmp"));
    }

    #[cfg(unix)]
    #[test]
    fn profile_save_sets_0600_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let path = temp_path("perms");
        let mut profiles = DomainProfiles::default();
        profiles.record("example.com", 1000, 2, 5, 1500);
        profiles.save(&path).unwrap();
        let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "domain_profiles.json must be 0600, got {mode:o}");
        let _ = fs::remove_file(&path);
    }

}

//! In-RAM source code outline and BM25 search (Tier 1, all feature profiles).
//!
//! Pure Rust, no external parser or C dependencies: a line-oriented skeleton
//! extractor for common languages plus a compact lexical code search built on
//! the shared `crate::bm25::Bm25Index`.

use crate::bm25::{tokenize, Bm25Index};
#[cfg(feature = "bge-m3")]
use crate::rag::pipeline::{cosine_similarity, dense_candidate_cap};
#[cfg(feature = "bge-m3")]
use crate::rag::rrf::rrf_fuse;
#[cfg(feature = "bge-m3")]
use crate::rag::ChunkEmbedder;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

const IGNORED_DIRS: &[&str] = &[".git", "target", "node_modules", ".tmcp_tmp"];
const IGNORED_FILES: &[&str] = &[
    "Cargo.lock",
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
];
const TOP_K: usize = 6;
const MAX_OUTPUT_BYTES: usize = 2800;
const DEFINITION_BOOST: f64 = 1.35;
const DEFS_DEFINITION_BOOST: f64 = 1.8;
const REFS_DEFINITION_PENALTY: f64 = 0.5;
const REFS_TEST_PENALTY: f64 = 0.25;
const REFS_CALL_BOOST: f64 = 1.4;
const WINDOW_LINES: usize = 35;
/// Fold a busy directory instead of printing hundreds of file lines even when
/// an explicit depth would otherwise expand it.
const MAX_DIR_LIST_ENTRIES: usize = 16;
const MAX_BLOCK_LINES: usize = 45;
const MAX_MAP_SYMBOLS: usize = 8;
const AUTO_OUTLINE_DEPTH_THRESHOLD: usize = 40;
const AUTO_OUTLINE_DEPTH: usize = 2;
const FRAGMENT_CACHE_CAPACITY: usize = 4;
#[cfg(feature = "bge-m3")]
const DENSE_LEAD_FRAGMENTS: usize = 32;
/// Code fragments are much longer than web chunks and BGE-M3 is CPU-only:
/// keep lexical-hit reranking to a compact top slice; only the empty-BM25
/// fallback expands to all 32 lead fragments.
#[cfg(feature = "bge-m3")]
const DENSE_RERANK_FRAGMENTS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Syntax {
    Rust,
    Python,
    Brace,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchMode {
    Hybrid,
    Literal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchScope {
    All,
    Defs,
    Refs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodeSearchOptions {
    pub mode: SearchMode,
    pub scope: SearchScope,
    pub refresh: bool,
}

impl Default for CodeSearchOptions {
    fn default() -> Self {
        Self {
            mode: SearchMode::Hybrid,
            scope: SearchScope::All,
            refresh: false,
        }
    }
}

impl SearchMode {
    fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim).filter(|v| !v.is_empty()) {
            None => Ok(SearchMode::Hybrid),
            Some(raw) => match raw.to_ascii_lowercase().as_str() {
                "hybrid" => Ok(SearchMode::Hybrid),
                "literal" => Ok(SearchMode::Literal),
                _ => Err(format!(
                    "Unknown code_search mode '{}' (expected hybrid or literal)",
                    raw
                )),
            },
        }
    }
}

impl SearchScope {
    fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim).filter(|v| !v.is_empty()) {
            None => Ok(SearchScope::All),
            Some(raw) => match raw.to_ascii_lowercase().as_str() {
                "all" => Ok(SearchScope::All),
                "defs" => Ok(SearchScope::Defs),
                "refs" => Ok(SearchScope::Refs),
                _ => Err(format!(
                    "Unknown code_search scope '{}' (expected all, defs, or refs)",
                    raw
                )),
            },
        }
    }
}

fn definition_multiplier(scope: SearchScope, is_definition: bool) -> f64 {
    match (scope, is_definition) {
        (SearchScope::All, true) => DEFINITION_BOOST,
        (SearchScope::Defs, true) => DEFS_DEFINITION_BOOST,
        (_, _) => 1.0,
    }
}

/// Ranking multiplier for a fragment given its scope, whether it lives in a
/// test block/file, and whether it declares a symbol.
///
/// `scope: "refs"` is designed to surface real production call sites: test
/// fragments are heavily down-weighted, declarations are penalized, and
/// non-test call sites receive a boost.
fn fragment_scope_multiplier(scope: SearchScope, in_test: bool, is_definition: bool) -> f64 {
    match scope {
        SearchScope::Refs => {
            if in_test {
                REFS_TEST_PENALTY
            } else if is_definition {
                REFS_DEFINITION_PENALTY
            } else {
                REFS_CALL_BOOST
            }
        }
        _ => definition_multiplier(scope, is_definition),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ItemKind {
    Fn,
    Struct,
    Enum,
    Trait,
    Impl,
    Mod,
    Class,
    Def,
    Function,
    Func,
    Interface,
    Directive,
    CfgTest,
}

impl ItemKind {
    fn label(self) -> &'static str {
        match self {
            ItemKind::Fn => "fn",
            ItemKind::Struct => "struct",
            ItemKind::Enum => "enum",
            ItemKind::Trait => "trait",
            ItemKind::Impl => "impl",
            ItemKind::Mod => "mod",
            ItemKind::Class => "class",
            ItemKind::Def => "def",
            ItemKind::Function => "function",
            ItemKind::Func => "func",
            ItemKind::Interface => "interface",
            ItemKind::Directive => "directive",
            ItemKind::CfgTest => "cfg-test",
        }
    }

    fn is_semantic_block(self) -> bool {
        matches!(
            self,
            ItemKind::Fn
                | ItemKind::Struct
                | ItemKind::Enum
                | ItemKind::Trait
                | ItemKind::Class
                | ItemKind::Def
                | ItemKind::Function
                | ItemKind::Func
                | ItemKind::Interface
        )
    }
}

#[derive(Debug, Clone)]
struct OutlineEntry {
    start: usize,
    end: usize,
    signature: String,
    kind: ItemKind,
    public: bool,
    indent: usize,
    name: Option<String>,
    syntax: Syntax,
}

#[derive(Debug, Clone)]
struct WalkedFile {
    full: PathBuf,
    display: String,
}

#[derive(Debug, Clone)]
struct Fragment {
    path: String,
    start: usize,
    end: usize,
    text: String,
    in_test: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CacheFingerprint {
    file_count: usize,
    total_bytes: u64,
    max_mtime: Option<SystemTime>,
}

#[derive(Debug, Clone)]
struct FragmentCacheEntry {
    key: PathBuf,
    fingerprint: CacheFingerprint,
    fragments: Arc<Vec<Fragment>>,
    index: Arc<Bm25Index>,
    embeddings: Arc<Mutex<HashMap<usize, Vec<f32>>>>,
}

#[derive(Clone)]
struct SearchCorpus {
    fragments: Arc<Vec<Fragment>>,
    index: Arc<Bm25Index>,
    #[cfg_attr(not(feature = "bge-m3"), allow(dead_code))]
    embeddings: Arc<Mutex<HashMap<usize, Vec<f32>>>>,
}

#[cfg(test)]
static CACHE_HITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn fragment_cache() -> &'static Mutex<Vec<FragmentCacheEntry>> {
    static CACHE: OnceLock<Mutex<Vec<FragmentCacheEntry>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

fn get_cached_search(key: &Path, fingerprint: &CacheFingerprint) -> Option<SearchCorpus> {
    let mut cache = fragment_cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let pos = cache.iter().position(|entry| entry.key == key)?;
    if cache[pos].fingerprint != *fingerprint {
        cache.remove(pos);
        return None;
    }
    let entry = cache.remove(pos);
    let corpus = SearchCorpus {
        fragments: Arc::clone(&entry.fragments),
        index: Arc::clone(&entry.index),
        embeddings: Arc::clone(&entry.embeddings),
    };
    cache.insert(0, entry);
    #[cfg(test)]
    CACHE_HITS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    Some(corpus)
}

fn put_cached_search(
    key: PathBuf,
    fingerprint: CacheFingerprint,
    fragments: Arc<Vec<Fragment>>,
    index: Arc<Bm25Index>,
) -> SearchCorpus {
    let embeddings = Arc::new(Mutex::new(HashMap::new()));
    let corpus = SearchCorpus {
        fragments: Arc::clone(&fragments),
        index: Arc::clone(&index),
        embeddings: Arc::clone(&embeddings),
    };
    let mut cache = fragment_cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(pos) = cache.iter().position(|entry| entry.key == key) {
        cache.remove(pos);
    }
    cache.insert(
        0,
        FragmentCacheEntry {
            key,
            fingerprint,
            fragments,
            index,
            embeddings,
        },
    );
    cache.truncate(FRAGMENT_CACHE_CAPACITY);
    corpus
}

/// Drop every cached fragment corpus, BM25 index and embedding map. Called
/// after `edit_file` so the next `code_search` rereads the changed file even
/// when the modification timestamp/size fingerprint is unchanged.
pub fn invalidate_fragment_cache() {
    fragment_cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clear();
}

/// Split camelCase / snake_case / mixed alpha-digit identifiers into lowercase
/// subwords (`LoopGuard` -> `loop`, `guard`; `decode_html_entities` ->
/// `decode`, `html`, `entities`). Ordinary lowercase words emit nothing.
fn split_identifier_words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split(|c: char| !c.is_alphanumeric() && c != '_') {
        if raw.is_empty() {
            continue;
        }
        let has_separator = raw.contains('_');
        if !has_separator && !raw.chars().any(|c| c.is_uppercase() || c.is_ascii_digit()) {
            continue;
        }
        for chunk in raw.split('_') {
            if chunk.is_empty() {
                continue;
            }
            let chars: Vec<char> = chunk.chars().collect();
            let mut parts: Vec<&[char]> = Vec::new();
            let mut start = 0usize;
            for i in 1..chars.len() {
                let prev = chars[i - 1];
                let cur = chars[i];
                let boundary = (prev.is_lowercase() && cur.is_uppercase())
                    || (prev.is_uppercase()
                        && cur.is_uppercase()
                        && i + 1 < chars.len()
                        && chars[i + 1].is_lowercase())
                    || (prev.is_alphabetic() && cur.is_ascii_digit())
                    || (prev.is_ascii_digit() && cur.is_alphabetic());
                if boundary {
                    parts.push(&chars[start..i]);
                    start = i;
                }
            }
            parts.push(&chars[start..]);
            let split = has_separator || parts.len() > 1;
            if !split {
                continue;
            }
            for part in parts {
                if part.len() < 2 {
                    continue;
                }
                let word: String = part.iter().collect::<String>().to_lowercase();
                if word.chars().count() >= 2 {
                    out.push(word);
                }
            }
        }
    }
    out
}

fn searchable_text(text: &str) -> String {
    let words = split_identifier_words(text);
    if words.is_empty() {
        return text.to_string();
    }
    let extra: usize = words.iter().map(|w| w.len() + 1).sum();
    let mut doc = String::with_capacity(text.len() + extra + 1);
    doc.push_str(text);
    doc.push('\n');
    for word in words {
        doc.push_str(&word);
        doc.push(' ');
    }
    doc
}

fn expand_search_query(query: &str) -> String {
    let words = split_identifier_words(query);
    if words.is_empty() {
        query.to_string()
    } else {
        format!("{} {}", query, words.join(" "))
    }
}

fn build_search_index(fragments: &[Fragment]) -> Bm25Index {
    Bm25Index::from_documents(fragments.iter().map(|f| searchable_text(&f.text)))
}

/// Extract a compact structural outline of a source file or directory tree.
pub fn code_outline(path: &str, max_depth: Option<usize>) -> Result<String, String> {
    let raw = if path.trim().is_empty() { "." } else { path.trim() };
    let target = Path::new(raw);
    let meta = fs::symlink_metadata(target).map_err(|e| format!("{}: {}", raw, e))?;
    if meta.is_dir() {
        let mut files = Vec::new();
        collect_files(target, target, raw, &mut files)?;
        files.sort_by(|a, b| a.display.cmp(&b.display));
        let effective_depth = match max_depth {
            Some(depth) => Some(depth),
            None if files.len() > AUTO_OUTLINE_DEPTH_THRESHOLD => Some(AUTO_OUTLINE_DEPTH),
            None => None,
        };
        let mut out = format!("# outline {} ({} files)\n", normalize_display(raw), files.len());
        match effective_depth {
            None => {
                for wf in &files {
                    if let Some(line) = outline_file_line(&wf.full, &wf.display) {
                        out.push_str(&line);
                        out.push('\n');
                    }
                }
            }
            Some(depth) => {
                let mut lines = Vec::new();
                collect_outline_entries(target, target, raw, 0, depth, &mut lines)?;
                for line in lines {
                    out.push_str(&line);
                    out.push('\n');
                }
            }
        }
        Ok(out)
    } else if meta.is_file() {
        let content = read_text_file(target)?;
        let syntax = syntax_for_path(target, &content);
        let entries = parse_outline(&content, syntax);
        let lines = content.lines().count();
        let mut out = format!(
            "# outline {} ({} lines, {} items)\n",
            normalize_display(raw),
            lines,
            entries.len()
        );
        for entry in &entries {
            out.push_str(&format!(
                "L{}-L{} {}\n",
                entry.start, entry.end, entry.signature
            ));
        }
        Ok(out)
    } else {
        Err(format!("Unsupported path: {}", raw))
    }
}

/// Locate a symbol declaration (`fn`, `struct`, `enum`, `trait`, `impl`,
/// `class`, `def`, `const`, `static`, `type`, ...) in a source file and return
/// its inclusive 1-based line range.
pub fn find_symbol_range(
    path: &str,
    content: &str,
    symbol: &str,
) -> Result<(usize, usize), String> {
    let target = symbol.trim();
    if target.is_empty() {
        return Err("Missing field: symbol".to_string());
    }
    let syntax = syntax_for_path(Path::new(path), content);
    let lines: Vec<&str> = content.lines().collect();
    let mut matches: Vec<(usize, usize)> = Vec::new();

    for entry in parse_outline(content, syntax) {
        let matched = if entry.kind == ItemKind::Impl {
            signature_mentions_ident(&entry.signature, target)
        } else {
            entry.name.as_deref() == Some(target)
        };
        if matched {
            matches.push((entry.start, entry.end));
        }
    }

    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        if let Some(name) = extra_declaration_name(trimmed) {
            if name == target {
                let end = statement_definition_end(&lines, idx) + 1;
                matches.push((idx + 1, end.max(idx + 1)));
            }
        }
    }

    matches.sort_by_key(|(start, _)| *start);
    matches
        .first()
        .copied()
        .ok_or_else(|| format!("Symbol '{}' not found in {}", target, path))
}

fn collect_symbol_candidates(content: &str, syntax: Syntax) -> Vec<(String, usize)> {
    let mut out: Vec<(String, usize)> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    for entry in parse_outline(content, syntax) {
        let name = if let Some(name) = entry.name.clone() {
            Some(name)
        } else if entry.kind == ItemKind::Impl {
            impl_target_name(&entry.signature)
        } else {
            None
        };
        if let Some(name) = name {
            if !name.is_empty() && seen.insert(name.clone()) {
                out.push((name, entry.start));
            }
        }
    }
    for (idx, line) in content.lines().enumerate() {
        if let Some(name) = extra_declaration_name(line.trim_start()) {
            if !name.is_empty() && seen.insert(name.clone()) {
                out.push((name, idx + 1));
            }
        }
    }
    out
}

fn impl_target_name(signature: &str) -> Option<String> {
    let rest = keyword_after(signature.trim_start(), "impl")?;
    let rest = skip_angle_generics(rest.trim_start());
    let target = rest.split_once(" for ").map(|(_, after)| after).unwrap_or(rest);
    take_ident(target.trim_start())
}

fn skip_angle_generics(mut rest: &str) -> &str {
    if !rest.starts_with('<') {
        return rest;
    }
    let mut depth = 0i32;
    for (idx, ch) in rest.char_indices() {
        match ch {
            '<' => depth += 1,
            '>' => {
                depth -= 1;
                if depth == 0 {
                    rest = &rest[idx + 1..];
                    return rest.trim_start();
                }
            }
            _ => {}
        }
    }
    rest
}

fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j] + cost).min(prev[j + 1] + 1).min(curr[j] + 1);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

fn common_prefix_len(a_lower: &str, b_lower: &str) -> usize {
    a_lower
        .chars()
        .zip(b_lower.chars())
        .take_while(|(x, y)| x == y)
        .count()
}

/// Rank nearby symbol names for a failed `read_file { symbol }` lookup:
/// case-insensitive substring matches first, then common-prefix/Levenshtein
/// closeness; returns at most 5 `(name, declaration_line)` pairs.
pub fn suggest_symbols(path: &str, content: &str, symbol: &str) -> Vec<(String, usize)> {
    let target = symbol.trim();
    if target.is_empty() {
        return Vec::new();
    }
    let syntax = syntax_for_path(Path::new(path), content);
    let mut candidates = collect_symbol_candidates(content, syntax);
    if candidates.is_empty() {
        return candidates;
    }
    let target_lower = target.to_lowercase();
    candidates.sort_by_key(|(name, line)| {
        let lower = name.to_lowercase();
        let substring = lower.contains(&target_lower) || target_lower.contains(&lower);
        let prefix = common_prefix_len(&lower, &target_lower);
        let distance = edit_distance(&lower, &target_lower);
        (
            !substring,
            std::cmp::Reverse(prefix),
            distance,
            lower.len().abs_diff(target_lower.len()),
            lower,
            *line,
        )
    });
    candidates.truncate(5);
    candidates
}

fn signature_mentions_ident(signature: &str, target: &str) -> bool {
    signature
        .split(|ch: char| !(ch.is_alphanumeric() || ch == '_'))
        .any(|token| token == target)
}

fn extra_declaration_name(trimmed: &str) -> Option<String> {
    if trimmed.is_empty()
        || trimmed.starts_with("//")
        || trimmed.starts_with("/*")
        || trimmed.starts_with('*')
        || trimmed.starts_with('#')
    {
        return None;
    }
    let mut rest = trimmed;
    loop {
        if let Some(after) = strip_pub(rest) {
            rest = after;
            continue;
        }
        let mut progressed = false;
        for modifier in [
            "export",
            "public",
            "private",
            "protected",
            "declare",
            "default",
            "final",
            "abstract",
            "readonly",
            "async",
            "unsafe",
            "inline",
            "virtual",
            "override",
        ] {
            if let Some(after) = strip_prefix_word(rest, modifier) {
                rest = after;
                progressed = true;
                break;
            }
        }
        if progressed {
            continue;
        }
        if let Some(after) = strip_prefix_word(rest, "extern") {
            let trimmed_after = after.trim_start();
            if let Some(literal) = trimmed_after.strip_prefix('"') {
                if let Some(end) = literal.find('"') {
                    rest = literal[end + 1..].trim_start();
                    continue;
                }
            }
            rest = trimmed_after;
            continue;
        }
        break;
    }
    if let Some(after) = keyword_after(rest, "const") {
        let after = after.trim_start();
        if strip_prefix_word(after, "fn").is_some() {
            return None;
        }
        return take_ident(after);
    }
    if let Some(after) = keyword_after(rest, "static") {
        let after = after.trim_start();
        let after = strip_prefix_word(after, "mut").unwrap_or(after);
        return take_ident(after);
    }
    if let Some(after) = keyword_after(rest, "type") {
        return take_ident(after);
    }
    None
}

fn statement_definition_end(lines: &[&str], start: usize) -> usize {
    let limit = (start + 80).min(lines.len());
    let mut quote: Option<u8> = None;
    let mut escaped = false;
    let mut in_block_comment = false;
    let mut parens = 0i32;
    let mut brackets = 0i32;
    let mut braces = 0i32;
    let mut saw_braces = false;
    for (j, line) in lines.iter().enumerate().take(limit).skip(start) {
        let bytes = line.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if in_block_comment {
                if i + 1 < bytes.len() && b == b'*' && bytes[i + 1] == b'/' {
                    in_block_comment = false;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if let Some(q) = quote {
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == q {
                    quote = None;
                }
                i += 1;
                continue;
            }
            if i + 1 < bytes.len() && b == b'/' && bytes[i + 1] == b'/' {
                break;
            }
            if i + 1 < bytes.len() && b == b'/' && bytes[i + 1] == b'*' {
                in_block_comment = true;
                i += 2;
                continue;
            }
            match b {
                b'"' | b'\'' | b'`' => quote = Some(b),
                b'(' => parens += 1,
                b')' => parens -= 1,
                b'[' => brackets += 1,
                b']' => brackets -= 1,
                b'{' => {
                    braces += 1;
                    saw_braces = true;
                }
                b'}' => braces -= 1,
                b';' if parens <= 0 && brackets <= 0 && braces <= 0 => return j,
                _ => {}
            }
            i += 1;
        }
        if j > start
            && quote.is_none()
            && !in_block_comment
            && saw_braces
            && parens <= 0
            && brackets <= 0
            && braces <= 0
        {
            return j;
        }
    }
    start
}

fn outline_file_line(full: &Path, display: &str) -> Option<String> {
    let bytes = fs::read(full).ok()?;
    if bytes.contains(&0) {
        return None;
    }
    let content = String::from_utf8(bytes).ok()?;
    let syntax = syntax_for_path(full, &content);
    let entries = parse_outline(&content, syntax);
    let line_count = content.lines().count();
    let mut symbols = Vec::new();
    let mut extra = 0usize;
    for entry in &entries {
        if let Some(sym) = symbol_summary(entry) {
            if symbols.len() < MAX_MAP_SYMBOLS {
                symbols.push(sym);
            } else {
                extra += 1;
            }
        }
    }
    if symbols.is_empty() {
        Some(format!("{} ({}L)", display, line_count))
    } else {
        let mut line = format!("{} ({}L): {}", display, line_count, symbols.join(", "));
        if extra > 0 {
            line.push_str(&format!(" (+{} more)", extra));
        }
        Some(line)
    }
}

fn collect_outline_entries(
    root: &Path,
    current: &Path,
    base: &str,
    dir_depth: usize,
    max_depth: usize,
    out: &mut Vec<String>,
) -> Result<(), String> {
    let read_dir = fs::read_dir(current).map_err(|e| format!("{}: {}", current.display(), e))?;
    let mut entries: Vec<_> = read_dir.filter_map(Result::ok).collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let file_type = match entry.file_type() {
            Ok(t) => t,
            Err(_) => continue,
        };
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if file_type.is_dir() {
            if IGNORED_DIRS.contains(&name_str.as_ref()) {
                continue;
            }
            let child_depth = dir_depth + 1;
            let rel = entry
                .path()
                .strip_prefix(root)
                .unwrap_or(&entry.path())
                .to_path_buf();
            let busy_dir = child_depth >= 1
                && fs::read_dir(entry.path())
                    .map(|rd| rd.filter_map(Result::ok).count() > MAX_DIR_LIST_ENTRIES)
                    .unwrap_or(false);
            if child_depth >= max_depth || busy_dir {
                let display = format!("{}/", join_display(base, &rel));
                let (files, lines) = summarize_text_tree(&entry.path())?;
                out.push(format!("{} ({} files, {}L)", display, files, lines));
            } else {
                collect_outline_entries(root, &entry.path(), base, child_depth, max_depth, out)?;
            }
        } else if file_type.is_file() {
            if IGNORED_FILES.contains(&name_str.as_ref()) {
                continue;
            }
            let file_depth = dir_depth + 1;
            if file_depth <= max_depth {
                let rel = entry
                    .path()
                    .strip_prefix(root)
                    .unwrap_or(&entry.path())
                    .to_path_buf();
                let display = join_display(base, &rel);
                if let Some(line) = outline_file_line(&entry.path(), &display) {
                    out.push(line);
                }
            }
        }
    }
    Ok(())
}

fn summarize_text_tree(dir: &Path) -> Result<(usize, usize), String> {
    let mut files = Vec::new();
    collect_files(dir, dir, "", &mut files)?;
    let mut file_count = 0usize;
    let mut line_count = 0usize;
    for wf in files {
        let bytes = match fs::read(&wf.full) {
            Ok(b) => b,
            Err(_) => continue,
        };
        if bytes.contains(&0) {
            continue;
        }
        let content = match String::from_utf8(bytes) {
            Ok(s) => s,
            Err(_) => continue,
        };
        file_count += 1;
        line_count += content.lines().count();
    }
    Ok((file_count, line_count))
}

#[cfg(feature = "bge-m3")]
struct FusedSearch {
    ranked: Vec<(usize, f64)>,
    bm25_scores: HashMap<usize, f64>,
    dense_scores: HashMap<usize, f64>,
}

/// Adaptive dense candidate pool: BM25 top hits plus the first 32 fragments
/// when lexical matches are scarce/empty (e.g. a Russian semantic query over
/// English identifiers), capped by `dense_candidate_cap(total)`.
#[cfg(feature = "bge-m3")]
fn dense_candidate_ids(total: usize, bm25_ranked: &[(usize, f64)]) -> Vec<usize> {
    if total == 0 {
        return Vec::new();
    }
    let limit = if bm25_ranked.is_empty() {
        DENSE_LEAD_FRAGMENTS
    } else {
        DENSE_RERANK_FRAGMENTS
    };
    let cap = dense_candidate_cap(total).min(total).min(limit);
    let mut ids = Vec::with_capacity(cap);
    let mut seen = HashSet::with_capacity(cap);
    for (id, _) in bm25_ranked {
        if ids.len() >= cap {
            break;
        }
        if *id < total && seen.insert(*id) {
            ids.push(*id);
        }
    }
    if bm25_ranked.is_empty() {
        for id in 0..total.min(DENSE_LEAD_FRAGMENTS) {
            if ids.len() >= cap {
                break;
            }
            if seen.insert(id) {
                ids.push(id);
            }
        }
    }
    ids
}

/// Keep dense inputs bounded so a huge minified fragment cannot make the
/// tokenizer scan megabytes before BGE-M3's 512-token truncation.
#[cfg(feature = "bge-m3")]
const DENSE_TEXT_BYTES: usize = 2048;

#[cfg(feature = "bge-m3")]
fn dense_text(text: &str) -> String {
    if text.len() <= DENSE_TEXT_BYTES {
        return text.to_string();
    }
    let cut = floor_char_boundary(text, DENSE_TEXT_BYTES);
    text[..cut].to_string()
}

#[cfg(feature = "bge-m3")]
fn run_hybrid_search(
    corpus: &SearchCorpus,
    query: &str,
    bm25_ranked: &[(usize, f64)],
    scope: SearchScope,
) -> Option<FusedSearch> {
    let embedder = crate::rag::bge_m3::BgeM3Embedder::shared_default()?;
    if !embedder.weights_available() && !embedder.auto_download_enabled() {
        return None;
    }
    let candidate_ids = dense_candidate_ids(corpus.fragments.len(), bm25_ranked);
    if candidate_ids.is_empty() {
        return None;
    }

    let mut missing_ids = Vec::new();
    let mut missing_texts = Vec::new();
    {
        let cache = corpus
            .embeddings
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for id in &candidate_ids {
            if !cache.contains_key(id) {
                if let Some(fragment) = corpus.fragments.get(*id) {
                    missing_ids.push(*id);
                    missing_texts.push(dense_text(&fragment.text));
                }
            }
        }
    }
    if !missing_texts.is_empty() {
        let vectors = embedder.embed_batch(&missing_texts).ok()?;
        if vectors.len() != missing_ids.len() {
            return None;
        }
        let mut cache = corpus
            .embeddings
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for (id, vector) in missing_ids.into_iter().zip(vectors.into_iter()) {
            cache.insert(id, vector);
        }
    }

    let query_vector = embedder
        .embed_batch(&[dense_text(query)])
        .ok()?
        .into_iter()
        .next()?;
    let mut dense_ranked: Vec<(usize, f64)> = {
        let cache = corpus
            .embeddings
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        candidate_ids
            .iter()
            .filter_map(|id| {
                cache
                    .get(id)
                    .map(|vector| (*id, cosine_similarity(vector, &query_vector)))
            })
            .collect()
    };
    if dense_ranked.is_empty() {
        return None;
    }
    dense_ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    let fused = rrf_fuse(&[bm25_ranked.to_vec(), dense_ranked.clone()], 60.0);
    let mut ranked: Vec<(usize, f64)> = fused
        .into_iter()
        .map(|(id, score)| {
            let (in_test, is_def) = corpus
                .fragments
                .get(id)
                .map(|fragment| (fragment.in_test, is_symbol_definition(&fragment.text)))
                .unwrap_or((false, false));
            (id, score * fragment_scope_multiplier(scope, in_test, is_def))
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    let bm25_scores: HashMap<usize, f64> = bm25_ranked.iter().copied().collect();
    let dense_scores: HashMap<usize, f64> = dense_ranked.into_iter().collect();
    Some(FusedSearch {
        ranked,
        bm25_scores,
        dense_scores,
    })
}

struct SelectedFragment<'a> {
    fragment: &'a Fragment,
    score: f64,
    bm25: Option<f64>,
    dense: Option<f64>,
    tokens: HashSet<String>,
}

fn select_ranked<'a>(
    fragments: &'a [Fragment],
    ranked: &[(usize, f64)],
    bm25_scores: Option<&HashMap<usize, f64>>,
    dense_scores: Option<&HashMap<usize, f64>>,
) -> Vec<SelectedFragment<'a>> {
    let mut selected: Vec<SelectedFragment<'a>> = Vec::new();
    let mut chosen_norms: HashSet<String> = HashSet::new();
    for (idx, score) in ranked {
        if selected.len() >= TOP_K {
            break;
        }
        let Some(fragment) = fragments.get(*idx) else {
            continue;
        };
        let norm = normalize_code(&fragment.text);
        if norm.is_empty() || chosen_norms.contains(&norm) {
            continue;
        }
        if selected.iter().any(|item| {
            item.fragment.path == fragment.path
                && overlap_ratio(
                    item.fragment.start,
                    item.fragment.end,
                    fragment.start,
                    fragment.end,
                ) >= 0.5
        }) {
            continue;
        }
        let toks: HashSet<String> = tokenize(&fragment.text).into_iter().collect();
        if selected.iter().any(|item| jaccard(&toks, &item.tokens) >= 0.85) {
            continue;
        }
        chosen_norms.insert(norm);
        selected.push(SelectedFragment {
            fragment,
            score: *score,
            bm25: bm25_scores.and_then(|map| map.get(idx).copied()),
            dense: dense_scores.and_then(|map| map.get(idx).copied()),
            tokens: toks,
        });
    }
    selected
}

/// Search source files for semantically coherent code blocks with BM25
/// (identifier splitting + cached index) and, under `bge-m3` with weights,
/// adaptive BGE-M3 + RRF hybrid reranking.
pub fn code_search(path: &str, query: &str) -> Result<String, String> {
    code_search_with_options(path, query, &CodeSearchOptions::default())
}

/// Extended `code_search` entry point used by the tool dispatcher:
/// `mode` is `"hybrid"` (default) or `"literal"`, `scope` is `"all"` /
/// `"defs"` / `"refs"`, and `refresh` bypasses the in-RAM fragment cache.
pub fn code_search_with_fields(
    path: &str,
    query: &str,
    mode: Option<&str>,
    scope: Option<&str>,
    refresh: bool,
) -> Result<String, String> {
    let options = CodeSearchOptions {
        mode: SearchMode::parse(mode)?,
        scope: SearchScope::parse(scope)?,
        refresh,
    };
    code_search_with_options(path, query, &options)
}

pub fn code_search_with_options(
    path: &str,
    query: &str,
    options: &CodeSearchOptions,
) -> Result<String, String> {
    let query = query.trim();
    if query.is_empty() {
        return Err("Missing field: query".to_string());
    }
    let raw = if path.trim().is_empty() { "." } else { path.trim() };
    let target = Path::new(raw);
    let meta = fs::symlink_metadata(target).map_err(|e| format!("{}: {}", raw, e))?;
    let corpus = load_search_corpus(raw, target, &meta, options.refresh)?;

    if options.mode == SearchMode::Literal {
        return Ok(literal_search(
            &corpus,
            query,
            options.scope,
            MAX_OUTPUT_BYTES,
        ));
    }

    if corpus.fragments.is_empty() {
        return Ok("No code matches found.".to_string());
    }

    let expanded_query = expand_search_query(query);
    let mut bm25_ranked = corpus.index.search(&expanded_query);
    for (idx, score) in bm25_ranked.iter_mut() {
        if let Some(fragment) = corpus.fragments.get(*idx) {
            let is_def = is_symbol_definition(&fragment.text);
            *score *= fragment_scope_multiplier(options.scope, fragment.in_test, is_def);
        }
    }
    bm25_ranked.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    #[cfg(feature = "bge-m3")]
    {
        if let Some(fused) = run_hybrid_search(&corpus, query, &bm25_ranked, options.scope) {
            let selected = select_ranked(
                corpus.fragments.as_slice(),
                &fused.ranked,
                Some(&fused.bm25_scores),
                Some(&fused.dense_scores),
            );
            if !selected.is_empty() {
                return Ok(format_search_results(&selected, MAX_OUTPUT_BYTES));
            }
        }
    }

    if bm25_ranked.is_empty() {
        return Ok(format!("No code matches found for query: {}", query));
    }
    let bm25_scores: HashMap<usize, f64> = bm25_ranked.iter().copied().collect();
    let selected = select_ranked(
        corpus.fragments.as_slice(),
        &bm25_ranked,
        Some(&bm25_scores),
        None,
    );
    Ok(format_search_results(&selected, MAX_OUTPUT_BYTES))
}

/// Literal substring lookup over the cached in-RAM fragments: exact case
/// first, then case-insensitive fallback, with absolute line numbers.
///
/// All matching fragments are collected before ranking (never truncated in
/// traversal order). Declaration lines rank first by default; with
/// `scope: "refs"` production call sites rank first and test/declaration
/// fragments come after.
fn literal_search(
    corpus: &SearchCorpus,
    query: &str,
    scope: SearchScope,
    budget: usize,
) -> String {
    let mut hits = collect_literal_hits(corpus.fragments.as_slice(), query, true);
    if hits.is_empty() {
        hits = collect_literal_hits(corpus.fragments.as_slice(), query, false);
    }
    if hits.is_empty() {
        return format!(
            "No literal match for \"{}\"; try mode: \"hybrid\" or a shorter substring.",
            query
        );
    }
    rank_literal_hits(&mut hits, scope);
    format_literal_results(&hits, budget)
}

const LITERAL_DECL_PREFIXES: &[&str] = &[
    "const ",
    "pub const ",
    "static ",
    "pub static ",
    "fn ",
    "pub fn ",
    "struct ",
    "pub struct ",
    "enum ",
    "pub enum ",
    "trait ",
    "pub trait ",
    "type ",
    "pub type ",
    "class ",
    "def ",
];

fn literal_line_is_declaration(line: &str) -> bool {
    let trimmed = line.trim_start();
    LITERAL_DECL_PREFIXES
        .iter()
        .any(|prefix| trimmed.starts_with(prefix))
}

fn literal_hit_is_declaration(lines: &[(usize, String)]) -> bool {
    lines
        .iter()
        .any(|(_, line)| literal_line_is_declaration(line))
}

fn rank_literal_hits(hits: &mut [(&Fragment, Vec<(usize, String)>)], scope: SearchScope) {
    hits.sort_by_key(|(fragment, lines)| {
        let is_decl = literal_hit_is_declaration(lines);
        if scope == SearchScope::Refs {
            // Production call sites first, then declarations, then tests.
            if fragment.in_test {
                2u8
            } else if is_decl {
                1u8
            } else {
                0u8
            }
        } else {
            // Declarations first; test fragments after production fragments.
            match (fragment.in_test, is_decl) {
                (false, true) => 0u8,
                (true, true) => 1u8,
                (false, false) => 2u8,
                (true, false) => 3u8,
            }
        }
    });
}

fn collect_literal_hits<'a>(
    fragments: &'a [Fragment],
    query: &str,
    case_sensitive: bool,
) -> Vec<(&'a Fragment, Vec<(usize, String)>)> {
    let needle = if case_sensitive {
        query.to_string()
    } else {
        query.to_lowercase()
    };
    let mut hits = Vec::new();
    for fragment in fragments {
        let mut matched_lines = Vec::new();
        for (offset, line) in fragment.text.lines().enumerate() {
            let haystack = if case_sensitive {
                line.to_string()
            } else {
                line.to_lowercase()
            };
            if haystack.contains(&needle) {
                matched_lines.push((fragment.start + offset, line.to_string()));
            }
        }
        if !matched_lines.is_empty() {
            hits.push((fragment, matched_lines));
        }
    }
    hits
}

fn format_literal_results(hits: &[(&Fragment, Vec<(usize, String)>)], budget: usize) -> String {
    let mut out = String::new();
    'outer: for (rank, (fragment, lines)) in hits.iter().take(TOP_K).enumerate() {
        let header = format!(
            "{}. {}:{}-{} [literal]\n",
            rank + 1,
            fragment.path,
            fragment.start,
            fragment.end
        );
        let separator = if out.is_empty() { 0 } else { 2 };
        if out.len() + separator + header.len() > budget {
            break;
        }
        if separator > 0 {
            out.push_str("\n\n");
        }
        out.push_str(&header);
        for (lineno, line) in lines {
            let rendered = format!("L{}: {}\n", lineno, line);
            if out.len() + rendered.len() > budget {
                let remaining = budget.saturating_sub(out.len());
                if remaining > 1 {
                    let cut = floor_char_boundary(&rendered, remaining - 1);
                    if cut > 0 {
                        out.push_str(&rendered[..cut]);
                        out.push('\n');
                    }
                }
                break 'outer;
            }
            out.push_str(&rendered);
        }
    }
    out
}

fn load_search_corpus(
    raw: &str,
    target: &Path,
    meta: &fs::Metadata,
    refresh: bool,
) -> Result<SearchCorpus, String> {
    let mut dir_files: Option<Vec<WalkedFile>> = None;
    let fingerprint = if meta.is_file() {
        let file_meta = fs::metadata(target).map_err(|e| format!("{}: {}", raw, e))?;
        CacheFingerprint {
            file_count: 1,
            total_bytes: file_meta.len(),
            max_mtime: file_meta.modified().ok(),
        }
    } else if meta.is_dir() {
        let mut files = Vec::new();
        collect_files(target, target, raw, &mut files)?;
        files.sort_by(|a, b| a.display.cmp(&b.display));
        let fingerprint = fingerprint_for_files(&files);
        dir_files = Some(files);
        fingerprint
    } else {
        return Err(format!("Unsupported path: {}", raw));
    };

    let key = fs::canonicalize(target).unwrap_or_else(|_| target.to_path_buf());
    if !refresh {
        if let Some(cached) = get_cached_search(&key, &fingerprint) {
            return Ok(cached);
        }
    }

    let mut fragments = Vec::new();
    if meta.is_file() {
        let content = read_text_file(target)?;
        let syntax = syntax_for_path(target, &content);
        let display = normalize_display(raw);
        fragments.extend(collect_file_fragments(&content, &display, syntax));
    } else {
        for wf in dir_files.unwrap_or_default() {
            let bytes = match fs::read(&wf.full) {
                Ok(b) => b,
                Err(_) => continue,
            };
            if bytes.contains(&0) {
                continue;
            }
            let content = match String::from_utf8(bytes) {
                Ok(s) => s,
                Err(_) => continue,
            };
            let syntax = syntax_for_path(&wf.full, &content);
            fragments.extend(collect_file_fragments(&content, &wf.display, syntax));
        }
    }
    let fragments = Arc::new(deduplicate_fragments(fragments));
    let index = Arc::new(build_search_index(fragments.as_slice()));
    Ok(put_cached_search(key, fingerprint, fragments, index))
}

fn fingerprint_for_files(files: &[WalkedFile]) -> CacheFingerprint {
    let mut total_bytes = 0u64;
    let mut max_mtime: Option<SystemTime> = None;
    for wf in files {
        if let Ok(meta) = fs::metadata(&wf.full) {
            total_bytes = total_bytes.saturating_add(meta.len());
            if let Ok(modified) = meta.modified() {
                max_mtime = Some(match max_mtime {
                    Some(current) => current.max(modified),
                    None => modified,
                });
            }
        }
    }
    CacheFingerprint {
        file_count: files.len(),
        total_bytes,
        max_mtime,
    }
}

fn is_symbol_definition(text: &str) -> bool {
    text.lines()
        .find(|line| !line.trim().is_empty())
        .map(|line| classify_item(line.trim_start()).is_some())
        .unwrap_or(false)
}

fn read_text_file(path: &Path) -> Result<String, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {}", path.display(), e))?;
    if bytes.contains(&0) {
        return Err(format!("{}: binary file", path.display()));
    }
    String::from_utf8(bytes).map_err(|_| format!("{}: not valid UTF-8 text", path.display()))
}

fn normalize_display(raw: &str) -> String {
    let trimmed = raw.trim();
    let stripped = trimmed.strip_prefix("./").unwrap_or(trimmed);
    if stripped.is_empty() {
        ".".to_string()
    } else {
        stripped.to_string()
    }
}

fn join_display(base: &str, rel: &Path) -> String {
    let base = base.trim();
    if base.is_empty() || base == "." || base == "./" {
        rel.to_string_lossy().replace('\\', "/")
    } else {
        format!(
            "{}/{}",
            base.trim_end_matches(['/', '\\']),
            rel.to_string_lossy().replace('\\', "/")
        )
    }
}

fn collect_files(
    root: &Path,
    current: &Path,
    base: &str,
    out: &mut Vec<WalkedFile>,
) -> Result<(), String> {
    let read_dir = fs::read_dir(current).map_err(|e| format!("{}: {}", current.display(), e))?;
    let mut entries: Vec<_> = read_dir.filter_map(Result::ok).collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let file_type = match entry.file_type() {
            Ok(t) => t,
            Err(_) => continue,
        };
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if file_type.is_dir() {
            if IGNORED_DIRS.contains(&name_str.as_ref()) {
                continue;
            }
            collect_files(root, &entry.path(), base, out)?;
        } else if file_type.is_file() {
            if IGNORED_FILES.contains(&name_str.as_ref()) {
                continue;
            }
            let rel = entry
                .path()
                .strip_prefix(root)
                .unwrap_or(&entry.path())
                .to_path_buf();
            out.push(WalkedFile {
                full: entry.path(),
                display: join_display(base, &rel),
            });
        }
    }
    Ok(())
}

fn syntax_for_path(path: &Path, content: &str) -> Syntax {
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        match ext.to_ascii_lowercase().as_str() {
            "rs" => return Syntax::Rust,
            "py" | "pyi" => return Syntax::Python,
            "c" | "h" | "cc" | "cpp" | "cxx" | "hpp" | "hh" | "java" | "kt" | "kts"
            | "js" | "jsx" | "ts" | "tsx" | "go" | "cs" | "swift" | "php" | "scala" => {
                return Syntax::Brace
            }
            _ => {}
        }
    }
    if content.lines().any(|line| {
        let t = line.trim_start();
        t.starts_with("def ") || t.starts_with("async def ")
    }) {
        Syntax::Python
    } else {
        Syntax::Brace
    }
}

fn parse_outline(content: &str, syntax: Syntax) -> Vec<OutlineEntry> {
    let lines: Vec<&str> = content.lines().collect();
    let mut entries = Vec::new();
    let mut i = 0usize;
    while i < lines.len() {
        let raw = lines[i];
        let trimmed = raw.trim_start();
        if trimmed.is_empty() {
            i += 1;
            continue;
        }
        let indent = raw.len() - trimmed.len();
        if is_cfg_test(trimmed) {
            entries.push(OutlineEntry {
                start: i + 1,
                end: i + 1,
                signature: collapse_ws(trimmed),
                kind: ItemKind::CfgTest,
                public: false,
                indent,
                name: None,
                syntax,
            });
            i += 1;
            continue;
        }
        if classify_directive(trimmed).is_some() {
            let end = directive_end(&lines, i);
            let joined = lines[i..=end]
                .iter()
                .map(|l| l.trim())
                .collect::<Vec<_>>()
                .join(" ");
            entries.push(OutlineEntry {
                start: i + 1,
                end: end + 1,
                signature: collapse_ws(&joined),
                kind: ItemKind::Directive,
                public: false,
                indent,
                name: None,
                syntax,
            });
            i = end + 1;
            continue;
        }
        if let Some((kind, public, name)) = classify_item(trimmed) {
            let (signature, end_line) = extract_item_signature(&lines, i, kind, syntax, indent);
            entries.push(OutlineEntry {
                start: i + 1,
                end: end_line,
                signature,
                kind,
                public,
                indent,
                name,
                syntax,
            });
        }
        i += 1;
    }
    entries
}

fn is_cfg_test(trimmed: &str) -> bool {
    trimmed.starts_with("#[cfg(") && trimmed.contains("test")
}

fn classify_directive(trimmed: &str) -> Option<ItemKind> {
    if trimmed.starts_with("#include") {
        return Some(ItemKind::Directive);
    }
    let (rest, _) = strip_modifiers(trimmed);
    if keyword_after(rest, "use").is_some()
        || keyword_after(rest, "import").is_some()
        || (rest.starts_with("from ") && rest.contains(" import"))
    {
        return Some(ItemKind::Directive);
    }
    if keyword_after(rest, "mod").is_some() && trimmed.contains(';') && !trimmed.contains('{') {
        return Some(ItemKind::Directive);
    }
    None
}

fn directive_end(lines: &[&str], start: usize) -> usize {
    let first = lines[start].trim();
    if first.contains(';') {
        return start;
    }
    let rust_use = first.starts_with("use ")
        || first.starts_with("pub use ")
        || first.contains(" use ");
    let js_import = first.starts_with("import")
        && (first.contains('{') || first.trim_end().ends_with(','));
    let py_from = first.starts_with("from ") && first.contains('(');
    if rust_use || js_import || py_from {
        let limit = (start + 20).min(lines.len());
        for (k, line) in lines.iter().enumerate().take(limit).skip(start + 1) {
            if (rust_use || js_import) && line.contains(';') {
                return k;
            }
            if py_from && line.contains(')') {
                return k;
            }
        }
    }
    start
}

fn strip_prefix_word<'a>(s: &'a str, word: &str) -> Option<&'a str> {
    let rest = s.strip_prefix(word)?;
    if rest.is_empty() {
        return Some(rest);
    }
    let first = rest.chars().next()?;
    if first.is_whitespace() {
        Some(rest.trim_start())
    } else {
        None
    }
}

fn strip_pub<'a>(s: &'a str) -> Option<&'a str> {
    let rest = s.strip_prefix("pub")?;
    if rest.is_empty() {
        return Some(rest);
    }
    let first = rest.chars().next()?;
    if first.is_whitespace() {
        return Some(rest.trim_start());
    }
    if first == '(' {
        let close = rest.find(')')?;
        let after = &rest[close + 1..];
        if after.is_empty() {
            return Some(after);
        }
        if after.chars().next().map(|c| c.is_whitespace()).unwrap_or(false) {
            return Some(after.trim_start());
        }
    }
    None
}

fn strip_modifiers(mut s: &str) -> (&str, bool) {
    const MODIFIERS: &[&str] = &[
        "async",
        "unsafe",
        "const",
        "default",
        "export",
        "public",
        "private",
        "protected",
        "static",
        "final",
        "abstract",
        "open",
        "data",
        "sealed",
        "inline",
        "override",
        "suspend",
        "readonly",
        "declare",
        "virtual",
    ];
    let mut public = false;
    loop {
        if let Some(rest) = strip_pub(s) {
            public = true;
            s = rest;
            continue;
        }
        let mut progressed = false;
        for modifier in MODIFIERS {
            if let Some(rest) = strip_prefix_word(s, modifier) {
                s = rest;
                progressed = true;
                break;
            }
        }
        if progressed {
            continue;
        }
        if let Some(rest) = strip_prefix_word(s, "extern") {
            let t = rest.trim_start();
            if let Some(stripped) = t.strip_prefix('"') {
                if let Some(end) = stripped.find('"') {
                    s = stripped[end + 1..].trim_start();
                    continue;
                }
            }
        }
        break;
    }
    (s, public)
}

fn keyword_after<'a>(s: &'a str, keyword: &str) -> Option<&'a str> {
    let rest = s.strip_prefix(keyword)?;
    if rest.is_empty() {
        return Some(rest);
    }
    let first = rest.chars().next()?;
    let boundary = first.is_whitespace()
        || (keyword == "impl" && first == '<')
        || (keyword == "function" && first == '*')
        || (keyword == "fn" && first == '(');
    if boundary {
        Some(rest.trim_start().trim_start_matches('*').trim_start())
    } else {
        None
    }
}

fn take_ident(s: &str) -> Option<String> {
    let name: String = s
        .trim_start_matches('*')
        .trim_start()
        .chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect();
    if name.is_empty() {
        None
    } else {
        Some(name)
    }
}

fn classify_item(trimmed: &str) -> Option<(ItemKind, bool, Option<String>)> {
    if trimmed.starts_with("//")
        || trimmed.starts_with("/*")
        || trimmed.starts_with('*')
        || trimmed.starts_with('#')
    {
        return None;
    }
    let (rest, public) = strip_modifiers(trimmed);
    let rest = rest.trim_start();
    let patterns: &[(&str, ItemKind)] = &[
        ("fn", ItemKind::Fn),
        ("def", ItemKind::Def),
        ("function", ItemKind::Function),
        ("func", ItemKind::Func),
        ("struct", ItemKind::Struct),
        ("enum", ItemKind::Enum),
        ("trait", ItemKind::Trait),
        ("impl", ItemKind::Impl),
        ("mod", ItemKind::Mod),
        ("class", ItemKind::Class),
        ("interface", ItemKind::Interface),
    ];
    for (keyword, kind) in patterns {
        if let Some(after) = keyword_after(rest, keyword) {
            let name = if *kind == ItemKind::Impl {
                None
            } else {
                take_ident(after)
            };
            return Some((*kind, public, name));
        }
    }
    None
}

fn extract_item_signature(
    lines: &[&str],
    start: usize,
    kind: ItemKind,
    syntax: Syntax,
    indent: usize,
) -> (String, usize) {
    let python_style = kind == ItemKind::Def
        || (kind == ItemKind::Class
            && (syntax == Syntax::Python || looks_like_python_class(lines[start])));
    if python_style {
        let mut parts: Vec<String> = Vec::new();
        let mut depth = 0i32;
        let mut sig_end = start;
        let mut found_colon = false;
        for (k, line) in lines.iter().enumerate().take((start + 12).min(lines.len())).skip(start) {
            let trimmed = line.trim();
            if let Some(pos) = find_python_colon(trimmed, &mut depth) {
                parts.push(trimmed[..pos].trim_end().to_string());
                sig_end = k;
                found_colon = true;
                break;
            }
            parts.push(trimmed.to_string());
        }
        let signature = if parts.is_empty() {
            lines[start].trim().to_string()
        } else {
            collapse_ws(&parts.join(" "))
        };
        let end = if found_colon {
            python_block_end(lines, start, indent) + 1
        } else {
            sig_end + 1
        };
        return (signature, end);
    }

    let mut parts: Vec<String> = Vec::new();
    let mut sig_end = start;
    let mut terminator: Option<char> = None;
    let limit = (start + 12).min(lines.len());
    for (k, line) in lines.iter().enumerate().take(limit).skip(start) {
        if let Some((pos, ch)) = find_brace_or_semi(line) {
            parts.push(line[..pos].trim().to_string());
            sig_end = k;
            terminator = Some(ch);
            break;
        }
        parts.push(line.trim().to_string());
    }
    let signature = collapse_ws(&parts.join(" "));
    let end_line = if terminator == Some('{') {
        find_block_end(lines, start, sig_end) + 1
    } else {
        sig_end + 1
    };
    (signature, end_line)
}

fn looks_like_python_class(line: &str) -> bool {
    let t = line.trim_end();
    t.ends_with(':') && !t.contains('{')
}

fn find_python_colon(line: &str, depth: &mut i32) -> Option<usize> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut quote: Option<u8> = None;
    let mut escaped = false;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if b == b'#' {
            break;
        }
        if b == b'\'' || b == b'"' {
            quote = Some(b);
            i += 1;
            continue;
        }
        match b {
            b'(' | b'[' | b'{' => *depth += 1,
            b')' | b']' | b'}' => *depth -= 1,
            b':' if *depth == 0 => return Some(i),
            _ => {}
        }
        i += 1;
    }
    None
}

fn python_block_end(lines: &[&str], start: usize, indent: usize) -> usize {
    let mut end = start;
    for (j, line) in lines.iter().enumerate().skip(start + 1) {
        if line.trim().is_empty() {
            continue;
        }
        let line_indent = line.len() - line.trim_start().len();
        if line_indent <= indent {
            break;
        }
        end = j;
    }
    end
}

fn find_brace_or_semi(line: &str) -> Option<(usize, char)> {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut quote: Option<u8> = None;
    let mut escaped = false;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if i + 1 < bytes.len() && b == b'/' && bytes[i + 1] == b'/' {
            break;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            break;
        }
        match b {
            b'"' | b'\'' | b'`' => {
                if b == b'\'' {
                    let mut j = i + 1;
                    if j < bytes.len() && bytes[j] == b'\\' {
                        j += 2;
                    } else if j < bytes.len() {
                        j += 1;
                    }
                    if j < bytes.len() && bytes[j] == b'\'' {
                        i = j + 1;
                        continue;
                    }
                    i += 1;
                } else {
                    quote = Some(b);
                    i += 1;
                }
            }
            b'{' | b';' => return Some((i, b as char)),
            _ => i += 1,
        }
    }
    None
}

#[derive(Default)]
struct BraceState {
    in_block_comment: bool,
    raw_hashes: Option<usize>,
    in_string: Option<u8>,
    escaped: bool,
}

fn count_braces(line: &str, state: &mut BraceState) -> (i32, i32) {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    let mut opens = 0i32;
    let mut closes = 0i32;
    while i < bytes.len() {
        if let Some(hashes) = state.raw_hashes {
            if bytes[i] == b'"' {
                let mut j = i + 1;
                let mut count = 0usize;
                while j < bytes.len() && bytes[j] == b'#' && count < hashes {
                    count += 1;
                    j += 1;
                }
                if count == hashes {
                    state.raw_hashes = None;
                    i = j;
                    continue;
                }
            }
            i += 1;
            continue;
        }
        if state.in_block_comment {
            if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                state.in_block_comment = false;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if let Some(q) = state.in_string {
            if state.escaped {
                state.escaped = false;
            } else if bytes[i] == b'\\' {
                state.escaped = true;
            } else if bytes[i] == q {
                state.in_string = None;
            }
            i += 1;
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            break;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            state.in_block_comment = true;
            i += 2;
            continue;
        }
        if bytes[i] == b'r' || (bytes[i] == b'b' && i + 1 < bytes.len() && bytes[i + 1] == b'r') {
            let mut j = if bytes[i] == b'r' { i + 1 } else { i + 2 };
            let mut hashes = 0usize;
            while j < bytes.len() && bytes[j] == b'#' {
                hashes += 1;
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b'"' {
                state.raw_hashes = Some(hashes);
                i = j + 1;
                continue;
            }
        }
        match bytes[i] {
            b'"' | b'`' => {
                state.in_string = Some(bytes[i]);
                i += 1;
            }
            b'\'' => {
                let mut j = i + 1;
                if j < bytes.len() && bytes[j] == b'\\' {
                    j += 2;
                } else if j < bytes.len() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'\'' {
                    i = j + 1;
                } else {
                    i += 1;
                }
            }
            b'{' => {
                opens += 1;
                i += 1;
            }
            b'}' => {
                closes += 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    (opens, closes)
}

fn find_block_end(lines: &[&str], start: usize, sig_end: usize) -> usize {
    let mut state = BraceState::default();
    let mut total_opens = 0i32;
    let mut total_closes = 0i32;
    let mut seen_open = false;
    for (j, line) in lines.iter().enumerate().skip(start) {
        let (opens, closes) = count_braces(line, &mut state);
        if opens > 0 {
            seen_open = true;
        }
        total_opens += opens;
        total_closes += closes;
        if seen_open && total_opens <= total_closes {
            return j.max(sig_end);
        }
    }
    lines.len().saturating_sub(1).max(start)
}

fn collapse_ws(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn symbol_summary(entry: &OutlineEntry) -> Option<String> {
    if entry.indent != 0 {
        return None;
    }
    let name = entry.name.as_ref()?;
    let exported = match entry.kind {
        ItemKind::Struct | ItemKind::Enum | ItemKind::Trait => {
            entry.public || entry.syntax != Syntax::Rust
        }
        ItemKind::Fn => entry.syntax != Syntax::Rust || entry.public,
        ItemKind::Class
        | ItemKind::Def
        | ItemKind::Function
        | ItemKind::Func
        | ItemKind::Interface => entry.syntax != Syntax::Rust,
        _ => false,
    };
    if !exported {
        return None;
    }
    let prefix = if entry.syntax == Syntax::Rust {
        "pub "
    } else {
        ""
    };
    Some(format!("{}{} {}", prefix, entry.kind.label(), name))
}

fn is_test_file_path(display: &str) -> bool {
    let normalized = display.replace('\\', "/");
    let mut parts: Vec<&str> = normalized.split('/').filter(|p| !p.is_empty()).collect();
    let file_name = parts.pop().unwrap_or("");
    if file_name == "tests.rs"
        || file_name.ends_with("_test.rs")
        || file_name.ends_with("_tests.rs")
    {
        return true;
    }
    parts.iter().any(|part| *part == "tests")
}

fn test_module_start_line(lines: &[&str]) -> Option<usize> {
    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("#[cfg(test)]") {
            return Some(idx + 1);
        }
        if let Some(rest) = trimmed.strip_prefix("mod tests") {
            let boundary = rest.chars().next().map(|c| c.is_whitespace() || c == '{').unwrap_or(true);
            if boundary {
                return Some(idx + 1);
            }
        }
        if let Some(rest) = trimmed.strip_prefix("pub mod tests") {
            let boundary = rest.chars().next().map(|c| c.is_whitespace() || c == '{').unwrap_or(true);
            if boundary {
                return Some(idx + 1);
            }
        }
    }
    None
}

fn collect_file_fragments(content: &str, display: &str, syntax: Syntax) -> Vec<Fragment> {
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }
    let file_is_test = is_test_file_path(display);
    let test_start = test_module_start_line(&lines);
    let fragment_in_test = |start: usize| file_is_test || test_start.map(|s| start >= s).unwrap_or(false);
    let entries = parse_outline(content, syntax);
    let candidates: Vec<&OutlineEntry> = entries
        .iter()
        .filter(|e| {
            e.kind.is_semantic_block() && e.start >= 1 && e.end <= lines.len() && e.start <= e.end
        })
        .collect();
    let mut leaves: Vec<&OutlineEntry> = Vec::new();
    for (i, candidate) in candidates.iter().enumerate() {
        let contains_child = candidates.iter().enumerate().any(|(j, other)| {
            i != j
                && other.start >= candidate.start
                && other.end <= candidate.end
                && (other.start > candidate.start || other.end < candidate.end)
        });
        if !contains_child {
            leaves.push(candidate);
        }
    }
    leaves.sort_by_key(|e| (e.start, e.end));

    let mut covered = vec![false; lines.len()];
    let mut fragments = Vec::new();
    for leaf in leaves {
        for (start, end) in split_ranges(leaf.start, leaf.end, MAX_BLOCK_LINES) {
            let text = lines[start - 1..end].join("\n");
            if !text.trim().is_empty() {
                fragments.push(Fragment {
                    path: display.to_string(),
                    start,
                    end,
                    text,
                    in_test: fragment_in_test(start),
                });
            }
            for flag in covered.iter_mut().take(end).skip(start - 1) {
                *flag = true;
            }
        }
    }

    let mut i = 0usize;
    while i < lines.len() {
        if covered[i] {
            i += 1;
            continue;
        }
        let run_start = i;
        while i < lines.len() && !covered[i] {
            i += 1;
        }
        let run_end = i; // exclusive, also 1-based inclusive end
        for (start, end) in split_ranges(run_start + 1, run_end, WINDOW_LINES) {
            let text = lines[start - 1..end].join("\n");
            if text.trim().is_empty() {
                continue;
            }
            fragments.push(Fragment {
                path: display.to_string(),
                start,
                end,
                text,
                in_test: fragment_in_test(start),
            });
        }
    }
    fragments
}

fn split_ranges(start: usize, end: usize, whole_limit: usize) -> Vec<(usize, usize)> {
    if start > end {
        return Vec::new();
    }
    if end - start + 1 <= whole_limit {
        return vec![(start, end)];
    }
    let mut out = Vec::new();
    let mut s = start;
    while s <= end {
        let e = (s + WINDOW_LINES - 1).min(end);
        out.push((s, e));
        s = e + 1;
    }
    out
}

fn normalize_code(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn deduplicate_fragments(fragments: Vec<Fragment>) -> Vec<Fragment> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for fragment in fragments {
        let norm = normalize_code(&fragment.text);
        if norm.is_empty() {
            continue;
        }
        if seen.insert(norm) {
            out.push(fragment);
        }
    }
    out
}

fn overlap_ratio(a_start: usize, a_end: usize, b_start: usize, b_end: usize) -> f64 {
    let overlap_start = a_start.max(b_start);
    let overlap_end = a_end.min(b_end);
    if overlap_start > overlap_end {
        return 0.0;
    }
    let overlap = overlap_end - overlap_start + 1;
    let min_len = (a_end - a_start + 1).min(b_end - b_start + 1);
    if min_len == 0 {
        0.0
    } else {
        overlap as f64 / min_len as f64
    }
}

fn jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let intersection = a.iter().filter(|t| b.contains(*t)).count();
    let union = a.len() + b.len() - intersection;
    if union == 0 {
        0.0
    } else {
        intersection as f64 / union as f64
    }
}

fn floor_char_boundary(text: &str, mut idx: usize) -> usize {
    if idx >= text.len() {
        return text.len();
    }
    while idx > 0 && !text.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn format_search_results(selected: &[SelectedFragment], budget: usize) -> String {
    let mut out = String::new();
    for (rank, item) in selected.iter().enumerate() {
        let fragment = item.fragment;
        let header = match (item.dense, item.bm25) {
            (Some(dense), Some(bm25)) => format!(
                "{}. {}:{}-{} [bm25={:.2} rrf={:.2} dense={:.2}]\n",
                rank + 1,
                fragment.path,
                fragment.start,
                fragment.end,
                bm25,
                item.score,
                dense
            ),
            (Some(dense), None) => format!(
                "{}. {}:{}-{} [bm25=0.00 rrf={:.2} dense={:.2}]\n",
                rank + 1,
                fragment.path,
                fragment.start,
                fragment.end,
                item.score,
                dense
            ),
            _ => format!(
                "{}. {}:{}-{} [bm25={:.2}]\n",
                rank + 1,
                fragment.path,
                fragment.start,
                fragment.end,
                item.bm25.unwrap_or(item.score)
            ),
        };
        let separator = if out.is_empty() { 0 } else { 2 };
        if out.len() + separator + header.len() > budget {
            break;
        }
        if separator > 0 {
            out.push_str("\n\n");
        }
        out.push_str(&header);
        let remaining = budget - out.len();
        if fragment.text.len() <= remaining {
            out.push_str(&fragment.text);
        } else {
            let cut = floor_char_boundary(&fragment.text, remaining);
            out.push_str(&fragment.text[..cut]);
            break;
        }
        if out.len() >= budget {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = NEXT_TMP.fetch_add(1, Ordering::SeqCst);
        let p = std::env::temp_dir().join(format!(
            "ztmcp_fs_rag_{}_{}_{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    static SEARCH_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn lock_search_tests() -> std::sync::MutexGuard<'static, ()> {
        SEARCH_TEST_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    #[test]
    fn code_outline_rust_keeps_line_ranges_and_drops_bodies() {
        let dir = temp_dir("outline");
        let file = dir.join("sample.rs");
        let content = "\
use std::collections::HashMap;
mod inner;
pub struct Widget<T> {
    value: T,
}
impl<T> Widget<T> {
    pub fn new(value: T) -> Self {
        let body_only_marker = 42;
        Self { value }
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn works() { assert!(true); }
}
";
        fs::write(&file, content).unwrap();
        let out = code_outline(file.to_str().unwrap(), None).unwrap();
        assert!(out.contains("L1-L1 use std::collections::HashMap;"), "{out}");
        assert!(out.contains("L2-L2 mod inner;"), "{out}");
        assert!(out.contains("L3-L5 pub struct Widget<T>"), "{out}");
        assert!(out.contains("L6-L11 impl<T> Widget<T>"), "{out}");
        assert!(out.contains("L7-L10 pub fn new(value: T) -> Self"), "{out}");
        assert!(out.contains("L12-L12 #[cfg(test)]"), "{out}");
        assert!(out.contains("L13-L16 mod tests"), "{out}");
        assert!(out.contains("L15-L15 fn works()"), "{out}");
        assert!(!out.contains("body_only_marker"), "{out}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn code_outline_directory_ignores_target_git_node_modules_and_tmp() {
        let dir = temp_dir("walk");
        fs::create_dir_all(dir.join("src")).unwrap();
        fs::create_dir_all(dir.join("target")).unwrap();
        fs::create_dir_all(dir.join(".git")).unwrap();
        fs::create_dir_all(dir.join("node_modules/pkg")).unwrap();
        fs::create_dir_all(dir.join(".tmcp_tmp")).unwrap();
        fs::write(
            dir.join("src/lib.rs"),
            "pub struct Visible;\npub fn api() {}\nfn private_helper() {}\n",
        )
        .unwrap();
        fs::write(dir.join("src/blob.bin"), [0u8, 159, 146, 150]).unwrap();
        fs::write(dir.join("target/generated.rs"), "pub fn ghost_target() {}\n").unwrap();
        fs::write(dir.join(".git/config"), "ghost_git\n").unwrap();
        fs::write(
            dir.join("node_modules/pkg/index.js"),
            "function ghost_node() {}\n",
        )
        .unwrap();
        fs::write(dir.join(".tmcp_tmp/cache.rs"), "pub fn ghost_tmp() {}\n").unwrap();

        let out = code_outline(dir.to_str().unwrap(), None).unwrap();
        assert!(out.contains("src/lib.rs (3L): pub struct Visible, pub fn api"), "{out}");
        assert!(!out.contains("private_helper"), "{out}");
        assert!(!out.contains("ghost_target"), "{out}");
        assert!(!out.contains("ghost_git"), "{out}");
        assert!(!out.contains("ghost_node"), "{out}");
        assert!(!out.contains("ghost_tmp"), "{out}");
        assert!(!out.contains("blob.bin"), "{out}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn code_search_finds_real_project_symbols() {
        let _guard = lock_search_tests();
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let out = code_search(src.to_str().unwrap(), "decode_html_entities").unwrap();
        assert!(out.starts_with("1. "), "{out}");
        assert!(out.contains("obscura/dom.rs:"), "{out}");
        assert!(out.contains("[bm25="), "{out}");
        assert!(out.contains("decode_html_entities"), "{out}");
        assert!(out.len() <= MAX_OUTPUT_BYTES, "{} bytes: {out}", out.len());
        assert!(out.lines().take(1).count() == 1);
    }

    #[test]
    fn code_search_respects_output_budget_and_block_format() {
        let _guard = lock_search_tests();
        let dir = temp_dir("search_budget");
        let file = dir.join("many.rs");
        let mut content = String::new();
        for i in 0..12 {
            content.push_str(&format!("pub fn needle_{}() {{\n", i));
            for j in 0..30 {
                content.push_str(&format!("    let v{} = {} + {};\n", j, i, j));
            }
            content.push_str("}\n");
        }
        fs::write(&file, content).unwrap();
        let out = code_search(dir.to_str().unwrap(), "needle").unwrap();
        assert!(out.len() <= MAX_OUTPUT_BYTES, "{} bytes", out.len());
        assert!(out.starts_with("1. "), "{out}");
        assert!(out.contains("many.rs:"), "{out}");
        assert!(out.contains("[bm25="), "{out}");
        assert!(out.contains("needle"), "{out}");
        let entries = out.matches(" [bm25=").count();
        assert!(entries <= TOP_K, "entries={entries}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn code_search_ranks_definition_above_call_site() {
        let _guard = lock_search_tests();
        let dir = temp_dir("search_def_boost");
        let defs = dir.join("defs.rs");
        fs::write(
            &defs,
            "pub fn target_symbol() -> u32 {\n    1\n}\n",
        )
        .unwrap();
        let mut caller = String::from("pub fn caller() -> u32 {\n");
        for _ in 0..39 {
            caller.push_str("    filler();\n");
        }
        caller.push_str("    target_symbol();\n");
        caller.push_str("    target_symbol();\n");
        caller.push_str("    filler();\n");
        caller.push_str("    filler();\n");
        caller.push_str("    0\n}\n");
        fs::write(dir.join("calls.rs"), caller).unwrap();

        let out = code_search(dir.to_str().unwrap(), "target_symbol").unwrap();
        let first_header = out.lines().next().unwrap_or("");
        assert!(first_header.contains("defs.rs:1-3"), "{out}");
        assert!(out.find("defs.rs:1-3") < out.find("calls.rs:36-46"), "{out}");
        assert!(out.contains("pub fn target_symbol() -> u32"), "{out}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn code_outline_explicit_depth_folds_deep_subdirectories() {
        let dir = temp_dir("outline_depth");
        fs::create_dir_all(dir.join("subpkg/nested")).unwrap();
        fs::write(dir.join("root.rs"), "pub fn root_api() {}\n").unwrap();
        fs::write(dir.join("subpkg/a.rs"), "pub fn a() {\n}\n").unwrap();
        fs::write(dir.join("subpkg/nested/b.rs"), "pub struct Deep;\n").unwrap();
        fs::write(dir.join("subpkg/nested/blob.bin"), [0u8, 1, 2]).unwrap();

        let out = code_outline(dir.to_str().unwrap(), Some(1)).unwrap();
        assert!(out.contains("root.rs (1L): pub fn root_api"), "{out}");
        assert!(out.contains("subpkg/ (2 files, 3L)"), "{out}");
        assert!(!out.contains("a.rs"), "{out}");
        assert!(!out.contains("b.rs"), "{out}");
        assert!(!out.contains("blob.bin"), "{out}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn code_outline_folds_busy_subdirectories_at_depth_two() {
        let dir = temp_dir("outline_busy");
        fs::create_dir_all(dir.join("busy")).unwrap();
        for i in 0..20 {
            fs::write(
                dir.join(format!("busy/f{}.rs", i)),
                format!("pub fn busy_fn_{}() {{}}\n", i),
            )
            .unwrap();
        }
        let out = code_outline(dir.to_str().unwrap(), Some(2)).unwrap();
        assert!(out.contains("busy/ (20 files, 20L)"), "{out}");
        assert!(!out.contains("busy/f0.rs"), "{out}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn code_outline_auto_uses_depth_two_for_large_trees() {
        let dir = temp_dir("outline_auto_depth");
        fs::create_dir_all(dir.join("pkg/deep")).unwrap();
        for i in 0..40 {
            fs::write(
                dir.join(format!("root_{}.rs", i)),
                format!("pub fn root_fn_{}() {{}}\n", i),
            )
            .unwrap();
        }
        fs::write(dir.join("pkg/a.rs"), "pub fn pkg_a() {}\n").unwrap();
        fs::write(dir.join("pkg/deep/b.rs"), "pub fn pkg_b() {}\n").unwrap();

        let out = code_outline(dir.to_str().unwrap(), None).unwrap();
        assert!(out.contains("root_0.rs (1L): pub fn root_fn_0"), "{out}");
        assert!(out.contains("pkg/a.rs (1L): pub fn pkg_a"), "{out}");
        assert!(out.contains("pkg/deep/ (1 files, 1L)"), "{out}");
        assert!(!out.contains("pkg/deep/b.rs"), "{out}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn code_search_cache_hits_and_invalidates_on_file_change() {
        let _guard = lock_search_tests();
        let dir = temp_dir("search_cache");
        let file = dir.join("cache_file.rs");
        fs::write(&file, "pub fn cache_alpha_target() -> u32 { 1 }\n").unwrap();

        let out1 = code_search(dir.to_str().unwrap(), "cache_alpha_target").unwrap();
        assert!(out1.contains("cache_alpha_target"), "{out1}");
        let key = fs::canonicalize(&dir).unwrap();
        let index_ptr1 = {
            let cache = fragment_cache().lock().unwrap();
            let entry = cache
                .iter()
                .find(|entry| entry.key == key)
                .expect("cache entry missing");
            assert_eq!(entry.index.len(), entry.fragments.len());
            assert!(entry.index.len() > 0);
            Arc::as_ptr(&entry.index)
        };

        let hits_before = CACHE_HITS.load(Ordering::SeqCst);
        let out2 = code_search(dir.to_str().unwrap(), "cache_alpha_target").unwrap();
        assert_eq!(out1, out2);
        assert!(
            CACHE_HITS.load(Ordering::SeqCst) > hits_before,
            "second code_search did not hit cache"
        );
        let index_ptr2 = {
            let cache = fragment_cache().lock().unwrap();
            let entry = cache
                .iter()
                .find(|entry| entry.key == key)
                .expect("cache entry missing");
            Arc::as_ptr(&entry.index)
        };
        assert_eq!(index_ptr1, index_ptr2, "cached Bm25Index must be reused");

        fs::write(
            &file,
            "pub fn cache_beta_target() -> u32 { 2 }\ncache_beta_target();\n",
        )
        .unwrap();
        let out3 = code_search(dir.to_str().unwrap(), "cache_beta_target").unwrap();
        assert!(out3.contains("cache_beta_target"), "{out3}");
        assert!(!out3.contains("cache_alpha_target"), "{out3}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn code_outline_large_file_saves_most_context() {
        let dom = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/obscura/dom.rs");
        let content = fs::read_to_string(&dom).unwrap();
        let outline = code_outline(dom.to_str().unwrap(), None).unwrap();
        let ratio = outline.len() as f64 / content.len() as f64;
        let savings = 1.0 - ratio;
        assert!(savings >= 0.85, "savings={savings:.3}, ratio={ratio:.3}");
    }

    #[test]
    fn code_search_splits_identifiers_and_serves_exact_and_compound_names() {
        let _guard = lock_search_tests();
        let dir = temp_dir("identifiers");
        let file = dir.join("identifiers.rs");
        fs::write(
            &file,
            "pub struct LoopGuard { recent_window: usize }\npub struct PageCache { entries: usize }\npub fn decode_html_entities() {}\n",
        )
        .unwrap();

        for (query, expected) in [
            ("loop guard", "LoopGuard"),
            ("page cache", "PageCache"),
            ("PageCache", "PageCache"),
            ("decode html entities", "decode_html_entities"),
        ] {
            let out = code_search(dir.to_str().unwrap(), query).unwrap();
            assert!(
                out.contains(expected),
                "query {query:?} did not find {expected}: {out}"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn code_search_caches_bm25_index_between_calls() {
        let _guard = lock_search_tests();
        let dir = temp_dir("bm25_cache");
        let file = dir.join("cached.rs");
        fs::write(
            &file,
            "pub fn persistent_helper() -> u32 {\n    7\n}\n",
        )
        .unwrap();
        let path = dir.to_str().unwrap();
        let out1 = code_search(path, "persistent helper").unwrap();
        assert!(out1.contains("persistent_helper"), "{out1}");
        let key = fs::canonicalize(&dir).unwrap();
        let (ptr1, len1) = {
            let cache = fragment_cache().lock().unwrap();
            let entry = cache
                .iter()
                .find(|entry| entry.key == key)
                .expect("cache entry missing");
            assert_eq!(entry.index.len(), entry.fragments.len());
            assert!(entry.index.len() >= 1);
            (Arc::as_ptr(&entry.index), entry.index.len())
        };

        let hits_before = CACHE_HITS.load(Ordering::SeqCst);
        let out2 = code_search(path, "persistent_helper").unwrap();
        assert!(out2.contains("persistent_helper"), "{out2}");
        assert!(
            CACHE_HITS.load(Ordering::SeqCst) > hits_before,
            "second code_search did not hit FragmentCacheEntry"
        );
        let (ptr2, len2) = {
            let cache = fragment_cache().lock().unwrap();
            let entry = cache
                .iter()
                .find(|entry| entry.key == key)
                .expect("cache entry missing");
            (Arc::as_ptr(&entry.index), entry.index.len())
        };
        assert_eq!(ptr1, ptr2, "Bm25Index must stay cached inside FragmentCacheEntry");
        assert_eq!(len1, len2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "bge-m3")]
    #[test]
    fn code_search_russian_semantic_query_uses_hybrid_dense() {
        let _guard = lock_search_tests();
        let weights_available = crate::rag::bge_m3::BgeM3Embedder::shared_default()
            .map(|embedder| embedder.weights_available())
            .unwrap_or(false);
        if !weights_available {
            let required = std::env::var("ZTMCP_BGE_M3_REQUIRE")
                .ok()
                .map(|value| !value.trim().is_empty())
                .unwrap_or(false);
            if required {
                panic!("ZTMCP_BGE_M3_REQUIRE is set but bge-m3 weights are unavailable");
            }
            eprintln!(
                "skip code_search_russian_semantic_query_uses_hybrid_dense: bge-m3 weights missing"
            );
            return;
        }
        let dir = temp_dir("ru_semantic");
        fs::write(
            dir.join("storage.rs"),
            "// Persist a durable recovery checkpoint of the full model state before a crash,\n// so the session can be restored after an unexpected shutdown.\npub fn save_recovery_checkpoint(session_id: u64) -> bool {\n    let snapshot = collect_model_state(session_id);\n    write_durable_snapshot(snapshot)\n}\n",
        )
        .unwrap();
        fs::write(
            dir.join("billing.rs"),
            "// Calculate monthly loan interest, bank commission and tax on credit payments.\npub fn calculate_loan_interest(principal: f64, rate: f64) -> f64 {\n    let monthly = principal * rate / 12.0;\n    monthly + monthly * 0.02\n}\n",
        )
        .unwrap();

        let out = code_search(
            dir.to_str().unwrap(),
            "как сохранить снимок состояния модели перед аварийным завершением",
        )
        .unwrap();
        let first_line = out.lines().next().unwrap_or("");
        assert!(
            first_line.contains("storage.rs"),
            "hybrid dense rerank must put storage.rs first: {out}"
        );
        assert!(out.contains("dense="), "hybrid header expected: {out}");
        assert!(out.len() <= MAX_OUTPUT_BYTES, "{} bytes: {out}", out.len());

        let key = fs::canonicalize(&dir).unwrap();
        let embeddings = {
            let cache = fragment_cache().lock().unwrap();
            let entry = cache
                .iter()
                .find(|entry| entry.key == key)
                .expect("cache entry missing");
            Arc::clone(&entry.embeddings)
        };
        let cached_embeddings = embeddings
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len();
        assert!(
            cached_embeddings >= 1,
            "fragment embeddings must be stored in FragmentCacheEntry"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn code_search_literal_mode_handles_toml_md_lock_files_and_empty_hint() {
        let _guard = lock_search_tests();
        let dir = temp_dir("literal");
        fs::write(
            dir.join("Cargo.toml"),
            "[package]\nname = \"ztmcp\"\ncheckpoint_mode = \"durable_recovery_42\"\n",
        )
        .unwrap();
        fs::write(
            dir.join("notes.md"),
            "# Recovery notes\nThe Recovery checkpoint checklist is durable.\n",
        )
        .unwrap();
        fs::write(dir.join("Dockerfile"), "FROM rust:1.80 AS builder\n").unwrap();
        fs::write(
            dir.join("Cargo.lock"),
            "pub fn lock_only_token_abc() {}\n",
        )
        .unwrap();

        let toml_out = code_search_with_fields(
            dir.to_str().unwrap(),
            "durable_recovery_42",
            Some("literal"),
            None,
            false,
        )
        .unwrap();
        assert!(toml_out.contains("Cargo.toml:"), "{toml_out}");
        assert!(toml_out.contains("[literal]"), "{toml_out}");
        assert!(toml_out.contains("L3:"), "{toml_out}");
        assert!(toml_out.contains("durable_recovery_42"), "{toml_out}");
        assert!(toml_out.len() <= MAX_OUTPUT_BYTES, "{} bytes", toml_out.len());

        let md_out = code_search_with_fields(
            dir.to_str().unwrap(),
            "recovery CHECKPOINT",
            Some("literal"),
            None,
            false,
        )
        .unwrap();
        assert!(md_out.contains("notes.md:"), "{md_out}");
        assert!(md_out.contains("L2:"), "{md_out}");
        assert!(md_out.contains("Recovery checkpoint"), "{md_out}");

        let docker_out = code_search_with_fields(
            dir.to_str().unwrap(),
            "FROM rust:1.80",
            Some("literal"),
            None,
            false,
        )
        .unwrap();
        assert!(docker_out.contains("Dockerfile:"), "{docker_out}");

        let lock_out = code_search_with_fields(
            dir.to_str().unwrap(),
            "lock_only_token_abc",
            Some("literal"),
            None,
            false,
        )
        .unwrap();
        assert_eq!(
            lock_out,
            "No literal match for \"lock_only_token_abc\"; try mode: \"hybrid\" or a shorter substring."
        );

        let hint = code_search_with_fields(
            dir.to_str().unwrap(),
            "definitely_not_present_xyz",
            Some("literal"),
            None,
            false,
        )
        .unwrap();
        assert_eq!(
            hint,
            "No literal match for \"definitely_not_present_xyz\"; try mode: \"hybrid\" or a shorter substring."
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn code_search_scope_boosts_defs_and_prefers_call_sites_for_refs() {
        let _guard = lock_search_tests();
        let dir = temp_dir("scope");
        fs::write(
            dir.join("defs.rs"),
            "pub fn scoped_symbol() -> u32 {\n    1\n}\n",
        )
        .unwrap();
        let mut caller = String::from("pub fn caller() -> u32 {\n");
        for _ in 0..39 {
            caller.push_str("    filler();\n");
        }
        caller.push_str("    scoped_symbol();\n");
        caller.push_str("    scoped_symbol();\n");
        caller.push_str("    filler();\n");
        caller.push_str("    filler();\n");
        caller.push_str("    0\n}\n");
        fs::write(dir.join("calls.rs"), caller).unwrap();

        let defs_out = code_search_with_fields(
            dir.to_str().unwrap(),
            "scoped_symbol",
            None,
            Some("defs"),
            false,
        )
        .unwrap();
        assert!(
            defs_out.lines().next().unwrap_or("").contains("defs.rs:1-3"),
            "{defs_out}"
        );

        let refs_out = code_search_with_fields(
            dir.to_str().unwrap(),
            "scoped_symbol",
            None,
            Some("refs"),
            false,
        )
        .unwrap();
        assert!(
            refs_out.lines().next().unwrap_or("").contains("calls.rs:"),
            "refs scope must rank call sites above declarations: {refs_out}"
        );
        assert!(
            refs_out.find("calls.rs:").unwrap() < refs_out.find("defs.rs:1-3").unwrap_or(usize::MAX),
            "{refs_out}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn code_search_refresh_bypasses_fragment_cache() {
        let _guard = lock_search_tests();
        let dir = temp_dir("refresh");
        fs::write(
            dir.join("refreshed.rs"),
            "pub fn refresh_target() -> u32 {\n    1\n}\n",
        )
        .unwrap();
        let path = dir.to_str().unwrap();
        let out = code_search(path, "refresh_target").unwrap();
        assert!(out.contains("refresh_target"), "{out}");
        let key = fs::canonicalize(&dir).unwrap();
        let ptr_before = {
            let cache = fragment_cache().lock().unwrap();
            let entry = cache.iter().find(|entry| entry.key == key).unwrap();
            Arc::as_ptr(&entry.index)
        };
        fs::write(
            dir.join("refreshed.rs"),
            "pub fn refresh_target() -> u32 {\n    2\n}\n",
        )
        .unwrap();
        let refreshed = code_search_with_fields(path, "refresh_target", None, None, true).unwrap();
        assert!(refreshed.contains("refresh_target"), "{refreshed}");
        let ptr_after = {
            let cache = fragment_cache().lock().unwrap();
            let entry = cache.iter().find(|entry| entry.key == key).unwrap();
            Arc::as_ptr(&entry.index)
        };
        assert_ne!(
            ptr_before, ptr_after,
            "refresh: true must rebuild the corpus instead of reusing FragmentCache"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn edit_file_invalidates_fragment_cache() {
        let _guard = lock_search_tests();
        let dir = temp_dir("edit_invalidates");
        let file = dir.join("editable.rs");
        fs::write(
            &file,
            "pub fn before_edit_symbol() -> u32 {\n    1\n}\n",
        )
        .unwrap();
        let path = dir.to_str().unwrap();
        let before = code_search(path, "before_edit_symbol").unwrap();
        assert!(before.contains("before_edit_symbol"), "{before}");
        let key = fs::canonicalize(&dir).unwrap();
        assert!(fragment_cache()
            .lock()
            .unwrap()
            .iter()
            .any(|entry| entry.key == key));

        let workers = crate::worker::TaskManager::default();
        let edit_cmd = format!(
            "edit_file {{ path: \"{}\", target: \"before_edit_symbol\", replacement: \"after_edit_symbol\" }}",
            file.display()
        );
        let edited = crate::tools::execute_command(&edit_cmd, &workers).unwrap();
        assert!(edited.contains("Updated"), "{edited}");
        assert!(
            !fragment_cache()
                .lock()
                .unwrap()
                .iter()
                .any(|entry| entry.key == key),
            "edit_file must invalidate the FragmentCache"
        );
        let after = code_search(path, "after_edit_symbol").unwrap();
        assert!(after.contains("after_edit_symbol"), "{after}");
        assert!(!after.contains("before_edit_symbol"), "{after}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn code_search_refs_prefers_production_call_site_over_test_mentions() {
        let _guard = lock_search_tests();
        let dir = temp_dir("refs_prod_vs_tests");
        fs::write(
            dir.join("defs.rs"),
            "pub fn refs_target_symbol() -> u32 {\n    1\n}\n",
        )
        .unwrap();
        fs::write(
            dir.join("caller.rs"),
            "pub fn production_caller() -> u32 {\n    refs_target_symbol()\n}\n",
        )
        .unwrap();
        fs::create_dir_all(dir.join("tests")).unwrap();
        let mut test_src = String::new();
        for i in 0..12 {
            test_src.push_str(&format!(
                "#[test]\nfn test_case_{i}() {{\n    let a = refs_target_symbol();\n    let b = refs_target_symbol();\n    let c = refs_target_symbol();\n    assert_eq!(a + b + c, 3);\n}}\n"
            ));
        }
        fs::write(dir.join("tests").join("refs_target_tests.rs"), test_src).unwrap();
        fs::write(
            dir.join("inline.rs"),
            "pub fn inline_prod() -> u32 {\n    refs_target_symbol()\n}\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn inline_test() {\n        assert_eq!(refs_target_symbol(), 1);\n    }\n}\n",
        )
        .unwrap();

        let out = code_search_with_fields(
            dir.to_str().unwrap(),
            "refs_target_symbol",
            None,
            Some("refs"),
            false,
        )
        .unwrap();
        let first_line = out.lines().next().unwrap_or("");
        assert!(
            !first_line.contains("tests/") && !first_line.contains("inline.rs:5-"),
            "test fragment must not be first in refs scope: {out}"
        );
        let caller_pos = out.find("caller.rs:").expect("caller fragment missing");
        let test_pos = out
            .find("tests/refs_target_tests.rs:")
            .expect("test fragment missing");
        assert!(
            caller_pos < test_pos,
            "production call site must win over heavy test mentions: {out}"
        );
        let inline_prod = out
            .find("inline.rs:1-3")
            .expect("inline production fragment missing");
        let inline_test = out
            .find("inline.rs:9-11")
            .expect("inline test fragment missing");
        assert!(
            inline_prod < inline_test,
            "inline production call must rank above inline cfg(test): {out}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn code_search_literal_ranks_declaration_above_usage() {
        let _guard = lock_search_tests();
        let dir = temp_dir("literal_decl_rank");
        fs::write(
            dir.join("a_usage.rs"),
            "pub fn page_cache_ttl_uses() -> u64 {\n    check_expiry(PAGE_CACHE_TTL);\n    compare_age(PAGE_CACHE_TTL);\n    PAGE_CACHE_TTL.as_secs()\n}\n",
        )
        .unwrap();
        fs::write(
            dir.join("z_const.rs"),
            "const PAGE_CACHE_TTL: Duration = Duration::from_secs(300);\n",
        )
        .unwrap();

        let default_out = code_search_with_fields(
            dir.to_str().unwrap(),
            "PAGE_CACHE_TTL",
            Some("literal"),
            None,
            false,
        )
        .unwrap();
        let first_line = default_out.lines().next().unwrap_or("");
        assert!(
            first_line.contains("z_const.rs:"),
            "literal mode must rank const declaration first: {default_out}"
        );
        assert!(
            default_out.find("const PAGE_CACHE_TTL").is_some(),
            "declaration line missing: {default_out}"
        );

        let refs_out = code_search_with_fields(
            dir.to_str().unwrap(),
            "PAGE_CACHE_TTL",
            Some("literal"),
            Some("refs"),
            false,
        )
        .unwrap();
        let refs_first = refs_out.lines().next().unwrap_or("");
        assert!(
            refs_first.contains("a_usage.rs:"),
            "literal refs scope must rank production usage before declaration: {refs_out}"
        );
        let _ = fs::remove_dir_all(&dir);
    }

}

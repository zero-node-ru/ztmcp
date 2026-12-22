# ztMCP — Token-Efficient Model Context Protocol

> **Status: v0.2.0 (Obscura Embedded RAG) + v0.3.0 Zero-Text scaffold (Rust, MIT)**  
> Single-binary Rust daemon with a compact Tier 1 wire protocol, an embedded lean headless browser/RAG pipeline behind `--features web-rag`, and a pure-Rust Tier 2 `zero-text` foundation (`SharedRingBuffer` + `KvRollbackPoint`) behind `--features zero-text`.

**75–97% token reduction for LLM agents & a Zero-Text (`u32` token-level) native bridge for local inference engines.**

Standard Model Context Protocol (MCP) dumps thousands of tokens of verbose JSON Schemas into the prompt on every turn and pollutes the context window with raw tool dumps. **ztMCP** replaces static JSON bloat with compact Rust-like signatures, lazy domain loading, built-in loop/overflow guards, in-RAM web filtering, and a token-level bridge scaffold for local inference engines.

---

## Three Implemented Levels

| Level | Feature flag | What is implemented | Key modules |
| :--- | :--- | :--- | :--- |
| **Tier 1 — Core MVP (`v0.1.0`)** | default (no features) | `<CMD>/<REP>/<DONE>` protocol, clear self-contained ~600-token Core BIOS prompt, dual CLI/`--mcp-server` entrypoint, 4-layer `LoopGuard`, `>3.6 KB` spill to `.tmcp_tmp/`, async `TaskManager`, `load_cat` for `db/web/git/sys/net/fs/mcp`, lazy stdio MCP multiplexer, in-RAM BM25 web/code filtering | `src/main.rs`, `protocol.rs`, `guard.rs`, `worker.rs`, `tools/mod.rs`, `mcp_mux/mod.rs`, `fs_rag/mod.rs` |
| **Obscura + RAG (`v0.2.0`)** | `web-rag` | Lean embedded browser core (no `obscura-cli`, no CDP): async `reqwest` net with browser UA/timeouts/redirects/streaming bytes, pure-Rust DOM arena parser removing `script/style/nav/footer/svg/ads`, embedded JSON state extractor (`__NEXT_DATA__`, `application/ld+json`, `window.*`, `var/let/const`), RAM cookie/session state, `tokio::sync::mpsc` stream into pure-Rust chunker + BM25 + Reciprocal Rank Fusion, injectable `ChunkEmbedder` seam (`HashingEmbedder` fallback) | `src/obscura/{net,dom,js,browser}.rs`, `src/rag/{chunker,bm25,rrf,pipeline}.rs` |
| **Semantic `bge-m3` (`v0.2.x`)** | `bge-m3` (implies `web-rag`) | Optional lazy CPU INT8 ONNX embedder (`BAAI/bge-m3`, 1024-dim CLS + L2 normalization, 0 VRAM): ONNX Runtime session loads on first `embed_batch` in a process-wide `OnceLock`, automatically wired into `BrowserSession::new()` when weights exist, graceful fallback to 1024-dim `HashingEmbedder`; model dir via `ZTMCP_BGE_M3_DIR` (default `~/.cache/ztmcp/models/bge-m3`), opt-in download with `ZTMCP_BGE_M3_DOWNLOAD=1` | `src/rag/bge_m3.rs`, `src/obscura/browser.rs` |
| **Tier 2 Zero-Text scaffold (`v0.3.0`)** | `zero-text` | Control tokens `<|tool_open|>`, `<|tool_exec|>`, `<|tool_close|>` and spoiler headers `[WEB]`, `[FS]`, `[DB]`, `[SYS]`; pure-Rust lock-free MPMC `SharedRingBuffer` of raw `u32` tokens with atomic `head`/`tail`, per-cell sequence numbers and cache-line padding (no `unsafe`, no heavy deps); `KvRollbackPoint { pos_start, recurrent_state_hash }`; speculative-decoding interception state machine (`PauseAndSnapshot` → `ExecuteTool` → `RollbackAndInject`); `ZeroTextHarness` + `TokenEncoder` seam (`ByteFallbackEncoder`, native Basalt/Strata tokenizer interface); `DeltaNetStateSnapshot` and `BasaltHookAction::RollbackAndPrefill`; C ABI header `include/ztmcp_zero_text.h` with `#[repr(C)]` FFI for the C++ sampler hook | `src/zero_text/{mod,harness,ffi}.rs`, `include/ztmcp_zero_text.h` |

`web-rag` and `zero-text` are independent Cargo features and compile cleanly together. The default v0.1.0 build stays lean and unchanged in behavior.

---

## Live Web Compression Benchmark (Obscura + BM25/RRF)

Measured on a live Wikipedia article (`Rust (programming language)`, query: `Rust ownership borrow checker memory safety performance`) via the release binary and `web_fetch` over `--mcp-server`:

| Metric | Value |
| :--- | ---: |
| Raw fetched HTML | **1,085,027 bytes** |
| Extracted DOM/JS blocks | 725 |
| Returned top relevant chunks | 5 |
| Final relevant `<REP>` payload | **1,383 bytes** |
| Compression (raw HTML → `<REP>`) | **99.87%** |
| Ratio | **~785× smaller** |

All noise (scripts, styles, navigation, footer, ads, boilerplate) is discarded in RAM and only relevant chunks reach the model context — **no spill-to-disk is involved** in this filtered path.

```text
Raw HTML 1,085,027 B  ──Obscura DOM/JS──▶  725 clean blocks  ──BM25 + RRF──▶  1,383 B <REP>
                       compression 99.87% (~785x) fully in RAM
```

---

## Quick Start & All Feature Profiles

The binary is `ztmcp`.

### Default — Tier 1 only

```bash
cargo test
cargo build --release
./target/release/ztmcp --mcp-server
TMCP_MODEL="qwen2.5-coder:7b" ./target/release/ztmcp "Inspect src/ and summarize the architecture"
```

Environment variables for autonomous CLI mode: `TMCP_API_URL` (default `http://localhost:11434/v1/chat/completions`), `TMCP_MODEL`, `TMCP_API_KEY`.

### Obscura Embedded RAG (`web-rag`)

```bash
cargo test --features web-rag
cargo build --release --features web-rag
./target/release/ztmcp --mcp-server
```

Inside an MCP `tools/call` (`tmcp_exec`), or the CLI agent, call:

```text
web_fetch { url: "https://example.com/article", query: "your topic keywords" }
```

### Semantic `bge-m3` embedder (`bge-m3`)

```bash
# Model files: ~/.cache/ztmcp/models/bge-m3/{model_quantized.onnx,tokenizer.json}
# Override dir with ZTMCP_BGE_M3_DIR, or allow auto-download with ZTMCP_BGE_M3_DOWNLOAD=1.
cargo test --features "web-rag bge-m3"
cargo build --release --features "web-rag bge-m3"
```

`BrowserSession::new()` uses the lazy CPU ONNX `BAAI/bge-m3` embedder when weights are present and falls back to `HashingEmbedder` otherwise; the model is never loaded until the first semantic ranking call.

### Zero-Text foundation (`zero-text`)

```bash
cargo test --features zero-text
cargo build --release --features zero-text
```

`ZeroTextHarness` orchestrates the full cycle: `<|tool_open|>` captures `pos_start` + a binary `DeltaNetStateSnapshot` and pushes category spoiler tokens into the `SharedRingBuffer`; `<|tool_exec|>` decodes the binary command and filters web noise in RAM via Obscura when `web-rag` is also enabled; `<|tool_close|>` emits `BasaltHookAction::RollbackAndPrefill { truncate_to_pos, restored_state, fact_tokens_u32 }` for the C++ Basalt/Strata sampler hook. C++ integrations include the ABI header:

```c
#include "include/ztmcp_zero_text.h"
```

Use `ByteFallbackEncoder` for tests; plug a native tokenizer by implementing the `TokenEncoder` trait (custom control/spoiler token IDs supported).

### Full stack (`web-rag` + `zero-text`)

```bash
cargo test --features "web-rag zero-text"
cargo build --release --features "web-rag zero-text"
./target/release/ztmcp --mcp-server
```

### Adaptive rep budget (`web-rag`)

`web_fetch` picks its output budget from the page and query instead of a fixed
top-5: compact pages get `5` chunks / `1500 B`, while heavy pages, large domains
or multi-aspect queries get `9` chunks / `3000 B`. A per-host profile is cached
in `.tmcp_tmp/domain_profiles.json` and the chosen mode is shown in the
`web_fetch_zt` header as `budget=9/3000B`.

### Adaptive dense cascade and RAM page cache (`web-rag` / `bge-m3`)

To keep semantic ranking fast on very large pages, neural embeddings are only
computed for an adaptive candidate subset:

- `total_chunks <= 32` — embed all chunks;
- `total_chunks > 32` — `cap = (32 + total_chunks / 10).clamp(40, 96)`; the
  first 8 chunks (lead/infobox/summary) are always included, and the remaining
  slots go to the best BM25 chunks with a light positional bonus
  `1.0 + 0.15 / (1.0 + chunk_id / 20.0)`. All other chunks still participate in
  RRF through their BM25 score.

Parsed pages and computed chunk embeddings are kept in a process-wide in-RAM
LRU cache of the 8 most recent URLs with a 300-second TTL. A follow-up
`web_fetch` for the same URL with refined keywords reuses the parsed page and
already computed embeddings without re-downloading or re-embedding them.

### Source code search (`[FS]`)

- `code_outline { path, depth }` is the recommended first step to inspect a
  repository or directory structure (instead of `find`/`ls` in `run_cmd`): it
  returns a compact symbol/line skeleton with function bodies omitted, folding
  deep or busy folders (>16 entries) for large trees even when `depth` is explicit.
- `code_search { path, query }` builds one cached `Bm25Index` per path inside
  `FragmentCacheEntry` (LRU of 4 paths, validated by file count/bytes/mtime) and
  indexes both raw fragment text and split identifier subwords (`LoopGuard` →
  `loop guard`, `PageCache` → `page cache`, `snake_case` → words), so exact and
  compound names match on the first try.
- With `--features bge-m3` and available weights, `code_search` also runs an
  adaptive hybrid pass: BM25 top hits (a compact 8-fragment rerank slice,
  or the first 32 fragments when lexical matches are empty; always bounded by
  `dense_candidate_cap` and truncated to 2 KB per fragment) are embedded with
  the shared lazy `BAAI/bge-m3`, embeddings are cached in the same
  `FragmentCacheEntry`, and BM25 + dense cosine rankings are fused via
  `rrf_fuse` while keeping the definition boost. Russian/English semantic
  descriptions work alongside exact identifiers. Without `bge-m3` (or weights)
  the path remains pure-Rust BM25 with no external dependencies.

| Variable | Effect |
| :--- | :--- |
| `ZTMCP_ADAPTIVE=0` | fixed legacy `top=5`, no byte cap (honest A/B) |
| `ZTMCP_REP_BUDGET_BYTES=<N>` | override the byte cap |
| `ZTMCP_PROFILE_PATH=<path>` | alternate domain-profile cache path |

Rollback to the fixed top-5 checkpoint: `git reset --hard v0.3.0-fixed-top5`.

### Universal stdio MCP multiplexer (all profiles)

Point ztMCP at a JSON config (`ZTMCP_MCP_CONFIG`, default
`.tmcp_tmp/mcp_servers.json`) using either `mcpServers` or OpenCode's `mcp`
root key:

```json
{"mcpServers":{"filesystem":{"command":"npx","args":["-y","@modelcontextprotocol/server-filesystem","."],"env":{}}}}
```

External servers spawn lazily on first use and their schemas are compressed into
one-line signatures. Large tool responses are filtered in RAM with BM25:

```text
load_cat { cat: "mcp" }
load_cat { cat: "mcp:filesystem" }
mcp_call { server: "filesystem", tool: "search_files", args: { path: ".", pattern: "*.rs" }, filter: "guard output" }
```

### Automated benchmark / smoke suite

Runs all 4 test profiles, verifies the release build, and exercises `ztmcp --mcp-server` on a JSON-RPC stream including `LoopGuard` duplicate blocking and `>3.6KB` spill:

```bash
./scripts/bench_sim.sh
```

---

## Core Features (Tier 1 MVP)

- **Dual-Mode Single Binary:**
  - **Autonomous CLI Agent (`ztmcp "task"`):** Connects directly to Ollama or any OpenAI-compatible endpoint (`TMCP_API_URL`, `TMCP_MODEL`, `TMCP_API_KEY`).
  - **Universal MCP Bridge (`ztmcp --mcp-server`):** Exposes a single lightweight `tmcp_exec` tool over standard MCP `stdio` transport for Cursor, Claude Desktop, and VS Code.
- **4-Layer `LoopGuard`:** Blocks exact duplicate calls, `A -> B -> A -> B` oscillations, and trips a one-turn circuit breaker after 3 consecutive errors so a malformed-argument streak cannot latch the session.
- **`>3.6 KB` Context Overflow Guard:** Automatically spills large command outputs into `.tmcp_tmp/` and returns a concise head/tail preview with an absolute path so the agent never blows its context window; `read_file` itself returns bounded slices with a `start_line` continuation hint, and unquoted compact arguments are accepted as well as quoted ones.
- **Lazy Domain Categories (`load_cat`):** `db`, `web`, `git`, `sys`, `net`, `fs`, `mcp` (external stdio servers via `mcp:<server>`).
- **Universal MCP Multiplexer:** Lazy stdio child processes, JSON-schema compression into one-line signatures, and optional BM25 RAM filtering for responses over 1500 B.
- **Async Background Workers (`tokio`):** Non-blocking execution via `spawn_task` and `task_status`.

---

## Architecture & Roadmap

- **[SPEC.md](SPEC.md)** — Full technical specification covering Tier 1 (Signature Wire & Rust Daemon) and Tier 2 (Zero-Text `u32` Ring-Buffer, KV-Cache & Gated DeltaNet State-Snapshot Rollback, and Zero-Copy `Obscura` DOM/RAG streaming).
- **[PLAN.md](PLAN.md)** — Modular crate layout and phased execution plan.
- **[TASKS.md](TASKS.md)** — Milestone checklist and remaining open items (`bge-m3` ONNX/Candle embedder, `rkyv` schemas, OS `mmap` shared ring, C++ Basalt/Strata hooks).

---

## Contributing

Contributions are welcome! Check **[TASKS.md](TASKS.md)** for open items across Tier 1 polish, `Obscura` embedded RAG (`v0.2.0`), and C++ FFI / shared-memory bindings (`v0.3.0`).

## License

MIT — see [LICENSE](LICENSE).

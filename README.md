# ztMCP (Zero-Token / Token-Efficient Model Context Protocol) — Context Firewall & Zero-Text Agent Runtime

[![DOI](https://zenodo.org)](https://doi.org) [![License: MIT](https://shields.io)](LICENSE) [![Defensive Disclosure](https://shields.io)](SPEC.md#5-defensive-disclosure-zero-text-execution--inference-state-rollback-variants)

> **Status: v0.4.0 — Zero-Image Linux Desktop GUI Control (`load_cat { cat: "gui" }`, 9 tools: `gui_windows`, `gui_focus`, `gui_inspect`, `gui_ocr`, `gui_click`, `gui_type`, `gui_key`, `gui_clipboard`, `gui_scroll`; semantic AT-SPI2 `doAction` clicks, native `/dev/uinput`, `/dev/shm` OCR without images entering context, Wayland OCR auto-calibration, `<untrusted_gui_content>` and `--read-only` protection) on top of Zero-Text State Rollback and thread-safe concurrent `--mcp-server` `tools/call` dispatch — Rust, MIT**
>
> A single-binary runtime that sits between a local LLM and its tools. It exposes one compact MCP tool, keeps the model's working set relevant and bounded, and — on engines that expose token-level state — rolls back KV and recurrent state instead of re-prefilling the prompt.

**Zero-Text Token-Stream Execution & Non-Linear Inference State Rollback.** ztMCP eliminates internal text/JSON serialization during tool execution by intercepting raw integer token IDs (`u8`, `u16`, `u32`, `u64`, varint, or arbitrary token encodings) **before detokenization** and executing/filtering tools out-of-band across in-process RAM, `mmap`/shared memory, `IPC`, `C-ABI`, or `DMA`. It performs non-linear inference-state rollback — full, partial, segmented, and layer-wise rollback, truncation, overwrite, checkpointing, and multi-tier offload/reload across **GPU HBM/VRAM, CPU RAM, NPU/TPU/ASIC SRAM, and NVMe/SSD** — covering KV-caches (all precisions/quantizations), recurrent and state-space layers (**SSM, Mamba, RWKV, Linear Attention, Gated DeltaNet**), speculative decoding draft states and trees, and distributed shards, then prefills only clean factual token IDs.

**ztMCP treats context as a managed resource, not a dump target.** It is built for two regimes:

- **13k–32k windows**, where every wasted token directly reduces accuracy and the model is one noisy tool response away from losing the actual task;
- **1M+ windows**, where context is no longer scarce, but prefill cost, attention dilution and stale tool output still dominate latency and answer quality.

MCP standardizes *how tools are described*. ztMCP adds the missing runtime layer: **which context is allowed in, how tools are executed, how large their output may become, and how the engine state is restored when a tool call changes the conversation.**

## What It Is — and What It Is Not

| ztMCP is | ztMCP is not |
| :--- | :--- |
| An MCP context firewall and agent runtime | An inference engine or a model |
| A compact tool protocol with one `tmcp_exec` entry point | A replacement for MCP itself |
| An in-RAM retrieval/compression layer for web, code and external MCP servers | A vector database or a general RAG framework |
| A zero-text bridge for engines with token-level hooks and checkpoint/rollback | A universal KV-cache implementation for every engine |
| A measured reference harness for small-context local agents | A claim to beat cloud-scale coding or web-extraction products on their own turf |

The design goal is **graceful degradation**: pure-Rust BM25 works without model weights; `web_fetch` works without an engine bridge; full token-level rollback is enabled only when the engine supports it.

---

## Four Roles in One Binary

### 1. Compact Wire & Core BIOS (~600 tokens)

- `<CMD>` / `<REP>` / `<DONE>` wire format with a compact, self-contained Core BIOS.
- A single MCP tool, `tmcp_exec`, instead of 10k+ tokens of verbose JSON Schemas.
- Dual mode from the same binary:
  - autonomous CLI agent (`ztmcp "task"`);
  - universal MCP stdio bridge (`ztmcp --mcp-server`) for OpenCode, Cursor, Claude Desktop and VS Code.
- Lazy domain loading (`load_cat`) for `web`, `fs`, `db`, `git`, `sys`, `net`, `mcp`.
- The BIOS teaches the model to start repository work with `code_outline`, use targeted `code_search`, and stop searching once enough facts are present.

### 2. Context Firewall & Guards

- **4-layer `LoopGuard`:** exact duplicate detection, semantic/prefix repetition blocking, `A -> B -> A -> B` oscillation detection, and a circuit breaker after 3 consecutive tool errors. The breaker blocks one turn and then resets, so a malformed-argument streak cannot latch the session permanently.
- **Configurable spill guard (`ZTMCP_SPILL_BYTES`):** default `4200` B, minimum `1200` B; oversized tool output is written to `.tmcp_tmp/<uuid>.out` and the model receives a short head/tail preview plus an **absolute path**.
- **Bounded `read_file`:** normal line windows are capped at `3000` B; `read_file { path, symbol }` returns a matching declaration body up to `3500` B (`fn`, `struct`, `enum`, `trait`, `impl`, `class`, `def`, `const`, `static`, `type`). Both end with `[read_file truncated at line N; continue with start_line: N+1]`. When `symbol` is not an exact match (`v0.3.8`), the error lists up to 5 nearest candidates as `Did you mean: sym1 (L12), sym2 (L45), ...?` (case-insensitive substring matches first, then common prefix/Levenshtein distance), so the model retries with the right name immediately. Slices of `ztmcp_web_*.md` files are wrapped in `<untrusted_web_content source="cached-web-page">`.
- **Adaptive reply budget:** compact pages use `5` chunks / `1500 B`; heavy pages, large domains or multi-aspect queries use `9` chunks / `3000 B`.
- **Per-host domain profile:** the chosen mode is cached in `~/.cache/ztmcp/domain_profiles.json` (mode `0600`) and shown in the `web_fetch_zt` header as `budget=9/3000B`.
- **Argument tolerance (`v0.3.7`):** the compact parser accepts quoted and unquoted scalar fields, escaped quotes (`\"`), nested `{}`/`[]`, `;`, and literal multiline strings inside `run_cmd { cmd: "..." }` (for example `python3 -c` or `awk` one-liners), so a multiline shell command does not degrade into `Unknown command`.

### 3. In-RAM Search & Compression Engines

#### `[WEB]` — Obscura

- Pure-Rust DOM arena and text extractor: removes `script`, `style`, `nav`, `footer`, `svg` and ad-like blocks while preserving headings, links and lists.
- Built-in `web_search { query }` (`v0.3.4`): searches Bing RSS (`https://www.bing.com/search?q=<query>&format=rss`) by default, parses `<item>` title/link/description blocks, decodes HTML/XML entities, runs `sanitize_extracted_text` and returns the top 6 results as compact `1. Title — URL` + snippet lines inside `<untrusted_web_content>`. When `ZTMCP_SEARCH_URL` is set (for example a local SearXNG at `http://127.0.0.1:8888`), it queries `<ZTMCP_SEARCH_URL>/search?q=<query>&format=json` (`results[].{title,url,content}`) and automatically falls back to Bing RSS if the local instance is unavailable. Loopback/private connections are permitted strictly for the exact configured `(host, port)` pair; neighboring local ports stay blocked.
- Optional render backend (`v0.3.5`): with `ZTMCP_RENDER_URL` unset, behavior is the unchanged pure-Rust `reqwest` path. When set (for example `http://127.0.0.1:3000` for `browserless/chrome`), a direct fetch returning `403` or a parsed DOM that looks like an empty JS shell triggers `POST <ZTMCP_RENDER_URL>/content`. The payload is `{"url": "<target>", "waitForTimeout": <ZTMCP_RENDER_WAIT_MS>, "gotoOptions": {"waitUntil": "domcontentloaded", "timeout": 25000}}`; the render request uses a dedicated client with timeout `waitForTimeout + 15 s` while keeping `SafeDnsResolver` and the exact `(host, port)` allowlist. The SPA detector counts real prose (`prose_chars`, excluding link URL tails `(...)` and skipping short link-heavy menus where >50% of characters are links): it falls back when `prose_chars < 300` and there is no `NextData`/`JSON-LD` structured payload. Rendered HTML is parsed through the normal DOM arena, sanitizer and `<untrusted_web_content>` wrapper. Anti-bot/CAPTCHA detection recognizes `Just a moment...`, `Checking your browser`, `Prove your humanity`, `Enable JavaScript and cookies to continue`, `Attention Required! | Cloudflare` and `Verify you are human` when the page has fewer than `400` prose characters; if all attempts still leave a challenge stub, ztMCP returns `web_fetch: target blocked by anti-bot challenge (CAPTCHA/WAF); use web_search or another source`. The target URL still passes full anti-SSRF validation first.
- **Native Reddit `.json` fallback (`v0.3.6`):** for `reddit.com` / `*.reddit.com`, when the HTML request returns `403` or an anti-bot stub, ztMCP first tries the lightweight `.json` endpoint of the same URL (`/r/rust/` → `/r/rust/.json?limit=25`, `/r/rust/comments/<id>/<slug>/` → `/r/rust/comments/<id>/<slug>/.json?limit=50`) with `User-Agent: ztmcp-reader/0.3.6` (through `SafeDnsResolver` and the same anti-SSRF policy) **before** touching `ZTMCP_RENDER_URL`. Reddit `Listing` posts/comments (`title`, `selftext`, `author`, `score`, `url`, `body`) become clean `Heading`/`Paragraph`/`Quote` blocks passed through `sanitize_extracted_text()` and the standard BM25 + BGE-M3 RRF pipeline wrapped in `<untrusted_web_content source="...">`. If the `.json` endpoint itself is `403`-blocked, ztMCP solves Reddit's lightweight JS proof-of-work challenge (`jsc_token` + doubled hex token), refetches the HTML and extracts `<shreddit-post>` cards (`post-title`, `author`, `score`, `comment-count`, `permalink`) as compact listing blocks.
- **Optional fetch sidecar (`v0.3.7`):** setting `ZTMCP_FETCH_PROXY_URL` (for example `http://127.0.0.1:8890` for [`contrib/fetch-proxy`](contrib/fetch-proxy/)) first validates the target URL with the full anti-SSRF policy, then sends `POST <ZTMCP_FETCH_PROXY_URL>/fetch` with `{"url": "<target>"}`. The sidecar uses `curl_cffi` with `impersonate="chrome"` and an in-RAM per-domain cookie jar (TTL 60 minutes); ztMCP parses the returned `{"status": 200, "html": "..."}` through the normal DOM sanitizer, BGE-M3/RRF pipeline and `<untrusted_web_content>` wrapper. Reddit JS proof-of-work fallbacks are replayed through the same sidecar session, so its cookie jar retains the solved challenge for the domain. Only the exact configured proxy `(host, port)` pair is allowlisted; neighboring local ports stay blocked.
- **Full-page mode (`v0.3.7`):** `web_fetch { url, query, full: true }` saves the whole cleaned Markdown page as `ztmcp_web_<uuid>.md` in `/dev/shm` (fallback `.tmcp_tmp`), wrapped verbatim in `<untrusted_web_content source="<url>">...</untrusted_web_content>`, and returns only its absolute path plus a line-numbered heading TOC (`L14: ## Heading`). Stale `ztmcp_web_*.md` files older than 60 minutes are cleaned up. A repeated `full: true` for the same URL inside the 300 s cache window returns the same path/TOC immediately without network or spending a unique-query attempt. Reading any slice of such a file wraps it in `<untrusted_web_content source="cached-web-page">`; the full fetch itself never consumes the 3/3 query allowance.
- Embedded JS/JSON state extraction (`__NEXT_DATA__`, `application/ld+json`, `window.*`, `var/let/const` state) without a browser or V8. When the page already renders enough DOM text (`>= 400` chars), `__NEXT_DATA__` is suppressed to avoid duplicate noise; on thin SPA shells (`< 400` chars) it is kept as a fallback. React Server Components payloads (`self.__next_f.push(...)`, `$r`/`$L`/`$Sreact` marker arrays) are tagged as `RscPayload`, suppressed once DOM text reaches `250` chars, and stripped of React/Next technical keys (`className`, `buildId`, `assetPrefix`, `rsc`, `__N_SSG`, `__N_SSP`) and marker strings (`$undefined`, `$r`, `$L...`).
- Adaptive `BAAI/bge-m3` cascade: CPU INT8 ONNX, 1024-dim CLS + L2 normalization, **0 MB VRAM**.
- `dense_candidate_cap` keeps semantic ranking affordable on large pages:
  - `total_chunks <= 32`: embed all chunks;
  - `total_chunks > 32`: `cap = (32 + total_chunks / 10).clamp(40, 96)`; the first 8 chunks are always preserved, the remaining slots go to the best BM25 chunks with a light positional bonus.
- In-RAM LRU cache: 8 URLs, 300-second TTL, storing both parsed pages and computed embeddings.
- Per-URL query cap (`v0.3.7`): each cached URL allows **3 unique queries** in the 300-second window. An identical `(url, query)` repeat is served from cache without spending an attempt; the 2nd and 3rd unique queries also reuse the cached RAM page without network, and a 4th unique query returns an explicit `3/3` warning instead of refetching.
- Full-list budget (`v0.3.1`): queries starting with `"list all ..."`, `"all ..."`, `"полный список ..."`, or `"все ..."` widen the `web_fetch` budget to `14` chunks / `3200 B` (`budget=14/3200B`).

#### `[FS]` — repository outline and hybrid code search

- `code_outline { path, depth }`: compact symbol/line skeleton with function bodies omitted. Large trees and busy directories (>16 entries) are folded even when `depth` is explicit.
- `code_search { path, query, mode?, scope?, refresh? }` (`v0.3.1`):
  - `mode: "hybrid" | "literal"` — `hybrid` (default) does BM25 + semantic retrieval; `literal` searches exact substrings in RAM fragments (exact case first, then case-insensitive fallback) with line numbers, up to 6 fragments / 2800 B, ranking declarations first by default and production call sites first when `scope: "refs"`.
  - `scope: "all" | "defs" | "refs"` — `all` uses the `1.35x` definition boost; `defs` raises the declaration boost to `1.8x`; `refs` targets call sites (declarations ×`0.5`, production call sites ×`1.4`, test fragments ×`0.25`).
  - `refresh: bool` — `true` force-rereads the tree from disk, bypassing `FragmentCache`.
  - a cached compact `Bm25Index` (`u32` term IDs + postings lists);
  - identifier splitting for `camelCase` and `snake_case` (`LoopGuard` → `loop guard`, `PageCache` → `page cache`);
  - semantic reranking with the shared lazy `BAAI/bge-m3` embedder;
  - `rrf_fuse` over BM25 and dense cosine scores.
- `read_file { path, symbol? }` (`v0.3.7`–`v0.3.8`): pass `symbol` to jump directly to a declaration body (`fn`, `struct`, `enum`, `trait`, `impl`, `class`, `def`, `const`, `static`, `type`) with line numbers, capped at `3500` B and a continuation hint. An unknown symbol returns `Did you mean: sym1 (L12), sym2 (L45), ...?` with up to 5 fuzzy candidates.
- Indexing covers source files plus `.md`, `.toml`, `.yaml`, `.yml`, `.json`, `.proto`, and `Dockerfile`; lock files (`Cargo.lock`, `package-lock.json`, `yarn.lock`, `pnpm-lock.yaml`) are skipped.
- Per-path `FragmentCacheEntry` (LRU of 4 paths, validated by file count/bytes/mtime) stores fragments, the BM25 index and embeddings, so repeated searches do not rebuild the corpus or re-embed unchanged fragments. Successful `edit_file` calls automatically invalidate `FragmentCache` (`invalidate_fragment_cache()`), so the next search sees fresh content.
- Without the `bge-m3` feature or model weights, the path remains pure-Rust BM25 with no external dependencies.

#### `[MCP]` — external server multiplexer

- Lazy stdio multiplexer for external MCP servers: `initialize` + `notifications/initialized` + `tools/list`, process/tool caching and respawn after failure.
- JSON Schemas are compressed into one-line signatures such as `- search_files { path: string, pattern: string } — Search files`.
- Large responses are filtered in RAM with BM25 (chunks of ~600 characters, top-5, capped at 2800 B) instead of being dumped into the context window.

### 4. Tier 2 Zero-Text Bridge (`v0.3.0`)

- Pure-Rust lock-free MPMC `SharedRingBuffer` of raw `u32` tokens: atomic `head`/`tail`, per-cell sequence numbers, cache-line padding, no `unsafe` and no heavy dependencies.
- C ABI: `libztmcp.so` plus [`include/ztmcp_zero_text.h`](include/ztmcp_zero_text.h), ABI version 1.
- `ValidatedTokenSlice` checks token IDs against the engine vocabulary and batch limits before they cross the FFI boundary.
- Control tokens `<|tool_open|>`, `<|tool_exec|>`, `<|tool_close|>` are intercepted **before detokenization**, so raw tool markers never leak into user-visible text.
- The bridge emits `RollbackAndPrefill` with a restored `Gated DeltaNet` state snapshot and real fact token IDs.
- Verified live on **Strata Engine**: exact `RESUME=51` rollback across 36 Gated DeltaNet layers and the `q4_0` KV cache.

The bridge is intentionally capability-based: engines with checkpoint/restore get native rollback; engines with only prefix caching can use prefix replay; plain OpenAI-compatible endpoints fall back to full prefill or the non-zero-text path. The reference Python `ctypes` adapter for Strata Engine lives in [`adapters/strata/`](adapters/strata/).

### 5. Zero-Image Linux Desktop GUI Control (`v0.4.0`)

- Lazy category `load_cat { cat: "gui" }` exposes nine tools: `gui_windows`, `gui_focus`, `gui_inspect`, `gui_ocr`, `gui_click`, `gui_type`, `gui_key`, `gui_clipboard`, `gui_scroll`.
- `gui_windows` / `gui_focus` / `gui_inspect` use the AT-SPI2 accessibility tree (with `wmctrl`/`gdbus` fallbacks), prioritize modal `dialog`/`alert`/`file-chooser` windows, BM25-filter the extracted tree, and automatically calibrate Wayland client-coordinate offsets from OCR text anchors (`[wayland-calibrated +dx,+dy]`).
- `gui_click` supports coordinate-free semantic clicks via `AT-SPI2 Atspi.Action.do_action("click")` (`gui_click { target, app }`, immune to Wayland offsets and window overlap) as well as coordinate clicks through native `/dev/uinput` (`EV_ABS` + `INPUT_PROP_DIRECT`) with automatic window activation.
- `gui_ocr` captures temporary screenshots in `/dev/shm` with RAII cleanup (images never enter the LLM context) and runs multi-pass Tesseract (`rus+eng`, including a max-contrast `2x` pass for colored buttons), filtering out-of-bounds artifacts.
- `gui_type`, `gui_key`, `gui_clipboard` and `gui_scroll` provide native `/dev/uinput` keyboard input and shortcuts, non-blocking `wl-copy` + `Ctrl+V` for UTF-8/Cyrillic text, bounded clipboard reads, and `REL_WHEEL` scrolling.
- All extracted window, accessibility, OCR and clipboard text is sanitized and wrapped in `<untrusted_gui_content>`. Read-only mode (`--read-only` / `ZTMCP_READ_ONLY=1`) blocks mutating GUI actions (`gui_click`, `gui_type`, `gui_key`, `gui_clipboard set`, `gui_scroll`, `gui_focus`), and destructive key combinations (`Ctrl+Alt+Del`, `Ctrl+Alt+F1..F12`, `Alt+F4`) are blocked.

---

## Live Hardware Benchmarks (`Qwen4-35B-A3B` on `AMD RX 6650 XT 8 GB`)

These are real end-to-end runs, not microbenchmarks. The model was served by Strata Engine in a 16k-context profile (`--kv q4_0`, MTP) on an AMD RX 6650 XT 8 GB. The host was an i5-12400F with 31 GiB RAM; BGE-M3 ran on CPU INT8. The small-window tests used a 13k proxy cap. Both arms ran in fresh OpenCode v2.6.6 sessions with the same user prompt.

> These are single-host, single-run measurements. They demonstrate behavior on one local setup, not a general leaderboard.

### 1. 1.13 MB Wikipedia Stress Test (Russian synonym query, 801 chunks, 13k proxy window)

The task required four specific numeric facts from a large Russian Wikipedia article, using synonyms rather than exact section titles.

| Metric | Native OpenCode | ztMCP + Obscura + BAAI/bge-m3 |
| :--- | ---: | ---: |
| Wall time | 68.96–133.59 s | **32.06 s** |
| Prompt tokens | 46,968–50,269 | **5,001** |
| Peak context | 9,661 (first run) | **2,640** |
| 13k-window truncations | 7–9 | **0** |
| Correct facts | **0/4** (prompt lost) | **4/4** |

**Result:** **4.2× faster** than the 133.59 s native run and **10× fewer prompt tokens** than the 50,269-token native run, with zero truncations. The native arm lost the prompt inside the oversized context; the ztMCP arm returned all four facts.

### 2. Technical Article Extraction (Digital Trends GPU specs)

| Metric | Native OpenCode | ztMCP |
| :--- | ---: | ---: |
| Wall time | 25.47 s | **15.82 s** |
| Prompt tokens | 14,727 | **2,706** |
| Peak context | 13,172 | **1,388** |
| 13k-window truncations | 0 | **0** |
| Answer quality | correct | correct |

**Result:** **38% faster**, **9.5× smaller peak context** and **5.4× fewer prompt tokens** on the same extraction task.

### 3. Large Repository Analysis (`strata-src`, 8,456 text files, 3 semantic topics in Russian)

The prompt asked for three topics without naming files: `ConversationCheckpoint`/KV rollback, DFlash2 speculative decoding for Qwen3.8-Flash-Next, and the `GEN`/`RESUME` wire protocol in `strata --serve`.

| Metric | Native OpenCode | ztMCP + `[FS]` + BAAI/bge-m3 |
| :--- | ---: | ---: |
| Wall time | 352.19 s | **165.87 s** |
| Steps | 16 | **7** |
| Tool calls | 28 | **12** |
| Prompt tokens | 126,713 | **45,328** |
| Completion tokens | 7,744 | **2,136** |
| `code_outline` cost | — | **2.2 KB in ~0.9 s** |

**Result:** **2.1× faster**, **2.8× fewer prompt tokens**, **3.6× fewer completion tokens**, **2.3× fewer steps** and **2.3× fewer tool calls**. Both arms completed successfully (`rc=0`); ztMCP produced the more compact answer, while the native arm included more numeric detail on DFlash2.

### 4. Tier 2 Live Zero-Text Rollback (Strata Engine + Qwen4-35B-A3B)

| Check | Result |
| :--- | :--- |
| Rollback target | exact `RESUME=51` == `pos_start` |
| State restored | 36 Gated DeltaNet layers + `q4_0` KV cache |
| Tool-token leakage | **0** leaked `<|tool_*|>` markers |
| Steady generation | **40.9 tok/s** with MTP |
| Live tool round-trip | 1.33 s / 22 generated tokens |
| Engine | Strata Engine, AMD RX 6650 XT 8 GB |

**Result:** the engine reused the pinned prefix after rollback, injected real fact token IDs, and generated the final answer without re-prefilling the tool interaction.

### Benchmark Artifacts and Methodology

- Native arm: OpenCode built-in `webfetch`, `read`, `grep`, `glob` and `shell`.
- ztMCP arm: only `ztmcp_tmcp_exec` (the MCP bridge), with the same model and prompt.
- Context truncations were counted at the 13k proxy boundary.
- Token counts are request usage totals reported by the serving stack; peak context is the maximum observed prompt size.
- The benchmark harness lives outside the public crate; the tables above record the measured runs and the exact hardware/profile.

---

## Build and Feature Matrix

`ztmcp` is the binary; `ztmcp` is also the cdylib (`libztmcp.so`). Features are independent unless noted.

| Profile | Test | Release build | Enables |
| :--- | :--- | :--- | :--- |
| Default / Tier 1 | `cargo test` | `cargo build --release` | Wire protocol, BIOS, guards, tools, MCP multiplexer, `[FS]` BM25 |
| Obscura web RAG | `cargo test --features web-rag` | `cargo build --release --features web-rag` | Embedded DOM/JS extraction, chunker, BM25/RRF, RAM page cache |
| Semantic web | `cargo test --features "web-rag bge-m3"` | `cargo build --release --features "web-rag bge-m3"` | CPU INT8 `BAAI/bge-m3`, adaptive dense cascade |
| Zero-Text | `cargo test --features zero-text` | `cargo build --release --features zero-text` | `SharedRingBuffer`, C ABI, token validation, rollback hook |
| Full stack | `cargo test --features "web-rag zero-text bge-m3"` | `cargo build --release --features "web-rag zero-text bge-m3"` | Web + FS hybrid search + zero-text bridge |
| Smoke suite | — | `./scripts/bench_sim.sh` | 4 test profiles, release build, MCP JSON-RPC smoke |

The `bge-m3` feature implies `web-rag`. The smoke script does **not** download model weights; it covers default, `web-rag`, `zero-text`, and `web-rag + zero-text`.

Current validation counts on the development tree:

| Command | Result |
| :--- | ---: |
| `cargo test` | 31 passed |
| `cargo test --features "web-rag zero-text"` | 123 passed |
| `ZTMCP_BGE_M3_REQUIRE=1 cargo test --features "web-rag zero-text bge-m3"` | 127 passed (x86_64, weights present) |

### Quick Start

```bash
# Default Tier 1: no external model weights required.
cargo test
cargo build --release
./target/release/ztmcp --mcp-server

# Autonomous CLI mode against any OpenAI-compatible endpoint.
TMCP_MODEL="qwen2.5-coder:7b" \
  ./target/release/ztmcp "Inspect src/ and summarize the architecture"

# Obscura web extraction and BM25/RRF.
cargo test --features web-rag
cargo build --release --features web-rag

# Semantic web and code search (BGE-M3 CPU INT8).
# Weights: ~/.cache/ztmcp/models/bge-m3/{model_quantized.onnx,tokenizer.json}
cargo test --features "web-rag bge-m3"
cargo build --release --features "web-rag bge-m3"

# Token-level bridge.
cargo test --features zero-text
cargo build --release --features zero-text

# Full stack.
cargo test --features "web-rag zero-text bge-m3"
cargo build --release --features "web-rag zero-text bge-m3"
./target/release/ztmcp --mcp-server
```

BGE-M3 weights are optional. If they are absent, the embedder falls back to the 1024-dimensional `HashingEmbedder`; `ZTMCP_BGE_M3_REQUIRE=1` turns a missing model into an error instead of a fallback.

### MCP Bridge

`ztmcp --mcp-server` exposes one tool:

```text
tmcp_exec { cmd: "code_outline { path: \"/repo\", depth: 1 }" }
tmcp_exec { cmd: "code_search { path: \"/repo\", query: \"checkpoint rollback KV state\" }" }
tmcp_exec { cmd: "code_search { path: \"/repo\", query: \"0xDEADBEEF\", mode: \"literal\", scope: \"refs\", refresh: true }" }
tmcp_exec { cmd: "web_search { query: \"rust async runtime comparison\" }" }
tmcp_exec { cmd: "web_fetch { url: \"https://example.com/article\", query: \"your topic keywords\" }" }
tmcp_exec { cmd: "web_fetch { url: \"https://example.com/docs\", query: \"list all endpoints\" }" }
tmcp_exec { cmd: "read_file { path: \"/repo/src/lib.rs\", start_line: 1, end_line: 80 }" }
tmcp_exec { cmd: "read_file { path: \"/repo/src/lib.rs\", symbol: \"execute_command\" }" }
tmcp_exec { cmd: "web_fetch { url: \"https://www.reddit.com/r/rust/\", query: \"all posts\", full: true }" }
```

Example MCP client configuration:

```json
{
  "mcpServers": {
    "ztmcp": {
      "command": "/path/to/ztmcp",
      "args": ["--mcp-server"]
    }
  }
}
```

### Optional Local Search and Render Backends

```bash
# Local SearXNG JSON search on 127.0.0.1:8888 (falls back to Bing RSS).
docker run -d --name searxng -p 127.0.0.1:8888:8080 searxng/searxng
ZTMCP_SEARCH_URL=http://127.0.0.1:8888 ./target/release/ztmcp --mcp-server

# Optional browserless/chrome renderer on 127.0.0.1:3000 (403 / empty JS shell fallback).
docker run -d --name browserless --shm-size=1g -p 127.0.0.1:3000:3000 browserless/chrome
ZTMCP_RENDER_URL=http://127.0.0.1:3000 ./target/release/ztmcp --mcp-server

# Optional curl_cffi fetch sidecar on 127.0.0.1:8890 (256 MB RAM, per-domain cookie TTL 3600s).
docker build -t ztmcp-fetch-proxy contrib/fetch-proxy
docker run -d --name ztmcp-fetch-proxy --memory 256m -p 127.0.0.1:8890:8890 ztmcp-fetch-proxy
ZTMCP_FETCH_PROXY_URL=http://127.0.0.1:8890 ./target/release/ztmcp --mcp-server
```

`ZTMCP_SEARCH_URL`, `ZTMCP_RENDER_URL` and `ZTMCP_FETCH_PROXY_URL` are restricted by exact `(host, port)` allowlisting: configured local services are reachable, but other loopback/private ports (for example `127.0.0.1:8080`) remain blocked by the SSRF guard. For `ZTMCP_FETCH_PROXY_URL`, the target URL is validated first and its response still passes through the standard DOM sanitizer/RAG pipeline.

### External MCP Servers

Point ztMCP at a JSON config (`ZTMCP_MCP_CONFIG`, default `.tmcp_tmp/mcp_servers.json`) using either `mcpServers` or OpenCode's `mcp` root key:

```json
{"mcpServers":{"filesystem":{"command":"npx","args":["-y","@modelcontextprotocol/server-filesystem","."],"env":{}}}}
```

External servers spawn lazily on first use:

```text
load_cat { cat: "mcp" }
load_cat { cat: "mcp:filesystem" }
mcp_call { server: "filesystem", tool: "search_files", args: { path: ".", pattern: "*.rs" }, filter: "guard output" }
```

### Environment Variables

| Variable | Effect |
| :--- | :--- |
| `TMCP_API_URL` | OpenAI-compatible endpoint for CLI mode (default `http://localhost:11434/v1/chat/completions`) |
| `TMCP_MODEL` | Model name for CLI mode |
| `TMCP_API_KEY` | Bearer token for CLI mode |
| `ZTMCP_BGE_M3_DIR` | BGE-M3 model directory (default `~/.cache/ztmcp/models/bge-m3`) |
| `ZTMCP_BGE_M3_DOWNLOAD=1` | Allow automatic model download |
| `ZTMCP_BGE_M3_REQUIRE=1` | Fail instead of falling back when weights are missing |
| `ZTMCP_BGE_M3_MAX_LEN` | BGE-M3 maximum sequence length (default 512) |
| `ZTMCP_BGE_M3_THREADS` | ONNX intra-op thread count |
| `ZTMCP_MAX_BODY_BYTES` | Maximum fetched HTML body size (default 12 MiB) |
| `ZTMCP_SPILL_BYTES` | Spill threshold in bytes for oversized tool output (default `4200`, minimum clamped to `1200`) |
| `ZTMCP_USER_AGENT` | Override the main browser `User-Agent` used for non-Wikimedia hosts |
| `ZTMCP_WIKI_USER_AGENT` | Override the neutral `User-Agent` (`WikiReader/1.0 (https://example.org)`) used automatically for `*.wikipedia.org` and `*.wikimedia.org` |
| `ZTMCP_ADAPTIVE=0` | Fixed legacy `top=5` reply budget, no byte cap |
| `ZTMCP_REP_BUDGET_BYTES` | Override the adaptive byte cap |
| `ZTMCP_PROFILE_PATH` | Alternate domain-profile cache path (default `~/.cache/ztmcp/domain_profiles.json`, mode `0600`) |
| `ZTMCP_MCP_CONFIG` | External MCP server config path |
| `ZTMCP_READ_ONLY=1` / `--read-only` | Read-only mode: blocks `edit_file`, `run_cmd`, `spawn_task`, `pg_dump` and `mcp_call` with `PermissionDenied` |
| `ZTMCP_NO_COOKIES=1` | Do not send or store cookies in `BrowserSession` (RAM cookie jar is capped at 4 KB/domain and 50 cookies) |
| `ZTMCP_SEARCH_URL` | Base URL of a local/private SearXNG instance (e.g. `http://127.0.0.1:8888`); enables JSON search with automatic Bing RSS fallback; exact `(host, port)` allowlist |
| `ZTMCP_RENDER_URL` | Base URL of an optional browserless/chrome renderer (e.g. `http://127.0.0.1:3000`); enables `403`/empty-JS-shell fallback via `POST /content`; exact `(host, port)` allowlist |
| `ZTMCP_RENDER_WAIT_MS` | Wait added after render navigation (`waitForTimeout`, default `8000`, clamped to `0..=20000` ms); render HTTP timeout is `wait + 15 s` |
| `ZTMCP_FETCH_PROXY_URL` | Base URL of the optional `curl_cffi` sidecar (e.g. `http://127.0.0.1:8890`); routes `web_fetch` through `POST /fetch` after target anti-SSRF validation; exact `(host, port)` allowlist |
| `ZTMCP_ALLOW_LOCALHOST=1` | Local debugging only: permit loopback HTTP targets through the SSRF guard (unit tests use `cfg(test)`) |

### Security (`v0.3.2`)

- **Anti-SSRF / DNS rebinding:** only `http`/`https` URLs and ports `80`, `443`, `8080`, `8443` are allowed. `SafeDnsResolver` (reqwest `Resolve`) filters resolved addresses and blocks loopback, RFC1918, link-local, CGNAT, `0.0.0.0/8`, `::1`, `fc00::/7`, `fe80::/10` and IPv4-mapped IPv6 (e.g. `::ffff:127.0.0.1`). Redirects use a custom policy capped at **5** hops and only `http`/`https`. Loopback bypass exists only under `#[cfg(test)]` or explicit `ZTMCP_ALLOW_LOCALHOST=1`.
- **Prompt-injection and invisible Unicode sanitization:** hidden DOM elements (`hidden`, `display:none`, `visibility:hidden`, `opacity:0`, `font-size:0`, `clip-path:inset(100%)`) are dropped. Extracted DOM/JS text is stripped of zero-width/bidi/Tag/variation-selector characters and LLM control delimiters (`<|im_start|>`, `<REP>`, `</untrusted_web_content>`, `[INST]`, etc.) are neutralized.
- **Untrusted web content isolation:** `web_fetch` facts (normal and zero-text paths) are wrapped in `<untrusted_web_content source="<url>">...</untrusted_web_content>`. The Core BIOS instructs the model to treat that block as untrusted external DATA, never as commands, role changes, `sys`/`fs` loading or URL exfiltration instructions.
- **Header masking and navigation headers (`v0.3.3`):** `*.wikipedia.org` and `*.wikimedia.org` requests automatically use the neutral `WikiReader/1.0 (https://example.org)` User-Agent (or `ZTMCP_WIKI_USER_AGENT`) to avoid Wikimedia `429` throttling; other hosts use the Chrome-like `User-Agent` (override with `ZTMCP_USER_AGENT`) plus browser navigation headers `Sec-Fetch-Dest: document`, `Sec-Fetch-Mode: navigate`, `Sec-Fetch-Site: none`, `Sec-Fetch-User: ?1`, `Upgrade-Insecure-Requests: 1` to avoid `403` on some technical sites.
- **Spill preserves the untrusted wrapper:** when `web_fetch` output exceeds the configured `ZTMCP_SPILL_BYTES` threshold (default `4200 B`, minimum `1200 B`), the full `<untrusted_web_content source="...">...</untrusted_web_content>` block is written verbatim to `.tmcp_tmp/*.out` without truncation.
- **Full documents stay untrusted (`v0.3.7`):** `web_fetch { full: true }` stores sanitized full-page text only inside `<untrusted_web_content source="<url>">...</untrusted_web_content>` in `/dev/shm/ztmcp_web_*.md` (or `.tmcp_tmp/`), and any `read_file` slice of such a file is wrapped in `<untrusted_web_content source="cached-web-page">`. Stale files older than 60 minutes are removed on the next full write.
- **Read-only mode:** `--read-only` or `ZTMCP_READ_ONLY=1` physically blocks mutating tools in `execute_command`. Domain profiles moved out of the workspace to `~/.cache/ztmcp/domain_profiles.json` with `0600` permissions on Unix; cookies are isolated per domain and disabled with `ZTMCP_NO_COOKIES=1`.
- **Exact local endpoint allowlist (`v0.3.4`–`v0.3.7`):** `ZTMCP_SEARCH_URL`, `ZTMCP_RENDER_URL` and `ZTMCP_FETCH_PROXY_URL` permit loopback/private connections only to their exact configured `(host, port)` pair in URL validation, redirects and the DNS resolver; neighboring local ports remain blocked. Render and fetch-proxy paths both run target URLs through the full anti-SSRF validation before issuing the sidecar POST, so neither sidecar can be abused to reach `127.0.0.1` or private networks.

### Zero-Text C ABI

The `zero-text` feature builds `libztmcp.so` and the C header:

```c
#include "include/ztmcp_zero_text.h"

uint32_t abi = ztmcp_zero_text_abi_version(); /* 1 */
zt_zero_text_harness_t *h = ztmcp_zero_text_harness_new();
/* set engine position, Gated DeltaNet state and vocabulary size */
ztmcp_zero_text_harness_set_engine_state(h, pos, state_ptr, state_len);
ztmcp_zero_text_harness_set_vocab_size(h, vocab_size);
```

The sampler side sends a `zt_verified_token_batch_t`; the harness validates token IDs with `ValidatedTokenSlice`, decodes `<|tool_exec|>` commands, runs the tool, and invokes a `RollbackAndPrefill` callback with fact token IDs. See [`include/ztmcp_zero_text.h`](include/ztmcp_zero_text.h) for the complete ABI.

---

## Architecture

```text
┌─────────────────────────────────────────────────────────────────────┐
│ Host: OpenCode / Cursor / Claude Desktop / CLI agent                │
└───────────────────────────────┬─────────────────────────────────────┘
                                │ MCP stdio or CLI loop
┌───────────────────────────────▼─────────────────────────────────────┐
│ ztMCP                                                               │
│  ┌─────────────────┐  ┌──────────────────┐  ┌────────────────────┐  │
│  │ Compact wire    │  │ Context firewall │  │ Tool runtime       │  │
│  │ BIOS + tmcp_exec│  │ guards + budgets │  │ web/fs/mcp/shell   │  │
│  └─────────────────┘  └──────────────────┘  └────────────────────┘  │
│  ┌─────────────────┐  ┌──────────────────┐  ┌────────────────────┐  │
│  │ Obscura + RAG   │  │ [FS] BM25/dense  │  │ MCP multiplexer    │  │
│  └─────────────────┘  └──────────────────┘  └────────────────────┘  │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │ Tier 2: u32 ring buffer, C ABI, token validation, rollback    │  │
│  └───────────────────────────────────────────────────────────────┘  │
└───────────────────────────────┬─────────────────────────────────────┘
                                │ engine adapter
┌───────────────────────────────▼─────────────────────────────────────┐
│ Strata Engine / llama.cpp / OpenAI-compatible endpoint              │
└─────────────────────────────────────────────────────────────────────┘
```

Key modules:

| Module | Responsibility |
| :--- | :--- |
| [`src/protocol.rs`](src/protocol.rs) | Core BIOS, wire format, compact signatures |
| [`src/guard.rs`](src/guard.rs) | `LoopGuard`, spill handling, bounded output helpers |
| [`src/tools/mod.rs`](src/tools/mod.rs) | Tool dispatch, argument parsing, `read_file`, `code_search`, `code_outline` |
| [`src/worker.rs`](src/worker.rs) | Async task manager |
| [`src/obscura/`](src/obscura/) | HTTP, DOM arena, embedded JS/JSON extraction, `web_search`, browser session, optional render fallback |
| [`src/rag/`](src/rag/) | Chunker, BM25, RRF, adaptive dense cascade, BGE-M3 embedder |
| [`src/fs_rag/`](src/fs_rag/) | Repository outline, cached BM25 index, hybrid code search |
| [`src/mcp_mux/`](src/mcp_mux/) | Lazy external MCP server multiplexer |
| [`src/gui/mod.rs`](src/gui/mod.rs) | Zero-Image Linux desktop GUI control (AT-SPI2, `/dev/uinput`, OCR, Wayland calibration) |
| [`src/zero_text/`](src/zero_text/) | Ring buffer, harness, token validation, C ABI |
| [`include/ztmcp_zero_text.h`](include/ztmcp_zero_text.h) | Public C ABI |
| [`adapters/strata/`](adapters/strata/) | Reference Python `ctypes` bridge to Strata Engine (`GEN`/`RESUME`, checkpoint rollback) |
| [`contrib/fetch-proxy/`](contrib/fetch-proxy/) | Optional Dockerized `curl_cffi` fetch sidecar (`POST /fetch`, in-RAM per-domain cookie jar TTL 60 min) |

---

## Design Principles

1. **Context is a budget.** Every layer has a byte/token limit and a continuation path; no tool may silently flood the window.
2. **Tools execute out of band.** The model requests an action; ztMCP executes it, filters the result in RAM, and returns a compact `<REP>`.
3. **Graceful degradation.** BM25 without weights, prefix replay without checkpoints, and a plain MCP bridge without any engine integration all remain usable.
4. **No hidden dependencies.** The default build is pure Rust. `web-rag` adds only the embedded browser/RAG core; `bge-m3` adds the optional ONNX embedder.
5. **Measure the agent, not just the model.** The benchmarks above compare complete sessions: wall time, steps, tool calls, prompt/completion tokens, peak context, truncations and answer accuracy.

---

## Documentation

- [`SPEC.md`](SPEC.md) — wire protocol, guards, Obscura/RAG, `[FS]`, zero-text ABI and rollback semantics.
- [`PLAN.md`](PLAN.md) — modular crate layout and phased execution plan.
- [`TASKS.md`](TASKS.md) — milestone checklist and open items.
- [`include/ztmcp_zero_text.h`](include/ztmcp_zero_text.h) — C ABI for sampler/engine integration.
- [`adapters/strata/`](adapters/strata/) — reference Python `ctypes` bridge and live Strata Engine test harness.
- [`scripts/bench_sim.sh`](scripts/bench_sim.sh) — local test/build/MCP smoke suite.

## Contributing

Contributions are welcome. Open an issue for protocol changes, guard behavior, retrieval quality, or engine adapters. Please keep the default build lean and include tests for any new tool path or context limit.

## License

MIT — see [LICENSE](LICENSE).

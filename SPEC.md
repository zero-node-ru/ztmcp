# # ztMCP (Token-Efficient Model Context Protocol) — Technical Specification

**Version:** 0.1.0-draft  
**Status:** Architecture & Core Rust MVP Ready  
**Author:** zero-node-ru  

---

## 1. Problem Statement & Motivation

Standard Model Context Protocol (MCP) and traditional Function Calling suffer from severe token inefficiency:
1. **Static Schema Bloat:** Loading 20–50 tool definitions in verbose JSON Schema consumes **3,000 to 15,000+ tokens** on every single request before the user even asks a question.
2. **Runtime JSON Overhead:** Verbose JSON wrappers, repeated parameter descriptions, and unpruned tool outputs (e.g., raw HTML or massive database dumps) quickly exhaust context windows and degrade reasoning quality.
3. **Text-Layer Bottleneck in Local Inference:** In local LLM engines, forcing the model to generate UTF-8 text/JSON for internal tool calls, detokenizing it, parsing JSON, and re-tokenizing results wastes compute and pollutes the KV-cache with intermediate noise.

**ztMCP** solves this through a **Two-Tier Architecture**:
- **Tier 1 (Universal Wire Protocol & Rust Daemon):** A drop-in, ultra-compact Rust-signature & XML-tag protocol that reduces static prompt overhead by **75–90%** (a clear self-contained Core BIOS of ~600 tokens instead of thousands of JSON-schema tokens) and works immediately with any cloud LLM (Claude, GPT, Gemini) or local runner (Ollama, vLLM, llama.cpp), as well as standard IDEs (Cursor, VS Code, Claude Desktop) via a single `--mcp-server` bridge.
- **Tier 2 (Native Zero-Text / Token-Level Engine):** A direct C++/Rust FFI/IPC integration into local inference engines (such as **Basalt / Strata**) using raw `u32` token IDs, Zero-Copy shared memory (`rkyv`), **KV-Cache & Recurrent State-Snapshot Rollback**, and a streaming headless browser/RAG pipeline (**Obscura**).

---

## 2. Tier 1 Specification: Compact Signature Wire & Rust Daemon

### 2.1. Prompt Footprint ("BIOS + Lazy Loading")
Instead of dumping all tool schemas upfront, the system prompt contains a clear, self-contained **Core BIOS (~600 tokens)** that explains the key commands (`web_fetch`, `code_outline`, `code_search`, `read_file`, `edit_file`, `run_cmd`, `spawn_task`, `task_status`, `load_cat`, `mcp_call`, `load_skill`), explains that `web_fetch` returns already filtered DOM/JS facts, and instructs the model to finish in `<DONE>...</DONE>` as soon as facts are available (with at most one refined follow-up `web_fetch` for a huge page). It also lists the discovery primitives:
- `load_cat { cat: String }` — dynamically injects compact signatures for a specific domain (`db`, `web`, `git`, `sys`, `net`, `fs`, `mcp`, or `mcp:<server>` for an external stdio MCP server configured in `ZTMCP_MCP_CONFIG` / `.tmcp_tmp/mcp_servers.json`).
- `load_skill { name: String }` — loads high-level multi-step playbooks/workflows on demand.

For repository inspection the Core BIOS tells the model to start with `code_outline` (instead of `find`/`ls` in `run_cmd`; busy directories are folded even at explicit depth) and to use `code_search` before `grep`, which caches a compact `Bm25Index` per path inside `FragmentCacheEntry`, indexes both raw code and split identifier words (`camelCase`/`snake_case`), and under `bge-m3` with weights reranks up to `dense_candidate_cap` (8 top BM25 hits, or the first 32 fragments when BM25 is empty, 2 KB max per fragment) with `BAAI/bge-m3` + `rrf_fuse` (cached fragment embeddings, definition boost preserved) for Russian/English semantic queries.

### 2.2. Wire Format (Tag-Based Stream Framing)
The model emits concise XML-like control blocks instead of JSON objects:
- **Tool Invocation (Model -> Daemon):**
  `<CMD>read_file { path: "src/main.rs", start_line: 1, end_line: 120 }</CMD>`
- **Execution Result (Daemon -> Model):**
  `<REP>1: fn main() {\n...</REP>`
- **Task Completion:**
  `<DONE>Summary of completed work.</DONE>`

### 2.3. Dual Execution Modes (Single Binary)
1. **Autonomous CLI Agent Mode (`tmcp "task"`):** Runs a native agentic loop directly against any OpenAI-compatible or Ollama endpoint with built-in streaming, retries, and context management.
2. **Universal MCP Bridge Mode (`tmcp --mcp-server`):** Exposes a **single lightweight tool (`tmcp_exec`)** over standard MCP `stdio` transport. This allows Cursor, Claude Desktop, and VS Code to access dozens of tools and background workers while paying the token cost of only one tiny schema.

### 2.4. Built-in Safety, Guardrails & Context Protection
- **LoopGuard (4-Layer Anti-Loop Engine):**
  1. Exact duplicate call detection (`hash(cmd + args)`).
  2. Semantic/prefix repetition blocking.
  3. Sliding-window oscillation detection (`A -> B -> A -> B`).
  4. Hard circuit breaker on consecutive tool failures (blocks one turn, then resets so the session can recover).
- **Context Overflow Protection (`> 4.2 KB` Guard):** Any tool output exceeding 4200 bytes is automatically flushed to `.tmcp_tmp/<uuid>.out`, returning only a concise head/tail preview + absolute path so the model can inspect slices via `read_file` without blowing up the context window. `read_file` caps its own response (~3 KB) and appends a `continue with start_line:` hint instead of recursively spilling; the argument parser accepts quoted and unquoted scalar fields.
- **Async Background Task Queue (`tokio`):** Long-running commands (`cargo build`, test suites, crawlers) run asynchronously via `spawn_task` and are polled via `task_status` without blocking the agent loop.
- **Safe Data Operations:** Dedicated primitives like `pg_dump` stream database exports directly to disk rather than dumping megabytes of SQL into LLM context.

---

## 3. Tier 2 Specification: Native Zero-Text / Token-Level Engine

Tier 2 eliminates UTF-8 text serialization, JSON parsing, and HTTP/stdio overhead entirely during local LLM inference by operating directly on **raw `u32` token IDs** and **Zero-Copy binary structures (`rkyv`)**.

### 3.1. Inference Engine Hook (Basalt / Strata C++ Core)
- **Interception Point:** Inside the C++ inference loop (`src/`), strictly **after** speculative decoding verification (MTP / DFlash 2 / DSpark) commits valid tokens, and **before** UTF-8 detokenization or `serve/` network layers.
- **Zero-Copy IPC:** The C++ sampler pushes/reads raw `u32` token IDs directly via a lock-free **Shared Memory Ring-Buffer** (`mmap` / FFI) connected to the Rust ztMCP daemon.

### 3.2. Special Control Tokens & "BIOS + Spoilers"
- **Minimalist System Prompt:** Only 4 category spoiler headers exist in the initial context (`[WEB]`, `[FS]`, `[DB]`, `[SYS]`).
- **Control Token Triggers:**
  - `<|tool_open|>` — pauses autoregressive generation; the daemon records `pos_start` and injects pre-tokenized (`u32`) schema instructions for the requested category.
  - `<|tool_exec|>` — daemon executes the binary-decoded command (`rkyv`).
  - `<|tool_close|>` — triggers context cleanup and fact injection.

### 3.3. KV-Cache & Recurrent State-Snapshot Rollback
To prevent intermediate tool schemas, raw search queries, and rejected noise from polluting the model's attention window:
1. **Snapshot at `<|tool_open|>`:** The engine saves `pos_start` and takes a binary snapshot of recurrent/linear state layers (e.g., Gated DeltaNet states in hybrid architectures like Qwen4).
2. **Execution & Filtering:** The daemon runs the tool and filters results in RAM.
3. **Rollback at `<|tool_close|>`:** The engine restores the recurrent state snapshot, truncates the KV-cache back to `pos_start`, and runs a fast single-pass prefill **only on the clean, pre-tokenized (`u32`) factual payload**. All intermediate tool-calling tokens vanish from the model's memory.

### 3.4. Streaming Headless Browser & In-Memory RAG (`Obscura` Core)
- **Lean Library Integration:** Strips out `obscura-cli` and `obscura-cdp`, linking directly to core Rust crates (`browser`, `dom`, `net`, `js`).
- **Zero-Copy Pipeline (`tokio::sync::mpsc`):**
  1. **DOM Arena Traversal:** Extracts clean text nodes directly from the DOM arena without intermediate string allocations.
  2. **Adaptive Micro-Batched Embedding:** Streams chunks into a lazy-loaded ONNX embedder (`bge-m3`), but embeds only a floating candidate budget (`<=32` all; otherwise `(32 + total/10).clamp(40, 96)` with the first 8 lead/infobox chunks always kept and the rest chosen by BM25 plus a positional bonus). Non-candidates remain in RRF via BM25.
  3. **Hybrid Scoring (SIMD + BM25 RRF):** Ranks chunks via dot-product similarity fused with BM25 Reciprocal Rank Fusion, discarding irrelevant web noise in RAM before any tokens reach the LLM.
  4. **Native Reddit JSON & anti-bot handling (`v0.3.6`):** a Reddit HTML `403` or CAPTCHA/WAF stub (`Just a moment...`, `Checking your browser`, `Prove your humanity`, `Enable JavaScript and cookies to continue`, `Attention Required! | Cloudflare`, `Verify you are human`, low prose) triggers a lightweight `.json` request (`limit=25` listings / `limit=50` comment threads, `User-Agent: ztmcp-reader/0.3.6`, same `SafeDnsResolver`/anti-SSRF checks) before any optional renderer. JSON `Listing` children are converted to sanitized `Heading`/`Paragraph`/`Quote` blocks and go through the standard BM25 + BGE-M3 RRF pipeline and `<untrusted_web_content>` wrapper. If `.json` is also `403`-blocked, ztMCP solves Reddit's lightweight JS proof-of-work challenge (`jsc_token` + doubled hex token), refetches HTML and extracts `<shreddit-post>` cards (`post-title`, `author`, `score`, `comment-count`, `permalink`) as compact listing blocks. If every fallback still yields a challenge stub, `web_fetch` returns `web_fetch: target blocked by anti-bot challenge (CAPTCHA/WAF); use web_search or another source`.
  5. **In-RAM Page Cache:** An 8-entry LRU (`OnceLock<Mutex<...>>`, TTL 300 s) stores parsed pages and computed chunk embeddings so a refined `web_fetch` for the same URL does not re-download or re-embed the page.

---

## 4. Target Repository & Release Roadmap

- **v0.1.0 (Current Milestone — Tier 1 MVP):** Single-binary Rust daemon (`tmcp`) supporting autonomous CLI mode, `--mcp-server` stdio bridge, `LoopGuard`, `>4.2KB` spill-to-disk protection, and async task queue.
- **v0.2.0 (Obscura Embedded):** Direct Rust crate integration for Zero-Copy web extraction and local SIMD/BM25 filtering.
- **v0.3.0 (Tier 2 Native Bridge):** Shared-memory `u32` token ring-buffer and C++ FFI hooks for Basalt / Strata with KV-cache & DeltaNet state rollback.

---

## 5. Defensive Disclosure: Zero-Text Execution & Inference State Rollback Variants

This section is a defensive publication of the architecture and its implementation variants. It is intended to establish prior art and to cover equivalent implementations across inference engines, accelerators, memory tiers, and numeric formats.

### 5.1. Control-Token Interception Before Text Serialization
Control tokens are intercepted as raw token IDs (`u16`, `u32`, or `u64`) directly at the output of the sampler/decoder, **before** detokenization into UTF-8 text, JSON, or any other serialized format. The intercepted IDs are transported to an external tool runtime through one or more of the following mechanisms:

- lock-free shared memory (`mmap`, POSIX `shm_open`, or equivalent shared ring buffers);
- PCIe, NVLink, or CXL DMA ring buffers between accelerator and host;
- a stable C ABI such as `libztmcp.so` (including FFI callbacks invoked from the inference loop).

The same interception point applies after speculative decoding verification commits valid tokens and before any detokenizer, HTTP server, or JSON layer observes the token stream.

### 5.2. Rollback to `pos_start` and Result-Only Prefill
When a control token requests a tool call, the engine records the pre-tool position `pos_start` and preserves the corresponding inference state. After the tool result is prepared and filtered, the engine:

1. rolls the inference state back to `pos_start`;
2. optionally discards intermediate tool-call tokens and rejected noise from the active context;
3. prefills only the tokenized tool-result payload, without recomputing the preceding context.

Variants include restoring a snapshot taken at `pos_start`, truncating a KV cache by sequence position, restoring recurrent/convolutional state snapshots, or combining these methods before a single prefill pass.

### 5.3. Applicability to Architectures, Quantization Formats, and Decoding Schemes
The disclosure applies to all model architectures and numeric formats, including:

- Transformer KV caches in FP32, FP16, BF16, FP8, INT8, Q8_0, Q4_0, and other quantized or block-scaled formats;
- recurrent and hybrid architectures, including SSM, Mamba, RWKV, Linear Attention, and Gated DeltaNet, with snapshot and restoration of `recurrent_state` and/or `conv_state` at `pos_start`;
- speculative decoding and multi-token prediction schemes, including MTP and draft-tree rollback, where unaccepted branches are discarded before state restoration.

### 5.4. Memory Placement and Checkpoint Paging
Checkpoints and state snapshots may reside at any memory or compute tier, and may be copied, paged, or offloaded between tiers:

- accelerator memory such as GPU VRAM/HBM (CUDA, ROCm, Vulkan, Metal);
- CPU RAM or pinned host memory (AVX2, AVX-512, NEON, AMX);
- NPU/TPU memory and other dedicated accelerators;
- hybrid offload or paging between CPU, GPU, and other memory tiers, including partial or compressed snapshots.

Any implementation that intercepts control tokens before text serialization, performs state rollback to a pre-tool checkpoint with result-only prefill, and/or snapshots recurrent or KV state across these architecture, quantization, decoding, and memory-placement variants is covered by this disclosure.


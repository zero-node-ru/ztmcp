# ztMCP — Token-Efficient Model Context Protocol

> **Status: Early Experimental PoC & Architecture RFC (`v0.1.0`)**  
> This repository presents a working Tier 1 Rust prototype and the full Tier 2 (Zero-Text / Token-Level) technical specification. Core daemon features and engine hooks are actively evolving — feedback, benchmarks, and PRs are welcome!


**75–97% token reduction for LLM agents & a Zero-Text (`u32` token-level) native bridge for local inference engines.**

Standard Model Context Protocol (MCP) dumps thousands of tokens of verbose JSON Schemas into the prompt on every turn and pollutes the context window with raw tool dumps. **ztMCP** replaces static JSON bloat with compact Rust-like signatures, lazy domain loading, built-in loop/overflow guards, and a roadmap to direct token-level IPC.

---

## Why ztMCP?

| Metric | Standard MCP (JSON Schema) | ztMCP Tier 1 (Signature Wire) | ztMCP Tier 2 (Zero-Text / Native) |
| :--- | :---: | :---: | :---: |
| **Static Prompt Overhead** | 3,000 – 15,000+ tokens | **~260 tokens** (-90%) | **~40 tokens** (4 category spoilers) |
| **Wire Format** | Verbose JSON objects | `<CMD>fn { arg: val }</CMD>` | Raw `u32` token IDs + `rkyv` shm |
| **Large Output Handling** | Dumps raw text into context | **Auto-spill >2 KB to disk** + preview | In-RAM SIMD + BM25 RRF filtering |
| **Context Pollution** | Permanent KV-cache bloat | Lazy `load_cat` / `load_skill` | **KV-cache & DeltaNet state rollback** |
| **Compatibility** | MCP clients only | **Any LLM API + MCP `stdio` bridge** | Local C++/Rust engines (Basalt / Strata) |

---

## Core Features (v0.1.0 MVP)

- **Dual-Mode Single Binary:**
  - **Autonomous CLI Agent (`tmcp "task"`):** Connects directly to Ollama or any OpenAI-compatible endpoint (`TMCP_API_URL`, `TMCP_MODEL`, `TMCP_API_KEY`).
  - **Universal MCP Bridge (`tmcp --mcp-server`):** Exposes a single lightweight `tmcp_exec` tool over standard MCP `stdio` transport for Cursor, Claude Desktop, and VS Code.
- **4-Layer `LoopGuard`:** Blocks exact duplicate calls, `A -> B -> A -> B` oscillations, and trips a circuit breaker after 3 consecutive errors.
- **`>2 KB` Context Overflow Guard:** Automatically spills large command outputs into `.tmcp_tmp/` and returns a concise head/tail preview so the agent never blows its context window.
- **Async Background Workers (`tokio`):** Non-blocking execution via `spawn_task` and `task_status`.

---

## Quick Start

```bash
# Build release binary
cargo build --release

# 1. Run as an autonomous agent with local Ollama
TMCP_MODEL="qwen2.5-coder:7b" ./target/release/tmcp "Inspect src/ and summarize the architecture"

# 2. Run as a lightweight stdio bridge for Cursor / Claude Desktop
./target/release/tmcp --mcp-server
```

---

## Architecture & Roadmap

- **[SPEC.md](SPEC.md)** — Full technical specification covering Tier 1 (Signature Wire & Rust Daemon) and Tier 2 (Zero-Text `u32` Ring-Buffer, KV-Cache & Gated DeltaNet State-Snapshot Rollback, and Zero-Copy `Obscura` DOM/RAG streaming).
- **[PLAN.md](PLAN.md)** — Modular crate layout and phased execution plan.
- **[TASKS.md](TASKS.md)** — Open milestones and contributor checklist (`v0.1.0` -> `v0.3.0`).

---

## Contributing

Contributions are welcome! Check **[TASKS.md](TASKS.md)** for open items across Tier 1 polish, `Obscura` embedded RAG (`v0.2.0`), and C++ FFI / shared-memory bindings (`v0.3.0`).

## License

MIT — see [LICENSE](LICENSE).

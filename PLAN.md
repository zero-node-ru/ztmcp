# ztMCP — Implementation Plan

## 1. Repository & Crate Layout (`zero-node-ru/ztmcp`)
We package `ztMCP` as a clean, idiomatic Rust binary + library workspace so developers can build and run Tier 1 immediately (`cargo build --release`), while keeping clean module boundaries for Tier 2 (Obscura & Basalt/Strata IPC).

```text
tmcp/
├── Cargo.toml
├── README.md              # Public showcase & benchmarks
├── SPEC.md                # Full Tier 1 + Tier 2 technical specification
├── PLAN.md                # Architecture & build roadmap
├── TASKS.md               # Actionable milestone checklist
└── src/
    ├── main.rs            # CLI entrypoint (autonomous agent vs --mcp-server)
    ├── protocol.rs        # <CMD>/<REP>/<DONE> parser & BIOS prompt generator
    ├── guard.rs           # LoopGuard (4-layer anti-loop) & >2KB spill-to-disk
    ├── worker.rs          # Tokio async task queue (spawn_task / task_status)
    └── tools/
        ├── mod.rs         # CoreCmd & lazy domain registry (db, web, git, sys)
        ├── fs.rs          # Line-numbered read_file, edit_file, search
        └── db.rs          # Safe pg_dump & read-only SQL inspection
```

## 2. Critical Fixes Needed in Existing Rust Draft (`notes.md`)
During code audit of the raw draft in `notes.md`, three small assembly issues were identified and must be fixed for v0.1.0 compilation:
1. **Prompt Tag Consistency:** Ensure the system prompt explicitly teaches `<CMD>...</CMD>`, `<REP>...</REP>`, and `<DONE>...</DONE>` tags matching the XML stream parser.
2. **Error Trait Bounds:** Replace generic `Box<dyn Error>` with `Box<dyn std::error::Error + Send + Sync>` across async `tokio` worker boundaries so multi-threaded task spawning compiles cleanly.
3. **Clean Separation of Concerns:** Split the monolithic draft `main.rs` into modular files (`protocol.rs`, `guard.rs`, `worker.rs`, `tools/`) so contributors can work on individual tools or Tier 2 hooks without merge conflicts.

## 3. Phased Execution Strategy
- **Phase A (v0.1.0 — Public MVP & Showcase):** Assemble clean compiling Rust code for Tier 1 (`tmcp` CLI + `--mcp-server` stdio bridge), write a high-impact `README.md` with token-savings math, and publish `zero-node-ru/ztmcp`.
- **Phase B (v0.2.0 — Obscura Embedded RAG):** Add `obscura` core crates (`browser`, `dom`, `net`, `js`) behind a Cargo feature flag (`--features web-rag`) with `tokio::sync::mpsc` streaming and local `bge-m3` SIMD/BM25 filtering.
- **Phase C (v0.3.0 — Tier 2 Zero-Text Bridge):** Implement `rkyv` zero-copy command structs and C++ FFI/shared-memory ring-buffer bindings for Basalt/Strata (`<|tool_open|>` / `<|tool_close|>` KV-cache & DeltaNet state rollback).

# ztMCP — Actionable Task Checklist

## Milestone 1: Tier 1 Core MVP (`v0.1.0` — Compiling Release & Public Showcase)
- [x] Finalize two-tier architecture specification (`SPEC.md`)
- [x] Define modular crate layout (`PLAN.md`)
- [x] Initialize `Cargo.toml` with lean dependencies (`tokio`, `serde`, `serde_json`, `reqwest`, `uuid`)
- [x] Fix prompt tag framing (`<CMD>`, `<REP>`, `<DONE>`) in `src/protocol.rs`
- [x] Fix `Send + Sync` error bounds across async worker tasks in `src/worker.rs`
- [x] Implement 4-layer `LoopGuard` & `>2KB` `.tmcp_tmp/` spill-to-disk guard in `src/guard.rs`
- [x] Wire dual entrypoint (`tmcp "prompt"` CLI agent + `tmcp --mcp-server` stdio bridge) in `src/main.rs`
- [x] Verify clean release build (`cargo build --release`)
- [x] Publish public repository `zero-node-ru/ztmcp` with benchmark-driven `README.md`

## Milestone 2: Embedded Headless Browser & Streaming RAG (`v0.2.0` — Obscura)
- [x] Strip `obscura-cli` and `obscura-cdp`; link `browser`, `dom`, `net`, `js` crates under `--features web-rag`
- [x] Implement Zero-Copy DOM arena text extractor streaming over `tokio::sync::mpsc`
- [ ] Add lazy-loaded `bge-m3` micro-batch embedder (ONNX / Candle)
- [x] Implement hybrid SIMD dot-product + BM25 RRF chunk filtering in RAM

## Milestone 3: Native Zero-Text / Token-Level Engine (`v0.3.0` — Basalt / Strata)
- [x] Add `zero-text` feature scaffold: control tokens `<|tool_open|>`, `<|tool_exec|>`, `<|tool_close|>` and spoilers `[WEB]`, `[FS]`, `[DB]`, `[SYS]`
- [x] Add pure-Rust lock-free `SharedRingBuffer` (`head`/`tail` atomics, MPMC, cache-line padded) for raw `u32` token streams
- [x] Add `KvRollbackPoint` + speculative-decoding interception state machine (pause/exec/rollback+inject) with unit tests
- [ ] Define `rkyv` zero-copy binary command schemas for `u32` token streams
- [ ] Implement lock-free Shared Memory Ring-Buffer (`mmap`) IPC daemon interface
- [ ] Add C++ inference hook (`<|tool_open|>`, `<|tool_exec|>`, `<|tool_close|>`) post-drafter verification
- [ ] Implement KV-cache truncation (`pos_start`) & Gated DeltaNet recurrent state-snapshot rollback

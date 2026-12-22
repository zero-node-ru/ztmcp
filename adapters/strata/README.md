# Strata Engine adapter

Reference Python bridge between `ztmcp`'s Zero-Text C ABI and the line protocol exposed by `strata --serve`. It is the integration used to validate native token-level tool calls and KV/recurrent-state rollback against Strata Engine.

The adapter is intentionally a **reference implementation**: it requires a Strata control checkout and its tokenizer, and it is not needed for the default `ztmcp` MCP/CLI modes.

## Files

| File | Purpose |
| :--- | :--- |
| [`ztmcp_bridge.py`](ztmcp_bridge.py) | `ctypes` mirror of `include/ztmcp_zero_text.h`, `ZtMcpBridge`, `StrataServeClient`, `StrataZeroTextSession`, and the in-process `Detokenizer.push` guard |
| [`test_ztmcp_bridge.py`](test_ztmcp_bridge.py) | Standalone test of the bridge against `libztmcp.so` with a mock `strata --serve` transport; uses the real `strata_tokenizer.Tokenizer` when available |
| [`live_e2e_qwen4.py`](live_e2e_qwen4.py) | Live end-to-end rollback/prefill test on Qwen4-35B-A3B through a Strata control server and its HTTP proxy |

## How the bridge works

`ztmcp_bridge.py` connects two boundaries:

1. **Rust Zero-Text harness (`libztmcp.so`)** — the C ABI in [`include/ztmcp_zero_text.h`](../../include/ztmcp_zero_text.h):
   - `SharedRingBuffer` of raw `u32` token IDs;
   - `ValidatedTokenSlice` checks against `vocab_size` and batch limits;
   - `zt_verified_token_batch_t` input from the sampler;
   - `RollbackAndPrefill` action carrying `truncate_to_pos`, a `Gated DeltaNet` state snapshot, and real fact token IDs.
2. **Strata `--serve` protocol** — a newline-delimited command stream:
   - `GEN <max_new> [key=value ...] <comma-separated token ids>`;
   - responses include `T <token_id>`, `RESUME <n>`, `REUSED <n>`, `DONE ...`, and `ERR ...`.

The Python layer mirrors the C structs, loads `libztmcp.so`, and exposes the token interception point that must run **strictly before** `Detokenizer.push(t)` in Strata's generation loop.

### Zero-Text cycle

For each verified model token, `StrataZeroTextSession.intercept_token(t)` returns `(forward_to_detokenizer, hook_actions)`:

1. **`<|tool_open|>`**
   - records `pos_start = len(prefix_ids)`;
   - calls `pin_checkpoint(pos_start)`, which issues `GEN ... pin=<pos_start> ckpt=1 ...`;
   - Strata saves and pins a `ConversationCheckpoint` at that position: KV cache plus the `Gated DeltaNet` recurrent state.

2. **`<|tool_exec|>`**
   - the Rust harness decodes the binary tool command and executes it (for example Obscura `WebFilterHtml` or a local FS command);
   - the clean facts are returned as UTF-8 text and encoded into **real model token IDs** with the configured tokenizer;
   - the Python bridge validates those IDs before they cross the FFI boundary.

3. **`<|tool_close|>`**
   - the harness emits `RollbackAndPrefill { truncate_to_pos, restored_state, fact_tokens_u32 }`;
   - the bridge sends the next prompt as `prefix[:pos_start] + fact_token_ids + tail` with `GEN ... ckpt=1 pin=<pos_start>`;
   - Strata restores the pinned checkpoint at `pos_start` (KV + Gated DeltaNet), reuses the existing prefix, and prefills only the new fact tokens;
   - the bridge checks that the engine's `RESUME` value equals `pos_start` (`strict_resume=True` by default). `RESUME` is the number of prompt tokens the engine already holds; a mismatch means the rollback did not hit the expected checkpoint.

The tool control tokens (`<|tool_open|>`, `<|tool_exec|>`, `<|tool_close|>`) are handled out of band and intercepted before detokenization, so raw markers never leak into the generated answer. No installed Strata file is modified: `install_detokenizer_guard()` monkeypatches `serve.server_parts.core.Detokenizer.push` in the current Python process only.

## Requirements

- A built `libztmcp.so`:
  ```bash
  cargo build --release --features "web-rag zero-text"
  ```
  The default lookup is `<repo>/target/release/libztmcp.so`; override it with `ZT_MCP_LIB`.
- A Strata control checkout with `tools/strata_tokenizer.py` (and, for the live test, `bin/strata`, `proxy.py`, a model pack/tokenizer, and a running GPU engine).
- Python 3.10+.

## Quick checks

```bash
# Syntax check only; no Strata or model files required.
python3 -m py_compile adapters/strata/*.py

# Bridge/unit test with the real Strata tokenizer when available.
STRATA_CONTROL_DIR=/path/to/strata-control \
  python3 adapters/strata/test_ztmcp_bridge.py

# Live GPU test (starts and cleans up Strata control, engine and proxy).
STRATA_CONTROL_DIR=/path/to/strata-control \
  python3 adapters/strata/live_e2e_qwen4.py
```

The standalone test uses the real tokenizer from `tools/strata_tokenizer.py` when a model tokenizer is found, otherwise a small byte-level dictionary. It runs the full `StrataZeroTextSession` cycle against an in-process mock of the `serve` protocol and verifies token validation, rollback position and the `Detokenizer.push` interception order.

## Environment variables

| Variable | Default | Effect |
| :--- | :--- | :--- |
| `ZT_MCP_LIB` | `<repo>/target/release/libztmcp.so` | Path to the Zero-Text cdylib |
| `STRATA_CONTROL_DIR` | adapter directory | Strata control checkout containing `tools/`, `bin/strata`, `proxy.py` |
| `STRATA_TOKENIZER_DIR` / `ZT_TOKENIZER_DIR` | Strata data pack directory | Explicit tokenizer directory |
| `STRATA_PROXY` | `<control-dir>/proxy.py` | FastAPI sliding-window proxy used by the live test |
| `ZT_LIVE_HOST` | `127.0.0.1` | Bind/connect host for the live test |
| `ZT_LIVE_PORT` | `8080` | Strata control HTTP port |
| `ZT_LIVE_PROXY_PORT` | `8081` | Proxy HTTP port |
| `ZT_ENGINE_SOCKET` | `/tmp/ztmcp_qwen4_engine.sock` | Raw `strata --serve` relay socket |
| `STRATA_ENGINE_LOG` | `~/.local/state/strata/launch/ud-q4_k_xl-16k.engine.log` | Engine log inspected by the live test |

## Limitations

- The bridge targets the Strata `GEN`/`RESUME` line protocol and its checkpoint hooks. It is not a generic OpenAI-compatible client; other engines should use the portable MCP/non-zero-text path or a separate adapter.
- The live script assumes an isolated Strata control copy with the engine relay hook available; it is a validation harness, not a production server.
- `prefill=1` is not required by this adapter. Rollback is performed through a normal `GEN` with `ckpt=1` and the pinned position.

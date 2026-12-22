#!/usr/bin/env python3
"""Standalone check of `ztmcp_bridge.py` against `libztmcp.so`.

Uses the real `Tokenizer` from `tools/strata_tokenizer.py` when a model
tokenizer (pack/GGUF/HF) is available; otherwise falls back to a small
byte-level test dictionary. Also runs the full `StrataZeroTextSession` cycle
against an in-process mock of the `strata --serve` protocol.
"""
from __future__ import annotations

import json
import os
import struct
import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONTROL_DIR = Path(os.environ.get("STRATA_CONTROL_DIR", ROOT)).expanduser()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CONTROL_DIR / "tools"))
sys.path.insert(0, str(ROOT / "tools"))

import strata_tokenizer as ST  # noqa: E402
import ztmcp_bridge as ZT  # noqa: E402

OP_LOCAL_TOOL = 3


def load_pack_tokenizer(tdir: Path) -> ST.Tokenizer:
    """Load a pack `tokenizer/` directory exactly like `serve/server.py` does."""
    vocab = json.loads((tdir / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for token, idx in vocab.items():
        tokens[idx] = token
    merges = (tdir / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((tdir / "token_type.json").read_text(encoding="utf-8"))
    cfg = json.loads((tdir / "tokenizer.json").read_text(encoding="utf-8"))
    return ST.Tokenizer(
        tokens,
        merges,
        types,
        cfg.get("pre") or "qwen35",
        cfg.get("special_ids") or None,
        normalizer=cfg.get("normalizer"),
    )


def _fallback_tokenizer() -> ST.Tokenizer:
    """Small byte-level dictionary (256 tokens, no merges)."""
    tokens = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
    return ST.Tokenizer(tokens, [], [1] * 256, "qwen35", None)


def load_real_tokenizer() -> tuple[ST.Tokenizer, str]:
    # 1. Explicit pack tokenizer directory.
    env_dir = os.environ.get("STRATA_TOKENIZER_DIR") or os.environ.get(
        "ZT_TOKENIZER_DIR"
    )
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir).expanduser())
    packs = Path.home() / ".local/share/strata/Strata-data/packs"
    if packs.is_dir():
        candidates.extend(sorted(packs.glob("*/tokenizer")))
    for tdir in candidates:
        if (tdir / "vocab.json").is_file():
            return load_pack_tokenizer(tdir), f"pack tokenizer: {tdir}"

    # 2. GGUF with embedded tokenizer metadata.
    gguf_candidates = []
    env_gguf = os.environ.get("STRATA_GGUF")
    if env_gguf:
        gguf_candidates.append(Path(env_gguf).expanduser())
    gguf_candidates.extend(sorted((ROOT / "data").glob("**/*.gguf")))
    strata_data = Path.home() / ".local/share/strata"
    if strata_data.is_dir():
        gguf_candidates.extend(sorted(strata_data.glob("**/*.gguf")))
    for gguf in gguf_candidates:
        try:
            return ST.Tokenizer.from_gguf(gguf), f"GGUF: {gguf}"
        except Exception:
            continue

    # 3. Hugging Face tokenizer.json (BPE format).
    hf_candidates = []
    env_hf = os.environ.get("STRATA_HF_TOKENIZER")
    if env_hf:
        hf_candidates.append(Path(env_hf).expanduser())
    if packs.is_dir():
        hf_candidates.extend(sorted(packs.glob("*/tokenizer/tokenizer.hf.json")))
    for hf in hf_candidates:
        try:
            return ST.Tokenizer.from_hf(hf), f"HF tokenizer: {hf}"
        except Exception:
            continue

    return _fallback_tokenizer(), "fallback test dictionary (256 tokens)"


def encode_binary_local_tool(category: int, command: str) -> bytes:
    """Encode `BinaryToolCommand::LocalTool` (magic ZTMC, v1, op=3)."""
    buf = bytearray(b"ZTMC")
    buf.append(1)
    buf.append(category)
    buf.append(OP_LOCAL_TOOL)
    payload = command.encode("utf-8")
    buf.extend(struct.pack("<I", len(payload)))
    buf.extend(payload)
    return bytes(buf)


class MockStrataServe:
    """In-process mock of the `strata --serve` line protocol.

    It models the subset the Zero-Text session uses: `GEN <max_new> [keys]
    <ids>`, `RESUME`, `T`, `DONE`, checkpoints created by `pin=N` (including
    GDN+KV rollback semantics represented by the stored token prefix) and
    `QUIT`. No model weights are loaded.
    """

    def __init__(self, *, generated_token: int = 7) -> None:
        self.commands: list[str] = []
        self.resume_history: list[int] = []
        self.checkpoints: dict[int, list[int]] = {}
        self.pinned: set[int] = set()
        self.live: list[int] = []
        self.live_ok = False
        self.generated_token = int(generated_token)
        self._out: deque[str] = deque()
        self.closed = False

    def send_line(self, line: str) -> None:
        if self.closed:
            raise EOFError("mock engine is closed")
        self.commands.append(line)
        self._handle(line)

    def read_line(self) -> str:
        if not self._out:
            raise EOFError("mock engine has no output")
        return self._out.popleft()

    def close(self) -> None:
        self.closed = True

    @staticmethod
    def parse_gen(line: str) -> tuple[int, dict[str, str], list[int]]:
        parts = line.split()
        if not parts or parts[0] != "GEN":
            raise ValueError(f"not a GEN line: {line!r}")
        max_new = int(parts[1])
        keys: dict[str, str] = {}
        idx = 2
        while idx < len(parts) and "=" in parts[idx]:
            key, value = parts[idx].split("=", 1)
            keys[key] = value
            idx += 1
        ids = [int(x) for x in parts[idx].split(",") if x] if idx < len(parts) else []
        return max_new, keys, ids

    def _emit(self, line: str) -> None:
        self._out.append(line)

    def _handle(self, line: str) -> None:
        if line == "QUIT":
            self.closed = True
            return
        if line == "STOP":
            return
        if not line.startswith("GEN "):
            self._emit(f"ERR expected GEN, got {line}")
            return
        max_new, keys, ids = self.parse_gen(line)
        n = len(ids)
        resume = 0
        if self.live_ok and 1 <= len(self.live) <= n - 1 and ids[: len(self.live)] == self.live:
            resume = len(self.live)
        for length, prefix in self.checkpoints.items():
            if 1 <= length <= n - 1 and length > resume and ids[:length] == prefix:
                resume = length
        self.resume_history.append(resume)
        self._emit(f"RESUME {resume}")

        pin = int(keys.get("pin", 0)) if "pin" in keys else 0
        if pin > 0 and pin < n - 1:
            if pin > resume or pin in self.checkpoints:
                self.checkpoints[pin] = list(ids[:pin])
                self.pinned.add(pin)

        # The engine keeps [0, n-1) in the session and generates max_new tokens.
        self.live = list(ids[: max(0, n - 1)]) + [self.generated_token] * max_new
        self.live_ok = True
        for _ in range(max_new):
            self._emit(f"T {self.generated_token}")
        self._emit(
            f"DONE {max_new} {n} 0.0 0.0 length 0 0 {resume} 0 0 0 0 0.0 {n - resume} "
            "0 chunk=0 experts_streamed=0"
        )


def main() -> int:
    tok, source = load_real_tokenizer()
    vocab_size = len(tok.tokens)
    print(f"[info] tokenizer source: {source}")
    print(f"[info] tokenizer vocab_size: {vocab_size}")
    print(f"[info] lib: {ZT.DEFAULT_LIB_PATH}")
    assert vocab_size >= 256, f"unexpected vocab_size {vocab_size}"

    prefix_text = "Agent> "
    prefix_ids = tok.encode(prefix_text, parse_special=False)
    assert prefix_ids and all(0 <= t < vocab_size for t in prefix_ids), prefix_ids
    assert tok.decode(prefix_ids) == prefix_text, tok.decode(prefix_ids)

    state = b"delta-net-layer-state-ztmcp-bridge"
    state_hash = ZT.fnv1a64(state)
    command = 'run_cmd { cmd: "printf ZT_BRIDGE_OK" }'
    command_tokens = list(encode_binary_local_tool(ZT.ZT_SPOILER_FS, command))
    noise_token = 0x0BAD if 0x0BAD < vocab_size else 0

    bridge = ZT.ZtMcpBridge()
    try:
        # --- ABI and vocab_size wiring ------------------------------------
        assert bridge.abi_version == ZT.ZTMCP_ZERO_TEXT_ABI_VERSION
        assert bridge.tool_open_id == 0x7A4D0001
        assert bridge.tool_exec_id == 0x7A4D0002
        assert bridge.tool_close_id == 0x7A4D0003
        assert bridge.spoiler_header(ZT.ZT_SPOILER_FS) == b"[FS]"
        assert bridge.set_vocab_size_from_tokenizer(tok) == vocab_size
        assert bridge.vocab_size == vocab_size
        bridge.set_tokenizer(tok)
        bridge.set_category(ZT.ZT_SPOILER_FS)
        print(f"[ok] ABI v{bridge.abi_version}, vocab_size={bridge.vocab_size}")

        # --- full batch through libztmcp.so -------------------------------
        tokens = (
            prefix_ids
            + [bridge.tool_open_id]
            + command_tokens
            + [bridge.tool_exec_id, noise_token, bridge.tool_close_id]
        )
        bridge.set_engine_state(0, state)
        count = bridge.process_batch(
            tokens,
            verified_pos_end=len(tokens),
            recurrent_state_hash=state_hash,
        )
        assert count == 1, f"expected 1 hook action, got {count}"
        assert len(bridge.last_actions) == 1
        action = bridge.last_actions[0]
        assert action.kind == ZT.ZT_HOOK_ACTION_ROLLBACK_AND_PREFILL, action.kind
        assert action.truncate_to_pos == len(prefix_ids), (
            action.truncate_to_pos,
            len(prefix_ids),
        )
        assert action.layer_states == state
        assert action.state_hash == state_hash
        assert action.fact_text() == "ZT_BRIDGE_OK", action.fact_text()
        assert action.fact_tokens != list(b"ZT_BRIDGE_OK"), action.fact_tokens
        assert all(0 <= t < vocab_size for t in action.fact_tokens)
        assert tok.decode(action.fact_tokens) == "ZT_BRIDGE_OK", tok.decode(action.fact_tokens)
        assert noise_token not in action.fact_tokens
        print(
            "[ok] batch callback: kind=ROLLBACK_AND_PREFILL, "
            f"truncate_to_pos={action.truncate_to_pos}, facts={action.fact_text()!r}, "
            f"fact_tokens={len(action.fact_tokens)} real IDs"
        )

        # --- vocab_size guard: token >= vocab_size is rejected ------------
        bridge.set_engine_state(0, state)
        bad = prefix_ids[:1] + [vocab_size, bridge.tool_open_id, bridge.tool_close_id]
        assert bridge.process_batch(bad) == 0
        assert bridge.last_actions == []
        print(f"[ok] guard rejects token id == vocab_size ({vocab_size})")

        # --- vocab_size guard: lowered ceiling set via FFI setter ---------
        bridge.set_vocab_size(64)
        assert bridge.vocab_size == 64
        bad_low = [bridge.tool_open_id, 64, bridge.tool_exec_id, bridge.tool_close_id]
        assert bridge.process_batch(bad_low) == 0
        assert bridge.last_actions == []
        print("[ok] guard rejects token 64 after set_vocab_size(64)")
        bridge.set_vocab_size_from_tokenizer(tok)

        # --- oversized batch guard ----------------------------------------
        oversized = [0] * (ZT.DEFAULT_MAX_BATCH_LEN + 1)
        assert bridge.process_batch(oversized) == 0
        assert bridge.last_actions == []
        print(f"[ok] guard rejects batch len {ZT.DEFAULT_MAX_BATCH_LEN + 1}")
    finally:
        bridge.close()

    # --- interception strictly before Detokenizer.push(t) -----------------
    from serve.server_parts.core import Detokenizer

    class TrackingDetokenizer(Detokenizer):
        def __init__(self, tokenizer):
            super().__init__(tokenizer)
            self.pushed = []

        def push(self, t: int) -> str:
            self.pushed.append(t)
            return super().push(t)

    bridge2 = ZT.ZtMcpBridge(tokenizer=tok)
    try:
        bridge2.set_category(ZT.ZT_SPOILER_FS)
        bridge2.set_engine_state(0, state)
        ZT.install_detokenizer_guard(bridge2, TrackingDetokenizer)
        detok = TrackingDetokenizer(tok)
        emitted = []
        bridge2.add_action_listener(emitted.append)

        pieces = []
        stream = (
            prefix_ids
            + [bridge2.tool_open_id]
            + command_tokens
            + [bridge2.tool_exec_id, noise_token, bridge2.tool_close_id]
        )
        for t in stream:
            pieces.append(detok.push(t))

        assert "".join(pieces) == prefix_text, "".join(pieces)
        assert detok.pushed == prefix_ids, (detok.pushed, prefix_ids)
        assert len(emitted) == 1
        act2 = emitted[0]
        assert act2.kind == ZT.ZT_HOOK_ACTION_ROLLBACK_AND_PREFILL
        assert act2.truncate_to_pos == len(prefix_ids)
        assert act2.layer_states == state
        assert act2.state_hash == state_hash
        assert act2.fact_text() == "ZT_BRIDGE_OK"
        assert act2.fact_tokens != list(b"ZT_BRIDGE_OK")
        assert tok.decode(act2.fact_tokens) == "ZT_BRIDGE_OK"
        print(
            "[ok] Detokenizer.push interception: only normal tokens pushed "
            f"({len(detok.pushed)}), callback facts={act2.fact_text()!r}"
        )
    finally:
        ZT.uninstall_detokenizer_guard(TrackingDetokenizer)
        bridge2.close()

    # --- full StrataZeroTextSession cycle with mock strata --serve --------
    mock = MockStrataServe(generated_token=7)
    session = ZT.StrataZeroTextSession(
        tok,
        transport=mock,
        state=state,
        category=ZT.ZT_SPOILER_FS,
        strict_resume=True,
    )
    try:
        ZT.install_detokenizer_guard(session, TrackingDetokenizer)
        detok = TrackingDetokenizer(tok)
        emitted = []
        session.bridge.add_action_listener(emitted.append)
        open_id = session.bridge.tool_open_id
        exec_id = session.bridge.tool_exec_id
        close_id = session.bridge.tool_close_id

        pieces = []
        for t in prefix_ids:
            pieces.append(detok.push(t))
        pieces.append(detok.push(open_id))
        assert session.pos_start == len(prefix_ids), session.pos_start
        # `<|tool_open|>` must have sent a pin checkpoint command at pos_start.
        pin_cmds = []
        for cmd in mock.commands:
            if cmd.startswith("GEN "):
                _mn, keys, _ids = MockStrataServe.parse_gen(cmd)
                if keys.get("pin") == str(len(prefix_ids)):
                    pin_cmds.append(cmd)
        assert pin_cmds, mock.commands
        assert mock.checkpoints.get(len(prefix_ids)) == prefix_ids, mock.checkpoints

        for t in command_tokens:
            pieces.append(detok.push(t))
        pieces.append(detok.push(exec_id))
        # Facts are encoded by the real tokenizer already on <|tool_exec|>.
        assert session.last_facts_text == "ZT_BRIDGE_OK", session.last_facts_text
        assert session.last_fact_tokens != list(b"ZT_BRIDGE_OK")
        assert tok.decode(session.last_fact_tokens) == "ZT_BRIDGE_OK"
        assert all(0 <= x < vocab_size for x in session.last_fact_tokens)
        print(
            "[ok] <|tool_exec|> facts encoded with real tokenizer: "
            f"{session.last_fact_tokens}"
        )

        # Garbage tail is discarded (not pushed, not mixed into facts).
        pieces.append(detok.push(noise_token))
        assert session.pos_start == len(prefix_ids)
        pieces.append(detok.push(close_id))

        assert "".join(pieces) == prefix_text, "".join(pieces)
        assert detok.pushed == prefix_ids, (detok.pushed, prefix_ids)
        assert len(emitted) == 1
        action3 = emitted[0]
        fact_ids = list(action3.fact_tokens)
        assert action3.kind == ZT.ZT_HOOK_ACTION_ROLLBACK_AND_PREFILL
        assert action3.truncate_to_pos == len(prefix_ids)
        assert action3.fact_text() == "ZT_BRIDGE_OK"
        assert fact_ids != list(b"ZT_BRIDGE_OK")
        assert fact_ids == session.last_fact_tokens
        assert tok.decode(fact_ids) == "ZT_BRIDGE_OK"
        assert noise_token not in fact_ids

        # Last GEN is the rollback+prefill at pos_start with real fact IDs.
        gen_cmds = [c for c in mock.commands if c.startswith("GEN ")]
        assert len(gen_cmds) >= 2, mock.commands
        max_new, keys, rollback_prompt = MockStrataServe.parse_gen(gen_cmds[-1])
        assert max_new == 1, max_new
        assert keys.get("pin") == str(len(prefix_ids)), keys
        assert keys.get("ckpt") == "1", keys
        assert rollback_prompt[: len(prefix_ids)] == prefix_ids, rollback_prompt[: len(prefix_ids)]
        assert rollback_prompt[len(prefix_ids) : len(prefix_ids) + len(fact_ids)] == fact_ids, (
            rollback_prompt,
            fact_ids,
        )
        assert mock.resume_history[-1] == len(prefix_ids), mock.resume_history
        assert session.last_prefill_result is not None
        assert session.last_prefill_result.resume == len(prefix_ids)
        assert session.prefix_ids == prefix_ids + fact_ids, session.prefix_ids
        assert session.last_facts_text == "ZT_BRIDGE_OK"
        print(
            "[ok] StrataZeroTextSession: pin checkpoint at "
            f"{len(prefix_ids)}, rollback RESUME={mock.resume_history[-1]}, "
            f"prefill real fact IDs ({len(fact_ids)}), Detokenizer.push only prefix"
        )
    finally:
        ZT.uninstall_detokenizer_guard(TrackingDetokenizer)
        session.close()

    print("OK: ztmcp_bridge tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

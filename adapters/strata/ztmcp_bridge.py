#!/usr/bin/env python3
"""Python ctypes bridge from Strata control to `libztmcp.so` (Zero-Text C ABI).

The bridge wraps the C ABI declared in `include/ztmcp_zero_text.h` and exposes
the token interception point that must run *strictly before*
`Detokenizer.push(t)` in `serve/server.py` (main generation loop, line 6764).

No installed Strata file is modified: `install_detokenizer_guard()` monkeypatches
`serve.server_parts.core.Detokenizer.push` in the current Python process only.

`StrataZeroTextSession` adds the full protocol cycle against a `strata --serve`
transport (or an in-process mock):
  * `<|tool_open|>`  - fix `pos_start`, command the engine to pin a checkpoint;
  * `<|tool_exec|>`  - run the command through `libztmcp.so`, encode the clean
                       facts with the real `strata_tokenizer.Tokenizer`;
  * `<|tool_close|>` - take `RollbackAndPrefill`, validate real `u32` IDs with
                       the Rust `ValidatedTokenSlice` ABI check, send the
                       rollback/prefill `GEN` starting at `pos_start`.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LIB_PATH = Path(
    os.environ.get("ZT_MCP_LIB")
    or os.path.expanduser(str(_REPO_ROOT / "target/release/libztmcp.so"))
)

ZTMCP_ZERO_TEXT_ABI_VERSION = 1
ZT_HOOK_ACTION_ROLLBACK_AND_PREFILL = 1
ZT_SPOILER_WEB = 0
ZT_SPOILER_FS = 1
ZT_SPOILER_DB = 2
ZT_SPOILER_SYS = 3

# `DEFAULT_MAX_BATCH_LEN` / `DEFAULT_VOCAB_SIZE` in src/zero_text/mod.rs.
DEFAULT_MAX_BATCH_LEN = 65_536
DEFAULT_VOCAB_SIZE = 256_000

TOOL_OPEN_ID = 0x7A4D0001
TOOL_EXEC_ID = 0x7A4D0002
TOOL_CLOSE_ID = 0x7A4D0003


class ZtByteSpan(ctypes.Structure):
    _fields_ = [
        ("ptr", ctypes.POINTER(ctypes.c_uint8)),
        ("len", ctypes.c_size_t),
    ]


class ZtU32Span(ctypes.Structure):
    _fields_ = [
        ("ptr", ctypes.POINTER(ctypes.c_uint32)),
        ("len", ctypes.c_size_t),
    ]


class ZtVerifiedTokenBatch(ctypes.Structure):
    """Mirror of `zt_verified_token_batch_t`."""

    _fields_ = [
        ("tokens", ctypes.POINTER(ctypes.c_uint32)),
        ("len", ctypes.c_size_t),
        ("verified_pos_end", ctypes.c_size_t),
        ("recurrent_state_hash", ctypes.c_uint64),
    ]


class ZtDeltaNetStateSnapshot(ctypes.Structure):
    """Mirror of `zt_delta_net_state_snapshot_t`."""

    _fields_ = [
        ("layer_states", ZtByteSpan),
        ("state_hash", ctypes.c_uint64),
    ]


class ZtBasaltHookAction(ctypes.Structure):
    """Mirror of `zt_basalt_hook_action_t`."""

    _fields_ = [
        ("kind", ctypes.c_uint32),
        ("truncate_to_pos", ctypes.c_size_t),
        ("restored_state", ZtDeltaNetStateSnapshot),
        ("fact_tokens_u32", ZtU32Span),
    ]


# `zt_hook_action_callback_t`
ZtHookActionCallback = ctypes.CFUNCTYPE(
    None, ctypes.POINTER(ZtBasaltHookAction), ctypes.c_void_p
)
# Alias matching the C spelling.
zt_hook_action_callback_t = ZtHookActionCallback


class ZtHookRegistration(ctypes.Structure):
    _fields_ = [
        ("callback", ZtHookActionCallback),
        ("user_data", ctypes.c_void_p),
    ]


@dataclass
class HookAction:
    """Python-owned copy of `ZtBasaltHookAction` (borrowed pointers copied).

    When a real tokenizer is configured, `fact_tokens` holds the real model
    token IDs produced from `last_facts_text`; `byte_fact_tokens` keeps the
    original byte-fallback IDs returned by the Rust harness.
    """

    kind: int
    truncate_to_pos: int
    layer_states: bytes
    state_hash: int
    fact_tokens: list[int]
    encoded_facts_text: str = ""
    byte_fact_tokens: list[int] = field(default_factory=list)

    @property
    def fact_bytes(self) -> bytes:
        source = self.byte_fact_tokens if self.byte_fact_tokens else self.fact_tokens
        return bytes(t for t in source if 0 <= int(t) <= 255)

    def fact_text(self, encoding: str = "utf-8", errors: str = "replace") -> str:
        if self.encoded_facts_text:
            return self.encoded_facts_text
        return self.fact_bytes.decode(encoding, errors=errors)


def fnv1a64(data: bytes) -> int:
    """FNV-1a 64-bit hash, matching `zero_text::hash_recurrent_state`."""
    value = 0xCBF29CE484222325
    for byte in data:
        value ^= byte
        value = (value * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return value


def _copy_hook_action(ptr: ctypes.POINTER(ZtBasaltHookAction)) -> HookAction:
    action = ptr.contents
    layer_span = action.restored_state.layer_states
    layer_states = (
        ctypes.string_at(layer_span.ptr, layer_span.len) if layer_span.len else b""
    )
    fact_span = action.fact_tokens_u32
    fact_tokens = (
        [int(x) for x in fact_span.ptr[: fact_span.len]] if fact_span.len else []
    )
    return HookAction(
        kind=int(action.kind),
        truncate_to_pos=int(action.truncate_to_pos),
        layer_states=layer_states,
        state_hash=int(action.restored_state.state_hash),
        fact_tokens=fact_tokens,
        byte_fact_tokens=list(fact_tokens),
    )


class ZtMcpBridge:
    """Safe wrapper around one `zt_zero_text_harness_t` handle."""

    def __init__(
        self,
        lib_path: Optional[os.PathLike | str] = None,
        *,
        vocab_size: Optional[int] = None,
        category: int = ZT_SPOILER_FS,
        tokenizer=None,
    ) -> None:
        self.lib_path = Path(lib_path or DEFAULT_LIB_PATH).expanduser()
        if not self.lib_path.is_file():
            raise FileNotFoundError(f"libztmcp.so not found: {self.lib_path}")
        self.lib = ctypes.CDLL(str(self.lib_path))
        self._bind()
        abi = int(self.lib.ztmcp_zero_text_abi_version())
        if abi != ZTMCP_ZERO_TEXT_ABI_VERSION:
            raise RuntimeError(
                f"libztmcp.so ABI version {abi} != expected {ZTMCP_ZERO_TEXT_ABI_VERSION}"
            )
        self.handle = self.lib.ztmcp_zero_text_harness_new()
        if not self.handle:
            raise RuntimeError("ztmcp_zero_text_harness_new returned NULL")
        self._lock = threading.RLock()
        self._closed = False
        self._phase = "idle"  # idle | tool_open | tool_exec
        self._vocab_size: Optional[int] = None
        self._tokenizer = None
        self._last_facts_text = ""
        self._last_fact_tokens: list[int] = []
        self._listeners: list[Callable[[HookAction], None]] = []
        self.actions: list[HookAction] = []
        self.last_actions: list[HookAction] = []
        self.tool_open_id = int(self.lib.ztmcp_zero_text_tool_open_id())
        self.tool_exec_id = int(self.lib.ztmcp_zero_text_tool_exec_id())
        self.tool_close_id = int(self.lib.ztmcp_zero_text_tool_close_id())
        if tokenizer is not None:
            self.set_tokenizer(tokenizer, set_vocab_size=True)
        elif vocab_size is not None:
            self.set_vocab_size(vocab_size)
        self.set_category(category)

    def _bind(self) -> None:
        lib = self.lib
        lib.ztmcp_zero_text_abi_version.argtypes = []
        lib.ztmcp_zero_text_abi_version.restype = ctypes.c_uint32
        lib.ztmcp_zero_text_tool_open_id.argtypes = []
        lib.ztmcp_zero_text_tool_open_id.restype = ctypes.c_uint32
        lib.ztmcp_zero_text_tool_exec_id.argtypes = []
        lib.ztmcp_zero_text_tool_exec_id.restype = ctypes.c_uint32
        lib.ztmcp_zero_text_tool_close_id.argtypes = []
        lib.ztmcp_zero_text_tool_close_id.restype = ctypes.c_uint32
        lib.ztmcp_zero_text_spoiler_header.argtypes = [ctypes.c_uint32]
        lib.ztmcp_zero_text_spoiler_header.restype = ctypes.c_char_p
        lib.ztmcp_zero_text_harness_new.argtypes = []
        lib.ztmcp_zero_text_harness_new.restype = ctypes.c_void_p
        lib.ztmcp_zero_text_harness_free.argtypes = [ctypes.c_void_p]
        lib.ztmcp_zero_text_harness_free.restype = None
        lib.ztmcp_zero_text_harness_set_engine_state.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
        ]
        lib.ztmcp_zero_text_harness_set_engine_state.restype = None
        lib.ztmcp_zero_text_harness_set_category.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        lib.ztmcp_zero_text_harness_set_category.restype = None
        lib.ztmcp_zero_text_harness_set_vocab_size.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        lib.ztmcp_zero_text_harness_set_vocab_size.restype = None
        lib.ztmcp_zero_text_harness_process_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ZtVerifiedTokenBatch),
            ZtHookActionCallback,
            ctypes.c_void_p,
        ]
        lib.ztmcp_zero_text_harness_process_batch.restype = ctypes.c_size_t
        lib.ztmcp_zero_text_invoke_hook_registration.argtypes = [
            ctypes.POINTER(ZtHookRegistration),
            ctypes.POINTER(ZtBasaltHookAction),
        ]
        lib.ztmcp_zero_text_invoke_hook_registration.restype = None

        # Additive ABI entries (present in rebuilt libztmcp.so; optional for
        # older libraries).
        self._fn_last_facts_text = None
        try:
            fn = lib.ztmcp_zero_text_harness_last_facts_text
        except AttributeError:
            fn = None
        if fn is not None:
            fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
            fn.restype = ctypes.POINTER(ctypes.c_uint8)
            self._fn_last_facts_text = fn

        self._fn_validate_tokens = None
        try:
            fn = lib.ztmcp_zero_text_validate_tokens
        except AttributeError:
            fn = None
        if fn is not None:
            fn.argtypes = [
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.c_size_t,
                ctypes.c_uint32,
                ctypes.c_size_t,
            ]
            fn.restype = ctypes.c_int32
            self._fn_validate_tokens = fn

    def _ensure_open(self) -> None:
        if self._closed or not self.handle:
            raise RuntimeError("ZtMcpBridge is closed")

    @property
    def abi_version(self) -> int:
        return int(self.lib.ztmcp_zero_text_abi_version())

    @property
    def vocab_size(self) -> Optional[int]:
        return self._vocab_size

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def last_fact_tokens(self) -> list[int]:
        return list(self._last_fact_tokens)

    def add_action_listener(self, listener: Callable[[HookAction], None]) -> None:
        self._listeners.append(listener)

    def spoiler_header(self, category: int) -> Optional[bytes]:
        return self.lib.ztmcp_zero_text_spoiler_header(int(category))

    def set_vocab_size(self, vocab_size: int) -> None:
        with self._lock:
            self._ensure_open()
            size = int(vocab_size)
            if size <= 0 or size > 0xFFFFFFFF:
                raise ValueError(f"invalid vocab_size: {vocab_size}")
            self.lib.ztmcp_zero_text_harness_set_vocab_size(self.handle, size)
            self._vocab_size = size

    def set_vocab_size_from_tokenizer(self, tokenizer) -> int:
        """Set the engine vocabulary ceiling from `strata_tokenizer.Tokenizer`."""
        size = len(tokenizer.tokens)
        self.set_vocab_size(size)
        return size

    def set_tokenizer(self, tokenizer, *, set_vocab_size: bool = True) -> None:
        """Attach the real model tokenizer used to encode `last_facts_text`."""
        with self._lock:
            self._ensure_open()
            self._tokenizer = tokenizer
            if set_vocab_size:
                self.set_vocab_size_from_tokenizer(tokenizer)

    def set_category(self, category: int) -> None:
        with self._lock:
            self._ensure_open()
            self.lib.ztmcp_zero_text_harness_set_category(self.handle, int(category))

    def set_engine_state(self, position: int, layer_states: bytes = b"") -> None:
        with self._lock:
            self._ensure_open()
            data = bytes(layer_states)
            if data:
                buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
                ptr = ctypes.cast(buf, ctypes.POINTER(ctypes.c_uint8))
                length = len(data)
            else:
                buf = None
                ptr = ctypes.POINTER(ctypes.c_uint8)()
                length = 0
            self.lib.ztmcp_zero_text_harness_set_engine_state(
                self.handle, int(position), ptr, length
            )
            del buf  # keep the buffer alive until the FFI call returned

    def last_facts_text(self) -> str:
        """Return the last facts text emitted by the Rust harness."""
        with self._lock:
            self._ensure_open()
            if self._fn_last_facts_text is None:
                return self._last_facts_text
            length = ctypes.c_size_t(0)
            ptr = self._fn_last_facts_text(self.handle, ctypes.byref(length))
            if not ptr or length.value == 0:
                return ""
            data = ctypes.string_at(ptr, length.value)
            return data.decode("utf-8", errors="replace")

    def validate_tokens(
        self,
        tokens: Iterable[int],
        *,
        vocab_size: Optional[int] = None,
        max_len: int = DEFAULT_MAX_BATCH_LEN,
    ) -> bool:
        """Validate IDs through the Rust `ValidatedTokenSlice` ABI check."""
        with self._lock:
            self._ensure_open()
            ids = [int(t) for t in tokens]
            vocab = int(
                vocab_size
                if vocab_size is not None
                else (self._vocab_size if self._vocab_size is not None else DEFAULT_VOCAB_SIZE)
            )
            if len(ids) > max_len:
                return False
            if self._fn_validate_tokens is None:
                return all(
                    0 <= t < vocab or t in (TOOL_OPEN_ID, TOOL_EXEC_ID, TOOL_CLOSE_ID)
                    for t in ids
                )
            if ids:
                arr = (ctypes.c_uint32 * len(ids))(*ids)
                ptr = ctypes.cast(arr, ctypes.POINTER(ctypes.c_uint32))
            else:
                arr = None
                ptr = ctypes.POINTER(ctypes.c_uint32)()
            rc = int(
                self._fn_validate_tokens(
                    ptr, len(ids), vocab, int(max_len)
                )
            )
            del arr
            return rc == 0

    def encode_facts_text(self, text: str) -> list[int]:
        """Encode facts text with the real tokenizer and validate the IDs."""
        with self._lock:
            self._ensure_open()
            if self._tokenizer is None:
                raise RuntimeError("no tokenizer configured for real fact encoding")
            ids = [int(t) for t in self._tokenizer.encode(text, parse_special=False)]
            vocab = int(
                self._vocab_size
                if self._vocab_size is not None
                else len(self._tokenizer.tokens)
            )
            if not self.validate_tokens(ids, vocab_size=vocab):
                raise ValueError(
                    f"encoded facts failed ValidatedTokenSlice (vocab_size={vocab}, len={len(ids)})"
                )
            for pos, tok in enumerate(ids):
                if tok < 0 or tok >= vocab:
                    raise ValueError(
                        f"fact token {tok} at position {pos} is outside vocabulary {vocab}"
                    )
            return ids

    def process_batch(
        self,
        tokens: Iterable[int],
        *,
        verified_pos_end: Optional[int] = None,
        recurrent_state_hash: int = 0,
    ) -> int:
        """Feed one verified token batch through `libztmcp.so`.

        Returns the number of hook actions emitted. Python copies of emitted
        actions are stored in `last_actions` and appended to `actions`. When a
        real tokenizer is attached, `last_facts_text` is encoded into real
        model token IDs and validated before being exposed / attached to hook
        actions.
        """
        with self._lock:
            self._ensure_open()
            ids = [int(t) for t in tokens]
            if ids:
                arr = (ctypes.c_uint32 * len(ids))(*ids)
                ptr = ctypes.cast(arr, ctypes.POINTER(ctypes.c_uint32))
            else:
                arr = None
                ptr = ctypes.POINTER(ctypes.c_uint32)()
            end = len(ids) if verified_pos_end is None else int(verified_pos_end)
            batch = ZtVerifiedTokenBatch(
                ptr,
                len(ids),
                end,
                int(recurrent_state_hash) & 0xFFFFFFFFFFFFFFFF,
            )
            captured: list[HookAction] = []

            def _on_action(action_ptr, _user_data) -> None:
                captured.append(_copy_hook_action(action_ptr))

            callback = ZtHookActionCallback(_on_action)
            count = int(
                self.lib.ztmcp_zero_text_harness_process_batch(
                    self.handle,
                    ctypes.byref(batch),
                    callback,
                    None,
                )
            )
            del arr, callback  # keep buffers alive across the FFI call

            if self._tokenizer is not None:
                text = self.last_facts_text()
                if text != self._last_facts_text or captured:
                    real_ids = self.encode_facts_text(text)
                    self._last_facts_text = text
                    self._last_fact_tokens = list(real_ids)
                    for action in captured:
                        action.encoded_facts_text = text
                        action.fact_tokens = list(real_ids)

            self.last_actions = captured
            if captured:
                self.actions.extend(captured)
                for listener in tuple(self._listeners):
                    for action in captured:
                        listener(action)
            return count

    def process_token(self, token: int) -> int:
        return self.process_batch([token], verified_pos_end=1)

    def intercept_token(self, token: int) -> tuple[bool, list[HookAction]]:
        """Intercept one token strictly before `Detokenizer.push(t)`.

        Returns `(forward_to_detokenizer, emitted_actions)`. Tokens belonging to
        a `<|tool_open|> ... <|tool_exec|> ... <|tool_close|>` block are consumed
        by the FFI harness and must NOT be passed to `Detokenizer.push`.
        """
        with self._lock:
            self._ensure_open()
            t = int(token)
            self.process_batch([t], verified_pos_end=1)
            actions = list(self.last_actions)
            if self._phase == "idle":
                if t == self.tool_open_id:
                    self._phase = "tool_open"
                    forward = False
                elif t in (self.tool_exec_id, self.tool_close_id):
                    forward = False
                else:
                    forward = True
            elif self._phase == "tool_open":
                if t == self.tool_exec_id:
                    self._phase = "tool_exec"
                elif t == self.tool_close_id:
                    self._phase = "idle"
                forward = False
            else:  # tool_exec
                if t == self.tool_close_id:
                    self._phase = "idle"
                forward = False
            return forward, actions

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self.handle:
                self.lib.ztmcp_zero_text_harness_free(self.handle)
                self.handle = None

    def __enter__(self) -> "ZtMcpBridge":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# `strata --serve` protocol client + full Zero-Text session
# ---------------------------------------------------------------------------

class StrataProtocolError(RuntimeError):
    """Raised when `strata --serve` reports ERR/FATAL or an invalid line."""


@dataclass
class GenerateResult:
    tokens: list[int]
    resume: int
    reused: int
    finish: str
    done_line: str
    prompt_len: int
    lines: list[str] = field(default_factory=list)


class _SubprocessTransport:
    def __init__(self, proc: subprocess.Popen) -> None:
        self.proc = proc

    def send_line(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def read_line(self) -> str:
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if line == "":
            raise EOFError("strata --serve closed stdout")
        return line.rstrip("\r\n")

    def close(self) -> None:
        try:
            self.send_line("QUIT")
        except Exception:
            pass
        if self.proc.stdin is not None:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
        try:
            self.proc.wait(timeout=10)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


class StrataServeClient:
    """Minimal line-protocol client for `strata --serve` (GEN + STOP/QUIT)."""

    def __init__(self, proc: Optional[subprocess.Popen] = None, *, transport=None) -> None:
        if transport is None:
            if proc is None:
                raise ValueError("StrataServeClient needs a proc or transport")
            transport = _SubprocessTransport(proc)
        self.transport = transport
        self.last_lines: list[str] = []

    @classmethod
    def spawn(
        cls,
        cmd: Sequence[str] | str,
        *,
        shell: bool = False,
        cwd: Optional[os.PathLike | str] = None,
        env: Optional[Mapping[str, str]] = None,
    ) -> "StrataServeClient":
        proc = subprocess.Popen(
            cmd,
            shell=shell,
            cwd=cwd,
            env=None if env is None else dict(env),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        return cls(proc=proc)

    def send_line(self, line: str) -> None:
        self.transport.send_line(line)

    def read_line(self) -> str:
        line = self.transport.read_line()
        self.last_lines.append(line)
        return line

    def close(self) -> None:
        close = getattr(self.transport, "close", None)
        if close is not None:
            close()

    @staticmethod
    def format_gen(
        ids: Sequence[int],
        max_new: int = 1,
        keys: Optional[Mapping[str, object]] = None,
    ) -> str:
        prompt = [int(t) for t in ids]
        if not prompt:
            raise ValueError("GEN requires a non-empty prompt")
        parts = [f"GEN {int(max_new)}"]
        for key, value in (keys or {}).items():
            if value is None or value is False:
                continue
            if value is True:
                value = 1
            parts.append(f"{key}={value}")
        parts.append(",".join(str(t) for t in prompt))
        return " ".join(parts)

    def generate(
        self,
        ids: Sequence[int],
        max_new: int = 1,
        *,
        keys: Optional[Mapping[str, object]] = None,
    ) -> GenerateResult:
        prompt = [int(t) for t in ids]
        line = self.format_gen(prompt, max_new, keys)
        self.send_line(line)
        lines: list[str] = []
        tokens: list[int] = []
        resume = 0
        reused = 0
        while True:
            raw = self.read_line()
            lines.append(raw)
            if raw.startswith("T "):
                tokens.append(int(raw[2:].strip()))
            elif raw.startswith("RESUME "):
                resume = int(raw.split()[1])
            elif raw.startswith("REUSED "):
                reused = int(raw.split()[1])
            elif raw.startswith("DONE"):
                fields = raw.split()
                finish = fields[5] if len(fields) > 5 else ""
                if len(fields) > 8:
                    try:
                        reused = int(fields[8])
                    except ValueError:
                        pass
                return GenerateResult(
                    tokens=tokens,
                    resume=resume,
                    reused=reused,
                    finish=finish,
                    done_line=raw,
                    prompt_len=len(prompt),
                    lines=lines,
                )
            elif raw.startswith("ERR"):
                raise StrataProtocolError(raw)
            elif raw.startswith("FATAL"):
                raise StrataProtocolError(raw)


class StrataZeroTextSession:
    """Full Zero-Text cycle over the `strata --serve` protocol.

    The session owns a `ZtMcpBridge` (with the real tokenizer attached) and a
    `StrataServeClient`. Feed verified model tokens through `intercept_token`
    strictly before `Detokenizer.push(t)`; the method returns
    `(forward_to_detokenizer, hook_actions)` just like `ZtMcpBridge`.
    """

    def __init__(
        self,
        tokenizer,
        *,
        transport=None,
        proc: Optional[subprocess.Popen] = None,
        cmd: Optional[Sequence[str] | str] = None,
        bridge: Optional[ZtMcpBridge] = None,
        lib_path: Optional[os.PathLike | str] = None,
        category: int = ZT_SPOILER_FS,
        state: bytes = b"",
        anchor_token: int = 0,
        strict_resume: bool = True,
        final_max_new: int = 1,
        rollback_suffix_ids: Optional[Sequence[int]] = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.vocab_size = len(tokenizer.tokens)
        if bridge is None:
            bridge = ZtMcpBridge(lib_path=lib_path, tokenizer=tokenizer, category=category)
        else:
            bridge.set_tokenizer(tokenizer, set_vocab_size=True)
            bridge.set_category(category)
        self.bridge = bridge
        self.bridge.set_engine_state(0, state)
        if transport is not None:
            self.client: Optional[StrataServeClient] = StrataServeClient(transport=transport)
        elif proc is not None:
            self.client = StrataServeClient(proc=proc)
        elif cmd is not None:
            self.client = StrataServeClient.spawn(cmd)
        else:
            self.client = None
        self.prefix_ids: list[int] = []
        self.position = 0
        self.pos_start: Optional[int] = None
        self.anchor_token = int(anchor_token)
        self.strict_resume = bool(strict_resume)
        self.final_max_new = int(final_max_new)
        self.rollback_suffix_ids = (
            None if rollback_suffix_ids is None else [int(t) for t in rollback_suffix_ids]
        )
        self.pinned_checkpoints: set[int] = set()
        self.last_pin_result: Optional[GenerateResult] = None
        self.last_prefill_result: Optional[GenerateResult] = None
        self.last_facts_text = ""
        self.last_fact_tokens: list[int] = []

    def _require_client(self) -> StrataServeClient:
        if self.client is None:
            raise RuntimeError("StrataZeroTextSession has no serve transport")
        return self.client

    def _validate_prompt_ids(self, ids: Sequence[int]) -> None:
        vocab = self.vocab_size
        for pos, tok in enumerate(ids):
            if tok < 0 or tok >= vocab:
                raise ValueError(
                    f"prompt token {tok} at position {pos} is outside vocabulary {vocab}"
                )
        if not self.bridge.validate_tokens(ids, vocab_size=vocab):
            raise ValueError("prompt tokens failed ValidatedTokenSlice validation")

    def pin_checkpoint(
        self,
        pos: int,
        prefix_ids: Optional[Sequence[int]] = None,
        *,
        suffix_ids: Optional[Sequence[int]] = None,
        max_new: int = 1,
    ) -> Optional[GenerateResult]:
        """Command the engine to save/pin a ConversationCheckpoint at `pos`.

        The engine protocol has no explicit checkpoint command: `GEN` with
        `pin=N` reads the prompt up to `N`, calls `checkpoint_at(N)` (GDN +
        KV snapshot) and pins it. `pin=N` requires `N < n - 1`, so at least two
        valid continuation tokens are appended to the prompt.
        """
        pos = int(pos)
        prefix = list(self.prefix_ids if prefix_ids is None else prefix_ids)
        if pos <= 0:
            return None
        if pos > len(prefix):
            raise ValueError(f"pin position {pos} exceeds prefix length {len(prefix)}")
        if pos in self.pinned_checkpoints:
            return None
        base = prefix[:pos]
        suffix = list(suffix_ids) if suffix_ids is not None else [0, 0]
        while len(suffix) < 2:
            suffix.append(0)
        prompt = base + suffix
        self._validate_prompt_ids(prompt)
        result = self._require_client().generate(
            prompt,
            max_new,
            keys={"pin": pos, "ckpt": 1},
        )
        self.pinned_checkpoints.add(pos)
        self.last_pin_result = result
        return result

    def rollback_and_prefill(
        self,
        pos_start: int,
        fact_tokens: Sequence[int],
        *,
        prefix_ids: Optional[Sequence[int]] = None,
        max_new: int = 1,
        anchor_token: Optional[int] = None,
        suffix_ids: Optional[Sequence[int]] = None,
        strict_resume: Optional[bool] = None,
    ) -> GenerateResult:
        """Roll the engine back to `pos_start` and prefill real fact tokens.

        The next `GEN` prompt is `prefix[:pos_start] + fact_tokens + tail`,
        where `tail` is `suffix_ids` when given, otherwise the single
        `anchor_token`. The engine restores the pinned `ConversationCheckpoint`
        at `pos_start` (KV + Gated DeltaNet), reads the new fact IDs and
        generates from there.
        """
        pos = int(pos_start)
        prefix = list(self.prefix_ids if prefix_ids is None else prefix_ids)
        if pos < 0 or pos > len(prefix):
            raise ValueError(f"rollback position {pos} outside prefix length {len(prefix)}")
        facts = [int(t) for t in fact_tokens]
        if not self.bridge.validate_tokens(facts, vocab_size=self.vocab_size):
            raise ValueError("fact tokens failed ValidatedTokenSlice validation")
        for i, tok in enumerate(facts):
            if tok < 0 or tok >= self.vocab_size:
                raise ValueError(
                    f"fact token {tok} at position {i} is outside vocabulary {self.vocab_size}"
                )
        anchor = self.anchor_token if anchor_token is None else int(anchor_token)
        if suffix_ids is not None:
            tail = [int(t) for t in suffix_ids]
        elif self.rollback_suffix_ids is not None:
            tail = list(self.rollback_suffix_ids)
        else:
            tail = [anchor]
        if not tail:
            tail = [anchor]
        prompt = prefix[:pos] + facts + tail
        if pos > 0 and len(prompt) <= pos + 1:
            prompt.append(anchor)
        self._validate_prompt_ids(prompt)
        keys: dict[str, object] = {"ckpt": 1}
        if pos > 0:
            keys["pin"] = pos
        result = self._require_client().generate(prompt, max_new, keys=keys)
        if (self.strict_resume if strict_resume is None else strict_resume) and result.resume != pos:
            raise StrataProtocolError(
                f"engine resumed at {result.resume}, expected rollback checkpoint {pos}"
            )
        self.prefix_ids = prefix[:pos] + facts
        self.position = len(self.prefix_ids)
        self.last_prefill_result = result
        return result

    def _handle_hook_action(self, action: HookAction) -> None:
        pos = int(action.truncate_to_pos)
        if self.pos_start is not None and pos != self.pos_start:
            raise StrataProtocolError(
                f"hook action truncate_to_pos={pos} != recorded pos_start={self.pos_start}"
            )
        facts = [int(t) for t in action.fact_tokens]
        self.rollback_and_prefill(
            pos,
            facts,
            prefix_ids=self.prefix_ids,
            max_new=self.final_max_new,
            suffix_ids=self.rollback_suffix_ids,
        )
        self.last_facts_text = action.fact_text()
        self.last_fact_tokens = list(facts)
        # Align the Rust harness position with the real (non-byte-fallback)
        # fact token count so a later `<|tool_open|>` snapshots the right pos.
        self.bridge.set_engine_state(len(self.prefix_ids), action.layer_states)
        self.pos_start = None

    def intercept_token(self, token: int) -> tuple[bool, list[HookAction]]:
        """Intercept one verified token before `Detokenizer.push(t)`."""
        t = int(token)
        phase_before = self.bridge.phase
        if phase_before == "idle" and t == self.bridge.tool_open_id:
            pos_start = len(self.prefix_ids)
            forward, actions = self.bridge.intercept_token(t)
            self.pos_start = pos_start
            self.pin_checkpoint(pos_start, self.prefix_ids)
            return forward, actions
        forward, actions = self.bridge.intercept_token(t)
        if phase_before == "idle" and forward:
            self.prefix_ids.append(t)
            self.position = len(self.prefix_ids)
        elif phase_before == "tool_open" and t == self.bridge.tool_exec_id:
            self.last_facts_text = self.bridge.last_facts_text()
            self.last_fact_tokens = self.bridge.last_fact_tokens
        if actions:
            for action in actions:
                self._handle_hook_action(action)
        return forward, actions

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
        self.bridge.close()

    def __enter__(self) -> "StrataZeroTextSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def install_detokenizer_guard(
    bridge,
    detokenizer_cls=None,
):
    """Patch `Detokenizer.push` to intercept tokens before the original push.

    `bridge` may be a `ZtMcpBridge` or a `StrataZeroTextSession` (anything with
    `intercept_token(t) -> (forward, actions)`). In `serve/server.py` the
    generation loop calls `piece = detok.push(t)` at line 6764. With this guard
    installed, every token first goes through `intercept_token(t)`; tokens
    inside a tool block are swallowed and the original `Detokenizer.push` is
    never called for them. Returns the original `push` function (also usable
    with `uninstall_detokenizer_guard`).
    """
    if detokenizer_cls is None:
        from serve.server_parts.core import Detokenizer as detokenizer_cls

    original_push = detokenizer_cls.push
    if getattr(original_push, "_ztmcp_guarded", False):
        raise RuntimeError("Detokenizer.push is already guarded by ztmcp_bridge")

    def guarded_push(self, t):
        forward, _actions = bridge.intercept_token(t)
        if not forward:
            return ""
        return original_push(self, t)

    guarded_push._ztmcp_guarded = True
    guarded_push._ztmcp_original = original_push
    detokenizer_cls.push = guarded_push
    return original_push


def uninstall_detokenizer_guard(detokenizer_cls=None) -> None:
    """Restore `Detokenizer.push` if `install_detokenizer_guard` was used."""
    if detokenizer_cls is None:
        from serve.server_parts.core import Detokenizer as detokenizer_cls
    current = detokenizer_cls.push
    if getattr(current, "_ztmcp_guarded", False):
        detokenizer_cls.push = current._ztmcp_original

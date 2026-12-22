#!/usr/bin/env python3
"""Live battle test of ztmcp Zero-Text rollback/prefill on Qwen4-35B-A3B.

Runs against an isolated Strata control checkout and a built ztmcp tree:
  * starts the native Strata control server on the configured host and port
    (default profile launch-ud-q4_k_xl-16k: Qwen4-35B-A3B, context 16384,
    --kv q4_0);
  * exposes the resident engine line protocol through a Unix socket patched
    into the isolated copy only (ZT_ENGINE_SOCKET);
  * runs the full Zero-Text cycle through libztmcp.so:
      prefill -> <|tool_open|> pin checkpoint (GDN+KV) -> <|tool_exec|>
      Obscura WebFilterHtml -> discard garbage tail -> <|tool_close|>
      rollback RESUME==pos_start + real Qwen token-ID facts -> live answer;
  * starts the FastAPI sliding-window proxy (STRATA_PROXY, default
    <control-dir>/proxy.py) on the configured proxy port and sends a compact
    ztmcp BIOS + <REP> request through the proxy to the control server;
  * guarantees cleanup of control server, engine child and proxy in finally.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HOME = Path.home()
HOST = os.environ.get("ZT_LIVE_HOST", "127.0.0.1")
CONTROL_DIR = Path(os.environ.get("STRATA_CONTROL_DIR", ROOT)).expanduser()
PROXY_PATH = Path(
    os.environ.get("STRATA_PROXY", CONTROL_DIR / "proxy.py")
).expanduser()
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(CONTROL_DIR / "tools"))
sys.path.insert(0, str(ROOT / "tools"))

import strata_tokenizer as ST  # noqa: E402
import ztmcp_bridge as ZT  # noqa: E402

PROFILE = os.environ.get("ZT_LIVE_PROFILE", "launch-ud-q4_k_xl-16k")
PORT = int(os.environ.get("ZT_LIVE_PORT", "8080"))
PROXY_PORT = int(os.environ.get("ZT_LIVE_PROXY_PORT", "8081"))
SOCKET_PATH = Path(os.environ.get("ZT_ENGINE_SOCKET", "/tmp/ztmcp_qwen4_engine.sock"))
SERVER_LOG = ROOT / "live_qwen4_server.log"
PROXY_LOG = ROOT / "live_qwen4_proxy.log"
RESULT_JSON = ROOT / "live_e2e_qwen4_result.json"
ENGINE_LOG = Path(
    os.environ.get(
        "STRATA_ENGINE_LOG",
        HOME / ".local/state/strata/launch/ud-q4_k_xl-16k.engine.log",
    )
).expanduser()

TARGET_TOKEN = "QWEN4_LIVE_OK"
NOISE_MARKERS = ("NOISE_", "IGNORE_SCRIPT_NOISE")

BIOS_PROMPT = r"""You are an autonomous agent powered by tMCP (Token-Efficient Model Context Protocol).
Instead of JSON schemas, invoke tools using compact Rust-like signatures inside <CMD>...</CMD> tags.

Core BIOS Commands (~260 tokens):
- read_file { path: String, start_line: usize, end_line: usize }
- edit_file { path: String, target: String, replacement: String }
- run_cmd { cmd: String }
- spawn_task { cmd: String } -> returns task_id for long jobs
- task_status { id: String } -> checks async task output
- load_cat { cat: String } -> loads domain tools: "db", "web", "git", "sys", "net", "fs", "mcp" (lazy)
- load_skill { name: String } -> loads multi-step workflow playbook

Protocol Rules:
1. Emit ONE tool call per turn wrapped strictly in <CMD>command { args }</CMD>.
2. Tool results return in <REP>...</REP>. Outputs >3.6KB are spilled to .tmcp_tmp/ with a preview.
3. When the task is completely finished, wrap your final answer in <DONE>summary</DONE>."""


def log(msg: str) -> None:
    print(msg, flush=True)


def load_qwen4_tokenizer() -> ST.Tokenizer:
    tdir = Path(
        os.path.expanduser(
            os.environ.get(
                "STRATA_TOKENIZER_DIR",
                str(
                    HOME
                    / ".local/share/strata/Strata-data/packs/qwen4-35b-a3b-ud-q4_k_xl/tokenizer"
                ),
            )
        )
    )
    vocab = json.loads((tdir / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for token, idx in vocab.items():
        tokens[idx] = token
    merges = (tdir / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((tdir / "token_type.json").read_text(encoding="utf-8"))
    cfg = json.loads((tdir / "tokenizer.json").read_text(encoding="utf-8"))
    tok = ST.Tokenizer(
        tokens,
        merges,
        types,
        cfg.get("pre") or "qwen35",
        cfg.get("special_ids") or None,
        normalizer=cfg.get("normalizer"),
    )
    log(f"[info] tokenizer: {tdir} (vocab_size={len(tok.tokens)})")
    return tok


def encode_web_filter_html_command(html: str, query: str) -> bytes:
    """BinaryToolCommand::WebFilterHtml (category Web=0, opcode 2)."""
    buf = bytearray(b"ZTMC")
    buf.append(1)  # version
    buf.append(ZT.ZT_SPOILER_WEB)
    buf.append(2)  # OP_WEB_FILTER_HTML
    for s in (html, query):
        raw = s.encode("utf-8")
        buf.extend(struct.pack("<I", len(raw)))
        buf.extend(raw)
    return bytes(buf)


def http_json(url: str, payload: dict | None = None, timeout: float = 120.0):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def wait_http_models(port: int, proc: subprocess.Popen, timeout: float = 900.0) -> dict:
    deadline = time.monotonic() + timeout
    last_err = None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"control server exited early with code {proc.returncode}; log:\n{tail(SERVER_LOG)}"
            )
        try:
            status, body = http_json(f"http://{HOST}:{port}/v1/models", timeout=3.0)
            if status == 200 and body.get("data"):
                return body
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        time.sleep(1.0)
    raise TimeoutError(f"server on {port} not ready: {last_err}; log:\n{tail(SERVER_LOG)}")


def wait_port(port: int, proc: subprocess.Popen, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"proxy exited early with code {proc.returncode}; log:\n{tail(PROXY_LOG)}")
        try:
            with socket.create_connection((HOST, port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.25)
    raise TimeoutError(f"proxy port {port} not ready; log:\n{tail(PROXY_LOG)}")


def tail(path: Path, n: int = 40) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except OSError:
        return "<no log>"


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex((HOST, port)) != 0


def kill_group(proc: subprocess.Popen | None, name: str, timeout: float = 20.0) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        log(f"[cleanup] {name}: returncode={proc.poll()}")
    except Exception as exc:  # noqa: BLE001
        log(f"[cleanup] {name}: error {exc}")


class UnixEngineTransport:
    """StrataServeClient transport over the isolated control Unix relay."""

    def __init__(self, path: Path, timeout: float = 600.0) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(timeout)
        self.sock.connect(str(path))
        self.rfile = self.sock.makefile("r", encoding="utf-8", errors="replace", newline="\n")
        self.wfile = self.sock.makefile("w", encoding="utf-8", newline="\n")

    def send_line(self, line: str) -> None:
        self.wfile.write(line + "\n")
        self.wfile.flush()

    def read_line(self) -> str:
        line = self.rfile.readline()
        if line == "":
            raise EOFError("engine relay closed stdout")
        return line.rstrip("\r\n")

    def close(self) -> None:
        for obj in (self.wfile, self.rfile, self.sock):
            try:
                obj.close()
            except Exception:
                pass


def build_prompt(tok: ST.Tokenizer):
    prefix_text = (
        "<|im_start|>system\n"
        "You are a concise assistant. Use only the provided tool facts to answer.<|im_end|>\n"
        "<|im_start|>user\n"
        "Tool output will follow. Question: What is the verification token and the checksum? "
        "Reply with one complete short sentence.\n"
        "Tool output: "
    )
    suffix_text = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    prefix_ids = tok.encode(prefix_text, parse_special=True)
    suffix_ids = tok.encode(suffix_text, parse_special=True)
    assert prefix_ids and suffix_ids
    assert all(0 <= t < len(tok.tokens) for t in prefix_ids + suffix_ids)
    return prefix_text, prefix_ids, suffix_text, suffix_ids


def run_test1(tok: ST.Tokenizer, state: bytes, facts_result: dict) -> dict:
    prefix_text, prefix_ids, suffix_text, suffix_ids = build_prompt(tok)
    log(f"[test1] prompt prefix tokens={len(prefix_ids)} suffix tokens={len(suffix_ids)}")
    log(f"[test1] prompt text: {prefix_text!r}")

    html = (
        "<html><head><title>Verification page</title>"
        "<script>var IGNORE_SCRIPT_NOISE = 'NOISE_SCRIPT_991';</script></head>"
        "<body><nav>NOISE_NAV_HOME NOISE_NAV_ABOUT</nav><header>NOISE_HEADER</header>"
        "<main><article><h1>Qwen4 Zero-Text live verification</h1>"
        "<p>The verification token is QWEN4_LIVE_OK.</p>"
        "<p>The checksum is 4242 and the status is green.</p>"
        "</article></main><footer>NOISE_FOOTER_COPYRIGHT</footer></body></html>"
    )
    query = "verification token QWEN4_LIVE_OK checksum status"
    command_bytes = encode_web_filter_html_command(html, query)
    command_ids = list(command_bytes)
    log(f"[test1] WebFilterHtml binary command bytes={len(command_bytes)}")

    transport = UnixEngineTransport(SOCKET_PATH)
    session = ZT.StrataZeroTextSession(
        tok,
        transport=transport,
        state=state,
        category=ZT.ZT_SPOILER_WEB,
        final_max_new=32,
        rollback_suffix_ids=suffix_ids,
        strict_resume=True,
    )
    record: dict = {
        "prefix_tokens": len(prefix_ids),
        "suffix_tokens": len(suffix_ids),
        "command_bytes": len(command_bytes),
    }
    try:
        # (a) prefill the short system+user prompt (normal tokens forwarded)
        forwarded = 0
        for t in prefix_ids:
            forward, actions = session.intercept_token(t)
            assert forward and not actions
            forwarded += 1
        assert session.prefix_ids == prefix_ids
        log(f"[test1] prefilled prefix tokens={forwarded}")

        # (b) <|tool_open|>: pin real ConversationCheckpoint at pos_start
        open_id = session.bridge.tool_open_id
        pos_start = len(prefix_ids)
        forward, actions = session.intercept_token(open_id)
        assert not forward and not actions
        assert session.pos_start == pos_start, (session.pos_start, pos_start)
        pin = session.last_pin_result
        assert pin is not None
        log(f"[test1] <|tool_open|> pos_start={pos_start} pin RESUME={pin.resume} lines={pin.lines[:6]}")
        record["pos_start"] = pos_start
        record["pin_resume"] = pin.resume
        record["pin_done"] = pin.done_line

        # (c) command tokens -> <|tool_exec|> runs Obscura WebFilterHtml in libztmcp.so
        for t in command_ids:
            forward, actions = session.intercept_token(t)
            assert not forward and not actions
        exec_id = session.bridge.tool_exec_id
        forward, actions = session.intercept_token(exec_id)
        assert not forward and not actions
        facts_text = session.last_facts_text
        fact_ids = list(session.last_fact_tokens)
        assert TARGET_TOKEN in facts_text, facts_text
        assert not any(m in facts_text for m in NOISE_MARKERS), facts_text
        assert fact_ids, "no real fact token IDs"
        assert all(0 <= t < len(tok.tokens) for t in fact_ids)
        assert tok.decode(fact_ids) == facts_text, (tok.decode(fact_ids), facts_text)
        log(f"[test1] <|tool_exec|> Obscura facts={facts_text!r}")
        log(f"[test1] real Qwen fact token IDs={fact_ids} (bytes={len(facts_text.encode())})")
        record["facts_text"] = facts_text
        record["fact_token_ids"] = fact_ids
        record["fact_tokens_count"] = len(fact_ids)

        # garbage tail after <|tool_exec|> must be discarded
        noise_ids = [t for t in tok.encode("GARBAGE_TAIL_NOISE_XYZ_991", parse_special=False)
                     if t not in set(fact_ids) and t not in prefix_ids and t not in suffix_ids]
        if not noise_ids:
            noise_ids = [next(i for i in range(1, len(tok.tokens)) if i not in set(fact_ids))]
        for t in noise_ids:
            forward, actions = session.intercept_token(t)
            assert not forward and not actions
        assert session.bridge.phase == "tool_exec"
        log(f"[test1] discarded garbage tail token IDs={noise_ids}")
        record["noise_token_ids"] = noise_ids

        # (d) <|tool_close|>: rollback RESUME==pos_start, prefill real facts, generate answer
        close_id = session.bridge.tool_close_id
        t0 = time.perf_counter()
        forward, actions = session.intercept_token(close_id)
        elapsed = time.perf_counter() - t0
        assert not forward
        assert len(actions) == 1, actions
        result = session.last_prefill_result
        assert result is not None
        assert result.resume == pos_start, (result.resume, pos_start)
        assert result.tokens, "model generated no tokens"
        answer = tok.decode(result.tokens)
        tok_s = len(result.tokens) / max(elapsed, 1e-9)
        log(f"[test1] <|tool_close|> RESUME={result.resume} expected={pos_start}")
        log(f"[test1] rollback+prefill+gen elapsed={elapsed:.3f}s generated={len(result.tokens)} tok ({tok_s:.2f} tok/s)")
        log(f"[test1] model answer={answer!r}")
        log(f"[test1] DONE line={result.done_line}")
        record.update(
            {
                "rollback_resume": result.resume,
                "generated_tokens": result.tokens,
                "generated_count": len(result.tokens),
                "answer": answer,
                "elapsed_s": elapsed,
                "tok_s": tok_s,
                "done_line": result.done_line,
                "result_lines": result.lines,
            }
        )
        assert TARGET_TOKEN in answer, f"answer lacks {TARGET_TOKEN}: {answer!r}"
        assert not any(m in answer for m in NOISE_MARKERS), answer
        assert not any(n in result.tokens for n in noise_ids), (noise_ids, result.tokens)
        facts_result["facts_text"] = facts_text
        facts_result["fact_token_ids"] = fact_ids
        return record
    finally:
        session.close()


def run_test2(tok: ST.Tokenizer, facts_text: str) -> dict:
    bios_tokens = tok.encode(BIOS_PROMPT, parse_special=False)
    rep_text = f"<REP>\n{facts_text}\n</REP>"
    log(f"[test2] ztmcp BIOS prompt tokens={len(bios_tokens)} (~260 expected)")
    payload = {
        "model": "qwen4-35b-a3b-ud-q4_k_xl",
        "messages": [
            {"role": "system", "content": BIOS_PROMPT},
            {
                "role": "user",
                "content": (
                    "ztmcp BIOS reference:\n"
                    + BIOS_PROMPT
                    + "\n\n"
                    + rep_text
                    + "\n\nUsing the <REP> facts, answer in one short sentence: "
                    "what is the verification token and the checksum?"
                ),
            },
        ],
        "max_tokens": 32,
        "temperature": 0.0,
        "reasoning_effort": "off",
    }
    t0 = time.perf_counter()
    status, body = http_json(
        f"http://{HOST}:{PROXY_PORT}/v1/chat/completions", payload, timeout=180.0
    )
    elapsed = time.perf_counter() - t0
    choice = body["choices"][0]
    message = choice.get("message", {})
    content = message.get("content", "")
    log(f"[test2] proxy HTTP {status} elapsed={elapsed:.2f}s finish={choice.get('finish_reason')}")
    log(f"[test2] proxy answer={content!r}")
    return {
        "bios_tokens": len(bios_tokens),
        "rep_text": rep_text,
        "http_status": status,
        "elapsed_s": elapsed,
        "content": content,
        "finish_reason": choice.get("finish_reason"),
        "usage": body.get("usage"),
        "proxy_log_tail": tail(PROXY_LOG, 20),
    }


def main() -> int:
    if not port_free(PORT):
        raise SystemExit(f"port {PORT} is already in use")
    if not port_free(PROXY_PORT):
        raise SystemExit(f"port {PROXY_PORT} is already in use")
    if not (CONTROL_DIR / "bin/strata").is_file():
        raise SystemExit(
            f"isolated control launcher not found: {CONTROL_DIR / 'bin/strata'}; "
            "set STRATA_CONTROL_DIR to a Strata control checkout"
        )

    tok = load_qwen4_tokenizer()
    state = b"qwen4-35b-a3b-ztmcp-live-state-36-gdn-layers"
    facts_result: dict = {}

    for log_path in (SERVER_LOG, PROXY_LOG, RESULT_JSON):
        try:
            log_path.unlink()
        except FileNotFoundError:
            pass

    env = dict(os.environ)
    env["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0"
    env["PYTHONUNBUFFERED"] = "1"
    env["ZT_ENGINE_SOCKET"] = str(SOCKET_PATH)

    server_log = SERVER_LOG.open("w", encoding="utf-8")
    proxy_log = PROXY_LOG.open("w", encoding="utf-8")
    server_proc = None
    proxy_proc = None
    report: dict = {"profile": PROFILE, "port": PORT, "proxy_port": PROXY_PORT}
    try:
        # --- start native isolated Strata on 8080 -------------------------
        cmd = [
            str(CONTROL_DIR / "bin/strata"),
            "serve",
            "--profile",
            PROFILE,
            "--host",
            HOST,
            "--port",
            str(PORT),
        ]
        log(f"[start] {' '.join(cmd)}")
        server_proc = subprocess.Popen(
            cmd,
            cwd=str(CONTROL_DIR),
            env=env,
            stdout=server_log,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        models = wait_http_models(PORT, server_proc)
        log(f"[start] /v1/models ready: {json.dumps(models, ensure_ascii=False)[:400]}")
        # Wait for the raw engine relay socket created after READY.
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if SOCKET_PATH.exists():
                try:
                    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                        s.settimeout(1.0)
                        s.connect(str(SOCKET_PATH))
                    break
                except OSError:
                    pass
            if server_proc.poll() is not None:
                raise RuntimeError(f"server exited; log:\n{tail(SERVER_LOG)}")
            time.sleep(0.25)
        else:
            raise TimeoutError(f"engine relay socket {SOCKET_PATH} not ready; log:\n{tail(SERVER_LOG)}")
        log(f"[start] engine relay socket ready: {SOCKET_PATH}")

        report["test1"] = run_test1(tok, state, facts_result)

        # --- start existing FastAPI proxy on 8081 -------------------------
        proxy_cmd = [sys.executable, str(PROXY_PATH)]
        log(f"[start] {' '.join(proxy_cmd)}")
        proxy_proc = subprocess.Popen(
            proxy_cmd,
            cwd=str(PROXY_PATH.parent),
            env=env,
            stdout=proxy_log,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        wait_port(PROXY_PORT, proxy_proc)
        log(f"[start] FastAPI proxy ready on {HOST}:{PROXY_PORT}")
        report["test2"] = run_test2(tok, facts_result["facts_text"])
        report["server_log_tail"] = tail(SERVER_LOG, 40)
        report["engine_log_tail"] = tail(ENGINE_LOG, 60)
        RESULT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"[ok] live Qwen4 Zero-Text test passed; result saved to {RESULT_JSON}")
        return 0
    finally:
        try:
            kill_group(proxy_proc, "FastAPI proxy 8081")
        except Exception:
            pass
        try:
            kill_group(server_proc, "Strata control/engine 8080", timeout=30.0)
        except Exception:
            pass
        try:
            SOCKET_PATH.unlink()
        except OSError:
            pass
        server_log.close()
        proxy_log.close()
        time.sleep(1.0)
        try:
            ps = subprocess.run(
                ["ps", "aux"], capture_output=True, text=True, timeout=10
            ).stdout
            leftovers = [
                line
                for line in ps.splitlines()
                if ("strata" in line or "uvicorn" in line or "8081" in line)
                and "grep" not in line
                and "live_e2e_qwen4.py" not in line
            ]
            log(f"[cleanup] leftover processes: {leftovers or 'none'}")
        except Exception as exc:  # noqa: BLE001
            log(f"[cleanup] ps check error: {exc}")
        try:
            rocm = subprocess.run(
                ["rocm-smi", "--showmeminfo", "vram"],
                capture_output=True,
                text=True,
                timeout=15,
            ).stdout
            log("[cleanup] rocm-smi:\n" + rocm.strip())
        except Exception as exc:  # noqa: BLE001
            log(f"[cleanup] rocm-smi error: {exc}")


if __name__ == "__main__":
    raise SystemExit(main())

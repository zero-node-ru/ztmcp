#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/ztmcp-bench.XXXXXX")"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

run_step() {
    local label="$1"
    shift
    echo
    echo "=== [bench] ${label} ==="
    "$@"
    echo "--- [ok] ${label}"
}

run_step "cargo test (default)" cargo test
run_step "cargo test (web-rag)" cargo test --features web-rag
run_step "cargo test (zero-text)" cargo test --features zero-text
run_step "cargo test (web-rag zero-text)" cargo test --features "web-rag zero-text"
run_step "cargo build --release (web-rag zero-text)" cargo build --release --features "web-rag zero-text"

BIN="$ROOT/target/release/ztmcp"
if [ ! -x "$BIN" ]; then
    echo "ERROR: release binary missing: $BIN" >&2
    exit 1
fi

echo
echo "=== [bench] MCP JSON-RPC stream: LoopGuard + >3600B spill ==="
python3 - "$BIN" "$TMP_DIR" <<'PY'
import json
import os
import subprocess
import sys

bin_path, tmp_dir = sys.argv[1], sys.argv[2]
big_file = os.path.join(tmp_dir, "big_input.txt")
with open(big_file, "w", encoding="utf-8") as f:
    for i in range(150):
        f.write(f"line {i:03d} ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 payload\n")

big_cmd = f'read_file {{ path: "{big_file}", start_line: 1, end_line: 150 }}'
requests = [
    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
    {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
     "params": {"name": "tmcp_exec", "arguments": {"cmd": big_cmd}}},
    # Exact duplicate: must be blocked by LoopGuard.
    {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
     "params": {"name": "tmcp_exec", "arguments": {"cmd": big_cmd}}},
    {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
     "params": {"name": "tmcp_exec", "arguments": {"cmd": 'load_cat { cat: "sys" }'}}},
    {"jsonrpc": "2.0", "id": 5, "method": "tools/call",
     "params": {"name": "tmcp_exec", "arguments": {"cmd": 'load_cat { cat: "net" }'}}},
]

payload = "\n".join(json.dumps(r) for r in requests) + "\n"
proc = subprocess.run(
    [bin_path, "--mcp-server"],
    input=payload,
    text=True,
    capture_output=True,
    cwd=tmp_dir,
    timeout=30,
    check=True,
)

responses = {}
for line in proc.stdout.splitlines():
    line = line.strip()
    if not line:
        continue
    obj = json.loads(line)
    responses[obj["id"]] = obj

assert responses[1]["result"]["serverInfo"]["name"] == "tmcp", "initialize failed"

def reply_text(req_id):
    return responses[req_id]["result"]["content"][0]["text"]

spill_reply = reply_text(2)
assert "Output spilled" in spill_reply, "expected >3600B spill preview"
assert ".tmcp_tmp" in spill_reply, "expected spill path in preview"
spill_dir = os.path.join(tmp_dir, ".tmcp_tmp")
assert os.path.isdir(spill_dir), "spill directory not created"
spill_files = [os.path.join(spill_dir, f) for f in os.listdir(spill_dir)]
assert spill_files, "no spill file written"
assert any(os.path.getsize(p) > 3600 for p in spill_files), "spill file is not >3600B"

dup_reply = reply_text(3)
assert "LoopGuard blocked exact duplicate call" in dup_reply, f"LoopGuard failed: {dup_reply}"

sys_reply = reply_text(4)
assert "SYS:" in sys_reply, f"load_cat sys failed: {sys_reply}"

net_reply = reply_text(5)
assert "NET:" in net_reply, f"load_cat net failed: {net_reply}"

print("MCP JSON-RPC OK: initialize, >3600B spill, LoopGuard duplicate block, load_cat sys/net")
PY
echo "--- [ok] MCP JSON-RPC stream"

echo
echo "=== ALL BENCHMARKS PASSED (100%) ==="

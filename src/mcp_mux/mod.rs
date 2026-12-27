//! Lazy stdio MCP multiplexer (Tier 1, all feature profiles).
//!
//! Reads a JSON config with external MCP servers, spawns them on demand,
//! compresses their JSON schemas into compact signatures, and filters large
//! tool responses in RAM with the shared BM25 index.

use crate::bm25::Bm25Index;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock};

const FILTER_THRESHOLD_BYTES: usize = 1500;
const FILTER_MAX_BYTES: usize = 2800;
const FILTER_CHUNK_CHARS: usize = 600;
const FILTER_CHUNK_OVERLAP_CHARS: usize = 120;
const FILTER_TOP_K: usize = 5;

#[derive(Debug, Clone)]
struct ServerConfig {
    command: String,
    args: Vec<String>,
    env: Vec<(String, String)>,
}

#[derive(Debug, Clone)]
struct McpConfig {
    servers: BTreeMap<String, ServerConfig>,
}

#[derive(Debug, Clone)]
struct Tool {
    name: String,
    description: String,
    input_schema: Value,
}

struct McpProcess {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl McpProcess {
    fn send(&mut self, message: &Value) -> Result<(), String> {
        let line =
            serde_json::to_string(message).map_err(|e| format!("JSON encode error: {}", e))?;
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|_| self.stdin.write_all(b"\n"))
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("MCP stdio write failed: {}", e))
    }

    fn notify(&mut self, method: &str, params: Value) -> Result<(), String> {
        let msg = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        self.send(&msg)
    }

    fn request(&mut self, method: &str, params: Value) -> Result<Value, String> {
        let id = self.next_id;
        self.next_id += 1;
        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        self.send(&msg)?;

        loop {
            let mut line = String::new();
            let read = self
                .stdout
                .read_line(&mut line)
                .map_err(|e| format!("MCP stdio read failed: {}", e))?;
            if read == 0 {
                return Err(format!("MCP server closed stdout during '{}'", method));
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let response: Value = match serde_json::from_str(trimmed) {
                Ok(v) => v,
                Err(_) => continue,
            };
            if response.get("id").and_then(Value::as_u64) != Some(id) {
                continue;
            }
            if let Some(error) = response.get("error") {
                return Err(format!("MCP '{}' error: {}", method, error));
            }
            return Ok(response.get("result").cloned().unwrap_or(Value::Null));
        }
    }

    fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }
}

impl Drop for McpProcess {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Default)]
struct ServerState {
    process: Option<McpProcess>,
    tools: Option<Vec<Tool>>,
}

impl ServerState {
    fn is_alive(&mut self) -> bool {
        self.process
            .as_mut()
            .map(|process| process.is_alive())
            .unwrap_or(false)
    }
}

#[derive(Default)]
struct MuxPool {
    // One per-server lock: a slow external MCP request must not hold the
    // global registry lock and block tools targeting other servers.
    servers: BTreeMap<String, Arc<Mutex<ServerState>>>,
}

fn mux_pool() -> &'static Mutex<MuxPool> {
    static POOL: OnceLock<Mutex<MuxPool>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(MuxPool::default()))
}

fn server_slot(name: &str) -> Arc<Mutex<ServerState>> {
    let mut pool = mux_pool()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    Arc::clone(
        pool.servers
            .entry(name.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(ServerState::default()))),
    )
}

fn config_path() -> PathBuf {
    env::var("ZTMCP_MCP_CONFIG")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(".tmcp_tmp/mcp_servers.json"))
}

fn missing_config_message(path: &Path) -> String {
    format!(
        "MCP config not found at {}.\nCreate it with JSON like:\n{{\"mcpServers\":{{\"filesystem\":{{\"command\":\"npx\",\"args\":[\"-y\",\"@modelcontextprotocol/server-filesystem\",\".\"],\"env\":{{}}}}}}}}\nor set ZTMCP_MCP_CONFIG to another config path.",
        path.display()
    )
}

fn load_config() -> Result<McpConfig, String> {
    let path = config_path();
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            return Err(missing_config_message(&path));
        }
        Err(err) => {
            return Err(format!(
                "Failed to read MCP config {}: {}",
                path.display(),
                err
            ));
        }
    };
    let root: Value = serde_json::from_str(&text)
        .map_err(|e| format!("Invalid JSON in MCP config {}: {}", path.display(), e))?;
    let servers_value = root
        .get("mcpServers")
        .or_else(|| root.get("mcp"))
        .ok_or_else(|| {
            format!(
                "MCP config {} must contain an 'mcpServers' (or 'mcp') object.",
                path.display()
            )
        })?;
    let servers_obj = servers_value.as_object().ok_or_else(|| {
        format!(
            "MCP config {}: 'mcpServers'/'mcp' must be a JSON object.",
            path.display()
        )
    })?;
    let mut servers = BTreeMap::new();
    for (name, value) in servers_obj {
        if value.get("enabled").and_then(Value::as_bool) == Some(false) {
            continue;
        }
        servers.insert(name.clone(), parse_server_config(name, value)?);
    }
    Ok(McpConfig { servers })
}

fn parse_server_config(name: &str, value: &Value) -> Result<ServerConfig, String> {
    let (command, mut args) = match value.get("command") {
        Some(Value::String(command)) => (command.clone(), Vec::new()),
        Some(Value::Array(parts)) => {
            let mut iter = parts
                .iter()
                .filter_map(|part| part.as_str().map(ToString::to_string));
            let command = iter
                .next()
                .ok_or_else(|| format!("MCP server '{}': command array is empty", name))?;
            (command, iter.collect())
        }
        _ => {
            return Err(format!(
                "MCP server '{}': missing string command (or command array)",
                name
            ));
        }
    };
    if let Some(extra_args) = value.get("args").and_then(Value::as_array) {
        args.extend(
            extra_args
                .iter()
                .filter_map(|arg| arg.as_str().map(ToString::to_string)),
        );
    }
    let mut env_pairs = Vec::new();
    if let Some(env_obj) = value
        .get("env")
        .or_else(|| value.get("environment"))
        .and_then(Value::as_object)
    {
        for (key, val) in env_obj {
            if let Some(val_str) = val.as_str() {
                env_pairs.push((key.clone(), val_str.to_string()));
            }
        }
    }
    Ok(ServerConfig {
        command,
        args,
        env: env_pairs,
    })
}

fn unknown_server_error(server: &str, config: &McpConfig) -> String {
    let names: Vec<&str> = config.servers.keys().map(String::as_str).collect();
    format!(
        "Unknown MCP server '{}'. Available: {}",
        server,
        if names.is_empty() {
            "none".to_string()
        } else {
            names.join(", ")
        }
    )
}

fn spawn_server(
    name: &str,
    config: &ServerConfig,
) -> Result<(McpProcess, Vec<Tool>), String> {
    let mut command = Command::new(&config.command);
    command
        .args(&config.args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    for (key, value) in &config.env {
        command.env(key, value);
    }
    let mut child = command.spawn().map_err(|e| {
        format!(
            "Failed to spawn MCP server '{}' ({}): {}",
            name, config.command, e
        )
    })?;
    let stdin = child
        .stdin
        .take()
        .ok_or_else(|| format!("MCP server '{}': failed to capture stdin", name))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| format!("MCP server '{}': failed to capture stdout", name))?;
    let mut process = McpProcess {
        child,
        stdin,
        stdout: BufReader::new(stdout),
        next_id: 1,
    };
    process.request(
        "initialize",
        json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": { "name": "ztmcp", "version": "0.1.0" }
        }),
    )?;
    process.notify("notifications/initialized", json!({}))?;
    let listed = process.request("tools/list", json!({}))?;
    let tools = parse_tools(&listed)?;
    Ok((process, tools))
}

fn parse_tools(result: &Value) -> Result<Vec<Tool>, String> {
    let items = result
        .get("tools")
        .and_then(Value::as_array)
        .ok_or_else(|| "MCP tools/list response missing 'tools' array".to_string())?;
    let mut tools = Vec::new();
    for item in items {
        let name = match item.get("name").and_then(Value::as_str) {
            Some(name) if !name.is_empty() => name.to_string(),
            _ => continue,
        };
        let description = item
            .get("description")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let input_schema = item
            .get("inputSchema")
            .cloned()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        tools.push(Tool {
            name,
            description,
            input_schema,
        });
    }
    Ok(tools)
}

fn ensure_server<'a>(
    state: &'a mut ServerState,
    name: &str,
    config: &ServerConfig,
) -> Result<&'a [Tool], String> {
    let needs_spawn = !state.is_alive() || state.tools.is_none();
    if needs_spawn {
        state.process = None;
        state.tools = None;
        let (process, tools) = spawn_server(name, config)?;
        state.process = Some(process);
        state.tools = Some(tools);
    }
    Ok(state.tools.as_deref().unwrap_or(&[]))
}

fn compress_description(description: &str) -> String {
    let collapsed = description.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return String::new();
    }
    let first_sentence = match collapsed.find(|c| c == '.' || c == '!' || c == '?') {
        Some(idx) => &collapsed[..=idx],
        None => collapsed.as_str(),
    };
    first_sentence.chars().take(80).collect()
}

fn schema_type(schema: &Value) -> String {
    match schema.get("type") {
        Some(Value::String(kind)) => kind.clone(),
        Some(Value::Array(kinds)) => {
            let joined = kinds
                .iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join("|");
            if joined.is_empty() {
                "any".to_string()
            } else {
                joined
            }
        }
        _ => "any".to_string(),
    }
}

fn compress_tool_schema(tool: &Tool) -> String {
    let properties = tool
        .input_schema
        .get("properties")
        .and_then(Value::as_object);
    let required: HashSet<&str> = tool
        .input_schema
        .get("required")
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let mut args = Vec::new();
    if let Some(props) = properties {
        for (name, schema) in props {
            let optional = if required.contains(name.as_str()) {
                ""
            } else {
                "?"
            };
            args.push(format!("{}{}: {}", name, optional, schema_type(schema)));
        }
    }
    let arg_list = if args.is_empty() {
        "{}".to_string()
    } else {
        format!("{{ {} }}", args.join(", "))
    };
    let summary = compress_description(&tool.description);
    if summary.is_empty() {
        format!("- {} {}", tool.name, arg_list)
    } else {
        format!("- {} {} — {}", tool.name, arg_list, summary)
    }
}

/// List configured MCP servers (without spawning them).
pub fn list_mcp_servers() -> Result<String, String> {
    let config = load_config()?;
    if config.servers.is_empty() {
        return Ok("No MCP servers configured.".to_string());
    }
    let mut out = String::from("MCP servers (lazy stdio):\n");
    for (name, server) in &config.servers {
        let mut command = server.command.clone();
        for arg in &server.args {
            command.push(' ');
            command.push_str(arg);
        }
        out.push_str(&format!("- {}: {}\n", name, command));
    }
    Ok(out.trim_end().to_string())
}

/// Spawn (lazily) a server if needed and return compressed tool signatures.
pub fn describe_mcp_server(server: &str) -> Result<String, String> {
    let config = load_config()?;
    let server_config = config
        .servers
        .get(server)
        .cloned()
        .ok_or_else(|| unknown_server_error(server, &config))?;
    let slot = server_slot(server);
    let mut state = slot
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let tools = ensure_server(&mut state, server, &server_config)?.to_vec();
    drop(state);
    let mut out = format!("MCP server {} ({} tools):\n", server, tools.len());
    for tool in &tools {
        out.push_str(&compress_tool_schema(tool));
        out.push('\n');
    }
    Ok(out.trim_end().to_string())
}

fn extract_text_content(result: &Value) -> String {
    let mut parts = Vec::new();
    if let Some(items) = result.get("content").and_then(Value::as_array) {
        for item in items {
            if let Some(text) = item.get("text").and_then(Value::as_str) {
                parts.push(text.to_string());
            }
        }
    }
    if parts.is_empty() {
        if let Some(text) = result.as_str() {
            text.to_string()
        } else {
            serde_json::to_string(result).unwrap_or_default()
        }
    } else {
        parts.join("\n")
    }
}

fn chunk_text(text: &str, chunk_chars: usize, overlap_chars: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.is_empty() {
        return Vec::new();
    }
    let step = chunk_chars.saturating_sub(overlap_chars).max(1);
    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < chars.len() {
        let end = (start + chunk_chars).min(chars.len());
        chunks.push(chars[start..end].iter().collect());
        if end == chars.len() {
            break;
        }
        start += step;
    }
    chunks
}

fn floor_char_boundary(text: &str, mut idx: usize) -> usize {
    if idx >= text.len() {
        return text.len();
    }
    while idx > 0 && !text.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn filtered_header(server: &str, tool: &str, from_bytes: usize, to_bytes: usize) -> String {
    format!(
        "mcp_call {}.{} (filtered from {}B -> {}B):\n",
        server, tool, from_bytes, to_bytes
    )
}

fn assemble_filtered_output(
    server: &str,
    tool: &str,
    raw_len: usize,
    selections: &[String],
) -> String {
    let reserved_header = filtered_header(server, tool, raw_len, FILTER_MAX_BYTES).len();
    let body_limit = FILTER_MAX_BYTES.saturating_sub(reserved_header);
    let mut body = String::new();
    for selection in selections.iter().take(FILTER_TOP_K) {
        let trimmed = selection.trim();
        if trimmed.is_empty() {
            continue;
        }
        let separator = if body.is_empty() { "" } else { "\n\n" };
        if body.len() + separator.len() + trimmed.len() <= body_limit {
            body.push_str(separator);
            body.push_str(trimmed);
        } else {
            let avail = body_limit.saturating_sub(body.len() + separator.len());
            if avail > 0 {
                let cut = floor_char_boundary(trimmed, avail);
                if cut > 0 {
                    body.push_str(separator);
                    body.push_str(&trimmed[..cut]);
                }
            }
            break;
        }
    }
    if body.is_empty() {
        if let Some(first) = selections.first() {
            let trimmed = first.trim();
            let cut = floor_char_boundary(trimmed, body_limit);
            body.push_str(&trimmed[..cut]);
        }
    }
    let mut total = filtered_header(server, tool, raw_len, FILTER_MAX_BYTES).len() + body.len();
    for _ in 0..2 {
        let candidate = filtered_header(server, tool, raw_len, total).len() + body.len();
        if candidate == total {
            break;
        }
        total = candidate;
    }
    let header = filtered_header(server, tool, raw_len, total);
    format!("{}{}", header, body)
}

fn filter_large_response(server: &str, tool: &str, raw: &str, query: &str) -> String {
    let chunks = chunk_text(raw, FILTER_CHUNK_CHARS, FILTER_CHUNK_OVERLAP_CHARS);
    let index = Bm25Index::new(&chunks);
    let ranked = index.search(query);
    let selected: Vec<String> = if ranked.is_empty() {
        chunks.into_iter().take(1).collect()
    } else {
        ranked
            .into_iter()
            .take(FILTER_TOP_K)
            .filter_map(|(idx, _)| chunks.get(idx).cloned())
            .collect()
    };
    assemble_filtered_output(server, tool, raw.len(), &selected)
}

/// Call an external MCP tool, optionally filtering a large response in RAM.
pub fn call_mcp_tool(
    server: &str,
    tool: &str,
    args_json: &str,
    filter: Option<&str>,
) -> Result<String, String> {
    let arguments: Value = if args_json.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str(args_json)
            .map_err(|e| format!("Invalid MCP tool arguments JSON: {}", e))?
    };
    if !arguments.is_object() {
        return Err("MCP tool arguments must be a JSON object".to_string());
    }

    let config = load_config()?;
    let server_config = config
        .servers
        .get(server)
        .cloned()
        .ok_or_else(|| unknown_server_error(server, &config))?;
    let params = json!({
        "name": tool,
        "arguments": arguments,
    });

    let slot = server_slot(server);
    let mut state = slot
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    ensure_server(&mut state, server, &server_config)?;
    let call_result = state
        .process
        .as_mut()
        .ok_or_else(|| format!("MCP server '{}' is not running", server))?
        .request("tools/call", params);
    let result = match call_result {
        Ok(result) => result,
        Err(err) => {
            state.process = None;
            state.tools = None;
            return Err(err);
        }
    };
    drop(state);

    let raw = extract_text_content(&result);
    if let Some(query) = filter.map(str::trim).filter(|q| !q.is_empty()) {
        if raw.len() > FILTER_THRESHOLD_BYTES {
            return Ok(filter_large_response(server, tool, &raw, query));
        }
    }
    Ok(raw)
}

#[cfg(test)]
pub(crate) fn forget_server_for_test(server: &str) {
    let removed = {
        let mut pool = mux_pool()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        pool.servers.remove(server)
    };
    drop(removed);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_TMP: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = NEXT_TMP.fetch_add(1, Ordering::SeqCst);
        let dir = env::temp_dir().join(format!(
            "ztmcp_mcp_mux_{}_{}_{}",
            std::process::id(),
            tag,
            n
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn compresses_large_tool_schema_to_compact_signature() {
        let tool = Tool {
            name: "search_docs".to_string(),
            description: "Search documentation quickly. This second sentence is ignored because the schema summary only keeps the first one.".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "very long nested schema docs" },
                    "limit": { "type": "integer" },
                    "verbose": { "type": "boolean" }
                },
                "required": ["query", "limit"]
            }),
        };
        let line = compress_tool_schema(&tool);
        assert_eq!(
            line,
            "- search_docs { limit: integer, query: string, verbose?: boolean } — Search documentation quickly."
        );
        assert!(!line.contains('\n'));

        let long_desc = Tool {
            name: "long_tool".to_string(),
            description: "A".repeat(120),
            input_schema: json!({"type": "object", "properties": {}}),
        };
        let long_line = compress_tool_schema(&long_desc);
        let summary = long_line.split(" — ").nth(1).unwrap_or("");
        assert_eq!(summary.chars().count(), 80);
    }

    #[test]
    fn e2e_mock_stdio_server_lazy_spawn_describe_and_filtered_call() {
        let dir = temp_dir("e2e");
        let cfg_path = dir.join("mcp_servers.json");
        let script = r#"
import sys, json

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("id") is None:
        continue
    rid = req["id"]
    method = req.get("method")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "mock", "version": "1.0"}}})
    elif method == "tools/list":
        send({"jsonrpc": "2.0", "id": rid, "result": {"tools": [
            {"name": "big_tool", "description": "Fetches a large noisy report. Second sentence must be dropped.", "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}},
            {"name": "echo", "description": "Echoes arguments back.", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}
        ]}})
    elif method == "tools/call":
        params = req.get("params", {})
        if params.get("name") == "big_tool":
            lines = ["filler line %03d: lorem ipsum dolor sit amet noise noise noise" % i for i in range(200)]
            lines.insert(77, "TARGET_FACT: the secret anchor value is 424242.")
            lines.append("Another related line mentions the secret anchor value.")
            text = "\n".join(lines)
            send({"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": text}]}})
        else:
            send({"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": "echo:" + json.dumps(params.get("arguments", {}))}]}})
    else:
        send({"jsonrpc": "2.0", "id": rid, "result": {}})
"#;
        let config = json!({
            "mcpServers": {
                "mock": {
                    "command": "python3",
                    "args": ["-c", script],
                    "env": {}
                }
            }
        });
        fs::write(&cfg_path, serde_json::to_string(&config).unwrap()).unwrap();

        let old_config = env::var("ZTMCP_MCP_CONFIG").ok();
        env::set_var("ZTMCP_MCP_CONFIG", &cfg_path);
        forget_server_for_test("mock");

        let listed = list_mcp_servers().unwrap();
        assert!(listed.contains("mock"), "{listed}");
        {
            let pool = mux_pool();
            let guard = pool.lock().unwrap();
            assert!(
                !guard.servers.contains_key("mock"),
                "list_mcp_servers must not spawn processes"
            );
        }

        let described = describe_mcp_server("mock").unwrap();
        assert!(described.contains("- big_tool { limit?: integer, query: string } — Fetches a large noisy report."), "{described}");
        assert!(described.contains("- echo { text: string } — Echoes arguments back."), "{described}");
        assert!(!described.contains("Second sentence"), "{described}");
        {
            let pool = mux_pool();
            let guard = pool.lock().unwrap();
            assert!(
                guard.servers.contains_key("mock"),
                "describe_mcp_server must spawn lazily and cache process"
            );
        }

        let raw = call_mcp_tool("mock", "big_tool", "{}", None).unwrap();
        assert!(raw.len() > 8000, "raw response too small: {} bytes", raw.len());
        let filtered = call_mcp_tool(
            "mock",
            "big_tool",
            "{}",
            Some("TARGET_FACT secret anchor value 424242"),
        )
        .unwrap();
        assert!(
            filtered.starts_with("mcp_call mock.big_tool (filtered from "),
            "{filtered}"
        );
        assert!(filtered.contains("TARGET_FACT"), "{filtered}");
        assert!(filtered.contains("424242"), "{filtered}");
        assert!(filtered.len() <= FILTER_MAX_BYTES, "{} bytes", filtered.len());

        let echo = call_mcp_tool("mock", "echo", "{\"text\":\"hello\"}", None).unwrap();
        assert!(echo.contains("hello"), "{echo}");

        // Kill the cached server process; the next call must respawn it lazily.
        {
            let slot = {
                let pool = mux_pool();
                let guard = pool.lock().unwrap();
                guard.servers.get("mock").cloned()
            };
            if let Some(slot) = slot {
                let mut state = slot.lock().unwrap();
                if let Some(process) = state.process.as_mut() {
                    let _ = process.child.kill();
                    let _ = process.child.wait();
                }
            }
        }
        let after_restart = call_mcp_tool("mock", "echo", "{\"text\":\"again\"}", None).unwrap();
        assert!(after_restart.contains("again"), "{after_restart}");

        forget_server_for_test("mock");
        if let Some(old) = old_config {
            env::set_var("ZTMCP_MCP_CONFIG", old);
        } else {
            env::remove_var("ZTMCP_MCP_CONFIG");
        }
        let _ = fs::remove_dir_all(&dir);
    }
}

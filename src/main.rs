use ztmcp::guard::LoopGuard;
use ztmcp::protocol::{build_bios_prompt, format_reply, parse_model_output, ModelAction};
use ztmcp::tools::execute_command;
use ztmcp::worker::TaskManager;

use serde_json::{json, Value};
use std::env;
use std::io::{self, BufRead, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

fn main() {
    let args: Vec<String> = env::args().collect();
    let workers = TaskManager::default();
    if args.iter().skip(1).any(|a| a == "--read-only") {
        env::set_var("ZTMCP_READ_ONLY", "1");
    }
    if args.iter().any(|a| a == "--mcp-server") {
        // Run the stdio bridge outside any Tokio runtime context. Every
        // `tools/call` is dispatched to its own OS thread, so blocking tools
        // (`run_cmd`, `web_fetch`, `code_search`) cannot stall the reader or
        // nest `block_in_place`/`block_on` on a runtime worker thread.
        run_mcp_stdio_bridge(workers);
        return;
    }
    let task = args
        .iter()
        .skip(1)
        .find(|a| !a.starts_with("--"))
        .cloned()
        .unwrap_or_else(|| "Inspect workspace using read_file.".into());
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("failed to build Tokio runtime");
    runtime.block_on(run_autonomous_cli(task, workers));
}

/// Tracks in-flight `tools/call` worker threads and lets the bridge drain
/// cleanly when stdin reaches EOF.
struct ActiveWorkers {
    count: Mutex<usize>,
    done: Condvar,
}

impl ActiveWorkers {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            count: Mutex::new(0),
            done: Condvar::new(),
        })
    }

    fn enter(self: &Arc<Self>) -> ActiveWorkerGuard {
        let mut count = self
            .count
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *count += 1;
        ActiveWorkerGuard {
            workers: Arc::clone(self),
        }
    }

    fn wait_idle(&self) {
        let mut count = self
            .count
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while *count > 0 {
            count = self
                .done
                .wait(count)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }
}

struct ActiveWorkerGuard {
    workers: Arc<ActiveWorkers>,
}

impl Drop for ActiveWorkerGuard {
    fn drop(&mut self) {
        let mut count = self
            .workers
            .count
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *count = count.saturating_sub(1);
        if *count == 0 {
            self.workers.done.notify_all();
        }
    }
}

fn write_json_line(writer: &Mutex<io::Stdout>, value: &Value) {
    let mut out = writer
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let _ = writeln!(out, "{}", value);
    let _ = out.flush();
}

fn run_mcp_stdio_bridge(workers: TaskManager) {
    let stdin = io::stdin();
    let writer = Arc::new(Mutex::new(io::stdout()));
    let guard = Arc::new(Mutex::new(LoopGuard::new()));
    let active = ActiveWorkers::new();

    for line in stdin.lock().lines().flatten() {
        let req: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let id = req.get("id").cloned().unwrap_or(Value::Null);
        let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
        match method {
            "initialize" => {
                let resp = json!({
                    "jsonrpc": "2.0", "id": id,
                    "result": { "protocolVersion": "2024-11-05", "serverInfo": { "name": "tmcp", "version": env!("CARGO_PKG_VERSION") }, "capabilities": { "tools": {} } }
                });
                write_json_line(&writer, &resp);
            }
            "tools/list" => {
                let cmd_schema_hint = mcp_cmd_schema_hint();
                let resp = json!({
                    "jsonrpc": "2.0", "id": id,
                    "result": { "tools": [{
                        "name": "tmcp_exec",
                        "description": build_bios_prompt(),
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "cmd": {
                                    "type": "string",
                                    "description": cmd_schema_hint
                                }
                            },
                            "required": ["cmd"]
                        }
                    }] }
                });
                write_json_line(&writer, &resp);
            }
            "tools/call" => {
                // JSON-RPC notifications (no id) must not produce a response.
                if req.get("id").is_none() {
                    continue;
                }
                let cmd = req["params"]["arguments"]["cmd"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
                let writer = Arc::clone(&writer);
                let guard = Arc::clone(&guard);
                let workers = workers.clone();
                let active_guard = active.enter();
                let spawn_result = thread::Builder::new()
                    .name(format!(
                        "ztmcp-tool-{}",
                        id.as_u64().map(|n| n.to_string()).unwrap_or_else(|| "x".into())
                    ))
                    .spawn(move || {
                        let _active = active_guard;
                        let text = catch_unwind(AssertUnwindSafe(|| {
                            let allowed = {
                                let mut g = guard
                                    .lock()
                                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                                g.check_and_record(&cmd)
                            };
                            match allowed {
                                Ok(()) => match execute_command(&cmd, &workers) {
                                    Ok(out) => {
                                        let mut g = guard
                                            .lock()
                                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                                        g.record_outcome(false);
                                        format_reply(&out)
                                    }
                                    Err(err) => {
                                        let mut g = guard
                                            .lock()
                                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                                        g.record_outcome(true);
                                        format_reply(&format!("ERROR: {}", err))
                                    }
                                },
                                Err(msg) => format_reply(&format!("GUARD: {}", msg)),
                            }
                        }))
                        .unwrap_or_else(|_| {
                            format_reply("ERROR: tool execution panicked")
                        });
                        let resp = json!({
                            "jsonrpc": "2.0", "id": id,
                            "result": { "content": [{ "type": "text", "text": text }] }
                        });
                        write_json_line(&writer, &resp);
                    });
                if let Err(err) = spawn_result {
                    // The ActiveWorkerGuard captured by the failed spawn is
                    // dropped by the closure? It was moved into the closure,
                    // so the closure is dropped on spawn error, balancing the
                    // counter. Log nothing to stdout (would corrupt JSON-RPC).
                    let _ = err;
                }
            }
            _ => {}
        }
    }
    active.wait_idle();
}

fn mcp_cmd_schema_hint() -> String {
    [
        "Single compact tMCP command string, e.g. <CMD>code_search { path: \"/repo\", query: \"0xdeadbeef\", mode: \"literal\", scope: \"refs\", refresh: true }</CMD>.",
        "v0.3.7 signatures:",
        "- code_search { path: String, query: String, mode?: \"hybrid\"|\"literal\", scope?: \"all\"|\"defs\"|\"refs\", refresh?: Bool }",
        "- read_file { path: String, start_line?: usize, end_line?: usize, symbol?: String } — symbol returns a fn/struct/enum/trait/impl/class/def/const/static/type body (<=3500B, continue hint); slices of ztmcp_web_*.md are wrapped as source=\"cached-web-page\".",
        "- web_search { query: String } -> searches the web (Bing RSS by default, or SearXNG via ZTMCP_SEARCH_URL) and returns top URLs + snippets in <untrusted_web_content>",
        "- web_fetch { url: String, query: String, full?: Bool } — 3 unique queries per URL in the 300s cache (4th rejected); query may start with \"list all ...\" (also \"all ...\", \"полный список ...\", \"все ...\") for the wider 14-line / 3200B list budget. full: true writes a wrapped ztmcp_web_*.md to /dev/shm (or .tmcp_tmp) and returns its absolute path + line-numbered heading TOC; repeated full is cached.",
        "- load_cat { cat: \"mcp\" } then mcp_call { server: String, tool: String, args: JsonObj, filter: String }.",
        "- load_cat { cat: \"gui\" } lazily loads Linux desktop tools (AT-SPI2 windows/inspect/focus, local Tesseract OCR, ydotool/uinput/xdotool click/type/key; output wrapped in <untrusted_gui_content>).",
        "- Environment: ZTMCP_SPILL_BYTES (default 4200, min 1200), ZTMCP_FETCH_PROXY_URL (optional local curl_cffi sidecar, exact host:port allowlist).",
    ]
    .join("\n")
}

async fn run_autonomous_cli(task: String, workers: TaskManager) {
    let api_url = env::var("TMCP_API_URL").unwrap_or_else(|_| "http://localhost:11434/v1/chat/completions".into());
    let api_key = env::var("TMCP_API_KEY").unwrap_or_else(|_| "ollama".into());
    let model = env::var("TMCP_MODEL").unwrap_or_else(|_| "qwen2.5-coder:7b".into());
    let client = reqwest::Client::new();
    let mut guard = LoopGuard::new();
    let mut messages = vec![
        json!({ "role": "system", "content": build_bios_prompt() }),
        json!({ "role": "user", "content": task }),
    ];

    for step in 1..=15 {
        let body = json!({ "model": model, "messages": messages, "temperature": 0.1 });
        let res = match client.post(&api_url).bearer_auth(&api_key).json(&body).send().await {
            Ok(r) => r.json::<Value>().await.unwrap_or(Value::Null),
            Err(e) => { eprintln!("[tMCP] API error: {}", e); return; }
        };
        let reply = res["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string();
        messages.push(json!({ "role": "assistant", "content": reply }));

        match parse_model_output(&reply) {
            ModelAction::Command(cmd) => {
                println!("[Step {}] <CMD> {}", step, cmd);
                let obs = match guard.check_and_record(&cmd) {
                    Ok(()) => match execute_command(&cmd, &workers) {
                        Ok(out) => { guard.record_outcome(false); format_reply(&out) }
                        Err(e) => { guard.record_outcome(true); format_reply(&format!("ERROR: {}", e)) }
                    },
                    Err(msg) => format_reply(&format!("GUARD: {}", msg)),
                };
                messages.push(json!({ "role": "user", "content": obs }));
            }
            ModelAction::Done(summary) => { println!("\n[DONE]\n{}", summary); return; }
            ModelAction::Message(msg) => { println!("\n[Assistant]\n{}", msg); return; }
        }
    }
}

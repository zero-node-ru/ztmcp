use ztmcp::guard::LoopGuard;
use ztmcp::protocol::{build_bios_prompt, format_reply, parse_model_output, ModelAction};
use ztmcp::tools::execute_command;
use ztmcp::worker::TaskManager;

use serde_json::{json, Value};
use std::env;
use std::io::{self, BufRead, Write};

#[tokio::main]
async fn main() {
    let args: Vec<String> = env::args().collect();
    let workers = TaskManager::default();
    if args.iter().skip(1).any(|a| a == "--read-only") {
        env::set_var("ZTMCP_READ_ONLY", "1");
    }
    if args.iter().any(|a| a == "--mcp-server") {
        run_mcp_stdio_bridge(workers);
        return;
    }
    let task = args
        .iter()
        .skip(1)
        .find(|a| !a.starts_with("--"))
        .cloned()
        .unwrap_or_else(|| "Inspect workspace using read_file.".into());
    run_autonomous_cli(task, workers).await;
}

fn run_mcp_stdio_bridge(workers: TaskManager) {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut guard = LoopGuard::new();

    for line in stdin.lock().lines().flatten() {
        let req: Value = match serde_json::from_str(&line) { Ok(v) => v, Err(_) => continue };
        let id = req.get("id").cloned().unwrap_or(Value::Null);
        let resp = match req.get("method").and_then(|m| m.as_str()).unwrap_or("") {
            "initialize" => json!({
                "jsonrpc": "2.0", "id": id,
                "result": { "protocolVersion": "2024-11-05", "serverInfo": { "name": "tmcp", "version": "0.1.0" }, "capabilities": { "tools": {} } }
            }),
            "tools/list" => {
                let cmd_schema_hint = mcp_cmd_schema_hint();
                json!({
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
                })
            }
            "tools/call" => {
                let cmd = req["params"]["arguments"]["cmd"].as_str().unwrap_or("");
                let text = match guard.check_and_record(cmd) {
                    Ok(()) => match execute_command(cmd, &workers) {
                        Ok(out) => { guard.record_outcome(false); format_reply(&out) }
                        Err(err) => { guard.record_outcome(true); format_reply(&format!("ERROR: {}", err)) }
                    },
                    Err(msg) => format_reply(&format!("GUARD: {}", msg)),
                };
                json!({ "jsonrpc": "2.0", "id": id, "result": { "content": [{ "type": "text", "text": text }] } })
            }
            _ => continue,
        };
        let _ = writeln!(stdout, "{}", resp);
        let _ = stdout.flush();
    }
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

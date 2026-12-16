mod bm25;
mod guard;
#[cfg(feature = "web-rag")]
mod obscura;
mod protocol;
#[cfg(feature = "web-rag")]
mod rag;
mod fs_rag;
mod mcp_mux;
mod tools;
mod worker;
#[cfg(feature = "zero-text")]
mod zero_text;

use guard::LoopGuard;
use protocol::{build_bios_prompt, format_reply, parse_model_output, ModelAction};
use serde_json::{json, Value};
use std::env;
use std::io::{self, BufRead, Write};
use tools::execute_command;
use worker::TaskManager;

#[tokio::main]
async fn main() {
    let args: Vec<String> = env::args().collect();
    let workers = TaskManager::default();
    if args.iter().any(|a| a == "--mcp-server") {
        run_mcp_stdio_bridge(workers);
        return;
    }
    let task = args.get(1).cloned().unwrap_or_else(|| "Inspect workspace using read_file.".into());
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
            "tools/list" => json!({
                "jsonrpc": "2.0", "id": id,
                "result": { "tools": [{ "name": "tmcp_exec", "description": build_bios_prompt(), "inputSchema": { "type": "object", "properties": { "cmd": { "type": "string" } }, "required": ["cmd"] } }] }
            }),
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

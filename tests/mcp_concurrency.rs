use serde_json::{json, Value};
use std::collections::HashSet;
use std::fs;
use std::io::{BufRead, BufReader, Write};
#[cfg(feature = "web-rag")]
use std::io::Read;
#[cfg(feature = "web-rag")]
use std::net::TcpListener;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

struct ChildGuard {
    child: Child,
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(feature = "web-rag")]
fn spawn_mock_http() -> (u16, thread::JoinHandle<()>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind mock HTTP server");
    let port = listener.local_addr().unwrap().port();
    let handle = thread::spawn(move || {
        for _ in 0..2 {
            let (mut stream, _) = listener.accept().expect("accept mock HTTP request");
            let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
            let mut request = Vec::new();
            let mut buf = [0u8; 1024];
            loop {
                match stream.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => {
                        request.extend_from_slice(&buf[..n]);
                        if request.windows(4).any(|window| window == b"\r\n\r\n") {
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
            let request_text = String::from_utf8_lossy(&request);
            let path = request_text
                .split_whitespace()
                .nth(1)
                .unwrap_or("/")
                .to_string();
            // Delay each response so sequential handling is visibly slower
            // while concurrent fetches overlap.
            thread::sleep(Duration::from_millis(150));
            let body = if path.contains("alpha") {
                "<html><body><h1>Alpha Runtime</h1>\
                 <p>Alpha fact: concurrent web fetch returns clean factual tokens without deadlock.</p>\
                 <p>Alpha details: the runtime executes multiple tool calls in parallel safely.</p>\
                 </body></html>"
            } else {
                "<html><body><h1>Beta Runtime</h1>\
                 <p>Beta fact: concurrent web fetch keeps every response bounded and factual.</p>\
                 <p>Beta details: parallel calls complete independently within the timeout.</p>\
                 </body></html>"
            };
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
        }
    });
    (port, handle)
}

#[test]
fn test_mcp_concurrent_tools_call_no_deadlock() {
    #[cfg(feature = "web-rag")]
    let (port, server_handle) = spawn_mock_http();
    #[cfg(not(feature = "web-rag"))]
    let port = 0u16;
    let manifest = env!("CARGO_MANIFEST_DIR");
    let tmp = std::env::temp_dir().join(format!(
        "ztmcp_mcp_concurrency_{}_{}",
        std::process::id(),
        port
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    let mut child = Command::new(env!("CARGO_BIN_EXE_ztmcp"))
        .arg("--mcp-server")
        .current_dir(manifest)
        .env("ZTMCP_ALLOW_LOCALHOST", "1")
        .env("ZTMCP_PROFILE_PATH", tmp.join("domain_profiles.json"))
        // Force the deterministic hashing fallback so this test measures
        // concurrency/deadlock safety rather than ONNX model load time.
        .env("ZTMCP_BGE_M3_DIR", tmp.join("missing-bge-m3"))
        .env("ZTMCP_BGE_M3_DOWNLOAD", "0")
        .env("ZTMCP_CMD_TIMEOUT_SECS", "10")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn ztmcp --mcp-server");
    let mut stdin = child.stdin.take().expect("child stdin");
    let stdout = child.stdout.take().expect("child stdout");
    let guard = ChildGuard { child };

    let (tx, rx) = mpsc::channel::<Value>();
    let reader = thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    if let Ok(value) = serde_json::from_str::<Value>(line.trim()) {
                        if tx.send(value).is_err() {
                            break;
                        }
                    }
                }
            }
        }
    });

    let src = format!("{}/src", manifest);
    let fs_mod = format!("{}/src/fs_rag/mod.rs", manifest);
    let main_rs = format!("{}/src/main.rs", manifest);
    let mut commands = vec![
        "run_cmd { cmd: \"echo concurrent-1\" }".to_string(),
        "run_cmd { cmd: \"echo concurrent-2\" }".to_string(),
        format!("code_outline {{ path: \"{}\" }}", fs_mod),
        format!("code_outline {{ path: \"{}\" }}", main_rs),
        format!(
            "code_search {{ path: \"{}\", query: \"execute_command\" }}",
            src
        ),
        format!("code_search {{ path: \"{}\", query: \"LoopGuard\" }}", src),
    ];
    #[cfg(feature = "web-rag")]
    {
        let alpha_url = format!("http://127.0.0.1:{}/alpha", port);
        let beta_url = format!("http://127.0.0.1:{}/beta", port);
        commands.push(format!(
            "web_fetch {{ url: \"{}\", query: \"alpha fact\" }}",
            alpha_url
        ));
        commands.push(format!(
            "web_fetch {{ url: \"{}\", query: \"beta fact\" }}",
            beta_url
        ));
    }
    #[cfg(not(feature = "web-rag"))]
    {
        commands.push("run_cmd { cmd: \"echo concurrent-3\" }".to_string());
        commands.push("run_cmd { cmd: \"echo concurrent-4\" }".to_string());
    }
    assert_eq!(commands.len(), 8);

    let expected: HashSet<u64> = (1..=8).collect();
    for (idx, cmd) in commands.into_iter().enumerate() {
        let req = json!({
            "jsonrpc": "2.0",
            "id": (idx + 1) as u64,
            "method": "tools/call",
            "params": {
                "name": "tmcp_exec",
                "arguments": { "cmd": cmd }
            }
        });
        writeln!(stdin, "{}", req).expect("write JSON-RPC request");
    }
    stdin.flush().expect("flush requests");
    drop(stdin);

    let started = Instant::now();
    let timeout = Duration::from_secs(5);
    let mut seen = HashSet::new();
    while seen.len() < expected.len() {
        let remaining = timeout.saturating_sub(started.elapsed());
        assert!(
            !remaining.is_zero(),
            "deadlock: received {}/8 concurrent tools/call responses within {}s (ids={:?})",
            seen.len(),
            timeout.as_secs(),
            seen
        );
        let response = rx
            .recv_timeout(remaining)
            .unwrap_or_else(|_| {
                panic!(
                    "deadlock: timed out after {:?} with {}/8 responses (ids={:?})",
                    started.elapsed(),
                    seen.len(),
                    seen
                )
            });
        let id = response
            .get("id")
            .and_then(Value::as_u64)
            .unwrap_or_else(|| panic!("response missing id: {response}"));
        let text = response["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or_else(|| panic!("response id {id} missing text: {response}"));
        assert!(
            text.starts_with("<REP>"),
            "response id {id} is not a normal <REP> payload: {text}"
        );
        let body = text.trim_start_matches("<REP>").trim_start();
        assert!(
            !body.starts_with("ERROR:"),
            "response id {id} returned an error: {text}"
        );
        assert!(
            !body.starts_with("GUARD:"),
            "response id {id} was blocked by LoopGuard: {text}"
        );
        if id == 1 {
            assert!(text.contains("concurrent-1"), "{text}");
        } else if id == 2 {
            assert!(text.contains("concurrent-2"), "{text}");
        } else if id == 7 || id == 8 {
            #[cfg(feature = "web-rag")]
            assert!(
                text.to_ascii_lowercase().contains("concurrent"),
                "{text}"
            );
            #[cfg(not(feature = "web-rag"))]
            assert!(
                text.contains(&format!("concurrent-{}", id - 4)),
                "{text}"
            );
        }
        seen.insert(id);
    }
    assert_eq!(seen, expected);
    assert!(
        started.elapsed() <= timeout,
        "8 concurrent tools/call took {:?}",
        started.elapsed()
    );

    drop(guard);
    let _ = reader.join();
    #[cfg(feature = "web-rag")]
    server_handle.join().expect("mock HTTP server thread");
    let _ = fs::remove_dir_all(&tmp);
}

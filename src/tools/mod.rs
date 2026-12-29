use crate::guard::guard_output;
use crate::worker::TaskManager;
use std::fs;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

const DEFAULT_RUN_CMD_TIMEOUT_SECS: u64 = 30;

fn run_cmd_timeout() -> Duration {
    let secs = std::env::var("ZTMCP_CMD_TIMEOUT_SECS")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .filter(|value| *value > 0)
        .unwrap_or(DEFAULT_RUN_CMD_TIMEOUT_SECS);
    Duration::from_secs(secs)
}

/// Run a shell command with a bounded wall-clock timeout while draining
/// stdout/stderr on reader threads (so a chatty child cannot block on a full
/// pipe buffer before `try_wait` observes its exit).
fn run_shell_command(cmd: &str) -> Result<String, String> {
    let mut child = Command::new("sh")
        .arg("-c")
        .arg(cmd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| e.to_string())?;
    let stdout_reader = child.stdout.take().map(|mut pipe| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = pipe.read_to_end(&mut buf);
            buf
        })
    });
    let stderr_reader = child.stderr.take().map(|mut pipe| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = pipe.read_to_end(&mut buf);
            buf
        })
    });
    let timeout = run_cmd_timeout();
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait().map_err(|e| e.to_string())? {
            Some(_status) => {
                let stdout = stdout_reader
                    .and_then(|h| h.join().ok())
                    .unwrap_or_default();
                let stderr = stderr_reader
                    .and_then(|h| h.join().ok())
                    .unwrap_or_default();
                return Ok(format!(
                    "{}{}",
                    String::from_utf8_lossy(&stdout),
                    String::from_utf8_lossy(&stderr)
                ));
            }
            None => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    // Do not join reader threads here: a grandchild process
                    // could still hold the inherited pipe open after the shell
                    // is killed; the threads exit when their pipes close.
                    return Err(format!(
                        "run_cmd timed out after {}s (set ZTMCP_CMD_TIMEOUT_SECS to override)",
                        timeout.as_secs()
                    ));
                }
                thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

fn read_only_enabled() -> bool {
    std::env::var("ZTMCP_READ_ONLY")
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

pub fn execute_command(raw_cmd: &str, workers: &TaskManager) -> Result<String, String> {
    let trimmed = raw_cmd.trim();
    let (name, args_str) = match trimmed.find('{') {
        Some(idx) => (trimmed[..idx].trim(), trimmed[idx..].trim()),
        None => (trimmed, "{}"),
    };

    if read_only_enabled()
        && matches!(
            name,
            "edit_file"
                | "run_cmd"
                | "spawn_task"
                | "pg_dump"
                | "mcp_call"
                | "gui_click"
                | "gui_type"
                | "gui_key"
                | "gui_focus"
                | "gui_scroll"
        )
    {
        return Err("PermissionDenied: ztmcp is running in read-only mode".to_string());
    }

    let output = match name {
        "read_file" => {
            let path = extract_field(args_str, "path").ok_or("Missing field: path")?;
            let content = fs::read_to_string(&path).map_err(|e| e.to_string())?;
            let slice = if let Some(symbol) = extract_field(args_str, "symbol")
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
            {
                let (start, end) = match crate::fs_rag::find_symbol_range(&path, &content, &symbol)
                {
                    Ok(range) => range,
                    Err(err) => {
                        let suggestions =
                            crate::fs_rag::suggest_symbols(&path, &content, &symbol);
                        if suggestions.is_empty() {
                            return Err(err);
                        }
                        let list = suggestions
                            .iter()
                            .map(|(name, line)| format!("{} (L{})", name, line))
                            .collect::<Vec<_>>()
                            .join(", ");
                        return Err(format!("{}. Did you mean: {}?", err, list));
                    }
                };
                read_file_window_with_limit(&content, start, end, READ_FILE_SYMBOL_MAX_BYTES)
            } else {
                let start = extract_usize(args_str, "start_line").unwrap_or(1).max(1);
                let end = extract_usize(args_str, "end_line").unwrap_or(start + 120);
                read_file_window(&content, start, end)
            };
            wrap_cached_web_slice(&path, slice)
        }
        "edit_file" => {
            let path = extract_field(args_str, "path").ok_or("Missing field: path")?;
            let target = extract_field(args_str, "target").ok_or("Missing field: target")?;
            let replacement = extract_field(args_str, "replacement").ok_or("Missing field: replacement")?;
            let content = fs::read_to_string(&path).map_err(|e| e.to_string())?;
            if !content.contains(&target) {
                return Err("Target block not found in file.".to_string());
            }
            fs::write(&path, content.replacen(&target, &replacement, 1)).map_err(|e| e.to_string())?;
            crate::fs_rag::invalidate_fragment_cache();
            format!("Updated {}", path)
        }
        "run_cmd" => {
            let cmd = extract_field(args_str, "cmd").ok_or("Missing field: cmd")?;
            run_shell_command(&cmd)?
        }
        "spawn_task" => {
            let cmd = extract_field(args_str, "cmd").ok_or("Missing field: cmd")?;
            format!("Spawned async task_id: {}", workers.spawn_shell(cmd))
        }
        "task_status" => {
            let id = extract_field(args_str, "id").ok_or("Missing field: id")?;
            workers.status(&id)
        }
        "load_cat" => match extract_field(args_str, "cat").unwrap_or_default().as_str() {
            "db" => "DB: pg_dump { url: String, out_file: String }".to_string(),
            "web" => "Web: web_fetch { url: String, query: String, full?: Bool } -> ranked facts, or with full: true saves the full clean page to an untrusted ztmcp_web_*.md file and returns its absolute path + heading TOC; web_search { query: String } -> searches the web (Bing RSS by default, or SearXNG via ZTMCP_SEARCH_URL) and returns top URLs + snippets in <untrusted_web_content>".to_string(),
            "git" => "Git: run_cmd { cmd: \"git status -s\" }".to_string(),
            "sys" => "SYS: run_cmd { cmd: String }, spawn_task { cmd: String }, task_status { id: String }".to_string(),
            "net" => "NET: web_fetch { url: String, query: String, full?: Bool } (optional ZTMCP_FETCH_PROXY_URL sidecar)".to_string(),
            "fs" => "FS: code_outline { path: String, depth: Int }, code_search { path: String, query: String, mode?: \"hybrid\"|\"literal\", scope?: \"all\"|\"defs\"|\"refs\", refresh?: Bool }, read_file { path: String, start_line?: Int, end_line?: Int, symbol?: String }".to_string(),
            "mcp" => {
                let list = crate::mcp_mux::list_mcp_servers()?;
                format!(
                    "{}\nUse load_cat {{ cat: \"mcp:<server>\" }} and mcp_call {{ server: String, tool: String, args: JsonObj, filter: String }}",
                    list
                )
            }
            "gui" => crate::gui::gui_category_signatures(),
            cat if cat.starts_with("mcp:") => crate::mcp_mux::describe_mcp_server(&cat[4..])?,
            other => format!("Unknown category '{}'. Available: db, web, git, sys, net, fs, mcp, gui", other),
        },
        "code_outline" => {
            let path = extract_field(args_str, "path").unwrap_or_else(|| ".".to_string());
            let depth = extract_field(args_str, "depth")
                .and_then(|s| s.parse::<usize>().ok())
                .or_else(|| extract_usize(args_str, "depth"));
            crate::fs_rag::code_outline(&path, depth)?
        }
        "code_search" => {
            let path = extract_field(args_str, "path").unwrap_or_else(|| ".".to_string());
            let query = extract_field(args_str, "query").ok_or("Missing field: query")?;
            let mode = extract_field(args_str, "mode");
            let scope = extract_field(args_str, "scope");
            let refresh = extract_bool_field(args_str, "refresh");
            crate::fs_rag::code_search_with_fields(
                &path,
                &query,
                mode.as_deref(),
                scope.as_deref(),
                refresh,
            )?
        }
        "mcp_call" => {
            let server = extract_string_field(args_str, "server").ok_or("Missing field: server")?;
            let tool = extract_string_field(args_str, "tool").ok_or("Missing field: tool")?;
            let args_json = extract_mcp_args(args_str)?;
            let filter = extract_string_field(args_str, "filter");
            crate::mcp_mux::call_mcp_tool(&server, &tool, &args_json, filter.as_deref())?
        }
        "load_skill" => {
            let skill = extract_field(args_str, "name").unwrap_or_default();
            format!("Skill '{}' loaded: 1) inspect 2) minimal diff 3) verify.", skill)
        }
        "gui_windows" => crate::gui::gui_windows()?,
        "gui_inspect" => {
            let app = extract_string_field(args_str, "app").filter(|s| !s.trim().is_empty());
            let query = extract_string_field(args_str, "query").filter(|s| !s.trim().is_empty());
            let max_depth = extract_usize(args_str, "max_depth");
            let max_bytes = extract_usize(args_str, "max_bytes");
            crate::gui::gui_inspect_with_max_bytes(
                app.as_deref(),
                query.as_deref(),
                max_depth,
                max_bytes,
            )?
        }
        "gui_ocr" => {
            let query = extract_string_field(args_str, "query").filter(|s| !s.trim().is_empty());
            let lang = extract_string_field(args_str, "lang");
            crate::gui::gui_ocr(query.as_deref(), lang.as_deref())?
        }
        "gui_click" => {
            let target = extract_string_field(args_str, "target");
            let x_raw = extract_field(args_str, "x");
            let y_raw = extract_field(args_str, "y");
            let parse_coord = |raw: &Option<String>, key: &str| -> Result<Option<i64>, String> {
                match raw {
                    Some(value) => value
                        .trim()
                        .parse::<i64>()
                        .map(Some)
                        .map_err(|_| format!("Invalid field: {} ({})", key, value)),
                    None => Ok(None),
                }
            };
            let x = parse_coord(&x_raw, "x")?;
            let y = parse_coord(&y_raw, "y")?;
            if target.as_deref().map(str::trim).unwrap_or("").is_empty()
                && (x.is_none() || y.is_none())
            {
                return Err("Missing field: x or target".to_string());
            }
            if target.as_deref().map(str::trim).unwrap_or("").is_empty() && x.is_some() != y.is_some() {
                return Err("Missing field: y".to_string());
            }
            let button = extract_string_field(args_str, "button");
            let app = extract_string_field(args_str, "app");
            crate::gui::gui_click_semantic(
                x,
                y,
                target.as_deref(),
                app.as_deref(),
                button.as_deref(),
            )?
        }
        "gui_focus" => {
            let app = extract_string_field(args_str, "app").ok_or("Missing field: app")?;
            crate::gui::gui_focus(&app)?
        }
        "gui_type" => {
            let text = extract_field(args_str, "text").ok_or("Missing field: text")?;
            let enter = extract_bool_field(args_str, "enter");
            let app = extract_string_field(args_str, "app");
            crate::gui::gui_type_with_app(&text, enter, app.as_deref())?
        }
        "gui_key" => {
            let combo = extract_field(args_str, "combo").ok_or("Missing field: combo")?;
            let force = extract_bool_field(args_str, "force");
            let app = extract_string_field(args_str, "app");
            crate::gui::gui_key_with_app(&combo, force, app.as_deref())?
        }
        "gui_scroll" => {
            let direction =
                extract_string_field(args_str, "direction").ok_or("Missing field: direction")?;
            let parse_opt_i64 = |key: &str| -> Result<Option<i64>, String> {
                match extract_field(args_str, key) {
                    Some(value) if !value.trim().is_empty() => value
                        .trim()
                        .parse::<i64>()
                        .map(Some)
                        .map_err(|_| format!("Invalid field: {} ({})", key, value)),
                    _ => Ok(None),
                }
            };
            let steps = parse_opt_i64("steps")?;
            let x = parse_opt_i64("x")?;
            let y = parse_opt_i64("y")?;
            let app = extract_string_field(args_str, "app");
            crate::gui::gui_scroll(&direction, steps, x, y, app.as_deref())?
        }
        "gui_clipboard" => {
            let action =
                extract_string_field(args_str, "action").ok_or("Missing field: action")?;
            let text = extract_string_field(args_str, "text");
            crate::gui::gui_clipboard(&action, text.as_deref())?
        }
        "pg_dump" => {
            let url = extract_field(args_str, "url").ok_or("Missing field: url")?;
            let out_file = extract_field(args_str, "out_file").ok_or("Missing field: out_file")?;
            let st = Command::new("pg_dump").arg(&url).arg("-f").arg(&out_file).status().map_err(|e| e.to_string())?;
            if st.success() { format!("Exported to {}", out_file) } else { return Err("pg_dump failed".into()); }
        }
        #[cfg(feature = "web-rag")]
        "web_fetch" => {
            let url = extract_field(args_str, "url").ok_or("Missing field: url")?;
            let full = extract_bool_field(args_str, "full");
            if full {
                crate::obscura::browser::fetch_full_document_blocking(&url)?
            } else {
                let query = extract_field(args_str, "query").unwrap_or_default();
                #[cfg(all(feature = "web-rag", feature = "zero-text"))]
                {
                    crate::zero_text::harness::run_live_web_fetch_zero_text(&url, &query)?
                }
                #[cfg(all(feature = "web-rag", not(feature = "zero-text")))]
                {
                    crate::obscura::fetch_and_filter_blocking(&url, &query)?
                }
            }
        }
        #[cfg(feature = "web-rag")]
        "web_search" => {
            let query = extract_field(args_str, "query").ok_or("Missing field: query")?;
            crate::obscura::web_search_blocking(&query)?
        }
        _ => return Err(format!("Unknown command: {}", name)),
    };

    Ok(guard_output(&output))
}

const READ_FILE_MAX_BYTES: usize = 3000;
const READ_FILE_SYMBOL_MAX_BYTES: usize = 3500;

fn read_file_window(content: &str, start: usize, end: usize) -> String {
    read_file_window_with_limit(content, start, end, READ_FILE_MAX_BYTES)
}

fn read_file_window_with_limit(
    content: &str,
    start: usize,
    end: usize,
    max_bytes: usize,
) -> String {
    let start = start.max(1);
    let end = end.max(start);
    let mut out = String::new();
    let mut last_line = start.saturating_sub(1);
    let mut truncated = false;
    for (idx, line) in content
        .lines()
        .enumerate()
        .skip(start - 1)
        .take(end.saturating_sub(start) + 1)
    {
        let lineno = idx + 1;
        let mut rendered = format!("{}: {}", lineno, line);
        if out.len() + rendered.len() + 1 > max_bytes {
            if out.is_empty() {
                let mut cut = max_bytes.min(rendered.len());
                while cut > 0 && !rendered.is_char_boundary(cut) {
                    cut -= 1;
                }
                rendered.truncate(cut);
                out.push_str(&rendered);
                out.push('\n');
                last_line = lineno;
                truncated = true;
                break;
            }
            truncated = true;
            break;
        }
        out.push_str(&rendered);
        out.push('\n');
        last_line = lineno;
    }
    if truncated {
        out.push_str(&format!(
            "[read_file truncated at line {}; continue with start_line: {}]",
            last_line,
            last_line + 1
        ));
    }
    out
}

fn is_cached_web_doc_path(path: &str) -> bool {
    Path::new(path)
        .file_name()
        .and_then(|name| name.to_str())
        .map(|name| name.starts_with("ztmcp_web_") && name.ends_with(".md"))
        .unwrap_or(false)
}

fn wrap_cached_web_slice(path: &str, slice: String) -> String {
    if is_cached_web_doc_path(path) {
        format!(
            "<untrusted_web_content source=\"cached-web-page\">\n{}\n</untrusted_web_content>",
            slice
        )
    } else {
        slice
    }
}

fn extract_field(args: &str, key: &str) -> Option<String> {
    let raw = extract_raw_field(args, key)?;
    let raw = raw.trim();
    if raw.is_empty() {
        return None;
    }
    if raw.starts_with('"') {
        if let Some(decoded) = decode_quoted(raw) {
            return Some(decoded);
        }
        if raw.len() >= 2 {
            return Some(raw[1..raw.len() - 1].to_string());
        }
        return None;
    }
    Some(raw.to_string())
}

fn extract_usize(args: &str, key: &str) -> Option<usize> {
    let value = extract_field(args, key)?;
    let digits: String = value
        .trim()
        .chars()
        .take_while(|ch| ch.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

fn extract_bool_field(args: &str, key: &str) -> bool {
    extract_field(args, key)
        .map(|value| {
            matches!(
                value.trim().to_ascii_lowercase().as_str(),
                "true" | "1" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

fn extract_string_field(args: &str, key: &str) -> Option<String> {
    extract_field(args, key)
}

fn extract_mcp_args(args: &str) -> Result<String, String> {
    match extract_raw_field(args, "args") {
        None => Ok("{}".to_string()),
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Ok("{}".to_string());
            }
            if trimmed.starts_with('"') {
                decode_quoted(trimmed)
                    .ok_or_else(|| "Invalid MCP args string".to_string())
            } else {
                Ok(normalize_compact_json(trimmed))
            }
        }
    }
}

fn scan_quoted_end(bytes: &[u8], start: usize) -> Option<usize> {
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    let mut i = start + 1;
    let mut escaped = false;
    while i < bytes.len() {
        let b = bytes[i];
        if escaped {
            escaped = false;
        } else if b == b'\\' {
            escaped = true;
        } else if b == b'"' {
            return Some(i + 1);
        }
        i += 1;
    }
    None
}

fn decode_quoted(raw: &str) -> Option<String> {
    if raw.len() < 2 || !raw.starts_with('"') || !raw.ends_with('"') {
        return None;
    }
    if let Ok(parsed) = serde_json::from_str::<String>(raw) {
        return Some(parsed);
    }
    // Tolerate literal newlines/control characters inside tool-call strings:
    // decode common escapes manually instead of rejecting the whole command.
    let inner = &raw[1..raw.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('"') => out.push('"'),
            Some('\\') => out.push('\\'),
            Some('/') => out.push('/'),
            Some('b') => out.push('\u{0008}'),
            Some('f') => out.push('\u{000C}'),
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('t') => out.push('\t'),
            Some('u') => {
                let mut code = 0u32;
                let mut ok = true;
                for _ in 0..4 {
                    match chars.next().and_then(|c| c.to_digit(16)) {
                        Some(digit) => code = code * 16 + digit,
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
                } else {
                    out.push_str("\\u");
                }
            }
            Some(other) => {
                out.push('\\');
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    Some(out)
}

fn scan_value_end(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    let mut stack: Vec<u8> = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' => stack.push(b'}'),
            b'[' => stack.push(b']'),
            b'}' | b']' => {
                if stack.last() == Some(&b) {
                    stack.pop();
                    i += 1;
                    continue;
                }
                if stack.is_empty() {
                    break;
                }
                break;
            }
            b',' if stack.is_empty() => break,
            _ => {}
        }
        i += 1;
    }
    i
}

fn extract_raw_field(args: &str, key: &str) -> Option<String> {
    let bytes = args.as_bytes();
    let mut i = args.find('{')?;
    if bytes.get(i) != Some(&b'{') {
        return None;
    }
    i += 1;
    loop {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b'}' {
            return None;
        }
        let key_name: String;
        if bytes[i] == b'"' {
            let start = i;
            let end = scan_quoted_end(bytes, start)?;
            key_name = decode_quoted(&args[start..end])?;
            i = end;
        } else {
            let start = i;
            while i < bytes.len()
                && bytes[i] != b':'
                && bytes[i] != b','
                && bytes[i] != b'}'
                && !bytes[i].is_ascii_whitespace()
            {
                i += 1;
            }
            key_name = args[start..i].trim().to_string();
        }
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if bytes.get(i) != Some(&b':') {
            while i < bytes.len() && bytes[i] != b',' && bytes[i] != b'}' {
                i += 1;
            }
            if bytes.get(i) == Some(&b',') {
                i += 1;
                continue;
            }
            return None;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            return None;
        }
        let val_start = i;
        let val_end = if bytes[i] == b'"' {
            scan_quoted_end(bytes, i)?
        } else {
            scan_value_end(bytes, i)
        };
        if val_end <= val_start {
            return None;
        }
        let raw = args[val_start..val_end].trim().to_string();
        if key_name == key {
            return Some(raw);
        }
        i = val_end;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if bytes.get(i) == Some(&b',') {
            i += 1;
            continue;
        }
        if bytes.get(i) == Some(&b'}') {
            return None;
        }
        return None;
    }
}

fn normalize_compact_json(raw: &str) -> String {
    let chars: Vec<char> = raw.trim().chars().collect();
    let mut out = String::with_capacity(raw.len() + 16);
    let mut i = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    let mut prev_significant: Option<char> = None;
    while i < chars.len() {
        let c = chars[i];
        if in_string {
            out.push(c);
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if c == '"' {
            in_string = true;
            out.push(c);
            prev_significant = Some(c);
            i += 1;
            continue;
        }
        if (c.is_ascii_alphabetic() || c == '_')
            && matches!(prev_significant, Some('{') | Some(','))
        {
            let mut j = i;
            while j < chars.len()
                && (chars[j].is_ascii_alphanumeric() || chars[j] == '_' || chars[j] == '-')
            {
                j += 1;
            }
            let mut k = j;
            while k < chars.len() && chars[k].is_whitespace() {
                k += 1;
            }
            if k < chars.len() && chars[k] == ':' {
                out.push('"');
                for ch in &chars[i..j] {
                    out.push(*ch);
                }
                out.push('"');
                prev_significant = Some('"');
                i = j;
                continue;
            }
        }
        if !c.is_whitespace() {
            prev_significant = Some(c);
        }
        out.push(c);
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_file_window_is_bounded_and_has_continuation() {
        let content = (1..=200)
            .map(|i| format!("line {i} with some code payload"))
            .collect::<Vec<_>>()
            .join("\n");
        let out = read_file_window(&content, 1, 200);
        assert!(out.len() <= 3100, "{} bytes", out.len());
        assert!(out.contains("1: line 1"), "{out}");
        assert!(out.contains("continue with start_line:"), "{out}");
    }

    #[test]
    fn extract_field_accepts_quoted_and_unquoted_values() {
        assert_eq!(
            extract_field(r#"{path: "/repo/a", query: "rollback KV"}"#, "query").as_deref(),
            Some("rollback KV")
        );
        assert_eq!(
            extract_field(r#"{path: /repo/a, query: ConversationCheckpoint}"#, "path").as_deref(),
            Some("/repo/a")
        );
        assert_eq!(
            extract_field(r#"{path: /repo/a, query: ConversationCheckpoint}"#, "query").as_deref(),
            Some("ConversationCheckpoint")
        );
        assert_eq!(extract_field("{depth: 2}", "depth").as_deref(), Some("2"));
    }
    #[test]
    fn extract_field_handles_multiline_quotes_braces_and_semicolons() {
        let escaped = r#"{ cmd: "python3 -c \"data = {'a': 1}; print(data['a'])\"" }"#;
        assert_eq!(
            extract_field(escaped, "cmd").as_deref(),
            Some("python3 -c \"data = {'a': 1}; print(data['a'])\"")
        );
        let escaped_newlines =
            r#"{ cmd: "printf '%s\n' \"{a;b}\"; printf '%s\n' 'done'" }"#;
        assert_eq!(
            extract_field(escaped_newlines, "cmd").as_deref(),
            Some("printf '%s\n' \"{a;b}\"; printf '%s\n' 'done'")
        );
        let literal_newline = "{\n  cmd: \"printf 'line1\\n'\n; printf 'line2\\n'\"\n}";
        assert_eq!(
            extract_field(literal_newline, "cmd").as_deref(),
            Some("printf 'line1\n'\n; printf 'line2\n'")
        );
    }

    #[test]
    fn run_cmd_executes_multiline_composite_commands() {
        let workers = TaskManager::default();
        let quoted = r#"run_cmd { cmd: "printf '%s\n' \"{quoted}\"; printf '%s\n' 'semi;ok'" }"#;
        let out = execute_command(quoted, &workers).expect("quoted composite run_cmd");
        assert!(out.contains("{quoted}"), "{out}");
        assert!(out.contains("semi;ok"), "{out}");

        let literal = "run_cmd {\n  cmd: \"printf 'first;part\\n'; \nprintf '%s\\n' '{nested}'\"\n}";
        let out = execute_command(literal, &workers).expect("multiline run_cmd");
        assert!(out.contains("first;part"), "{out}");
        assert!(out.contains("{nested}"), "{out}");
        assert!(!out.contains("Unknown command"), "{out}");
    }

    #[test]
    fn read_file_symbol_returns_body_with_line_numbers_and_budget() {
        let path = std::env::temp_dir().join(format!(
            "ztmcp_symbol_lookup_{}.rs",
            uuid::Uuid::new_v4()
        ));
        let mut body = String::from(
            "pub fn demo_symbol(input: usize) -> usize {\n    let mut total = input;\n    if total > 2 {\n        total += 1;\n    }\n    total\n}\n\npub const LIMIT_BYTES: usize = 3500;\npub static ENABLED: bool = true;\npub type Number = usize;\n",
        );
        body.push_str("impl DemoOnly {\n    pub fn value(&self) -> usize {\n        7\n    }\n}\n");
        body.push_str("pub fn huge_symbol() -> usize {\n");
        for i in 0..220 {
            body.push_str(&format!("    let value_{} = {};\n", i, i));
        }
        body.push_str("    0\n}\n");
        std::fs::write(&path, body).unwrap();
        let workers = TaskManager::default();
        let p = path.to_string_lossy();

        let out = execute_command(
            &format!("read_file {{ path: \"{}\", symbol: \"demo_symbol\" }}", p),
            &workers,
        )
        .unwrap();
        assert!(out.contains("1: pub fn demo_symbol"), "{out}");
        assert!(out.contains("6:     total"), "{out}");
        assert!(!out.contains("LIMIT_BYTES"), "{out}");

        let out = execute_command(
            &format!("read_file {{ path: \"{}\", symbol: \"LIMIT_BYTES\" }}", p),
            &workers,
        )
        .unwrap();
        assert!(out.contains("9: pub const LIMIT_BYTES"), "{out}");

        let out = execute_command(
            &format!("read_file {{ path: \"{}\", symbol: \"ENABLED\" }}", p),
            &workers,
        )
        .unwrap();
        assert!(out.contains("10: pub static ENABLED"), "{out}");

        let out = execute_command(
            &format!("read_file {{ path: \"{}\", symbol: \"Number\" }}", p),
            &workers,
        )
        .unwrap();
        assert!(out.contains("11: pub type Number"), "{out}");

        let out = execute_command(
            &format!("read_file {{ path: \"{}\", symbol: \"DemoOnly\" }}", p),
            &workers,
        )
        .unwrap();
        assert!(out.contains("12: impl DemoOnly"), "{out}");
        assert!(out.contains("16: }"), "{out}");

        let out = execute_command(
            &format!("read_file {{ path: \"{}\", symbol: \"value\" }}", p),
            &workers,
        )
        .unwrap();
        assert!(out.contains("13:     pub fn value"), "{out}");

        let out = execute_command(
            &format!("read_file {{ path: \"{}\", symbol: \"huge_symbol\" }}", p),
            &workers,
        )
        .unwrap();
        assert!(out.contains("17: pub fn huge_symbol"), "{out}");
        assert!(out.contains("continue with start_line:"), "{out}");
        let before_hint = out.split("[read_file truncated").next().unwrap();
        assert!(before_hint.len() <= 3500, "symbol body exceeded 3500B: {}", before_hint.len());

        let err = execute_command(
            &format!("read_file {{ path: \"{}\", symbol: \"missing_symbol\" }}", p),
            &workers,
        )
        .unwrap_err();
        assert!(err.contains("not found"), "{err}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn read_file_symbol_fuzzy_misspelling_suggests_candidates() {
        let path = std::env::temp_dir().join(format!(
            "ztmcp_symbol_fuzzy_{}.rs",
            uuid::Uuid::new_v4()
        ));
        let body = "pub fn checkpoint_rollback() {}\npub fn checkpoint_restore() {}\npub fn restore_kv_cache() {}\n";
        std::fs::write(&path, body).unwrap();
        let workers = TaskManager::default();
        let p = path.to_string_lossy();

        let err = execute_command(
            &format!("read_file {{ path: \"{}\", symbol: \"checkpoint_rolback\" }}", p),
            &workers,
        )
        .unwrap_err();
        assert!(
            err.contains("Did you mean:"),
            "fuzzy lookup must list suggestions: {err}"
        );
        assert!(
            err.contains("checkpoint_rollback (L1)"),
            "closest substring candidate must lead the list: {err}"
        );
        let list = err.split("Did you mean: ").nth(1).unwrap_or("");
        assert!(list.split(", ").count() <= 5, "too many suggestions: {err}");
        assert!(list.matches(" (L").count() >= 2, "expected ranked candidates: {err}");

        let err = execute_command(
            &format!("read_file {{ path: \"{}\", symbol: \"Roleback\" }}", p),
            &workers,
        )
        .unwrap_err();
        assert!(err.contains("Did you mean:"), "{err}");
        assert!(err.contains("checkpoint_rollback (L1)"), "{err}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn read_only_blocks_mutating_commands() {
        if std::env::var("ZTMCP_RO_CHILD").ok().as_deref() == Some("1") {
            let workers = TaskManager::default();
            let expected = "PermissionDenied: ztmcp is running in read-only mode";
            for cmd in [
                r#"edit_file { path: "/tmp/x", target: "a", replacement: "b" }"#,
                r#"run_cmd { cmd: "echo should-not-run" }"#,
                r#"spawn_task { cmd: "echo should-not-spawn" }"#,
                r#"pg_dump { url: "postgres://x", out_file: "/tmp/x" }"#,
                r#"mcp_call { server: "x", tool: "y", args: {} }"#,
            ] {
                let err = execute_command(cmd, &workers)
                    .expect_err("mutating command must be blocked in read-only mode");
                assert_eq!(err, expected, "cmd={cmd}");
            }
            let allowed = execute_command(
                r#"read_file { path: "Cargo.toml", start_line: 1, end_line: 2 }"#,
                &workers,
            )
            .expect("read_file must remain available in read-only mode");
            assert!(allowed.contains("name = \"ztmcp\""), "{allowed}");
            return;
        }

        let exe = std::env::current_exe().expect("current test executable");
        let status = std::process::Command::new(exe)
            .args([
                "--exact",
                "tools::tests::read_only_blocks_mutating_commands",
                "--nocapture",
            ])
            .env("ZTMCP_RO_CHILD", "1")
            .env("ZTMCP_READ_ONLY", "1")
            .status()
            .expect("spawn isolated read-only test child");
        assert!(status.success(), "read-only child test failed");
    }

    #[test]
    fn load_cat_gui_lists_all_nine_tools() {
        let workers = TaskManager::default();
        let out = execute_command(r#"load_cat { cat: "gui" }"#, &workers)
            .expect("load_cat gui must be known");
        assert!(!out.contains("Unknown category"), "{out}");
        for signature in [
            "- gui_windows {}",
            "- gui_focus { app: String }",
            "- gui_inspect {",
            "- gui_ocr {",
            "- gui_click {",
            "- gui_type {",
            "- gui_key {",
            "- gui_scroll {",
            "- gui_clipboard {",
        ] {
            assert!(out.contains(signature), "missing {signature}: {out}");
        }
    }

    #[test]
    fn load_cat_unknown_category_lists_gui_as_available() {
        let workers = TaskManager::default();
        let out = execute_command(r#"load_cat { cat: "nope" }"#, &workers).unwrap();
        assert!(out.contains("Unknown category 'nope'"), "{out}");
        assert!(out.contains("gui"), "{out}");
    }

}

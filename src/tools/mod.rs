use crate::guard::guard_output;
use crate::worker::TaskManager;
use std::fs;
use std::process::Command;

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
            "edit_file" | "run_cmd" | "spawn_task" | "pg_dump" | "mcp_call"
        )
    {
        return Err("PermissionDenied: ztmcp is running in read-only mode".to_string());
    }

    let output = match name {
        "read_file" => {
            let path = extract_field(args_str, "path").ok_or("Missing field: path")?;
            let start = extract_usize(args_str, "start_line").unwrap_or(1).max(1);
            let end = extract_usize(args_str, "end_line").unwrap_or(start + 120);
            let content = fs::read_to_string(&path).map_err(|e| e.to_string())?;
            read_file_window(&content, start, end)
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
            let out = Command::new("sh").arg("-c").arg(&cmd).output().map_err(|e| e.to_string())?;
            format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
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
            "web" => "Web: web_fetch { url: String, query: String }; web_search { query: String } -> searches the web (Bing RSS by default, or SearXNG via ZTMCP_SEARCH_URL) and returns top URLs + snippets in <untrusted_web_content>".to_string(),
            "git" => "Git: run_cmd { cmd: \"git status -s\" }".to_string(),
            "sys" => "SYS: run_cmd { cmd: String }, spawn_task { cmd: String }, task_status { id: String }".to_string(),
            "net" => "NET: web_fetch { url: String, query: String }".to_string(),
            "fs" => "FS: code_outline { path: String, depth: Int }, code_search { path: String, query: String, mode?: \"hybrid\"|\"literal\", scope?: \"all\"|\"defs\"|\"refs\", refresh?: Bool }, read_file { path: String, start_line: Int, end_line: Int }".to_string(),
            "mcp" => {
                let list = crate::mcp_mux::list_mcp_servers()?;
                format!(
                    "{}\nUse load_cat {{ cat: \"mcp:<server>\" }} and mcp_call {{ server: String, tool: String, args: JsonObj, filter: String }}",
                    list
                )
            }
            cat if cat.starts_with("mcp:") => crate::mcp_mux::describe_mcp_server(&cat[4..])?,
            other => format!("Unknown category '{}'. Available: db, web, git, sys, net, fs, mcp", other),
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
        "pg_dump" => {
            let url = extract_field(args_str, "url").ok_or("Missing field: url")?;
            let out_file = extract_field(args_str, "out_file").ok_or("Missing field: out_file")?;
            let st = Command::new("pg_dump").arg(&url).arg("-f").arg(&out_file).status().map_err(|e| e.to_string())?;
            if st.success() { format!("Exported to {}", out_file) } else { return Err("pg_dump failed".into()); }
        }
        #[cfg(feature = "web-rag")]
        "web_fetch" => {
            let url = extract_field(args_str, "url").ok_or("Missing field: url")?;
            let query = extract_field(args_str, "query").unwrap_or_default();
            #[cfg(all(feature = "web-rag", feature = "zero-text"))]
            let output = crate::zero_text::harness::run_live_web_fetch_zero_text(&url, &query)?;
            #[cfg(all(feature = "web-rag", not(feature = "zero-text")))]
            let output = crate::obscura::fetch_and_filter_blocking(&url, &query)?;
            output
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

fn read_file_window(content: &str, start: usize, end: usize) -> String {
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
        if out.len() + rendered.len() + 1 > READ_FILE_MAX_BYTES {
            if out.is_empty() {
                let mut cut = READ_FILE_MAX_BYTES.min(rendered.len());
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

fn extract_field(args: &str, key: &str) -> Option<String> {
    let raw = extract_raw_field(args, key)?;
    let raw = raw.trim();
    if raw.is_empty() {
        return None;
    }
    if raw.starts_with('"') {
        if let Ok(parsed) = serde_json::from_str::<String>(raw) {
            return Some(parsed);
        }
        return Some(raw.trim_matches('"').to_string());
    }
    Some(raw.to_string())
}

fn extract_usize(args: &str, key: &str) -> Option<usize> {
    let rest = args[args.find(&format!("{}:", key))? + key.len() + 1..].trim_start();
    rest.chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().ok()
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
    let raw = extract_raw_field(args, key)?;
    let raw = raw.trim();
    if raw.starts_with('"') {
        if let Ok(parsed) = serde_json::from_str::<String>(raw) {
            return Some(parsed);
        }
        return Some(raw.trim_matches('"').to_string());
    }
    Some(raw.to_string())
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
                serde_json::from_str::<String>(trimmed)
                    .map_err(|e| format!("Invalid MCP args string: {}", e))
            } else {
                Ok(normalize_compact_json(trimmed))
            }
        }
    }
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
            i += 1;
            let mut escaped = false;
            while i < bytes.len() {
                let b = bytes[i];
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            let unescaped = serde_json::from_str::<String>(&args[start..i])
                .unwrap_or_else(|_| args[start + 1..i.saturating_sub(1)].to_string());
            key_name = unescaped;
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
            if i < bytes.len() && bytes[i] == b',' {
                i += 1;
                continue;
            }
            return None;
        }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let val_start = i;
        let mut depth = 0usize;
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
                b'{' | b'[' => depth += 1,
                b'}' if depth > 0 => depth -= 1,
                b']' if depth > 0 => depth -= 1,
                b',' if depth == 0 => break,
                b'}' if depth == 0 => break,
                _ => {}
            }
            i += 1;
        }
        let raw = args[val_start..i].trim().to_string();
        if key_name == key {
            return Some(raw);
        }
        if i < bytes.len() && bytes[i] == b',' {
            i += 1;
            continue;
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

}

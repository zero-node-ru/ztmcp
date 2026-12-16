use crate::guard::guard_output;
use crate::worker::TaskManager;
use std::fs;
use std::process::Command;

pub fn execute_command(raw_cmd: &str, workers: &TaskManager) -> Result<String, String> {
    let trimmed = raw_cmd.trim();
    let (name, args_str) = match trimmed.find('{') {
        Some(idx) => (trimmed[..idx].trim(), trimmed[idx..].trim()),
        None => (trimmed, "{}"),
    };

    let output = match name {
        "read_file" => {
            let path = extract_field(args_str, "path").ok_or("Missing field: path")?;
            let start = extract_usize(args_str, "start_line").unwrap_or(1).max(1);
            let end = extract_usize(args_str, "end_line").unwrap_or(start + 120);
            let content = fs::read_to_string(&path).map_err(|e| e.to_string())?;
            content
                .lines()
                .enumerate()
                .skip(start - 1)
                .take(end.saturating_sub(start) + 1)
                .map(|(i, l)| format!("{}: {}", i + 1, l))
                .collect::<Vec<_>>()
                .join("\n")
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
            "web" => "Web: web_fetch { url: String, query: String }".to_string(),
            "git" => "Git: run_cmd { cmd: \"git status -s\" }".to_string(),
            "sys" => "SYS: run_cmd { cmd: String }, spawn_task { cmd: String }, task_status { id: String }".to_string(),
            "net" => "NET: web_fetch { url: String, query: String }".to_string(),
            "fs" => "FS: code_outline { path: String, depth: Int }, code_search { path: String, query: String }, read_file { path: String, start_line: Int, end_line: Int }".to_string(),
            other => format!("Unknown category '{}'. Available: db, web, git, sys, net, fs", other),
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
            crate::fs_rag::code_search(&path, &query)?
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
        _ => return Err(format!("Unknown command: {}", name)),
    };

    Ok(guard_output(&output))
}

fn extract_field(args: &str, key: &str) -> Option<String> {
    let rest = args[args.find(&format!("{}:", key))? + key.len() + 1..].trim_start();
    let inner = rest.strip_prefix('"')?;
    Some(inner[..inner.find('"')?].to_string())
}

fn extract_usize(args: &str, key: &str) -> Option<usize> {
    let rest = args[args.find(&format!("{}:", key))? + key.len() + 1..].trim_start();
    rest.chars().take_while(|c| c.is_ascii_digit()).collect::<String>().parse().ok()
}

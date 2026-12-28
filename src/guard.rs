use std::collections::{HashSet, VecDeque};
use std::fs;
use std::path::Path;
use uuid::Uuid;

const SPILL_THRESHOLD_BYTES: usize = 4200;
const MIN_SPILL_THRESHOLD_BYTES: usize = 1200;

fn parse_spill_threshold(raw: Option<&str>) -> usize {
    raw.and_then(|value| value.trim().parse::<usize>().ok())
        .map(|value| value.max(MIN_SPILL_THRESHOLD_BYTES))
        .unwrap_or(SPILL_THRESHOLD_BYTES)
}

fn spill_threshold_bytes() -> usize {
    let raw = std::env::var("ZTMCP_SPILL_BYTES").ok();
    parse_spill_threshold(raw.as_deref())
}

const GUI_READONLY_MAX_REPEATS: usize = 4;

fn command_name(normalized: &str) -> &str {
    normalized
        .split('{')
        .next()
        .unwrap_or("")
        .trim()
}

fn is_gui_mutating_command(name: &str) -> bool {
    matches!(name, "gui_click" | "gui_type" | "gui_key" | "gui_focus")
}

fn is_gui_readonly_command(name: &str) -> bool {
    matches!(name, "gui_windows" | "gui_inspect" | "gui_ocr")
}

pub struct LoopGuard {
    exact_history: HashSet<String>,
    recent_window: VecDeque<String>,
    consecutive_errors: usize,
    gui_readonly_repeat: Option<(String, usize)>,
}

impl LoopGuard {
    pub fn new() -> Self {
        Self {
            exact_history: HashSet::new(),
            recent_window: VecDeque::with_capacity(8),
            consecutive_errors: 0,
            gui_readonly_repeat: None,
        }
    }

    /// A mutating GUI action changes the screen, so previous read-only polls
    /// (`gui_windows` / `gui_inspect` / `gui_ocr`) must become callable again.
    pub fn reset_gui_readonly_history(&mut self) {
        self.gui_readonly_repeat = None;
        self.exact_history
            .retain(|cmd| !is_gui_readonly_command(command_name(cmd)));
        self.recent_window
            .retain(|cmd| !is_gui_readonly_command(command_name(cmd)));
    }

    pub fn check_and_record(&mut self, cmd: &str) -> Result<(), String> {
        let normalized = cmd.split_whitespace().collect::<Vec<_>>().join(" ");
        let name = command_name(&normalized).to_string();

        if is_gui_readonly_command(&name) {
            if self.consecutive_errors >= 3 {
                self.consecutive_errors = 0;
                return Err("LoopGuard circuit breaker tripped after 3 consecutive errors; retry with correct syntax.".to_string());
            }
            let repeats = match &self.gui_readonly_repeat {
                Some((last, count)) if last == &normalized => *count + 1,
                _ => 1,
            };
            if repeats > GUI_READONLY_MAX_REPEATS {
                return Err(format!(
                    "LoopGuard blocked repeated GUI poll (>{} identical calls in a row): {}",
                    GUI_READONLY_MAX_REPEATS, normalized
                ));
            }
            self.gui_readonly_repeat = Some((normalized.clone(), repeats));
            if self.recent_window.len() == 8 {
                self.recent_window.pop_front();
            }
            self.recent_window.push_back(normalized);
            return Ok(());
        }

        if self.exact_history.contains(&normalized) {
            return Err(format!("LoopGuard blocked exact duplicate call: {}", normalized));
        }
        if self.recent_window.len() >= 4 {
            let n = self.recent_window.len();
            if self.recent_window[n - 2] == normalized && self.recent_window[n - 4] == normalized {
                return Err("LoopGuard blocked A->B->A->B oscillation loop.".to_string());
            }
        }
        if self.consecutive_errors >= 3 {
            // Trip for one turn so a malformed-argument streak cannot latch the
            // session forever; the next call gets a fresh chance.
            self.consecutive_errors = 0;
            return Err("LoopGuard circuit breaker tripped after 3 consecutive errors; retry with correct syntax.".to_string());
        }
        if self.recent_window.len() == 8 {
            self.recent_window.pop_front();
        }
        self.recent_window.push_back(normalized.clone());
        self.exact_history.insert(normalized);
        if is_gui_mutating_command(&name) {
            self.reset_gui_readonly_history();
        }
        Ok(())
    }

    pub fn record_outcome(&mut self, is_err: bool) {
        if is_err {
            self.consecutive_errors += 1;
        } else {
            self.consecutive_errors = 0;
        }
    }
}

pub fn guard_output(output: &str) -> String {
    let threshold = spill_threshold_bytes();
    if output.len() <= threshold {
        return output.to_string();
    }
    let tmp_dir = std::env::current_dir()
        .map(|cwd| cwd.join(".tmcp_tmp"))
        .unwrap_or_else(|_| Path::new(".tmcp_tmp").to_path_buf());
    let _ = fs::create_dir_all(&tmp_dir);
    let file_path = tmp_dir.join(format!("{}.out", Uuid::new_v4()));
    if fs::write(&file_path, output).is_ok() {
        let head: String = output.chars().take(600).collect();
        let tail: String = output.chars().rev().take(400).collect::<String>().chars().rev().collect();
        format!(
            "[Output spilled ({} bytes) -> {} | inspect via read_file]\n--- HEAD ---\n{}\n--- TAIL ---\n{}",
            output.len(),
            file_path.display(),
            head,
            tail
        )
    } else {
        output.chars().take(threshold).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spill_threshold_is_4200_bytes() {
        assert_eq!(SPILL_THRESHOLD_BYTES, 4200);
    }

    #[test]
    fn spill_threshold_env_parses_and_clamps_to_1200() {
        assert_eq!(parse_spill_threshold(None), 4200);
        assert_eq!(parse_spill_threshold(Some("")), 4200);
        assert_eq!(parse_spill_threshold(Some("invalid")), 4200);
        assert_eq!(parse_spill_threshold(Some("2000")), 2000);
        assert_eq!(parse_spill_threshold(Some("500")), 1200);
    }

    #[test]
    fn spill_threshold_env_override_controls_guard_output() {
        if std::env::var("ZTMCP_SPILL_CHILD").ok().as_deref() == Some("1") {
            assert_eq!(spill_threshold_bytes(), 1500);
            let kept = guard_output(&"a".repeat(1500));
            assert!(!kept.contains("Output spilled"), "{kept}");
            let spilled = guard_output(&"b".repeat(1501));
            assert!(spilled.contains("Output spilled (1501 bytes)"), "{spilled}");
            if let Some(path) = spilled
                .lines()
                .next()
                .and_then(|line| line.split("-> ").nth(1))
                .and_then(|rest| rest.split(" |").next())
            {
                let _ = fs::remove_file(path);
            }
            return;
        }
        let exe = std::env::current_exe().expect("current test executable");
        let status = std::process::Command::new(exe)
            .args([
                "--exact",
                "guard::tests::spill_threshold_env_override_controls_guard_output",
                "--nocapture",
            ])
            .env("ZTMCP_SPILL_CHILD", "1")
            .env("ZTMCP_SPILL_BYTES", "1500")
            .status()
            .expect("spawn isolated spill env test");
        assert!(status.success(), "spill env child test failed");
    }

    #[test]
    fn guard_output_keeps_3900_bytes_inline() {
        let payload = "a".repeat(3900);
        let out = guard_output(&payload);
        assert_eq!(out.len(), 3900);
        assert!(!out.contains("Output spilled"), "unexpected spill: {out}");
    }

    #[test]
    fn guard_output_keeps_up_to_4200_bytes_inline() {
        let payload = "a".repeat(SPILL_THRESHOLD_BYTES);
        let out = guard_output(&payload);
        assert_eq!(out.len(), SPILL_THRESHOLD_BYTES);
        assert!(!out.contains("Output spilled"), "unexpected spill: {out}");
    }

    #[test]
    fn guard_output_spills_over_4201_bytes() {
        let payload = "b".repeat(4201);
        let out = guard_output(&payload);
        let expected = format!("Output spilled ({} bytes)", 4201);
        assert!(out.contains(&expected), "{out}");
        assert!(out.contains(".tmcp_tmp"), "{out}");
        assert!(out.contains("--- HEAD ---"), "{out}");
        assert!(out.contains("--- TAIL ---"), "{out}");
        let path = out
            .lines()
            .next()
            .and_then(|line| line.split("-> ").nth(1))
            .and_then(|rest| rest.split(" |").next())
            .unwrap_or("");
        if !path.is_empty() {
            let _ = fs::remove_file(path);
        }
    }

    #[test]
    fn circuit_breaker_recovers_after_one_blocked_turn() {
        let mut guard = LoopGuard::new();
        for i in 0..3 {
            guard.check_and_record(&format!("bad_call {i}")).unwrap();
            guard.record_outcome(true);
        }
        assert!(guard.check_and_record("retry_call").is_err());
        assert!(guard.check_and_record("retry_call").is_ok());
    }

    #[test]
    fn guard_output_spills_over_threshold_bytes() {
        let payload = "b".repeat(SPILL_THRESHOLD_BYTES + 1);
        let out = guard_output(&payload);
        let expected = format!("Output spilled ({} bytes)", SPILL_THRESHOLD_BYTES + 1);
        assert!(out.contains(&expected), "{out}");
        assert!(out.contains("--- HEAD ---"), "{out}");
        assert!(out.contains("--- TAIL ---"), "{out}");
        let path = out
            .lines()
            .next()
            .and_then(|line| line.split("-> ").nth(1))
            .and_then(|rest| rest.split(" |").next())
            .unwrap_or("");
        if !path.is_empty() {
            let _ = fs::remove_file(path);
        }
    }
    #[test]
    fn guard_output_spill_file_preserves_full_untrusted_wrapper() {
        let payload = format!(
            "<untrusted_web_content source=\"https://example.test/\">\n{}\n</untrusted_web_content>",
            "z".repeat(SPILL_THRESHOLD_BYTES + 2000)
        );
        let out = guard_output(&payload);
        assert!(out.contains("Output spilled"), "{out}");
        let path = out
            .lines()
            .next()
            .and_then(|line| line.split("-> ").nth(1))
            .and_then(|rest| rest.split(" |").next())
            .expect("spill path");
        let content = fs::read_to_string(path).expect("read spill file");
        assert_eq!(content, payload);
        assert!(content.starts_with("<untrusted_web_content source=\"https://example.test/\">"));
        assert!(content.ends_with("</untrusted_web_content>"));
        let _ = fs::remove_file(path);
    }

    #[test]
    fn gui_readonly_allows_four_identical_polls_then_blocks() {
        let mut guard = LoopGuard::new();
        for i in 1..=4 {
            assert!(
                guard.check_and_record(r#"gui_windows {}"#).is_ok(),
                "poll {i} should be allowed"
            );
        }
        let err = guard
            .check_and_record(r#"gui_windows {}"#)
            .expect_err("5th identical GUI poll must be blocked");
        assert!(err.contains("repeated GUI poll"), "{err}");
        assert!(guard.check_and_record(r#"gui_inspect { app: "gedit" }"#).is_ok());
        assert!(guard.check_and_record(r#"gui_ocr { query: "list all" }"#).is_ok());
    }

    #[test]
    fn gui_mutating_actions_reset_readonly_poll_counter() {
        for mutation in [
            r#"gui_click { x: 10, y: 20 }"#,
            r#"gui_key { combo: "Ctrl+S" }"#,
            r#"gui_focus { app: "gedit" }"#,
        ] {
            let mut guard = LoopGuard::new();
            for _ in 0..4 {
                assert!(guard.check_and_record(r#"gui_inspect { app: "gedit" }"#).is_ok());
            }
            assert!(guard.check_and_record(r#"gui_inspect { app: "gedit" }"#).is_err());
            assert!(guard.check_and_record(mutation).is_ok(), "{mutation}");
            assert!(
                guard.check_and_record(r#"gui_inspect { app: "gedit" }"#).is_ok(),
                "read-only GUI poll must be allowed after {mutation}"
            );
        }
    }

    #[test]
    fn non_gui_exact_duplicate_is_still_blocked() {
        let mut guard = LoopGuard::new();
        assert!(guard.check_and_record("read_file { path: \"a\" }").is_ok());
        let err = guard
            .check_and_record("read_file { path: \"a\" }")
            .expect_err("non-GUI duplicate must stay blocked");
        assert!(err.contains("exact duplicate"), "{err}");
    }

}

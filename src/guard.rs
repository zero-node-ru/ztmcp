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

/// Emergency dead-loop guard for GUI automation. Repeated GUI actions are
/// legitimate (Tab/arrow navigation, clicking "Next" in installers, polling
/// OCR/AT-SPI while a page loads), so duplicate blocking is disabled for all
/// `gui_*` tools. Only 30 identical consecutive `gui_*` calls are stopped.
const GUI_MAX_IDENTICAL_REPEATS: usize = 30;

fn command_name(normalized: &str) -> &str {
    normalized
        .split('{')
        .next()
        .unwrap_or("")
        .trim()
}

fn is_gui_command(name: &str) -> bool {
    name.starts_with("gui_")
}

pub struct LoopGuard {
    exact_history: HashSet<String>,
    recent_window: VecDeque<String>,
    consecutive_errors: usize,
    gui_repeat: Option<(String, usize)>,
}

impl LoopGuard {
    pub fn new() -> Self {
        Self {
            exact_history: HashSet::new(),
            recent_window: VecDeque::with_capacity(8),
            consecutive_errors: 0,
            gui_repeat: None,
        }
    }

    pub fn check_and_record(&mut self, cmd: &str) -> Result<(), String> {
        let normalized = cmd.split_whitespace().collect::<Vec<_>>().join(" ");
        let name = command_name(&normalized).to_string();

        if is_gui_command(&name) {
            if self.consecutive_errors >= 3 {
                self.consecutive_errors = 0;
                return Err("LoopGuard circuit breaker tripped after 3 consecutive errors; retry with correct syntax.".to_string());
            }
            let repeats = match &self.gui_repeat {
                Some((last, count)) if last == &normalized => *count + 1,
                _ => 1,
            };
            if repeats >= GUI_MAX_IDENTICAL_REPEATS {
                return Err(format!(
                    "LoopGuard blocked repeated GUI call ({} identical calls in a row): {}",
                    GUI_MAX_IDENTICAL_REPEATS, normalized
                ));
            }
            self.gui_repeat = Some((normalized, repeats));
            return Ok(());
        }
        // Any non-GUI action breaks a consecutive GUI run.
        self.gui_repeat = None;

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
    fn gui_repeated_calls_are_free_up_to_emergency_threshold() {
        for command in [
            r#"gui_key { combo: "Tab" }"#,
            r#"gui_key { combo: "BackSpace" }"#,
            r#"gui_click { x: 10, y: 20 }"#,
            r#"gui_inspect { app: "gedit" }"#,
            r#"gui_ocr { query: "list all" }"#,
            r#"gui_windows {}"#,
        ] {
            let mut guard = LoopGuard::new();
            for i in 1..=20 {
                assert!(
                    guard.check_and_record(command).is_ok(),
                    "{command} repeat {i} should be allowed"
                );
            }
            for i in 21..=29 {
                assert!(
                    guard.check_and_record(command).is_ok(),
                    "{command} repeat {i} should still be allowed"
                );
            }
            let err = guard
                .check_and_record(command)
                .expect_err("30th identical GUI call must trip emergency guard");
            assert!(err.contains("30 identical calls in a row"), "{err}");
            assert!(guard.check_and_record(r#"gui_key { combo: "Enter" }"#).is_ok());
        }
    }

    #[test]
    fn gui_alternating_actions_and_non_gui_break_reset_repeat_counter() {
        let mut guard = LoopGuard::new();
        for _ in 0..20 {
            assert!(guard.check_and_record(r#"gui_key { combo: "Tab" }"#).is_ok());
            assert!(guard.check_and_record(r#"gui_click { x: 1, y: 2 }"#).is_ok());
            assert!(guard.check_and_record(r#"gui_key { combo: "Tab" }"#).is_ok());
        }
        // A different action resets the consecutive identical GUI count.
        for _ in 0..29 {
            assert!(guard.check_and_record(r#"gui_key { combo: "Down" }"#).is_ok());
        }
        assert!(guard.check_and_record("load_cat { cat: \"gui\" }").is_ok());
        for _ in 0..29 {
            assert!(guard.check_and_record(r#"gui_key { combo: "Down" }"#).is_ok());
        }
        assert!(guard.check_and_record(r#"gui_key { combo: "Down" }"#).is_err());
    }

    #[test]
    fn non_gui_exact_duplicate_is_still_blocked() {
        for command in [
            r#"read_file { path: "a" }"#,
            r#"web_fetch { url: "https://example.test", query: "x" }"#,
            r#"web_search { query: "rust" }"#,
            r#"code_search { path: ".", query: "guard" }"#,
        ] {
            let mut guard = LoopGuard::new();
            assert!(guard.check_and_record(command).is_ok());
            let err = guard
                .check_and_record(command)
                .expect_err("non-GUI duplicate must stay blocked");
            assert!(err.contains("exact duplicate"), "{err}");
        }
    }

}

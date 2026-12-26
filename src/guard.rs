use std::collections::{HashSet, VecDeque};
use std::fs;
use std::path::Path;
use uuid::Uuid;

const SPILL_THRESHOLD_BYTES: usize = 4200;

pub struct LoopGuard {
    exact_history: HashSet<String>,
    recent_window: VecDeque<String>,
    consecutive_errors: usize,
}

impl LoopGuard {
    pub fn new() -> Self {
        Self {
            exact_history: HashSet::new(),
            recent_window: VecDeque::with_capacity(8),
            consecutive_errors: 0,
        }
    }

    pub fn check_and_record(&mut self, cmd: &str) -> Result<(), String> {
        let normalized = cmd.split_whitespace().collect::<Vec<_>>().join(" ");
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
    if output.len() <= SPILL_THRESHOLD_BYTES {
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
        output.chars().take(SPILL_THRESHOLD_BYTES).collect()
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

}

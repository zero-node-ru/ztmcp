use std::collections::{HashSet, VecDeque};
use std::fs;
use std::path::Path;
use uuid::Uuid;

const SPILL_THRESHOLD_BYTES: usize = 2048;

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
            return Err("LoopGuard circuit breaker tripped after 3 consecutive errors.".to_string());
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
    let tmp_dir = Path::new(".tmcp_tmp");
    let _ = fs::create_dir_all(tmp_dir);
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

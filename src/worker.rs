use std::collections::HashMap;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use uuid::Uuid;

#[derive(Clone, Debug)]
pub enum TaskState {
    Running,
    Finished(String),
    Failed(String),
}

#[derive(Clone, Default)]
pub struct TaskManager {
    tasks: Arc<Mutex<HashMap<String, TaskState>>>,
}

impl TaskManager {
    pub fn spawn_shell(&self, cmd: String) -> String {
        let id = Uuid::new_v4().to_string()[..8].to_string();
        self.tasks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(id.clone(), TaskState::Running);
        let tasks_ref = Arc::clone(&self.tasks);
        let task_id = id.clone();

        // Use an OS thread instead of `tokio::spawn`: `spawn_task` also runs
        // from the synchronous `--mcp-server` worker threads, where no Tokio
        // runtime context exists.
        thread::spawn(move || {
            let res = Command::new("sh")
                .arg("-c")
                .arg(&cmd)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .output();

            let state = match res {
                Ok(out) => {
                    let combined = format!(
                        "{}{}",
                        String::from_utf8_lossy(&out.stdout),
                        String::from_utf8_lossy(&out.stderr)
                    );
                    if out.status.success() {
                        TaskState::Finished(combined)
                    } else {
                        TaskState::Failed(combined)
                    }
                }
                Err(e) => TaskState::Failed(e.to_string()),
            };
            tasks_ref
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(task_id, state);
        });

        id
    }

    pub fn status(&self, id: &str) -> String {
        let tasks = self
            .tasks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match tasks.get(id) {
            Some(TaskState::Running) => format!("Task {} is still running.", id),
            Some(TaskState::Finished(out)) => format!("Task {} FINISHED:\n{}", id, out),
            Some(TaskState::Failed(err)) => format!("Task {} FAILED:\n{}", id, err),
            None => format!("Unknown task_id: {}", id),
        }
    }
}

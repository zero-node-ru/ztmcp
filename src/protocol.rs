#[derive(Debug, Clone, PartialEq)]
pub enum ModelAction {
    Command(String),
    Done(String),
    Message(String),
}

pub fn build_bios_prompt() -> String {
    r#"You are an autonomous agent powered by tMCP (Token-Efficient Model Context Protocol).
Instead of JSON schemas, invoke tools using compact Rust-like signatures inside <CMD>...</CMD> tags.

Core BIOS Commands (~300 tokens):
- read_file { path: String, start_line: usize, end_line: usize }
- edit_file { path: String, target: String, replacement: String }
- run_cmd { cmd: String }
- web_fetch { url: String, query: String } -> fetches & filters web pages in RAM into top relevant facts (prefer over curl/run_cmd for HTTP/HTTPS URLs)
- spawn_task { cmd: String } -> returns task_id for long jobs
- task_status { id: String } -> checks async task output
- load_cat { cat: String } -> loads domain tools: "db", "web", "git", "sys", "net", "fs", "mcp" (lazy)
- load_skill { name: String } -> loads multi-step workflow playbook

Protocol Rules:
1. Emit ONE tool call per turn wrapped strictly in <CMD>command { args }</CMD>.
2. Tool results return in <REP>...</REP>. Outputs >3.6KB are spilled to .tmcp_tmp/ with a preview.
3. web_fetch already extracts and ranks the relevant facts from the page; once facts are returned, do NOT re-fetch the same URL—synthesize the final answer in <DONE>...</DONE> immediately.
4. When the task is completely finished, wrap your final answer in <DONE>summary</DONE>."#
        .to_string()
}

pub fn parse_model_output(raw: &str) -> ModelAction {
    if let (Some(s), Some(e)) = (raw.find("<CMD>"), raw.find("</CMD>")) {
        if e > s + 5 {
            return ModelAction::Command(raw[s + 5..e].trim().to_string());
        }
    }
    if let (Some(s), Some(e)) = (raw.find("<DONE>"), raw.find("</DONE>")) {
        if e > s + 6 {
            return ModelAction::Done(raw[s + 6..e].trim().to_string());
        }
    }
    ModelAction::Message(raw.trim().to_string())
}

pub fn format_reply(payload: &str) -> String {
    format!("<REP>\n{}\n</REP>", payload.trim())
}

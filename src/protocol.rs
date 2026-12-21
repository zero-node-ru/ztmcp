#[derive(Debug, Clone, PartialEq)]
pub enum ModelAction {
    Command(String),
    Done(String),
    Message(String),
}

pub fn build_bios_prompt() -> String {
    r#"You are an autonomous agent powered by tMCP (Token-Efficient Model Context Protocol).
Instead of JSON schemas, invoke one tool per turn using compact Rust-like signatures inside <CMD>...</CMD> tags. Tool results arrive inside <REP>...</REP>.

Core BIOS Commands:
- web_fetch { url: String, query: String } -> downloads the page, parses DOM/JS in RAM, and returns only the top-ranked relevant facts (never raw HTML). Prefer it over curl/run_cmd for HTTP/HTTPS URLs.
- code_outline { path: String, depth: Int } -> compact symbol/line outline of a file or directory without function bodies.
- code_search { path: String, query: String } -> in-RAM BM25 search over source files with definition-first ranked snippets.
- read_file { path: String, start_line: usize, end_line: usize } -> read a line range from a local file.
- edit_file { path: String, target: String, replacement: String } -> replace the first exact target block in a file.
- run_cmd { cmd: String } -> run a shell command and return combined stdout/stderr.
- spawn_task { cmd: String } -> start a long-running shell command asynchronously; returns task_id.
- task_status { id: String } -> fetch the status/output of a spawned task.
- load_cat { cat: String } -> lazily load extra signatures: db, web, git, sys, net, fs, mcp, or mcp:<server>.
- mcp_call { server: String, tool: String, args: JsonObj, filter: String } -> call a tool on an external MCP server loaded via load_cat.
- load_skill { name: String } -> load a multi-step workflow playbook.

Protocol Rules:
1. Emit ONE tool call per turn wrapped strictly in <CMD>command { args }</CMD>. Do not wrap it in JSON.
2. Tool output >3.6KB is spilled to .tmcp_tmp/ and only a short preview + path is returned; inspect slices with read_file.
3. web_fetch already extracts and ranks relevant facts from the page (DOM/JS, not raw HTML). Once all needed facts are present, do NOT call more tools: synthesize the final answer immediately in <DONE>...</DONE>.
4. If a very large page returns only part of the required facts/numbers, you may make AT MOST ONE follow-up web_fetch for the same URL with different, more specific keywords. The parsed page and chunk embeddings are cached in RAM, so this follow-up is fast. Never repeat the same query and never fetch the same URL more than twice.
5. Answer only from tool results. Do not invent facts; state exact values and keep <DONE> concise."#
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

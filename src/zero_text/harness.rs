//! End-to-end Tier 2 orchestration: `<|tool_open|>` snapshot -> Obscura/RAG
//! execution on `<|tool_exec|>` -> `BasaltHookAction` rollback on `<|tool_close|>`.

use super::{
    hash_recurrent_state, InterceptPhase, SharedRingBuffer, ValidatedTokenSlice,
    DEFAULT_MAX_BATCH_LEN, DEFAULT_VOCAB_SIZE, TOOL_CLOSE_ID, TOOL_EXEC_ID, TOOL_OPEN_ID,
};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpoilerCategory {
    Web,
    Fs,
    Db,
    Sys,
}

impl SpoilerCategory {
    pub fn header(self) -> &'static str {
        match self {
            SpoilerCategory::Web => "[WEB]",
            SpoilerCategory::Fs => "[FS]",
            SpoilerCategory::Db => "[DB]",
            SpoilerCategory::Sys => "[SYS]",
        }
    }

    pub fn as_u8(self) -> u8 {
        match self {
            SpoilerCategory::Web => 0,
            SpoilerCategory::Fs => 1,
            SpoilerCategory::Db => 2,
            SpoilerCategory::Sys => 3,
        }
    }

    pub fn from_u8(value: u8) -> Result<Self, String> {
        match value {
            0 => Ok(SpoilerCategory::Web),
            1 => Ok(SpoilerCategory::Fs),
            2 => Ok(SpoilerCategory::Db),
            3 => Ok(SpoilerCategory::Sys),
            other => Err(format!("unknown spoiler category byte: {}", other)),
        }
    }
}

/// Abstraction over a tokenizer. `ByteFallbackEncoder` is a dependency-free
/// fallback for tests; a native Basalt/Strata C++ tokenizer can implement this
/// trait (including custom control/spoiler token IDs) without changing harness
/// logic.
pub trait TokenEncoder: Send + Sync {
    fn encode_text(&self, text: &str) -> Vec<u32>;
    fn decode_text(&self, tokens: &[u32]) -> String;
    fn encode_bytes(&self, bytes: &[u8]) -> Vec<u32>;
    fn decode_bytes(&self, tokens: &[u32]) -> Vec<u8>;

    fn tool_open_token(&self) -> u32 {
        TOOL_OPEN_ID
    }

    fn tool_exec_token(&self) -> u32 {
        TOOL_EXEC_ID
    }

    fn tool_close_token(&self) -> u32 {
        TOOL_CLOSE_ID
    }

    /// Pre-tokenized spoiler header tokens pushed to the shared ring.
    fn spoiler_tokens(&self, category: SpoilerCategory) -> Vec<u32> {
        self.encode_text(category.header())
    }
}

/// Pure-Rust byte-level fallback encoder: UTF-8 bytes map directly to `u32`
/// token IDs `0..=255`. Control tokens use reserved IDs above that range.
#[derive(Debug, Default, Clone, Copy)]
pub struct ByteFallbackEncoder;

impl TokenEncoder for ByteFallbackEncoder {
    fn encode_text(&self, text: &str) -> Vec<u32> {
        text.as_bytes().iter().map(|b| *b as u32).collect()
    }

    fn decode_text(&self, tokens: &[u32]) -> String {
        let bytes: Vec<u8> = tokens
            .iter()
            .filter_map(|t| if *t <= u8::MAX as u32 { Some(*t as u8) } else { None })
            .collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn encode_bytes(&self, bytes: &[u8]) -> Vec<u32> {
        bytes.iter().map(|b| *b as u32).collect()
    }

    fn decode_bytes(&self, tokens: &[u32]) -> Vec<u8> {
        tokens
            .iter()
            .filter_map(|t| if *t <= u8::MAX as u32 { Some(*t as u8) } else { None })
            .collect()
    }
}

/// Binary snapshot of recurrent/linear layers (for example Gated DeltaNet).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeltaNetStateSnapshot {
    pub layer_states: Vec<u8>,
    pub state_hash: u64,
}

impl DeltaNetStateSnapshot {
    pub fn capture(layer_states: Vec<u8>) -> Self {
        let state_hash = hash_recurrent_state(&layer_states);
        Self {
            layer_states,
            state_hash,
        }
    }

    pub fn verify_hash(&self) -> bool {
        self.state_hash == hash_recurrent_state(&self.layer_states)
    }
}

/// Command that the Rust daemon emits for the C++ Basalt/Strata hook.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BasaltHookAction {
    RollbackAndPrefill {
        truncate_to_pos: usize,
        restored_state: DeltaNetStateSnapshot,
        fact_tokens_u32: Vec<u32>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolCommandKind {
    WebFetch { url: String, query: String },
    WebFilterHtml { html: String, query: String },
    LocalTool { command: String },
}

/// Length-prefixed binary command decoded on `<|tool_exec|>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryToolCommand {
    pub category: SpoilerCategory,
    pub kind: ToolCommandKind,
}

const COMMAND_MAGIC: [u8; 4] = *b"ZTMC";
const COMMAND_VERSION: u8 = 1;

const OP_WEB_FETCH: u8 = 1;
const OP_WEB_FILTER_HTML: u8 = 2;
const OP_LOCAL_TOOL: u8 = 3;

impl BinaryToolCommand {
    pub fn new(category: SpoilerCategory, kind: ToolCommandKind) -> Self {
        Self { category, kind }
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&COMMAND_MAGIC);
        buf.push(COMMAND_VERSION);
        buf.push(self.category.as_u8());
        match &self.kind {
            ToolCommandKind::WebFetch { url, query } => {
                buf.push(OP_WEB_FETCH);
                write_string(&mut buf, url);
                write_string(&mut buf, query);
            }
            ToolCommandKind::WebFilterHtml { html, query } => {
                buf.push(OP_WEB_FILTER_HTML);
                write_string(&mut buf, html);
                write_string(&mut buf, query);
            }
            ToolCommandKind::LocalTool { command } => {
                buf.push(OP_LOCAL_TOOL);
                write_string(&mut buf, command);
            }
        }
        buf
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 7 || bytes[0..4] != COMMAND_MAGIC {
            return Err("invalid binary command magic/header".to_string());
        }
        if bytes[4] != COMMAND_VERSION {
            return Err(format!("unsupported command version: {}", bytes[4]));
        }
        let category = SpoilerCategory::from_u8(bytes[5])?;
        let opcode = bytes[6];
        let mut cursor = 7usize;
        let kind = match opcode {
            OP_WEB_FETCH => {
                let url = read_string(bytes, &mut cursor)?;
                let query = read_string(bytes, &mut cursor)?;
                ToolCommandKind::WebFetch { url, query }
            }
            OP_WEB_FILTER_HTML => {
                let html = read_string(bytes, &mut cursor)?;
                let query = read_string(bytes, &mut cursor)?;
                ToolCommandKind::WebFilterHtml { html, query }
            }
            OP_LOCAL_TOOL => {
                let command = read_string(bytes, &mut cursor)?;
                ToolCommandKind::LocalTool { command }
            }
            other => return Err(format!("unknown command opcode: {}", other)),
        };
        if cursor != bytes.len() {
            return Err("trailing bytes in binary command".to_string());
        }
        Ok(Self { category, kind })
    }
}

fn write_string(buf: &mut Vec<u8>, value: &str) {
    let bytes = value.as_bytes();
    buf.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn read_string(bytes: &[u8], cursor: &mut usize) -> Result<String, String> {
    if *cursor + 4 > bytes.len() {
        return Err("truncated string length".to_string());
    }
    let len = u32::from_le_bytes([
        bytes[*cursor],
        bytes[*cursor + 1],
        bytes[*cursor + 2],
        bytes[*cursor + 3],
    ]) as usize;
    *cursor += 4;
    if *cursor + len > bytes.len() {
        return Err("truncated string payload".to_string());
    }
    let slice = &bytes[*cursor..*cursor + len];
    *cursor += len;
    String::from_utf8(slice.to_vec()).map_err(|e| format!("invalid UTF-8 argument: {}", e))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HarnessEvent {
    /// Normal verified token forwarded untouched.
    Forward(u32),
    /// `<|tool_open|>` captured KV/DeltaNet state and pushed spoiler tokens.
    Snapshot {
        pos_start: usize,
        snapshot: DeltaNetStateSnapshot,
        spoiler_tokens: Vec<u32>,
    },
    /// `<|tool_exec|>` decoded and ran a filtered tool in RAM.
    ToolExecuted {
        command: Option<BinaryToolCommand>,
        fact_tokens_u32: Vec<u32>,
    },
    /// `<|tool_close|>` produced the action for the C++ Basalt/Strata hook.
    HookAction(BasaltHookAction),
}

struct PendingTool {
    pos_start: usize,
    snapshot: DeltaNetStateSnapshot,
    command_tokens: Vec<u32>,
    fact_tokens: Vec<u32>,
}

/// End-to-end Tier 2 orchestrator connecting Obscura/RAG filtering with the
/// KV-cache + recurrent-state rollback protocol.
pub struct ZeroTextHarness {
    encoder: Arc<dyn TokenEncoder>,
    ring: SharedRingBuffer,
    phase: InterceptPhase,
    position: usize,
    layer_states: Vec<u8>,
    category: SpoilerCategory,
    vocab_size: u32,
    pending: Option<PendingTool>,
    last_action: Option<BasaltHookAction>,
    last_facts_text: String,
    last_budget_label: Option<String>,
    discarded_tokens: usize,
}

impl Default for ZeroTextHarness {
    fn default() -> Self {
        Self::new()
    }
}

impl ZeroTextHarness {
    pub fn new() -> Self {
        Self::with_encoder_and_ring(
            Arc::new(ByteFallbackEncoder),
            SharedRingBuffer::new(4096),
        )
    }

    pub fn with_encoder(encoder: Arc<dyn TokenEncoder>) -> Self {
        Self::with_encoder_and_ring(encoder, SharedRingBuffer::new(4096))
    }

    pub fn with_encoder_and_ring(
        encoder: Arc<dyn TokenEncoder>,
        ring: SharedRingBuffer,
    ) -> Self {
        Self {
            encoder,
            ring,
            phase: InterceptPhase::Idle,
            position: 0,
            layer_states: Vec::new(),
            category: SpoilerCategory::Web,
            vocab_size: DEFAULT_VOCAB_SIZE,
            pending: None,
            last_action: None,
            last_facts_text: String::new(),
            last_budget_label: None,
            discarded_tokens: 0,
        }
    }

    /// Budget marker of the last live `web_fetch`, e.g. `9/3000B`.
    pub fn last_budget_label(&self) -> Option<&str> {
        self.last_budget_label.as_deref()
    }

    pub fn encoder(&self) -> &Arc<dyn TokenEncoder> {
        &self.encoder
    }

    pub fn ring(&self) -> &SharedRingBuffer {
        &self.ring
    }

    pub fn phase(&self) -> InterceptPhase {
        self.phase
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn layer_states(&self) -> &[u8] {
        &self.layer_states
    }

    pub fn category(&self) -> SpoilerCategory {
        self.category
    }

    pub fn set_category(&mut self, category: SpoilerCategory) {
        self.category = category;
    }

    pub fn vocab_size(&self) -> u32 {
        self.vocab_size
    }

    pub fn set_vocab_size(&mut self, vocab_size: u32) {
        self.vocab_size = vocab_size;
    }

    /// Update the simulated engine state (KV position + DeltaNet layer bytes).
    pub fn set_engine_state(&mut self, position: usize, layer_states: Vec<u8>) {
        self.position = position;
        self.layer_states = layer_states;
    }

    pub fn last_hook_action(&self) -> Option<&BasaltHookAction> {
        self.last_action.as_ref()
    }

    pub fn last_facts_text(&self) -> &str {
        &self.last_facts_text
    }

    pub fn discarded_tokens(&self) -> usize {
        self.discarded_tokens
    }

    pub fn on_verified_token(&mut self, token: u32) -> Vec<HarnessEvent> {
        let open = self.encoder.tool_open_token();
        let exec = self.encoder.tool_exec_token();
        let close = self.encoder.tool_close_token();

        match self.phase {
            InterceptPhase::Idle => {
                if token == open {
                    let pos_start = self.position;
                    let snapshot = DeltaNetStateSnapshot::capture(self.layer_states.clone());
                    let spoiler_tokens = self.encoder.spoiler_tokens(self.category);
                    let _ = self.ring.write_batch(&spoiler_tokens);
                    self.pending = Some(PendingTool {
                        pos_start,
                        snapshot: snapshot.clone(),
                        command_tokens: Vec::new(),
                        fact_tokens: Vec::new(),
                    });
                    self.phase = InterceptPhase::ToolOpen;
                    vec![HarnessEvent::Snapshot {
                        pos_start,
                        snapshot,
                        spoiler_tokens,
                    }]
                } else if token == exec || token == close {
                    Vec::new()
                } else {
                    self.position += 1;
                    vec![HarnessEvent::Forward(token)]
                }
            }
            InterceptPhase::ToolOpen => {
                if token == exec {
                    self.execute_pending_tool()
                } else if token == close {
                    vec![self.close_pending_tool()]
                } else {
                    self.discarded_tokens += 1;
                    self.position += 1;
                    if let Some(pending) = self.pending.as_mut() {
                        pending.command_tokens.push(token);
                    }
                    Vec::new()
                }
            }
            InterceptPhase::ToolExec => {
                if token == close {
                    vec![self.close_pending_tool()]
                } else {
                    self.discarded_tokens += 1;
                    self.position += 1;
                    Vec::new()
                }
            }
        }
    }

    fn execute_pending_tool(&mut self) -> Vec<HarnessEvent> {
        self.phase = InterceptPhase::ToolExec;
        let Some(mut pending) = self.pending.take() else {
            return Vec::new();
        };

        let raw_bytes = self.encoder.decode_bytes(&pending.command_tokens);
        let (command, fact_text) = match BinaryToolCommand::decode(&raw_bytes) {
            Ok(cmd) => {
                self.category = cmd.category;
                let text = match self.execute_binary_command(&cmd) {
                    Ok(facts) => facts,
                    Err(err) => format!("ERROR: {}", err),
                };
                (Some(cmd), text)
            }
            Err(err) => (None, format!("ERROR: {}", err)),
        };

        let raw_fact_tokens = self.encoder.encode_text(&fact_text);
        let fact_tokens = match ValidatedTokenSlice::new(
            &raw_fact_tokens,
            self.vocab_size,
            DEFAULT_MAX_BATCH_LEN,
        ) {
            Ok(_) => raw_fact_tokens,
            Err(_) => Vec::new(),
        };
        let _ = self.ring.write_batch(&fact_tokens);
        pending.fact_tokens = fact_tokens.clone();
        self.last_facts_text = fact_text;
        self.pending = Some(pending);

        vec![HarnessEvent::ToolExecuted {
            command,
            fact_tokens_u32: fact_tokens,
        }]
    }

    fn execute_binary_command(&mut self, cmd: &BinaryToolCommand) -> Result<String, String> {
        match &cmd.kind {
            ToolCommandKind::WebFilterHtml { html, query } => {
                let facts = run_obscura_html(html, query)?;
                Ok(facts.join("\n"))
            }
            ToolCommandKind::WebFetch { url, query } => {
                let (facts, budget_label) = run_obscura_fetch(url, query)?;
                self.last_budget_label = budget_label;
                Ok(facts.join("\n"))
            }
            ToolCommandKind::LocalTool { command } => {
                let workers = crate::worker::TaskManager::default();
                crate::tools::execute_command(command, &workers)
            }
        }
    }

    fn close_pending_tool(&mut self) -> HarnessEvent {
        let Some(pending) = self.pending.take() else {
            let action = BasaltHookAction::RollbackAndPrefill {
                truncate_to_pos: self.position,
                restored_state: DeltaNetStateSnapshot::capture(self.layer_states.clone()),
                fact_tokens_u32: Vec::new(),
            };
            self.phase = InterceptPhase::Idle;
            self.last_action = Some(action.clone());
            return HarnessEvent::HookAction(action);
        };

        let fact_tokens_u32 = match ValidatedTokenSlice::new(
            &pending.fact_tokens,
            self.vocab_size,
            DEFAULT_MAX_BATCH_LEN,
        ) {
            Ok(_) => pending.fact_tokens.clone(),
            Err(_) => Vec::new(),
        };
        let action = BasaltHookAction::RollbackAndPrefill {
            truncate_to_pos: pending.pos_start,
            restored_state: pending.snapshot.clone(),
            fact_tokens_u32: fact_tokens_u32.clone(),
        };
        self.position = pending.pos_start + fact_tokens_u32.len();
        self.layer_states = pending.snapshot.layer_states;
        self.phase = InterceptPhase::Idle;
        self.last_action = Some(action.clone());
        HarnessEvent::HookAction(action)
    }

    pub fn process_verified_batch(&mut self, tokens: &[u32]) -> Vec<HarnessEvent> {
        if ValidatedTokenSlice::new(tokens, self.vocab_size, DEFAULT_MAX_BATCH_LEN).is_err() {
            return Vec::new();
        }
        let mut events = Vec::new();
        for &token in tokens {
            events.extend(self.on_verified_token(token));
        }
        events
    }
}

#[cfg(feature = "web-rag")]
fn run_obscura_html(html: &str, query: &str) -> Result<Vec<String>, String> {
    crate::obscura::browser::filter_html_facts_blocking(html, query, 5)
}

#[cfg(not(feature = "web-rag"))]
fn run_obscura_html(html: &str, query: &str) -> Result<Vec<String>, String> {
    let _ = (html, query);
    Err("web-rag feature is not enabled; Obscura extraction unavailable".to_string())
}

#[cfg(feature = "web-rag")]
fn run_obscura_fetch(
    url: &str,
    query: &str,
) -> Result<(Vec<String>, Option<String>), String> {
    let out = crate::obscura::browser::fetch_facts_adaptive_blocking(url, query)?;
    Ok((out.facts, Some(out.budget.label())))
}

#[cfg(not(feature = "web-rag"))]
fn run_obscura_fetch(
    url: &str,
    query: &str,
) -> Result<(Vec<String>, Option<String>), String> {
    let _ = (url, query);
    Err("web-rag feature is not enabled; Obscura fetch unavailable".to_string())
}

/// Telemetry from a live zero-text `web_fetch`, exposed for tests.
#[cfg(feature = "web-rag")]
#[derive(Debug, Clone)]
pub(crate) struct ZeroTextLiveTelemetry {
    pub discarded_u32: usize,
    pub fact_u32: usize,
    pub ring_u32: usize,
    pub ring_tokens: Vec<u32>,
    pub facts: String,
}

/// Run a live `web_fetch` as a token-level zero-text cycle: `<|tool_open|>`
/// pushes `[WEB]` into the ring, the binary command is executed under
/// `<|tool_exec|>`, a noise tail is discarded, and `<|tool_close|>` rolls the
/// KV/recurrent state back to position 0 with the clean fact tokens.
#[cfg(feature = "web-rag")]
pub fn run_live_web_fetch_zero_text(url: &str, query: &str) -> Result<String, String> {
    run_live_web_fetch_zero_text_impl(url, query).map(|(text, _)| text)
}

#[cfg(feature = "web-rag")]
pub(crate) fn run_live_web_fetch_zero_text_impl(
    url: &str,
    query: &str,
) -> Result<(String, ZeroTextLiveTelemetry), String> {
    let encoder = ByteFallbackEncoder;
    let ring = SharedRingBuffer::new(16_384);
    let mut harness =
        ZeroTextHarness::with_encoder_and_ring(Arc::new(encoder), ring.clone());
    harness.set_engine_state(0, b"live-mcp-session".to_vec());
    harness.set_category(SpoilerCategory::Web);

    let command = BinaryToolCommand::new(
        SpoilerCategory::Web,
        ToolCommandKind::WebFetch {
            url: url.to_string(),
            query: query.to_string(),
        },
    );
    let command_tokens = encoder.encode_bytes(&command.encode());

    let mut stream = Vec::with_capacity(command_tokens.len() + 8);
    stream.push(TOOL_OPEN_ID);
    stream.extend_from_slice(&command_tokens);
    stream.push(TOOL_EXEC_ID);
    // Garbage "logits" tail after the tool call: must be discarded, never
    // forwarded and never mixed into the facts. Keep IDs within vocab_size so
    // the batch still satisfies ValidatedTokenSlice.
    stream.extend_from_slice(&[0x0BAD, 0x0CAFE, 0x0F00D]);
    stream.push(TOOL_CLOSE_ID);

    let events = harness.process_verified_batch(&stream);
    if !events
        .iter()
        .any(|event| matches!(event, HarnessEvent::HookAction(_)))
    {
        return Err("zero-text harness did not emit a hook action".to_string());
    }

    let action = harness
        .last_hook_action()
        .cloned()
        .ok_or("zero-text harness produced no rollback action")?;
    let BasaltHookAction::RollbackAndPrefill {
        truncate_to_pos,
        restored_state,
        fact_tokens_u32,
    } = action;
    if truncate_to_pos != 0 {
        return Err(format!(
            "unexpected rollback position: {} (expected 0)",
            truncate_to_pos
        ));
    }
    if !restored_state.verify_hash() {
        return Err("restored recurrent state hash mismatch".to_string());
    }

    // Drain the shared ring: spoiler header first, then clean fact tokens.
    let mut ring_tokens = Vec::new();
    while let Some(token) = ring.try_pop() {
        ring_tokens.push(token);
    }
    let spoiler_tokens = encoder.spoiler_tokens(SpoilerCategory::Web);
    if !ring_tokens.starts_with(&spoiler_tokens) {
        return Err("shared ring does not start with the [WEB] spoiler".to_string());
    }
    let ring_facts = &ring_tokens[spoiler_tokens.len()..];
    if ring_facts != fact_tokens_u32.as_slice() {
        return Err("shared ring facts diverge from hook action facts".to_string());
    }
    let facts = encoder.decode_text(ring_facts);
    if facts.trim_start().starts_with("ERROR:") {
        return Err(facts.trim().to_string());
    }
    if facts.is_empty() {
        return Err("zero-text web_fetch produced no fact tokens".to_string());
    }

    let discarded_u32 = harness.discarded_tokens();
    let telemetry = ZeroTextLiveTelemetry {
        discarded_u32,
        fact_u32: fact_tokens_u32.len(),
        ring_u32: ring_tokens.len(),
        ring_tokens,
        facts: facts.clone(),
    };
    let budget_marker = harness
        .last_budget_label()
        .map(|label| format!(", budget={}", label))
        .unwrap_or_default();
    let wrapped_facts = crate::obscura::browser::wrap_untrusted_web_content(url, &facts);
    let text = format!(
        "web_fetch_zt {} (discarded_u32={}, fact_u32={}, ring_u32={}{}) query=\"{}\":\n{}",
        url,
        telemetry.discarded_u32,
        telemetry.fact_u32,
        telemetry.ring_u32,
        budget_marker,
        query,
        wrapped_facts
    );
    Ok((text, telemetry))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_fallback_encoder_roundtrips_text_and_binary() {
        let enc = ByteFallbackEncoder;
        let tokens = enc.encode_text("Rust [WEB]");
        assert_eq!(enc.decode_text(&tokens), "Rust [WEB]");
        let bytes = vec![0u8, 1, 2, 254, 255];
        assert_eq!(enc.decode_bytes(&enc.encode_bytes(&bytes)), bytes);
        assert_eq!(enc.spoiler_tokens(SpoilerCategory::Web), enc.encode_text("[WEB]"));
    }

    #[test]
    fn binary_tool_command_roundtrips_all_kinds() {
        let commands = vec![
            BinaryToolCommand::new(
                SpoilerCategory::Web,
                ToolCommandKind::WebFetch {
                    url: "https://example.test/a".into(),
                    query: "rust query".into(),
                },
            ),
            BinaryToolCommand::new(
                SpoilerCategory::Web,
                ToolCommandKind::WebFilterHtml {
                    html: "<html><body>hello</body></html>".into(),
                    query: "hello".into(),
                },
            ),
            BinaryToolCommand::new(
                SpoilerCategory::Sys,
                ToolCommandKind::LocalTool {
                    command: "run_cmd { cmd: \"echo hi\" }".into(),
                },
            ),
        ];
        for cmd in commands {
            let encoded = cmd.encode();
            assert_eq!(BinaryToolCommand::decode(&encoded).unwrap(), cmd);
        }
        assert!(BinaryToolCommand::decode(b"bad").is_err());
    }

    #[test]
    fn harness_emits_hook_action_and_rolls_back_without_web_rag() {
        let ring = SharedRingBuffer::new(128);
        let mut harness =
            ZeroTextHarness::with_encoder_and_ring(Arc::new(ByteFallbackEncoder), ring.clone());
        harness.set_engine_state(42, b"deltanet-bytes".to_vec());
        let cmd = BinaryToolCommand::new(
            SpoilerCategory::Fs,
            ToolCommandKind::LocalTool {
                command: "run_cmd { cmd: \"printf ABC\" }".into(),
            },
        );
        let tokens = ByteFallbackEncoder.encode_bytes(&cmd.encode());
        let mut stream = vec![7u32, TOOL_OPEN_ID];
        stream.extend(tokens);
        stream.push(TOOL_EXEC_ID);
        stream.push(90_001);
        stream.push(TOOL_CLOSE_ID);

        let events = harness.process_verified_batch(&stream);
        assert!(events.iter().any(|e| matches!(e, HarnessEvent::Snapshot { pos_start: 43, .. })));
        let action = harness.last_hook_action().unwrap();
        match action {
            BasaltHookAction::RollbackAndPrefill {
                truncate_to_pos,
                restored_state,
                fact_tokens_u32,
            } => {
                assert_eq!(*truncate_to_pos, 43);
                assert_eq!(restored_state.layer_states, b"deltanet-bytes");
                assert!(restored_state.verify_hash());
                let decoded = ByteFallbackEncoder.decode_text(fact_tokens_u32);
                assert!(decoded.contains("ABC"));
                assert!(!decoded.contains("90001"));
                assert!(!fact_tokens_u32.contains(&90_001));
            }
        }
        assert_eq!(harness.phase(), InterceptPhase::Idle);
        assert!(harness.discarded_tokens() >= 1);
    }

    #[test]
    fn harness_vocab_size_defaults_and_updates() {
        let mut harness = ZeroTextHarness::new();
        assert_eq!(harness.vocab_size(), DEFAULT_VOCAB_SIZE);
        harness.set_vocab_size(32_000);
        assert_eq!(harness.vocab_size(), 32_000);
        assert!(harness
            .process_verified_batch(&[TOOL_OPEN_ID, 32_000])
            .is_empty());
    }
}

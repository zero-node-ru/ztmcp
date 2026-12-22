//! Tier 2 Zero-Text / Token-Level Bridge scaffolding (Milestone 3 / v0.3.0).
//!
//! Compiled only with `--features zero-text`. Pure Rust, no heavy binary
//! dependencies: lock-free shared ring buffer with safe alignment, control
//! tokens/spoilers, and KV/recurrent-state rollback interception.

#![allow(dead_code)]
#![allow(unused_imports)]

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::Arc;

pub mod ffi;
pub mod harness;

pub use ffi::{
    hook_action_to_ffi, ZtBasaltHookAction, ZtByteSpan, ZtDeltaNetStateSnapshot,
    ZtHookActionCallback, ZtHookRegistration, ZtU32Span, ZtVerifiedTokenBatch,
    ZTMCP_ZERO_TEXT_ABI_VERSION, ZT_HOOK_ACTION_ROLLBACK_AND_PREFILL,
};
pub use harness::{
    BasaltHookAction, BinaryToolCommand, ByteFallbackEncoder, DeltaNetStateSnapshot,
    HarnessEvent, SpoilerCategory, TokenEncoder, ToolCommandKind, ZeroTextHarness,
};

#[cfg(all(test, feature = "web-rag"))]
mod e2e_tests;

pub const TOOL_OPEN: &str = "<|tool_open|>";
pub const TOOL_EXEC: &str = "<|tool_exec|>";
pub const TOOL_CLOSE: &str = "<|tool_close|>";

/// Placeholder raw token IDs for the reserved control tokens. A real tokenizer
/// mapping (Basalt/Strata) can replace these without changing the ring layout.
pub const TOOL_OPEN_ID: u32 = 0x7A4D_0001;
pub const TOOL_EXEC_ID: u32 = 0x7A4D_0002;
pub const TOOL_CLOSE_ID: u32 = 0x7A4D_0003;

/// Default upper bound on a single verified token batch crossing the FFI edge.
pub const DEFAULT_MAX_BATCH_LEN: usize = 65_536;
/// Default tokenizer vocabulary ceiling accepted by the engine contract.
pub const DEFAULT_VOCAB_SIZE: u32 = 256_000;

pub fn is_control_token(id: u32) -> bool {
    matches!(id, TOOL_OPEN_ID | TOOL_EXEC_ID | TOOL_CLOSE_ID)
}

/// Contract wrapper for token IDs that are safe to hand to the C++/CUDA engine.
///
/// Every token must either be a valid vocabulary ID (`< vocab_size`) or one of
/// the reserved control tokens. The slice length is also bounded to prevent
/// oversized batches from crossing the ABI boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValidatedTokenSlice<'a>(&'a [u32]);

impl<'a> ValidatedTokenSlice<'a> {
    pub fn new(tokens: &'a [u32], vocab_size: u32, max_len: usize) -> Result<Self, String> {
        if tokens.len() > max_len {
            return Err(format!(
                "token batch length {} exceeds max_len {}",
                tokens.len(),
                max_len
            ));
        }
        for (position, &id) in tokens.iter().enumerate() {
            if id >= vocab_size && !is_control_token(id) {
                return Err(format!(
                    "invalid token id {} at position {} (vocab_size={})",
                    id, position, vocab_size
                ));
            }
        }
        Ok(Self(tokens))
    }

    pub fn as_slice(&self) -> &'a [u32] {
        self.0
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

pub const SPOILER_WEB: &str = "[WEB]";
pub const SPOILER_FS: &str = "[FS]";
pub const SPOILER_DB: &str = "[DB]";
pub const SPOILER_SYS: &str = "[SYS]";

pub const CONTROL_TOKENS: [&str; 3] = [TOOL_OPEN, TOOL_EXEC, TOOL_CLOSE];
pub const SPOILER_HEADERS: [&str; 4] = [SPOILER_WEB, SPOILER_FS, SPOILER_DB, SPOILER_SYS];

/// Cache-line sized padding to avoid false sharing between producer/consumer
/// atomic pointers. Safe Rust alignment; no `unsafe` required.
pub const CACHE_LINE_BYTES: usize = 64;

#[repr(align(64))]
struct CachePadded<T>(T);

struct RingCell {
    value: AtomicU32,
    sequence: AtomicUsize,
}

struct RingStorage {
    cells: Vec<RingCell>,
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
}

/// Lock-free bounded MPMC ring buffer of raw `u32` tokens.
///
/// `head` is the enqueue position, `tail` is the dequeue position. Each cell
/// carries an atomic sequence number so producers/consumers can coordinate
/// without locks. Storage is `Vec<RingCell>` with natural 4-byte alignment for
/// `u32` tokens (safe layout suitable for a future `mmap` mapping).
#[derive(Clone)]
pub struct SharedRingBuffer {
    inner: Arc<RingStorage>,
}

impl SharedRingBuffer {
    pub fn new(capacity: usize) -> Self {
        // Capacity >= 2 keeps the sequence-number full/empty distinction valid.
        let cap = capacity.max(2);
        let cells = (0..cap)
            .map(|i| RingCell {
                value: AtomicU32::new(0),
                sequence: AtomicUsize::new(i),
            })
            .collect();
        Self {
            inner: Arc::new(RingStorage {
                cells,
                head: CachePadded(AtomicUsize::new(0)),
                tail: CachePadded(AtomicUsize::new(0)),
            }),
        }
    }

    pub fn capacity(&self) -> usize {
        self.inner.cells.len()
    }

    pub fn head(&self) -> usize {
        self.inner.head.0.load(Ordering::Acquire)
    }

    pub fn tail(&self) -> usize {
        self.inner.tail.0.load(Ordering::Acquire)
    }

    pub fn len(&self) -> usize {
        let head = self.head();
        let tail = self.tail();
        head.saturating_sub(tail).min(self.capacity())
    }

    pub fn is_empty(&self) -> bool {
        self.head() == self.tail()
    }

    pub fn is_full(&self) -> bool {
        self.len() >= self.capacity()
    }

    /// Try to enqueue a raw token without blocking. Returns `Err(token)` if full.
    pub fn try_push(&self, token: u32) -> Result<(), u32> {
        let cap = self.capacity();
        let mut pos = self.inner.head.0.load(Ordering::Relaxed);
        loop {
            let cell = &self.inner.cells[pos % cap];
            let seq = cell.sequence.load(Ordering::Acquire);
            let diff = seq as isize - pos as isize;
            if diff == 0 {
                match self.inner.head.0.compare_exchange_weak(
                    pos,
                    pos + 1,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        cell.value.store(token, Ordering::Relaxed);
                        cell.sequence.store(pos + 1, Ordering::Release);
                        return Ok(());
                    }
                    Err(actual) => pos = actual,
                }
            } else if diff < 0 {
                return Err(token);
            } else {
                pos = self.inner.head.0.load(Ordering::Relaxed);
            }
        }
    }

    /// Try to dequeue a raw token without blocking.
    pub fn try_pop(&self) -> Option<u32> {
        let cap = self.capacity();
        let mut pos = self.inner.tail.0.load(Ordering::Relaxed);
        loop {
            let cell = &self.inner.cells[pos % cap];
            let seq = cell.sequence.load(Ordering::Acquire);
            let diff = seq as isize - (pos as isize + 1);
            if diff == 0 {
                match self.inner.tail.0.compare_exchange_weak(
                    pos,
                    pos + 1,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        let token = cell.value.load(Ordering::Relaxed);
                        cell.sequence.store(pos + cap, Ordering::Release);
                        return Some(token);
                    }
                    Err(actual) => pos = actual,
                }
            } else if diff < 0 {
                return None;
            } else {
                pos = self.inner.tail.0.load(Ordering::Relaxed);
            }
        }
    }

    pub fn write_batch(&self, tokens: &[u32]) -> usize {
        let mut written = 0;
        for &token in tokens {
            if self.try_push(token).is_ok() {
                written += 1;
            } else {
                break;
            }
        }
        written
    }

    pub fn read_batch(&self, out: &mut [u32]) -> usize {
        let mut read = 0;
        for slot in out.iter_mut() {
            match self.try_pop() {
                Some(token) => {
                    *slot = token;
                    read += 1;
                }
                None => break,
            }
        }
        read
    }
}

/// Snapshot of the KV-cache position and recurrent/linear state before a tool
/// invocation. On `<|tool_close|>` the engine truncates to `pos_start` and
/// restores recurrent state matching `recurrent_state_hash`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvRollbackPoint {
    pub pos_start: usize,
    pub recurrent_state_hash: u64,
}

impl KvRollbackPoint {
    pub fn new(pos_start: usize, recurrent_state_hash: u64) -> Self {
        Self {
            pos_start,
            recurrent_state_hash,
        }
    }

    pub fn from_state_bytes(pos_start: usize, recurrent_state: &[u8]) -> Self {
        Self {
            pos_start,
            recurrent_state_hash: hash_recurrent_state(recurrent_state),
        }
    }

    pub fn matches_state(&self, recurrent_state: &[u8]) -> bool {
        self.recurrent_state_hash == hash_recurrent_state(recurrent_state)
    }
}

/// FNV-1a 64-bit hash used to identify recurrent-state snapshots.
pub fn hash_recurrent_state(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for byte in bytes {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterceptPhase {
    Idle,
    ToolOpen,
    ToolExec,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InterceptEvent {
    /// Normal token committed after speculative verification.
    Forward(u32),
    /// `<|tool_open|>`: pause generation and snapshot KV/recurrent state.
    PauseAndSnapshot { rollback: KvRollbackPoint },
    /// `<|tool_exec|>`: daemon executes filtered tool in RAM.
    ExecuteTool,
    /// `<|tool_close|>`: truncate KV to snapshot and prefill only clean payload.
    RollbackAndInject {
        rollback: KvRollbackPoint,
        inject: Vec<u32>,
    },
}

/// Interception state machine operating strictly after speculative decoding
/// verification (MTP/DFlash/DSpark). Intermediate tool-call tokens are dropped
/// in RAM and never forwarded to the model context.
pub struct SpeculativeInterceptHandler {
    position: usize,
    recurrent_state_hash: u64,
    phase: InterceptPhase,
    rollback: Option<KvRollbackPoint>,
    pending_payload: Vec<u32>,
    discarded_tokens: usize,
}

impl SpeculativeInterceptHandler {
    pub fn new(position: usize, recurrent_state_hash: u64) -> Self {
        Self {
            position,
            recurrent_state_hash,
            phase: InterceptPhase::Idle,
            rollback: None,
            pending_payload: Vec::new(),
            discarded_tokens: 0,
        }
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn recurrent_state_hash(&self) -> u64 {
        self.recurrent_state_hash
    }

    pub fn phase(&self) -> InterceptPhase {
        self.phase
    }

    pub fn discarded_tokens(&self) -> usize {
        self.discarded_tokens
    }

    pub fn pending_rollback(&self) -> Option<KvRollbackPoint> {
        self.rollback
    }

    pub fn set_recurrent_state_hash(&mut self, hash: u64) {
        self.recurrent_state_hash = hash;
    }

    /// Queue the clean, pre-tokenized factual payload to prefill after rollback.
    pub fn queue_clean_payload(&mut self, tokens: &[u32]) {
        self.pending_payload.clear();
        self.pending_payload.extend_from_slice(tokens);
    }

    /// Process one committed token returned by the speculative verification step.
    pub fn on_verified_token(&mut self, token: u32) -> Vec<InterceptEvent> {
        match self.phase {
            InterceptPhase::Idle => {
                if token == TOOL_OPEN_ID {
                    let rollback = KvRollbackPoint {
                        pos_start: self.position,
                        recurrent_state_hash: self.recurrent_state_hash,
                    };
                    self.rollback = Some(rollback);
                    self.phase = InterceptPhase::ToolOpen;
                    vec![InterceptEvent::PauseAndSnapshot { rollback }]
                } else if token == TOOL_EXEC_ID || token == TOOL_CLOSE_ID {
                    Vec::new()
                } else {
                    self.position += 1;
                    vec![InterceptEvent::Forward(token)]
                }
            }
            InterceptPhase::ToolOpen => {
                if token == TOOL_EXEC_ID {
                    self.phase = InterceptPhase::ToolExec;
                    vec![InterceptEvent::ExecuteTool]
                } else if token == TOOL_CLOSE_ID {
                    vec![self.finish_rollback()]
                } else {
                    self.discarded_tokens += 1;
                    self.position += 1;
                    Vec::new()
                }
            }
            InterceptPhase::ToolExec => {
                if token == TOOL_CLOSE_ID {
                    vec![self.finish_rollback()]
                } else {
                    self.discarded_tokens += 1;
                    self.position += 1;
                    Vec::new()
                }
            }
        }
    }

    fn finish_rollback(&mut self) -> InterceptEvent {
        let rollback = self.rollback.take().unwrap_or(KvRollbackPoint {
            pos_start: self.position,
            recurrent_state_hash: self.recurrent_state_hash,
        });
        self.position = rollback.pos_start;
        self.recurrent_state_hash = rollback.recurrent_state_hash;
        self.phase = InterceptPhase::Idle;
        let inject = std::mem::take(&mut self.pending_payload);
        InterceptEvent::RollbackAndInject { rollback, inject }
    }

    /// Process a batch of tokens committed by speculative verification.
    pub fn process_verified_batch(&mut self, tokens: &[u32]) -> Vec<InterceptEvent> {
        let mut events = Vec::new();
        for &token in tokens {
            events.extend(self.on_verified_token(token));
        }
        events
    }

    /// Drain up to `max_tokens` tokens from the shared ring and process them.
    pub fn process_ring(&mut self, ring: &SharedRingBuffer, max_tokens: usize) -> Vec<InterceptEvent> {
        let mut tokens = Vec::with_capacity(max_tokens);
        for _ in 0..max_tokens {
            match ring.try_pop() {
                Some(token) => tokens.push(token),
                None => break,
            }
        }
        self.process_verified_batch(&tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn control_tokens_and_spoilers_match_spec() {
        assert_eq!(TOOL_OPEN, "<|tool_open|>");
        assert_eq!(TOOL_EXEC, "<|tool_exec|>");
        assert_eq!(TOOL_CLOSE, "<|tool_close|>");
        assert_eq!(SPOILER_HEADERS, ["[WEB]", "[FS]", "[DB]", "[SYS]"]);
        assert_eq!(CONTROL_TOKENS.len(), 3);
    }

    #[test]
    fn validated_token_slice_accepts_in_vocab_and_control_tokens() {
        let tokens = [
            0,
            1,
            DEFAULT_VOCAB_SIZE - 1,
            TOOL_OPEN_ID,
            TOOL_EXEC_ID,
            TOOL_CLOSE_ID,
        ];
        let validated = ValidatedTokenSlice::new(&tokens, DEFAULT_VOCAB_SIZE, DEFAULT_MAX_BATCH_LEN)
            .expect("valid tokens must pass");
        assert_eq!(validated.as_slice(), &tokens);
        assert_eq!(validated.len(), tokens.len());
        assert!(!validated.is_empty());
    }

    #[test]
    fn validated_token_slice_rejects_out_of_vocab_token_with_position() {
        let tokens = [1, 2, DEFAULT_VOCAB_SIZE];
        let err = ValidatedTokenSlice::new(&tokens, DEFAULT_VOCAB_SIZE, DEFAULT_MAX_BATCH_LEN)
            .expect_err("out-of-vocab token must be rejected");
        assert!(err.contains("invalid token id"), "{err}");
        assert!(err.contains(&DEFAULT_VOCAB_SIZE.to_string()), "{err}");
        assert!(err.contains("position 2"), "{err}");
    }

    #[test]
    fn validated_token_slice_rejects_batch_over_max_len() {
        let tokens = vec![0u32; DEFAULT_MAX_BATCH_LEN + 1];
        let err = ValidatedTokenSlice::new(&tokens, DEFAULT_VOCAB_SIZE, DEFAULT_MAX_BATCH_LEN)
            .expect_err("oversized batch must be rejected");
        assert!(err.contains("exceeds max_len"), "{err}");
        assert!(err.contains(&(DEFAULT_MAX_BATCH_LEN + 1).to_string()), "{err}");
    }

    #[test]
    fn ring_buffer_wraparound_and_batch_ops() {
        let ring = SharedRingBuffer::new(4);
        assert!(ring.is_empty());
        let written = ring.write_batch(&[1, 2, 3, 4]);
        assert_eq!(written, 4);
        assert!(ring.is_full());
        assert_eq!(ring.try_push(5), Err(5));

        let mut out = [0u32; 4];
        let read = ring.read_batch(&mut out);
        assert_eq!(read, 4);
        assert_eq!(out, [1, 2, 3, 4]);
        assert!(ring.is_empty());

        // Wraparound: positions continue monotonically past capacity.
        for i in 10..20u32 {
            ring.try_push(i).unwrap();
            assert_eq!(ring.try_pop(), Some(i));
        }
        assert_eq!(ring.head(), ring.tail());
    }

    #[test]
    fn ring_buffer_multithreaded_lockfree_fifo() {
        let ring = SharedRingBuffer::new(64);
        let total: u32 = 50_000;
        let producer_ring = ring.clone();
        let consumer_ring = ring.clone();

        let producer = thread::spawn(move || {
            let mut next = 0u32;
            while next < total {
                match producer_ring.try_push(next) {
                    Ok(()) => next += 1,
                    Err(_) => thread::yield_now(),
                }
            }
        });

        let consumer = thread::spawn(move || {
            let mut received = Vec::with_capacity(total as usize);
            while received.len() < total as usize {
                match consumer_ring.try_pop() {
                    Some(token) => received.push(token),
                    None => thread::yield_now(),
                }
            }
            received
        });

        producer.join().unwrap();
        let received = consumer.join().unwrap();
        assert_eq!(received.len(), total as usize);
        assert!(received.iter().enumerate().all(|(i, &v)| v == i as u32));
        assert!(ring.is_empty());
    }

    #[test]
    fn ring_buffer_supports_multiple_producers_and_consumers() {
        let ring = SharedRingBuffer::new(32);
        let producers = 4usize;
        let per_producer = 5_000usize;
        let total = producers * per_producer;
        let mut handles = Vec::new();
        for p in 0..producers {
            let r = ring.clone();
            handles.push(thread::spawn(move || {
                let base = (p * per_producer) as u32;
                for i in 0..per_producer as u32 {
                    let token = base + i;
                    while r.try_push(token).is_err() {
                        thread::yield_now();
                    }
                }
            }));
        }

        let mut consumers = Vec::new();
        let consumer_count = 2usize;
        let per_consumer = total / consumer_count;
        for _ in 0..consumer_count {
            let r = ring.clone();
            consumers.push(thread::spawn(move || {
                let mut got = Vec::with_capacity(per_consumer);
                while got.len() < per_consumer {
                    match r.try_pop() {
                        Some(t) => got.push(t),
                        None => thread::yield_now(),
                    }
                }
                got
            }));
        }

        for h in handles {
            h.join().unwrap();
        }
        let mut all = Vec::with_capacity(total);
        for c in consumers {
            all.extend(c.join().unwrap());
        }
        all.sort_unstable();
        let expected: Vec<u32> = (0..total as u32).collect();
        assert_eq!(all, expected);
        assert!(ring.is_empty());
    }

    #[test]
    fn kv_rollback_point_hashes_recurrent_state() {
        let state = b"gated-deltanet-state-snapshot";
        let point = KvRollbackPoint::from_state_bytes(128, state);
        assert_eq!(point.pos_start, 128);
        assert!(point.matches_state(state));
        assert!(!point.matches_state(b"different-state"));
        assert_eq!(
            point.recurrent_state_hash,
            hash_recurrent_state(b"gated-deltanet-state-snapshot")
        );
    }

    #[test]
    fn intercept_handler_pauses_executes_and_rolls_back_without_noise() {
        let state_hash = hash_recurrent_state(b"initial-state");
        let mut handler = SpeculativeInterceptHandler::new(100, state_hash);
        handler.queue_clean_payload(&[777, 778]);

        let events = handler.process_verified_batch(&[
            10,
            11,
            TOOL_OPEN_ID,
            900, // tool schema noise
            901,
            TOOL_EXEC_ID,
            902, // raw tool output noise
            TOOL_CLOSE_ID,
            12,
        ]);

        let forwarded: Vec<u32> = events
            .iter()
            .filter_map(|e| match e {
                InterceptEvent::Forward(t) => Some(*t),
                _ => None,
            })
            .collect();
        assert_eq!(forwarded, vec![10, 11, 12]);
        assert!(!forwarded.contains(&900));
        assert!(!forwarded.contains(&902));
        assert_eq!(handler.discarded_tokens(), 3);

        let pause = events
            .iter()
            .find_map(|e| match e {
                InterceptEvent::PauseAndSnapshot { rollback } => Some(*rollback),
                _ => None,
            })
            .expect("expected pause snapshot");
        assert_eq!(
            pause,
            KvRollbackPoint {
                pos_start: 102,
                recurrent_state_hash: state_hash
            }
        );

        assert!(events.iter().any(|e| *e == InterceptEvent::ExecuteTool));
        let rollback = events
            .iter()
            .find_map(|e| match e {
                InterceptEvent::RollbackAndInject { rollback, inject } => {
                    Some((*rollback, inject.clone()))
                }
                _ => None,
            })
            .expect("expected rollback");
        assert_eq!(rollback.0, pause);
        assert_eq!(rollback.1, vec![777, 778]);

        // After rollback to pos_start=102, token 12 advances to 103.
        assert_eq!(handler.position(), 103);
        assert_eq!(handler.phase(), InterceptPhase::Idle);
        assert!(handler.pending_rollback().is_none());
    }

    #[test]
    fn intercept_handler_consumes_tokens_from_shared_ring() {
        let ring = SharedRingBuffer::new(16);
        ring.write_batch(&[5, 6, TOOL_OPEN_ID, TOOL_EXEC_ID, 999, TOOL_CLOSE_ID, 7]);
        let mut handler = SpeculativeInterceptHandler::new(0, 42);
        let events = handler.process_ring(&ring, 64);
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, InterceptEvent::Forward(_)))
                .count(),
            3
        );
        assert!(events.iter().any(|e| matches!(e, InterceptEvent::RollbackAndInject { .. })));
        assert!(ring.is_empty());
        // Lead-in 5,6 => pos 2; tool tokens dropped; rollback to 2; token 7 => pos 3.
        assert_eq!(handler.position(), 3);
    }
}

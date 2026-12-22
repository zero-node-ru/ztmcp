//! C-compatible ABI for the Basalt/Strata post-speculative-decoding hook.
//!
//! Layouts mirror `include/ztmcp_zero_text.h`. Rust-side conversion helpers
//! borrow data owned by `BasaltHookAction`; the C++ side must consume the
//! descriptor before the owning action is dropped.

use super::harness::{
    BasaltHookAction, DeltaNetStateSnapshot, HarnessEvent, SpoilerCategory, ZeroTextHarness,
};
use super::{
    ValidatedTokenSlice, DEFAULT_MAX_BATCH_LEN, TOOL_CLOSE_ID, TOOL_EXEC_ID, TOOL_OPEN_ID,
};
use std::os::raw::{c_char, c_void};
use std::slice;

pub const ZTMCP_ZERO_TEXT_ABI_VERSION: u32 = 1;

pub const ZT_HOOK_ACTION_ROLLBACK_AND_PREFILL: u32 = 1;

pub const ZT_SPOILER_WEB: u32 = 0;
pub const ZT_SPOILER_FS: u32 = 1;
pub const ZT_SPOILER_DB: u32 = 2;
pub const ZT_SPOILER_SYS: u32 = 3;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZtByteSpan {
    pub ptr: *const u8,
    pub len: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZtU32Span {
    pub ptr: *const u32,
    pub len: usize,
}

/// Batch emitted by the C++ sampler strictly after speculative verification
/// (MTP / DFlash 2 / DSpark) commits valid tokens and before UTF-8 detokenization.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZtVerifiedTokenBatch {
    pub tokens: *const u32,
    pub len: usize,
    pub verified_pos_end: usize,
    pub recurrent_state_hash: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZtDeltaNetStateSnapshot {
    pub layer_states: ZtByteSpan,
    pub state_hash: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZtBasaltHookAction {
    /// `ZT_HOOK_ACTION_ROLLBACK_AND_PREFILL`
    pub kind: u32,
    pub truncate_to_pos: usize,
    pub restored_state: ZtDeltaNetStateSnapshot,
    pub fact_tokens_u32: ZtU32Span,
}

/// Optional callback registered by the C++ engine for hook actions.
pub type ZtHookActionCallback =
    Option<extern "C" fn(*const ZtBasaltHookAction, *mut std::ffi::c_void)>;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZtHookRegistration {
    pub callback: ZtHookActionCallback,
    pub user_data: *mut std::ffi::c_void,
}

impl From<&DeltaNetStateSnapshot> for ZtDeltaNetStateSnapshot {
    fn from(snapshot: &DeltaNetStateSnapshot) -> Self {
        Self {
            layer_states: ZtByteSpan {
                ptr: snapshot.layer_states.as_ptr(),
                len: snapshot.layer_states.len(),
            },
            state_hash: snapshot.state_hash,
        }
    }
}

impl From<&BasaltHookAction> for ZtBasaltHookAction {
    fn from(action: &BasaltHookAction) -> Self {
        match action {
            BasaltHookAction::RollbackAndPrefill {
                truncate_to_pos,
                restored_state,
                fact_tokens_u32,
            } => Self {
                kind: ZT_HOOK_ACTION_ROLLBACK_AND_PREFILL,
                truncate_to_pos: *truncate_to_pos,
                restored_state: restored_state.into(),
                fact_tokens_u32: ZtU32Span {
                    ptr: fact_tokens_u32.as_ptr(),
                    len: fact_tokens_u32.len(),
                },
            },
        }
    }
}

pub fn hook_action_to_ffi(action: &BasaltHookAction) -> ZtBasaltHookAction {
    action.into()
}

#[no_mangle]
pub extern "C" fn ztmcp_zero_text_abi_version() -> u32 {
    ZTMCP_ZERO_TEXT_ABI_VERSION
}

#[no_mangle]
pub extern "C" fn ztmcp_zero_text_tool_open_id() -> u32 {
    TOOL_OPEN_ID
}

#[no_mangle]
pub extern "C" fn ztmcp_zero_text_tool_exec_id() -> u32 {
    TOOL_EXEC_ID
}

#[no_mangle]
pub extern "C" fn ztmcp_zero_text_tool_close_id() -> u32 {
    TOOL_CLOSE_ID
}

#[no_mangle]
pub extern "C" fn ztmcp_zero_text_spoiler_header(category: u32) -> *const c_char {
    match category {
        ZT_SPOILER_WEB => b"[WEB]\0".as_ptr() as *const c_char,
        ZT_SPOILER_FS => b"[FS]\0".as_ptr() as *const c_char,
        ZT_SPOILER_DB => b"[DB]\0".as_ptr() as *const c_char,
        ZT_SPOILER_SYS => b"[SYS]\0".as_ptr() as *const c_char,
        _ => std::ptr::null(),
    }
}

/// Opaque Rust harness handle for the C++ Basalt/Strata sampler loop.
pub struct ZtZeroTextHarness {
    inner: ZeroTextHarness,
}

#[no_mangle]
pub extern "C" fn ztmcp_zero_text_harness_new() -> *mut ZtZeroTextHarness {
    Box::into_raw(Box::new(ZtZeroTextHarness {
        inner: ZeroTextHarness::new(),
    }))
}

/// # Safety
/// `handle` must be a pointer returned by `ztmcp_zero_text_harness_new` and
/// not used after this call.
#[no_mangle]
pub unsafe extern "C" fn ztmcp_zero_text_harness_free(handle: *mut ZtZeroTextHarness) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// # Safety
/// `handle` must be a valid live pointer from `ztmcp_zero_text_harness_new`.
/// `layer_states` must point to at least `len` readable bytes when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn ztmcp_zero_text_harness_set_engine_state(
    handle: *mut ZtZeroTextHarness,
    position: usize,
    layer_states: *const u8,
    len: usize,
) {
    if handle.is_null() {
        return;
    }
    let states = if len == 0 {
        Vec::new()
    } else {
        if layer_states.is_null() {
            return;
        }
        slice::from_raw_parts(layer_states, len).to_vec()
    };
    (*handle).inner.set_engine_state(position, states);
}

/// # Safety
/// `handle` must be a valid live pointer from `ztmcp_zero_text_harness_new`.
#[no_mangle]
pub unsafe extern "C" fn ztmcp_zero_text_harness_set_category(
    handle: *mut ZtZeroTextHarness,
    category: u32,
) {
    if handle.is_null() {
        return;
    }
    if let Ok(cat) = SpoilerCategory::from_u8(category as u8) {
        (*handle).inner.set_category(cat);
    }
}

/// # Safety
/// `handle` must be a valid live pointer from `ztmcp_zero_text_harness_new`.
#[no_mangle]
pub unsafe extern "C" fn ztmcp_zero_text_harness_set_vocab_size(
    handle: *mut ZtZeroTextHarness,
    vocab_size: u32,
) {
    if handle.is_null() {
        return;
    }
    (*handle).inner.set_vocab_size(vocab_size);
}

/// Returns a borrowed pointer to the UTF-8 bytes of the last facts text
/// produced on `<|tool_exec|>` (valid until the next harness call or free).
/// Writes the byte length to `len` when non-null. Returns NULL for a null
/// handle. This additive ABI entry lets Python encode the exact facts with the
/// model's real tokenizer instead of the byte-fallback IDs.
///
/// # Safety
/// `handle` must be a valid live pointer from `ztmcp_zero_text_harness_new`
/// (or NULL). `len` must be a valid writable pointer when non-null.
#[no_mangle]
pub unsafe extern "C" fn ztmcp_zero_text_harness_last_facts_text(
    handle: *mut ZtZeroTextHarness,
    len: *mut usize,
) -> *const u8 {
    if !len.is_null() {
        *len = 0;
    }
    if handle.is_null() {
        return std::ptr::null();
    }
    let text = (*handle).inner.last_facts_text();
    if !len.is_null() {
        *len = text.len();
    }
    text.as_ptr()
}

/// Validate a token slice with `ValidatedTokenSlice` (control tokens allowed,
/// every other ID must be `< vocab_size`, length must be `<= max_len`).
/// Returns `0` when valid and `-1` when invalid.
///
/// # Safety
/// `tokens` must point to at least `len` readable `u32` values when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn ztmcp_zero_text_validate_tokens(
    tokens: *const u32,
    len: usize,
    vocab_size: u32,
    max_len: usize,
) -> i32 {
    if len > max_len {
        return -1;
    }
    if len == 0 {
        return 0;
    }
    if tokens.is_null() {
        return -1;
    }
    let slice = slice::from_raw_parts(tokens, len);
    if ValidatedTokenSlice::new(slice, vocab_size, max_len).is_ok() {
        0
    } else {
        -1
    }
}

/// Feed tokens that passed speculative verification (MTP / DFlash 2) into the
/// harness. The callback receives borrowed `ZtBasaltHookAction` descriptors and
/// must consume/copy them before returning. Returns the number of hook actions
/// emitted (normally 0 or 1 per batch). Invalid token IDs, non-control IDs above
/// `vocab_size`, or batches longer than `DEFAULT_MAX_BATCH_LEN` return `0`
/// without invoking the callback.
///
/// # Safety
/// `handle` must be valid; `batch` must point to a valid descriptor whose
/// `tokens` pointer covers `len` `u32` values.
#[no_mangle]
pub unsafe extern "C" fn ztmcp_zero_text_harness_process_batch(
    handle: *mut ZtZeroTextHarness,
    batch: *const ZtVerifiedTokenBatch,
    callback: ZtHookActionCallback,
    user_data: *mut c_void,
) -> usize {
    if handle.is_null() || batch.is_null() {
        return 0;
    }
    let batch = &*batch;
    if batch.len > DEFAULT_MAX_BATCH_LEN {
        return 0;
    }
    let tokens = if batch.len == 0 {
        &[][..]
    } else {
        if batch.tokens.is_null() {
            return 0;
        }
        slice::from_raw_parts(batch.tokens, batch.len)
    };
    let vocab_size = (*handle).inner.vocab_size();
    if ValidatedTokenSlice::new(tokens, vocab_size, DEFAULT_MAX_BATCH_LEN).is_err() {
        return 0;
    }
    let events = (*handle).inner.process_verified_batch(tokens);
    let mut hook_count = 0usize;
    for event in events {
        if let HarnessEvent::HookAction(action) = event {
            hook_count += 1;
            if let Some(cb) = callback {
                let ffi_action = hook_action_to_ffi(&action);
                cb(&ffi_action, user_data);
            }
        }
    }
    hook_count
}

/// # Safety
/// `registration` and `action` must be valid readable pointers for the call.
#[no_mangle]
pub unsafe extern "C" fn ztmcp_zero_text_invoke_hook_registration(
    registration: *const ZtHookRegistration,
    action: *const ZtBasaltHookAction,
) {
    if registration.is_null() || action.is_null() {
        return;
    }
    let registration = &*registration;
    if let Some(cb) = registration.callback {
        cb(action, registration.user_data);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::zero_text::{hash_recurrent_state, DEFAULT_VOCAB_SIZE};

    #[test]
    fn ffi_descriptor_matches_rollback_action() {
        let state = b"layer0-layer1-state".to_vec();
        let snapshot = DeltaNetStateSnapshot::capture(state.clone());
        let action = BasaltHookAction::RollbackAndPrefill {
            truncate_to_pos: 512,
            restored_state: snapshot.clone(),
            fact_tokens_u32: vec![65, 66, 67],
        };
        let ffi = hook_action_to_ffi(&action);
        assert_eq!(ffi.kind, ZT_HOOK_ACTION_ROLLBACK_AND_PREFILL);
        assert_eq!(ffi.truncate_to_pos, 512);
        assert_eq!(ffi.restored_state.layer_states.len, state.len());
        assert!(!ffi.restored_state.layer_states.ptr.is_null());
        assert_eq!(
            ffi.restored_state.state_hash,
            hash_recurrent_state(&state)
        );
        assert_eq!(ffi.fact_tokens_u32.len, 3);
        assert!(!ffi.fact_tokens_u32.ptr.is_null());
        assert_eq!(ztmcp_zero_text_abi_version(), 1);
        assert_eq!(ztmcp_zero_text_tool_open_id(), TOOL_OPEN_ID);
        assert!(!ztmcp_zero_text_spoiler_header(ZT_SPOILER_WEB).is_null());
        assert!(ztmcp_zero_text_spoiler_header(99).is_null());
    }

    #[derive(Default)]
    struct CapturedHook {
        calls: usize,
        kind: u32,
        truncate_to_pos: usize,
        state: Vec<u8>,
        state_hash: u64,
        facts: Vec<u32>,
    }

    extern "C" fn capture_hook(action: *const ZtBasaltHookAction, user_data: *mut c_void) {
        let out = unsafe { &mut *(user_data as *mut CapturedHook) };
        let action = unsafe { &*action };
        out.calls += 1;
        out.kind = action.kind;
        out.truncate_to_pos = action.truncate_to_pos;
        out.state = unsafe {
            slice::from_raw_parts(
                action.restored_state.layer_states.ptr,
                action.restored_state.layer_states.len,
            )
            .to_vec()
        };
        out.state_hash = action.restored_state.state_hash;
        out.facts = unsafe {
            slice::from_raw_parts(action.fact_tokens_u32.ptr, action.fact_tokens_u32.len).to_vec()
        };
    }

    #[test]
    fn ffi_harness_processes_batch_and_invokes_callback() {
        use crate::zero_text::harness::{
            BinaryToolCommand, ByteFallbackEncoder, TokenEncoder, ToolCommandKind,
        };

        let harness = ztmcp_zero_text_harness_new();
        assert!(!harness.is_null());
        let state = b"recurrent-layer-state".to_vec();
        unsafe {
            ztmcp_zero_text_harness_set_engine_state(
                harness,
                10,
                state.as_ptr(),
                state.len(),
            );
            ztmcp_zero_text_harness_set_category(harness, ZT_SPOILER_FS);
        }

        let encoder = ByteFallbackEncoder;
        let command = BinaryToolCommand::new(
            SpoilerCategory::Fs,
            ToolCommandKind::LocalTool {
                command: "run_cmd { cmd: \"printf FFI_OK\" }".into(),
            },
        );
        let mut tokens = vec![100u32, TOOL_OPEN_ID];
        tokens.extend(encoder.encode_bytes(&command.encode()));
        tokens.push(TOOL_EXEC_ID);
        tokens.push(0x0BAD);
        tokens.push(TOOL_CLOSE_ID);

        let batch = ZtVerifiedTokenBatch {
            tokens: tokens.as_ptr(),
            len: tokens.len(),
            verified_pos_end: tokens.len(),
            recurrent_state_hash: hash_recurrent_state(&state),
        };
        let mut captured = CapturedHook::default();
        let hook_count = unsafe {
            ztmcp_zero_text_harness_process_batch(
                harness,
                &batch,
                Some(capture_hook),
                &mut captured as *mut CapturedHook as *mut c_void,
            )
        };

        assert_eq!(hook_count, 1);
        assert_eq!(captured.calls, 1);
        assert_eq!(captured.kind, ZT_HOOK_ACTION_ROLLBACK_AND_PREFILL);
        assert_eq!(captured.truncate_to_pos, 11);
        assert_eq!(captured.state, state);
        assert_eq!(captured.state_hash, hash_recurrent_state(&state));
        assert_eq!(encoder.decode_text(&captured.facts), "FFI_OK");
        assert!(!captured.facts.contains(&0x0BAD));

        let mut text_len = 0usize;
        let text_ptr = unsafe { ztmcp_zero_text_harness_last_facts_text(harness, &mut text_len) };
        assert!(!text_ptr.is_null());
        let text = unsafe { slice::from_raw_parts(text_ptr, text_len) };
        assert_eq!(std::str::from_utf8(text).unwrap(), "FFI_OK");
        assert!(unsafe { ztmcp_zero_text_harness_last_facts_text(std::ptr::null_mut(), &mut text_len) }.is_null());
        assert_eq!(text_len, 0);

        unsafe { ztmcp_zero_text_harness_free(harness) };
    }

    #[test]
    fn ffi_validate_tokens_matches_validated_slice_contract() {
        let valid = [1u32, 2, TOOL_OPEN_ID, TOOL_CLOSE_ID];
        assert_eq!(
            unsafe { ztmcp_zero_text_validate_tokens(valid.as_ptr(), valid.len(), 32, 64) },
            0
        );
        let invalid = [1u32, 32];
        assert_ne!(
            unsafe { ztmcp_zero_text_validate_tokens(invalid.as_ptr(), invalid.len(), 32, 64) },
            0
        );
        assert_ne!(
            unsafe { ztmcp_zero_text_validate_tokens(valid.as_ptr(), valid.len(), 32, 2) },
            0
        );
        assert_eq!(
            unsafe { ztmcp_zero_text_validate_tokens(std::ptr::null(), 0, 32, 64) },
            0
        );
        assert_ne!(
            unsafe { ztmcp_zero_text_validate_tokens(std::ptr::null(), 1, 32, 64) },
            0
        );
    }

    #[test]
    fn ffi_harness_rejects_invalid_and_oversized_batches_without_callback() {
        let harness = ztmcp_zero_text_harness_new();
        assert!(!harness.is_null());
        let mut captured = CapturedHook::default();
        let user_data = &mut captured as *mut CapturedHook as *mut c_void;

        // Token >= default vocab_size and not a control token.
        let invalid = [10u32, DEFAULT_VOCAB_SIZE];
        let batch = ZtVerifiedTokenBatch {
            tokens: invalid.as_ptr(),
            len: invalid.len(),
            verified_pos_end: invalid.len(),
            recurrent_state_hash: 0,
        };
        let count = unsafe {
            ztmcp_zero_text_harness_process_batch(harness, &batch, Some(capture_hook), user_data)
        };
        assert_eq!(count, 0);
        assert_eq!(captured.calls, 0);

        // Setter lowers vocab_size: token 64 becomes invalid and blocks callback.
        unsafe { ztmcp_zero_text_harness_set_vocab_size(harness, 64) };
        let invalid_after_set = [TOOL_OPEN_ID, TOOL_EXEC_ID, 64, TOOL_CLOSE_ID];
        let batch = ZtVerifiedTokenBatch {
            tokens: invalid_after_set.as_ptr(),
            len: invalid_after_set.len(),
            verified_pos_end: invalid_after_set.len(),
            recurrent_state_hash: 0,
        };
        let count = unsafe {
            ztmcp_zero_text_harness_process_batch(harness, &batch, Some(capture_hook), user_data)
        };
        assert_eq!(count, 0);
        assert_eq!(captured.calls, 0);

        // Batch over DEFAULT_MAX_BATCH_LEN is rejected before slice creation.
        let oversized = vec![0u32; DEFAULT_MAX_BATCH_LEN + 1];
        let batch = ZtVerifiedTokenBatch {
            tokens: oversized.as_ptr(),
            len: oversized.len(),
            verified_pos_end: oversized.len(),
            recurrent_state_hash: 0,
        };
        let count = unsafe {
            ztmcp_zero_text_harness_process_batch(harness, &batch, Some(capture_hook), user_data)
        };
        assert_eq!(count, 0);
        assert_eq!(captured.calls, 0);

        unsafe { ztmcp_zero_text_harness_free(harness) };
    }
}

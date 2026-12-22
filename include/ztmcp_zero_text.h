#ifndef ZTMCP_ZERO_TEXT_H
#define ZTMCP_ZERO_TEXT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ZTMCP_ZERO_TEXT_ABI_VERSION 1u

#define ZT_HOOK_ACTION_ROLLBACK_AND_PREFILL 1u

#define ZT_SPOILER_WEB 0u
#define ZT_SPOILER_FS 1u
#define ZT_SPOILER_DB 2u
#define ZT_SPOILER_SYS 3u

typedef struct zt_byte_span {
    const uint8_t *ptr;
    size_t len;
} zt_byte_span_t;

typedef struct zt_u32_span {
    const uint32_t *ptr;
    size_t len;
} zt_u32_span_t;

/* Batch emitted by the C++ sampler after speculative verification
 * (MTP / DFlash 2 / DSpark) and before UTF-8 detokenization. */
typedef struct zt_verified_token_batch {
    const uint32_t *tokens;
    size_t len;
    size_t verified_pos_end;
    uint64_t recurrent_state_hash;
} zt_verified_token_batch_t;

typedef struct zt_delta_net_state_snapshot {
    zt_byte_span_t layer_states;
    uint64_t state_hash;
} zt_delta_net_state_snapshot_t;

typedef struct zt_basalt_hook_action {
    uint32_t kind; /* ZT_HOOK_ACTION_ROLLBACK_AND_PREFILL */
    size_t truncate_to_pos;
    zt_delta_net_state_snapshot_t restored_state;
    zt_u32_span_t fact_tokens_u32;
} zt_basalt_hook_action_t;

typedef void (*zt_hook_action_callback_t)(
    const zt_basalt_hook_action_t *action,
    void *user_data);

typedef struct zt_hook_registration {
    zt_hook_action_callback_t callback;
    void *user_data;
} zt_hook_registration_t;

/* Opaque harness bound to one sampler/session. */
typedef struct zt_zero_text_harness zt_zero_text_harness_t;

uint32_t ztmcp_zero_text_abi_version(void);
uint32_t ztmcp_zero_text_tool_open_id(void);
uint32_t ztmcp_zero_text_tool_exec_id(void);
uint32_t ztmcp_zero_text_tool_close_id(void);
const char *ztmcp_zero_text_spoiler_header(uint32_t category);

zt_zero_text_harness_t *ztmcp_zero_text_harness_new(void);
void ztmcp_zero_text_harness_free(zt_zero_text_harness_t *handle);
void ztmcp_zero_text_harness_set_engine_state(
    zt_zero_text_harness_t *handle,
    size_t position,
    const uint8_t *layer_states,
    size_t len);
void ztmcp_zero_text_harness_set_category(
    zt_zero_text_harness_t *handle,
    uint32_t category);
void ztmcp_zero_text_harness_set_vocab_size(
    zt_zero_text_harness_t *handle,
    uint32_t vocab_size);
/* Borrowed UTF-8 bytes of the last facts text; valid until the next harness
 * call or free. Writes the byte length to *len when len is non-NULL. */
const uint8_t *ztmcp_zero_text_harness_last_facts_text(
    zt_zero_text_harness_t *handle,
    size_t *len);
/* ValidatedTokenSlice contract check: returns 0 when valid, -1 when invalid. */
int32_t ztmcp_zero_text_validate_tokens(
    const uint32_t *tokens,
    size_t len,
    uint32_t vocab_size,
    size_t max_len);
size_t ztmcp_zero_text_harness_process_batch(
    zt_zero_text_harness_t *handle,
    const zt_verified_token_batch_t *batch,
    zt_hook_action_callback_t callback,
    void *user_data);
void ztmcp_zero_text_invoke_hook_registration(
    const zt_hook_registration_t *registration,
    const zt_basalt_hook_action_t *action);

#ifdef __cplusplus
}
#endif

#endif /* ZTMCP_ZERO_TEXT_H */

#pragma once

#include <stddef.h>
#include <stdint.h>

#include <hbfsim/api.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hbfsim_vllm_session hbfsim_vllm_session;

typedef struct hbfsim_vllm_options {
    const char* profile_path;
    const char* report_dir;
    uint32_t ring_capacity;
    uint32_t timing_model;
    uint64_t request_timeout_ns;
} hbfsim_vllm_options;

uint32_t hbfsim_vllm_abi_version(void);
int hbfsim_vllm_session_create(const hbfsim_vllm_options* options,
                               hbfsim_vllm_session** out);
int hbfsim_vllm_register_storage(hbfsim_vllm_session* session,
                                 uintptr_t device_address, size_t bytes);
/* Weights that the modeled system keeps in HBM (HBFSIM_CACHE_POLICY_NATIVE). */
int hbfsim_vllm_register_native_storage(hbfsim_vllm_session* session,
                                        uintptr_t device_address, size_t bytes);
int hbfsim_vllm_session_close(hbfsim_vllm_session** session);
/* Wait counters of the session's context (hbfsim_get_wait_stats). */
int hbfsim_vllm_session_wait_stats(hbfsim_vllm_session* session,
                                   hbfsim_wait_stats* out);
/* Page placement array of the session's context (hbfsim_fast_page_states). */
int hbfsim_vllm_session_page_states(hbfsim_vllm_session* session,
                                    hbfsim_page_states* out);
const char* hbfsim_vllm_status_string(int status);

#ifdef __cplusplus
}
#endif

#include "hbfsim_extension.h"

#include <hbfsim/api.h>

#include <new>

struct hbfsim_vllm_session {
    hbfsim_context* context{nullptr};
};

extern "C" uint32_t hbfsim_vllm_abi_version(void)
{
    return 2;
}

extern "C" int
hbfsim_vllm_session_create(const hbfsim_vllm_options* options,
                           hbfsim_vllm_session** out)
{
    if (out == nullptr) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    *out = nullptr;
    if (options == nullptr || options->profile_path == nullptr ||
        options->profile_path[0] == '\0' || options->report_dir == nullptr ||
        options->report_dir[0] == '\0' || options->ring_capacity == 0 ||
        options->timing_model > HBFSIM_MODEL_HYBRID ||
        options->request_timeout_ns == 0) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    auto* session = new (std::nothrow) hbfsim_vllm_session;
    if (session == nullptr) {
        return HBFSIM_IO_ERROR;
    }
    const hbfsim_options context_options{
        .profile_path = options->profile_path,
        .report_dir = options->report_dir,
        .mode = options->timing_model,
        .ring_capacity = options->ring_capacity,
        .request_timeout_ns = options->request_timeout_ns,
    };
    const auto status =
        hbfsim_context_create(&context_options, &session->context);
    if (status != HBFSIM_OK) {
        delete session;
        return status;
    }
    *out = session;
    return HBFSIM_OK;
}

namespace {
int register_range(hbfsim_vllm_session* session, uintptr_t device_address,
                   size_t bytes, uint32_t cache_policy)
{
    if (session == nullptr || session->context == nullptr ||
        device_address == 0 || bytes == 0) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    const hbfsim_range_options range_options{
        .mode = HBFSIM_RANGE_MODE_TIMING,
        .permissions = HBFSIM_RANGE_READ,
        .cache_policy = cache_policy,
        .stream_id = 0,
    };
    return hbfsim_register_device(
        session->context, reinterpret_cast<void*>(device_address), bytes,
        &range_options);
}
}  // namespace

extern "C" int hbfsim_vllm_register_storage(hbfsim_vllm_session* session,
                                             uintptr_t device_address,
                                             size_t bytes)
{
    return register_range(session, device_address, bytes, HBFSIM_CACHE_POLICY_NONE);
}

extern "C" int hbfsim_vllm_register_native_storage(hbfsim_vllm_session* session,
                                                    uintptr_t device_address,
                                                    size_t bytes)
{
    return register_range(session, device_address, bytes, HBFSIM_CACHE_POLICY_NATIVE);
}

extern "C" int hbfsim_vllm_session_wait_stats(hbfsim_vllm_session* session,
                                               hbfsim_wait_stats* out)
{
    if (session == nullptr || session->context == nullptr || out == nullptr) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    return hbfsim_get_wait_stats(session->context, out);
}

extern "C" int hbfsim_vllm_session_page_states(hbfsim_vllm_session* session,
                                               hbfsim_page_states* out)
{
    if (session == nullptr || session->context == nullptr || out == nullptr) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    return hbfsim_fast_page_states(session->context, out);
}

extern "C" int hbfsim_vllm_session_close(hbfsim_vllm_session** session)
{
    if (session == nullptr) {
        return HBFSIM_INVALID_ARGUMENT;
    }
    if (*session == nullptr) {
        return HBFSIM_OK;
    }
    hbfsim_context_destroy((*session)->context);
    (*session)->context = nullptr;
    delete *session;
    *session = nullptr;
    return HBFSIM_OK;
}

extern "C" const char* hbfsim_vllm_status_string(int status)
{
    switch (status) {
    case HBFSIM_OK:
        return "ok";
    case HBFSIM_INVALID_ARGUMENT:
        return "invalid_argument";
    case HBFSIM_IO_ERROR:
        return "io_error";
    case HBFSIM_CUDA_ERROR:
        return "cuda_error";
    case HBFSIM_TIMEOUT:
        return "timeout";
    case HBFSIM_UNSUPPORTED:
        return "unsupported";
    case HBFSIM_DAEMON_LOST:
        return "daemon_lost";
    default:
        return "unknown";
    }
}

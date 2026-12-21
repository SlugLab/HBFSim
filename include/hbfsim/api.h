#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hbfsim_context hbfsim_context;

enum hbfsim_error {
    HBFSIM_OK = 0,
    HBFSIM_INVALID_ARGUMENT = 1,
    HBFSIM_IO_ERROR = 2,
    HBFSIM_CUDA_ERROR = 3,
    HBFSIM_TIMEOUT = 4,
    HBFSIM_UNSUPPORTED = 5,
    HBFSIM_DAEMON_LOST = 6
};

enum hbfsim_range_mode {
    HBFSIM_RANGE_MODE_TIMING = 1,
    HBFSIM_RANGE_MODE_CAPACITY = 2
};

enum hbfsim_range_permission {
    HBFSIM_RANGE_READ = 1u << 0,
    HBFSIM_RANGE_WRITE = 1u << 1,
    HBFSIM_RANGE_READ_WRITE = HBFSIM_RANGE_READ | HBFSIM_RANGE_WRITE
};

enum hbfsim_cache_policy {
    HBFSIM_CACHE_POLICY_NONE = 0
};

enum hbfsim_model_mode {
    HBFSIM_MODEL_REFERENCE = 0,
    HBFSIM_MODEL_COMPREHENSIVE = HBFSIM_MODEL_REFERENCE,
    HBFSIM_MODEL_FAST = 1,
    /* For timing ranges set HBFSIM_COMPREHENSIVE_RATIO in [0,1] before
     * context creation, or omit it for profile sampling and warmup. */
    HBFSIM_MODEL_HYBRID = 2
};

typedef struct hbfsim_options {
    const char* profile_path;
    const char* report_dir;
    uint32_t mode;
    uint32_t ring_capacity;
    uint64_t request_timeout_ns;
} hbfsim_options;

typedef struct hbfsim_range_options {
    uint32_t mode;
    uint32_t permissions;
    uint32_t cache_policy;
    uint32_t stream_id;
} hbfsim_range_options;

typedef struct hbfsim_stats {
    uint64_t requests_submitted;
    uint64_t requests_completed;
    uint64_t fast_requests;
    uint64_t reference_requests;
    uint64_t fast_modeled_ns;
} hbfsim_stats;

/* Wait counters of the GPU-local FAST path, monotonic per context; read before
 * and after a request and subtract. charged_wait_ns and realized_wait_ns are
 * sums over page groups and overlap across warps: they are not wall time.
 * critical_wait_ns is, summed over launches, the largest cumulative charged
 * wait of a single warp in the launch. Other warps may hide that wait,
 * and additional waves of blocks may extend the kernel further.
 * Under HBFSIM_HBF_WAIT_MODE=zero_injected the charge is still counted and
 * realized_wait_ns stays 0. */
typedef struct hbfsim_wait_stats {
    uint64_t wait_events;
    uint64_t charged_wait_ns;
    uint64_t realized_wait_ns;
    uint64_t critical_wait_ns;
} hbfsim_wait_stats;

#define HBFSIM_CAPACITY_STATS_V1_VERSION 1u
typedef struct hbfsim_capacity_stats_v1 {
    uint32_t struct_size;
    uint32_t version;
    uint32_t enabled;
    uint32_t reserved0;
    uint64_t page_bytes;
    uint64_t vmm_granularity;
    uint64_t pool_allocated_bytes;
    uint64_t logical_frame_count;
    uint64_t service_resolve_calls;
    uint64_t service_resident_hits;
    uint64_t service_reclaimed_hits;
    uint64_t service_misses;
    uint64_t successful_backing_read_pages;
    uint64_t successful_backing_read_bytes;
    uint64_t successful_h2d_fill_pages;
    uint64_t successful_h2d_fill_bytes;
    uint64_t successful_resolve_evictions;
    uint64_t service_ready_results;
    uint64_t successful_d2h_readback_pages;
    uint64_t successful_d2h_readback_bytes;
    uint64_t successful_backing_write_pages;
    uint64_t successful_backing_write_bytes;
} hbfsim_capacity_stats_v1;

uint32_t hbfsim_abi_version(void);
int hbfsim_context_create(const hbfsim_options* options,
                          hbfsim_context** out);
int hbfsim_register_device(hbfsim_context* context, void* device_ptr,
                           size_t length,
                           const hbfsim_range_options* options);
int hbfsim_map_file(hbfsim_context* context, const char* path,
                    uint64_t file_offset, size_t length,
                    const hbfsim_range_options* options,
                    void** logical_device_ptr_out);
int hbfsim_flush(hbfsim_context* context);
int hbfsim_get_stats(hbfsim_context* context, hbfsim_stats* out);
/* HBFSIM_UNSUPPORTED on a host-native-atomic device, which keeps no wait
 * counters. */
int hbfsim_get_wait_stats(hbfsim_context* context, hbfsim_wait_stats* out);
int hbfsim_get_capacity_stats_v1(hbfsim_context* context,
                                 hbfsim_capacity_stats_v1* out);
int hbfsim_unregister(hbfsim_context* context, void* range_base);
/* FAST settle read-latency provider (include/hbfsim/fast_latency.hpp):
 * publishes a new per-class read-latency table (nanoseconds, before
 * time_scale; classes a power of two <= 256, class_shift <= 31; a page's
 * class is (page index in the settle hull >> class_shift) & (classes - 1)).
 * Launches that start after the call use it; running launches keep their
 * table. For an external model (MQSim per-channel latencies, a thermal
 * model). HBFSIM_UNSUPPORTED when no settle area exists yet or the build has
 * no CUDA runtime; HBFSIM_INVALID_ARGUMENT for a bad table. */
int hbfsim_fast_latency_publish(hbfsim_context* context,
                                const uint64_t* read_latency_ns, uint32_t classes,
                                uint32_t class_shift);
void hbfsim_context_destroy(hbfsim_context* context);

#ifdef __cplusplus
}
#endif
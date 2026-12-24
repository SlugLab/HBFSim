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
    HBFSIM_CACHE_POLICY_NONE = 0,
    /* Timing ranges only: the modeled system keeps these pages in HBM, on the
     * stacks that also hold HBF. Their reads take their share of the stack's
     * bandwidth as the profile's native_traffic says. */
    HBFSIM_CACHE_POLICY_NATIVE = 1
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
/* Resident capacity space (include/hbfsim/resident_space.hpp): a read-only
 * file of any size as a range of device addresses, with frame_bytes of HBM
 * mapped at the addresses named by hbfsim_space_ensure. For callers that
 * know what the next launches read, such as the experts chosen by a
 * mixture-of-experts router. Kernels need no address translation. Register
 * the range with hbfsim_register_device as if all of it were allocated. A
 * load outside the resident chunks faults. The space is independent of any
 * hbfsim_context and must be closed after the last launch that reads it. */
typedef struct hbfsim_space hbfsim_space;
typedef struct hbfsim_span {
    uint64_t offset; /* bytes from the start of the space */
    uint64_t bytes;
} hbfsim_span;
typedef struct hbfsim_space_options {
    uint32_t struct_size;
    uint32_t io_threads;  /* 0: 16 */
    uint64_t chunk_bytes; /* multiple of the CUDA allocation granularity, 0: that granularity */
    uint64_t frame_bytes; /* HBM used for resident chunks */
} hbfsim_space_options;
enum hbfsim_space_flags {
    /* No launch that may read the space is running: skip the wait for the
     * CUDA context before a chunk is replaced. */
    HBFSIM_SPACE_DRAINED = 1u << 0
};
typedef struct hbfsim_space_stats {
    uint32_t struct_size;
    uint32_t read_only; /* 1: stores to the space fault */
    uint64_t logical_bytes;
    uint64_t chunk_bytes;
    uint64_t frames;
    uint64_t resident_chunks;
    uint64_t calls;
    uint64_t chunk_requests;
    uint64_t chunk_hits;
    uint64_t chunk_fills;
    uint64_t evictions;
    uint64_t failures;
    uint64_t bytes_read;
    uint64_t drain_ns; /* waiting for running launches */
    uint64_t fill_ns;  /* file reads and copies */
    uint64_t map_ns;   /* unmapping victims and mapping new chunks */
    uint64_t total_ns;
} hbfsim_space_stats;
int hbfsim_space_open(const char* path, uint64_t file_offset, uint64_t bytes,
                      const hbfsim_space_options* options, hbfsim_space** out,
                      void** device_base_out);
/* Makes every chunk of the spans resident at once. HBFSIM_UNSUPPORTED when
 * they exceed the frame pool (nothing changes). */
int hbfsim_space_ensure(hbfsim_space* space, const hbfsim_span* spans, size_t count,
                        uint32_t flags);
int hbfsim_space_get_stats(hbfsim_space* space, hbfsim_space_stats* out);
void hbfsim_space_close(hbfsim_space* space);

/* Page placement of the FAST settle mode. page_states is a device array of
 * uint64, one word per page of [begin, begin + (pages << page_shift)).
 * HBFSIM_PAGE_IN_HBM marks a page whose reads are not charged, 0 one that is
 * read from HBF. Between launches the caller may store either value for
 * pages of its registered ranges, in stream order with the launches, to move
 * them between HBM and HBF. Valid until the next change of the ranges.
 * HBFSIM_UNSUPPORTED when the context has no settle area. */
#define HBFSIM_PAGE_IN_HBM 0xffffffffffffffffull
typedef struct hbfsim_page_states {
    void* page_states;
    uint64_t begin;
    uint64_t pages;
    uint32_t page_shift;
    uint32_t reserved;
} hbfsim_page_states;
int hbfsim_fast_page_states(hbfsim_context* context, hbfsim_page_states* out);
/* Flash effects of the FAST claims (include/hbfsim/fast_flash.hpp) for modules
 * built with HBFSIM_FAST_FLASH=1. Replaces the whole configuration, frees every
 * bank and clears the trace; call it with no launch running, after the ranges
 * are registered (a later registration turns the effects off again). */
typedef struct hbfsim_flash_options {
    uint32_t struct_bytes;
    uint32_t banks;            /* power of two <= 16384; 0 = no bank queue */
    uint32_t stripe_shift;     /* log2(consecutive pages on one bank) */
    uint32_t unit_shift;       /* log2(banks that share a program window) */
    uint32_t busy_period_log2; /* 0 = no program windows */
    uint32_t trace;            /* 1 = record claim and ready time per page */
    uint32_t wait_mode;        /* 0 = unchanged; 1 = nominal; 2 = zero wait */
    uint32_t channels;         /* power of two <= 32: a data bus per channel behind the banks,
                                * 1 / channels of the pool's bandwidth each; 0 = none */
    uint64_t busy_ns;
    uint64_t busy_cap_ns;      /* longest wait for a window; 0 = all of it */
    uint64_t busy_stride_ns;   /* phase step between neighbouring units */
    const uint32_t* page_latency_ns; /* one per hull page, or NULL */
    uint64_t page_count;             /* must equal the hull's pages if set */
    uint64_t lead_ns;                /* the reads were issued this long before the kernel asks */
} hbfsim_flash_options;
int hbfsim_flash_configure(hbfsim_context* context, const hbfsim_flash_options* options);
/* The page-state hull that page indices count from. */
int hbfsim_flash_hull(hbfsim_context* context, uint64_t* begin, uint64_t* pages,
                      uint64_t* page_bytes);
/* Copies pages [first, first + count): times gets {claim, ready} per page (0, 0
 * = not claimed since the configuration), launches the page's launch epoch.
 * Either pointer may be NULL. */
int hbfsim_flash_trace_read(hbfsim_context* context, uint64_t first, uint64_t count,
                            uint64_t* times, uint32_t* launches);
/* Launches settled so far, and {first entry, end} of the last 4,096 of them
 * (GPU ns): launch n is at spans[2 * (n % 4096)]. */
int hbfsim_flash_launches_read(hbfsim_context* context, uint64_t* launches, uint64_t* spans);
void hbfsim_context_destroy(hbfsim_context* context);

#ifdef __cplusplus
}
#endif
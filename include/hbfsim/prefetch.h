#pragma once

/* Host entry for architecture-pool prefetches.
 *
 * int hbfsim_prefetch_async(void* ptr, size_t bytes, cudaStream_t stream)
 * is exported by the launch gate (libhbfsim_launch_gate.so). It enqueues, on
 * the caller's stream, one warp that checks independent cache sets in
 * parallel. For every page of [ptr, ptr + bytes)
 * whose pool sits behind the modeled HBM cache, pool and link bandwidth is
 * reserved in page order for misses and the fill's ready time is recorded
 * in the cache tag, so a later demand access waits only for what is left of
 * the fill. Pages of pools that are not behind the HBM cache are left alone
 * (the device half returns Unsupported, which the host does not observe).
 *
 * The call is accepted only when a timing owner (an hbfsim context) is active
 * in the current CUDA context and [ptr, ptr + bytes) lies inside one range
 * registered with the gate. The kernel's module is loaded once per CUDA
 * context and bound like every instrumented module (control alias and
 * generation), so it follows activation and retirement of the owner.
 * The call does not synchronize; the result of the device half is not
 * returned. stream may be 0 (legacy default stream) or a cudaStream_t.
 */

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

struct CUstream_st;

enum {
    HBFSIM_PREFETCH_OK = 0,
    HBFSIM_PREFETCH_INVALID_ARGUMENT = -1, /* null ptr, bytes 0, or overflow */
    HBFSIM_PREFETCH_NO_CONTEXT = -2,       /* no current CUDA context */
    HBFSIM_PREFETCH_NOT_BOUND = -3,        /* no timing owner active in it */
    HBFSIM_PREFETCH_OUTSIDE_RANGE = -4,    /* not inside one registered range */
    HBFSIM_PREFETCH_UNAVAILABLE = -5,      /* kernel not built, load or bind failed */
    HBFSIM_PREFETCH_LAUNCH_FAILED = -6     /* cuLaunchKernel returned an error */
};

int hbfsim_prefetch_async(void* ptr, size_t bytes, struct CUstream_st* stream);

/* Prefetch rows selected by a device array of int32 indices. Repeated
 * indices select a row once. Negative and out-of-range indices are ignored.
 * The row matrix must be a single registered timing range. Keep indices
 * accessible on this CUDA device until the operation on stream completes. */
int hbfsim_prefetch_routed_async(void* ptr, size_t row_bytes, unsigned rows,
                                 const int* indices, unsigned count,
                                 struct CUstream_st* stream);

/* The same for two row matrices that share their row numbers, for example
 * both weight matrices of a layer's experts, in one kernel launch. second may
 * be null with second_row_bytes 0. */
int hbfsim_prefetch_rows_async(void* first, size_t first_row_bytes,
                               void* second, size_t second_row_bytes,
                               unsigned rows, const int* indices, unsigned count,
                               struct CUstream_st* stream);

/* The same with the choice of rows made on the device: bf16_scores is a
 * tokens x rows matrix (BF16, row-major) of router scores, and every token
 * names its 'best' highest rows. Meant for a few tokens: each launch ranks
 * the scores in every block. */
int hbfsim_prefetch_best_rows_async(void* first, size_t first_row_bytes,
                                    void* second, size_t second_row_bytes,
                                    unsigned rows, const void* bf16_scores,
                                    unsigned tokens, unsigned best,
                                    struct CUstream_st* stream);

#ifdef __cplusplus
}
#endif

#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cstddef>

// Opaque pipeline context -- owns all pinned buffers, streams, and events.
struct ggml_cuda_ar_pipeline;

// Allocate a pipeline for n_devices GPUs.
// devices[] holds the GPU device IDs in rank order.
// Returns nullptr on allocation failure.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(
    const int * devices, size_t n_devices);

// The same, for a caller that owns the ranks itself -- the standalone collective module (libggml-multi-ar.so).
// `compute[i]` is the HIP stream rank i's kernels are launched on and `pools[i]` is the allocator its staging
// comes from; either may be null, and then the pipeline's own stream (for `compute`) is used.  `devices[]` holds
// runtime ORDINALS here, not backend table positions: the module has no backend table to index.
// `flags` carries the pipeline's own transport choices, which a caller that is not the backend may want different:
//   GGML_CUDA_AR_INIT_P2P_LARGE -- the copy-engine path pulls the peer's contribution straight into device
//   scratch with a peer copy (one PCIe crossing instead of two).  Measured at 2 x R9700 / 9B Q8_0 / pp512:
//   4877 t/s host-bounced against 5887 peer-pulled, on the collective module's own allocator.  It is a default
//   per CALLER, not a change to the delivery: the backend's own entry passes 0, so nothing about its numbers
//   moves, and `GGML_CUDA_AR_P2P_LARGE` still overrides in both directions.
#define GGML_CUDA_AR_INIT_P2P_LARGE (1u << 0)

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init_raw(
    const int * devices, size_t n_devices,
    const cudaStream_t * compute, ggml_cuda_pool ** pools, uint32_t flags);

// Release all resources owned by the pipeline.
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * pipeline);

// Execute an in-place AllReduce (sum) across tensors[0..n_devices-1].
// tensors[i] must live on the device managed by backends[i] and be
// contiguous F32, F16, or BF16.
// Preconditions are checked by the CUDA comm dispatcher before calling this.
// Returns true once the reduction work has been enqueued successfully.
bool ggml_cuda_ar_allreduce(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t        * backends,
    ggml_tensor           ** tensors);

// The core the two entries above funnel into: an in-place sum over one device pointer per rank.  It takes the
// element count, the type and the per-rank COMPUTE flag, reads no backend state and launches on the pipeline's
// own per-rank stream/allocator, which is what lets one compiled copy serve every rank of a split that spans
// per-arch libraries.
bool ggml_cuda_ar_allreduce_raw(
    ggml_cuda_ar_pipeline * pipeline,
    void                  ** ptrs,
    int64_t                 ne,
    ggml_type               type,
    const bool            * compute_flags);

// Re-point every rank's launch stream for the following calls.  A rank's compute stream can move between calls
// (the backend rotates `curr_stream_no`), and a caller that launches the collective itself has to follow it.
void ggml_cuda_ar_set_compute_streams(ggml_cuda_ar_pipeline * pipeline, const cudaStream_t * compute);

// ---------------------------------------------------------------------------
// WIP fused-stage hook: the CUDA backend's graph-capture path calls
// ggml_cuda_ar_stage_hook_run() right before cudaStreamEndCapture so the AR
// stage kernel (shard -> wire + arrival token) becomes the captured graph's
// LAST node.  With the stage inside the graph, the wire data + arrival token
// are ready at each device's subgraph-end instead of after the separate AR
// kernel's dispatch (which carries a per-device graph->kernel premium of up
// to ~12 us on the late card).  The reduce kernel validates that the stage
// actually ran and falls back to in-kernel staging otherwise, so prefill /
// warmup / graphs-off are never broken.  Not for integration.
typedef void (*ggml_cuda_ar_stage_fn)(int device, cudaStream_t stream,
                                      const float * data, int64_t count,
                                      void * user_data);

// Register (or clear, fn==nullptr) the stage hook for `device`.
void ggml_cuda_ar_stage_hook_set(int device, ggml_cuda_ar_stage_fn fn, void * user_data);

// Called by the CUDA backend during graph capture.  No-op when no hook is
// registered for `device` (the common case).
void ggml_cuda_ar_stage_hook_run(int device, cudaStream_t stream,
                                 const float * data, int64_t count);

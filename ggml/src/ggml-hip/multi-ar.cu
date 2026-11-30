// The CROSS-ARCHITECTURE COLLECTIVE MODULE -- `libggml-multi-ar.so` (issue #453, `TODO` #456; the campaign is
// wip/mixed-ce-allreduce, its design is sec 14 and its S1 spike is sec 14.1).
//
// WHY IT EXISTS.  A `-sm tensor` split whose devices come from DIFFERENT per-arch backend libraries cannot use
// any all-reduce arm of one of those libraries: every arm launches kernels that exist for one architecture only,
// and one per-arch library holds one instruction set (the 2 GiB TLS ceiling is why the libraries are split at
// all, `INVARIANTS.md` r401).  The answer is this module: it holds ONLY the collective's kernels, for EVERY
// architecture in the image's `ROCM_DOCKER_ARCH`, and it is not a backend -- the comm layer opens it privately,
// and only when it is about to serve a split that spans libraries.
//
// WHAT IS IN IT.  `allreduce-hip.cu` itself (the very source the delivery's fused pipeline is built from, so the
// arithmetic cannot drift) plus this unit.  This unit is the module's own support: the host helpers that source
// expects from a backend library, the module's device-explicit staging allocator, and the small versioned C ABI
// below.
//
// WHAT IT IS NOT.  No `ggml_backend_init`, no `ggml_backend_score`, no registry entry, no ggml interface of any
// kind.  Its file name is deliberately outside the loader's `libggml-<backend>-*` pattern: a candidate that
// matches that pattern without carrying a `gfx` token is selected as a variant and opened on every start
// (`ggml_backend_variant_serves()` returns `!has_gfx`), which is the open-and-close class r401's loader rule
// exists to prevent -- measured, README sec 14.1 finding (a).

#include "allreduce.cuh"
#include "convert.cuh"

#if !defined(GGML_USE_HIP)
#error "libggml-multi-ar is a HIP-only module"
#endif

#include <memory>
#include <vector>

// ---- EXPORTED / PRIVATE, STATED PER PLATFORM ---------------------------------------------------------------
// The five ABI entry points below must be findable through a dynamic lookup on every platform, and the four host
// helpers further down must NOT be: they carry the same names as the ones the per-arch backend library exports and
// that library is loaded first (see the note at the helper definitions).  On ELF the visibility attribute states
// both halves; a Windows DLL exports ONLY what it names, so the helper side needs no attribute there and the ABI
// side needs an explicit export.  One macro each, used at every definition.
#if defined(_WIN32)
#define GGML_MULTI_AR_EXPORT extern "C" __declspec(dllexport)
#define GGML_MULTI_AR_LOCAL
#else
#define GGML_MULTI_AR_EXPORT extern "C"
#define GGML_MULTI_AR_LOCAL  __attribute__((visibility("hidden")))
#endif

// =============================================================================================================
// The ABI.  One version word, one opaque handle, four calls.  A caller MUST refuse a module whose version word
// is not the one it was compiled against: the struct layouts of the objects the two sides exchange (a HIP stream,
// a device pointer, an element count) are the platform's, but the SHAPE of the calls is this file's.
// =============================================================================================================
#define GGML_MULTI_AR_ABI_VERSION 1u

extern "C" {

GGML_MULTI_AR_EXPORT uint32_t ggml_multi_ar_abi_version(void) {
    return GGML_MULTI_AR_ABI_VERSION;
}

// Serve `n_ranks` ranks, at the given runtime ORDINALS, on the given launch streams (null entries, or a null
// array, let the module use its own streams).  Returns null on failure; the caller then keeps its fallback path.
void * ggml_multi_ar_init(const int32_t * ordinals, void * const * streams, int32_t n_ranks);

// An in-place sum over one F32 device pointer per rank.  `compute_flags[i]` is 0 when rank i's shard is inactive
// (it then contributes zeros, the RCCL and meta-backend convention).  `streams` may be null to keep the streams
// from init, or carry a stream per rank to re-point this call at.  Returns false when the call declined, and
// then the caller must serve the collective another way.
bool ggml_multi_ar_allreduce(void * ar, void ** ptrs, int64_t ne, int32_t type,
                             const uint8_t * compute_flags, void * const * streams);

// How many collectives this handle has served (the caller's non-vacuity check: an arm that "ran" must count).
uint64_t ggml_multi_ar_calls(const void * ar);

void ggml_multi_ar_free(void * ar);

} // extern "C"

// =============================================================================================================
// The module's own support: everything the collective's source expects from a backend library, and nothing else.
// =============================================================================================================

// HIDDEN VISIBILITY IS MANDATORY ON THESE FOUR, AND IT IS NOT THE SAME THING ON BOTH PLATFORMS.  They carry the same
// names as the ones the per-arch backend library defines, and that library is loaded (globally) before this module.
// A module built with default visibility therefore resolves its OWN calls to the LIBRARY's copies through the PLT:
// measured on the mixed pair, `ggml_cuda_set_device(1)` ran the hosting library's table lookup instead of
// `hipSetDevice(1)`, so the module launched a device-1 stream with device 0 current and every launch failed with
// `invalid resource handle`.  Hidden visibility binds these definitions inside the module, which is what "the module
// owns its own support" means in the linker as well as in the source.  `GGML_MULTI_AR_LOCAL` is empty on Windows for
// the reason given above its definition.


// The module has no backend device table to index.  Its `devices[]` ARE runtime ordinals, so the identity is the
// correct map; the setter stays because a caller may reach a device through a restricted ordinal space.
#define GGML_MULTI_AR_MAX_ORDINALS GGML_CUDA_MAX_DEVICES

static int multi_ar_ordinal[GGML_MULTI_AR_MAX_ORDINALS] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
};

GGML_MULTI_AR_LOCAL void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line,
                                        const char * msg) {
    int id = -1;
    (void) hipGetDevice(&id);

    GGML_LOG_ERROR("libggml-multi-ar error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    GGML_ABORT("libggml-multi-ar error");
}

GGML_MULTI_AR_LOCAL int ggml_cuda_get_physical_device(int device) {
    GGML_ASSERT(device >= 0 && device < GGML_MULTI_AR_MAX_ORDINALS);
    return multi_ar_ordinal[device];
}

GGML_MULTI_AR_LOCAL void ggml_cuda_set_device(int device) {
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(hipGetDevice(&current_device));
    if (physical_device == current_device) {
        return;
    }
    CUDA_CHECK(hipSetDevice(physical_device));
}

namespace {

// THE MODULE'S STAGING ALLOCATOR.  It stores its rank's ordinal and sets the device around each call: the
// collective allocates its BF16 wire scratch BEFORE it selects that rank's device (`allreduce-hip.cu`, the
// `use_copy_engine && use_bf16` block), so an allocator that just calls hipMalloc puts rank 1's buffer on
// rank 0's card and the wire kernel faults with a page-not-present error -- measured, README sec 14.1 (c).
struct multi_ar_pool final : ggml_cuda_pool {
    explicit multi_ar_pool(int device) : device_(device) {}

    // A FREE IS A HAND-BACK, NOT A RELEASE -- the same semantics the backend's VMM pool has (its `free` rewinds a
    // bump pointer and returns nothing to the driver).  That is not laziness: a raw `hipFree` is a DEVICE-WIDE
    // SYNCHRONISE, and the collective allocates this scratch once per call, so on a 512-token prefill a raw
    // allocator serialised the whole pipeline -- measured, 3846 t/s against 6246 for the same code on the
    // backend's pool.  Reuse is safe for the reason it is safe there: the pipeline's own events order a call's
    // readers before the next call's writer.
    ~multi_ar_pool() override {
        int prev = -1;
        (void) hipGetDevice(&prev);
        if (prev != device_) { (void) hipSetDevice(device_); }
        for (const block & b : free_) {
            (void) hipFree(b.ptr);
        }
        if (prev >= 0 && prev != device_) { (void) hipSetDevice(prev); }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        const size_t nbytes = size == 0 ? 1 : size;
        for (size_t i = 0; i < free_.size(); ++i) {
            if (free_[i].size == nbytes) {
                void * ptr = free_[i].ptr;
                free_[i] = free_.back();
                free_.pop_back();
                *actual_size = nbytes;
                return ptr;
            }
        }
        int prev = -1;
        CUDA_CHECK(hipGetDevice(&prev));
        if (prev != device_) {
            CUDA_CHECK(hipSetDevice(device_));
        }
        void * ptr = nullptr;
        if (hipMalloc(&ptr, nbytes) != hipSuccess) {
            (void) hipGetLastError();
            if (prev >= 0 && prev != device_) { (void) hipSetDevice(prev); }
            GGML_ABORT("libggml-multi-ar: hipMalloc(%zu) on device %d failed", nbytes, device_);
        }
        *actual_size = nbytes;
        if (prev >= 0 && prev != device_) {
            CUDA_CHECK(hipSetDevice(prev));
        }
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        if (ptr != nullptr) {
            free_.push_back({ ptr, size == 0 ? 1 : size });
        }
    }

private:
    struct block {
        void * ptr;
        size_t size;
    };

    int                device_;
    std::vector<block> free_;
};

// F32 -> BF16, the copy-engine wire's conversion.  Elementwise, so the bytes are the same as the backend's
// vectorized kernel element for element; only the launch shape differs.
__global__ void multi_ar_to_bf16_f32_kernel(const float * __restrict__ x, nv_bfloat16 * __restrict__ y,
                                            const int64_t k) {
    const int64_t i = (int64_t) blockDim.x * blockIdx.x + threadIdx.x;
    if (i < k) {
        y[i] = ggml_cuda_cast<nv_bfloat16>(x[i]);
    }
}

void multi_ar_to_bf16_f32(const void * vx, nv_bfloat16 * y, const int64_t k, cudaStream_t stream) {
    constexpr int block = 256;
    const int64_t n_blocks = (k + block - 1) / block;
    if (n_blocks == 0) {
        return;
    }
    multi_ar_to_bf16_f32_kernel<<<(unsigned) n_blocks, block, 0, stream>>>(
        static_cast<const float *>(vx), y, k);
}

// One handle: the ranks, the pipeline (which IS the collective's algorithm, the delivery's own fused pipeline),
// the allocators that pipeline draws its staging from, and the caller's launch streams.
struct multi_ar_handle {
    int32_t                          n_ranks;
    int32_t                          ordinals[GGML_MULTI_AR_MAX_ORDINALS];
    cudaStream_t                     streams[GGML_MULTI_AR_MAX_ORDINALS];
    std::unique_ptr<multi_ar_pool>   pools[GGML_MULTI_AR_MAX_ORDINALS];
    ggml_cuda_ar_pipeline *          pipeline;
    uint64_t                         calls;
};

} // namespace

GGML_MULTI_AR_LOCAL to_bf16_cuda_t ggml_get_to_bf16_cuda(ggml_type type) {
    GGML_ASSERT(type == GGML_TYPE_F32 && "libggml-multi-ar: only the F32 wire is served");
    return multi_ar_to_bf16_f32;
}

GGML_MULTI_AR_EXPORT void * ggml_multi_ar_init(const int32_t * ordinals, void * const * streams, int32_t n_ranks) {
    if (ordinals == nullptr || n_ranks < 2 || n_ranks > GGML_MULTI_AR_MAX_ORDINALS) {
        return nullptr;
    }

    auto * h = new multi_ar_handle{};
    h->n_ranks = n_ranks;

    ggml_cuda_pool * pools[GGML_CUDA_MAX_DEVICES] = {};
    for (int32_t i = 0; i < n_ranks; ++i) {
        if (ordinals[i] < 0 || ordinals[i] >= GGML_MULTI_AR_MAX_ORDINALS) {
            delete h;
            return nullptr;
        }
        h->ordinals[i] = ordinals[i];
        // NOT `multi_ar_ordinal[i] = ordinals[i]`: that array maps a DEVICE to its runtime ordinal, and the rank
        // list is a different thing.  Writing the rank list into it made `ggml_cuda_set_device(p->devices[0])`
        // resolve device 1 to ordinal 0 -- the module then launched a device-1 stream with device 0 current and
        // every launch failed with `invalid resource handle` (measured, mixed pair).  The identity is correct
        // here: the module's `devices[]` are already ordinals.
        h->streams[i] = streams != nullptr ? (cudaStream_t) streams[i] : nullptr;
        h->pools[i] = std::unique_ptr<multi_ar_pool>(new multi_ar_pool(ordinals[i]));
        pools[i] = h->pools[i].get();
    }

    // The module's own transport default is the peer-pulled copy-engine path: on a split that spans libraries there
    // is no second algorithm to hand the large sizes to (the backend's `ce` arm belongs to one library), and
    // host-bouncing them costs 21 % of prefill (README sec 14.2).  `GGML_CUDA_AR_P2P_LARGE=0` turns it off.
    for (int32_t i = 0; i < n_ranks; ++i) {
    }
    h->pipeline = ggml_cuda_ar_pipeline_init_raw(h->ordinals, (size_t) n_ranks, h->streams, pools,
                                                 GGML_CUDA_AR_INIT_P2P_LARGE);
    if (h->pipeline == nullptr) {
        delete h;
        return nullptr;
    }
    return h;
}

GGML_MULTI_AR_EXPORT bool ggml_multi_ar_allreduce(void * ar, void ** ptrs, int64_t ne, int32_t type,
                                        const uint8_t * compute_flags, void * const * streams) {
    auto * h = static_cast<multi_ar_handle *>(ar);
    if (h == nullptr || ptrs == nullptr || compute_flags == nullptr || ne <= 0) {
        return false;
    }
    if (streams != nullptr) {
        cudaStream_t next[GGML_CUDA_MAX_DEVICES] = {};
        for (int32_t i = 0; i < h->n_ranks; ++i) {
            next[i] = (cudaStream_t) streams[i];
            h->streams[i] = next[i];
        }
        ggml_cuda_ar_set_compute_streams(h->pipeline, next);
    }

    bool flags[GGML_CUDA_MAX_DEVICES] = {};
    for (int32_t i = 0; i < h->n_ranks; ++i) {
        flags[i] = compute_flags[i] != 0;
    }

    const bool ok = ggml_cuda_ar_allreduce_raw(h->pipeline, ptrs, ne, (ggml_type) type, flags);
    h->calls++;
    return ok;
}

GGML_MULTI_AR_EXPORT uint64_t ggml_multi_ar_calls(const void * ar) {
    const auto * h = static_cast<const multi_ar_handle *>(ar);
    return h != nullptr ? h->calls : 0;
}

GGML_MULTI_AR_EXPORT void ggml_multi_ar_free(void * ar) {
    auto * h = static_cast<multi_ar_handle *>(ar);
    if (h == nullptr) {
        return;
    }
    ggml_cuda_ar_pipeline_free(h->pipeline);
    delete h;
}

#pragma once

// The C ABI of the cross-architecture collective module (`libggml-multi-ar.so`, `ggml-multi-ar.dll`; issue #453,
// `TODO` #456; the campaign, now `archive/work/mixed-ce-allreduce`, sec 14).  This header is what the COMM LAYER
// compiles against: it declares the shape of the calls and the version word, and NOTHING that would make the
// backend library link against the module.  The module is opened privately, through the platform shim in
// `multi-ar-dynlib.h`, and only when a split spans per-arch libraries -- so every call goes through a pointer this
// header's types describe.
//
// A module whose version word is not the one compiled here MUST be refused: both sides exchange plain HIP
// streams, device pointers, an element count and a ggml type, but the SHAPE of the calls is the module's.

#include <cstdint>
#include <cstddef>

#define GGML_MULTI_AR_ABI_VERSION 1u

// The module's file name.  It is deliberately OUTSIDE the loader's `libggml-<backend>-*` pattern: a candidate
// that matches that pattern and carries no `gfx` token is selected as a backend variant and opened on every
// start (`ggml_backend_variant_serves()` returns `!has_gfx`), which is the open-and-close class r401's loader
// rule exists to prevent -- measured, the campaign README sec 14.1 finding (a).  Windows names the same library
// without the `lib` prefix (its own shared-library convention), so one macro carries both.
#if defined(_WIN32)
#define GGML_MULTI_AR_LIBRARY "ggml-multi-ar.dll"
#else
#define GGML_MULTI_AR_LIBRARY "libggml-multi-ar.so"
#endif

typedef uint32_t (*ggml_multi_ar_abi_version_fn)(void);
typedef void *   (*ggml_multi_ar_init_fn)(const int32_t * ordinals, void * const * streams, int32_t n_ranks);
typedef bool     (*ggml_multi_ar_allreduce_fn)(void * ar, void ** ptrs, int64_t ne, int32_t type,
                                               const uint8_t * compute_flags, void * const * streams);
typedef uint64_t (*ggml_multi_ar_calls_fn)(const void * ar);
typedef void     (*ggml_multi_ar_free_fn)(void * ar);

struct ggml_multi_ar_api {
    void *                        lib;
    ggml_multi_ar_abi_version_fn abi_version;
    ggml_multi_ar_init_fn        init;
    ggml_multi_ar_allreduce_fn   allreduce;
    ggml_multi_ar_calls_fn       calls;
    ggml_multi_ar_free_fn        free_fn;
};

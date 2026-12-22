# llama.cpp (gfx1200-kv-resident-win)

**[stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) on llama.cpp, built for AMD RDNA 4 (gfx1200 / RX 9060 XT) on native Windows — plus a few fork-specific fixes.**

Tracks the rdna-boosts delivery (strict `git am`, tree-verified) on a recent upstream `llama.cpp`, compiled for `GPU_TARGETS=gfx1200` with the Windows TheRock ROCm toolchain. This README is deliberately build-agnostic: it does not track build numbers, delivery revisions, or upstream rebases.

## Fork-specific fixes (on top of upstream + rdna-boosts)

* **iGPU peer VMM guard** - an enumerated iGPU peer is never granted host-location VMM access (`hipMemSetAccess` faults the process on some driver stacks); the guard declines every peer grant, zero faults.
* **VMM capability probe** - host-location VMM is probed at runtime: driver stacks that support it run the window, stacks that do not decline cleanly with one message (never a hang or a crash).
* **Stage-mirror mlock adaptation** - the overlapped-KV stage mirror's `mlock` is POSIX-only in the delivery; on Windows the stage runs unpinned with a single warn line, never a crash.
* **Windows host-expert tier defaults OFF** - the pinned host-expert tier (Task-Manager "Shared GPU memory" growth on long generations) is opt-in: `--pin-host-experts on|off` (`off` forces it off on every platform), `MOE_HOST_PIN=1`, `-lme N` (MiB). With the tier off, the MoE cache preflight is skipped and the device expert cache is disabled through the device API - shared GPU memory stays flat.
* **DFlash2 attn_mix tap (Qwen4)** - Qwen4-35B-A3B drafters read the attention-mix input at the DFlash2 target layer, so draft acceptance and checkpoint fallback track the real tap.

## ROCm SDK

* **TheRock 10.2.0 stable** (`therock-dist-windows-gfx120X-all-10.2.0.tar.gz`) - the build SDK for this tree; it ships `libtensilelite-host.dll` separately, so bundle it beside the binaries. **10.1.0 stable** is a validated fallback.
* Do **not** use the `10.3.0a20261026` nightly (`ld.lld` crash on the FA-MMA instances) or `20261031+` nightlies (hipBLASLt logit drift, lower prefill).

## Building on Windows

What this tree is actually built with:

1. **Visual Studio 2022/18 Build Tools** with the C++ workload; run `vcvars64.bat` in the shell first (provides CMake + Ninja + `rc.exe`).
2. **TheRock Windows `gfx120X` tarball** (ROCm toolchain + runtime), extracted to a plain directory:

   ```
   curl -O https://stable.repo.amd.com/rocm/core/tarball/therock-dist-windows-gfx120X-all-10.2.0.tar.gz
   tar -xzf therock-dist-windows-gfx120X-all-10.2.0.tar.gz -C C:\path\to\rocm
   ```

3. **Configure natively** (do **not** set `CMAKE_SYSTEM_NAME` / `CMAKE_CROSSCOMPILING` - that silently builds ggml-cpu as SSE2-only):

   ```
   cmake -S <source-dir> -B <build-dir> -G Ninja ^
     -DCMAKE_MAKE_PROGRAM "<vs>\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe" ^
     -DCMAKE_C_COMPILER "<rocm>\lib\llvm\bin\clang.exe" ^
     -DCMAKE_CXX_COMPILER "<rocm>\lib\llvm\bin\clang++.exe" ^
     -DCMAKE_RC_COMPILER "C:\Program Files (x86)\Windows Kits\10\bin\<ver>\x64\rc.exe" ^
     -DCMAKE_HIP_FLAGS "--rocm-path=<rocm>" ^
     -DCMAKE_PREFIX_PATH "<rocm>" ^
     -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx1200 ^
     -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON ^
     -DGGML_HIP=ON -DGGML_HIP_NO_VMM=ON -DGGML_HIP_HSA_COPY_ENGINE=OFF ^
     -DGGML_OPENMP=OFF -DGGML_RPC=ON -DGGML_NATIVE=OFF -DGGML_STATIC=OFF ^
     -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_BMI2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX512=ON ^
     -DGGML_AVX512_BF16=ON ^
     -DGGML_CUDA_FA_QUANTS "q4_0-q4_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3"
   cmake --build <build-dir> -j 8
   ```

   `-j` = the **physical** core count (8 on a Ryzen 7 7700) - per the delivery's BUILDING.md, SMT-wide `-j` costs ~+33% CPU for ~6% less wall on HIP device codegen, and the device optimization level stays at the default `-O3` (never `-O1`).

   `GGML_AVX512_BF16=ON` compiles ggml-cpu's native AVX-512 BF16 dot products (`vdpbf16ps`) for BF16 tensors: a BF16 mmproj vision encoder offloaded to the CPU with `--no-mmproj-offload` runs the hardware bf16 dot instead of the emulated widen+shift+mul+add path. Any Zen 4 / Cooper Lake or newer x86 CPU executes it (single `ggml-cpu.dll`, no runtime variant dispatch); leave the flag off for older targets.

   Optional: a `stubs/` dir holding a trivial `Findhsa-runtime64.cmake`, passed via `-DCMAKE_MODULE_PATH`, keeps CMake happy where the HIP SDK does not ship that Find module.

4. **Provision the runtime** beside the binaries - the build refuses to run without them. From `<rocm>\bin` copy `amdhip64_7.dll`, `amd_comgr.dll`, `hipblas.dll`, `libhipblaslt.dll`, `libtensilelite-host.dll`, `rocblas.dll`, `rocsolver.dll`, `rocm_kpack.dll`, `origami.dll`, plus the `rocblas\library` and `hipblaslt\library` data trees, plus the VC runtime DLLs from `System32`. `amd_comgr.dll` is the HIP runtime's real companion - without it `hipInit` returns "no ROCm-capable device". `amdocl64.dll` is optional on the 2026-11-18+ driver stacks (nothing loads it; harmless to bundle).

## Quick start

```
llama-server.exe -m path\to\model.gguf -ngl 99 --fit on --jinja ^
  -ctk q8_0 -ctv q8_0 --host 127.0.0.1 --port 6767
```

No explicit `-c`: `--fit` sizes the context from what the hardware reports. Keep `-ngl 99` - lowering it on Windows offloads layers to host RAM instead of tiering experts, which can OOM a 16 GB system.

## Credits

* [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) - the RDNA boost patch set.
* [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) - the base project.
* AMD TheRock - the open Windows ROCm toolchain this build uses.

# llama.cpp (gfx1200-kv-resident-win)

**Windowed KV streaming + RDNA boosts + day-0 Qwen4 on native Windows for AMD RDNA 4 (gfx1200 / RX 9060 XT).**

This fork is a current llama.cpp with the full [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) delivery (`v18-8e821c729-r461`, 19 official blocks, strict `git am`, tree-verified against the canonical delivery), the rdna-boosts **resident-window KV** (block 14) made to run on **native Windows**, and day-0 **Qwen4-35B-A3B** support (upstream #33626, natively in the rebase). The newest `N` KV cells stay in VRAM, the older tail spills to pinned system RAM inside one VA reservation - numerically transparent, so a 16 GB card serves Qwen4-35B (56B total / 3.8B active MoE) and 27B-class models at long context.

Current build: `b13060` @ `cb98c0fda` = upstream `8e821c729` (2026-12-06) + the r461 delivery (`v18-8e821c729-r461`, 19 official blocks, tree-verified) + the two Windows-specific VMM guard commits, the CI park, the Windows stage-mirror mlock adaptation, and the DFlash2 attention-mix capture for Qwen4-35B-A3B drafters (upstream PR #33695). FlashAttention K/V instances compile the 7 same-type pairs `q4_0`/`q5_1`/`q8_0`/`bf16`/`f16`/`iq4_nl` + `f8_e4m3` (FP8 KV cache runs via the native RDNA FA instance with software E4M3 decode; mixed K/V pairs take the f16 staging fallback with a warning).

## What this build does

* **Qwen4-35B-A3B (day-0)** - the `qwen4exp` family from upstream #33626: 56B-total / 3.8B-active MoE (256 routed + 1 shared expert, 8 active), a 41-block hybrid of 3x Gated DeltaNet + 1x QSA (sparse attention whose indexer keeps a group-compressed 4:1 KV cache), 1M context, and an MTP nextn drafter (checkpoint block 40; enable with `--spec-type draft-mtp -md <mtp gguf>`). Runs on a 16 GB card from the Unsloth `UD-IQ4_XS` GGUF at ~27 t/s decode (experts tiered across VRAM/RAM/NVMe; the per-layer-embedding "engram" table loads via `--ple <engram gguf>` (Unsloth split convention; `--ple` is an alias of `--shard`, so the table can live anywhere) and stays disk-backed/mmap page-cache backed on Windows). Measured per-token KV at q8_0: 10,880 B attention + 1,360 B indexer = 11.95 KiB/token (1M context = 11.95 GiB).
* **Rebased on upstream `8e821c729` (2026-12-06) + DFlash2 drafter fix** - Qwen4 is native (no `0301` backport), host-resident MoE cache misses stream from an NVMe SSD with direct I/O when the model outgrows RAM (upstream #33698; Linux + Windows), the expert-cache surface is upstream's `--moe-cache-mib` / `--moe-cache-cpu-share`, and `--spec-type draft-dflash2` Qwen4-35B-A3B drafters capture the attention-mix input they were trained on (upstream #33695; +27-33% draft acceptance at `--spec-draft-n-max 3`, +37-52% at 5, greedy output byte-identical).
* **r442 delivery additions** - the expert-store/GTT fit arithmetic now counts resident weights and charges each pool for what it holds (no more false "do not fit in RAM" refusals on carve-out APUs), the GDN replay decode path (direct conv + beta-sigmoid fold, batched pending-input gathers), the snapshot-rollback stale-history fix, the embedded-MTP-head draft reserve derived instead of flat (the old 3584 MiB reserve no longer silently starves the expert cache; +9.8% decode, +12.4% prefill in the delivery's arms), fit-ladder logging that prints the computed value that would have fit, the transport region yielding to the expert arena (+32% decode at `-ncmoe 4`), the BF16 hyper-connection mixer at rank 256 with the PLE conv from its concat (decode too), the shared-expert gate folded into combine+mix, and stage-slot events routed to the backend that owns the slot. The r421 overlapped-KV stage folded into blocks `0014`/`0012`, the clean mixed-KV refusal, and the QSA window-cost accounting fix all carry forward. The delivery's validation measured MTP `draft-mtp` at +68..92% decode with identical greedy text.
* **Newer llama.cpp** - upstream `81a22ceb7` + all 18 rdna-boosts blocks (FA band + native quantized K/V + the GPU --kv-unified K/V-rows attention, chunked gated-delta-net prefill, adaptive MTP draft depth, MMB quantized prefill GEMM with NVFP4 dequant-from-registers, k-quant boosts incl. dense Q5_K/Q6_K VDR-4, fused kernels, host-resident MoE, slab + async input, qwen4exp hyper-connections + lazy reader + QSA/indexer, the streamed KV, the UMA GTT expert store, the server's prompt admission policy, GPU ternary weights) plus the temporary blocks. Upstream **Inkling 2 Mini** support is now carried by the base itself (#32694 + #32704 plus 14 newer upstream Inkling commits) - no fork grafts needed.
* **`--kv-window auto|N`** - enables the resident-window KV (the delivery's first-class option; the old `LLAMA_KV_RESIDENT_CELLS` env var still works as a deprecated alias): N cells resident in VRAM, the rest spilled to pinned RAM (`auto` + `--fit` sizes it from your hardware; unset/0 = fully resident, byte-identical to stock). Qwen4's QSA arch is also eligible for `--kv-attendance-pool` (the whole KV in a pinned host mirror, only the selected pages cached in VRAM; a second copy, costs ~-48% prefill at 32K).
* **Other delivery features:** server prompt admission (`-ib`, max-min fair share under `--parallel`) + KV admission + the KV full stop, UMA GTT expert store, demand-gated expert arena settle, seq-parallel hyper-connections, host-expert routed-MoE ubatch fix, GPU TQ1_0/TQ2_0 ternary weights (`GGML_CUDA_TQ=0` disables), and the server's tool-text forging protection (`LLAMA_SERVER_TOOL_TEXT=0` restores stock).
* **RDNA boost for Windows, targeting `gfx1200`** - the full boost set compiled for RDNA4 on a Windows TheRock ROCm toolchain, plus Windows-specific adaptations:
  * the region provider **probes** host-location VMM at runtime: driver stacks that support it run the window, stacks that do not decline cleanly with one message (never a hang or a crash);
  * an enumerated iGPU peer is never granted VMM access (`hipMemSetAccess` faults the process on some driver stacks - measured with a Raphael iGPU enumerated next to the RX 9060 XT; the guard declines every peer grant, zero faults);
  * the overlapped-KV stage mirror's explicit pin (`mlock`) is POSIX-only on the delivery; on Windows the stage runs unpinned with a single warn line - the same behavior as the delivery's `LLAMA_KV_STAGE_MLOCK=0` arm, never a crash.

Two platform notes that matter:

* **Do not put the build SDK's `bin` folder on `PATH` when serving.** The SDK-bundled `amdocl64.dll` lacks host-location VMM support; the driver-store `amdocl64` (used automatically when not shadowed) has it. The capability probe handles it either way, but the window only *works* with the driver-store stack.
* GSQ/`qwen35`-family models require **uniform K/V cache types** on this tree (`-ctk q8_0 -ctv q8_0`); mixed pairs like `q8_0`/`q5_1` are rejected. Qwen4's mixed pairs likewise refuse unless their FA instance is compiled (the r421 refusal replaces the old wedge).

## ROCm SDK

* **TheRock 10.2.0 stable** (`therock-dist-windows-gfx120X-all-10.2.0.tar.gz`, released 2026-11-18) - the build SDK for this release; it ships `libtensilelite-host.dll` separately, so bundle it beside the binaries. **TheRock 10.1.0 stable** remains a validated fallback.
* Do **not** use the `10.3.0a20261026` nightly (`ld.lld` crash on the FA-MMA instances) or `20261031+` nightlies (hipBLASLt logit drift and lower prefill).

## Building on Windows

1. **Visual Studio 2022/18 Build Tools** with the C++ workload (provides CMake + Ninja).
2. **TheRock Windows `gfx120X` tarball** (ROCm toolchain + runtime):

   ```
   curl -O https://stable.repo.amd.com/rocm/core/tarball/therock-dist-windows-gfx120X-all-10.2.0.tar.gz
   tar -xzf therock-dist-windows-gfx120X-all-10.2.0.tar.gz -C C:\path\to\rocm
   ```

3. **Configure natively** (do **not** set `CMAKE_SYSTEM_NAME`/`CMAKE_CROSSCOMPILING`, that silently builds ggml-cpu as SSE2-only):

   ```
   cmake -S <source-dir> -B build -G Ninja ^
     -DCMAKE_MAKE_PROGRAM "<vs>\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe" ^
     -DCMAKE_C_COMPILER "<rocm>\lib\llvm\bin\clang.exe" ^
     -DCMAKE_CXX_COMPILER "<rocm>\lib\llvm\bin\clang++.exe" ^
     -DCMAKE_HIP_FLAGS "--rocm-path=<rocm>" ^
     -DCMAKE_PREFIX_PATH "<rocm>" ^
     -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx1200 ^
     -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_SERVER=ON ^
     -DGGML_HIP=ON -DGGML_HIP_NO_VMM=ON -DGGML_HIP_HSA_COPY_ENGINE=OFF ^
     -DGGML_OPENMP=OFF -DGGML_RPC=ON -DGGML_NATIVE=OFF -DGGML_STATIC=OFF
   cmake --build build -j 12
   ```

4. Bundle the runtime DLLs from `<rocm>\bin` **plus `origami.dll`** (and `libtensilelite-host.dll` on 10.2.0) beside the binaries, with the `rocblas/` and `hipblaslt/` data trees. Do not bundle/PATH the SDK's `amdocl64.dll`.

## Quick start: `llama-server` at long context on a 16 GB card

```
llama-server.exe -m path\to\model.gguf -ngl 99 --fit on --jinja ^
  -c 102400 -ctk q8_0 -ctv q8_0 --kv-window auto --host 127.0.0.1 --port 6767
```

Qwen4-35B-A3B (Unsloth `UD-IQ4_XS`: split 1 plus a separate engram table loaded with `--ple`):

```
llama-server.exe -m path\to\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf ^
  --ple path\to\engram\Qwen4-35B-A3B-engram-BF16.gguf ^
  -ngl 99 --fit on -ctk q8_0 -ctv q8_0 -fa on --jinja --host 127.0.0.1 --port 6768
```

Do NOT lower `-ngl` on Windows to make a model fit: the RAM offload OOMs the 16 GB system RAM. Related knobs: `LLAMA_KV_SPILL_RAM_PCT` (pinned-RAM ceiling for the spill, default 85 % of available RAM); `HIP_VISIBLE_DEVICES=0` is worth setting on systems with an enumerated iGPU.

## Credits

* [stew675/llama-cpp-rdna-boosts](https://github.com/stew675/llama-cpp-rdna-boosts) - the RDNA boost patch set (blocks 00-17 + `0300` + `0301` of `v18-81a22ceb7-r442`), including the streamed-KV resident window this fork makes runnable on Windows.
* [Xuan-Son Nguyen / ggml-org](https://github.com/ggml-org/llama.cpp/pull/33626) - upstream Qwen4 model support (#33626), backported here as block `0301`.
* [achyudh/llama.cpp](https://github.com/achyudh/llama.cpp/tree/feature/adaptive-kv-stream-rocm) - the original adaptive-KV-streaming ROCm fork that demonstrated KV streaming on RDNA 4 and inspired this direction.
* [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) - the base project, and upstream Inkling 2 Mini PRs #32694 / #32704 (now in the base).
* AMD TheRock - the open Windows ROCm toolchain this build uses.

---

*(Original upstream llama.cpp documentation follows below)*

---

# llama.cpp

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Server](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/server.yml?label=Server)](https://github.com/ggml-org/llama.cpp/actions/workflows/server.yml)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)
[![Winget](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/winget.yml?label=Winget)](https://github.com/ggml-org/llama.cpp/actions/workflows/winget.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
<table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [nothings/stb](https://github.com/nothings/stb) - Single-header image format decoder, used by multimodal subsystem - Public domain
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain

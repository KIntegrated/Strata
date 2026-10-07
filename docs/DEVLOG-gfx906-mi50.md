# Dev log: building and running Strata on 2x Instinct MI50 (gfx906, wave64)

Local working notes for this box (not an upstream doc). Branch `gfx906-mi50`, cut from `main` at `82f46a8`
(engine 0.1.40.1-line, 2026-10-06).

## Machine

| | |
|---|---|
| GPUs | 2x AMD Instinct MI50 32 GB (gfx906, `gfx906:sramecc+:xnack+`, 60 CUs, wave64), PCIe, both nodes idle |
| CPU | Intel Xeon E5-2687W v4, 12 cores / 24 threads, **AVX2, no AVX-512** |
| RAM | 46 GiB total, ~43 GiB available; `ulimit -l` unlimited |
| OS | Ubuntu 24.04, kernel amdgpu (official DKMS 6.19.14), ROCm 7.14 at `/opt/rocm` |
| ROCm | HIP 7.14.60850-0000000, clang 23.0.0git, hipBLAS 3.5 / rocBLAS 5.5 **with the gfx906 Tensile library** (`/opt/rocm/lib/rocblas/library/gfx906`, 35 MB) - no container needed |
| Tooling | cmake 3.28.3, ninja, g++ 13.3 (unused), ccache (warm) |

`~/env-rocm-7.14-gfx906.sh` puts that ROCm on the PATH. `HSA_OVERRIDE_GFX_VERSION` is **not** needed: the runtime
accepts the card as-is.

## What it took to build

`main` does not build for gfx906 (three `STRATA_USE_HIP` gates miss `STRATA_HIP_GFX906`). Cherry-picked the two
open PRs that fix / improve this tree for our cards:

- `02361e0` = PR **#1083** `hip/gfx906: the tree does not build` (fused_gr.cu `return false`, mtp.cpp stream
  priority, vmm.cpp `<cuda.h>`).
- `5707219` = PR **#1084** `hip/gfx906: __dp4a` uses `v_dot4_i32_i8` instead of the 4-iteration loop.

Held back: PR **#1187** (`STRATA_EXP_MODE=13`, Q2_0 gate/up weight reuse) - it is a Q2_0-expert path, and the
models we run are IQ-format native packs (expert mode 7), so it does not apply here.

ggml comes from the pinned llama.cpp `3cf03257f219afbe7334045ff7c6a06ac68c627d` (`third_party/ggml/VERSION.txt`).
Fetched it once, shallow, into `/local/git/deps/llama.cpp-3cf0325` (`git fetch --depth 1 origin <sha>` works
against GitHub, 6 s) and passed `-DSTRATA_GGML_DIR=...` so rebuilds never re-download.

```sh
cd /local/git/Strata && source ~/env-rocm-7.14-gfx906.sh
cmake -S . -B build-906 -G Ninja \
  -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DSTRATA_GGML_DIR=/local/git/deps/llama.cpp-3cf0325 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_TESTS=ON
cmake --build build-906 --target strata -j12     # 135 steps, 70 s with a warm ccache
cmake --build build-906 -j12                     # all 172 targets, +40 s
```

Scripts kept in `/local/tmp/strata906/` (persists across reboots, unlike `/tmp`): `build_strata.sh`, `build_all.sh`,
`ctest906.sh`, `copy_model.sh` (NFS -> local SSD, with the sha256 check), `prepare_model.sh` (pack + MTP),
`strata-iq3_s.json` (server config for this box, everything under `/biglocal/strata/`), `serve.sh` (detached start).
Their logs sit next to them.
Configure is clean; the compile is warning-noisy (`hipError_t` discarded, `%llu` vs `uint64_t` in `weights.cpp`)
but has no errors. No Docker: the host ROCm 7.14 already carries the gfx906 rocBLAS kernels, so the community
image `mixa3607/rocm-gfx906:7.14-complete` was not needed.

## What passed

- `build-906/strata-device --list-devices`: both cards, 32.0 GiB each, no architecture refusal.
- `HIP_VISIBLE_DEVICES=0 strata-device --selftest`: **OK** (arena alloc/refuse checks, memory plan for 20 480 ctx).
- `ctest --test-dir build-906 --timeout 300 -j2` on GPU 0: **79 of 87 passed**, 4 skipped, 8 failed, 60 s wall.
  Every GPU parity check of the gfx906 kernel layouts passed, including `mmvq_multi_parity_cuda_layout`,
  `iq_multi_parity`, `native_grouped_parity`, `s2_expert_grouped_parity`, `gr_multi_parity`, `route_window_parity`,
  `qsa_topk_parity`, `kv_stream_parity`, `sampler_parity*`.
- `build-906/hip_router_fast` (built, but not registered as a ctest in this tree): **0 failures** over 65 536 +
  8 192 rows; the fast wave64 router is 52.2 -> 15.9 us and 33.7 -> 13.2 us per call.
- PR #1084 is really in the binary: a probe TU through `hip_compat/intrinsics.hpp` compiles to
  `llvm.amdgcn.sdot4` with `--offload-arch=gfx906` (`__gfx906__` is defined by clang 23).

## The 8 ctest failures (all platform or harness, none an engine blocker)

| test | why |
|---|---|
| `expert_cache_segmented_test` | `--vram-elastic` is CUDA-only on HIP (commit `005f7c7`); the test should exit 77 (its skip code) instead of failing |
| `verify_parity` | calls `argmax_rows`, which is compiled out for HIP (`#if !defined(__HIPCC__)`, `argmax_rows_wanted()` is false there); the stub prints "not built for this backend" and exits 1 - the test has no HIP guard |
| `gr_parity` | one check fails: `QFUSE: T=1 rep 0: q8_1 bytes differ` - the fused GR read's own q8_1 image is not bitwise the `native_quantize_q8_1` bytes on gfx906. **Localized: it is the fast hyper-connection read - `STRATA_GR_FAST=0` makes gr_parity pass with 0 failures** (`STRATA_GR_FAST=1`, the default here, is the wave64 "norm loads in flight, 8 lanes per row" layout, whose `gr_q8_tail` does not reproduce the separate quantizer's bytes). `STRATA_QFUSE` is off by default (only gfx1151 turns it on), so the engine does not take that path; still a real parity gap worth reporting |
| `ple_parity` | needs the Q2_0 PLE fixture `../../Q2_0/...-00002-of-00002.gguf`, not on this box |
| `expert_multi_test` | refuses the CPU: the Q2_0 CPU expert kernel needs AVX512-VNNI/VBMI (this CPU is AVX2) |
| `expert_parity`, `pool_test`, `pool_stress` | **SIGILL**, no output. `src/kernels/cpu/expert.cpp` is compiled with `-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi` (CMakeLists:1038), so clang 23 emits AVX-512 encodings *everywhere in that TU* - including inside `cpu_features()`, which is pure CPUID. gdb: `vpandd -0x5dc4f(%rip){1to4},%xmm0,%xmm0` in `strata::kernels::cpu::cpu_features()`. The three tests call `cpu_features()` first thing. Upstream should move the probe (and the AVX-2 fallbacks) out of the AVX-512 TU, or use `target("avx512...")` per function |

The engine itself is safe on this CPU: `generate.cpp:2371` only calls `cpu_require_expert_support()` for a
**non-native** (Q2_0) pack, and `expert_layout.cpp:296` dispatches `cpu_avx512_ok() ? act_quant_q8_1 :
act_quant_q8_1_avx2` with the probe living in a non-AVX-512 TU. `strata --help` and `strata-device` run fine.
Watch item: `ExpertPool::run_split` (`pool.cpp:708`) calls the AVX-512 `act_quant_q8_1` unconditionally - if a
native-pack run ever puts work on the CPU expert pool here, that is where it would die.

## Notes for the run (model side, next step)

- Model on this box: `/data/models/strata/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-0000{1,2}-of-00002.gguf`
  (54.8 GB + 28.8 GB PLE), plus `/data/models/strata/mmproj-Qwen3.8-Flash-Next-BF16.gguf`.
- Shard 1 (54.8 GB) is bigger than the 46 GiB of RAM, so this box needs the mapped-arena / low-RAM form
  (`STRATA_ARENA_MMAP=1`, `--expert-cache auto`): the 64 GiB of VRAM across the two cards holds the expert cache
  and RAM only carries what the cards do not. The community 2x MI50 report
  (`bench/results/2026-10-03-community-2x-mi50/`) ran the same shape with 32 GB RAM and 32 GB VRAM.
- Start from that report's config (`strata-coder.json` in that folder): `--expert-profile data/expert-profile.bin`
  for the original family (not `-coder`), `--expert-cache auto`, `--prefill 4096`, `--spec 4 --spec-min-p 0.5`,
  `--kv int8 --kv-resident 32768`, `--pcie-frac 0`, `--vram-reserve-mib 600`, `"gpu": [0, 1]`, `"layer_split": "27"`.
  Our cards are 32 GB each, so the split point and `--max-context` should be re-measured, not copied.
- Storage: everything for the run lives under **`/biglocal/strata/`** (Kingston A400 480 GB local SATA SSD, 374 GB
  free): `models/IQ3_S/` the GGUF shards, `packs/<tag>/` the pack (`experts.bin` ~50 GB for IQ3_S), `mtp/` the draft
  layer, `logs/`. `/local` (SATA SSD) has only 37 GB free - a pack does not fit there. `/data` is NFS over the LAN:
  fine for the GGUFs, wrong for the PLE table's random reads, so shard 2 goes to the local SSD before measuring
  anything. `/tmp` is tmpfs (wiped on reboot); `/local/git/...` and `/biglocal/...` persist.
  Copy with `/local/tmp/strata906/copy_model.sh` (`SRC=/data/models/strata/IQ3_S bash copy_model.sh`).
- Still to do before serving (`/local/tmp/strata906/prepare_model.sh` does all of it): the native pack
  (`tools/iq_pack.py --gguf <shard1> --out /biglocal/strata/packs/iq3_s --experts-bin` - `--experts-bin` is required
  for the mmap'd arena on this backend), then the MTP draft layer into `/biglocal/strata/mtp/`
  (`tools/mtp_fetch.py fetch --out <mtp>`, `tools/mtp_pack.py --src <mtp> --experts q2_0 --out <mtp>/mtp-q2_0.gguf`,
  `tools/mtp_rt.py --gguf <mtp>/mtp-q2_0.gguf --out <mtp>/rt`, with
  `STRATA_GGUF_PY=/local/git/deps/llama.cpp-3cf0325/gguf-py`), then `serve.sh` /
  `python -m serve.server --engine strata --config /local/tmp/strata906/strata-iq3_s.json --port 8080`.
  The `.venv` (Python 3.14, `requirements.txt` pinned) is already created in the repo.
- Images: only through the CPU encoder (`--vision cpu`).

## First end-to-end run (2026-10-07): prep, boot, numbers

**Prep** (all under `/biglocal/strata/`, scripts in `/local/tmp/strata906/`):

| step | result |
|---|---|
| NFS -> local SSD copy (`copy_model.sh`) | 78 GB in 14 min (~100 MB/s), both shard sizes verified against the source |
| `tools/iq_pack.py --gguf <shard1> --out packs/iq3_s --experts-bin` | rc=0, **1150 s**; `experts.bin` 50,292,326,400 B (packed per-layer blob layout), `dense.bin` 1.54 GB, `tokenizer/` (vocab 248,320) |
| `tools/mtp_fetch.py fetch` | rc=0, 474 s, 4.9 GB of `mtp.*` tensors by HTTP range reads |
| `tools/mtp_pack.py --experts q2_0` / `tools/mtp_rt.py` | rc=0, 209 s / 3 s; `mtp-q2_0.gguf` 889 MB, `rt/` = experts 708 MB + dense 116 MB + draft_vocab 425 KB |
| disk after prep | 78 GB models + 49 GB pack + 6.5 GB MTP; 241 GB free on `/biglocal` |

**Low-RAM mode - what this box actually needs.** 46 GB RAM < IQ3_S's 50.3 GB expert arena, so the low-RAM mode applies,
and setup's automatic choice for it is **`--resident-experts`** (engine >= 0.1.40 runs the resident variant on a layer
split, #642; `setup.py:split_mmap()` only downgrades it to `--mmap-experts` for older engines). Do **not** use the
community report's `STRATA_ARENA_MMAP=1` with an `iq_pack.py` pack: `ArenaExpertSource` maps `pack/experts.bin` only
when its size equals the *arena* layout (uniform max blob + one blob of padding), `iq_pack.py` writes the packed
per-layer layout (50,292,326,400 B), the size check fails **silently**, and the engine falls through to the 46.8 GiB
anonymous arena - exactly what the low-RAM mode exists to avoid. `--mmap-experts` / `--resident-experts` do accept the
packed layout (`generate.cpp:3699`, PR #121).

**Boot** (`/local/tmp/strata906/strata-iq3_s.json`: `--expert-cache auto --resident-experts --prefill 4096 --spec 4
--spec-min-p 0.5 --max-context 65536 --kv int8 --vram-reserve-mib 600 --pcie-frac 0`, `"gpu": [0,1]`,
`"layer_split": "auto"`):

- `ready:` line after **250 s**; auto split put layers **0-25 on GPU0, 26-47 on GPU1**.
- expert cache auto: GPU0 27.68 GiB free -> 10,927 slots, **13,312 slots = 24.19 GiB** total, pre-filled from
  `data/expert-profile.bin` in 108.7 s (239 MB/s), PROFILE policy, no eviction; GPU1 had 25.65 GiB of room.
- 11,264 experts stay on the mmap fallback; across the six measured runs **0 RAM blobs and 0 file blob reads**
  (every routed expert was in the cache). `resident RAM mode: 0.00 GiB of experts in RAM`.
- MTP draft layer 876 MiB of VRAM, draft head over 106,299 tokens (212.9 MiB); verify window up to 6 tokens,
  74.7 MiB of device buffers, 100% VRAM resident (zero-doorbell graph).
- VRAM 30.7 + 30.7 GiB used of 31.98 each; engine RSS 36 GB during the load, **2.4 GB idle** (the mmap pages go back).
  11 expert-pool workers.

**Numbers** (`bench/results/2026-10-03-community-2x-mi50/benchmark.py`, 3 runs per length, greedy, 256 output tokens,
0 reused tokens, out `/local/tmp/strata906/bench-out/`):

| prompt | prefill tok/s | decode tok/s | draft acceptance |
|---|---|---|---|
| 4,096 | **405** (383-406) | **57.5** (54.6-61.3) | 450/678 = 0.66 |
| 32,768 | **674** (673-675) | **56.3** (54.2-60.2) | 451/649 = 0.70 |

For comparison the community 2x MI50 **16 GB** / IQ1_M report measured 321 and 523 tok/s prefill and 50.1 and
47.8 tok/s decode at 4K / 32K. Correctness smoke: `What is 17 times 23?` -> `391` (4 tokens, 0.91 s round trip).

**ctest with `STRATA_GR_FAST=0`: 80 of 87** (gr_parity passes); the 7 left are the platform/harness ones in the table
above.

## Open items

- Report the `gr_parity` QFUSE parity gap (localized to the gfx906 `STRATA_GR_FAST` layout: `STRATA_GR_FAST=0`
  passes) and the `expert.cpp` AVX-512 SIGILL (plus the two test-harness skips) upstream; they are the difference
  between "79/87" and a clean run on an AVX2 + gfx906 box.
- PR #1187 stays unapplied unless a Q2_0-packed model is used.
- No model run measured yet on this box: no throughput numbers, no acceptance numbers. *(superseded - see "First
  end-to-end run" above)*
- Next measurements on this box: `--expert-cache 24576` (about 53 GiB of room vs the 46.8 GiB arena) to hold every
  expert in VRAM and delete the file fallback; `--max-context 131072` and a 128K run; `--prefill auto` / 8192 for
  prefill; and whether `--pcie-frac 0` (the gfx906 report's setting) still costs anything now that the cards hold
  the cache.

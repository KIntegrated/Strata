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

## 2026-10-27: latest stock vs this branch, the sfnx fork, and what a per-layer split would buy

Three questions: did the 3,404 upstream commits since `82f46a8` help this box, can the sfnx fork (every layer split
across all cards, hand-rolled PCIe sums instead of NCCL) be measured here, and if not, is its design portable.

### Latest main builds for gfx906 only with one compat patch

`origin/main` at `5e8a4cca` (0.2.7) does **not** compile for gfx906: `src/core/dflash2.cpp` picks its stream-priority
call with `#if defined(STRATA_USE_HIP)`, but the gfx906 build is `STRATA_HIP_GFX906` + the compat layer (it defines
`__HIP_PLATFORM_AMD__`, *not* `STRATA_USE_HIP`), so the CUDA branch is compiled and
`cudaDeviceGetStreamPriorityRange`, `cudaStreamCreateWithPriority` and `cudaStreamDefault` are unmapped. Three lines in
`include/strata/platform/hip_compat/strata_hip.h` fix it (`#define` to the `hip*` names). Worktree
`/local/git/strata-main`, branch `gfx906-latest-fix`, commit `f42a5021`; everything else (llama.cpp pin, IQ3_S pack,
MTP runtime) is unchanged. `strata-device --selftest` OK.

### Measured (same client, same prompts, cold runs only)

Client `bench/results/2026-10-03-community-2x-mi50/benchmark.py` pinned at `/local/tmp/strata906/bench_tool.py`, `--root`
the old tree for the tokenizer, 3 runs per length, 256 greedy tokens, prompt cache hits discarded (a warm repeat is
never a steady-state sample), two reps per arm in a fixed interleaved order. `O` = this branch's Oct-6 build,
`N` = latest main.

| arm | 4K prefill | 4K decode | 32K prefill | 32K decode |
|---|---|---|---|---|
| O, branch flags, model-card penalties on | 404.1 | 57.00 | 675.0 | 55.90 |
| O, penalties off | 401.2 | 57.13 | 667.5 | 55.98 |
| O + `--pipeline-windows 2 --trim-stage-weights --layer-split 26`, penalties off | 402.0 | **63.18** | 667.7 | **63.36** |
| N, branch flags (= auto split K=24) | 363.8 | 57.30 | 655.1 | 53.00 |
| N + pipeline + trim (split 26), penalties on | 393.2 | 57.10 | 664.7 | 54.50 |
| N + pipeline + trim, draft layer on card 0 (`STRATA_MTP_STAGE0=1`) | 390.8 | 57.20 | 650.9 | 54.90 |
| N + `STRATA_SPLIT_OVERLAP=1` | 362.2 | 58.90 | 659.0 | 50.70 |
| N + pipeline + trim + `--spec 6` | 388.9 | 56.34 | 648.0 | 52.13 |
| **N + pipeline + trim, penalties off** | 390.6 | **63.89** | 658.6 | **62.67** |

- **The 3,404 commits are not an uplift on this box.** Same flags: prefill -10% (404 -> 364), decode unchanged; with
  `--trim-stage-weights` prefill recovers to -2..-3% and decode is still unchanged. What did move decode is
  `--pipeline-windows 2` (+11% at 4K, +13% at 32K) - which this branch already had (the feature dates from #3173).
- `--spec 6` is worse than 4 here (56.3 vs 57.2). `STRATA_MTP_STAGE0=1` and `STRATA_SPLIT_OVERLAP=1` change nothing.
- The old build's auto split is K=26 and the new one's is K=24; with the explicit 26 the prefill gap narrows, so part of
  "N is slower" is the split choice, not the tree.

### The penalty gate silently disables the pipeline (upstream bug)

Latest main prints, per request, `--pipeline-windows: a request with repetition penalties (penalty_last_n) decodes
serially` (`generate.cpp`: `pl_serial = hist_n > 0`). `hist_n` comes from the wire request's `penalty_last_n`, which
`serve/server.py` sends whenever a repeat/frequency/**presence** penalty is on. `MODEL_CARD_SAMPLING["qwen4exp"]
["instruct"]` is `{temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5}`, so **every ordinary chat request of
this model carries `penalty_last_n=64`** and the pipeline — the +12% above — never runs. A client cannot see it. Only
`"sampling": {"presence_penalty": 0}` in the run config (or `--pipeline-windows 0` to make it explicit) changes the
outcome. Worth reporting upstream; on two cards it is a 12% decode setting.

### The sfnx fork cannot be measured here

`johnfink8/sfnx` is a from-scratch **CUDA** engine for one model (nvcc `-arch=sm_70`, tensor-core `mma`, CUPTI tracer,
`cudaHostAllocPortable`), 12 sources, no HIP/ROCm path anywhere in `Makefile`/`README`/`docs`/`src`. It is not a Strata
fork with a gfx906 switch off; there is nothing to build for this box. Its own 2-card numbers against Strata on 2
V100s (`docs/benchmarks.md`): code edit 152.7-154.4 vs 130.6-134.7 tok/s, prose 90-93.8 vs 64.5-68.2, 32K prompt
2,814-2,885 vs 2,071-2,120 tok/s — i.e. the prize at two cards is +17% to +37%, not the 3-card headline.

Its design (worth studying, not cherry-picking): every layer split across all cards — experts by FF width, GDN by
value heads, attention K/V by position (blocks of 4 round-robin, partial results merged), output head by vocabulary
third; hyper-connection mixes, router and embeddings copied on every card; the two sums per layer hand-written as GPU
threads storing into the peer's memory inside the graph (block-level flags around a ring), explicitly instead of NCCL.

### Where our 37.5 ms decode window actually goes

`STRATA_VERIFY_PROFILE=1 STRATA_DECODE_TIMING=1`, 4K prompt, `N` serial split (stage 0 = GPU0 layers 0-23, stage 1 =
GPU1 layers 24-47), 112 windows of 2.31 tokens: **18.15 + 19.34 = 37.5 ms** (39.9 measured window incl. hand-off).
Host-side per-layer work is **0.00 ms** (every routed expert is in a VRAM cache), so the window is pure GPU time.

Stage 0 (18.15 ms), by group: expert GEMV (VRAM hits) 4.05 (22%), GDN core (qkv/conv/ab/z/rec/out-proj) 4.23 (23%),
hyper-connections (6 kernels) 3.29 (18%) + QSA-layer HC 0.84, router+plan+bell 1.73 (10%), shared+quant 1.13 (6%),
QSA attention 1.6 (9%), the rest 1.3. Stage 1 additionally runs the output head, 1.87 ms.

### Inter-card sums on gfx906 are nearly free (probe)

`/local/tmp/strata906/peer_sum.cc` (hipcc, gfx906, two cards, P2P both ways confirmed): a kernel on **both** cards
writing its own contribution into the peer's buffer, then one add kernel a card — the sfnx mechanism — replaces RCCL.
Median of 5, 96 sums = the per-window count sfnx quotes:

| sums | type | peer-store sum | `hipMemcpyPeerAsync` + add |
|---|---|---|---|
| 1 x 5,120 | fp16 | 8.0 us | 8 us |
| 96 x 5,120 | fp16 | **0.334 ms** (3.5 us/sum) | 0.333 ms |
| 96 x 5,120 | fp32 | **0.765 ms** (8.0 us/sum) | 1.042 ms |

Against a 37.5 ms window that is 1-2%. (RCCL hung at its first collective in this single-process two-card harness, so no
RCCL figure; the sfnx note that NCCL costs 85-110 us a small all-reduce over PCIe is consistent with our earlier
finding that TP=2 on gfx906 buys nothing for decode.)

### Verdict on porting the per-layer split

The two things sfnx depends on both hold here: peer sums are cheap (0.3-0.8 ms/window) and the window is pure GPU
work with no host bottleneck to hide behind. The blocker is what the window is made of: **experts are only 22% of it.**
Splitting only the routed experts by FF width — the cheapest piece of sfnx's design, and the one that maps onto
Strata's existing `PeerExperts` (`--peer-device`, which already computes a second card's experts but returns rows
through mapped host memory) — is capped at about **1.11x**. Anything close to sfnx's 2x needs the hyper-connection
reads (23%), the GDN core (23%), the router/plan/bell (10%) and the attention (9%) split across the cards too, plus a
partial-attention merge and a vocabulary split of the head. That is a redesign of the per-layer path, not a port: none
of sfnx's kernels can be reused (different ISA features, different layouts, different quant formats).

Cheaper things in the same direction, in order of effort: (1) `--peer-device`/`--remote-expert-opt` with peer **stores**
instead of the mapped-host bounce (bounded change, 22% group); (2) reduce the router/plan/bell 1.73 ms and
shared+quant 1.13 ms per stage (28% of a stage's window is bookkeeping, and it is the part a split would otherwise
duplicate); (3) `--pipeline-windows 2` is already the +12% and needs no port.

## 2026-10-27: hipfire's gfx906 Q2-Q4 kernel work - what transfers

`/home/kread/git/hipfire` is a from-scratch AMD engine with the deepest public gfx906 kernel work we have (tiled dp4a
MMQ, a wave64 GEMV family for HFQ4/HFQ6/MQ4, FWHT-rotated sub-4-bit formats, fused projections, and a
kernel-metadata -> PMC-counter methodology). Read against this box's measured stage table (18.15 ms stage-0 window:
experts 22%, hyper-connection reads 23%, GDN core 23%, attention 9%, router/plan/bell 10%, shared+quant 6%).

**Already at parity - do not port.** (1) The decode GEMV topology: hipfire's hot kernels put two rows in one wave64 and
interleave four groups; Strata's `mode 7` does the same (row0/row1 in one wave, tokens inside the K loop, Q8_1
activations, LDS-staged activations, IQ table lookups). hipfire's own decode investigation ended by discovering its
kernels already had that topology, i.e. the lever is spent. (2) The prompt path: hipfire rebuilt llama.cpp's tiled
MMQ (nwarps=4, runtime mmq_x, load-defer); Strata's native-pack prompt path *runs* llama.cpp's MMQ, and 390-670 tok/s
on this 35B-class model is that path working.

**Transfers, ranked by expected value here.**

1. **A VGPR/spill audit of the hyper-connection kernels** (23% of the window, the largest non-expert group). Metadata
   out of `build-906/CMakeFiles/strata_kernels.dir/src/kernels/cuda/` (clang bundle -> `llvm-readelf --notes`):
   `gr_down_v3_kernel<1,6,true>` is **256 VGPR with 956 B/thread of spills** (`<1,5,true>` 636, `<1,4,true>` 312);
   `gr_up75_kernel` variants spill 52-104 B; the read path's hot kernels sit at 239-240 VGPR, i.e. 1-2 waves/SIMD.
   hipfire's single most valuable gfx906 lesson is exactly this: a *correct* tiled kernel with 2,121 spilled VGPRs and
   7,048 B/thread of scratch ran 7.4x slower than its FP16 reference (46.7 tok/s) until the tile was resized, which
   took it to 120.9 (+159%), and 0.009% LDS bank conflicts proved the spilling, not LDS, was the story. Their
   remedies: resize the tile, hoist wave-uniform scale/zero-point to SGPRs with `__builtin_amdgcn_readfirstlane`
   (`sgpr_broadcast_*`; they measure <5% a kernel but for free), keep `__launch_bounds__` in the band that keeps the
   wanted waves/SIMD. Note `gr_down_v3` is not the default read on HIP (`gr_v3_default_on` returns false for HIP),
   so the spills cost nothing today - the finding is the audit habit plus the v3 variants being unusable as-is.
2. **Across-quad prefetch in the hot GEMV loops** (experts 22%, GDN qkv/z/out-proj 13%). hipfire issues an inline-asm
   `global_load_dword` for the next iteration's weights: **+4.8% end-to-end** on the residual GEMV (51.9 -> 54.4
   tok/s), and **nothing** on the other three kernels - the +17 VGPR it adds moved `fused_qkv` from 5 to 4 waves/SIMD
   and cancelled the L2 win. Their L2 hit rate justified it (40-47% on the hot GEMVs: the weights, not the
   activations, miss). Rule to carry over: prefetch one kernel at a time and check the VGPR band before believing it.
3. **The fused gate/up + SwiGLU + q8_1 launch - measured, +2%, token-identical.** Strata already has it as expert
   `STRATA_EXP_MODE=8`, but gfx906's default is mode 7. Interleaved A/B (E7, E8, E7), penalties off, pipeline on:
   mode 7 **63.94 / 64.01 tok/s** at 4K and 62.51 / 62.48 at 32K; mode 8 **65.23** and **63.75** (+2.0% both
   lengths, prefill unchanged at 390). Three greedy prompts (code, prose, a function header) came back
   **character-identical** between the modes, as the mode-8 comment claims ("bitwise equal to mode 0"). Worth asking
   upstream to default mode 8 on gfx906; until then it is one env var in the run config.
4. **GDN state requantization cadence.** hipfire's `requant GDN Q8/Q4 state per-token` and "FP32/Q4 DeltaNet state in
   spec-decode" work is the same shape as Strata's GDN `q8`/`rec` stages (1.9 ms of a stage). A cadence knob, cheap
   to try, sign unknown: hipfire's default became single-end requant with per-token as the opt-in.
5. **FWHT rotation + MQ-style sub-4-bit formats** (their MQ3 is a working 3-bit format, quality threshold ~9B models;
   MQ2 needs a Lloyd-Max codebook). This is a *model-side* format change (rotate the weights offline, rotate the
   activations per token, with `fused_rmsnorm_mq_rotate` in the hot path at 5.2% of their decode) plus a new packer
   and kernels - not a port. On this box the payoff is **capacity, not speed**: an IQ3_S-class model at MQ3 size would
   free ~13 GB for context and expert headroom rather than add tok/s.
6. **LDS bank-conflict methodology.** Their headline: a stride that is a multiple of 32 (the gfx906 bank count) is a
   64-way conflict, 47% `LDSBankConflict`, 14% wallclock; +1 int of padding and `ds_read_b128` alignment (stride 40 at
   large tiles) fixed it. Checked Strata's expert-path LDS staging: one token at a time with lanes on consecutive
   words, so the 1,440-int token stride (45 x 32) does not collide. Keep the rule for any new tiled kernel; nothing to
   fix today.

## 2026-10-27: hyper-connection reads - the spill lead was a dead end, a K-split is worth 3%

The lead from the hipfire survey was a VGPR/spill audit of the hyper-connection (GR) kernels, 23% of the decode window.
Done; it splits into "nothing to fix" (the spills are in code that does not run here) and "one real lever" (the grid is
41 blocks wide for a 13 MB read).

**The audit.** Metadata from `build-906/CMakeFiles/strata_kernels.dir/src/kernels/cuda/fused_gr.cu.o` (clang bundle ->
`llvm-readelf --notes`). The GR read the engine actually runs on this box is the **staged** variant with
`STRATA_GR_FAST` (startup line: "the hyper-connection read runs as staged ... checked bit for bit against the plain
read"): `gr_down_staged_kernel<1..6>` 88-122 VGPR / **0 spills**, `gr_norm_fast_kernel` 109 / 0, `gr_up_fast_kernel`
119 / 0. The spilling kernels (256 VGPR, 956 / 636 / 312 B of scratch) are `gr_down_v3_kernel<1,6|5|4,true>`, i.e.
the opt-in `STRATA_GR_V3` two-kernel read - off here, and see below, it cannot turn on. So hipfire's headline failure
mode is not present in this path; what it taught is the habit of asking.

**Where the time is.** A GR read is 13.19 MB of bf16 weights (`w_down` 320x10,240 + `w_up` 10,240x320 + inject), 2 per
layer (the two streams), 48 per window per card = **630 MB**, and it costs 3.14 ms of an 18.15 ms stage.
`fused_gr_bench` (16 cold weight sets, the engine's own harness) at T=3, one read, median of the runs:

| what runs | read | norm | down | up | the read's bytes/s |
|---|---|---|---|---|---|
| plain (the bench's default variant) | 74.7 us | 11.0 | 40.6 | 28.5 | 176 GB/s |
| split (`STRATA_HC_SPLIT=1`) | 73.5 us | 11.0 | 38.9 | 28.5 | 179 GB/s |
| **staged + fast (what the engine runs)** | **64.5 us** | 11.0 | 29.9 | 28.3 | **204 GB/s** |
| staged + the q8_1 image written inside the read (QFUSE, as in the engine) | 68.9 us | 11.0 | 29.6 | 33.3 | 191 GB/s |
| `STRATA_GR_SPLIT=1` (K-split down, no q8 image) | 65.2 us | 11.2 | 30.4 | 28.5 | 202 GB/s |
| `STRATA_GR_V3=1` | **refused on gfx906** | | | | |

So the group runs at ~200 GB/s of the card's ~1 TB/s, and at the stamp level it is three kernels that each stream
weights once: this is memory-level parallelism, not ALU and not spills (41 blocks for the down projection, one 20 KB row
per warp). `STRATA_GR_V3` - the read built to fix exactly that with 164/328 blocks - is declined here: "needs the
two-half split on this card, which fails its checks (#375)", because its down asks for `T x N` floats of dynamic LDS
(61 KB at 6 tokens) against this card's 64 KB opt-in limit.

Server-level A/B (all with `STRATA_VERIFY_PROFILE=1`, which itself costs ~7% - the same config reads 60.91 with the
stamps against 65.23 without, so these arms compare only among themselves):

| arm | 4K decode | 32K decode |
|---|---|---|
| staged + fast (control) | 60.91 | 59.88 |
| `STRATA_HC_SPLIT=2` explicit (same as the control) | 60.85 | 59.84 |
| `STRATA_HC_PERSIST=1` | 60.91 | 59.59 |
| `STRATA_GR_SPLIT=1` | 62.51 | 59.80 |
| `STRATA_GR_FAST=0` | 59.04 | 57.97 |

Clean, interleaved, no stamps (control E8 = 65.23 / 65.29 / 65.22 at 4K and 63.75 / 63.76 / 63.68 at 32K over three
sessions - the arm reproduces itself to 0.1%):

| arm | 4K decode | 32K decode |
|---|---|---|
| E8 (mode 8, pipeline, penalties off) | 65.29 | 63.76 |
| `STRATA_GR_SPLIT=1` (G1, two runs) | **67.41 / 67.47** | 62.16 / 60.21 |
| `STRATA_QFUSE=0` (G2) | 65.27 | 63.76 |

**+3.3% at 4K from `STRATA_GR_SPLIT=1`, and no mechanism found for it yet.** The isolated read says the split down is
not faster than the staged one (30.4 vs 29.9 us), turning QFUSE off reproduces nothing (65.27), and 32K is
inconclusive (its arm spread is larger than the effect). Two interleaved runs landing on 67.41 / 67.47 against a
control that reproduces to 0.1% says the effect is real; what it is not is the GR kernel. The prime suspect is the
downstream difference the source documents - the split path returns "no q8_1 (the caller quantizes)", so the caller
takes a different quantize/attention path - which the bench cannot see. **It also changes the numbers**: three greedy
prompts against the same config without it, two diverge (after 28 and 160 characters, both coherent continuations), one
is identical, exactly as the source says ("another summation order ... a greedy tie can flip", and `gr_parity`'s
multi-token-equals-single-token contract no longer holds). So it stays opt-in until both the mechanism and the quality
are measured.

**The next step, with the numbers it has to beat.** (a) Staged *and* K-split in one kernel - each helps, neither of the
two existing variants has both: the down would go 40.6 -> ~15 us. (b) Fold the norm into the down block (the v3 read
does exactly this; on gfx906 it only has to stop asking for `T x N` floats of LDS - stage 2 tiles like the staged kernel
does, which is the reason v3 is refused): 11.2 -> 0 us. (c) The up projection's 320-wide reduction, 28.5 us at 160
blocks, same treatment. All three land the read near 27-30 us, the group at ~1.2 ms, the stage at 16.2 ms and decode at
about +10%. Also closed for this config: `STRATA_HC_REQ8` (int8 HC weights, 0.56x the bytes) is refused on a layer split
by design ("does not support a layer split yet"), so the one 2x byte reduction on the table is not available to a
two-card run.

### 2026-10-28: the first pass at the GR kernels - what shipped, and the roofline that reframes it

**Shipped** (`strata-main` /local/git/strata-main, branch `gfx906-latest-fix`, commit `a8e15079`, opt-in
`STRATA_GR_V3=1`, `gr_parity` with `STRATA_GR_FAST=0`: 0 failures, default paths untouched):

- The opt-in split read (`STRATA_GR_V3`, 41 blocks -> 41 x HC x S) now runs on this card at all: its down projection
  needs `T x N` floats of dynamic LDS (61 KB at 6 tokens) which a 64 KB opt-in card cannot stage, so the check declined
  and the default read ran (that is the "fails its checks (#375)" line every earlier attempt printed). The split count
  now falls back 5 -> 2 -> 1 and takes the largest that fits both the card and the caller's scratch; five slices are
  12.3 KB, and the per-slice sums moved off a hardcoded "room for S = 2" offset. This **folds the norm pass in**
  (11.0 us of the read -> 0).
- `gr_v3_finish_kernel` (one block a token; a single block for all tokens measured **28 us** of latency) turns the
  partials into `lo` / `rs` / `inject_out`, so the split read can use the same fast up kernel as the default read - the
  v3 up kernel recomputes `lo` in every one of its 160 blocks (5 x HC x LR floats a token), which cost +12.7 us.

Measured with `fused_gr_bench`, cold weights, 16 sets: read **64.6 -> 59.7 us** at T=3 (T=1: 49.6 -> 45.2, T=6:
96.0 -> 95.5). End to end that arithmetic is ~1.5% of a window, and a 4K arm measured 65.81 against 65.29 for the
control - inside the arm's own spread. **So this is a ~1% lever, not the 10% the bandwidth ratio suggested.**

**Why, from a bare-streaming probe** (`/local/tmp/strata906/hc_stream.cc`: the same 6.25 MB, 320 rows x 10,240 bf16,
the same grid shape, weights only):

| slices (grid) | 1 quadruple in flight per lane | 2 | 4 |
|---|---|---|---|
| 1 (41 blocks, the engine's shape) | 24.3 us / 270 GB/s | 16.4 / 400 | **13.4 / 489** |
| 2 | 15.3 / 429 | 12.7 / 514 | **12.2 / 539** |
| 5 | 22.4 / 292 | 19.4 / 337 | 18.6 / 353 |
| 20 | 17.0 / 384 | 14.3 / 458 | 15.9 / 411 |

Three facts come out of it, and they decide the shape of any future work:

1. **In-flight depth is the lever, not bandwidth**: at the *same* grid, 4 independent 16 B loads a lane take the read
   from 270 to 489 GB/s (-45%).
2. **The grid is not the lever**: 1, 5 and 20 column slices all sit between 270 and 460 GB/s; the engine's split-down
   variants in the bench agree (staged 30.1 us, K-split 30.4, v3 five-slice 28.5 at T=3).
3. **The read is not bandwidth-bound at all**: halving the weight bytes (the Q8_0 hyper-connection weights, `f == 2` in
   the bench) changes nothing at T=3 (65.1 vs 64.5). Which also means `STRATA_HC_REQ8` would buy VRAM, not speed.

The engine's staged kernel already has 5 quads of weight loads in flight per lane (HQ = 5), so it is not short of depth
either: what costs it the difference is the LDS staging dance - 8 tiles, twice `__syncthreads()` a tile, ~16 barriers a
read - against a probe that has none. Its LDS budget is the binding constraint (2 buffers x T x 1,280 floats = 61 KB at
6 tokens, i.e. the whole 64 KB), which is why the tiling exists: the alternative, letting each of 320 warps read the
40 KB activation from L2 itself, is 77 MB of L2 traffic at T=3, worse than the barriers.

So the remaining headroom in this group is real (219 GB/s against a 490-540 GB/s stream) but it needs the down
projection restructured around fewer barriers - a per-token LDS stage, or an activation in registers for the small-T
windows that dominate here - not another knob. Everything measured so far says the payoff of that rewrite is 0.5-1 ms
of an 18 ms stage, i.e. **1-5% decode**, and it should be scoped against the other 78% of the window first.

## 2026-10-28: janus-reith/strata-gfx906 - what that fork does, and the +22% we get from one of its switches

`/local/git/strata-fork` (fork of upstream v0.1.45, last commit 2026-10-18). Its own numbers, 2x MI50 32 GB, IQ3_S,
`--prefill 4096`, prompt / decode tok/s: 8K **526 / 57.4 -> 699 / 58.4**, 32K **709 / 58.0 -> 925 / 60.8**, 128K
**736 / 54.7 -> 947 / 54.8** (+33 / +30 / +29%). Its own sentence: "Generation speed stays the same" - the whole fork
is the *prompt* path.

What it changes, in its own commits:

| part | switch (default ON there, `=0` turns it off) | what it is |
|---|---|---|
| repacked expert GEMM | `STRATA_PF_RP` | mx-llama.cpp's int8 repacked IQ3_XXS / IQ3_S / IQ4_NL expert GEMM vendored into `src/prefill/rp/` (MIT), bitwise equal to the MMQ path |
| dense projections in int8 | `STRATA_DENSE_MMQ` | `Gemm::native_mmq` compiled onto the gfx906 build (`#if defined(STRATA_PREFILL_MMQ) \|\| defined(STRATA_HIP_GFX906)`), plus a new `STRATA_DENSE_MMQ_SKIP` (default `attn_k.,attn_v.`) that keeps K/V on FP16 "which keeps the draft head's acceptance" |
| dense repacked GEMM | `STRATA_DENSE_RP` | Q8_0 / Q5_K / Q6_K / IQ4_NL / IQ4_XS through the repacked GEMM |
| K-quant MMQ kernels | `STRATA_MMQ_KQ` | upstream's opt-in K-quant MMQ instances |
| FP16 prompt GEMMs | `STRATA_HIP_PROMPT_F16` | upstream's opt-in (#835); their comment on it: "reads long prompts about 2x faster" on RDNA2, and it is **not bit-identical** (each 16-bit GEMM's output is rounded to FP16) |

All five are turned on for gfx906 with `setenv(..., 0)` in `main()` (`src/program/generate.cpp`), so an explicit setting
wins. Also IQ4_NL experts on gfx906, two upstream build fixes, and an unrelated `system_to_user` option.

**Measured here** (our 2x MI50 32 GB, IQ3_S pack, E8 config = mode 8 + pipeline + penalties off, our harness, 3 runs,
cold only; each arm one boot, baseline re-measured in the same sessions):

| arm | 4K prefill | 4K decode | 32K prefill | 32K decode |
|---|---|---|---|---|
| baseline | 390.4 | 65.09 | 657.4 | 63.60 |
| `STRATA_HIP_PROMPT_F16=1` | **475.6 (+22%)** | 63.52 | **803.1 (+22%)** | 63.20 |
| `STRATA_MMQ_KQ=1` alone | 390.3 | 65.10 | 658.1 | 63.67 |
| `STRATA_MMQ_KQ=1` (control, before) | 390.4 | 65.09 | 657.4 | 63.60 |
| F16 + `STRATA_DENSE_MMQ=1` | 477.2 (+22%) | 64.97 | 807.4 (+23%) | 63.65 |
| F16 + dense MMQ + KQ | 476.5 (+22%) | 67.91 | 807.8 (+23%) | 61.28 |

- **One switch, `STRATA_HIP_PROMPT_F16=1`, is +22% prompt processing at both lengths** on our build (v0.2.7), decode
  unchanged. It is upstream code, opt-in because it rounds each prompt GEMM's output to FP16; the fork defaults it on.
- `STRATA_DENSE_MMQ=1` (upstream code as well - our gfx906 build already compiles `native_mmq`, the log line is
  "prefill gemm: dense MMQ on") adds nothing on top of F16 here: this pack's dense weights are Q8_0/Q4_K, and the FP16
  path after the switch is already the fast one.
- `STRATA_MMQ_KQ=1` is inert for an IQ3_S pack (no Q5_K/Q6_K dense tensors).
- Three greedy prompts (a code file, a prose paragraph, a function header) through F16 + dense MMQ came back
  **character-identical** to the baseline, so the FP16 rounding did not flip a token on any of them - evidence, not a
  proof, and the reason `STRATA_HIP_PROMPT_F16` stays a switch rather than a silent default.
- Not ported: `STRATA_PF_RP` / `STRATA_DENSE_RP`, the fork's vendored repacked int8 GEMMs. That is the remaining piece
  of their stack (vendoring mx-llama.cpp's `src/prefill/rp/` into our newer tree), and the numbers above say the F16
  switch is where most of the +30% comes from.

### 2026-10-28: mx-llama.cpp's repacked GEMM (janus-reith's `STRATA_PF_RP`) - vendored, not yet live

The fork's repacked expert GEMM is mx-llama.cpp's (MIT), vendored in `src/prefill/rp/` (2,452 lines: `repack-common.cuh`,
`repack-kernels.cuh`, `repack-convert.cuh`, `repack-iq3.cuh`, `repack-iq4xs.cuh`) plus its glue `src/prefill/rp_moe.cu`
(402 lines: the repack of a gathered expert, the routing tables, the launch) and `include/strata/prefill/rp_moe.hpp`.

**Vendored into `/local/git/strata-main` (commit `9dc81e86`)**: the sources are in the tree, `rp_moe.cu` compiles into
`strata_mmq`, and nothing calls it - the prompt path still runs llama.cpp's MMQ.

**What the hook needs** (janus-reith `6a09745`, `ddff71c`, `d28018f`): inside the prompt loop, `rp_gu` / `rp_d` beside
the MMQ products for a supported type, `slot_gu` / `slot_d` from `rp::matrix_bytes` in place of `mmq_gub` / `mmq_db`,
`rp::gather_group_*` in place of `mmq::gather_native`, and the group buffers sized for repacked slots
(`rp::sized()`). Its diff applies to this tree (v0.2.7) with two small conflicts, but **the runtime wiring is wrong
here**: with `STRATA_PF_RP=1 STRATA_PF_RP_CHECK=1` (the fork's own bitwise check against MMQ) every group came back
**all zero**, then +-inf, and the prompt produced no text - the repacked slots are never written on this tree's gather,
which has since grown the streamed walk (`gg_ents`, `cur_entry`) and `wmma_l` that the fork's v0.1.45 loop does not
have. Reverting the hook left the tree building and behaving exactly as before (the vendored sources are inert).

**Is it worth finishing?** The fork's +30% prompt is its whole stack; ours already has +22% of it from
`STRATA_HIP_PROMPT_F16=1` alone, and its next piece, the dense int8 MMQ, measured **nothing** on this pack. So the
repacked expert GEMM is chasing the remainder - a few percent of prompt processing - against a rewrite of the
gather/flush/product path in a 7,100-line function. Worth doing when prompt speed matters more than decode (65K
contexts on this box), not before.

## 2026-10-28: the serving config now - 256K context, images, two parallel sessions

Running: `/local/git/strata-main/build-906/strata` (latest main `5e8a4cca` + the compat patch `f42a5021`), config
`/local/tmp/strata906/cfg/SERVE.json`, transient unit `strata-server`, log `/biglocal/strata/logs/strata-SERVE.log`.
Mode 8 + `STRATA_HIP_PROMPT_F16=1` + `STRATA_DENSE_MMQ=1`, `--pipeline-windows 2 --trim-stage-weights`, `--kv int8`,
`STRATA_ROUTE_TAIL_SKIP=0` (routing-tail pruning off; it was already off here - the engine only turns it on when not
nearly every expert is cached, and 97.9% are), and now `--max-context 262144 --batch 2 --vision`.

**What the boot says** (`--batch 2`, 256K, panel 26/24):

- `--pipeline-windows 2 is off: not with --batch slots` - the two are exclusive, so two parallel sessions cost the
  pipelined single-request decode.
- `--batch: 2 slot sessions on CUDA0 (1.87 GiB each)`, `CUDA1 (1.86 GiB each)`: each slot holds a **full 262,144-token
  int8 KV in 1.87 GiB**, i.e. 7.2 KB a token over 26 layers. Two slots take 3.74 GiB a card.
- expert cache **12,976 slots / 23.58 GiB** (CUDA0) and **11,085 / 22.28 GiB** (CUDA1) = **24,061 of 24,576 profiled
  pairs, 97.9%**, so the capacity comes almost entirely out of the reserve, not out of the model.
- `/health`: `max_context 262144`, `images true`. VRAM 31.4 + 31.8 GiB of 31.98 used; RAM 14 GiB (the resident
  experts plus the encoder).

**Images.** `tools/vision` built CPU-only (`build-vision/bin/strata-vision`, `-DSTRATA_PORTABLE=OFF`, the pinned
llama.cpp), config block `"vision": {exe, mmproj: /data/models/strata/mmproj-Qwen3.8-Flash-Next-BF16.gguf, model,
gpu: false, max_tokens: 300, threads: 8}`; the server adds `--vision` itself. End to end: a picture of `4217` asked
"What number or code is in this picture?" answered **`4217`**, 305 prompt tokens (the CPU encoder's 300-token cap plus
the text). The encoder loads its 907 MB mmproj in 8.3 s and runs on 8 threads.

**Speed, this config** (same harness, cold runs, 3 runs):

| | 4K | 32K |
|---|---|---|
| prefill tok/s | 433.5 | 788.1 |
| decode tok/s | 54.90 | 54.10 |

Against the same build with **one** session and `--pipeline-windows 2` (477.2 / 64.97 at 4K, 807.4 / 63.65 at 32K):
two sessions cost **-9% prompt and -15% decode** on a single request, and buy two requests at once - 2 concurrent
requests finished in 4.7 s wall ("strata batch: slot 1 takes 20 tokens ..."), each answering normally.

So: 256K, images and two slots all fit; the price is the pipeline, which `--batch` forbids. `SERVE.json` keeps 2 slots
as asked; `cfg/BEST.json` is the one-session variant for a single interactive user.

### 2026-10-28: what the second slot costs, measured - it is not VRAM

VRAM is not the reason. At `--batch 2 --max-context 262144` the boot still holds **24,061 of 24,576 profiled expert
pairs (97.9%)**: two full 256K int8 KVs cost 1.87 GiB each a card, and the caches only gave up 2% of their pairs.

The cost is the window. Engine timing lines, same 4K prompt, one request at a time:

| | windows | tokens/window | ms/window |
|---|---|---|---|
| one slot, serial | 111 | 2.31 | 39.9 |
| one slot, `--pipeline-windows 2` | 106 | 2.42 | **37.9** |
| `--batch 2`, one slot active | 110 | 2.33 | **44.5** |

Tokens per window are the same, so drafting and acceptance are intact - the window itself got 12-17% dearer. Two
engine-side reasons, both in the log:

1. `--pipeline-windows 2 is off: not with --batch slots` - the two features are exclusive, so the +5-12% of overlap a
   single conversation gets is gone.
2. `--batch-mtp is off: a layer split with --batch pipelines the slots in groups by default and the pipelined groups run
   no slot drafts` - in the default batch mode the slots' groups are pipelined across the two cards and **MTP slot
   drafts are switched off**. Forcing `STRATA_BATCH_MTP=1` is overruled by that same line (set `--batch-groups 1` or
   `STRATA_BATCH_MTP_SERIAL=1` to keep MTP with serial windows instead - not measured here).

And the reason the second slot does not buy throughput back: **the decode window is already GPU-saturated** (the
window breakdown is 0.0 ms of host work; the card does all of it). Two conversations share that time rather than
filling idle capacity. Measured with both slots busy, 256 tokens each:

| | per request | aggregate |
|---|---|---|
| 2 concurrent requests | **27.4 and 27.3 tok/s** | **54.5 tok/s** |
| 1 request, same config | 54.9 | 54.9 |

So on this box `--batch 2` halves each request and leaves the total where it was. Batching pays where a window is
latency- or host-bound (small experts, a slow CPU pool, launch-bound kernels); here the GPU is the limit, so there is
nothing for the second slot to overlap with. It stays useful for *responsiveness* (two people do not queue behind each
other) - the run config keeps it as asked - but a single interactive user is better served by one slot with
`--pipeline-windows 2` (65 tok/s against 55).

### 2026-10-28: the vision tower on the GPU (gfx906), and back to one slot

`tools/vision`'s CMake has four backends; only two concern this box:

| build | program | here |
|---|---|---|
| default (CPU, AVX2-baseline or native) | `strata-vision` | **3501 ms** for one picture (276 image tokens), 8 threads, no VRAM |
| `-DSTRATA_VISION_HIP=ON -DSTRATA_VISION_HIP_ARCHS=gfx906` | `strata-vision-hip` | **199 ms** for the same picture (**17.6x**), ~1.5 GB of VRAM next to the engine |
| `-DSTRATA_VISION_CUDA=ON` / `SYCL` / Metal | NVIDIA / Intel / Mac only | not this box |

Both built here from the pinned llama.cpp; the HIP one is a plain ggml-hip build for gfx906, so nothing in the tree
needs changing - upstream's "images not done on gfx906" (docs/AMD_HIP.md) is about *nobody having run it*, not about a
missing path. Wired as the config's `"vision": {exe: ...strata-vision-hip, cpu_exe: ...strata-vision, gpu: true,
cuda_device: 0, max_tokens: 1024}`: the server starts the GPU reader and **falls back to the CPU reader by itself** if
it cannot start (another program holding the VRAM), which is the reason to name both.

Two changes that came with it: `--vram-reserve-mib 2000` (was 600) so the tower always has room - the expert cache
still ended at **13,312 + 11,264 = 24,576 slots, 100% of the profiled pairs**, i.e. the reserve cost nothing - and
`max_tokens: 1024` instead of the CPU's 300 (llama.cpp's own warning: Qwen-VL wants at least 1024 image tokens for
grounding; encoding is cheap enough now).

Verified through the server: `code4217.png` -> "4217" (372 prompt tokens, 3.0 s wall), `big1024.png` -> an invoice read
verbatim (1,046 image tokens, 6.5 s wall, the 1,024-token cap now reached).

**Back to one slot** as asked: `--batch` removed, so `--pipeline-windows 2` is live again. `cfg/SERVE1.json`, the same
256K and the same vision section. Measured, cold runs, 3 runs:

| | 4K | 32K |
|---|---|---|
| prefill tok/s | 437.0 | 789.4 |
| decode tok/s | **64.50** | **63.20** |

against 433.5 / 54.90 and 788.1 / 54.10 with two slots - the pipeline is back and the second slot's cost with it.

### 2026-12-06: latest upstream main builds for gfx906 (four fixes)

`origin/main` `209be8e61` ("Merge Control 0.1.75.2 ...") - 9,689 commits past our base `82f46a8`, the tree now laid
out as `app/ | engine/ | terminal/`. The documented gfx906 recipe does **not** configure as printed:

```sh
cmake -S engine -B build-906-main -G Ninja -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++
```

Four breakages, all in code that is new since 0.2.7, all of them of the class PR #1083 fixed (a gfx906 build defines
`STRATA_HIP_GFX906` (and, for it, `STRATA_ENABLE_CUDA`), never `STRATA_USE_HIP`, and has no nvcc). Branch
`gfx906-main-build`, commit `d3a50c04d`:

| where | what | fix |
|---|---|---|
| `engine/src/inkling2/CMakeLists.txt` | `enable_language(CUDA)` + `find_package(CUDAToolkit REQUIRED)` under `if(STRATA_ENABLE_CUDA)`: configure dies "Failed to find nvcc" | add `AND NOT STRATA_HIP_GFX906` (the idiom already used in the root `CMakeLists.txt` and `cmake/backends/cuda.cmake`) |
| `engine/include/strata/kernels/kv_fp8.hpp` (new FP8 KV path) | uses `__host__ __device__ __forceinline__` before any CUDA/HIP runtime header is in scope (`qsa.cu` includes `kv_stream.hpp -> qsa_decode_attn.hpp -> kv_fp8.hpp` ahead of its own `<cuda_runtime.h>`); nvcc force-includes `host_defines.h`, a HIP build gets `hip_runtime.h` from hipcc, the compat build got neither | include `<cuda_runtime.h>` under `__CUDACC__ \|\| __HIPCC__` |
| `engine/src/core/peer_experts.cpp` | `p2p_topology_safe`'s CUDA-only PCIe probe uses `cudaDeviceGetP2PAttribute`, `cudaDevP2PAttrNativeAtomicSupported`, `cudaDeviceGetPCIBusId` under `#if !defined(STRATA_USE_HIP)` | same gate: `&& !defined(STRATA_HIP_GFX906)` - the wave32 HIP path already returns true there and `p2p_copies_data()` still tests the copy before P2P is used |
| `engine/include/strata/platform/hip_compat/strata_hip.h` | `cudaErrorInvalidValue` (gdn_chunk.cu; `cudaErrorNotSupported`, `cudaErrorUnknown` used elsewhere) unmapped | three `#define`s |

Result: `ninja -C build-906-main strata strata-device` = **89/89, no failures** (log `/local/tmp/strata906/build906main.log`);
`build-906-main/strata --version` -> `0.1.75.2`, `--families` -> `qwen4exp`, and `strata-device --selftest` is OK on an
MI50 (~32 GiB free seen, arena/over-allocation checks pass). Not yet done: a model load on the new binary (it is a
much newer engine than the 0.2.7 one we benchmarked) and any measurement.

### 2026-12-06: the box changed, the tracker paid off, and the 4-card load lottery

**The machine is not the one this log was written on.** It now has **four** MI50s (4 x 32 GB = 128 GB VRAM) and only
**15 GiB of system RAM** (was 46 GiB), uptime ~12 h, `/local` 35 GB free, `/biglocal` (Kingston SATA) 190 GB free. The
model GGUFs have moved off `/biglocal` to NFS (`/data/models/strata/IQ3_S/`, shard 1 54.8 GB + shard 2 28.8 GB PLE) -
they are now copied back to `/biglocal/strata/models/IQ3_S/` (both sizes verified) because every load reads them and the
PLE table is read per token.

**Latest upstream main builds for gfx906** (`origin/main` `209be8e61`, 9,689 commits past our base, `app/|engine/|terminal/`
layout). The documented recipe does not configure as printed; branch `gfx906-main-build` (commit `d3a50c04d`) has four
fixes - inkling2's `enable_language(CUDA)` under `STRATA_ENABLE_CUDA` (needs `AND NOT STRATA_HIP_GFX906`), `kv_fp8.hpp`
using `__host__/__device__/__forceinline__` before any runtime header, `peer_experts.cpp`'s CUDA-only P2P probe, and three
missing `cudaError*` mappings. Result: `ninja strata strata-device` 89/89, `strata 0.1.75.2`, `--families` = `qwen4exp`,
`strata-device --selftest` OK.

**The tracker has the whole gfx906 scene, and it is unmerged.** Our four fixes are essentially **PR #8409** (opened the
same day: same inkling2 guard, same peer_experts guard, plus `cudaErrorInvalidValue`, a `__forceinline__` fallback and a
`STRATA_NO_KV_FP8` geometry opt-out); the nvcc stop is **issue #7787**. Also open: **PR #5361** "gfx906 performance
branch - fastest known 4xMI50 Flash-Next numbers" (0.2.7 + 21 commits: vendored mx-llama repacked GEMM prefill stack,
MMVQ/DPP decode kernels, a `--prefill-pipe` that stops a layer-split prefill from running one card at a time; claims
125 tok/s decode, 1,250 tok/s prefill-8K, 1,766 tok/s prefill-32K, on 4x MI50 with **250 GB RAM**), **PR #6622** (the
same "rp prompt-path stack" as a graft), **#6414/#7272/#7273/#8331/#8430/#8124** (reference build, P2P compat macros,
iq_kernels, q4_lite configure, HIP dequant, OSP pipeline), **#6838** (2x MI50 decode regression 0.2.18 -> 0.2.20),
**#8410** (today's MI50 32 GB Qwen4-35B benchmark). Our own build fixes are therefore worth folding into #8409 rather
than re-filing.

**PR #5361 builds here unpatched** (worktree `/local/git/strata-5361`, `build-int6`, 165/165 targets, the old 0.2.7
recipe with `-DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++` and the pinned llama.cpp). It also serves the model -
a single card answers the smoke prompt correctly (`\n\n thinking\nThe user wants me to...`, thinking on, 1 GPU).

**The blocker: the multi-GPU expert-cache fill is a lottery on this boot.** `ExpertCache::fill_slot_blocking:
unspecified launch failure` (`hipErrorLaunchFailure`) on the 2nd..4th card, at a varying pair index, in the newest
engine, in the int6 branch, and in the **old October binary that passed the same 2-card load** - so not an engine
regression:

| # | engine | files | GPUs | cache fill |
|---|---|---|---|---|
| 1 | main 0.1.75.2 (new server) | NFS | 4 | CUDA2 failed @ 770 |
| 2 | main 0.1.75.2 (new server) | NFS | 4 | CUDA3 failed @ 839 |
| 3 | main 0.1.75.2 (new server) | NFS | 2 | CUDA1 failed @ 635 |
| 4 | int6 (old server) | NFS | 4 | CUDA2 failed @ 5398 |
| 5 | **old October binary** (used to pass) | NFS | 2 | CUDA1 failed @ 2520 |
| 6 | int6 standalone `--serve` | **local** | 4 | **PASS - 4 x 6,144 slots, 24,576 pairs, 206 MB/s** |
| 7 | int6 (old server) | local | 4 | CUDA1 failed @ 2221 |
| 8 | int6 (old server, `STRATA_FILL_AHEAD=0`, 12 GB memory limit) | local | 4 | CUDA1 failed @ 1032 |
| 9 | int6 standalone, same mitigations | local | 4 | failed @ 5200 (first stage) |

Controls that rule out the obvious: each card **alone** loads and generates (cards 0, 2, 3 probed, `--expert-cache
4096`), and a standalone HIP program (`/local/tmp/strata906/filltest.cc`) does 4 x 11 GiB of pinned->device copies
(1.8 MB chunks, as the fill does) on all four cards **sequentially and concurrently with 0 failures**. Transfer itself
is fine; the engine's load path is what trips, and it trips intermittently - the documented **weight-load lottery
wedge** class (`vllm-gfx906-mobydick/docs/gfx906/degradation.md` #68-#71), now logged there for 2026-12-06. Next step is
a host reboot, then the 4-card load again with everything local.

Two more notes: `ssh kread@rtx5070` is refused (`publickey,password` - no key for this host; the model copy to
`/biglocal` was finished from NFS anyway), and the engine's own memory guard reports `limit 15.5 GiB, floor 2560 MiB`
on this 15 GiB box, which is the reason `--mmap-experts` (not `--resident-experts`) is the only sensible expert source
here.

### 2026-12-07: a power cycle does not clear it - the fill half-wedges a card (kernel evidence)

The box was power cycled (boot 13:07, `/biglocal` now holds both shards, 116 GB free). The failure is not boot state and
not an engine version: **9 four/two-card starts after the cycle, 7 wedged, 2 passed.** The kernel says what it is, for the
first time:

```
Dec 07 15:17:36 mi50-01 kernel: amdgpu 0000:06:00.0: GPU reset begin!. Source:  4
Dec 07 15:17:38 mi50-01 kernel: amdgpu 0000:06:00.0: GPU reset succeeded, trying to resume
Dec 07 15:17:38 mi50-01 kernel: amdgpu 0000:06:00.0: VRAM is lost due to GPU reset!
Dec 07 15:17:39 mi50-01 kernel: amdgpu 0000:06:00.0: Fence fallback timer expired on ring comp_1.0.0
Dec 07 15:17:39 mi50-01 kernel: amdgpu 0000:06:00.0: [drm] device wedged, but recovered through reset
```

Five resets in the window, on PCI `06:00.0` and `0c:00.0` (cards 1 and 3) - a **half-wedge (Source 4, recovered, VRAM
lost) on the compute ring**, which the engine sees as `hipErrorLaunchFailure` from the very next `hipMemcpy` in
`ExpertCache::fill_slot_blocking`. `journalctl -k` is the only way in (`dmesg` is not readable for this user). All four
cards negotiate Gen4 x16 with zero AER correctable counters, so the links look nominal.

Mitigations tried, each still failing at least once: no GPU telemetry (`STRATA_NO_TELEMETRY=1`, a local patch - the
server's amdsmi sampler runs during the load), no fill read-ahead (`STRATA_FILL_AHEAD=0`), `--memory-limit-mib 12000`,
`--prefill 1024`, local model files, and **no hipBLAS warmup thread** (`STRATA_NO_WARM=1`, a local patch to
`generate.cpp:6398` - the warmup submits compute work from a thread while the fill copies). Two standalone starts
passed with plain settings (`--serve` directly, all four cards, 4 x 6,144 slots, 230-236 MB/s), so the winning
configuration exists, it just does not win reliably.

Controls that keep this pointed at the fill path and not at the box's DMA: single-card loads are fine (cards 0, 2, 3),
and the standalone HIP program `/local/tmp/strata906/filltest.cc` copies 4 x 11 GiB pinned->device in 1.8 MB chunks, on
all four cards, sequentially **and** concurrently, with 0 failures. What is different about the engine's fill is not yet
isolated; what is different about a wedged start is that the card's compute ring stops responding and the driver resets
it (`Source: 4`).

A retry supervisor (`/local/tmp/strata906/serve_retry2.sh`, unit `strata-retry2`) loops 2-card then 4-card starts until
one survives and then runs the smoke test and a 256-token timing; with ~1-in-3 odds that is the only way to serve on
this box today.

**Update, end of the day:** by 16:40 the count was **11 starts, 9 wedged, 2 passed** (9 kernel resets: 15:11, 15:17,
15:46, 16:02, 16:06, 16:12, 16:20, 16:28, 16:37 - cards `06:00.0` and `0c:00.0` mostly, once `09:00.0`). The 2-card
split wedges too (CUDA1 failed at pair 10,226 of 12,288 after CUDA0 had filled 12,288 in 213 s), so it is not the
number of stages. Both passes were **standalone** `--serve` starts (which load and exit); every **server** start failed
(6 of 6), so the supervisor's next variable is the parent process/environment the server gives the engine.

### 2026-12-07 (later): a 4-card mimic of the fill does not wedge

`/local/tmp/strata906/filltest2.cc` adds to the copy test everything the engine's start has that the first version
lacked: a compute kernel every 32 copies on each device, hipBLAS warmup threads (varied-size SGEMMs, the
`warm_gemm_libraries` mimic) on all four devices at once, a **pageable** 256 MB host source memcpy'd into the pinned
staging before each chunk, and a 200 MB/s rate limit (the engine's fill runs at disk speed, ~60-250 MB/s).

Result of `--mode=all --gib=11 --chunk-kb=1817 --mbps=200 --hostread=1 --warm=4`:

```
gemm dev 0..3: 219,829 / 228,414 / 221,310 / 220,334 sgemms
dev 0..3: 6,349 copies x 1,817 KB = 11,265 MB in ~195 s (60 MB/s)
failures: 0 total copies: 25,396        resets before 16, after 16
```

So copies + interleaved compute + hipBLAS warmup on all four cards, for the same volume and at the same rate, is a
35-minute-equivalent (4 x 195 s) clean run **with no GPU reset**. The engine's wedges are therefore not explained by
the fill's copy volume, rate, or the presence of concurrent compute/warmup work. What is left to differ: the engine's
own streams (its fill uses `hipMemcpy` on its own stream rather than the null stream), the captured CUDA graphs and
sessions allocated before the fill, the read-ahead threads that touch the pack file (`madvise`/reads), the per-stage
threads, and the KV/arena allocations. A ROCm-level trace of a wedging engine start is the next step if this is to be
root-caused here; otherwise it is an upstream report with the kernel log plus this negative reproducer.

The retry supervisor keeps trying (`strata-retry2`), because the same binary does start cleanly often enough to serve.

### 2026-12-07 (evening): torch/rocBLAS does not wedge; the start lottery got worse

A framework-level cross-check, to test the "it is ROCm/gfx906, not Strata" hypothesis with a second stack:
`/local/tmp/strata906/torch_mg_stress.py` (torch 2.13.0+gfx906 from the vLLM venv) holds 12 GiB per card, writes it in
2 MB slices from a pinned host tensor (the fill's copy shape), and runs 2048x2048 fp16 matmuls between batches. Two
cards, 8 minutes: **265,902 copies = 531 GB per device, 0 failures, no GPU reset**. So plain framework-level multi-card
copies + rocBLAS work is fine on these cards. (An earlier run of the same script *did* die with
`c10::AcceleratorError`, but that was collateral: it ran on cards 2-3 while a Strata start wedged card 1 (`06:00.0`) on
19:19:22 - the reset is what killed the process. The lesson is to keep the two off the same box at once, not that the
test is unstable.)

The failure signature is still the same one the vLLM work on this box records (`degradation.md` #68-#71, #111: a
`HwException`/`hipErrorLaunchFailure` during weight loads), so it reads as platform/driver fragility around big weight
loads rather than anything specific to Strata's fill code - and the wedge rate has become much worse than earlier in
the day: **0 successes in 8 four-card attempts** (plus the morning's 2 in 11), 28 kernel resets in total. The
monitoring loop tries the 4-card, 4-card+`GPU_MAX_HW_QUEUES=1`, 2-card and 2-card+knob arms in turn, and on a start
that holds it benchmarks 4K and 32K prompts client-side (`bench_stream.py`: TTFT, prefill tok/s, decode tok/s) and
leaves the server running.


### 2026-12-07 (night): the wedge scales with the fill volume, and a wedged start leaks VRAM

Two new observations, both from single-card runs. The cards alone had only ever been probed with a 4,096-slot cache
(7.4 GiB), which never wedged; this probe gave one card the **full** automatic cache (13,457 slots, 25.54 GiB,
--vram-reserve-mib 1024) - 2.3x a split stage.

| run | cache | fill | result |
| --- | --- | --- | --- |
| card 1 alone | 13,457 slots | 25.54 GiB | pass (256 s, 107 MB/s) |
| card 1 alone, again | 13,457 slots | 25.54 GiB | pass (261 s, 105 MB/s) |
| card 0 alone | 13,457 slots | 25.54 GiB | **wedge at pair 9,505** (`0000:03:00.0`, reset #30) |

The card that wedges most in the split (`0000:06:00.0`, 18 of that boot's 29 resets, and the `CUDA1` failure in most
attempts) fills the same 25.5 GiB twice, cleanly; the card that never wedged in the split (`03:00.0`) wedges on it. So
it is not a bad card and not the second slot/position. What is left is a per-start probability that grows with how much
is copied: a 7.4 GiB single-card fill never wedged, a 11.4 GiB split stage wedges most of the time, a 25.5 GiB
single-card fill sits in between (2 of 3). That also reframes the earlier "power cycle does not help" result - a fresh
driver had more to lose than to gain.

**A wedged start leaks VRAM (operational, and it cost a run).** The wedged card-0 run left **30.9 GiB charged to
GPU0** with no process holding `/dev/kfd` and no zombie in the process table. The next engine start (the first
`strata-shrink` attempt) then sat at **0% CPU, ~170 MB RSS, still `engine started` after 6 minutes** - it never got
past its first allocation - and `sudo rocm-smi --gpureset -d 0` aborted (`Command aborted`). Only a power cycle cleared
it (all four cards back to the 10.8 MB / 19.1 MB baseline, 0 resets this boot). So a wedge costs a **reboot**, not just
a retry: a supervisor must check VRAM is at baseline before it launches into the next attempt.

Next lever, untested: **shrink the fill** rather than retry the same volume. `--vram-reserve-mib 8192` / `4096` on the
4-card split leaves ~35% / ~20% less to copy per stage while still holding most of the 24,576-pair profile across the
four cards. Unit `strata-shrink` (`/local/tmp/strata906/serve_shrink.sh`) tries 6x R8, then 4x R4, then the full and
2-card arms, and benchmarks 4K/32K on the first start that holds.

### 2026-12-07 (night, after the power cycle): the 4-card split is up - first attempt

Power cycle (fresh boot, 0 resets, all four cards at the 10.8 MB baseline), then unit `strata-shrink` with
`MAIN_PERF_R8.json`: 4 cards, split `12,24,36`, reserve 8192, 32K ctx, `--pipeline-windows 2 --trim-stage-weights`,
`--spec 4`, `--prefill auto:16384 --prefill-pipe 350`.

**Attempt 1 loaded cleanly.** Each stage took its quarter of the 24,576-pair arena and verified slot 0:

```
CUDA0  expert cache auto: 30.64 GiB free, 8192 MiB reserved -> 6144 slots (10.82 GiB)
CUDA1  runs layers 12-23, 6144 slots (11.33 GiB), 6144 of its 6144 profiled pairs; slot 0 verified
CUDA2  runs layers 24-35, 6144 slots (12.21 GiB), 6144 of its 6144 profiled pairs; slot 0 verified
CUDA3  runs layers 36-47, 6144 slots (12.49 GiB), 6144 of its 6144 profiled pairs; slot 0 verified
```

Server healthy 9m54s after launch (14:41:03 -> 14:50:57), 0 GPU resets. Client-side measurements (warm, greedy,
thinking off, `bench_stream.py`):

| prompt | TTFT | prefill | decode |
| --- | --- | --- | --- |
| 2,972 tok (4K) | 4.51 s | **659 tok/s** | **64.7 tok/s** |
| 23,675 tok (32K) | 19.05 s | **1,242 tok/s** | **60.3 tok/s** |
| 23,675 tok again | 0.14 s (prefix-cache hit) | - | 62.4 tok/s |

Against the one-card `BEST.json` records (437 / 64.5 @4K, 789 / 63.2 @32K) the split buys **+51% / +58% prefill**
and leaves decode where it was - the layer split parallelises the prompt path, the decode path stays one window deep
through four stages.

**Correction to the note above: the reserve does not shrink the fill.** At `--vram-reserve-mib 8192` the auto cache
is still **6,144 slots (11.3 GiB) per card** - the arena is 24,576 pairs and each card gets its quarter, so the extra
reserve only shows up as free VRAM afterwards ("30.64 GiB free, 8192 MiB reserved -> 6144 slots"). Shrinking the copy
volume needs an explicit `--expert-cache N` (or fewer profiled pairs), not a bigger reserve.

**Harness fix.** Reasoning deltas arrive in `reasoning_content`, so counting only `content` measured the decode window
from the first *content* chunk: the first pass reported a bogus **425 tok/s decode** (usage token count over a 0.6 s
window) and an inflated **954 tok/s prefill** (TTFT to the first content chunk, not the first token).
`bench_stream.py` now counts both fields and defaults to `--think off`
(`chat_template_kwargs.enable_thinking=false`, the fastest of the four verified per-request thinking disables).

The server is left running (unit `strata-local-serve`, `127.0.0.1:8090`, no API key - this is the perf config, not the
256K/vision/a-key serving one).

## 2026-12-08: the trees here are ~22 releases behind, and Hy4-Flash is a different engine

`/biglocal/strata/models/` gained `Hy4-Flash-SQ-96.strata` (89.58 GB) and `Hy4-Flash-Vision.strata` (0.93 GB) - Tencent
**Hy4-Flash** (220B total, 12B active, 42 layers, 512 experts, up to 1M context) in Strata's native `.strata` v1
container format. Neither the model family nor the container format exists in any tree here:

| tree | version | has `hy4`? | reads `.strata`? |
| --- | --- | --- | --- |
| `/local/git/strata-5361` (PR #5361) | 0.2.7 + 21 commits | no | no |
| `/local/git/strata-main` | 0.1.75.2-era `main` | no | no |
| `/local/git/strata-029` (new worktree) | **0.2.29** (`3f72fa282`) | yes | yes |

Upstream is `v0.2.29` (2026-12-08). Hy4-Flash runs on its own engine, `strata-hy4` (`-DSTRATA_BUILD_HY4=ON`,
`engine/src/hy4flash/run/`), *not* the `strata` engine: `--native <file>.strata --engram <Engram-Q8>.strata
--vision <Vision>.strata --gpus 0,1,... --max-context N --chunk N --draft dfly2 --kv q8 --serve`. The CUDA GGUF Hy4
engine (`STRATA_BUILD_HY4_FLASH`) is gated to `STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP AND NOT
STRATA_HIP_GFX906`, so on this box only the native `.strata` engine is even buildable.

**Built `strata-hy4` for gfx906** (first try, 6 minutes, `/local/git/strata-029/build-hy4/strata-hy4`, 9.4 MB):

- Upstream's HIP backend gate (`engine/cmake/hip_backend.cmake`) accepts wave32 RDNA2/3/4 only and aborts on
  `CMAKE_HIP_ARCHITECTURES=gfx906`. Added gfx906 to its `_strata_hip_unvalidated` list (one line) and configured
  `-DSTRATA_ENABLE_HIP=ON -DSTRATA_BUILD_HY4=ON -DCMAKE_HIP_ARCHITECTURES=gfx906`. The warning is expected:
  "Strata HIP: gfx906 builds, but it is not validated on a real card yet".
- The engine's own sources have a real `__gfx906__` branch: `engine/src/hy4flash/run/hy4_gpu.h` sets
  `HY4_HAVE_SDOT4=1` (`__builtin_amdgcn_sdot4`) and `HY4_DEV_WMMA=0` for gfx906, so the non-matrix-core paths apply.
- `strata-hy4 --info` on our files works:
  `arch=hy4flash layers=42 hidden=3072 vocab=120832 experts=512 eos=120025 drafter=dfly2 images=1 image_pad=120120
  image_max_pixels=4194304`, and the Vision shard is accepted (`images=1`).

**Two blockers before it can serve.** (1) The shared lookup file is missing: `Hy4-Flash-Engram-Q8.strata`
(67.58 GB, sha256 `ab0cf9b3...`, "needed by every pack" for text); it is in the same HF repo
(`strata-engine/Hy4-Flash-Strata`). `/biglocal` has 32 GB free, so ~68 GB has to be freed first (the local IQ3_S copy
is 78 GB and also exists on NFS). (2) The pack is sized by **host RAM**, not VRAM - the repo's table is "the number in
the name is your RAM": SQ-64 = 64 GiB RAM, SQ-96 = 96 GiB (85.1 GiB in use), SQ-128 = 128 GiB. This box has **15 GiB
RAM** and 128 GB of VRAM. The engine has a GPU+SSD-only mode for exactly that shape (`--ssd-experts`: 0 GiB host arena,
bounded O_DIRECT cold store, plus `--vram-experts-gb` / `--ram-experts-gb`), but no published configuration runs
SQ-96 that way - it is a bet, not a documented fit.

Quality of the packs (mean KL against the original, reasoning / tool-calling): SQ-128 0.088 / 0.180, SQ-96
**0.136 / 0.237**, SQ-64 0.232 / 0.518. Published speed for a comparable card (Radeon AI PRO R9700 / RX 9070 XT,
4K context, DFly2 on, Strata 0.2.18): 62 tok/s, 1,122 tok/s prompt.

### 2026-12-08 (later): the fit rule says SQ-96 fits this box in VRAM, and the prep is done

Upstream's own sizing rule for Hy4-Flash is in `terminal/strata_control/hy4_fit.py` (setup, `strata launch`, the app and
the serve start line all use it):

```
gpu_room = max(0, vram - dense - non_expert(ctx))          the trunk (and the 0.44 GB DFly2 drafter) sit in VRAM
ram_room = max(0, ram - OS_RESERVE 5.10 - engram_hot 0.90 - vision 0.934)
in VRAM  = min(bodies, gpu_room);  in RAM = min(bodies - in VRAM, ram_room);  the rest streams from the SSD
non_expert(ctx) = 2.00 GB + max(0, ctx - 20480) x 34.7e-6 GB/token
```

Evaluated for this box (128 GiB VRAM across 4 cards, 15 GiB RAM, 262144 context, vision on):

```
SQ-96 vram=128 ram=15 ctx=262144 vision=True -> {"vram_gb": 82.93, "ram_gb": 0.0, "ssd_gb": 0.0}
flags: tier "in_memory", no --ssd-experts / --vram-experts-gb / --ram-experts-gb needed
recommend(128, 15, ctx=262144, vision=True) -> SQ-128, mode ram_vram_zero_ssd
```

So the whole of SQ-96's expert bodies (82.93 GB) belong in VRAM, nothing in RAM and nothing read per token from the
SSD; the same rule even offers SQ-128. That confirms the assumption that system RAM is not the sizing axis here - but
the *floor* still uses RAM (OS 5.1 + Engram hot cache 0.9 + vision 0.93 + pinned buffers), which against 15 GiB is
tight: the Qwen3.8 server on this box was **OOM-killed at 14:57** after serving the morning's benchmarks (systemd:
"A process of this unit has been killed by the OOM killer", 15 GiB box, `MemAvailable` ~9 GiB). Anything Hy4 starts
must own the box.

Prep done while the Engram shard downloads (67.58 GB, `--local-dir` on the SSD so it never touches the NFS cache;
`~/.strata-cache` is on NFS and the table is streamed at runtime):

- `strata-hy4` for gfx906: `/local/git/strata-029/build-hy4/strata-hy4`
- tokenizer exported from the container: `strata-hy4 --export-tokenizer Hy4-Flash-SQ-96.strata /biglocal/strata/hy4-tokenizer`
  (9.36 MB `tokenizer.hf.json` + `chat_template.jinja`)
- config `/local/tmp/strata906/cfg/HY4_96.json`: `--native SQ-96.strata --engram Engram-Q8.strata --vision
  Vision.strata --gpus 0,1,2,3 --max-context 262144 --kv q8 --draft dfly2 --tail-skip 0`, `host 0.0.0.0`, the key from
  `~/.strata-api-key`, `env` with `HSA_OVERRIDE_GFX_VERSION=9.0.6` and `STRATA_HY4_TAIL_SKIP=0`
- runner `/local/tmp/strata906/serve_hy4.sh` (retry lottery: VRAM-baseline and RAM checks before each attempt, 30 min
  health wait, 4K/32K bench on the first start that holds, leaves the server up)
- Python side of the new tree: `/local/git/strata-029/.venv` (the 0.2.7 `.venv` cannot drive `serve/server.py` here)

Tail skipping is off by default in this engine (`tail_skip_arg` is documented "opt-in only (0 = OFF by default)") and
is pinned to 0 in the config anyway.

### 2026-12-08 (later still): Unsloth UD-IQ4_XS serving on 4 cards, 256K, vision, two slots - first attempt

The user copied Unsloth's `Qwen3.8-Flash-Next-UD-IQ4_XS` (4 shards, 93.6 GB: shard 1 metadata, shard 2 trunk 49.6 GB,
shard 3 the tail layers' experts 15.3 GB, shard 4 the 28.8 GB PLE table) plus the BF16 mmproj to
`/local/models/strata/`, with no pack. Config `/local/tmp/strata906/cfg/QWEN_IQ4XS.json`, runner
`/local/tmp/strata906/serve_qwen_iq4xs.sh` (lottery with VRAM-baseline and RAM checks, bench + 2-concurrent check).

- **Pack**: `tools/iq_pack.py --gguf <shard 1> --compat-bf16 --out /local/models/strata/pack-iq4xs` (1.4 GB: dense.bin
  1.49 GB + index.txt + native_experts.txt + tokenizer). No `--experts-bin`, so the engine reads the experts from the
  GGUF shards themselves - ~60 GB of disk the Engram download needed. `STRATA_GGUF_PY=/local/git/deps/llama.cpp-3cf0325/gguf-py`
  is required or iq_pack stops. `--compat-bf16` is not optional here: Unsloth stores the hyper-connection projections as
  Q8_0 and the engine requires BF16 (the tool refuses the pack without it; `STRATA_HC_Q8=1` is single-GPU only in this
  tree). 460 tensors converted, 264 exact, 196 rounded, max |err| 0.0286.
- **Start**: attempt 1 loaded cleanly (0 GPU resets). All 24,576 expert pairs resident, 6,144 per card:
  CUDA0 12.87 GiB, CUDA1 14.26 GiB, CUDA2 15.32 GiB, CUDA3 13.79 GiB. `--batch 2` takes 1.93 GiB on CUDA0 for the two
  slot sessions. Vision came up on the GPU (`strata-vision: model files loaded in 3.3 s; warmed up at 1024 image tokens
  in 1.7 s`) and reads a generated "4217" card correctly in 7.6 s end to end. Health: `max_context 262144`, `images
  true`, `api_key true`. Memory guard at start: limit 15.5 GiB, MemAvailable 8.2 GiB.
- **Quality knobs**: `STRATA_ROUTE_TAIL_SKIP=0` in the config's env (QUANTS.md: the default 7 costs the 4-bit files the
  most KL, UD-Q4_K_XL 0.056 -> 0.086), `presence_penalty 0` (the upstream penalty gate otherwise declines the pipeline).

Measured (greedy, thinking off, client-side):

| request | TTFT | prefill | decode |
| --- | --- | --- | --- |
| 4K, 2,972 tok (cold, first request) | 18.62 s | 159.7 tok/s | 34.6 tok/s |
| 32K, 23,675 tok | 51.13 s | 463.0 tok/s | 48.8 tok/s |
| two concurrent 4K requests | 33.0 s / 16.5 s | 91.9 / 183.5 tok/s | 23.4 / 9.6 tok/s (aggregate 33.0) |

The two-slot shape costs what the earlier measurement said it would: `--batch 2` turns the layer-split pipeline off, so
the 32K prefill is 463 tok/s against the single-slot `--pipeline-windows 2` config's 1,242, and the aggregate decode of
two requests (33.0) is below one request's 48.8. Two slots buy concurrency, not throughput. The model itself is also
heavier per token than the ISTA IQ3_S it replaces (IQ4_NL down + IQ3_XXS gate/up blobs, 14.3 vs 11.3 GiB a card).

### 2026-12-08 (night): Hy4-Flash SQ-96 runs on 4x MI50 - and its answers are wrong

After the Engram shard finished downloading (67,584,905,216 B, sha256 `ab0cf9b3...` matching the published
`SHA256SUMS.txt`; SQ-96 `3b1c5755...` and Vision `ef09bcef...` verified too), the Qwen server was stopped and Hy4
started on `/local/tmp/strata906/serve_hy4.sh`. **Attempt 1 loaded cleanly** (0 GPU resets), `[load] total 371.6 s`:

```
[plan] ctx 262144 (init 262144, kv=q8) chunk 2048: buffers ~1.21 GB, KV+idx 3.88 GB, dfly 0.28 GB,
       floor 2.15 GB, trunk 6.20 GB (embed in RAM) on 34.3/34.3 GB -> host mask 0; reserve 9.31 GiB
[runner] multi-GPU expert-parallel active across 4 GPUs (p2p=3/3, bounce=0)
[engram] auto cache 128 MiB (RAM 15 GiB) -> 1157049 LRU rows
[runner] kv cache 2.11 GB (Q8, init 262144 / ctx 262144, chunk 2048), device free 9.5 GiB
[vision] shard loaded to the GPU: 0.93 GB in 2.32 s (fdot2) -> 1 picture(s), 128 image rows, encoded in 0.06 s
```

`/health`: `model hy4-flash-sq-96`, `family hy4`, `max_context 262144`, `images true`, `api_key true`; the API key is
enforced (401 without it, 200 with), served on `0.0.0.0:8090` (LAN 192.168.33.24). Client-side, thinking on:

| request | TTFT | prefill | decode |
| --- | --- | --- | --- |
| 4K, 2,957 tok | 10.22 s | 289.4 tok/s | 24.8 tok/s |
| 32K, 23,253 tok | 94.90 s | 245.0 tok/s | 25.2 tok/s |

The built-in DFly2 drafter runs (`[spec] K=7 adaptive tree=1 early=0.04`) but its acceptance is ~0: `accepted drafts
per step 0.118`, histogram `102 46 11 8 3 2 4 0 0`, backoff to plain mode on 1130 of 1157 iterations.

**The answers do not follow the prompt.** "The capital of France is" -> a Chinese listing of a manufacturing-systems
textbook's chapters, ISBN/publisher rows and authors; "What is 17 times 23?" -> the same kind of book metadata; the
"4217" test image -> `分析及 0x 0x14 0x14 ...` hex junk. Every reply was consumed by reasoning tokens (empty
`content`, 200 `reasoning_content` tokens). The prompt side is *not* the problem: the tokenizer generated from the
container round-trips ("The capital of France is" -> 5 ids -> the same text), the chat template renders the model's
own markers (`<|hy_start:opensource|>system<|hy_middle:...|>...<think:opensource>`), and all three files are
byte-verified. The container parses (`--info`), the trunk loads, all experts place in VRAM, vision encodes.

Prime suspects, in order: (1) the gfx906 numeric path of the hy4 kernels - the engine is written for gfx11/CUDA, has
no WMMA here (`HY4_DEV_WMMA=0`, `HY4_HAVE_SDOT4=1` in `hy4_gpu.h`), and upstream never validated this engine on
wave64; (2) the Engram read/index path - the outputs look like the memory table's own rows, and `[engram]` sizing
shows the 67.6 GB table is read on demand with only a 1.16 M-row LRU; (3) the Q8 KV path on this architecture. The
incoherent drafter agreement (0.118) is independent evidence that the trunk's own activations are wrong, not just the
Engram.

Next diagnostic steps, cheapest first: `--no-engram` (the engine's own "explicit diagnostic ablation") with a plain
prompt; `--kv fp16`; `--draft off`; and the repo's `engram_hash_vs_reference.py` (Python reference for the Engram
hash) against the engine's own index. Each start costs ~6 minutes of load.

### 2026-12-08 (night): found it - on gfx906 the Hy4 trunk's matrix multiplies were no-ops

The autonomous investigation into "the answers do not follow the prompt" ended in one root cause in
`engine/src/hy4flash/run/hy4_gpu.h`, the engine's device-capability header:

```cpp
// HY4_MMA: matrix-core kernels (prefill GEMM, grouped expert GEMM, flash attention). 1 = built, 0 = the simple kernels
// RDNA2 (gfx103x) has no WMMA instructions; guard WMMA cleanly and route to custom Wave32 sdot4/fdot2 kernels.
#if defined(__gfx1030__) || ... || defined(__gfx1036__)      // <- gfx906 is NOT in this list
#undef HY4_MMA / #define HY4_MMA 0 / #define HY4_RDNA2 1
#endif
...
__device__ __forceinline__ fv8 wmma_f16(hv_t a, hv_t b, fv8 c) {
#if defined(__HIP_DEVICE_COMPILE__) && !HY4_DEV_WMMA
    (void)a; (void)b;
    return c;                                  // <- a no-op multiply
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#endif
}
inline bool hy4_is_rdna2() {                   // the host's dispatch to the non-WMMA kernels
#if HY4_RDNA2
    return true;
#else
    ... cached = (std::strncmp(dp.gcnArchName, "gfx10", 5) == 0) ? 1 : 0;   // <- "gfx10*" only
#endif
}
```

gfx906 has no WMMA, so `HY4_DEV_WMMA` is 0 there and `wmma_f16()` compiles to "return the accumulator unchanged" - the
comment next to it says that case is *"unreachable on RDNA2 (host dispatches to k_attend_rdna2 / k_head_gemm_rdna2)"*.
But gfx906 is not in the RDNA2 list and `hy4_is_rdna2()` only matches `gfx10*` at runtime, so on this box the **WMMA
kernels ran with a no-op matrix multiply**: every trunk GEMM, attention tile and grouped MoE GEMM returned its
accumulator, the model loaded, answered fluently, and followed nothing. That also explains the "good" numbers of the
broken build (289 tok/s prefill at 4K) - they came from skipping the math - and the DFly2 acceptance of 0.118
drafts/step (1.01 tokens/iteration): the drafter was the only part doing real arithmetic.

The `--no-engram` arm confirmed the Engram was not the cause (garbage without it too, just different garbage).

**Fix (2 hunks, both in `hy4_gpu.h`):** add `__gfx906__`/`__gfx908__`/`__gfx90a__` to the no-WMMA arch list (they
have no WMMA either; gfx908/90a have MFMA, which this engine does not use), and extend the runtime `gcnArchName`
check to `gfx9`. Rebuilt `strata-hy4` (9,449,088 -> 7,861,648 bytes, the WMMA kernels are gone) and restarted.

**After the fix** (same 4x MI50 box, SQ-96, 262144 context, `--kv q8`, DFly2, thinking on):

| probe | broken build | fixed build |
| --- | --- | --- |
| "What is 17 times 23?" | Chinese book metadata | `391`, with the working ("17*20 = 340, 17*3 = 51") |
| first three primes | hex/zero spam | `2, 3, 5` |
| the "4217" image | `0x14 0x14 ...` | **`4217`** (4.8 s) |
| DFly2 | 1.01 tokens/iteration, histogram 102/46/11/... | **2.65-2.73 tokens/iteration** |
| 4K, 2,957 tok | 289.4 tok/s prefill / 24.8 decode | **170.3 / 37.0** |
| 32K, 23,253 tok | 245.0 / 25.2 | **154.6 / 34.4** |

The fallback kernels are slower than the (no-op) WMMA ones, as they must be, and the real numbers are the right-hand
column. For upstream this is a small, well-shaped report: the HIP lane of `strata-hy4` never considered gfx906 (or
gfx908/gfx90a) on either the compile-time list or the runtime arch check, and a no-op `wmma_f16` turned that into
silently wrong output rather than a startup refusal.

### 2026-12-08 (night): the Engram cache is not the lever on this box

With the trunk fixed, `--engram-cache-mib 2048` was tried against the auto value (128 MiB on a 15 GiB box):

| arm | Engram cache | 4K prefill / decode | 32K prefill / decode | RAM free |
| --- | --- | --- | --- | --- |
| auto | 128 MiB, 1,157,049 rows | 170.3 / 37.0 | 154.6 / 34.4 | 9.2 GiB |
| `--engram-cache-mib 2048` | 2048 MiB, 18,512,790 rows (16x) | 173.7 / 36.8 | 154.6 / 34.9 | 6.6 GiB |

A 16x larger cache changes nothing measurable (all four figures within noise), so the Engram lookups are not on the
critical path at these context lengths and the 2 GiB of RAM is better left free. The auto value stands.

The fixed engine's own numbers for the record: DFly2 `2.73-2.74 tokens/iteration` (584 tokens in 214 iterations, 148
speculative + 66 plain) against the broken build's 1.01.

### 2026-12-09: prefill chunk geometry is not the lever either, and it costs decode

`--chunk 8192` (auto is 2048; the plan's buffers grow 1.21 -> 4.14 GB) against the same fixed engine:

| arm | 4K prefill / decode | 32K prefill / decode |
| --- | --- | --- |
| `--chunk auto` (2048) | 173.7 / 36.8 | 154.6 / 34.9 |
| `--chunk 8192` | 174.2 / 28.3 | 155.3 / 25.6 |

Prefill is unchanged to within noise at either length, and decode is clearly worse (-23% at 4K, -27% at 32K) - the wider
chunk's buffers and geometry cost the decode path more than the prefill gains. Auto (2048) stands.

Prefill on this engine/card pair is bound by the no-WMMA fallback GEMMs (gfx906 has fdot2/sdot4 but no matrix cores,
and the HIP lane has no BLAS prefill path), so the chunk size was the last cheap knob for it. Next: the DFly2 window
(`--spec-k`).

### 2026-12-09: the DFly2 window default (K=7 adaptive) is the right pick too

`--spec-k 4` against the default (K=7 adaptive, tree=1, early_cut=0.04) on the fixed engine:

| arm | 4K prefill / decode | 32K prefill / decode | DFly2 |
| --- | --- | --- | --- |
| `--spec-k 7` (default, adaptive) | 173.7 / 36.8 | 154.6 / 34.9 | 2.73-2.74 tokens/iteration |
| `--spec-k 4` | 173.3 / 35.5 (35.8 on a repeat) | 154.6 / 34.6 | 2.23-2.29 tokens/iteration |

The narrower cap accepts fewer tokens per window (as designed) and gives back the whole gain: decode is 3% down at 4K
and flat at 32K. The default stands. (The 4K repeat - 35.48 then 35.79 - puts this box's own measurement noise at ~1%,
so the spec arms are resolvable at the few-percent level and nothing here is.)

**Tuning summary for this box (all on the fixed engine):** chunk auto 2048 beats 8192 (prefill unchanged, decode -25%),
the Engram cache is a wash at 128 MiB or 2048 MiB, and the engine's own spec defaults beat a narrower window. The one
thing that mattered in this whole investigation is the gfx906 no-WMMA fix. Reverted to the base config after the last
arm (`/local/tmp/strata906/cfg/HY4_96.json`).

### 2026-12-09: conversation reuse - what was wrong, and a VRAM slot cache for the HIP lane

The user's UI report: "0 of 31,763 prompt tokens reused", 36% since start. Findings:

- **Nothing was broken for extensions.** `--session-reuse 1` (added by `hy4_kind.py`) resumes the resident sequence's
  longest common prefix: the request log shows 89-98% reuse whenever the next prompt extends the resident one, and 0%
  on every *jump* to a different conversation. "36% of all prompt tokens" is just the jumps' share.
- **The conversation cache was off** (metrics: `conversation_cache: -1`, enabled=false): the HIP lane's SSD
  park/restore needs `--conversation-cache-dir`, which no config passed.
- **The rewind depth is a geometry cap, not a budget**: `rewind_limit = ring - window - 32` with
  `ring = round16(512 + chunk)` and the model's 512-token sliding window -> ~2 k tokens at chunk 2048. A prompt that
  diverges further than that cannot be resumed even with the cache on. (`--ring-slack`, Metal-only, is the knob there.)
- **The "hold conversations in VRAM" feature the user asked about exists only in the Metal lane**
  (`--conversation-slots/--conversation-cache-mib`: "switching parks them in the slot and takes the target's (O(1)
  vector swaps)"). The HIP lane had only the SSD tier.

**What shipped:**

1. SSD cache on: `--conversation-cache-dir /biglocal/strata/hy4-convcache --conversation-cache-gib 24` (≈1.4 KB/token
   -> ~25 parked 32 k conversations; 47 GB free on the SSD).
2. **New engine feature: VRAM conversation slots for the HIP lane**
   (`engine/src/hy4flash/run/hy4_convcache_vram.h`, wired through `--conversation-cache-vram-gib
   --conversation-cache-vram-slots`). One preallocated KV set beside the live one; switching = device-to-device copies
   (~ms) instead of a full prefill or an SSD round trip. Ported from the Metal lane's semantics. Two real bugs found
   while building it: the kcache row size follows `--kv` (656 B q8 vs 1152 B fp16, `mla_cache_bytes`), which both the
   new VRAM header and the existing SSD cache's `ring_b()`/checkpoint buffer got wrong (the SSD cache had been
   allocating its host ring buffer 76% too large - harmless but wrong); and the first version's per-sparse-layer index
   used a compaction index instead of the layer index (instant `HIP error 1`).

**Verified on the box** (1 parked set of 3.66 GiB at 262144 context, `--kv q8`):

```
A (build)  9,003 tok   57.2 s   (full prefill)
B (switch) 10,125 tok  64.4 s   (full prefill; A parked to VRAM + SSD)
A again    9,003 tok    0.9 s   <- restored 9002 of 9019 parked tokens in 58 ms (VRAM slot)
A +ext     9,012 tok    0.9 s   <- restore + 9-token extension
```

Restores are free; the resident-reuse path still wins when it applies (it needs no copy at all). With 8 GiB of budget
at 262144 ctx one set fits; at `--max-context 65536` (0.93 GiB/set) 4-5 sets would. Sanity: health OK, 0 resets,
4K/32K bench unchanged (173.6/32.3, 174.4/34.0 - the 3.66 GiB set comes out of the KV headroom, not the experts).

### 2026-12-09 (later): 256k kept, two VRAM slots live - three conversations at 0.9 s switches

The user chose to keep 262144 context. Budget raised to 8 GiB (the coordinator had 7.8 GiB free after the slot's own
plan; 2 x 3.66 GiB sets + margin) and `--conversation-cache-vram-slots 3` (the engine allocates want-1 = 2 parked sets,
the live sequence being the third). Restart: attempt 1, 0 resets, healthy at ~7 min. `rocm-smi` GPU0 after the start:
30.2 GiB of 32 GiB used (experts 12.67 + trunk 6.2 + KV headroom + 2 sets).

Round-trip test with three distinct conversations (A 9,003 / B 10,125 / C 7,876 tokens):

```
A (build)   1.7 s  (A was still in the SSD cache from the previous run)
B (switch) 64.7 s  (full prefill; A parked to VRAM + SSD)
C (switch) 50.1 s  (full prefill; B parked)
A again     0.9 s  (restored 9002 of 9019 parked tokens in 58 ms - VRAM slot)
B again     0.9 s  (restored 10124 of 10141 in 64 ms - VRAM slot)
C again     0.9 s  (restored 7875 of 7891 in 53 ms - VRAM slot)
```

Three-way ping-pong is now free; the SSD tier holds everything older (24 GiB ~ 17 x 32 k conversations, park ~150-300
ms, restore ~1.4 s for 23.5 k tokens). Capacity: 2 hot conversations in VRAM at 256 k; ~10-11 sets' worth of VRAM is
free across the four cards if slots are ever routed to the peer pools (each set must sit whole on one card in the
current D2D port). LRU eviction works (`evicting set N` lines above).

### 2026-12-09 (evening): parked sets now spread over all four cards - 3 hot conversations at 256k

The VRAM slot cache placed every set on the coordinator (the only device whose pool it knew). The set is self-contained
(one card per set, hipMemcpyDefault for park/restore), so spreading it over the expert peers' free pools
(GPU1-3 have ~9.8 GiB free each vs GPU0's ~7.8) is a placement change, not a layout change. `init()` now:

- rounds over [primary, peers with P2P, peers without] (`r.g.primary_gpu` / `r.g.peers[].dev` + `can_p2p`),
- reads each card's free VRAM at start, keeps 512 MiB per card back, and computes how many whole sets fit per card,
- allocates sets round-robin over the devices and reports the placement: `[convcache-vram] 3 parked set(s) of
  3.66 GiB each in VRAM over 4 device(s) ... on 0 1 2`.

Config raised to `--conversation-cache-vram-gib 12 --conversation-cache-vram-slots 4` (3 parked sets + live). Result:
3 hot conversations at 262144 ctx, GPU0 26.5 GiB / GPU1-2 26.3 GiB / GPU3 22.6 GiB used.

Round-trip with four *distinct* conversations (the first test's prompts shared a filler template, so they were mutual
prefixes and the resident-reuse path kept winning - a good demonstration that `common()` is doing its job):

```
A build  5,076 tok  35.0 s | B switch  7,323  46.2 | C switch 5,067 31.6 | D switch 6,747 42.5
A again   0.8 s | B again  0.8 s | C again  1.1 s | D again  0.8 s     <- all four from VRAM slots
```

0 GPU resets. Park/restore across the P2P fabric is as fast as same-card (the ~60 ms restores of the single-card
version unchanged). 4-way ping-pong free, SSD tier (24 GiB) behind it, LRU eviction working.

### 2026-12-09 (night): multi-device slots done - three bugs found and fixed on the way

The routing change (sets round-robin over [primary, P2P peers], per-card free-VRAM fit with 512 MiB kept back,
`hipMemcpyDefault` for park/restore so the driver takes the P2P path) surfaced three ordering/matching bugs in the
serve loop, all fixed:

1. **Park-before-restore ordering.** The outgoing sequence was parked *before* the incoming one was restored; with N
   sets and a ping-pong over N+1 conversations the park's LRU eviction always chose exactly the set the request was
   about to restore. Restore now runs first, and the park is skipped when the request is a restore (its `dirty` flag
   stays false anyway once `start > 0`).
2. **The SSD tier was unreachable.** My reorder dropped the `if (pk.ent >= 0) cc.restore(...)` block; a prompt whose
   VRAM pick missed then ran a full prefill even though its SSD entry existed. Restored.
3. **`best()` required an exact whole-set prefix.** The parked `toks` include the previous *reply* (tok grows during
   decode), so a returning conversation's new prompt matched only its first n tokens and the pick always missed.
   `best()` now takes the longest common prefix >= 256 tokens (restore copies only the first `start` rows anyway -
   the same rule as the SSD cache's rewind).

End-to-end, three distinct ~5-7 k conversations cycling A/B/C/D (4 conversations, 3 sets): builds at 46 s (full
prefill), every return **0.7-1.1 s** with `[convcache-vram] restored 5076 of 5092 tokens from set 2 (dev 2)` etc. -
restores from the peer cards are as fast as from the coordinator. The SSD tier now only handles what VRAM evicted
(restores 51-946 ms). `convcache-vram` parks also happen at end-of-loop now (a conversation is parked when it goes
idle, not when the next request arrives).

Final state of this feature: `[convcache-vram] 3 parked set(s) of 3.66 GiB each in VRAM over 4 device(s) ... on 0 1 2`,
restores 0-50 ms across cards, four-way ping-pong at ~1 s turns. Note the resident-reuse path (session_reuse) still
serves many of these turns in 1.2-1.5 s - the SSD and VRAM tiers are what make the turns ~1 s when the resident
sequence was replaced. VRAM used: GPU0 26.5 GiB, GPU1-2 26.3, GPU3 22.6 of 32 GiB (0 resets all day).

## 2026-12-09 (night): where Hy4-Flash prefill time goes on gfx906 (prof2 breakdown, and the headroom)

`strata-hy4 --prof2 --gen 1 --tokens <9,522 ids>` on the 4-card box, `--kv q8 --chunk 2048 --draft off`:
total **60.4 s = 157.6 tok/s** (matches serving). Per 2048-token chunk (GPU event time, prof2):

| section | ms/chunk | share |
| --- | ---: | ---: |
| **mla_attend_vup_prefill** (attention) | **6,908** | **63.5%** |
| lin o_proj | 905 | 8.3% |
| lin linear_gate (hyper-conn) | 882 | 8.1% |
| moe_experts (grouped GEMM) | 688 | 6.3% |
| lin q_b_proj | 292 | 2.7% |
| everything else (~25 sections) | ~1,190 | ~11% |

**The headline: attention is 63.5% of prefill on this card pair, and it runs on the wrong kernel.** With `--kv q8`
the dispatch in `mla_attend()` takes `k_attend_simple_q8` (grid = one 256-thread block per (head, token) — 65k–131k
tiny blocks) *before* the `k_attend_rdna2` fast path is ever reached. That kernel:
- reads each 656 B key row **once per head** — a 32x (sparse) / 64x (SWA) amplification of KV DRAM traffic:
  ~288 GB per layer per chunk, ~12 TB per prompt; at the MI50's ~800 GB/s that alone is ~15 s/chunk-set, the same
  order as the measured 34.5 s of attention across 5 chunks;
- does the QK dot **scalarly** (`float dg += qs[i] * (float)rq[i]`) instead of `fdot2`/`sdot4`;
- one block per (head, token) means the 16-head block shape that makes `k_attend_rdna2` efficient is unused.

The fp16 fast path exists and is correct on gfx906 (same `k_attend_rdna2` the RDNA2 lane uses; it needs fp16 KV rows
and 16-head blocks). Arithmetic check: prefill attention is ~40 TFLOP over 5 chunks; even at fp32 rate that is ~3 s,
i.e. the measured 34.5 s runs at ~9% of the card. **A gfx906 q8 attention path with (a) head-block reuse of key rows
or dequantized-in-LDS rows and (b) `sdot4`/`fdot2` inner products is the single biggest prefill lever on this box** —
plausibly 3-5x on the attention 63% share, i.e. ~150 -> 300-400 tok/s prefill overall.

Second tier, if attention is fixed: the three big dense projections (o_proj + linear_gate + q_b_proj, 19.1%) run
`linear_h_rdna2` -> `k_rdna2_gemm` (BM up to 64, TM=TN=4, scalar `sdot4_i32` chains, 2 blocks/CU). The mx-llama
repacked-GEMM work in our int6 branch (vendored, 2x MI50: +31% on a 3.1k prompt) is the same idea: repack the
native-expert rows for wider int8 loads. MoE grouped GEMM is only 6.3% — the experts are NOT the prefill problem here.

### 2026-12-10: the fp16-KV bound confirms the prefill analysis

`--kv fp16` routes prefill attention to `k_attend_rdna2` (the q8 path takes `k_attend_simple_q8`).
Same box, fresh non-cached fillers: **291.5 tok/s prefill at 32k vs 154.6 with q8 (+89%)**, decode
unchanged (34.6-38.7 tok/s), +1.48 GiB VRAM at 262144 ctx. Matches the prof2 prediction (attention
was 63.5% of prefill; a fast kernel roughly halves it). fp16 KV is a viable serving config while the
q8 fast kernel is written. (A "80,585 tok/s" 4k line in the bench log is a prefix-cache hit artifact.)

### 2026-12-10: E1 - the wedge reproduces on the clean boot; it is the layer-split fill pattern

The decisive experiment from the wedge investigation (`/local/tmp/strata906/wedge-investigation.md`):
re-ran the boot -1 fill on this clean boot (0 resets, 28 h, 14 clean hy4/Qwen loads). Same config
(`MAIN_PERF4.json`: `--layer-split 12,24,36`, 24,576 pairs, `--mmap-experts`, local pack; shards on
NFS this time - they only feed the one-time trunk load, the fill reads the local `experts.bin`):

| run | card | failed at | kernel |
| --- | --- | --- | --- |
| 1 | `09:00.0` (CUDA2) | pair 903 | Source 4, recovered |
| 2 | `06:00.0` (CUDA1) | pair 4,621 | Source 4 |
| 3 | `0c:00.0` (CUDA3) | pair 275 | Source 4 |
| 4 | `06:00.0` (CUDA1) | pair 4,923 | Source 4 |

**4/4 wedges on clean state, ~3.5 min to failure, different card each time.** Boot -1's storm was not
poisoned state or thermals: it is the layer-split expert-cache fill's access pattern (thousands of
small mmap->device copies into per-stage caches across 4 cards, with hipBLAS warmup threads). The
interleaved control holds: strata-hy4's sequential per-card loads + P2P serving were 14/14 clean on
this boot, sandwiching these 4 wedges. Stopped after 4 runs (VRAM returned to baseline; no leak this
time). Practical guidance: on gfx906 prefer sequential-load engines (strata-hy4); the Qwen layer-split
fill stays a lottery (~0/4 today, 2/~30 on boot -1) and each wedge risks the VRAM-leak state that
needs a chassis power cycle.

### 2026-12-10: Hy4 item 1 - q8-KV prefill attention on the fast tiled kernel (1.65x)

New `k_attend_rdna2_q8` (branch `gfx906-hy4`, commit `a4134cd6e`): same 16-head/64-key LDS tiling
as `k_attend_rdna2`, only the load phases change - the 656-byte q8 rows (512 int8 latent in 8
groups of 64 + one fp16 scale per group, fp16 RoPE halves at byte 528) are dequantized into the
same fp16 LDS tiles, so QK/softmax/PV math, partial layout and `k_combine` are unchanged.
Dispatch: HIP-lane `kv_q8` now takes the tiled kernel (was `k_attend_simple_q8`: one block per
(head, token), key rows re-read per head = 32x/64x DRAM amplification, scalar QK dot).
`HY4_Q8_ATT_SIMPLE=1` is the rollback knob.

Measured, 4x MI50, 262144 ctx, nonce'd fresh prompts (prefix-cache hits excluded; the old-kernel
arm verified via /proc/<pid>/environ): prefill 23k 146-153 -> 249-250 tok/s (**1.65x**), ~10k
155 -> 251; decode unchanged (36.5 tok/s); fp16-KV bound 291.5 (bench prompt) - we are ~14% off
it, the residual being the in-kernel dequant. Probes 17x23=391, primes 2,3,5. Pitfalls recorded:
bench_stream's deterministic prompt is a cross-restart cache hit (TTFT 0.4 s "58k tok/s" artifact),
and serve_hy4.sh env knobs must go inside the engine's `env bash -c` line to reach it.

### 2026-12-10: Hy4 item 2 - dense GEMM 1-term knob, prefill 249 -> 291 tok/s (at the fp16-KV bound)

Peak microbench on gfx906: v_sdot4 is FULL RATE (24.7 TMAC/s, 49.5 TOPS-equiv) - faster than
v_dot2_f32_f16 (13.1) and v_pk_fma; so int8 sdot4 is the right ALU and the fp16-dequant GEMM idea
is dead. k_rdna2_gemm runs at ~19% of that peak (LDS/sync/requant-bound). The existing 1-term mode
(plain per-64 int8 X quantization instead of the hi/lo two-term split) was compiled out of the
engine; enabled it (HY4_RDNA2_BENCH_MODES=1 + HY4_RDNA2_1TERM=1, commit `c3054ea54`): sk_bench
o_proj 24.1 -> 14.7 ms, q_b 3.7 -> 2.5 ms; end-to-end prefill 23k 249-250 -> 291-292 tok/s (+17%,
1.9x over the morning's 146-153), matching the fp16-KV bound while keeping q8 KV (3.66 GiB).
rel_err 1.4e-5 -> 3.5e-3 on dense outputs (W8A8 territory, weights are S5); probes and coherent
generation unchanged; decode within acceptance noise. Rollback: unset the env knob.

### 2026-12-10: Hy4 item 3 - --spec-k re-tuned on the new kernels: default K=7 confirmed

Decode A/B (cached 32k prompt, think on, warmup discarded, 3 reps): K=7 41.6/41.6 (2.02 drafts
accepted/step), K=5 38.6-38.9 (1.94), K=3 33.0-35.2 (1.43). The default stands; no config change.
Operational note: restarting strata-hy4 while the previous engine still drains VRAM collides the
unit name and breaks the next launch - health-waits must confirm a fresh pid.

### 2026-12-10: Hy4 item 2b - pre-quantized dense GEMM (pq), prefill 292 -> 307 tok/s

k_rdna2_pq.h (commit `2a26eef82`): X quantized once per call into global i8 [M][K] + per-64 fp16
scales; W prepacked once per call into the kernel's exact kmaj LDS tile layout ([n_tile][sb][dg][k]
+ fp16 eff). GEMM inner loop = sdot4 + fp32 rescale only. sk_bench M=2048: o_proj 14.1 -> 18.2 TF,
gate 14.4 -> 18.4, q_b 14.5 -> 18.2 (+30%, 37% of the 49.5-TOPS v_sdot4 peak), rel_err identical to
the 1-term baseline. Wired via a weak host hook (linear_h_rdna2_pq) so only TUs including
sk_rdna2_pq.h enable it; gates HY4_RDNA2_PQ (default on), M >= 128, N%64/K%256, 1-term.

Two lessons worth their cost: (1) `#pragma unroll` on the g-loop (4 copies of sync+compute) made
the pq kernel 7x SLOWER (1.9 TF); nounroll matches the baseline structure and delivers the win.
(2) Caching the prepacked W was a VRAM trap: packed tiles are 1 B/elem vs ~0.8 for S6, and all
dense lives on GPU0 -> +5.8 GB = 99.9% of the 32 GB card. Per-call prepack into a grow-only
scratch costs ~0.3% per chunk, keeps VRAM at baseline, and measured FASTER than the cached
variant (fresh scratch = better L2). End-to-end: 291-292 -> 306-307 tok/s (+5%); day total
154.6 -> 307 = 1.99x. Decode unchanged; probes pass.

### 2026-12-10 (evening): the layer-split load wedge is root-caused and fixed - ROCclr pin-in-place

The E1 A/B (8 wedges / clean boot) escalated into a bisect: queued copies + sync-every-64 (3/3 wedges)
and AMD_SERIALIZE_COPY=3 (1/1) ruled out copy cadence and serialization; GPU_PINNED_MIN_XFER_SIZE=
1000000 (ROCclr stages instead of locking the source pages) went 5/5 clean. Root cause: ROCclr copies
a pageable source of >=1 MiB by registering the pages as a GPU userptr (pin-in-place, and it keeps
them) - the profile fill's ~1.38 MB copies from the mapped pack did that thousands of times per stage
on 15 GiB of RAM with XNACK on (amdgpu.noretry=0), and the GPU died with a compute-queue fence timeout
("qcm fence wait loop timeout expired" -> queue preemption fails -> BACO reset) at a random pair in a
random stage. CUDA0's identical fill (primary device, first) never wedged; pinned-source reproducers
(filltest2, torch) never wedged. Fix: the engine sets GPU_PINNED_MIN_XFER_SIZE=1000000 for AMD/Linux
at startup (commits 8f1aabc48 in strata-5361, 44c1bb25a here; STRATA_PIN_XFER=1 restores pin-in-place,
an explicit env wins). 5/5 clean full 4-stage loads at 0 added resets and the fill is FASTER (372 MB/s
vs 60-250; staging beats page-locking). Ops traps for the record: a stale server bound to 8090 voids a
fill arm's health checks (verify the port is free and that health takes minutes); pkill patterns from
a polling shell match the arm's own pkill (the AGENTS lore, again).

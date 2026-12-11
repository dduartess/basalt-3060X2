# sm_86 (Ampere) kernel map — what is off and why

Measured on an RTX 3060 12 GB (sm_86, 28 SMs, 99 KiB opt-in smem), Ryzen 5 5600X,
32 GB DDR4-2667 (4 mixed DIMMs), Windows 11. Engine: giocom/basalt-3060X2 @ 0.7.2
(sm86 branch merged), pack Qwen4-35B-A3B UD-Q4_K_M / UD-IQ2_XXS, 400k ctx, kv int8.

## Closed by hardware (cannot be enabled)

| Site | Why | Alternative |
| --- | --- | --- |
| `sampler.cu` `sampler_greedy_cluster_kernel`, `..._top_prob_cluster_kernel` (`major >= 9`) | thread-block clusters | the one-CTA sampler runs |
| `qsa_select.cu` `block_topk_cluster_kernel` (`major >= 9`) | thread-block clusters | the one-CTA top-k runs; this is the long-context decode gap |
| `pdl.hpp` programmatic dependent launch | sm_90 launch attribute | launches serialize |
| `dense_tc.cu`, `hc_fused.cu` 128-bit/`tcgen05` style tiles at `__CUDA_ARCH__ >= 900` | Hopper/Blackwell tensor memory | the `#elif` fallbacks |

## Closed by TMA (portable to `cp.async`, this is the 2x work)

| Site | TMA sites | Size | Gate | Payoff if ported |
| --- | --- | --- | --- | --- |
| `src/models/qwen4exp/kernels/hc_fused.cu` | 3x `tma_2d`, 2x `tma_3d`, 2x `tma_4d`, 5 `expect_tx` | 2,244 lines | `d = major >= 9` | unlocks the fused hyper-connection read (40 layers) **and** `mid_chain` |
| `src/models/qwen4exp/kernels/mid_chain.cu` | 1x `tma_2d` (the recurrence state tile) | 756 lines | `hc_fused_supported()` | one persistent kernel for the GDN middle (36 layers) instead of ~5 launches |
| `src/models/qwen4exp/kernels/dense_tc.cu` `dense_tc_pair_supported` | pair kernel uses `cp.async.bulk` + mbarrier | 2 sites | `#if BASALT_CUDA_CC < 90` | fuses the GDN qkv+z projection; also a hard prerequisite of `mid_chain`'s call site |
| `src/prefill/q8_gemm.cu`, `i8_gemm.cu`, `fp8_gemm.cu` | TMA prefill GEMMs | 1 site each | `#if BASALT_CUDA_CC < 90` | prompt processing (prefill), not decode |
| `src/kernels/cuda/attn.cu`, `gdn_window.cu` | TMA windows | 1 site each | `#if BASALT_CUDA_CC < 90` | batch/window paths |

`mid_chain.cu` `#include`s `hc_fused.cu` (its own TU, `MID_*` macros), so the two ports
go together. The layer call site (`decode/verify/record_layer.cpp`) additionally requires
`dense_tc_pair_supported(...)`, so `dense_tc_pair` is a third prerequisite.

## Already enabled for Ampere in this fork

| Change | Commit | Effect |
| --- | --- | --- |
| wide-window Q8_0 int8 MMA (`dense_sk_q8`) gate 900 -> 800 | `83957beda` | prefill dense projections on the int8 tensor cores (+2.5% measured; the changelog's +15% is for a 5090 where dense is a larger share) |
| `kq_avx2.cpp` compiled with AVX2 flags, not AVX-512 | `75c99eca0` | fixes `EXCEPTION_ILLEGAL_INSTRUCTION` on AVX2-only CPUs for Q4_K/Q5_K/Q6_K CPU experts |

## Not a kernel problem

- Q4 decode reads about 27 GB/s from host RAM at ~58 tok/s: the 32 GB kit runs at 2667 MT/s
  with four mixed modules. A matched 2x16 GB DDR4-3200 kit is the cheapest real gain (+10-20%).
- `--pool-workers` auto picks physical cores minus the host thread (5 here).
- `--vram-reserve-mib 400` frees ~300 MiB for the expert cache.
- `--prefill 16384` halves the number of chunks a long prompt is read in.

## Order of work

1. `dense_tc_pair` cp.async port (smallest of the TMA group, unblocks `mid_chain`'s call site).
2. `mid_chain`'s single state-tile load.
3. `hc_fused` 7 sites (the bulk of the work; keep `ctest -L cuda` parity green after each).
4. Re-evaluate: the cluster-only top-k stays slower on Ampere no matter what.

# RMSNorm hardware profiling on the RTX 3090

All **12 backend–workload cases** executed one fused forward kernel per call. The main difference appeared at the SM memory interface. On the two wide workloads, Inductor issued about 1.5× as many global load sectors and 3× as many global load instructions as Liger or Claude. Its extra DRAM reads were under 0.2% on medium and about 4.9% on large. On large, all three reached 88–92% of Nsight Compute’s sustained DRAM throughput reference, and Liger and Claude had nearly identical device times.

## Capture settings and artifacts

The [profiling harness](profile.py) reuses the benchmark wrappers, the synthetic inputs and the [source comparison’s cases](source/launches.json). Decode uses FP16, `N=1`, `H=4096` and epsilon `1e-5`. Q/K head norm uses FP16, `N=32`, `H=128` and epsilon `1e-6`. Medium and large use BF16, epsilon `1e-6`, and shapes `2048 × 4096` and `8192 × 8192`. The inputs are contiguous. Liger uses the LLaMA cast with zero weight offset, Inductor compiles the original LLaMA-style PyTorch expression, and Claude uses its original FP32 math with final-store rounding. Input generation, compilation, FP32 validation, and five warmup calls precede the capture.

- **Nsight Systems 2025.5.2.266** captures five NVTX-marked forwards per case. Each call is synchronized after the operator marker. CUDA launch APIs are joined to device activities by CUPTI correlation ID. The table uses per-case medians, and the raw traces retain launch outliers, host ranges and every device event. [Raw reports](../../results/profiling/rmsnorm/nsys/) · [Per-invocation CSV](../../results/profiling/rmsnorm/nsys_invocations.csv) · [Event CSV](../../results/profiling/rmsnorm/nsys_events.csv)
- **Nsight Compute 2024.3.2.0** measures one forward per case, with kernel replay, base clock control and a cache flush before each replay (`--cache-control all`). Each kernel used 15 replay passes. The cache flush resets state before a replay. Reuse within a kernel, including a reread in the same CTA, is possible. [Raw reports and exports](../../results/profiling/rmsnorm/ncu/) · [Counter CSV](../../results/profiling/rmsnorm/ncu_kernels.csv) · [Warp stalls CSV](../../results/profiling/rmsnorm/ncu_warp_stalls.csv)
- **GPU and timing.** Both CUDA ordinals are visible, ordered by PCI bus. The harness verifies the RTX 3090 and selects ordinal 0, and Compute also filters to that ordinal. Systems gives a traced timeline of warm calls. Compute durations and counters describe the replay settings above. Both are separate from the standard `do_bench` results.

## Timeline

Systems captured 60 forwards, each with one correlated CUDA launch and one GPU kernel, with zero GPU memcpy or memset events. Liger’s reciprocal RMS write occurs inside the forward kernel. The device timing and CPU launch submission intervals are separate measurements. The first captured launch API took 29–43 µs across cases, while the per-case medians ranged from 2.54 to 5.79 µs. The first-call outlier occurred after the five warmup calls and remains in the event records.

| Workload | Backend | GPU kernel median (µs) | Median launch API (µs) | Compute replay (µs) |
|---|---|---:|---:|---:|
| Decode | Liger | 1.824 | 2.730 | 3.456 |
| Decode | Inductor | 1.984 | 3.710 | 3.904 |
| Decode | Claude | 1.792 | 5.790 | 3.296 |
| Head norm | Liger | 1.472 | 4.860 | 3.040 |
| Head norm | Inductor | 1.376 | 3.700 | 2.784 |
| Head norm | Claude | 1.440 | 3.750 | 2.976 |
| Medium | Liger | 41.344 | 3.620 | 40.320 |
| Medium | Inductor | 43.232 | 3.390 | 43.328 |
| Medium | Claude | 41.504 | 4.960 | 42.304 |
| Large | Liger | 319.682 | 3.000 | 319.552 |
| Large | Inductor | 340.354 | 2.540 | 341.760 |
| Large | Claude | 320.162 | 3.980 | 320.192 |

Liger and Claude submit via `cuLaunchKernelEx` and Inductor via `cuLaunchKernel`. The trace CSV also carries kernel names, launch ranges and the signed interval from launch API completion to GPU start. [Timeline comparison](../../results/profiling/rmsnorm/nsys_comparison.csv)

## Counter highlights by workload

DRAM and load volumes use decimal MB. Global load-sector volume counts 32 bytes per observed LSU sector and can include repeated access to the same address. The L1 and L2 rates are aggregate sector hit rates reported by Nsight. Achieved occupancy uses active SM cycles, while SM active time below is averaged across the GPU relative to elapsed cycles. The theoretical occupancy was 100% for all 12 launches. The consolidated CSV also includes shared and local-memory traffic, global store counts, grid and block dimensions, waves per SM, all warp counters and replay settings. [Counter CSV](../../results/profiling/rmsnorm/ncu_kernels.csv)

| Workload | Backend | CTAs × threads | Regs / thread | Dynamic shared (B / CTA) | Achieved occ. % | SM active % | Compute % peak |
|---|---|---:|---:|---:|---:|---:|---:|
| Decode | Liger | 1 × 256 | 37 | 32 | 16.1 | 0.68 | 0.1 |
| Decode | Inductor | 1 × 512 | 22 | 64 | 32.3 | 0.75 | 0.2 |
| Decode | Claude | 1 × 512 | 24 | 64 | 32.1 | 0.65 | 0.1 |
| Head norm | Liger | 32 × 128 | 18 | 16 | 8.2 | 18.20 | 1.2 |
| Head norm | Inductor | 4 × 256 | 19 | 0 | 16.3 | 2.17 | 0.2 |
| Head norm | Claude | 32 × 128 | 16 | 16 | 8.3 | 16.37 | 1.1 |
| Medium | Liger | 2048 × 256 | 38 | 32 | 87.9 | 92.66 | 22.0 |
| Medium | Inductor | 2048 × 512 | 22 | 64 | 90.1 | 91.03 | 30.8 |
| Medium | Claude | 2048 × 512 | 24 | 64 | 88.9 | 91.66 | 24.2 |
| Large | Liger | 8192 × 512 | 40 | 64 | 89.9 | 98.75 | 21.6 |
| Large | Inductor | 8192 × 512 | 23 | 64 | 86.1 | 98.70 | 20.0 |
| Large | Claude | 8192 × 512 | 38 | 64 | 87.0 | 98.92 | 16.8 |

| Workload | Backend | DRAM read / write (MB) | DRAM GB/s (% peak) | L1 / L2 hit % | Global load sectors (MB) | Global load warp instructions |
|---|---|---:|---:|---:|---:|---:|
| Decode | Liger | 0.02227 / 0.00026 | 6.5 (0.7) | 0.0 / 79.3 | 0.01638 | 32 |
| Decode | Inductor | 0.02061 / 0.00026 | 5.3 (0.6) | 25.0 / 81.1 | 0.02458 | 96 |
| Decode | Claude | 0.02061 / 0.00013 | 6.3 (0.7) | 0.0 / 77.9 | 0.01638 | 32 |
| Head norm | Liger | 0.01229 / 0.00000 | 4.0 (0.5) | 15.1 / 87.2 | 0.01638 | 256 |
| Head norm | Inductor | 0.01203 / 0.00000 | 4.3 (0.5) | 29.2 / 86.0 | 0.01638 | 64 |
| Head norm | Claude | 0.01216 / 0.00013 | 4.1 (0.5) | 16.5 / 89.9 | 0.01638 | 256 |
| Medium | Liger | 16.794 / 15.462 | 800.0 (87.8) | 32.0 / 51.2 | 33.55 | 65,536 |
| Medium | Inductor | 16.825 / 15.514 | 746.4 (82.0) | 49.0 / 51.1 | 50.33 | 196,608 |
| Medium | Claude | 16.793 / 15.926 | 773.4 (85.0) | 32.0 / 51.1 | 33.55 | 65,536 |
| Large | Liger | 134.26 / 133.07 | 836.6 (91.8) | 33.0 / 50.3 | 268.44 | 524,288 |
| Large | Inductor | 140.83 / 133.06 | 801.4 (88.0) | 48.0 / 49.8 | 402.51 | 1,572,864 |
| Large | Claude | 134.27 / 133.03 | 834.8 (91.6) | 32.9 / 50.4 | 268.44 | 524,288 |

### Decode

The one-CTA grid restricts every backend to one of 82 SMs. GPU-wide SM active time was below 1% and DRAM throughput below 1% of peak. The 16-warp Inductor and Claude launches had about twice Liger’s achieved occupancy on active SM cycles, with little GPU-wide utilization. Inductor issued 768 global load sectors versus 512 for either full-row implementation, yet read 20.6 KB from DRAM, equal to Claude and below Liger’s 22.3 KB. In the timeline, CPU launch API medians exceeded the kernel durations for each backend. Small-workload latencies are sensitive to launch and capture overhead.

### Q/K head normalization

Inductor used its persistent reduction with `XBLOCK=8` and eight warps, packing 32 rows into four CTAs. The earlier regenerated source capture selected `XBLOCK=1` and two warps. The two captures emitted the same wrapper and Triton body after excluding the AOT ID and temporary kernel path comments. Both profilers saw the four-CTA launch in this run, and the native Inductor autotuner’s cached configuration records the selection. [Emitted head kernel](source/head_norm_n32_h128_fp16.py#L64-L104) · [Profiled launcher configuration](../../results/profiling/rmsnorm/head_inductor_best_config.json)

The packed Inductor launch issued 1,920 warp instructions and zero shared-memory load or store instructions. Liger and Claude each issued roughly 10,000 warp instructions and 160 shared loads plus 160 shared stores. All three issued 512 global load sectors. Inductor’s fewer instructions and shared operations support a more economical reduction at this launch configuration. Inductor had the shortest profiled duration here despite using fewer SMs, and the three timeline medians span just 0.096 µs. The packing, lane mapping and warp count all differ, so the benefit of changing warp count alone is unmeasured.

### Medium

Inductor used 22 registers per thread versus 38 for Liger and 24 for Claude. The extra read translated to 50.33 MB of LSU load sectors versus 33.55 MB for the full-row implementations. DRAM read volumes differed by only about 0.03 MB and Inductor’s L1 sector hit rate reached 49% versus 32%. This supports within-kernel cache reuse. It leaves the precise cache path of each reread unresolved. Liger used eight warps versus 16 for Inductor and Claude, and had about half the shared-memory operations. Liger also had fewer warp instructions and fewer barrier stall cycles per issue. These measurements support a reduction-efficiency effect, with warp count, tiling, memory behavior and rounding all varying across backends.

### Large

All three used 512 threads per CTA and about 33.3 waves per SM. Liger and Claude used 40 and 38 registers per thread, respectively, versus 23 for Inductor. Inductor’s approximately 134 MB extra LSU sector traffic translated to roughly 6.6 MB extra DRAM reads. Its L1 hit rate was about 15 percentage points higher than the full-row kernels. Liger and Claude reached about 835–837 GB/s while Inductor reached 801 GB/s with a higher total byte count. This supports DRAM bandwidth as a primary constraint in this capture. Inductor also had higher long-scoreboard and barrier stall rates per issued instruction, so DRAM byte volume alone leaves part of the device-time gap unexplained. Claude issued the fewest total warp instructions (24.4 million), followed by Inductor (25.6 million) and Liger (31.5 million). Wide memory throughput and measured time were closely matched for Liger and Claude despite that instruction-count difference.

## How the evidence bears on the hypotheses

| Hypothesis | Evidence and limits |
|---|---|
| Full-row reuse trades registers for fewer loads | Supported for the wider cases, most clearly on large where all three used the same block size. Liger and Claude had fewer global loads and more registers. All 12 captures reported zero local-memory sectors and instructions, and Systems reported zero per-thread local allocation. There was no observed spill traffic. |
| Tiling reduces registers, and caching mitigates the reread | Supported by Inductor’s lower register count on the wide cases and the much smaller increases at the DRAM interface than at the LSU. The aggregate hit rates cannot identify the cache level that served each individual reread. |
| Decode is limited by the grid | Supported by the one-CTA launches and GPU-wide SM active time below 1%. The 100% theoretical occupancy refers to block residency capacity on an SM. |
| Large inputs are primarily bandwidth constrained | Supported under the replay settings by 88–92% of sustained DRAM peak, 17–22% compute throughput and high SM active time. The counters also show scheduling and memory-dependency differences. |
| Warp allocation affects reduction efficiency | Supported as a plausible contributor on head norm and medium by differences in shared operations, barrier stall rates and executed instructions. These runs vary decomposition and code along with the warp count, so they cannot isolate that cause. On large, warp count is identical and performance still differs. |

Liger writes an additional FP32 reciprocal RMS for each row, adding `4 × N` bytes of logical output. These stores are part of the fused kernel. DRAM counters record traffic during execution and may omit writes that remain in cache at kernel completion. Each backend passed the existing unrounded FP32 tolerance and tensor checks outside capture. Liger’s intermediate cast produces higher reference error for these inputs, including a mean absolute error of 0.001532 for large versus 0.001131 for Inductor and Claude. The emitted Inductor kernels and Claude round at the final store. This numerical difference and Liger’s additional output are part of the benchmarked implementations. Stall values are cycles per issued instruction and should be interpreted with the instruction totals. [Liger RMS store and cast](source/liger_rms_norm.py#L128-L151) · [Original casting comparison](README.md) · [Validation logs](../../results/profiling/rmsnorm/ncu/)

## Reproduction

Run from `experiments/adaptive_selection` in `liger-project`. Use a new output directory for an independent run. The collectors skip report files already present. Nsight Systems 2025.5.2 was restored from the same NVIDIA package version used in the RoPE workflow and extracted under `/tmp`. `NSYS_BIN` and `NCU_BIN` can override the collector defaults. Standard Inductor launcher selection is left enabled and may select a different valid configuration on a fresh cache.

To restore the temporary Systems executable, download the NVIDIA package and verify its SHA-256 before extraction. [Nsight Systems 2025.5.2 package](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/nsight-systems-2025.5.2_2025.5.2.266-1_amd64.deb)

```bash
curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/nsight-systems-2025.5.2_2025.5.2.266-1_amd64.deb \
  -o /tmp/rmsnorm-nsys-2025.5.2.deb
printf '%s\n' 'e818fefc62b1e6c3bd34eb92b4e412355afddb763b55e8d7bc3330c4e3da4d33  /tmp/rmsnorm-nsys-2025.5.2.deb' \
  | sha256sum -c - \
  && dpkg-deb -x /tmp/rmsnorm-nsys-2025.5.2.deb /tmp/rmsnorm-nsys-2025.5.2
```

```bash
export NSYS_BIN=/tmp/rmsnorm-nsys-2025.5.2/opt/nvidia/nsight-systems/2025.5.2/target-linux-x64/nsys
export NCU_BIN=/opt/nvidia/nsight-compute/2024.3.2/ncu
export RMSNORM_PROFILE_DIR=results/profiling/rmsnorm_reproduced
bash co_design/rmsnorm/collect_profiles.sh all
python -m co_design.rmsnorm.analyze_profiles \
  --dir "$RMSNORM_PROFILE_DIR" --nsys "$NSYS_BIN" --ncu "$NCU_BIN"
```

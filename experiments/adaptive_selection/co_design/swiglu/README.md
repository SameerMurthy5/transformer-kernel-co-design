# SwiGLU source and hardware comparison

This study compares the original Triton Liger and Claude kernels with TorchInductor’s compiled `F.silu(gate) * up` on the RTX 3090. The inputs are separate contiguous gate and up tensors. Decode is the traced LLaMA shape `swiglu-012`. The other three shapes come from the synthetic sweep. All cases use the benchmark’s unrounded FP32 reference and `atol=rtol=1e-2`. [Benchmark expression and validation](../../sweep_swiglu.py#L35-L77) · [Trace manifest](../../workload_characterization/benchmark_manifest.json)

**Decode was the clear separation.** Inductor and Claude both ran in 1.376 µs on the Systems timeline, compared with 3.328 µs for Liger. On large, all three were within 0.45 µs under Compute replay and sustained about 848 GB/s. All 12 cases transferred exactly the logical tensor footprint at the SM global load/store sector interface.

## Source and launch configurations

Each entry in the table is **tile elements / warps / CTAs**. Liger’s tile is a padded row width. Inductor and Claude tile the flat element count, with one CTA assigned to each tile. Inductor inherits the benchmark settings `backend="inductor", fullgraph=True, dynamic=False` under `torch.no_grad()`. The captured launches are the configurations actually selected by the original backends.

| Workload | Shape and dtype | Liger | Inductor | Claude |
|---|---|---:|---:|---:|
| Decode | 2 × 14336 FP16 | 16384 / 16 / 2 | 256 / 4 / 112 | 1024 / 4 / 28 |
| Small | 128 × 4096 FP16 | 4096 / 8 / 128 | 1024 / 4 / 512 | 1024 / 4 / 512 |
| Medium | 2048 × 11008 BF16 | 16384 / 16 / 2048 | 1024 / 4 / 22016 | 4096 / 8 / 5504 |
| Large | 8192 × 14336 BF16 | 16384 / 16 / 8192 | 1024 / 4 / 114688 | 4096 / 8 / 28672 |

| Aspect | Liger | TorchInductor | Claude |
|---|---|---|---|
| Addressing and specialization | An int64 row base plus unit-stride column offsets. The CTA tile rounds the row width up to a power of two and applies a column mask. The Blackwell-specific column tiler is outside this run. [Kernel](../../results/profiling/swiglu/source/liger_swiglu.py#L57-L75) · [Launch](../../results/profiling/swiglu/source/liger_swiglu.py#L159-L198) · [Warp rules](../../results/profiling/swiglu/source/liger_calculate_settings.txt) | Unit-stride `pid * XBLOCK + arange`. The chosen tile sizes divide every flattened shape, and the emitted loads and stores are unmasked. [Decode source](../../results/profiling/swiglu/source/decode_inductor.py#L64-L77) · [Small](../../results/profiling/swiglu/source/small_inductor.py#L64-L77) · [Medium](../../results/profiling/swiglu/source/medium_inductor.py#L64-L77) · [Large](../../results/profiling/swiglu/source/large_inductor.py#L64-L77) | Flat 32-bit element addressing and an unmasked `EVEN` path for all four cases. Decode and small use the 1,024-element branch, and medium and large use the 4,096-element branch. The 2,048-element branch is outside this sample. [Indexing and masks](../../results/profiling/swiglu/source/claude_swiglu.py#L53-L87) · [Tile rules](../../results/profiling/swiglu/source/claude_swiglu.py#L93-L117) |
| SiLU and arithmetic | FP32 gate activation via `x * tl.sigmoid(x)`. SiLU is rounded to the input dtype before multiplying by up. The benchmark uses both multipliers at 1.0. [Arithmetic](../../results/profiling/swiglu/source/liger_swiglu.py#L44-L75) · [Wrapper](../../results/profiling/swiglu/source/liger_swiglu.py#L240-L274) | The emitted Triton promotes both inputs, evaluates `g * tl.sigmoid(g)` and multiplies by up in FP32. It rounds at the output store, although the submitted eager expression’s SiLU result has input dtype. [Emitted arithmetic](../../results/profiling/swiglu/source/decode_inductor.py#L64-L77) | Promotes both inputs and computes `g / (1 + exp2(-g * log2(e)))` in FP32, then multiplies in FP32 and rounds at the output store. [Arithmetic](../../results/profiling/swiglu/source/claude_swiglu.py#L72-L87) |
| Cache policies | Default eviction hints in the active forward kernel. [Memory operations](../../results/profiling/swiglu/source/liger_swiglu.py#L68-L75) | Emitted input loads and output store use the default hints on all four cases. [Memory operations](../../results/profiling/swiglu/source/medium_inductor.py#L64-L77) | Default loads on decode and small, `evict_first` input loads on medium and large. The heuristic uses a 12 MiB logical traffic threshold. Output stores use the default hint. [Loads](../../results/profiling/swiglu/source/claude_swiglu.py#L36-L49) · [Threshold](../../results/profiling/swiglu/source/claude_swiglu.py#L23-L26) |
| Fusion and materialization | Views the existing inputs and allocates only Y. The SiLU cast stays within the fused kernel. [Wrapper](../../results/profiling/swiglu/source/liger_swiglu.py#L159-L198) | Emits one fused kernel and one Y allocation. The input-dtype SiLU tensor present in eager mode is eliminated. [Emitted wrapper](../../results/profiling/swiglu/source/decode_inductor.py#L84-L97) | Allocates Y and reuses both contiguous inputs. [Wrapper](../../results/profiling/swiglu/source/claude_swiglu.py#L123-L162) |

The emitted wrappers, original source snapshots and actual Inductor launch records are stored together. [Source archive](../../results/profiling/swiglu/source/)

**Machine code.** All tested backends use contiguous vectorized loads and stores. SASS shows 128-bit `LDG` and `STG` instructions in every case except Inductor decode, which uses 32-bit instructions holding two FP16 elements. Claude’s wide cases encode the requested eviction hint as `LDG.E.EF.128`. The three SiLU spellings all lower to hardware `MUFU.EX2` and `MUFU.RCP` in the captured SASS. This identifies the shared exponential and reciprocal instructions. The surrounding arithmetic, conversions and launch schedules still differ. [Decode Inductor SASS](../../results/profiling/swiglu/ncu/decode_inductor.sass.txt) · [Large Liger SASS](../../results/profiling/swiglu/ncu/large_liger.sass.txt) · [Large Inductor SASS](../../results/profiling/swiglu/ncu/large_inductor.sass.txt) · [Large Claude SASS](../../results/profiling/swiglu/ncu/large_ai_claude.sass.txt)

## Profiling and traffic

Systems 2025.5.2.266 captured five synchronized calls per case after compilation, validation and five warmup calls. Each of the 60 operator ranges matched one CUDA launch and one fused GPU kernel, with zero copy or memset events. Liger and Claude used `cuLaunchKernelEx` and Inductor used `cuLaunchKernel`. First captured API calls took roughly 35–41 µs, so the per-case medians below are more representative of the later calls in the same traces. Compute 2024.3.2.0 captured one kernel per case using 15 kernel replay passes, base clocks and a cache flush before each pass. PCI bus ordering exposed both ordinals to the tools, and the harness verified and selected the RTX 3090 at device 0. The initial large Liger Compute replay failed after preflight validation. The same-settings retry completed, and both logs are retained. [Systems comparisons](../../results/profiling/swiglu/nsys_comparison.csv) · [Raw traces](../../results/profiling/swiglu/nsys/) · [Raw counters, logs and SASS](../../results/profiling/swiglu/ncu/)

| Workload | Backend | Systems kernel median (µs) | Systems launch API median (µs) | Compute replay (µs) |
|---|---|---:|---:|---:|
| Decode | Liger | 3.328 | 6.34 | 9.312 |
| Decode | Inductor | 1.376 | 5.78 | 2.816 |
| Decode | Claude | 1.376 | 2.95 | 2.848 |
| Small | Liger | 2.688 | 3.84 | 5.408 |
| Small | Inductor | 2.592 | 9.47 | 5.728 |
| Small | Claude | 2.528 | 3.56 | 5.856 |
| Medium | Liger | 159.616 | 2.96 | 159.744 |
| Medium | Inductor | 160.225 | 4.85 | 160.448 |
| Medium | Claude | 160.129 | 2.94 | 159.424 |
| Large | Liger | 829.764 | 2.75 | 829.376 |
| Large | Inductor | 829.381 | 4.92 | 829.696 |
| Large | Claude | 829.541 | 2.45 | 829.248 |

The useful traffic is `6 × N × I` bytes, comprising two reads and one write of 16-bit elements. The measured SM global sectors, using 32 bytes per sector, equal that footprint in every case and also match the expected read/write split. DRAM bytes count physical traffic during the profiled execution. Small output writes can remain in cache when the kernel completes, and physical traffic can also include effects beyond the tensor payload. The below-logical DRAM ratio on decode and small is consistent with incomplete writeback during the measurement. It does not imply that any output elements were skipped. [Full counter table](../../results/profiling/swiglu/ncu_kernels.csv) · [Warp stall table](../../results/profiling/swiglu/ncu_warp_stalls.csv)

| Workload | Logical MB | Backend | DRAM read / write (MB) | DRAM / logical | DRAM GB/s (% sustained peak) | SM active % |
|---|---:|---|---:|---:|---:|---:|
| Decode | 0.172 | Liger | 0.1265 / 0.0004 | 73.7% | 13.6 (1.5%) | 1.74 |
| Decode | 0.172 | Inductor | 0.1180 / 0.0000 | 68.6% | 41.9 (4.7%) | 38.99 |
| Decode | 0.172 | Claude | 0.1190 / 0.0000 | 69.2% | 41.8 (4.6%) | 14.60 |
| Small | 3.146 | Liger | 2.104 / 0.310 | 76.7% | 446.4 (49.4%) | 63.67 |
| Small | 3.146 | Inductor | 2.102 / 0.300 | 76.4% | 419.4 (46.5%) | 63.86 |
| Small | 3.146 | Claude | 2.102 / 0.456 | 81.3% | 436.7 (48.2%) | 64.57 |
| Medium | 135.266 | Liger | 90.194 / 44.047 | 99.24% | 840.4 (92.3%) | 96.82 |
| Medium | 135.266 | Inductor | 90.191 / 44.117 | 99.29% | 837.1 (91.9%) | 98.11 |
| Medium | 135.266 | Claude | 90.192 / 44.106 | 99.28% | 842.4 (92.5%) | 98.11 |
| Large | 704.643 | Liger | 469.800 / 233.897 | 99.87% | 848.5 (93.1%) | 99.26 |
| Large | 704.643 | Inductor | 469.788 / 233.911 | 99.87% | 848.1 (93.1%) | 99.54 |
| Large | 704.643 | Claude | 469.781 / 233.848 | 99.86% | 848.5 (93.1%) | 99.93 |

All cases had zero static and dynamic kernel shared memory and zero local-memory load/store sectors or instructions. The raw counters retain driver-reserved shared memory separately. The aggregate L1 sector hit rate was zero across the sample. The measured L2 hit rates clustered at 53–57% on decode, 36% on small, and 33–34% on medium and large. These are aggregate cache metrics rather than an identified reuse path.

## What explains each workload

- **Decode.** Liger’s two-CTA launch limits it to at most two of 82 SMs. Measured GPU-wide SM activity was 1.74%, compared with 14.60% for Claude’s 28 CTAs and 38.99% for Inductor’s 112. The same sector volume passed through all three kernels. Inductor’s 32-bit vectors generated 896 load and 448 store instructions versus 224 and 112 for the 128-bit Claude and Liger kernels. Inductor and Claude nevertheless matched on the timeline. These findings support insufficient grid parallelism as a major contributor to Liger’s decode penalty and leave the independent effects of vector width and instruction scheduling unresolved. CPU submission intervals were comparable to or longer than the GPU kernels. Both tools reported 16 registers per thread for Inductor decode, while Inductor’s source capture reported 14 for the same named kernel and launch dimensions. The cause of that discrepancy was not determined.
- **Small.** All three accessed 3.146 MB of global sectors. Inductor and Claude launched the same grid and block sizes. Claude executed less warp work (219,136 instructions versus 303,104) and used 28 registers per thread versus 33, yet the device time ranges overlapped and the Compute ranks differed from the Systems ranks. This case provides little evidence of a material performance difference.
- **Medium.** All three reached roughly 92% of sustained DRAM throughput. Claude’s 4,096-element tile cut the CTA count to a quarter of Inductor’s. It executed 9.73 million warp instructions versus Inductor’s 13.74 million and Liger’s 14.69 million. Device durations remained within 0.7% in each profiler. Tile size, instruction mix and cache hints co-vary in this comparison.
- **Large.** The kernels reached 93% of sustained DRAM throughput and 16–20% of peak compute throughput. Each accessed 704.643 MB of logical tensor sectors and approximately 99.9% of that volume reached DRAM during execution. Claude, Inductor and Liger used 39, 33 and 44 registers per thread, respectively, with achieved occupancy of 77.84%, 86.23% and 55.52%. Claude executed 50.7 million warp instructions versus Inductor’s 71.6 million and Liger’s 76.9 million. Long scoreboard led the reported stall rates on all three. Those rates use issued instructions as the denominator. The similar times and near-saturated DRAM throughput support bandwidth as the main constraint here despite different launch shapes, occupancy and instruction counts.

The generated and compiler paths converge on flat tiling, and Liger reaches the same streaming traffic with row-wise tiling. Claude’s workload-dependent tiling is compatible with strong decode performance, and the medium and large runs show little latency advantage over Inductor or Liger. These comparisons profile the original kernels with their native configurations, so they cannot isolate Claude’s block sizes or cache hint from its other implementation choices.

**Numerical relevance.** All cases passed the FP32 reference and checked output shape, dtype and contiguity, input preservation and aliasing. For large BF16, mean absolute error was 0.000628 for Liger and 0.000448 for Inductor and Claude. The corresponding maximum errors were 0.05834 and 0.03124. The measured error pattern is consistent with Liger’s extra SiLU rounding step, and all backends satisfy the project tolerance on these finite inputs. The study measures the original precision conventions together with their implementation choices. [Validation logs](../../results/profiling/swiglu/ncu/)

## Standard benchmark cross-check

These are previously recorded `do_bench` medians in microseconds. The three synthetic cases show at most 0.7% spread among backends. The trace-derived decode case shows a larger advantage for both flat kernels, consistent with the timeline. [Synthetic benchmark CSV](../../results/swiglu_ai_claude.csv) · [Trace-derived benchmark CSV](../../workload_characterization/observed_backend_results.csv)

| Workload | Liger | Inductor | Claude |
|---|---:|---:|---:|
| Decode | 6.048 | 4.096 | 3.776 |
| Small | 7.168 | 7.168 | 7.168 |
| Medium | 161.792 | 162.816 | 161.856 |
| Large | 833.072 | 828.416 | 831.488 |

## Reproduction

Run from `experiments/adaptive_selection` with `liger-project` active. The shared collector uses the same two profiler versions as RMSNorm. The RMSNorm report includes the package download and checksum to restore the temporary Systems executable. The profiling harness saves emitted Inductor source during the Systems preflight and leaves native kernel selection enabled. The two tools share the same kernel config cache and the analyzer verifies their device launches agree. [Tool restoration](../rmsnorm/PROFILING.md#reproduction) · [SwiGLU harness](profile.py) · [Shared collector](../rmsnorm/collect_profiles.sh) · [Analyzer](analyze_profiles.py)

```bash
export NSYS_BIN=/tmp/rmsnorm-nsys-2025.5.2/opt/nvidia/nsight-systems/2025.5.2/target-linux-x64/nsys
export NCU_BIN=/opt/nvidia/nsight-compute/2024.3.2/ncu
export SWIGLU_PROFILE_DIR=results/profiling/swiglu_reproduced
export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d /tmp/swiglu-inductor-XXXXXX)"
export TRITON_CACHE_DIR="$(mktemp -d /tmp/swiglu-triton-XXXXXX)"
PROFILE_OPERATOR=swiglu bash co_design/rmsnorm/collect_profiles.sh all
python -m co_design.swiglu.analyze_profiles --dir "$SWIGLU_PROFILE_DIR" \
  --nsys "$NSYS_BIN" --ncu "$NCU_BIN"
```

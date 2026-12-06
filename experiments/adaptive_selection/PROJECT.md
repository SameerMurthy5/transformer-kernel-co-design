# Performance-Aware Kernel Selection for Transformer Workloads

Purdue CS 592 ML System Co-Design final project, Track 2. The primary contribution is comparative hardware/software co-design analysis of compiler-generated, AI-generated, and expert-written Transformer kernels. A standalone selector experiment measures how much practical performance adaptive choice adds under the observed workload and semantic constraints.

## Scope and environment

- Compare PyTorch eager, TorchInductor via `torch.compile`, expert-written Liger Triton kernels, and correctness-validated AI-generated Triton kernels. Eager provides the baseline. The professor suggested adding the generated candidates.
- Study RMSNorm, RoPE, and SwiGLU. Keep the selector and experiments within this directory.
- Linux workstation, Liger commit `cc29eda82744aece335c1ca4bd3ace5c9d768048`, editable checkout, Conda environment `liger-project`, Python 3.11, PyTorch 2.8.0+cu128, Triton 3.4.0, CUDA runtime 12.8, driver 580.126.09. The benchmark GPU is the 24 GiB RTX 3090. The RTX 5060 Ti is outside the current evaluation.
- Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=0` before running GPU scripts. The Codex sandbox on this machine does not expose the GPU device nodes. On December 1, 2026, an approved host-side query verified both GPUs and the driver.

## Experiment log

### RMSNorm initial sweep

[`results/rmsnorm.csv`](results/rmsnorm.csv) contains 96 rows across 32 workload configurations: N=128/512/2048/8192, H=1024/2048/4096/8192, BF16 and FP16. All implementations passed the original correctness check. The reference normalizes in FP32 with epsilon 1e-6, casts back to the input type, and multiplies by the weight, following Llama-style evaluation.

- Using a relative gap of at most 3% for near-ties, Liger won 17, Inductor won 2, and 13 were near-ties. Exact medians give 21 Liger, 2 Inductor, and 9 exact ties. Inductor won at N=512, H=4096 in both dtypes.
- Summing one measured latency per workload gives 1692.016 µs for always Liger, 1772.256 µs for always Inductor, and 1689.968 µs for the oracle. The oracle saves 2.048 µs (0.121039%) versus Liger. This uses actual latencies, independently of the reporting threshold.
- The standalone N=2048, H=4096 BF16 benchmark reported 380.928 / 44.032 / 42.288 µs for eager / Inductor / Liger. The sweep CSV has 378.880 / 44.032 / 41.984 µs for the same shape.
- The earlier FP32 mathematical-reference check at that shape reported mean absolute errors of 0.00152708 / 0.00112613 / 0.00152709 with all three within the provisional tolerance. Inductor was closer to the mathematical result, while eager and Liger more closely matched Llama's low-precision casting semantics.
- [Analysis script](analyze_rmsnorm.py) and [saved plots](results/plots/). Check numerical eligibility and timing settings against the primary direct protocol before using these rows as selector training data.

### Original RoPE sweep and layout ablation

The canonical [`results/rope.csv`](results/rope.csv) contains 288 rows across 96 workloads. The grid uses B=1/4, S=128/512/2048/8192, query/KV heads 16/4, 32/8 and 32/32, D=64/128, and BF16/FP16. Both optimized backends passed all checks. Inductor beat Liger in all 96 workloads by more than 3%. Eager failed FP32 tolerance in 25 rows and remains a performance baseline.

- Logical Q/K order is BHSD, with cosine and sine of shape [1,S,D]. Positions are precomputed. The FP32 reference casts the supplied Q, K, cos, and sin to FP32 before rotating. It measures arithmetic error given quantized inputs. The provisional tolerance is 0.01 absolute and relative for both outputs.
- The original sweep used physical BHSD. Liger transposes Q and K to BSHD views, then materializes two contiguous copies for these shapes. Its kernel processes one token per program across heads and writes the rotation in place. Its output transposes are views. Physical BSHD storage lets it write directly into the input buffers, so Q/K mutate and the outputs alias them. The preserve wrapper clones with `torch.preserve_format`. Both policies require preserving cosine and sine.
- The [layout check](test_rope_layout.py) and [controlled ablation](benchmark_rope_layout.py) use numerically identical Q/K in each physical layout. For B=1, S=2048, heads 32/8, D=128, BF16, the 20 MiB of Q/K imply 40 MiB of read plus write traffic when copied. Isolated conversion took 62.464 µs with physical BHSD and 1.024 µs with physical BSHD, where the latter primarily reflects measurement and dispatch overhead. Raw Liger improved from 112.640 to 53.248 µs, close to the measured copy cost difference. These isolated intervals need not add exactly to operator latency.
- At that shape, Inductor took 60.528 µs on BHSD and 55.616 µs on BSHD. Liger with explicit preservation took 167.664 and 107.392 µs, respectively. Inductor won on BHSD and under input preservation. Raw Liger narrowly won on BSHD when mutation was permitted. Output stride differences can affect downstream attention.

### RoPE timing-method development

1. Original Triton `do_bench` used 50 ms warmup, 100 ms measurement, and three shuffled trials. Calling the mutating BSHD Liger kernel repeatedly requires fresh Q/K each time.
2. The reset-based timer restored Q/K before each start event. The [21-row pilot](results/rope_layout_pilot.csv) showed layout-dependent crossovers on all three shapes. Peak memory on the largest case was 6.508 GiB allocated and 7.209 GiB reserved. The [timing ablation](test_benchmark_methods.py) found the individual event methods measured roughly 20–21 µs for small BHSD Inductor, versus about 6 µs with Triton and 4 µs with graphs. The two event methods were close with and without reset. Host launch gaps are a hypothesis pending profiling. Keep these results as historical measurements.
3. The existing graph helper had only an unlabeled output check before measurement. An earlier BHSD test reported three FP32 failures for the medium workload. Those failures lack backend attribution. The current sweep checks both outputs and logs the backend before and after timed replays. It also checks shape, dtype, output strides, Q/K mutation and aliasing against the uncaptured execution, and exact preservation of cosine and sine. Repeated replay of the mutating backend must still match the rotation of the original Q/K. Failed optimized rows retain their validation status and lose their eligibility and latency.
4. CUDA graph capture includes a Q/K reset before the external start event. Timings exclude restoration, compilation, graph capture, and CPU dispatch. They represent steady-state captured operator latency. Restoration can warm caches and the graph may schedule launches differently from uncaptured execution. The preservation clone remains inside the measured interval. Report single-operator performance in the context of these limits.

### December 1 CUDA graph pilot

The [pilot CSV](results/rope_layout_graph_pilot.csv) and [log](results/rope_layout_graph_pilot.log) contain 21 backend rows. All 15 optimized rows passed the initial and final replay checks on all three trials. For physical BSHD, raw Liger mutated and aliased both working Q/K tensors. The rotation still matched the pristine-input reference after repeated replay. The preserving variant left those inputs intact. Cosine and sine were unchanged throughout. The four BF16 eager rows failed the provisional FP32 check in this run while retaining their performance timings.

| Workload | BHSD Inductor | BHSD Liger | BSHD Inductor | BSHD Liger |
|---|---:|---:|---:|---:|
| Small | 5.120 µs | 8.192 µs | 4.096 µs | 3.072 µs |
| Medium | 59.392 µs | 110.592 µs | 55.296 µs | 53.248 µs |
| Largest | 1976.320 µs | 2663.424 µs | 1324.032 µs | 1287.168 µs |

The crossover persisted in all three pilot cases when mutation was permitted. The largest BSHD case fell inside the 3% band. Inductor won under input preservation in both layouts for all three workloads. Largest-case peak memory was 6.508 GiB allocated and 8.020 GiB reserved across benchmarking and validation. The reserved peak includes allocator caching from earlier workloads.

### December 1 full CUDA graph sweep

The [full CSV](results/rope_layout_graph.csv) and [log](results/rope_layout_graph.log) contain all 192 layout workloads and 672 backend rows on the RTX 3090. All 480 optimized rows passed both replay checks and matched the uncaptured semantics. Eager failed FP32 tolerance in 50 rows and passed the semantic checks in all rows. The maximum recorded peaks were 6.508 GiB allocated and 8.648 GiB reserved. Checksums verified that the five pre-existing CSVs were unchanged.

| Policy | Physical layout | Inductor wins | Liger wins | Near-ties |
|---|---|---:|---:|---:|
| Mutation permitted | BHSD | 96 | 0 | 0 |
| Mutation permitted | BSHD | 1 | 86 | 9 |
| Preservation required | BHSD | 96 | 0 | 0 |
| Preservation required | BSHD | 96 | 0 | 0 |

By exact medians, 91 of the 96 paired configurations switched from Inductor on BHSD to Liger on BSHD when mutation was permitted. Four BSHD workloads tied exactly. The only BSHD Inductor win was at B=1, S=128, heads 32/32, D=128, FP16, where the medians were 4.096 and 5.120 µs and the trial ranges touched at 5.120 µs. In total, six BSHD pairs had overlapping trial ranges under the mutation-permitted policy. For Inductor, raw Liger, and Liger preserve, the 95th percentiles of the relative trial range were 2.22%, 4.64%, and 0.36%, respectively. The relative range is (maximum trial median minus minimum trial median) divided by the reported median. Three trials and the 3% band provide descriptive comparisons.

| Strategy | Mutation permitted total (µs) | Mutation mean regret | Preservation required total (µs) | Preservation mean regret |
|---|---:|---:|---:|---:|
| Always Inductor | 32119.376 | 1.084087 | 32119.376 | 1.000000 |
| Always eligible Liger | 38909.072 | 1.382146 | 51350.016 | 1.755301 |
| Layout heuristic | 31507.600 | 1.001302 | 32119.376 | 1.000000 |
| Oracle | 31506.576 | 1.000000 | 32119.376 | 1.000000 |

Totals sum one measured invocation per layout workload. Mean regret weights each workload equally. The heuristic chooses raw Liger for BSHD when mutation is permitted and Inductor otherwise. The oracle saves 1.9079% of the summed latency versus always using Inductor when mutation is permitted. The layout heuristic is just 1.024 µs above the oracle over the full grid, leaving 0.0033% in aggregate operator latency for a learned selector to recover on this RoPE dataset. Under input preservation, Inductor matches the oracle. These comparisons exclude selector overhead and downstream effects.

[Analysis script](analyze_rope_layout.py) · [Mutation-permitted heatmap](results/plots/rope_graph_eligible_mutation_heatmap.png) · [Input-preserving heatmap](results/plots/rope_graph_eligible_preservation_heatmap.png)

### Plain Triton timer comparison

The [comparison script](compare_rope_timers.py) and [126-trial CSV](results/rope_timer_comparison.csv) compare plain Triton `do_bench` with the existing graph timer on the three pilot shapes and both physical layouts. Each direct trial starts with fresh Q/K buffers and leaves their contents untouched by the harness between calls. Correctness is checked separately using fresh inputs. Each timer gets three trials in randomized backend and method order.

Both methods produced the same complete backend rankings on all six layout workloads, including both mutation policies. Median optimized trial spread was 0.10% for direct timing and 0% for graphs, with worst spreads of 16.7% and 25.0% at the small shape. Absolute timings differed. Small BHSD Inductor took 6.144 µs direct and 4.096 µs in graphs. The installed Triton 3.4.0 implementation clears L2 before each timed direct call, while the RoPE graph copies Q/K into working buffers just before the timed call. The experiment changes both launch and cache conditions.

All repeatedly rotated Q/K values remained finite. Their RMS magnitude rose about 0.52–0.58% for small FP16, 20.63–20.96% for medium BF16, and 0.99% for large BF16. An exact rotation preserves magnitude. Low-precision coefficients and rounding can compound over repetitions. The medium BSHD Liger median was 53.248 µs under both methods despite this drift. After the pilot, we selected plain `do_bench` as the primary timing method and kept the graph dataset as a methodology ablation.

### Full direct Triton sweep

The [direct CSV](results/rope_layout_direct.csv) and [log](results/rope_layout_direct.log) cover all 192 layout workloads and 672 backend rows. The sweep uses `do_bench` with 50 ms warmup, 100 ms target measurement, and three randomized trials. It reports the median of the trial medians. All 480 optimized rows passed fresh-input FP32 validation. Eager missed tolerance on 50 rows and remains in the CSV as a timing baseline. All 96 mutating Liger rows finished with finite Q/K in every trial. The maximum observed RMS increase was 29.17% for BF16 and 0.54% for FP16. The timed mutating calls can therefore see values different from the fresh-input correctness check.

| Policy | Physical layout | Inductor wins | Liger wins | Near-ties (≤3%) |
|---|---|---:|---:|---:|
| Mutation permitted | BHSD | 96 | 0 | 0 |
| Mutation permitted | BSHD | 0 | 86 | 10 |
| Input preservation required | BHSD | 96 | 0 | 0 |
| Input preservation required | BSHD | 96 | 0 | 0 |

Exact medians gave Liger 92 BSHD wins and four ties. Relative to its own BHSD latency, raw Liger had a median 2.09× BSHD speedup across paired shapes and dtypes. Inductor's median layout ratio was 1.00×. The BSHD preservation wrapper had a median 1.98× latency relative to raw BSHD Liger. The graph and direct runs agreed on the exact winner or exact tie in 190 of 192 mutation-permitted workloads. The two changes were small FP16 BSHD workloads, each involving an exact tie under one timer. The 3% classification changed on 13 BSHD workloads. The 95th-percentile relative trial ranges were 1.97% for Inductor, 5.00% for raw Liger, and 4.95% for the preserving wrapper. These spreads and the 3% band are descriptive.

Both exact disagreements were B=1, S=128, FP16, and physical BSHD under mutation permission:

| Q/KV heads | Head dimension | Direct Inductor / Liger (µs) | Graph Inductor / Liger (µs) |
|---|---:|---:|---:|
| 32/8 | 64 | 7.168 / 5.120 | 4.096 / 4.096 |
| 32/32 | 128 | 8.192 / 8.192 | 4.096 / 5.120 |

| Strategy | Mutation permitted total (µs) | Mutation mean regret | Preservation required total (µs) | Preservation mean regret |
|---|---:|---:|---:|---:|
| Always Inductor | 32490.768 | 1.056207 | 32490.768 | 1.000000 |
| Always eligible Liger | 39463.136 | 1.354739 | 51960.720 | 1.706561 |
| Layout heuristic | 31902.432 | 1.000000 | 32490.768 | 1.000000 |
| Oracle | 31902.432 | 1.000000 | 32490.768 | 1.000000 |

The layout heuristic matches the measured oracle under both policies on this grid. With mutation permitted, it saves 1.81% versus always Inductor and 19.16% versus always eligible Liger, summing one invocation per layout workload. With preservation required, always Inductor matches the oracle. The comparison measures operator latency before selector overhead or downstream layout costs.

[Mutation-permitted heatmap](results/plots/rope_direct_eligible_mutation_heatmap.png) · [Input-preserving heatmap](results/plots/rope_direct_eligible_preservation_heatmap.png)

## Running the layout sweep

```bash
conda activate liger-project
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
python -u sweep_rope_layout.py
python -u sweep_rope_layout.py --full
python analyze_rope_layout.py
```

The default pilot tests small (1,128,16/4,64,FP16), medium (1,2048,32/8,128,BF16), and largest (4,8192,32/32,128,BF16) workloads. The full run covers 192 layout workloads and 672 rows. Both runs shuffle layout and backend order, use three trials per backend, and save each configuration as it finishes. The direct output files are `results/rope_layout_direct_pilot.csv` and `results/rope_layout_direct.csv`, respectively. Both scripts accept `--graph` for the graph ablation. The sweep refuses to overwrite an existing CSV. Archive a partial run before rerunning.

## SwiGLU experiment

The [sweep](sweep_swiglu.py) benchmarks forward `SiLU(gate) * up` on two separate contiguous `[tokens, intermediate_width]` tensors. Eager and Inductor use the same PyTorch expression. Liger uses its public two-input SiLU-multiply wrapper with unit multipliers. Eager materializes the SiLU result in the input dtype, which matches Liger's cast before the multiply. Inductor may fuse the expression and round differently. The reference promotes the supplied inputs to FP32 before both operations. The provisional tolerances are 0.01 absolute and relative.

Validation captures input mutation, output shape, dtype, strides, contiguity, and storage aliasing. Optimized backends must pass the numerical and layout checks and preserve both inputs to be eligible. The shared Triton timer uses 50 ms warmup, 100 ms target measurement per trial, and the median of three randomized trial medians. The full grid uses token counts 128, 512, 2048, and 8192, intermediate widths 4096, 8192, 11008, and 14336, and FP16 and BF16. It has 32 workloads and 96 rows.

Use the existing Conda and GPU settings. Run the pilot and review validation before starting the full sweep.

```bash
python sweep_swiglu.py
python analyze_swiglu.py --pilot
python sweep_swiglu.py --full
python analyze_swiglu.py
```

The sweep creates separate `results/swiglu_pilot.csv` and `results/swiglu.csv` files. [Analysis](analyze_swiglu.py) reports per-workload winners, the 3% near-tie band, backend coverage, and oracle improvement using workloads where both optimized backends are eligible.

### SwiGLU results

The [pilot](results/swiglu_pilot.csv) and [full sweep](results/swiglu.csv) completed on the RTX 3090. All 9 pilot rows and 96 full-sweep rows passed the FP32 comparison. Every backend preserved both inputs and returned contiguous output with separate storage. Inductor and Liger were eligible on all 32 full-sweep workloads.

Exact medians gave 11 Liger wins, 6 Inductor wins, and 15 ties. With the 3% band, there were 29 near-ties and 3 Liger wins. At 128 tokens and width 8192, the Liger and Inductor trial ranges touched for both BF16 and FP16. At 512 tokens and width 4096 in FP16, Liger's trial medians ranged from 17.408 to 18.304 µs and all Inductor trials measured 18.432 µs. This was the only win outside the band with disjoint trial ranges.

| Strategy | Sum over 32 workloads (µs) | Mean regret | Oracle latency reduction |
|---|---:|---:|---:|
| Always Inductor | 5877.984 | 1.006668 | 0.1146% |
| Always Liger | 5885.568 | 1.000620 | 0.2433% |
| Oracle | 5871.248 | 1.000000 | 0% |

The sum weights one call per workload, making the longest-running shapes matter most. Mean regret weights each workload's ratio equally. Inductor had the slightly lower sum due to its small advantages on the largest workloads. Liger had the lower mean regret because its largest relative gains were at smaller shapes. The oracle was 1.68× faster than eager by summed latency. The near-equivalence of the optimized backends leaves little measured headroom for shape-based SwiGLU dispatch on this grid. Dispatch overhead has yet to be measured.

## AI-generated RMSNorm candidate

The user reported Claude Opus 5.5 with high reasoning effort in a fresh session. Generation was single-attempt and zero-shot, with no existing kernel supplied, no benchmark feedback, and no manual optimization. Generation duration is unavailable.

The [prompt](generated/rmsnorm_claude/prompt.txt), [initial response excerpt](generated/rmsnorm_claude/response_excerpt.py), and [complete implementation](generated/rmsnorm_claude/implementation.py) preserve the supplied text. All four hidden sizes in the grid select the single-pass kernel through the original wrapper. Its two-pass implementation remains in the archived source, outside the experiment's workload grid. The generated file's standalone self-check was bypassed in favor of the common reference and tolerance.

The [new sweep](sweep_rmsnorm_ai.py) loads the complete original response code from `generated/rmsnorm_claude/implementation.py` and registers its `rmsnorm_triton` callable as `ai_claude`. All four backends share an unrounded FP32 reference with 0.01 absolute and relative tolerance. The candidate rounds at the output store, while eager and Liger implement Llama-style intermediate casting. Check numerical accuracy separately from performance and do not infer casting equivalence from passing the FP32 tolerance.

The pilot covers (128, 1024, FP16), (2048, 4096, BF16), and (8192, 8192, BF16). The default pilot and `--full` use separate results files, `rmsnorm_ai_claude_pilot.csv` and `rmsnorm_ai_claude.csv`, and exclusive creation preserves prior results. Review pilot failures before starting the full run.

The [pilot](results/rmsnorm_ai_claude_pilot.csv) passed all 12 rows. Claude measured 4.240 µs for the small FP16 case with the previous oracle at 4.384 µs. It was within 1% of Liger for both BF16 cases. The [analyzer](analyze_rmsnorm_ai.py) supports `--pilot` and the full grid and compares the two oracles on matched workloads.

The [full sweep](results/rmsnorm_ai_claude.csv) completed on the RTX 3090 with 32 workloads and 128 rows. All rows passed the FP32 tolerance and the input preservation, output shape, dtype, and contiguity checks. No compilation or execution failures were recorded.

| Claude compared with | Wins / ties / losses by exact median | Wins / ties / losses with 3% band | Median speedup |
|---|---:|---:|---:|
| Inductor | 18 / 10 / 4 | 15 / 15 / 2 | 1.0255× |
| Liger | 6 / 20 / 6 | 3 / 29 / 0 | 1.0000× |
| Fastest of Inductor and Liger | 4 / 19 / 9 | 2 / 28 / 2 | 1.0000× |

Adding Claude reduced the measured oracle sum from 1690.800 to 1689.264 µs, a 1.536 µs reduction (0.0908%) with one invocation per workload. All four gains were in BF16. The two gains outside the 3% band were 9.00% lower latency at N=128, H=1024 and 6.16% lower latency at N=512, H=2048. Their trial ranges overlapped the fastest original backend. This is a small measured opportunity before accounting for dispatcher overhead.

Claude and Inductor had the same error metrics to the reported precision. Both had element-weighted mean absolute error of 0.00112473 for BF16 and 0.00014075 for FP16. Eager and Liger had 0.00152518 and 0.00019104 respectively. Claude's output-only cast is closer to the unrounded mathematical reference. The experiment does not establish equivalence to Llama's intermediate rounding semantics.

## AI-generated SwiGLU candidate

The [generation prompt](generated/swiglu_claude/prompt.txt), [implementation](generated/swiglu_claude/implementation.py), [design explanation](generated/swiglu_claude/design_explanation.txt), and [metadata](generated/swiglu_claude/metadata.md) record the zero-shot Claude Opus 5.5 candidate from a fresh session with high reasoning effort. Generation duration is unavailable. The existing sweep and analyzer accept `--ai-claude` to select the four-backend experiment. The generated wrapper was used as supplied and its standalone self-check was bypassed in favor of the common unrounded FP32 reference.

The [pilot](results/swiglu_ai_claude_pilot.csv) and [full sweep](results/swiglu_ai_claude.csv) passed all 12 and 128 rows, respectively. Every backend preserved the inputs and returned contiguous, non-aliasing outputs. Claude, Inductor, and Liger were eligible on all 32 workloads. No compilation or execution failures were recorded.

| Claude compared with | Exact wins / ties / losses | Wins / ties / losses with 3% band |
|---|---:|---:|
| Inductor | 11 / 16 / 5 | 0 / 32 / 0 |
| Liger | 6 / 19 / 7 | 0 / 31 / 1 |
| Fastest of Inductor and Liger | 2 / 18 / 12 | 0 / 31 / 1 |

Adding Claude reduced summed oracle latency from 5872.144 to 5871.248 µs (0.896 µs, or 0.0153%) over one call per workload. Both gains were at 2048 tokens and width 14336. The BF16 improvement was 210.656 to 209.920 µs and the FP16 improvement was 210.880 to 210.720 µs. Both trial ranges overlapped the previous winner's. Liger had the only win over Claude outside the 3% band, at FP16, 512 tokens, width 4096 (17.408 vs. 18.432 µs).

Claude and Inductor matched to the reported numerical precision. Element-weighted mean absolute errors were 0.00044857 in BF16 and 0.00005603 in FP16, versus 0.00062835 and 0.00007626 for eager and Liger. Effective bandwidth uses two input reads and one output write, or 6 bytes per element at the measured dtypes. Median / peak decimal GB/s were 799.7 / 847.4 for Claude, 796.4 / 850.6 for Inductor, 801.1 / 846.8 for Liger, and 472.6 / 506.3 for eager. These are logical-byte rates derived from latency. Physical DRAM traffic was not measured.

## AI-generated RoPE candidate

The [generation prompt](generated/rope_claude/prompt.txt), [implementation](generated/rope_claude/implementation.py), [design explanation](generated/rope_claude/design_explanation.txt), and [metadata](generated/rope_claude/metadata.md) archive the zero-shot Claude Opus 5.5 candidate from a fresh session with high reasoning effort. The benchmark runs the original wrapper and compares its outputs with the project's common unrounded FP32 reference. It checks that Claude preserves all four inputs, returns disjoint output storage, and preserves each input's supported physical layout. Original backends retain their existing eligibility rules under both policies.

The [pilot](results/rope_layout_direct_ai_claude_pilot.csv) passed all 21 optimized rows. Claude was fastest for all three BHSD workloads with disjoint trial ranges versus Inductor. It was slower than raw Liger on BSHD and faster than Inductor on all three BSHD pilot workloads. The original graph and direct sweeps remain available as separate experiments.

```bash
python -u sweep_rope_layout.py --ai-claude
python analyze_rope_claude.py --pilot
python -u sweep_rope_layout.py --ai-claude --full
python analyze_rope_claude.py
```

The [full Claude RoPE sweep](results/rope_layout_direct_ai_claude.csv) completed with 192 workloads and 864 rows on the RTX 3090. Claude passed all 192 rows and was eligible under both policies. It preserved every input and both output strides matched their respective inputs without aliasing. All original optimized backends passed. Eager missed FP32 tolerance in 50 rows and remained a timing baseline. No compilation or timing failures were recorded.

| Layout and policy | Claude against the original oracle, exact wins / ties / losses | With 3% band | Overlap among wins outside band |
|---|---:|---:|---:|
| BHSD, either policy | 84 / 5 / 7 | 73 / 18 / 5 | 1 / 73 |
| BSHD, mutation permitted | 4 / 28 / 64 | 0 / 68 / 28 | 0 / 0 |
| BSHD, preservation required | 86 / 4 / 6 | 64 / 28 / 4 | 0 / 64 |

On BHSD, Claude was a median 1.10× faster than Inductor and 2.03× faster than Liger. On BSHD it was a median 1.04× faster than Inductor and 1.93× faster than Liger with explicit preservation. Raw Liger held the median advantage on BSHD when mutation was allowed (median Liger latency divided by Claude latency was 0.984). At B=4, S=8192, heads 32/32, D=128, BF16, Claude took 1323.008 µs on BHSD versus 1970.176 µs for Inductor and 2677.760 µs for Liger. The stride-aware design avoids Liger's BHSD conversion in this workload. The benchmark does not isolate the contribution of individual kernel optimizations.

| Q/K policy | Oracle without Claude (µs) | Oracle with Claude (µs) | Reduction | Updated layout rule (µs) |
|---|---:|---:|---:|---:|
| Mutation permitted | 31920.208 | 25857.056 | 18.9947% | 25866.240 |
| Preservation required | 32510.368 | 26060.368 | 19.8398% | 26069.776 |

The totals sum one invocation per workload using baselines remeasured in the same run. The original layout heuristic matched the old oracle and missed the expanded oracle on 88 mutation-permitted and 170 preservation-required workloads. A rule that chooses Claude on BHSD and whenever preservation is required, and raw Liger otherwise, was about 0.04% above the expanded oracle under either policy. This is an in-grid evaluation before dispatch overhead and downstream effects of output layout.

Claude and Inductor matched the reported FP32 error metrics. Claude's element-weighted Q/K mean absolute error was 0.00112180 in BF16 and 0.00014044 in FP16, versus 0.00136573 and 0.00017194 for Liger. Correctness and layout results apply to the tested grid.

## Nsight Systems RoPE profiling

The medium pilot and the small and large follow-up profiles produced 21 [raw Nsight Systems reports](results/profiling/rope_nsys/) and 105 verified operator invocations on the RTX 3090. Each case used five NVTX-marked calls after input generation, compilation, FP32 validation, and five warmup calls. The harness allocated five stride-preserving Q/K pairs before capture for mutating BSHD Liger. The backend's own conversions and clones stay inside the corresponding invocation. Every GPU kernel and copy was matched to a launch or copy API inside an operator NVTX range using CUPTI correlation IDs. Synchronization occurs between invocations, outside the operator markers.

The [comparison CSV](results/profiling/rope_nsys/comparison.csv) gives kernel and copy sequences, median durations, launch and copy API times, and gaps for all 21 cases. The [invocation CSV](results/profiling/rope_nsys/invocations.csv) and [event CSV](results/profiling/rope_nsys/events.csv) retain individual measurements and full demangled kernel names. GPU span measures the first device activity start to the last device activity end for one call. It includes gaps between activities. Medians are computed independently per field, so summing medians can differ from the median of the sum.

- BHSD Liger launched two layout conversion kernels followed by `_triton_rope` at all three sizes. On medium they accounted for a combined median 61.184 µs of GPU kernel time. On large they accounted for 1429.094 µs. The median Liger rotation kernel alone remained almost identical across layouts on medium (51.777 µs BHSD, 51.937 µs BSHD) and large (1284.870 µs BHSD, 1284.935 µs BSHD).
- BSHD Liger Preserve launched one rotation kernel after two device-to-device `cudaMemcpyAsync` transfers. Their combined median device time was 53.281 µs on medium and 1274.598 µs on large. The two medium copies transferred 16 MiB and 4 MiB of Q and K payload, respectively. The raw BSHD Liger traces contained one kernel per call and zero copies.
- Claude launched one `_rope_fwd_kernel` with no copies in both layouts. Inductor launched two `triton_poi_fused_add_cat_mul` kernels on small and medium and one on large. Large BHSD Claude had a median GPU span of 1315.943 µs versus 1967.594 µs for Inductor, both with one launch and no copies. The large BHSD advantage over Inductor is in device execution in these traces. A counter-level cause remains unmeasured.
- The small profiles showed median gaps of 7.776–10.336 µs for Inductor's two-launch calls and 40.256 µs for BHSD Liger. Small BSHD Liger Preserve showed 47.520 µs between device activities. These are observed timeline intervals inside a call, with host submission and tracing effects. Use the existing `do_bench` sweeps for benchmark latency.

The installed Nsight Systems 2024.5.1 build reported an unsupported CUDA 13.0 driver and failed to export CUDA events. The usable profiles came from NVIDIA Nsight Systems 2025.5.2 extracted to `/tmp`. The failed pilot logs and partial reports remain under `results/profiling/`. The capture runner exposes system device metadata and pins the workload to the verified RTX 3090. All successful GPU activity records identify that GPU.

```bash
export NSYS_BIN=/path/to/2025.5.2/target-linux-x64/nsys
bash collect_rope_nsys.sh medium
python analyze_rope_nsys.py --pilot --nsys "$NSYS_BIN"
bash collect_rope_nsys.sh small
bash collect_rope_nsys.sh large
python analyze_rope_nsys.py --nsys "$NSYS_BIN"
```

## Nsight Compute RoPE profiling

The [collector](collect_rope_ncu.sh) uses the existing [RoPE harness](profile_rope.py) with one invocation and the Nsight Compute NVTX filter `rope_capture/`. Input generation, compilation, FP32 validation, and warmup run before this range. Use kernel replay, base clock control, and a cache flush before each replay with `--cache-control all`. BSHD raw Liger gets a pristine stride-preserving Q/K pair before the captured call. Kernel replay restores written memory between passes. Isolated kernel counters and timings describe this replay setting. Nsight Systems separately captures the time and ordering of the two device-to-device copies in BSHD Liger Preserve.

The installed Nsight Compute 2024.3.2 executable successfully collected the full 15-pass pilot with both GPU identifiers visible. The harness verifies and selects the RTX 3090 at ordinal 0 under PCI bus ordering. Nsight Compute collects from that device only. Earlier masked attempts failed while profiling Claude and are retained as diagnostic logs. [NVIDIA kernel replay documentation](https://docs.nvidia.com/nsight-compute/ProfilingGuide/#kernel-replay)

The large BHSD pilot measured one kernel each. Claude took 1319.936 µs versus Inductor's 1974.368 µs, while DRAM read traffic was 553.681 versus 1071.400 MB and writes were 535.930 versus 535.888 MB. Both sustained close to 90% of peak DRAM throughput (90.59% Claude, 89.33% Inductor). These measurements point to traffic reduction as the primary explanation. The generated Inductor code loads both original and rotated elements for each output. Claude uses each split-half load to compute both corresponding outputs and reuses position tiles across heads. The measurements do not isolate the effects of individual cache hints or tiling choices.

Claude achieved 39.53% occupancy (41.67% theoretical), with 96 registers per thread, versus Inductor's 81.12% (100% theoretical) and 22 registers per thread. Neither had local load or store traffic. Claude executed 48.09 million warp instructions versus 174.06 million for Inductor. Its long-scoreboard stall metric was higher per issued instruction, at 54.97 versus 38.98 cycles. This rate uses the number of instructions issued as a denominator and is not an absolute duration. [Pilot counters](results/profiling/rope_ncu/kernels_pilot.csv)

The full collection covered 21 cases and 31 GPU kernels, including six BHSD conversion kernels. All reports used 15 replay passes per kernel, the same base-clock and cache-flush settings, and device 0 on the RTX 3090. Small BHSD Claude and small BSHD Liger Preserve needed capture retries. Both completed under the same settings. No measured kernel had nonzero local-memory load/store sectors or instructions. [Consolidated kernel counters](results/profiling/rope_ncu/kernels.csv) · [Warp stalls](results/profiling/rope_ncu/warp_stalls.csv)

| Workload | Liger rotation on BHSD (µs) | Liger rotation on BSHD (µs) | Claude on BSHD (µs) | Liger Preserve rotation on BSHD (µs) |
|---|---:|---:|---:|---:|
| Small | 3.328 | 3.360 | 3.680 | 3.232 |
| Medium | 52.032 | 51.776 | 53.472 | 51.936 |
| Large | 1339.616 | 1286.528 | 1307.424 | 1286.688 |

- The BHSD Liger conversion kernels totaled 65.408 µs on medium and 1584.512 µs on large under isolated replay. The actual rotation path had nearly identical DRAM read volume on both physical layouts at each size and similar occupancy. Its large BHSD profile counted 579.257 MB of DRAM writes versus 535.718 MB on BSHD. The cause of this write difference was not isolated. The conversion kernels explain most of the BHSD operator penalty seen in the timeline.
- On large BSHD, raw Liger was slightly faster than Claude with approximately the same DRAM volume (1082.364 vs. 1089.629 MB) and similarly high DRAM throughput (92.32% and 91.46% of peak). Liger also issued fewer warp instructions (19.01M vs. 48.09M). Liger's rotation writes in-place, including when the preservation wrapper supplies clones. Claude writes separate output buffers. The similar memory demand and throughput make the small timing gap plausible. Individual scheduler and cache-policy effects were not isolated.
- Inductor's large BHSD to BSHD change reduced DRAM reads from 1071.400 to 553.669 MB and increased the measured L2 hit rate from 33.40% to 53.93%. Claude's read traffic stayed around 554 MB on both layouts. This supports an interpretation that Inductor's extra source-level loads translate into much more DRAM traffic on BHSD, while the BSHD ordering allows more cache reuse. The counters do not attribute traffic to individual loads.
- Small raw Liger and Claude used less than 0.13 waves per SM and about 11–12% of peak DRAM throughput. Medium rotation profiles reached about 86–88% and large about 90–92%. The small case has limited parallel work, which is consistent with the launch and gap effects from Nsight Systems. Large Claude illustrates that a memory-bandwidth-heavy kernel can benefit from reduced traffic despite lower occupancy and fewer ready warps.

```bash
bash collect_rope_ncu.sh pilot
python analyze_rope_ncu.py --pilot
for workload in small medium large; do
    bash collect_rope_ncu.sh "$workload"
done
python analyze_rope_ncu.py
```

## Transformer workload characterization

The [workload characterization](workload_characterization/README.md) records 72 native Hugging Face decoder forwards on the RTX 3090, with FP16/BF16 prefill and cached decode for LLaMA, Qwen3, and Gemma 3 text. All multi-token RoPE inputs had physical BSHD storage. All decode inputs satisfied both contiguity orders because the sequence axis was a singleton. The inspected inference paths could overwrite pre-RoPE Q/K. BHSD keys were observed downstream at SDPA after cache handling. The report includes scope limits, invocation frequencies, and overlap with the benchmark grid.

The [trace-derived expansion](workload_characterization/README.md#trace-derived-benchmark-expansion) added 124 workloads and 528 backend rows. Raw Liger matched the RoPE oracle for the observed mutation-permitted paths. Claude matched the preservation-required RoPE oracle and reduced its trace-weighted latency by 15.10% compared with the original oracle. Inductor was the only optimized RMSNorm backend that preserved the required layout across all traced signatures. The expanded trace-weighted oracles were 1.67% and 0.61% faster than the best fully eligible fixed RMSNorm and SwiGLU backends, respectively.

## Standalone selector evaluation

The [selector experiment](selector_results/README.md) reports five-fold grouped evaluation, synthetic-to-unseen-trace transfer, exact lookup, and synchronized runtime overhead. On the measured trace mix, the oracle headroom over the best fully eligible fixed backend was 1.67% for RMSNorm, 0.61% for SwiGLU, and zero for RoPE under each mutation policy. Cached and uncached dispatch were slower than the fastest eligible direct backend on all ten runtime cases. Large synthetic BHSD RoPE still benefited from choosing the generated kernel over direct Inductor. This is an experimental evaluation and the selector lives in this directory.

## RMSNorm source analysis

The [RMSNorm source comparison](co_design/rmsnorm/README.md) includes the benchmarked Liger and Claude implementations and regenerated TorchInductor source for four RTX 3090 workloads. It records the selected launch configurations and compares reduction passes, casting, memory reuse and forward tensor materialization.

The [RMSNorm hardware profiles](co_design/rmsnorm/PROFILING.md) cover all 12 combinations with Nsight Systems and Compute. Each call launched one fused forward. On large, Inductor issued about 1.5 times as many global load sectors as Liger or Claude, and read only about 4.9% more from DRAM. The report includes the head-normalization launch variant chosen by Inductor during profiling.

## SwiGLU source and hardware analysis

The [SwiGLU comparison](co_design/swiglu/README.md) covers decode, small, medium and large workloads for Liger, Inductor and Claude. All 12 cases matched their logical tensor footprint at the global load/store sector interface. Decode distinguished Liger’s two-CTA launch from the flat-tiled kernels. The large workload reached about 93% of sustained DRAM throughput across all three implementations. The report links the emitted Triton, launch configurations, raw profiles and separate benchmark comparison.

## Remaining work

- [x] Verify the CUDA graph pilot for both layouts and confirm largest-workload peak memory.
- [x] Run the full graph sweep and analyze trial ranges, crossover counts, heatmaps, and oracle performance under both mutation policies.
- [x] Run and analyze the full direct Triton RoPE layout sweep.
- [x] Write the SwiGLU benchmark, FP32 validation, pilot, and analysis code.
- [x] Run and review the SwiGLU pilot, then run and analyze the full sweep.
- [ ] Verify RMSNorm coverage and timing settings against the primary direct protocol before consolidating the selector dataset.
- [x] Archive and benchmark one zero-shot Triton candidate each for RMSNorm, SwiGLU, and RoPE, with generation prompts, metadata, and correctness outcomes.
- [x] Profile representative RoPE workloads with Nsight Systems and compare launches, layout conversions, clones, and trace gaps.
- [ ] Profile remaining operators and collect counter-level metrics as needed.
- [x] Compare fixed backends, lookup, heuristic, tree, and oracle under grouped and transfer evaluation with semantic eligibility.
- [x] Measure accuracy, latency regret, trace-weighted headroom and dispatcher overhead.
- [ ] Consolidate the kernel comparison and selector experiment into the final report.

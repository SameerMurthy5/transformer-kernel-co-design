# Adaptive kernel selection experiment

Hardware/software co-design comparison is the primary project contribution. This standalone experiment tests whether choosing among the measured compiler-generated, expert-written, and AI-generated backends pays for its overhead.

## Method

[Selector policies](../kernel_selector.py) include fixed Inductor, Liger and Claude, exact lookup, a hardware-informed rule, a depth-three decision tree, and an offline oracle. The rule uses layout conversion and preservation costs for RoPE and row-level parallelism for the other operators. Its small-row cutoff is the RTX 3090's 82 SMs. The tree minimizes normalized latency on training cases with a minimum of four examples per leaf. It predicts from shape, dtype, layout and operator semantics. Counter values and measured latency appear only as analysis or training targets.

Eligibility checks the support contract and the available correctness/layout validation. Strict Llama-style staged rounding can exclude compiler and Claude paths. Gemma uses the benchmark's existing scale-offset adapter for Claude. A strided RMSNorm with an input-layout output requirement excludes the contiguous-output Liger and Claude paths. RoPE distinguishes BHSD, BSHD, and the equivalent singleton layout. The preservation policy excludes raw Liger where it would mutate original storage. Specific output layout requirements are checked against validated output metadata. Offline availability uses the existing numerical and contract checks for each case. Runtime requires preflight certification for the exact shape and contract before any cached or uncached execution.

Fixed Liger tries its preserving wrapper when raw Liger is ineligible. After the preferred backend or family options, all strategies fall back to the first eligible backend in Inductor, Liger, Claude, preserving Liger, eager order. Eager is a last-resort fallback outside the optimized oracle. Using the preserving wrapper counts as a raw Liger fallback. On the trace split, fixed Liger and Claude both fell back for 12 of 76 RMSNorm signatures (24 of 648 weighted calls). Fixed raw Liger used its wrapper on every preservation-required RoPE trace case. Best fully eligible fixed comparisons use zero-fallback policies.

Five-fold evaluation keeps all dtype, stride, casting, and mutation-policy variants of the same logical dimensions in one group. Synthetic-to-trace transfer tests the 124 new signatures and excludes their dimension groups from synthetic training. The synthetic training set after exclusion has 28 RMSNorm cases, 32 SwiGLU cases, and 384 RoPE cases including both policies. The lookup-only known-workload evaluation uses the measured records and reached 100% exact accuracy. Grouped and transfer lookup had no hits and used the documented fallback.

## Offline results

Each entry below is percent reduction relative to the best fully eligible fixed backend. Synthetic cases carry equal weight. Trace cases are weighted by the number of corresponding observed invocations. Positive numbers favor selection. The 3% descriptive threshold, exact accuracy, mean/median/P95/max regret, and fallback rate are in the [summary CSV](offline_summary.csv).

| Dataset | Operator and policy | Best fixed | Heuristic | Tree | Oracle headroom |
|---|---|---|---:|---:|---:|
| Synthetic, grouped | RMSNorm | Liger | 0.00% | −0.18% | 0.30% |
| Synthetic, grouped | SwiGLU | Inductor | −0.10% | 0.10% | 0.15% |
| Synthetic, grouped | RoPE, mutation allowed | Claude | 0.78% | 0.00% | 0.82% |
| Synthetic, grouped | RoPE, preservation | Claude | 0.00% | 0.00% | 0.04% |
| Trace, grouped | RMSNorm | Inductor | −1.22% | 0.03% | 1.67% |
| Trace, grouped | SwiGLU | Claude | −0.11% | −0.70% | 0.61% |
| Trace, grouped | RoPE, mutation allowed | Liger | 0.00% | 0.00% | 0.00% |
| Trace, grouped | RoPE, preservation | Claude | 0.00% | 0.00% | 0.00% |
| Synthetic to unseen trace | RMSNorm | Inductor | −1.24% | −17.42% | 1.70% |
| Synthetic to unseen trace | SwiGLU | Claude | 0.00% | −4.07% | 1.36% |
| Synthetic to unseen trace | RoPE, mutation allowed | Liger | 0.00% | −7.83% | 0.00% |
| Synthetic to unseen trace | RoPE, preservation | Claude | 0.00% | 0.00% | 0.00% |

The trace results show small RMSNorm and SwiGLU headroom before adding dispatch overhead. The RoPE rule matches the trace oracle with one fixed backend for each preservation policy. The synthetic RoPE distribution includes BHSD cases, whose cost differs from the observed BSHD and singleton traces.

## Runtime results

On the RTX 3090, ten representative cases produced 15,000 synchronized calls and 15,000 isolated CPU stage samples. The direct controls execute the same validated callables without selecting. For mutating RoPE, restoration and synchronization take place before timing for all variants. Every timed call includes CPU dispatch and a final synchronization. Each stage is timed separately in a CPU-only loop to avoid adding instrumentation overhead inside the synchronized comparison. Runtime lookup uses known cases, and the runtime tree is trained on the transfer training split.

| Median CPU stage across case/strategy medians | Time |
|---|---:|
| Tensor metadata extraction | 2.98 µs |
| Eligibility filtering | 0.87 µs |
| Uncached strategy selection | 0.42 µs |
| Cache dictionary lookup | 0.34 µs |

Cached heuristic dispatch added a median 3.12 µs for RMSNorm, 3.35 µs for SwiGLU, and 6.64 µs for RoPE relative to a direct call of the same backend. The corresponding uncached overheads were 4.89, 5.24, and 8.83 µs. Cache hits still extract tensor metadata and construct a cache key. No measured adaptive strategy beat the fastest eligible direct backend on any of the ten cases. On large synthetic BHSD RoPE, the cached layout rule reduced latency by 31.86% versus direct Inductor. Direct Claude was 7.54 µs faster than the cached rule. The benefit came from choosing Claude for that workload. In the observed trace mix the comparable fixed choices already captured the RoPE oracle.

The first-call log records warmup-excluded setup separately. Observed first Inductor calls took about 22–1294 ms with the existing disk caches. Treat those measurements as first-call setup, since compilation and cache lookup costs can vary across environments. Synchronized runtime ranks can differ from the stored `do_bench` ranks because these tests also include Python and one device synchronization per call. The ten cases are illustrative, and no end-to-end model speedup is inferred.

## Reproduction and raw data

```bash
conda activate liger-project
python evaluate_selector.py
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python benchmark_selector_runtime.py
```

- [Offline predictions](offline_predictions.csv) and [split membership](split_membership.csv)
- [Synchronized calls](runtime_calls.csv), [runtime summary](runtime_summary.csv), and [first-call costs](runtime_preflight.csv)
- [Raw CPU components](runtime_components.csv) and [CPU stage summary](runtime_component_summary.csv)

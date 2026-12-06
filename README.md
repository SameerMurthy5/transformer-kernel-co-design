# Transformer kernel co-design

This Purdue CS 592 project compares three ways of developing GPU kernels for Transformer workloads. We evaluate expert-written Liger Triton, TorchInductor generated through `torch.compile`, and single-attempt zero-shot Claude-generated Triton. PyTorch eager provides an additional baseline. The study uses an RTX 3090 and 380 distinct forward-operator workload contracts for RMSNorm, split-half RoPE, and elementwise SwiGLU. The Liger baseline is pinned in [LIGER_BASE_COMMIT](LIGER_BASE_COMMIT).

## Findings

- **RoPE.** On a large synthetic BHSD case, Claude used 32.2% less DRAM traffic and took 33.1% less kernel time than Inductor in Nsight Compute replay. The synthetic BHSD oracle reduced isolated operator latency by 50.94% over raw Liger when either supported output layout was allowed. Under the inferred mutation-permitted contracts from the model traces, raw Liger matched the weighted oracle.
- **RMSNorm.** On the large case, Inductor issued about 50% more global load-sector volume than Liger and used 42.5% fewer registers per thread. Its DRAM reads increased only 4.9%, consistent with cache reuse. The three implementations reached 88–92% of sustained DRAM throughput in replay.
- **SwiGLU.** On a traced two-token FP16 decode shape, Claude took 3.776 µs versus 6.048 µs for Liger, a 37.6% reduction in the standard benchmark. The largest SwiGLU case converged near the DRAM throughput limit across all three optimized backends.
- **Adaptive selection.** On the observed trace contracts, offline oracle headroom over the best fully eligible fixed backend was 1.67% for RMSNorm, 0.61% for SwiGLU, and 0.00% for RoPE. Across ten synchronized cases, none of the tested adaptive policies beat the fastest eligible direct call. The dispatcher remains a standalone experiment.

## Repository and quick start

The report PDF is submitted separately. The original AI prompt text is available under `experiments/adaptive_selection/generated/`.

| Path | Contents |
|---|---|
| [experiments/adaptive_selection](experiments/adaptive_selection/) | Benchmark, validation, analysis, and selector code |
| [generated](experiments/adaptive_selection/generated/) | Original prompts, generated kernels, and available generation notes |
| [workload_characterization](experiments/adaptive_selection/workload_characterization/) | LLaMA, Qwen3, and Gemma 3 trace collection, workload metadata, and trace measurements |
| [results](experiments/adaptive_selection/results/) and [selector_results](experiments/adaptive_selection/selector_results/) | Benchmark CSVs, profiling evidence, and selector evaluations |
| [co_design](experiments/adaptive_selection/co_design/) | Source comparisons, profiling harnesses, and summaries |
| [ARTIFACT_INVENTORY.md](ARTIFACT_INVENTORY.md) | Report claims mapped to artifact paths and calculation methods |

From the submission root, verify file integrity with the Linux `sha256sum` utility and recompute headline aggregates with Python 3.11.

```bash
sha256sum --quiet -c SHA256SUMS
python3.11 tools/verify_report_aggregates.py
```

The [reproduction guide](docs/REPRODUCE.md) gives installation commands for PyTorch 2.8.0+cu128, Triton 3.4.0, and pinned Liger. It also lists commands for CPU-only reanalysis, GPU benchmarking, trace capture, selector evaluation, and profiling. Commands that write results run in isolated copies to protect the archive. Archived-data reanalysis passed in separate working copies. A fresh installation and new GPU execution remain unverified.

## Scope and limitations

The evidence comes from one GPU, three forward operators, and one AI candidate per operator. Traces use small randomly initialized models, and comparisons measure isolated operator calls. Rounding, output layout, and mutation rules constrain interchangeability. Hardware counters support explanations for the profiled cases, and the comparisons vary several implementation choices at once. Benchmark, synchronized dispatch, and profiler timings are reported separately. Dependency specifications reconstruct the documented environment. [Validation and changes](docs/VALIDATION.md)

# Reproduction and Appendix G commands

Checksum verification uses the Linux `sha256sum` utility. The headline aggregate check uses Python 3.11. Paths below assume the first command runs from the submission root. Every writing workflow uses a new directory and keeps the archived evidence intact.

```bash
export SUBMISSION="$PWD"
export RUNS="$(mktemp -d)"
cd "$SUBMISSION"
sha256sum --quiet -c SHA256SUMS
python3.11 tools/verify_report_aggregates.py
```

## Installation

The headline check above and the standard-library selector evaluator need only Python 3.11. For the full environment, install PyTorch 2.8.0+cu128, Triton 3.4.0, and Liger at the exact upstream revision. Enable analysis and trace dependencies for those workflows. These requirements reconstruct the recorded environment and leave unrecorded transitive versions to the resolver. Git, Bash, standard Linux utilities, and a host C/C++ toolchain usable by TorchInductor are needed for the full workflow.

```bash
cd "$SUBMISSION"
python3.11 -m venv "$RUNS/venv"
source "$RUNS/venv/bin/activate"
python -m pip install -r requirements/gpu.txt
git clone https://github.com/linkedin/Liger-Kernel.git "$RUNS/Liger-Kernel"
git -C "$RUNS/Liger-Kernel" checkout --detach "$(cat LIGER_BASE_COMMIT)"
python -m pip install -e "$RUNS/Liger-Kernel"
python -m pip install -r requirements/analysis.txt
python -m pip install -r requirements/trace.txt  # only needed for fresh model capture
python -m pip check
python experiments/adaptive_selection/reproduction.py liger
```

The preflight verifies the imported Liger against a clean editable checkout or identifiable VCS installation at the pin. It reports the experiment revision independently when available. The recording machine used driver 580.126.09 and an RTX 3090 (24 GiB, compute capability 8.6, 82 SMs). Use a driver compatible with the pinned CUDA 12.8 PyTorch build. Model capture uses Transformers 5.0.0 and randomly initialized configurations with no pretrained downloads. NumPy and Matplotlib support plots. pandas and seaborn are used by the historical RMSNorm plotting script.

## CPU-only analysis of archived results

Recompute the synthetic comparisons, work signatures, trace-weighted comparisons, group splits, selector predictions, and synchronized runtime summaries using archived measurements. The runtime summarizer imports the GPU packages from the environment but runs on archived CSVs and uses no GPU with `--summarize-only`. Omit the plotting commands if only numerical summaries are needed.

```bash
cd "$SUBMISSION"
python tools/make_work_copy.py "$RUNS/cpu" archive
cd "$RUNS/cpu/experiments/adaptive_selection"
export CUDA_VISIBLE_DEVICES=""
export MPLBACKEND=Agg
python analyze_rmsnorm_ai.py
python analyze_swiglu.py --ai-claude
python analyze_rope_claude.py
python -m workload_characterization.summarize
python -m workload_characterization.plan_benchmarks
python -m workload_characterization.analyze_benchmarks
python evaluate_selector.py
python benchmark_selector_runtime.py --summarize-only
python analyze_rmsnorm.py
python analyze_rope_layout.py
python analyze_rope_layout.py --graph
```

## Synthetic GPU benchmarks

Use `nvidia-smi --query-gpu=index,pci.bus_id,name,uuid --format=csv` to locate the RTX 3090. For benchmark and model processes, set `CUDA_VISIBLE_DEVICES` to that GPU UUID or its PCI-ordered index. The resulting process-local ordinal is zero. The preflight must succeed before starting measurements. Replace the example value of `BENCHMARK_GPU` with the appropriate identifier. The default for the three synthetic commands is the small pilot. The full commands follow it. Some data paths are exclusive-create, so use a new work copy for a complete rerun.

```bash
cd "$SUBMISSION"
BENCHMARK_GPU=0  # replace after identifying the RTX 3090
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$BENCHMARK_GPU"
python experiments/adaptive_selection/reproduction.py liger
PROFILE_GPU_ORDINAL=0 python experiments/adaptive_selection/reproduction.py gpu

python tools/make_work_copy.py "$RUNS/synthetic" synthetic
cd "$RUNS/synthetic/experiments/adaptive_selection"
python sweep_rmsnorm_ai.py
python sweep_swiglu.py --ai-claude
python -u sweep_rope_layout.py --ai-claude
python sweep_rmsnorm_ai.py --full
python sweep_swiglu.py --ai-claude --full
python -u sweep_rope_layout.py --ai-claude --full
python analyze_rmsnorm_ai.py
python analyze_swiglu.py --ai-claude
python analyze_rope_claude.py
```

Use the following in the same fresh synthetic work copy for the pre-Claude RoPE direct-versus-graph ablation:

```bash
python compare_rope_timers.py
python -u sweep_rope_layout.py --full
python -u sweep_rope_layout.py --graph --full
python analyze_rope_layout.py
python analyze_rope_layout.py --graph
```

The main timing runs use Triton `do_bench` with 50 ms warmup, a 100 ms target measurement interval, and the median of three randomized trial medians. The graph ablation uses a different replay protocol. Fresh-input correctness and execution-contract eligibility are evaluated separately.

## Trace characterization and benchmarking

Start with the benchmark device visibility above and install the trace dependency. By default this workflow reuses the archived expanded synthetic CSVs as overlap baselines. To use fresh synthetic data, copy the three expanded synthetic CSVs into this work copy's `results/` before planning or analysis and keep that run's results separate from the historical comparisons.

```bash
cd "$SUBMISSION"
python tools/make_work_copy.py "$RUNS/trace" trace
cd "$RUNS/trace/experiments/adaptive_selection"
PROFILE_GPU_ORDINAL=0 python reproduction.py gpu
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m workload_characterization.observe
python -m workload_characterization.summarize
python -m workload_characterization.plan_benchmarks
for op in rmsnorm swiglu rope; do
  python -m workload_characterization.benchmark_observed --operator "$op"
done
python -m workload_characterization.analyze_benchmarks
```

## Adaptive selector evaluation

The CPU workflow above reproduces known-workload lookup, grouped evaluation, and synthetic-to-trace transfer using existing measurements. Use a new copy and the benchmark visibility configuration for fresh synchronized runtime measurements:

```bash
cd "$SUBMISSION"
python tools/make_work_copy.py "$RUNS/runtime" archive
cd "$RUNS/runtime/experiments/adaptive_selection"
PROFILE_GPU_ORDINAL=0 python reproduction.py gpu
python evaluate_selector.py
python benchmark_selector_runtime.py
```

The runtime command includes Python dispatch and synchronization. The offline oracle uses measured per-contract latencies without runtime dispatch overhead.

## Hardware profiling and counter analysis

Install Nsight Systems 2025.5.2.266 and Nsight Compute 2024.3.2.0 and give the user access to GPU performance counters. Point `NSYS_BIN` and `NCU_BIN` to their installed executables or use their names if both are on `PATH`. Identify the RTX 3090's **unmasked** CUDA ordinal with PCI bus ordering. Collectors clear the visibility mask and use `PROFILE_GPU_ORDINAL` for CUDA and Nsight Compute. Leave unrelated GPUs idle. The example ordinal below must match the local workstation. Export/counter analysis can run off-device with the archived summaries, or via the installed Nsight binaries on a work copy containing the reports.

```bash
cd "$SUBMISSION"
export NSYS_BIN=nsys NCU_BIN=ncu
"$NSYS_BIN" --version
"$NCU_BIN" --version
export CUDA_DEVICE_ORDER=PCI_BUS_ID
unset CUDA_VISIBLE_DEVICES
export PROFILE_GPU_ORDINAL=0  # replace with the unmasked RTX 3090 ordinal
python experiments/adaptive_selection/reproduction.py gpu
python tools/make_work_copy.py "$RUNS/profiling" profiling
cd "$RUNS/profiling/experiments/adaptive_selection"

python -m co_design.rmsnorm.collect --output rmsnorm_source_reproduced
bash co_design/rmsnorm/collect_profiles.sh all
PROFILE_OPERATOR=swiglu bash co_design/rmsnorm/collect_profiles.sh all
for workload in medium small large; do
  bash collect_rope_nsys.sh "$workload"
  bash collect_rope_ncu.sh "$workload"
done

python -m co_design.rmsnorm.analyze_profiles --nsys "$NSYS_BIN" --ncu "$NCU_BIN"
python -m co_design.swiglu.analyze_profiles --nsys "$NSYS_BIN" --ncu "$NCU_BIN"
python analyze_rope_nsys.py --nsys "$NSYS_BIN"
python analyze_rope_ncu.py --ncu "$NCU_BIN"
```

To regenerate consolidated profiler exports from existing reports, create an `archive` work copy instead of a `profiling` copy and run only the four analysis commands. The original Systems runs mark warm operator invocations with NVTX. Compute uses kernel replay with base clock control and cache flushing. See the per-operator methods in [the artifact inventory](../ARTIFACT_INVENTORY.md) for exact capture provenance. The RoPE source-recovery bundle preserves matching cached Triton Python, profiled PTX, and historical launch metadata and is separate from any fresh compiler capture.

## Verification status

[Validation and changes](VALIDATION.md) records the CPU workflows checked in a separate copy. The fresh online install, GPU measurements, and fresh Nsight workflows require validation on a host with the stated prerequisites. Reproduced latency and compiler launch choices may differ with cache state, drivers, package resolution, and GPU conditions.

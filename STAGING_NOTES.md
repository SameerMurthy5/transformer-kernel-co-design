# Phase 1 staging notes

This local submission directory preserves the existing `experiments/adaptive_selection` layout. [LIGER_BASE_COMMIT](LIGER_BASE_COMMIT) records the upstream Liger Kernel pin. Historical benchmark and profiling files and all generated kernels are byte-identical. The two staged documentation edits update the RMSNorm load-sector volume and point the project log to the canonical byte-identical RoPE baseline CSV. The original checkout was untouched.

## Portability changes proposed for Phase 2

| Issue | Minimal change |
|---|---|
| Profiler paths | Use explicit `NSYS_BIN` and `NCU_BIN` or executables on PATH. Pass the resolved binaries to analyzers as well as collectors. Historical scripts refer to a Systems build under `/tmp` and Compute under `/opt/nvidia`. Keep the historical version and configuration notes with the evidence. |
| GPU ordinals | Document CUDA's visible logical device separately from the physical profiler ordinal. The collectors clear `CUDA_VISIBLE_DEVICES`, use PCI bus ordering, and target the lab RTX 3090. Allow an explicit device on new runs and validate its name and physical identity before capture. |
| Output protection | Add a selectable run directory with an exclusive-create or explicit overwrite policy. Keep immutable archived results distinct from new CSVs, profile exports, and derived analyses. Use a separate copy for any workflow that still has fixed output paths. |
| Liger provenance | Install the pinned commit from `https://github.com/linkedin/Liger-Kernel` and verify the import resolves to that checkout. Existing source capture derives the recorded commit from `git rev-parse HEAD` against the surrounding repository. Read the actual imported Liger checkout in a standalone setup and record its commit separately from the experiment repository commit. Treat unverified builds as such. |
| Trace installation | Replace the historical `/tmp` installation path with an optional, documented Transformers 5.0.0 environment. The trace uses random configurations without pretrained weights. |
| Evidence and report paths | Finalize the README, a dependency specification, and Appendix G commands after validating the standalone layout. The final LaTeX and bibliography were not present as submission-ready source in the audited experiment tree. |

## Recorded dependencies and verification limits

The experimental environment records Linux, Python 3.11, PyTorch 2.8.0+cu128, CUDA runtime 12.8, Triton 3.4.0, NVIDIA driver 580.126.09, and the RTX 3090. Transformer capture uses Transformers 5.0.0. Plotting and historical analysis code import NumPy and Matplotlib, with pandas and seaborn used by the older RMSNorm analysis. Profiling uses Nsight Systems 2025.5.2.266 and Nsight Compute 2024.3.2.0 with GPU performance-counter access. A historical full dependency lock and a fresh isolated install verification are unavailable. Phase 1 verified artifacts by inspection and checksum.

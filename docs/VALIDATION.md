# Phase 2 validation and changes

## Verified in separate working copies

- A Python 3.11 virtual environment inheriting packages from the recorded local environment passed `pip check`. Imports of PyTorch 2.8.0+cu128, Triton 3.4.0, Transformers 5.0.0, Liger, the analysis packages, benchmark drivers, and profiling harnesses succeeded while CUDA was hidden. The Liger preflight resolved the imported package to a clean editable checkout at the exact pin. The uncommitted standalone stage has no experiment Git revision.
- Python source parsed and profiling collectors passed Bash syntax checks. A guarded analysis command, profiler collector, and explicit output path into the archive were rejected. The work-copy tool was checked for all four copy modes.
- The synthetic analyzers and the trace planning and analysis workflow ran with CUDA hidden. The regenerated trace tables and manifest matched byte for byte. Offline selector evaluation regenerated all 8,532 predictions, the split membership, and aggregate tables byte for byte. The runtime summarizer regenerated its two summary CSVs byte for byte from recorded synchronized calls. Regenerated graph heatmap PNGs differed in bytes, with both timing inputs and the archived plots preserved.
- Both installed Nsight tools imported existing reports in a separate copy without collecting new data. All 45 Systems timelines and 45 Compute reports were processed. Of the 67 profiling CSVs, 66 matched byte for byte. RoPE's Systems invocation CSV had six differences in decimal rendering from floating-point accumulation, with maximum absolute difference below `5e-13` µs. The consolidated comparison and counter tables matched.
- `tools/verify_report_aggregates.py` independently checked headline values from the archived tables. These include the 380 unique synthetic-plus-trace contracts, oracle gains and headroom, synchronized overhead, and profiled RoPE traffic and duration. Source tables and definitions are in [the artifact inventory](../ARTIFACT_INVENTORY.md).

## Intentional changes

- Added installation specifications, a protected work-copy workflow, headline verification, documentation, and repository ignore rules.
- Added archive guards at result-producing entry points. Default result filenames, experiment grids, kernel math, casting, timing, and validation protocols retain their historical behavior.
- Configured Nsight executables through `PATH` or explicit settings. Removed fixed ordinal zero from profiling harnesses and retained the RTX 3090 hardware check. CUDA and Nsight Compute now receive the same explicit unmasked profiler ordinal.
- Source capture records the imported Liger module and attributable revision independently of the submission revision. The provenance helper reports an unverified installation when neither clean editable checkout nor VCS install metadata can prove the revision.
- Generalized the workstation label in the project overview. See [the publication review](../PUBLICATION_REVIEW.md) for machine identifiers preserved inside historical evidence.
- [PHASE2_CHANGES.tsv](../PHASE2_CHANGES.tsv) records all changed and added files against Phase 1, with SHA-256 values. [COPY_VERIFICATION.tsv](../COPY_VERIFICATION.tsv) remains the historical Phase 1 ledger. [SHA256SUMS](../SHA256SUMS) is the final verification manifest.

## Pending validation

The reconstruction was dependency-checked against the local environment. A clean online download and installation of every dependency and fresh GPU workflows remain unverified. Plot rendering, output timings, and Inductor specialization can vary with resolved package versions and the machine. No benchmark, profiling capture, or kernel generation was repeated. The binary profiler reports remain unpublished.

## Submission preparation

The report PDF is submitted separately. Redundant report-staging copies were removed after checking them against the generation archive. The work-copy helper now accepts an initialized Git repository before its first commit, when there is no submission revision to record. No experimental implementation or evidence changed during submission preparation.

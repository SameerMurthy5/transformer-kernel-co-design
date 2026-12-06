"""Reuse the RMSNorm trace readers and summarize SwiGLU tensor traffic."""

from reproduction import require_work_copy

import argparse
import os
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from co_design.rmsnorm.analyze_profiles import counters, timeline, write_csv


WORKLOADS = ("decode", "small", "medium", "large")
BACKENDS = ("liger", "inductor", "ai_claude")
TENSOR_SECTOR_BYTES = 32


def source_metadata(directory, workload):
    source = json.loads((directory / f"{workload}_launch.json").read_text())
    for name, digest in source["source_hashes"].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source changed: {directory / name}")
    return source


def case_rows(args, directory, labels, launch):
    backend, workload = labels["backend"], labels["workload"]
    prefix = f"{workload}_{backend}"
    events, invocations, summary = timeline(
        args.nsys, args.dir / "nsys" / f"{prefix}.nsys-rep",
        directory / f"{prefix}.sqlite", labels, operator="swiglu",
    )
    report = args.dir / "ncu" / f"{prefix}.ncu-rep"
    row, stalls = counters(args.ncu, report, labels, operator="swiglu")
    if any(row[key] != summary[key] for key in ("kernel", "grid", "block", "registers_per_thread")):
        raise ValueError(f"{prefix}: profiler launches disagree")
    if backend == "inductor" and (
        row["kernel"] != launch["kernel"]
        or row["grid"] != str(tuple(launch["grid"]))
        or row["block"] != str((launch["warps"] * 32, 1, 1))
    ):
        raise ValueError(f"{prefix}: profiler launch differs from the emitted source launch")
    if any(inv["gpu_memcpy_count"] or inv["gpu_memset_count"] for inv in invocations):
        raise ValueError(f"{prefix}: unexpected device copy or initialization")

    elements = labels["n"] * labels["width"]
    logical_bytes = 6 * elements
    global_load_bytes = int(row["global_load_sectors"]) * TENSOR_SECTOR_BYTES
    global_store_bytes = int(row["global_store_sectors"]) * TENSOR_SECTOR_BYTES
    row.update(
        source_capture_registers_per_thread=launch["registers_per_thread"] if backend == "inductor" else None,
        logical_tensor_bytes=logical_bytes,
        logical_bandwidth_gb_s=logical_bytes / row["duration_ns"],
        global_load_sector_bytes=global_load_bytes,
        global_store_sector_bytes=global_store_bytes,
        global_sector_traffic_over_logical=(global_load_bytes + global_store_bytes) / logical_bytes,
        dram_traffic_over_logical=(row["dram_read_bytes"] + row["dram_write_bytes"]) / logical_bytes,
    )
    with report.with_suffix(".sass.txt").open("w") as out:
        subprocess.run([args.ncu, "--import", str(report), "--page", "source", "--print-source", "sass"],
                       check=True, text=True, stdout=out)
    return events, invocations, summary, row, stalls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("results/profiling/swiglu"))
    parser.add_argument("--nsys", default=os.environ.get("NSYS_BIN", "nsys"))
    parser.add_argument("--ncu", default=os.environ.get("NCU_BIN", "ncu"))
    args = parser.parse_args()
    require_work_copy(args.dir)
    events, invocations, timelines, counters_by_case, stalls = [], [], [], [], []
    with tempfile.TemporaryDirectory(prefix="swiglu-timeline-") as tmp:
        for workload in WORKLOADS:
            source = source_metadata(args.dir / "source", workload)
            for backend in BACKENDS:
                labels = {key: source[key] for key in ("workload", "n", "width", "dtype")}
                labels["backend"] = backend
                new_events, new_invocations, summary, row, new_stalls = case_rows(
                    args, Path(tmp), labels, source["launches"][0],
                )
                events.extend(new_events)
                invocations.extend(new_invocations)
                timelines.append(summary)
                counters_by_case.append(row)
                stalls.extend(new_stalls)
    for filename, rows in (("nsys_events", events), ("nsys_invocations", invocations),
                           ("nsys_comparison", timelines), ("ncu_kernels", counters_by_case),
                           ("ncu_warp_stalls", stalls)):
        write_csv(args.dir / f"{filename}.csv", rows)
    print(f"Verified {len(timelines)} timeline reports, {len(invocations)} operator calls "
          f"and {len(counters_by_case)} counter reports.")


if __name__ == "__main__":
    main()

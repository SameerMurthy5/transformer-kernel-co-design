"""Export RoPE Nsight Compute reports and consolidate their per-kernel counters."""

from reproduction import require_work_copy

import argparse
import os
import csv
import io
import subprocess
from pathlib import Path


REPORT_DIR = Path(__file__).parent / "results" / "profiling" / "rope_ncu"
NCU = os.environ.get("NCU_BIN", "ncu")
LAYOUT_BACKENDS = {
    "bhsd": ("inductor", "liger", "ai_claude"),
    "bshd": ("inductor", "liger", "liger_preserve", "ai_claude"),
}
METRICS = {
    "duration_ns": "gpu__time_duration.sum",
    "dram_read_bytes": "dram__bytes_read.sum",
    "dram_write_bytes": "dram__bytes_write.sum",
    "dram_peak_pct": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "l1_hit_pct": "l1tex__t_sector_hit_rate.pct",
    "l2_hit_pct": "lts__t_sector_hit_rate.pct",
    "l2_sectors": "lts__t_sectors.sum",
    "global_load_requests": "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "global_load_sectors": "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "compute_peak_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "achieved_occupancy_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "theoretical_occupancy_pct": "sm__maximum_warps_per_active_cycle_pct",
    "registers_per_thread": "launch__registers_per_thread",
    "shared_bytes_per_block": "launch__shared_mem_per_block",
    "dynamic_shared_bytes_per_block": "launch__shared_mem_per_block_dynamic",
    "static_shared_bytes_per_block": "launch__shared_mem_per_block_static",
    "waves_per_sm": "launch__waves_per_multiprocessor",
    "local_load_sectors": "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "local_store_sectors": "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
    "local_load_instructions": "smsp__sass_inst_executed_op_local_ld.sum",
    "local_store_instructions": "smsp__sass_inst_executed_op_local_st.sum",
    "warp_instructions": "smsp__inst_executed.sum",
    "eligible_warps_per_scheduler": "smsp__warps_eligible.avg.per_cycle_active",
    "replay_passes": "profiler__replayer_passes",
}
STALL_PREFIX = "smsp__average_warps_issue_stalled_"
STALL_SUFFIX = "_per_issue_active.ratio"


def read_report(ncu, path):
    result = subprocess.run(
        [ncu, "--import", str(path), "--csv", "--page", "raw", "--print-units", "base"],
        check=True, capture_output=True, text=True,
    )
    path.with_suffix(".raw.csv").write_text(result.stdout)
    return [row for row in csv.DictReader(io.StringIO(result.stdout)) if row.get("ID")]


def number(row, metric):
    value = row.get(metric)
    if value in (None, "", "n/a", "N/A"):
        return None
    return float(value.replace(",", ""))


def report_rows(ncu, path):
    workload, layout, backend = path.stem.split("_", 2)
    results = read_report(ncu, path)
    # Use the observed Nsight Systems launch sequence as an independent capture check.
    expected_count = {
        "inductor": 1 if workload == "large" else 2,
        "liger": 3 if layout == "bhsd" else 1,
        "liger_preserve": 1,
        "ai_claude": 1,
    }[backend]
    if len(results) != expected_count:
        raise ValueError(f"{path.name}: expected {expected_count} kernel launches, found {len(results)}")
    kernels, stalls = [], []
    for index, row in enumerate(results, start=1):
        if row["device__attribute_display_name"] != "NVIDIA GeForce RTX 3090" or row["CC"] != "8.6":
            raise ValueError(f"{path.name}: unexpected device {row['device__attribute_display_name']}")
        ranges = " ".join(value for key, value in row.items() if "Push/Pop_Range" in key and value)
        if f"rope/{workload}/{layout}/{backend}/1" not in ranges:
            raise ValueError(f"{path.name}: kernel outside the operator NVTX range")
        copy = backend == "liger" and layout == "bhsd" and index < 3
        if copy and "elementwise_kernel" not in row["Kernel Name"]:
            raise ValueError(f"{path.name}: unexpected conversion kernel {row['Kernel Name']}")
        labels = {
            "workload": workload, "layout": layout, "backend": backend, "kernel_index": index,
            "role": "layout conversion" if copy else "rotation", "kernel": row["Kernel Name"],
        }
        values = {key: number(row, metric) for key, metric in METRICS.items()}
        duration = values["duration_ns"]
        read, written = values["dram_read_bytes"], values["dram_write_bytes"]
        if duration is None or read is None or written is None:
            raise ValueError(f"{path.name}: missing duration or DRAM bytes")
        all_stalls = [
            (key.removeprefix(STALL_PREFIX).removesuffix(STALL_SUFFIX), number(row, key))
            for key in row if key.startswith(STALL_PREFIX) and key.endswith(STALL_SUFFIX)
        ]
        top = sorted(
            ((name, value) for name, value in all_stalls if name != "selected" and value is not None),
            key=lambda item: item[1], reverse=True,
        )[:3]
        kernels.append({
            **labels, "grid": row["Grid Size"], "block": row["Block Size"],
            "duration_us": duration / 1000, "dram_gb_s": round((read + written) / duration, 3),
            **values, "top_stall_cycles_per_issue": "; ".join(f"{name}={value:.2f}" for name, value in top),
        })
        stalls.extend({
            **labels, "reason": name, "cycles_per_issue": value,
        } for name, value in all_stalls)
    return kernels, stalls


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--dir", type=Path, default=Path(os.environ.get("NCU_OUTPUT_DIR", REPORT_DIR)))
    parser.add_argument("--ncu", default=NCU)
    parser.add_argument("--available", action="store_true", help="Report missing cases and export the completed reports.")
    args = parser.parse_args()
    require_work_copy(args.dir)
    cases = (
        [("large", "bhsd", backend) for backend in ("inductor", "ai_claude")]
        if args.pilot else [
            (workload, layout, backend)
            for workload in ("small", "medium", "large")
            for layout, backends in LAYOUT_BACKENDS.items()
            for backend in backends
        ]
    )
    kernels, stalls = [], []
    completed = 0
    for case in cases:
        report = args.dir / ("_".join(case) + ".ncu-rep")
        if args.available and not report.is_file():
            print(f"Missing report: {report.name}")
            continue
        new_kernels, new_stalls = report_rows(args.ncu, report)
        kernels.extend(new_kernels)
        stalls.extend(new_stalls)
        completed += 1
    if not kernels:
        raise ValueError("No matching Nsight Compute reports to analyze")
    suffix = "_pilot" if args.pilot else "_available" if args.available else ""
    write_csv(args.dir / f"kernels{suffix}.csv", kernels)
    if stalls:
        write_csv(args.dir / f"warp_stalls{suffix}.csv", stalls)
    print(f"Validated and exported {len(kernels)} kernels from {completed}/{len(cases)} RoPE reports")


if __name__ == "__main__":
    main()

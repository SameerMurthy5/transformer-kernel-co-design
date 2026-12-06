"""Validate Nsight capture ranges and export RMSNorm timeline and counter tables."""

from reproduction import require_work_copy

import argparse
import os
import json
import sqlite3
import statistics
import subprocess
import tempfile
from pathlib import Path

from analyze_rope_ncu import METRICS, STALL_PREFIX, STALL_SUFFIX, number, read_report, write_csv


WORKLOADS = ("decode", "head", "medium", "large")
BACKENDS = ("liger", "inductor", "ai_claude")
SOURCE_METADATA = Path(__file__).parent / "source" / "launches.json"
GPU = "NVIDIA GeForce RTX 3090"
EXTRA_METRICS = {
    "global_store_sectors": "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
    "global_load_instructions": "smsp__sass_inst_executed_op_global_ld.sum",
    "global_store_instructions": "smsp__sass_inst_executed_op_global_st.sum",
    "shared_load_instructions": "smsp__sass_inst_executed_op_shared_ld.sum",
    "shared_store_instructions": "smsp__sass_inst_executed_op_shared_st.sum",
    "driver_shared_bytes_per_block": "launch__shared_mem_per_block_driver",
    "allocated_shared_bytes_per_block": "launch__shared_mem_per_block_allocated",
    "inter_thread_communication_thread_instructions":
        "smsp__sass_thread_inst_executed_op_inter_thread_communication_pred_on.sum",
    "sm_active_cycles_pct": "sm__cycles_active.avg.pct_of_peak_sustained_elapsed",
}


def timeline(nsys, path, database, labels, *, operator="rmsnorm"):
    subprocess.run(
        [nsys, "export", "--type=sqlite", f"--output={database}", str(path)],
        check=True, capture_output=True, text=True,
    )
    with sqlite3.connect(database) as db:
        tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        devices = dict(db.execute("SELECT id, name FROM TARGET_INFO_GPU"))
        ranges = db.execute("""
            SELECT e.start, e.end, e.globalTid, coalesce(e.text, s.value)
            FROM NVTX_EVENTS e LEFT JOIN StringIds s ON e.textId = s.id
            WHERE coalesce(e.text, s.value) LIKE ? ORDER BY e.start
        """, (f"{operator}/%",)).fetchall()
        kernels = db.execute("""
            SELECT k.start, k.end, k.deviceId, k.correlationId, s.value, d.value,
                   k.registersPerThread, k.staticSharedMemory, k.dynamicSharedMemory, k.localMemoryPerThread,
                   k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName
            JOIN StringIds d ON d.id = k.demangledName ORDER BY k.start
        """).fetchall()
        memory = []
        for kind in ("MEMCPY", "MEMSET"):
            table = f"CUPTI_ACTIVITY_KIND_{kind}"
            if table in tables:
                memory.extend(
                    (kind.lower(), *row) for row in db.execute(
                        f"SELECT start, end, deviceId, correlationId, bytes FROM {table}"
                    )
                )
        apis = []
        for kind in ("RUNTIME", "DRIVER"):
            table = f"CUPTI_ACTIVITY_KIND_{kind}"
            if table in tables:
                apis.extend(db.execute(f"""
                    SELECT a.start, a.end, a.globalTid, a.correlationId, s.value
                    FROM {table} a JOIN StringIds s ON s.id = a.nameId
                """))

    prefix = f"{operator}/{labels['workload']}/{labels['backend']}/"
    if [item[3] for item in ranges] != [f"{prefix}{i}" for i in range(1, 6)]:
        raise ValueError(f"{path}: unexpected operator ranges {ranges}")
    events, invocations = [], []
    matched_kernels = matched_memory = 0
    for index, (start, end, thread, _) in enumerate(ranges, 1):
        op = {**labels, "invocation": index}
        calls = [api for api in apis if start <= api[0] <= end and api[2] == thread]
        correlation = {api[3] for api in calls}
        launched = [kernel for kernel in kernels if kernel[3] in correlation]
        transfers = [item for item in memory if item[4] in correlation]
        if len(launched) != 1:
            raise ValueError(f"{path}: expected one kernel in {op}, got {launched}")
        matched_kernels += len(launched)
        matched_memory += len(transfers)
        kernel = launched[0]
        ks, ke, device, launch_id, name, full_name, regs, static, dynamic, local, *dimensions = kernel
        grid, block = tuple(dimensions[:3]), tuple(dimensions[3:])
        if devices.get(device) != GPU or any(devices.get(item[3]) != GPU for item in transfers):
            raise ValueError(f"{path}: GPU activity outside RTX 3090")
        launch_api = [api for api in calls if api[3] == launch_id and "Launch" in api[4]]
        if len(launch_api) != 1:
            raise ValueError(f"{path}: expected one correlated launch API, got {launch_api}")
        launch_start, launch_end, _, _, launch_name = launch_api[0]

        def add(kind, name, description, a, b, identifier, size=None):
            events.append({**op, "kind": kind, "name": name, "detail": description,
                           "start_ns": a, "end_ns": b, "duration_us": (b - a) / 1000,
                           "correlation_id": identifier, "bytes": size})

        add("gpu_kernel", name, full_name, ks, ke, launch_id)
        for kind, a, b, _, identifier, size in transfers:
            add(f"gpu_{kind}", kind, "", a, b, identifier, size)
        for a, b, _, identifier, api_name in calls:
            add("cuda_api", api_name, "", a, b, identifier)
        copies = [item for item in transfers if item[0] == "memcpy"]
        sets = [item for item in transfers if item[0] == "memset"]
        invocations.append({
            **op, "kernel": name, "kernel_count": len(launched),
            "gpu_us": (ke - ks) / 1000, "cuda_launch_api": launch_name,
            "cuda_launch_us": (launch_end - launch_start) / 1000,
            "api_end_to_gpu_start_us": (ks - launch_end) / 1000,
            "host_nvtx_us": (end - start) / 1000,
            "gpu_memcpy_count": len(copies), "gpu_memcpy_bytes": sum(item[5] for item in copies),
            "gpu_memset_count": len(sets), "gpu_memset_bytes": sum(item[5] for item in sets),
            "registers_per_thread": regs, "static_shared_bytes_per_block": static,
            "dynamic_shared_bytes_per_block": dynamic, "local_allocation_bytes_per_thread": local,
            "grid": str(grid), "block": str(block),
        })
    if matched_kernels != len(kernels) or matched_memory != len(memory):
        raise ValueError(f"{path}: unexpected GPU activity outside the operator ranges")
    median_fields = ("gpu_us", "cuda_launch_us", "api_end_to_gpu_start_us", "host_nvtx_us")
    summary = {key: value for key, value in invocations[0].items() if key != "invocation"}
    for key in median_fields:
        values = [row[key] for row in invocations]
        summary[key] = statistics.median(values)
        summary[f"{key}_min"], summary[f"{key}_max"] = min(values), max(values)
    for key in ("kernel", "kernel_count", "gpu_memcpy_count", "gpu_memset_count", "grid", "block"):
        if any(row[key] != summary[key] for row in invocations):
            raise ValueError(f"{path}: inconsistent sequence for {key}")
    return events, invocations, summary


def counters(ncu, path, labels, *, operator="rmsnorm"):
    rows = read_report(ncu, path)
    tag = f"{operator}/{labels['workload']}/{labels['backend']}/1"
    if len(rows) != 1:
        raise ValueError(f"{path}: expected one counter record, got {len(rows)}")
    row = rows[0]
    ranges = " ".join(value for key, value in row.items() if "Push/Pop_Range" in key and value)
    if row["device__attribute_display_name"] != GPU or row["CC"] != "8.6" or tag not in ranges:
        raise ValueError(f"{path}: unexpected GPU or NVTX range")
    values = {key: number(row, metric) for key, metric in (METRICS | EXTRA_METRICS).items()}
    missing = [key for key, value in values.items() if value is None]
    if missing:
        raise ValueError(f"{path}: missing counters {missing}")
    stalls = {
        key.removeprefix(STALL_PREFIX).removesuffix(STALL_SUFFIX): number(row, key)
        for key in row if key.startswith(STALL_PREFIX) and key.endswith(STALL_SUFFIX)
    }
    top = sorted(((key, value) for key, value in stalls.items() if key != "selected" and value is not None),
                 key=lambda pair: pair[1], reverse=True)[:3]
    return {
        **labels, "kernel": row["Kernel Name"], "grid": row["Grid Size"], "block": row["Block Size"],
        "ncu_us": values["duration_ns"] / 1000,
        "dram_gb_s": (values["dram_read_bytes"] + values["dram_write_bytes"]) / values["duration_ns"],
        **values, "top_stall_cycles_per_issue": "; ".join(f"{key}={value:.2f}" for key, value in top),
    }, [{**labels, "reason": key, "cycles_per_issue": value} for key, value in stalls.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, default=Path("results/profiling/rmsnorm"))
    parser.add_argument("--nsys", default=os.environ.get("NSYS_BIN", "nsys"))
    parser.add_argument("--ncu", default=os.environ.get("NCU_BIN", "ncu"))
    args = parser.parse_args()
    require_work_copy(args.dir)
    sources = json.loads(SOURCE_METADATA.read_text())["cases"]
    events, invocations, timelines, metrics, stalls = [], [], [], [], []
    with tempfile.TemporaryDirectory(prefix="rmsnorm-timeline-") as tmp:
        for workload, source in zip(WORKLOADS, sources, strict=True):
            for backend in BACKENDS:
                labels = {key: source[key] for key in ("n", "h", "dtype", "epsilon")}
                labels.update(workload=workload, backend=backend)
                prefix = f"{workload}_{backend}"
                new_events, new_invocations, summary = timeline(
                    args.nsys, args.dir / "nsys" / f"{prefix}.nsys-rep",
                    Path(tmp) / f"{prefix}.sqlite", labels,
                )
                counter_row, stall_rows = counters(args.ncu, args.dir / "ncu" / f"{prefix}.ncu-rep", labels)
                if any(counter_row[key] != summary[key] for key in ("kernel", "registers_per_thread", "grid", "block")):
                    raise ValueError(f"{prefix}: profiler kernel names or launch configurations disagree")
                if backend == "inductor":
                    launch = source["launches"][0]
                    if counter_row["kernel"] != launch["kernel"]:
                        raise ValueError(f"{prefix}: emitted kernel differs from the source capture")
                    counter_row["matches_source_inductor_launch"] = (
                        counter_row["grid"] == str(tuple(launch["grid"]))
                        and counter_row["block"] == str((launch["warps"] * 32, 1, 1))
                        and counter_row["registers_per_thread"] == launch["registers_per_thread"]
                    )
                else:
                    counter_row["matches_source_inductor_launch"] = None
                events.extend(new_events)
                invocations.extend(new_invocations)
                timelines.append(summary)
                metrics.append(counter_row)
                stalls.extend(stall_rows)
    for filename, rows in (("nsys_events", events), ("nsys_invocations", invocations),
                           ("nsys_comparison", timelines), ("ncu_kernels", metrics), ("ncu_warp_stalls", stalls)):
        write_csv(args.dir / f"{filename}.csv", rows)
    print(f"Verified {len(timelines)} timeline reports, {len(invocations)} operator calls and {len(metrics)} counter reports.")


if __name__ == "__main__":
    main()
